#!/usr/bin/env python
"""Train Random Replay using BaseTrainer (CPPR-22 Demo).

CPPR-22: Unified Training Infrastructure

This script demonstrates using the BaseTrainer with a custom update function
for random experience replay. It achieves the same results as train_random_replay.py
with significantly less boilerplate.

Comparison:
    - train_random_replay.py: ~1150 LOC (full implementation)
    - train_replay_v2.py: ~250 LOC (using BaseTrainer)
    - Reduction: ~75% less code

Usage:
    # Full training
    uv run python scripts/train_replay_v2.py

    # Quick test (3 years only)
    uv run python scripts/train_replay_v2.py --quick --no-wandb

    # Custom buffer size
    uv run python scripts/train_replay_v2.py --buffer-size 10000
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cppr.data.temporal import (
    get_temporal_tasks,
    save_temporal_tasks,
    validate_no_temporal_leakage,
)
from cppr.models.static_bert import StaticBERTClassifier
from cppr.training.base_trainer import BaseTrainer, TrainingConfig, TrainingResults
from cppr.training.replay_buffer import ReplayBuffer, create_mixed_batch
from cppr.utils.class_balancing import load_class_weights
from cppr.utils.reproducibility import set_seed

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Default paths
DEFAULT_PROCESSED_DIR = "data/processed/seoss12"
DEFAULT_FEATURE_DIR = "data/features/seoss12"
DEFAULT_CLASS_WEIGHTS_PATH = "data/features/seoss12/class_weights.json"
DEFAULT_CHECKPOINT_DIR = "models/checkpoints"
DEFAULT_METRICS_DIR = "data/artifacts/random_replay"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train Random Replay using BaseTrainer (CPPR-22 Demo)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--processed-dir", default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--feature-dir", default=DEFAULT_FEATURE_DIR)
    parser.add_argument("--class-weights-path", default=DEFAULT_CLASS_WEIGHTS_PATH)
    parser.add_argument("--checkpoint-dir", default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--metrics-dir", default=DEFAULT_METRICS_DIR)

    parser.add_argument("--start-year", type=int, default=2001)
    parser.add_argument("--end-year", type=int, default=2017)
    parser.add_argument("--test-fraction", type=float, default=0.2)

    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs-per-year", type=int, default=5)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--grad-clip", type=float, default=1.0)

    parser.add_argument("--buffer-size", type=int, default=5000)
    parser.add_argument("--replay-ratio", type=float, default=0.5)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")

    return parser.parse_args()


def get_device(device_arg: str | None) -> torch.device:
    """Determine the device to use for training."""
    if device_arg:
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def create_replay_update_fn(
    buffer: ReplayBuffer,
    replay_ratio: float = 0.5,
):
    """Create a replay-based update function.

    This factory function creates a closure that captures the buffer and
    replay ratio, returning an update function compatible with BaseTrainer.

    Args:
        buffer: ReplayBuffer instance.
        replay_ratio: Fraction of batch to fill with replay samples.

    Returns:
        Update function for BaseTrainer.
    """

    def replay_update_fn(
        model: nn.Module,
        batch: dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        device: torch.device,
        year: int,
        _task_idx: int,
        grad_clip: float | None = 1.0,
        **_kwargs: Any,
    ) -> dict[str, float]:
        """Update with experience replay."""
        model.train()

        text = batch["text"].to(device)
        labels = batch["label"].to(device)
        batch_size = text.shape[0]

        # Add current examples to buffer
        for i in range(batch_size):
            buffer.add(
                text=text[i].cpu(),
                label=int(labels[i].cpu().item()),
                timestamp=year,
            )

        # Create mixed batch (current + replay)
        mixed_text, mixed_labels = create_mixed_batch(
            current_text=text,
            current_labels=labels,
            buffer=buffer,
            replay_ratio=replay_ratio,
            device=device,
        )

        # Forward pass
        optimizer.zero_grad()
        logits = model(mixed_text)
        loss = criterion(logits, mixed_labels)

        # Backward pass
        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        return {"loss": loss.item(), "buffer_size": buffer.size}

    return replay_update_fn


def main() -> int:
    """Main entry point."""
    args = parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    set_seed(args.seed)
    device = get_device(args.device)
    logger.info(f"Using device: {device}")

    # Create output directories
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir = Path(args.metrics_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # Generate temporal tasks
    end_year = min(args.start_year + 2, args.end_year) if args.quick else args.end_year
    tasks = get_temporal_tasks(
        processed_dir=args.processed_dir,
        feature_dir=args.feature_dir,
        start_year=args.start_year,
        end_year=end_year,
        test_fraction=args.test_fraction,
        random_seed=args.seed,
    )
    validate_no_temporal_leakage(tasks)
    save_temporal_tasks(tasks, metrics_dir / "temporal_tasks_v2.json")

    # Load class weights
    class_weights = load_class_weights(args.class_weights_path, device=device)

    # Create model
    model = StaticBERTClassifier(
        input_dim=384,
        hidden_dim=args.hidden_dim,
        num_classes=12,
        dropout=args.dropout,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Initialize replay buffer
    buffer = ReplayBuffer(capacity=args.buffer_size, feature_dim=384)
    logger.info(f"Replay buffer: capacity={args.buffer_size}")

    # Create trainer (this is the key simplification from CPPR-22!)
    trainer = BaseTrainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
    )

    # Initialize W&B
    wandb_run = None
    if not args.no_wandb:
        try:
            import wandb

            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
            wandb_run = wandb.init(
                project="cppr-baselines",
                name=f"replay-v2-k{args.buffer_size}-{timestamp}",
                config={
                    "method": "random_replay_v2",
                    "buffer_size": args.buffer_size,
                    "replay_ratio": args.replay_ratio,
                    "epochs_per_year": args.epochs_per_year,
                    "batch_size": args.batch_size,
                    "learning_rate": args.lr,
                },
                tags=["baseline", "random-replay", "cppr-22"],
            )
        except Exception as e:
            logger.warning(f"W&B initialization failed: {e}")

    # Create the replay update function
    update_fn = create_replay_update_fn(buffer, args.replay_ratio)

    # Train using BaseTrainer (the main benefit of CPPR-22!)
    config = TrainingConfig(
        epochs_per_year=args.epochs_per_year,
        batch_size=args.batch_size,
        grad_clip=args.grad_clip,
    )

    results: TrainingResults = trainer.train_temporal(
        tasks=tasks,
        update_fn=update_fn,
        config=config,
        feature_dir=args.feature_dir,
        checkpoint_dir=checkpoint_dir,
        checkpoint_prefix=f"replay_v2_k{args.buffer_size}",
        wandb_run=wandb_run,
    )

    # Print summary
    summary = results.summary
    final_fwt = results.fwt_history[-1] if results.fwt_history else 0.0

    print("\n" + "=" * 60)
    print(f"RANDOM REPLAY V2 (k={args.buffer_size}) - RESULTS")
    print("=" * 60)
    print(f"Final BWT: {summary.get('final_bwt', 0):.4f}")
    print(f"Final FWT: {final_fwt:.4f}")
    print(f"Final Avg Accuracy: {summary.get('final_avg_accuracy', 0):.4f}")
    print(f"Final Buffer Size: {buffer.size:,}")

    # Save results
    results_data = {
        "method": "random_replay_v2",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": {
            "buffer_size": args.buffer_size,
            "replay_ratio": args.replay_ratio,
            "epochs_per_year": args.epochs_per_year,
        },
        "summary": summary,
        "fwt_history": results.fwt_history,
        "buffer_final_size": buffer.size,
    }

    results_path = metrics_dir / "replay_v2_results.json"
    with open(results_path, "w") as f:
        json.dump(results_data, f, indent=2)

    # Save accuracy matrix
    results.accuracy_matrix.save(metrics_dir / "replay_v2_temporal_metrics.json")

    if wandb_run is not None:
        import wandb

        wandb.summary.update({
            "final_bwt": summary.get("final_bwt", 0),
            "final_fwt": final_fwt,
            "final_avg_accuracy": summary.get("final_avg_accuracy", 0),
        })
        wandb.finish()

    print(f"\nResults saved to: {results_path}")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
