#!/usr/bin/env python
"""Train Random Experience Replay Baseline.

CPPR-20: Random Experience Replay Baseline

This script implements experience replay with uniform random sampling
for continual learning. It maintains a fixed-size replay buffer and
trains on mixed batches (50% current, 50% replay) to mitigate
catastrophic forgetting.

Architecture: Same MLP as CPPR-18/19 (384 -> 256 -> 12 with dropout).
Hyperparameters: Identical to CPPR-18/19 for fair comparison.

The key difference from CPPR-19 (Naive Online):
- Maintains a replay buffer with reservoir sampling
- Each training step uses a mixed batch of current and replayed examples
- Expected to significantly reduce forgetting (BWT > -0.10 vs -0.20)

Usage:
    # Full training with W&B
    uv run python scripts/train_random_replay.py

    # Without W&B logging
    uv run python scripts/train_random_replay.py --no-wandb

    # Quick test (first 3 years only)
    uv run python scripts/train_random_replay.py --quick --no-wandb

    # Custom buffer size
    uv run python scripts/train_random_replay.py --buffer-size 10000

    # Buffer size ablation
    uv run python scripts/train_random_replay.py --ablation

Expected Results:
    - BWT > -0.10 (much better than naive ~-0.20)
    - FWT > 0.02 (positive forward transfer)
    - Average accuracy > 0.55
    - All 12 projects represented in buffer
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cppr.data.dataset import LABEL_VOCAB_INV
from cppr.data.temporal import (
    create_temporal_dataloader,
    get_temporal_tasks,
    save_temporal_tasks,
    validate_no_temporal_leakage,
)
from cppr.models.static_bert import StaticBERTClassifier
from cppr.training.continual_metrics import (
    TemporalAccuracyMatrix,
    compute_forward_transfer,
)
from cppr.training.metrics import compute_metrics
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

# Default paths (consistent with CPPR-18/19)
DEFAULT_PROCESSED_DIR = "data/processed/seoss12"
DEFAULT_FEATURE_DIR = "data/features/seoss12"
DEFAULT_CLASS_WEIGHTS_PATH = "data/features/seoss12/class_weights.json"
DEFAULT_CHECKPOINT_DIR = "models/checkpoints"
DEFAULT_METRICS_DIR = "data/artifacts/random_replay"
DEFAULT_FIGURES_DIR = "reports/figures/random_replay"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train Random Experience Replay Baseline (CPPR-20)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data paths
    parser.add_argument(
        "--processed-dir",
        type=str,
        default=DEFAULT_PROCESSED_DIR,
        help="Directory containing project parquet files",
    )
    parser.add_argument(
        "--feature-dir",
        type=str,
        default=DEFAULT_FEATURE_DIR,
        help="Directory containing feature arrays",
    )
    parser.add_argument(
        "--class-weights-path",
        type=str,
        default=DEFAULT_CLASS_WEIGHTS_PATH,
        help="Path to class weights JSON",
    )

    # Temporal settings
    parser.add_argument(
        "--start-year",
        type=int,
        default=2001,
        help="First year to include",
    )
    parser.add_argument(
        "--end-year",
        type=int,
        default=2017,
        help="Last year to include",
    )
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.2,
        help="Fraction of each year's data for testing",
    )

    # Model hyperparameters (MUST match CPPR-18/19)
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=256,
        help="Hidden layer dimension (must match CPPR-18)",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.3,
        help="Dropout probability (must match CPPR-18)",
    )

    # Training hyperparameters (MUST match CPPR-18/19)
    parser.add_argument(
        "--lr",
        type=float,
        default=0.001,
        help="Learning rate (must match CPPR-18)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size (per ticket spec: 32)",
    )
    parser.add_argument(
        "--epochs-per-year",
        type=int,
        default=5,
        help="Epochs per year",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.0001,
        help="Weight decay (per ticket: 1e-4)",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help="Gradient clipping max norm",
    )

    # Replay buffer settings
    parser.add_argument(
        "--buffer-size",
        type=int,
        default=5000,
        help="Replay buffer capacity (k)",
    )
    parser.add_argument(
        "--replay-ratio",
        type=float,
        default=0.5,
        help="Fraction of batch from replay buffer (0.5 = 50/50 mix)",
    )

    # Output paths
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=DEFAULT_CHECKPOINT_DIR,
        help="Directory to save model checkpoints",
    )
    parser.add_argument(
        "--metrics-dir",
        type=str,
        default=DEFAULT_METRICS_DIR,
        help="Directory to save metrics JSON",
    )
    parser.add_argument(
        "--figures-dir",
        type=str,
        default=DEFAULT_FIGURES_DIR,
        help="Directory to save figures",
    )

    # W&B settings
    parser.add_argument(
        "--wandb-project",
        type=str,
        default="cppr-baselines",
        help="W&B project name",
    )
    parser.add_argument(
        "--wandb-run-name",
        type=str,
        default=None,
        help="W&B run name (auto-generated if not provided)",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable W&B logging",
    )

    # Other settings
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (auto-detected if not provided)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Number of dataloader workers",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick test mode: train on first 3 years only",
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Run buffer size ablation (k ∈ {1000, 2500, 5000, 10000})",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    return parser.parse_args()


def get_device(device_arg: str | None) -> torch.device:
    """Determine the device to use for training."""
    if device_arg:
        return torch.device(device_arg)

    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def train_on_year_with_replay(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    buffer: ReplayBuffer,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_epochs: int,
    grad_clip: float,
    year: int,
    replay_ratio: float = 0.5,
) -> tuple[float, int]:
    """Train model on a single year's data with experience replay.

    Args:
        model: The model to train.
        train_loader: DataLoader for this year's training data.
        buffer: Replay buffer to sample from and add to.
        criterion: Loss function.
        optimizer: Optimizer.
        device: Device to use.
        num_epochs: Number of epochs to train.
        grad_clip: Gradient clipping max norm.
        year: Year being trained (for logging and buffer metadata).
        replay_ratio: Fraction of batch to fill with replay samples.

    Returns:
        Tuple of (average training loss for final epoch, examples added to buffer).
    """
    model.train()
    final_epoch_loss = 0.0
    total_added = 0

    for epoch in range(num_epochs):
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(
            train_loader,
            desc=f"Year {year} Epoch {epoch + 1}/{num_epochs}",
            leave=False,
        )

        for batch in pbar:
            text = batch["text"].to(device)
            labels = batch["label"].to(device)
            batch_size = text.shape[0]

            # Add current examples to buffer BEFORE training
            # This ensures every example becomes eligible for replay
            for i in range(batch_size):
                added = buffer.add(
                    text=text[i].cpu(),
                    label=int(labels[i].cpu().item()),
                    project=batch.get("project", [None] * batch_size)[i]
                    if "project" in batch
                    else None,
                    timestamp=year,
                )
                if added:
                    total_added += 1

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
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "buf": f"{buffer.size:,}",
            })

        avg_loss = total_loss / max(num_batches, 1)
        final_epoch_loss = avg_loss

        logger.debug(f"Year {year} Epoch {epoch + 1}: loss = {avg_loss:.4f}")

    return final_epoch_loss, total_added


@torch.no_grad()
def evaluate_on_year(
    model: nn.Module,
    test_loader: torch.utils.data.DataLoader,
    device: torch.device,
    class_names: list[str],
) -> dict[str, Any]:
    """Evaluate model on a test set.

    Args:
        model: The model to evaluate.
        test_loader: DataLoader for test data.
        device: Device to use.
        class_names: Class names for metrics.

    Returns:
        Dictionary with evaluation metrics.
    """
    model.eval()

    all_preds: list[int] = []
    all_labels: list[int] = []

    for batch in test_loader:
        text = batch["text"].to(device)
        labels = batch["label"]

        logits = model(text)
        preds = logits.argmax(dim=1).cpu()

        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())

    metrics = compute_metrics(
        y_true=np.array(all_labels),
        y_pred=np.array(all_preds),
        class_names=class_names,
    )

    return metrics


def create_buffer_visualization(
    buffer: ReplayBuffer,
    all_years: list[int],
    current_year: int,
    output_dir: Path,
    prefix: str = "random_replay",
) -> None:
    """Create buffer analysis visualizations.

    Args:
        buffer: ReplayBuffer to analyze.
        all_years: List of all possible years.
        current_year: Current training year.
        output_dir: Directory to save figures.
        prefix: Prefix for output filenames.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available, skipping buffer visualization")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    stats = buffer.get_statistics(all_years=all_years, current_year=current_year)

    # Plot 1: Project Distribution
    if stats.project_distribution:
        fig, ax = plt.subplots(figsize=(12, 6))

        projects = sorted(stats.project_distribution.keys())
        counts = [stats.project_distribution[p] for p in projects]
        uniform_line = buffer.size / len(projects) if projects else 0

        bars = ax.bar(range(len(projects)), counts, color="steelblue", edgecolor="black")
        ax.axhline(
            y=uniform_line,
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"Uniform: {uniform_line:.0f}",
        )

        ax.set_xticks(range(len(projects)))
        ax.set_xticklabels(projects, rotation=45, ha="right")
        ax.set_xlabel("Project", fontsize=12)
        ax.set_ylabel("Count in Buffer", fontsize=12)
        ax.set_title(f"Buffer Project Distribution (year {current_year})", fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3, axis="y")

        # Add value labels
        for bar, count in zip(bars, counts, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 5,
                str(count),
                ha="center",
                fontsize=9,
            )

        plt.tight_layout()
        plt.savefig(output_dir / f"{prefix}_project_distribution.png", dpi=150)
        plt.close()

    # Plot 2: Temporal Coverage
    if stats.year_distribution:
        fig, ax = plt.subplots(figsize=(14, 5))

        years = sorted(stats.year_distribution.keys())
        counts = [stats.year_distribution[y] for y in years]

        ax.bar(years, counts, color="teal", edgecolor="black")
        ax.set_xlabel("Year", fontsize=12)
        ax.set_ylabel("Count in Buffer", fontsize=12)
        ax.set_title(
            f"Buffer Temporal Coverage (coverage: {stats.coverage:.1%})",
            fontsize=14,
        )
        ax.grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        plt.savefig(output_dir / f"{prefix}_temporal_coverage.png", dpi=150)
        plt.close()

    # Plot 3: Age Distribution
    if stats.age_histogram:
        fig, ax = plt.subplots(figsize=(10, 5))

        ages = sorted(stats.age_histogram.keys())
        counts = [stats.age_histogram[a] for a in ages]
        total = sum(counts)

        bars = ax.bar(ages, counts, color="coral", edgecolor="black")

        # Annotate percentages
        for bar, count in zip(bars, counts, strict=True):
            pct = count / total * 100
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 5,
                f"{pct:.1f}%",
                ha="center",
                fontsize=9,
            )

        ax.set_xlabel("Age (years since example was seen)", fontsize=12)
        ax.set_ylabel("Count in Buffer", fontsize=12)
        ax.set_title(f"Buffer Age Distribution (year {current_year})", fontsize=14)
        ax.grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        plt.savefig(output_dir / f"{prefix}_age_distribution.png", dpi=150)
        plt.close()

    logger.info(f"Saved buffer visualizations to {output_dir}")


def run_single_experiment(
    args: argparse.Namespace,
    buffer_size: int,
    run_suffix: str = "",
) -> dict[str, Any]:
    """Run a single experiment with specified buffer size.

    Args:
        args: Parsed command-line arguments.
        buffer_size: Replay buffer capacity.
        run_suffix: Suffix for output files.

    Returns:
        Dictionary with experiment results.
    """
    # Set random seed
    set_seed(args.seed)
    logger.info(f"Random seed set to {args.seed}")

    # Determine device
    device = get_device(args.device)
    logger.info(f"Using device: {device}")

    # Create output directories
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir = Path(args.metrics_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = Path(args.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # ==========================================================================
    # Generate Temporal Tasks
    # ==========================================================================
    logger.info("=" * 60)
    logger.info(f"EXPERIMENT: buffer_size={buffer_size}")
    logger.info("=" * 60)

    # Adjust year range for quick mode
    end_year = args.end_year
    if args.quick:
        end_year = min(args.start_year + 2, args.end_year)
        logger.info(f"Quick mode: limiting to years {args.start_year}-{end_year}")

    tasks = get_temporal_tasks(
        processed_dir=args.processed_dir,
        feature_dir=args.feature_dir,
        start_year=args.start_year,
        end_year=end_year,
        test_fraction=args.test_fraction,
        random_seed=args.seed,
    )

    # Validate no leakage
    validate_no_temporal_leakage(tasks)

    # Save task definitions
    tasks_path = metrics_dir / f"temporal_tasks{run_suffix}.json"
    save_temporal_tasks(tasks, tasks_path)

    logger.info(f"Generated {len(tasks)} temporal tasks")
    all_years = [t.year for t in tasks]

    # ==========================================================================
    # Load Features and Class Weights
    # ==========================================================================
    logger.info("Loading features...")

    feature_path = Path(args.feature_dir)
    text_embeddings = np.load(feature_path / "text_embeddings.npy")
    logger.info(f"Text embeddings shape: {text_embeddings.shape}")

    # Load labels
    splits_dir = feature_path.parent.parent / "splits" / "seoss12"
    if (splits_dir / "labels.npy").exists():
        labels = np.load(splits_dir / "labels.npy")
    elif (feature_path / "labels.npy").exists():
        labels = np.load(feature_path / "labels.npy")
    else:
        raise FileNotFoundError(f"Labels not found in {splits_dir} or {feature_path}")
    logger.info(f"Labels shape: {labels.shape}")

    class_weights = load_class_weights(args.class_weights_path, device=device)

    # ==========================================================================
    # Create Model, Optimizer, Loss, Buffer
    # ==========================================================================
    model = StaticBERTClassifier(
        input_dim=384,
        hidden_dim=args.hidden_dim,
        num_classes=12,
        dropout=args.dropout,
    )
    model = model.to(device)
    logger.info(f"Model: {model}")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Initialize replay buffer
    buffer = ReplayBuffer(
        capacity=buffer_size,
        feature_dim=384,
        device="cpu",  # Store on CPU, transfer as needed
    )
    logger.info(f"Replay buffer: capacity={buffer_size}")

    class_names = [LABEL_VOCAB_INV[i] for i in range(12)]

    # ==========================================================================
    # Initialize W&B
    # ==========================================================================
    wandb_run = None
    if not args.no_wandb:
        try:
            import wandb

            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
            run_name = (
                args.wandb_run_name
                or f"random-replay-k{buffer_size}{run_suffix}-{timestamp}"
            )

            wandb_run = wandb.init(
                project=args.wandb_project,
                name=run_name,
                config={
                    "method": "random_replay",
                    "hidden_dim": args.hidden_dim,
                    "dropout": args.dropout,
                    "learning_rate": args.lr,
                    "batch_size": args.batch_size,
                    "epochs_per_year": args.epochs_per_year,
                    "weight_decay": args.weight_decay,
                    "grad_clip": args.grad_clip,
                    "buffer_size": buffer_size,
                    "replay_ratio": args.replay_ratio,
                    "start_year": args.start_year,
                    "end_year": end_year,
                    "n_tasks": len(tasks),
                    "seed": args.seed,
                    "device": str(device),
                },
                tags=["baseline", "random-replay", "continual-learning", "seoss12"],
            )
            logger.info(f"W&B initialized: {wandb.run.url if wandb.run else 'N/A'}")

        except Exception as e:
            logger.warning(f"W&B initialization failed: {e}")
            wandb_run = None

    # ==========================================================================
    # Temporal Training Loop with Replay
    # ==========================================================================
    logger.info("=" * 60)
    logger.info("STARTING TEMPORAL TRAINING WITH REPLAY")
    logger.info("=" * 60)

    accuracy_matrix = TemporalAccuracyMatrix(
        first_year=tasks[0].year,
        last_year=tasks[-1].year,
    )

    buffer_stats_history: list[dict[str, Any]] = []
    fwt_history: list[float] = []

    for task_idx, task in enumerate(tasks):
        year = task.year
        logger.info("-" * 40)
        logger.info(f"TASK {task_idx + 1}/{len(tasks)}: YEAR {year}")
        logger.info("-" * 40)

        # Create training dataloader
        train_loader = create_temporal_dataloader(
            feature_dir=args.feature_dir,
            indices=task.train_indices,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            split_name=f"train_{year}",
            text_embeddings=text_embeddings,
            labels=labels,
        )

        logger.info(
            f"Training on {len(task.train_indices):,} samples, "
            f"buffer size: {buffer.size:,}"
        )

        # Train on this year with replay
        train_loss, added_to_buffer = train_on_year_with_replay(
            model=model,
            train_loader=train_loader,
            buffer=buffer,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            num_epochs=args.epochs_per_year,
            grad_clip=args.grad_clip,
            year=year,
            replay_ratio=args.replay_ratio,
        )

        logger.info(
            f"Year {year} complete: loss={train_loss:.4f}, "
            f"added={added_to_buffer:,}, buffer={buffer.size:,}"
        )

        # Evaluate on all years up to and including this one
        logger.info(f"Evaluating on years {list(task.cumulative_test_sets.keys())}")

        for test_year, test_indices in task.cumulative_test_sets.items():
            test_loader = create_temporal_dataloader(
                feature_dir=args.feature_dir,
                indices=test_indices,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                split_name=f"test_{test_year}",
                text_embeddings=text_embeddings,
                labels=labels,
            )

            metrics = evaluate_on_year(model, test_loader, device, class_names)
            accuracy = metrics["accuracy"]

            accuracy_matrix.record(year, test_year, accuracy)

            logger.info(
                f"  Test year {test_year}: "
                f"acc={accuracy:.4f}, "
                f"macro_f1={metrics['macro_f1']:.4f}"
            )

            if wandb_run is not None:
                import wandb

                wandb.log({
                    f"accuracy/train{year}_test{test_year}": accuracy,
                    f"macro_f1/train{year}_test{test_year}": metrics["macro_f1"],
                    "train_year": year,
                    "task_idx": task_idx,
                })

        # Compute CL metrics
        if task_idx > 0:
            cl_metrics = accuracy_matrix.update_step(year)

            # Compute FWT
            fwt = compute_forward_transfer(
                accuracy_matrix.accuracy,
                current_year=year,
                last_year=tasks[-1].year,
            )
            fwt_history.append(fwt)

            logger.info(
                f"CL Metrics: "
                f"BWT={cl_metrics['bwt']:.4f}, "
                f"FWT={fwt:.4f}, "
                f"Forgetting={cl_metrics['forgetting']:.1%}, "
                f"Avg Acc={cl_metrics['avg_accuracy']:.4f}"
            )

            if wandb_run is not None:
                import wandb

                wandb.log({
                    "cl/bwt": cl_metrics["bwt"],
                    "cl/fwt": fwt,
                    "cl/forgetting": cl_metrics["forgetting"],
                    "cl/avg_accuracy": cl_metrics["avg_accuracy"],
                    "train_year": year,
                    "task_idx": task_idx,
                })

        # Buffer statistics
        stats = buffer.get_statistics(all_years=all_years, current_year=year)
        stats_dict = stats.to_dict()
        buffer_stats_history.append(stats_dict)

        logger.info(
            f"Buffer: size={stats.size:,}, "
            f"projects={len(stats.project_distribution)}, "
            f"temporal_coverage={stats.coverage:.1%}"
        )

        if wandb_run is not None:
            import wandb

            wandb.log({
                "buffer/size": stats.size,
                "buffer/project_count": len(stats.project_distribution),
                "buffer/temporal_coverage": stats.coverage,
                "buffer/total_seen": stats.total_seen,
                "train_year": year,
                "task_idx": task_idx,
            })

        # Save checkpoint (model + buffer state)
        checkpoint_path = checkpoint_dir / f"random_replay_k{buffer_size}_year{year}.pt"
        torch.save({
            "model_state_dict": model.state_dict(),
            "buffer_state": buffer.state_dict(),
            "year": year,
            "task_idx": task_idx,
            "train_loss": train_loss,
        }, checkpoint_path)
        logger.debug(f"Saved checkpoint to {checkpoint_path}")

    # ==========================================================================
    # Final Summary
    # ==========================================================================
    logger.info("=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 60)

    summary = accuracy_matrix.get_summary()

    # Final FWT
    final_fwt = fwt_history[-1] if fwt_history else 0.0

    print("\n" + "=" * 60)
    print(f"RANDOM REPLAY (k={buffer_size}) - RESULTS SUMMARY")
    print("=" * 60)
    print(f"\nTotal tasks: {len(tasks)}")
    print(f"Year range: {tasks[0].year} - {tasks[-1].year}")
    print(f"Buffer capacity: {buffer_size:,}")
    print(f"Final buffer size: {buffer.size:,}")
    print(f"\nFinal BWT: {summary['final_bwt']:.4f}")
    print(f"Final FWT: {final_fwt:.4f}")
    print(f"Final Forgetting Rate: {summary['final_forgetting']:.1%}")
    print(f"Final Avg Accuracy: {summary['final_avg_accuracy']:.4f}")

    print("\n" + "-" * 60)
    print("SUCCESS CRITERIA CHECK:")
    print("-" * 60)

    bwt_target = summary["final_bwt"] is not None and summary["final_bwt"] > -0.10
    fwt_target = final_fwt > 0.02
    avg_acc_target = (
        summary["final_avg_accuracy"] is not None
        and summary["final_avg_accuracy"] > 0.55
    )
    forgetting_target = (
        summary["final_forgetting"] is not None
        and summary["final_forgetting"] < 0.50
    )

    print(f"  {'✅' if bwt_target else '❌'} BWT > -0.10: {summary['final_bwt']:.4f}")
    print(f"  {'✅' if fwt_target else '❌'} FWT > 0.02: {final_fwt:.4f}")
    print(
        f"  {'✅' if avg_acc_target else '❌'} "
        f"Avg Accuracy > 0.55: {summary['final_avg_accuracy']:.4f}"
    )
    print(
        f"  {'✅' if forgetting_target else '❌'} "
        f"Forgetting < 50%: {summary['final_forgetting']:.1%}"
    )

    # Buffer quality checks
    final_stats = buffer.get_statistics(all_years=all_years, current_year=tasks[-1].year)
    n_projects = len(final_stats.project_distribution)
    temporal_coverage = final_stats.coverage

    print("\n" + "-" * 60)
    print("BUFFER QUALITY:")
    print("-" * 60)
    print(f"  {'✅' if n_projects == 12 else '❌'} All 12 projects represented: {n_projects}")
    print(
        f"  {'✅' if temporal_coverage >= 0.80 else '❌'} "
        f"Temporal coverage ≥80%: {temporal_coverage:.1%}"
    )

    # Age distribution check
    if final_stats.age_histogram:
        final_year_count = final_stats.age_histogram.get(0, 0)
        final_year_pct = final_year_count / buffer.size if buffer.size > 0 else 0
        print(
            f"  {'✅' if final_year_pct < 0.30 else '❌'} "
            f"Final year <30% of buffer: {final_year_pct:.1%}"
        )

    # ==========================================================================
    # Save Outputs
    # ==========================================================================
    logger.info("=" * 60)
    logger.info("SAVING OUTPUTS")
    logger.info("=" * 60)

    # Save temporal metrics
    metrics_path = metrics_dir / f"random_replay_temporal_metrics{run_suffix}.json"
    accuracy_matrix.save(metrics_path)

    # Save buffer analysis
    buffer_analysis = {
        "final_stats": final_stats.to_dict(),
        "history": buffer_stats_history,
    }
    buffer_path = metrics_dir / f"random_replay_buffer_analysis{run_suffix}.json"
    with open(buffer_path, "w") as f:
        json.dump(buffer_analysis, f, indent=2)
    logger.info(f"Saved buffer analysis to {buffer_path}")

    # Save full results
    results = {
        "method": "random_replay",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": {
            "hidden_dim": args.hidden_dim,
            "dropout": args.dropout,
            "learning_rate": args.lr,
            "batch_size": args.batch_size,
            "epochs_per_year": args.epochs_per_year,
            "weight_decay": args.weight_decay,
            "grad_clip": args.grad_clip,
            "buffer_size": buffer_size,
            "replay_ratio": args.replay_ratio,
        },
        "temporal_range": {
            "start_year": tasks[0].year,
            "end_year": tasks[-1].year,
            "n_tasks": len(tasks),
        },
        "summary": summary,
        "fwt_history": fwt_history,
        "final_fwt": final_fwt,
        "buffer_quality": {
            "final_size": buffer.size,
            "total_seen": buffer.total_seen,
            "n_projects": n_projects,
            "temporal_coverage": temporal_coverage,
        },
        "success_criteria": {
            "bwt_target_met": bwt_target,
            "fwt_target_met": fwt_target,
            "avg_acc_target_met": avg_acc_target,
            "forgetting_target_met": forgetting_target,
        },
        "per_year_forgetting": {
            str(y): f
            for y, f in accuracy_matrix.get_per_year_forgetting(tasks[-1].year).items()
        }
        if len(tasks) > 1
        else {},
        "bwt_history": accuracy_matrix.bwt_history,
        "forgetting_history": accuracy_matrix.forgetting_history,
        "avg_accuracy_history": accuracy_matrix.avg_accuracy_history,
    }

    results_path = metrics_dir / f"random_replay_results{run_suffix}.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved results to {results_path}")

    # Create visualizations
    create_buffer_visualization(
        buffer=buffer,
        all_years=all_years,
        current_year=tasks[-1].year,
        output_dir=figures_dir,
        prefix=f"random_replay_k{buffer_size}",
    )

    # Import visualization module for CL plots
    try:
        from cppr.training.visualization import create_all_visualizations

        create_all_visualizations(
            matrix=accuracy_matrix,
            output_dir=figures_dir,
            prefix=f"random_replay_k{buffer_size}",
        )
    except ImportError:
        logger.warning("Could not import visualization module")

    # Log final artifacts to W&B
    if wandb_run is not None:
        import wandb

        wandb.summary.update({
            "final_bwt": summary["final_bwt"],
            "final_fwt": final_fwt,
            "final_forgetting": summary["final_forgetting"],
            "final_avg_accuracy": summary["final_avg_accuracy"],
            "min_bwt": summary["min_bwt"],
            "max_forgetting": summary["max_forgetting"],
            "n_tasks": len(tasks),
            "buffer_size": buffer_size,
            "final_buffer_fill": buffer.size,
            "n_projects_in_buffer": n_projects,
            "temporal_coverage": temporal_coverage,
            "bwt_target_met": bwt_target,
            "fwt_target_met": fwt_target,
        })

        # Log artifacts
        wandb.save(str(metrics_path))
        wandb.save(str(results_path))
        wandb.save(str(buffer_path))

        # Log figures
        for fig_path in figures_dir.glob(f"random_replay_k{buffer_size}*.png"):
            wandb.log({fig_path.stem: wandb.Image(str(fig_path))})

        wandb.finish()
        logger.info("W&B run finished")

    print("\n" + "-" * 60)
    print("OUTPUTS:")
    print("-" * 60)
    print(f"  Checkpoints: {checkpoint_dir}/random_replay_k{buffer_size}_year*.pt")
    print(f"  Metrics: {metrics_path}")
    print(f"  Results: {results_path}")
    print(f"  Buffer Analysis: {buffer_path}")
    print(f"  Figures: {figures_dir}/")
    print("=" * 60 + "\n")

    return results


def run_ablation(args: argparse.Namespace) -> dict[int, dict[str, Any]]:
    """Run buffer size ablation experiments.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Dictionary mapping buffer_size to results.
    """
    buffer_sizes = [1000, 2500, 5000, 10000]
    ablation_results: dict[int, dict[str, Any]] = {}

    print("\n" + "=" * 60)
    print("BUFFER SIZE ABLATION")
    print("=" * 60)
    print(f"Buffer sizes: {buffer_sizes}")
    print("=" * 60 + "\n")

    for buffer_size in buffer_sizes:
        logger.info(f"Running ablation with buffer_size={buffer_size}")
        run_suffix = f"_k{buffer_size}"

        results = run_single_experiment(args, buffer_size, run_suffix)
        ablation_results[buffer_size] = results

    # Save ablation summary
    metrics_dir = Path(args.metrics_dir)
    ablation_summary = {
        "buffer_sizes": buffer_sizes,
        "results": {
            str(k): {
                "bwt": v["summary"]["final_bwt"],
                "fwt": v["final_fwt"],
                "avg_accuracy": v["summary"]["final_avg_accuracy"],
                "forgetting": v["summary"]["final_forgetting"],
            }
            for k, v in ablation_results.items()
        },
    }

    ablation_path = metrics_dir / "random_replay_ablation_summary.json"
    with open(ablation_path, "w") as f:
        json.dump(ablation_summary, f, indent=2)

    # Print comparison table
    print("\n" + "=" * 60)
    print("ABLATION SUMMARY")
    print("=" * 60)
    print(f"{'Buffer Size':>12} | {'BWT':>8} | {'FWT':>8} | {'Avg Acc':>8} | {'Forgetting':>10}")
    print("-" * 60)
    for k, v in sorted(ablation_results.items()):
        print(
            f"{k:>12,} | "
            f"{v['summary']['final_bwt']:>8.4f} | "
            f"{v['final_fwt']:>8.4f} | "
            f"{v['summary']['final_avg_accuracy']:>8.4f} | "
            f"{v['summary']['final_forgetting']:>9.1%}"
        )
    print("=" * 60 + "\n")

    return ablation_results


def main() -> int:
    """Main entry point."""
    args = parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if args.ablation:
        run_ablation(args)
    else:
        run_single_experiment(args, args.buffer_size, "")

    return 0


if __name__ == "__main__":
    sys.exit(main())
