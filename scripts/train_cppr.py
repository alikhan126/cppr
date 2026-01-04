#!/usr/bin/env python
"""Train CPPR (Code-Proximity Prioritized Replay) Model.

CPPR-26: Full 17-Year CPPR Evaluation

This script implements the CPPR algorithm for continual learning.
CPPR extends Random Replay with code-proximity weighted sampling:
instead of uniform random sampling from the replay buffer, it
prioritizes examples with similar code signals to the current batch.

Key difference from Random Replay (CPPR-20):
- Random Replay: uniform sampling from buffer
- CPPR: weighted sampling based on Jaccard similarity of code file paths

Architecture: Same MLP as baselines (384 -> 256 -> 12 with dropout).
Hyperparameters: Match Random Replay for fair comparison.

Usage:
    # Full training with W&B
    uv run python scripts/train_cppr.py

    # Without W&B logging
    uv run python scripts/train_cppr.py --no-wandb

    # Quick test (first 3 years only)
    uv run python scripts/train_cppr.py --quick --no-wandb

    # Custom beta (code proximity weight)
    uv run python scripts/train_cppr.py --beta 0.5

Expected Results:
    - Accuracy > 80.5% (improvement over Random Replay's 80.2%)
    - BWT > -0.06 (improvement over Random Replay's -0.072)
    - Forgetting < 9% (improvement over Random Replay's 9.8%)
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
from scipy import sparse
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
from cppr.training.cppr_buffer import CPPRBuffer, create_cppr_mixed_batch
from cppr.training.metrics import compute_metrics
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
DEFAULT_METRICS_DIR = "data/artifacts/cppr"
DEFAULT_FIGURES_DIR = "reports/figures/cppr"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train CPPR (Code-Proximity Prioritized Replay) - CPPR-26",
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

    # Model hyperparameters (MUST match baselines)
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=256,
        help="Hidden layer dimension",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.3,
        help="Dropout probability",
    )

    # Training hyperparameters (MUST match baselines)
    parser.add_argument(
        "--lr",
        type=float,
        default=0.001,
        help="Learning rate",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size",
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
        help="Weight decay",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help="Gradient clipping max norm",
    )

    # CPPR-specific settings
    parser.add_argument(
        "--buffer-size",
        type=int,
        default=5000,
        help="Replay buffer capacity",
    )
    parser.add_argument(
        "--replay-ratio",
        type=float,
        default=0.5,
        help="Fraction of batch from replay buffer",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.3,
        help="Code proximity weight (0=uniform, 1=pure similarity)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Softmax temperature for similarity weighting",
    )
    parser.add_argument(
        "--similarity-metric",
        type=str,
        choices=["jaccard", "cosine"],
        default="jaccard",
        help="Similarity metric for code proximity",
    )
    parser.add_argument(
        "--age-bias",
        type=float,
        default=1.0,
        help="Age-weighted eviction exponent (0=uniform, 1=linear, 2=quadratic protection)",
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
        help="Random seed",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device (auto-detected if not provided)",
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
        help="Quick test mode: first 3 years only",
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


def load_code_sets(feature_dir: str | Path) -> list[set[int]]:
    """Load code signals and convert to sets for each issue.

    Args:
        feature_dir: Directory containing code signal artifacts.

    Returns:
        List of code sets (one per issue).
    """
    feature_path = Path(feature_dir)
    signals_path = feature_path / "code_signals_bm25.npz"

    logger.info(f"Loading code signals from {signals_path}")
    signals = sparse.load_npz(signals_path)

    if not isinstance(signals, sparse.csr_matrix):
        signals = signals.tocsr()

    n_issues = signals.shape[0]
    logger.info(f"Converting {n_issues:,} sparse vectors to sets...")

    code_sets: list[set[int]] = []
    for i in range(n_issues):
        row = signals.getrow(i)
        code_sets.append(set(row.indices.tolist()))

    n_with_code = sum(1 for s in code_sets if len(s) > 0)
    logger.info(
        f"Code sets ready: {n_with_code:,}/{n_issues:,} have code "
        f"({100*n_with_code/n_issues:.1f}%)"
    )

    return code_sets


def train_on_year_with_cppr(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    buffer: CPPRBuffer,
    code_sets: list[set[int]],
    train_indices: list[int],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_epochs: int,
    grad_clip: float,
    year: int,
    replay_ratio: float = 0.5,
) -> tuple[float, int, dict[str, float]]:
    """Train model on a single year's data with CPPR.

    Args:
        model: The model to train.
        train_loader: DataLoader for this year's training data.
        buffer: CPPRBuffer for replay.
        code_sets: All code sets (indexed by issue idx).
        train_indices: Indices of training issues for this year.
        criterion: Loss function.
        optimizer: Optimizer.
        device: Device to use.
        num_epochs: Number of epochs.
        grad_clip: Gradient clipping max norm.
        year: Current training year.
        replay_ratio: Fraction of batch from replay.

    Returns:
        Tuple of (final_loss, examples_added, cppr_stats).
    """
    model.train()
    final_epoch_loss = 0.0
    total_added = 0

    # Track CPPR-specific metrics
    all_avg_similarities: list[float] = []

    # Create index mapping for this year's data
    batch_start_idx = 0

    for epoch in range(num_epochs):
        total_loss = 0.0
        num_batches = 0
        batch_start_idx = 0  # Reset for each epoch

        pbar = tqdm(
            train_loader,
            desc=f"Year {year} Epoch {epoch + 1}/{num_epochs}",
            leave=False,
        )

        for batch in pbar:
            text = batch["text"].to(device)
            labels = batch["label"].to(device)
            batch_size = text.shape[0]

            # Get code sets for current batch
            batch_end_idx = min(batch_start_idx + batch_size, len(train_indices))
            batch_indices = train_indices[batch_start_idx:batch_end_idx]
            current_code_sets = [code_sets[idx] for idx in batch_indices]
            batch_start_idx = batch_end_idx

            # Add current examples to buffer BEFORE training
            for i in range(batch_size):
                if i < len(batch_indices):
                    issue_idx = batch_indices[i]
                    added = buffer.add(
                        text=text[i].cpu(),
                        label=int(labels[i].cpu().item()),
                        code_set=code_sets[issue_idx],
                        project=batch.get("project", [None] * batch_size)[i]
                        if "project" in batch
                        else None,
                        timestamp=year,
                    )
                    if added:
                        total_added += 1

            # Create mixed batch with CPPR sampling
            mixed_text, mixed_labels = create_cppr_mixed_batch(
                current_text=text,
                current_labels=labels,
                current_code_sets=current_code_sets,
                buffer=buffer,
                replay_ratio=replay_ratio,
                device=device,
            )

            # Track CPPR stats
            stats = buffer.get_last_sampling_stats()
            if stats is not None:
                all_avg_similarities.append(stats.avg_similarity)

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

    # Aggregate CPPR stats (filter out NaN values)
    valid_similarities = [s for s in all_avg_similarities if not np.isnan(s)]
    cppr_stats = {
        "avg_similarity_sampled": float(np.mean(valid_similarities)) if valid_similarities else 0.0,
        "n_samples": len(all_avg_similarities),
    }

    return final_epoch_loss, total_added, cppr_stats


@torch.no_grad()
def evaluate_on_year(
    model: nn.Module,
    test_loader: torch.utils.data.DataLoader,
    device: torch.device,
    class_names: list[str],
) -> dict[str, Any]:
    """Evaluate model on a test set."""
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


def main() -> int:
    """Main entry point."""
    args = parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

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
    # Load Code Features
    # ==========================================================================
    logger.info("=" * 60)
    logger.info("LOADING CODE FEATURES")
    logger.info("=" * 60)

    code_sets = load_code_sets(args.feature_dir)

    # ==========================================================================
    # Generate Temporal Tasks
    # ==========================================================================
    logger.info("=" * 60)
    logger.info(f"CPPR TRAINING: beta={args.beta}, temperature={args.temperature}")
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
    tasks_path = metrics_dir / "temporal_tasks.json"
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

    # Initialize CPPR buffer with age-weighted eviction (CPPR-29)
    buffer = CPPRBuffer(
        capacity=args.buffer_size,
        feature_dim=384,
        beta=args.beta,
        temperature=args.temperature,
        similarity_metric=args.similarity_metric,
        age_bias=args.age_bias,
        device="cpu",
    )
    logger.info(
        f"CPPR buffer: capacity={args.buffer_size}, beta={args.beta}, age_bias={args.age_bias}"
    )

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
                or f"cppr-beta{args.beta}-agebias{args.age_bias}-{timestamp}"
            )

            wandb_run = wandb.init(
                project=args.wandb_project,
                name=run_name,
                config={
                    "method": "cppr",
                    "hidden_dim": args.hidden_dim,
                    "dropout": args.dropout,
                    "learning_rate": args.lr,
                    "batch_size": args.batch_size,
                    "epochs_per_year": args.epochs_per_year,
                    "weight_decay": args.weight_decay,
                    "grad_clip": args.grad_clip,
                    "buffer_size": args.buffer_size,
                    "replay_ratio": args.replay_ratio,
                    "beta": args.beta,
                    "temperature": args.temperature,
                    "similarity_metric": args.similarity_metric,
                    "age_bias": args.age_bias,
                    "start_year": args.start_year,
                    "end_year": end_year,
                    "n_tasks": len(tasks),
                    "seed": args.seed,
                    "device": str(device),
                },
                tags=["cppr", "continual-learning", "seoss12", "age-weighted"],
            )
            logger.info(f"W&B initialized: {wandb.run.url if wandb.run else 'N/A'}")

        except Exception as e:
            logger.warning(f"W&B initialization failed: {e}")
            wandb_run = None

    # ==========================================================================
    # Temporal Training Loop with CPPR
    # ==========================================================================
    logger.info("=" * 60)
    logger.info("STARTING TEMPORAL TRAINING WITH CPPR")
    logger.info("=" * 60)

    accuracy_matrix = TemporalAccuracyMatrix(
        first_year=tasks[0].year,
        last_year=tasks[-1].year,
    )

    buffer_stats_history: list[dict[str, Any]] = []
    cppr_stats_history: list[dict[str, float]] = []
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

        # Train on this year with CPPR
        train_loss, added_to_buffer, cppr_stats = train_on_year_with_cppr(
            model=model,
            train_loader=train_loader,
            buffer=buffer,
            code_sets=code_sets,
            train_indices=task.train_indices,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            num_epochs=args.epochs_per_year,
            grad_clip=args.grad_clip,
            year=year,
            replay_ratio=args.replay_ratio,
        )

        cppr_stats_history.append(cppr_stats)

        logger.info(
            f"Year {year} complete: loss={train_loss:.4f}, "
            f"added={added_to_buffer:,}, buffer={buffer.size:,}, "
            f"avg_sim={cppr_stats['avg_similarity_sampled']:.4f}"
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
                    "cppr/avg_similarity_sampled": cppr_stats["avg_similarity_sampled"],
                    "train_year": year,
                    "task_idx": task_idx,
                })

        # Buffer statistics
        stats = buffer.get_statistics(all_years=all_years, current_year=year)
        stats_dict = stats.to_dict()

        # Add code coverage stats
        code_stats = buffer.get_code_coverage_stats()
        stats_dict.update(code_stats)
        buffer_stats_history.append(stats_dict)

        logger.info(
            f"Buffer: size={stats.size:,}, "
            f"projects={len(stats.project_distribution)}, "
            f"temporal_coverage={stats.coverage:.1%}, "
            f"code_coverage={code_stats['pct_with_code']:.1%}"
        )

        if wandb_run is not None:
            import wandb

            wandb.log({
                "buffer/size": stats.size,
                "buffer/project_count": len(stats.project_distribution),
                "buffer/temporal_coverage": stats.coverage,
                "buffer/code_coverage": code_stats["pct_with_code"],
                "buffer/total_seen": stats.total_seen,
                "train_year": year,
                "task_idx": task_idx,
            })

        # Save checkpoint
        checkpoint_path = checkpoint_dir / f"cppr_beta{args.beta}_year{year}.pt"
        torch.save({
            "model_state_dict": model.state_dict(),
            "buffer_state": buffer.state_dict(),
            "year": year,
            "task_idx": task_idx,
            "train_loss": train_loss,
            "cppr_stats": cppr_stats,
        }, checkpoint_path)
        logger.debug(f"Saved checkpoint to {checkpoint_path}")

    # ==========================================================================
    # Final Summary
    # ==========================================================================
    logger.info("=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 60)

    summary = accuracy_matrix.get_summary()
    final_fwt = fwt_history[-1] if fwt_history else 0.0

    print("\n" + "=" * 60)
    print(f"CPPR (beta={args.beta}) - RESULTS SUMMARY")
    print("=" * 60)
    print(f"\nTotal tasks: {len(tasks)}")
    print(f"Year range: {tasks[0].year} - {tasks[-1].year}")
    print(f"Buffer capacity: {args.buffer_size:,}")
    print(f"Final buffer size: {buffer.size:,}")
    print(f"Beta (code weight): {args.beta}")
    print(f"\nFinal BWT: {summary['final_bwt']:.4f}")
    print(f"Final FWT: {final_fwt:.4f}")
    print(f"Final Forgetting Rate: {summary['final_forgetting']:.1%}")
    print(f"Final Avg Accuracy: {summary['final_avg_accuracy']:.4f}")

    print("\n" + "-" * 60)
    print("SUCCESS CRITERIA CHECK (vs Random Replay baseline):")
    print("-" * 60)

    # Random Replay baseline values for comparison
    baseline_acc = 0.802
    baseline_bwt = -0.072
    baseline_forgetting = 0.098

    acc_improved = summary["final_avg_accuracy"] is not None and summary["final_avg_accuracy"] > baseline_acc
    bwt_improved = summary["final_bwt"] is not None and summary["final_bwt"] > baseline_bwt
    forgetting_improved = summary["final_forgetting"] is not None and summary["final_forgetting"] < baseline_forgetting

    print(f"  {'✅' if acc_improved else '❌'} Accuracy > {baseline_acc:.1%}: {summary['final_avg_accuracy']:.4f}")
    print(f"  {'✅' if bwt_improved else '❌'} BWT > {baseline_bwt:.3f}: {summary['final_bwt']:.4f}")
    print(f"  {'✅' if forgetting_improved else '❌'} Forgetting < {baseline_forgetting:.1%}: {summary['final_forgetting']:.1%}")

    # Code coverage stats
    final_code_stats = buffer.get_code_coverage_stats()
    print("\n" + "-" * 60)
    print("CPPR-SPECIFIC METRICS:")
    print("-" * 60)
    print(f"  Buffer code coverage: {final_code_stats['pct_with_code']:.1%}")
    print(f"  Avg code set size: {final_code_stats['avg_code_set_size']:.1f}")
    if cppr_stats_history:
        all_sims = [s["avg_similarity_sampled"] for s in cppr_stats_history]
        valid_sims = [s for s in all_sims if not np.isnan(s)]
        avg_sim = np.mean(valid_sims) if valid_sims else 0.0
        print(f"  Avg similarity sampled: {avg_sim:.4f}")

    # ==========================================================================
    # Save Outputs
    # ==========================================================================
    logger.info("=" * 60)
    logger.info("SAVING OUTPUTS")
    logger.info("=" * 60)

    # Save temporal metrics
    metrics_path = metrics_dir / "cppr_temporal_metrics.json"
    accuracy_matrix.save(metrics_path)

    # Save buffer analysis
    buffer_analysis = {
        "final_stats": buffer.get_statistics(all_years=all_years, current_year=tasks[-1].year).to_dict(),
        "code_coverage": final_code_stats,
        "history": buffer_stats_history,
    }
    buffer_path = metrics_dir / "cppr_buffer_analysis.json"
    with open(buffer_path, "w") as f:
        json.dump(buffer_analysis, f, indent=2)
    logger.info(f"Saved buffer analysis to {buffer_path}")

    # Save full results
    results = {
        "method": "cppr",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": {
            "hidden_dim": args.hidden_dim,
            "dropout": args.dropout,
            "learning_rate": args.lr,
            "batch_size": args.batch_size,
            "epochs_per_year": args.epochs_per_year,
            "weight_decay": args.weight_decay,
            "grad_clip": args.grad_clip,
            "buffer_size": args.buffer_size,
            "replay_ratio": args.replay_ratio,
            "beta": args.beta,
            "temperature": args.temperature,
            "similarity_metric": args.similarity_metric,
            "age_bias": args.age_bias,
        },
        "temporal_range": {
            "start_year": tasks[0].year,
            "end_year": tasks[-1].year,
            "n_tasks": len(tasks),
        },
        "summary": summary,
        "fwt_history": fwt_history,
        "final_fwt": final_fwt,
        "cppr_stats": {
            "avg_similarity_overall": float(np.nanmean([s["avg_similarity_sampled"] for s in cppr_stats_history])) if cppr_stats_history else 0.0,
            "history": cppr_stats_history,
        },
        "buffer_quality": {
            "final_size": buffer.size,
            "total_seen": buffer.total_seen,
            "n_projects": len(buffer.get_statistics().project_distribution),
            "code_coverage": final_code_stats,
        },
        "vs_baseline": {
            "random_replay_accuracy": baseline_acc,
            "random_replay_bwt": baseline_bwt,
            "random_replay_forgetting": baseline_forgetting,
            "accuracy_improved": acc_improved,
            "bwt_improved": bwt_improved,
            "forgetting_improved": forgetting_improved,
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

    results_path = metrics_dir / "cppr_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved results to {results_path}")

    # Create visualizations
    try:
        from cppr.training.visualization import create_all_visualizations

        create_all_visualizations(
            matrix=accuracy_matrix,
            output_dir=figures_dir,
            prefix=f"cppr_beta{args.beta}",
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
            "buffer_size": args.buffer_size,
            "beta": args.beta,
            "final_buffer_fill": buffer.size,
            "code_coverage": final_code_stats["pct_with_code"],
            "vs_baseline_improved": acc_improved and bwt_improved,
        })

        # Log artifacts
        wandb.save(str(metrics_path))
        wandb.save(str(results_path))
        wandb.save(str(buffer_path))

        # Log figures
        for fig_path in figures_dir.glob(f"cppr_beta{args.beta}*.png"):
            wandb.log({fig_path.stem: wandb.Image(str(fig_path))})

        wandb.finish()
        logger.info("W&B run finished")

    print("\n" + "-" * 60)
    print("OUTPUTS:")
    print("-" * 60)
    print(f"  Checkpoints: {checkpoint_dir}/cppr_beta{args.beta}_year*.pt")
    print(f"  Metrics: {metrics_path}")
    print(f"  Results: {results_path}")
    print(f"  Buffer Analysis: {buffer_path}")
    print(f"  Figures: {figures_dir}/")
    print("=" * 60 + "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
