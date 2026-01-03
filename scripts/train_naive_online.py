#!/usr/bin/env python
"""Train Naive Online Fine-Tuning Baseline.

CPPR-19: Naive Online Fine-Tuning Baseline

This script implements naive continual learning without any forgetting
mitigation (no replay, no EWC, no distillation). It demonstrates
catastrophic forgetting as the model continuously adapts to new temporal
windows (years) of incident data.

The goal is to establish a clear lower bound that all continual learning
methods must outperform on BWT and forgetting rate.

Architecture: Same MLP as CPPR-18 (384 -> 256 -> 12 with dropout).
Hyperparameters: Reused from CPPR-18 for fair comparison.

Usage:
    # Full training with W&B
    uv run python scripts/train_naive_online.py

    # Without W&B logging
    uv run python scripts/train_naive_online.py --no-wandb

    # Quick test (first 3 years only)
    uv run python scripts/train_naive_online.py --quick --no-wandb

    # Custom year range
    uv run python scripts/train_naive_online.py --start-year 2010 --end-year 2017

Expected Results:
    - BWT < -0.15 by final year (significant negative backward transfer)
    - Forgetting rate > 20% on early years
    - Strong recency bias (recent years perform well, early years poorly)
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
from cppr.training.continual_metrics import TemporalAccuracyMatrix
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

# Default paths (consistent with CPPR-18)
DEFAULT_PROCESSED_DIR = "data/processed/seoss12"
DEFAULT_FEATURE_DIR = "data/features/seoss12"
DEFAULT_CLASS_WEIGHTS_PATH = "data/features/seoss12/class_weights.json"
DEFAULT_CHECKPOINT_DIR = "models/checkpoints"
DEFAULT_METRICS_DIR = "data/artifacts/naive_online"
DEFAULT_FIGURES_DIR = "reports/figures/naive_online"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train Naive Online Fine-Tuning Baseline (CPPR-19)",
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

    # Model hyperparameters (MUST match CPPR-18)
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

    # Training hyperparameters (MUST match CPPR-18)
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
        help="Epochs per year (5 for realistic forgetting)",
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


def train_on_year(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_epochs: int,
    grad_clip: float,
    year: int,
) -> float:
    """Train model on a single year's data.

    Args:
        model: The model to train.
        train_loader: DataLoader for this year's training data.
        criterion: Loss function.
        optimizer: Optimizer.
        device: Device to use.
        num_epochs: Number of epochs to train.
        grad_clip: Gradient clipping max norm.
        year: Year being trained (for logging).

    Returns:
        Average training loss for the final epoch.
    """
    model.train()
    final_epoch_loss = 0.0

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

            optimizer.zero_grad()
            logits = model(text)
            loss = criterion(logits, labels)

            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

            optimizer.step()

            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_loss = total_loss / max(num_batches, 1)
        final_epoch_loss = avg_loss

        logger.debug(f"Year {year} Epoch {epoch + 1}: loss = {avg_loss:.4f}")

    return final_epoch_loss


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


def create_forgetting_visualization(
    matrix: TemporalAccuracyMatrix,
    output_path: Path,
) -> None:
    """Create forgetting curve visualization.

    Args:
        matrix: Temporal accuracy matrix.
        output_path: Path to save figure.
    """
    try:
        import matplotlib.pyplot as plt

        # Get accuracy trajectories for selected test years
        test_years = sorted({ty for _, ty in matrix.accuracy})

        # Select representative years to plot
        if len(test_years) > 5:
            selected = [
                test_years[0],  # First
                test_years[len(test_years) // 3],
                test_years[2 * len(test_years) // 3],
                test_years[-1],  # Last
            ]
        else:
            selected = test_years[:4]

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Plot 1: Accuracy trajectories
        ax1 = axes[0]
        for test_year in selected:
            trajectory = matrix.get_accuracy_trajectory(test_year)
            if trajectory:
                years, accs = zip(*trajectory, strict=False)
                ax1.plot(years, accs, marker="o", label=f"Test Year {test_year}")

        ax1.set_xlabel("Training Year")
        ax1.set_ylabel("Accuracy")
        ax1.set_title("Accuracy Trajectories (Forgetting Curves)")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Plot 2: BWT over time
        ax2 = axes[1]
        train_years = sorted({ty for ty, _ in matrix.accuracy})
        bwt_values = []
        for year in train_years[1:]:  # Skip first year
            bwt = matrix.compute_bwt(year)
            bwt_values.append((year, bwt))

        if bwt_values:
            years, bwts = zip(*bwt_values, strict=False)
            ax2.plot(years, bwts, marker="s", color="red", linewidth=2)
            ax2.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
            ax2.axhline(y=-0.15, color="orange", linestyle="--", alpha=0.5, label="Target: -0.15")

        ax2.set_xlabel("Training Year")
        ax2.set_ylabel("Backward Transfer (BWT)")
        ax2.set_title("BWT Over Time (Negative = Forgetting)")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()

        logger.info(f"Saved forgetting visualization to {output_path}")

    except ImportError:
        logger.warning("matplotlib not available, skipping visualization")


def main() -> int:
    """Main training function."""
    args = parse_args()

    # Set logging level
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
    # Generate Temporal Tasks
    # ==========================================================================
    logger.info("=" * 60)
    logger.info("GENERATING TEMPORAL TASKS")
    logger.info("=" * 60)

    # Adjust year range for quick mode
    end_year = args.end_year
    if args.quick:
        # Use only first 3 years with enough data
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

    # ==========================================================================
    # Load Features and Class Weights
    # ==========================================================================
    logger.info("=" * 60)
    logger.info("LOADING FEATURES")
    logger.info("=" * 60)

    feature_path = Path(args.feature_dir)

    # Pre-load features for efficiency
    text_embeddings = np.load(feature_path / "text_embeddings.npy")
    logger.info(f"Text embeddings shape: {text_embeddings.shape}")

    # Load labels - try multiple locations
    splits_dir = feature_path.parent.parent / "splits" / "seoss12"
    if (splits_dir / "labels.npy").exists():
        labels = np.load(splits_dir / "labels.npy")
        logger.info(f"Labels loaded from {splits_dir / 'labels.npy'}")
    elif (feature_path / "labels.npy").exists():
        labels = np.load(feature_path / "labels.npy")
        logger.info(f"Labels loaded from {feature_path / 'labels.npy'}")
    else:
        raise FileNotFoundError(
            f"Labels not found in {splits_dir} or {feature_path}. "
            "Please ensure labels.npy exists."
        )
    logger.info(f"Labels shape: {labels.shape}")

    # Load class weights
    class_weights = load_class_weights(args.class_weights_path, device=device)
    logger.info(f"Class weights shape: {class_weights.shape}")

    # ==========================================================================
    # Create Model, Optimizer, Loss
    # ==========================================================================
    logger.info("=" * 60)
    logger.info("CREATING MODEL")
    logger.info("=" * 60)

    model = StaticBERTClassifier(
        input_dim=384,
        hidden_dim=args.hidden_dim,
        num_classes=12,
        dropout=args.dropout,
    )
    model = model.to(device)
    logger.info(f"Model: {model}")
    logger.info(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Optimizer: Adam as per ticket spec
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # Loss: Weighted cross-entropy
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Class names for metrics
    class_names = [LABEL_VOCAB_INV[i] for i in range(12)]

    # ==========================================================================
    # Initialize W&B
    # ==========================================================================
    wandb_run = None
    if not args.no_wandb:
        try:
            import wandb

            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
            run_name = args.wandb_run_name or f"naive-online-{timestamp}"

            wandb_run = wandb.init(
                project=args.wandb_project,
                name=run_name,
                config={
                    "method": "naive_online",
                    "hidden_dim": args.hidden_dim,
                    "dropout": args.dropout,
                    "learning_rate": args.lr,
                    "batch_size": args.batch_size,
                    "epochs_per_year": args.epochs_per_year,
                    "weight_decay": args.weight_decay,
                    "grad_clip": args.grad_clip,
                    "start_year": args.start_year,
                    "end_year": end_year,
                    "n_tasks": len(tasks),
                    "seed": args.seed,
                    "device": str(device),
                },
                tags=["baseline", "naive-online", "continual-learning", "seoss12"],
            )
            logger.info(f"W&B initialized: {wandb.run.url if wandb.run else 'N/A'}")

        except Exception as e:
            logger.warning(f"W&B initialization failed: {e}")
            wandb_run = None

    # ==========================================================================
    # Temporal Training Loop
    # ==========================================================================
    logger.info("=" * 60)
    logger.info("STARTING TEMPORAL TRAINING")
    logger.info("=" * 60)

    accuracy_matrix = TemporalAccuracyMatrix(
        first_year=tasks[0].year,
        last_year=tasks[-1].year,
    )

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

        logger.info(f"Training on {len(task.train_indices):,} samples")

        # Train on this year
        train_loss = train_on_year(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            num_epochs=args.epochs_per_year,
            grad_clip=args.grad_clip,
            year=year,
        )

        logger.info(f"Year {year} training complete, final loss: {train_loss:.4f}")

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

            # Record in matrix
            accuracy_matrix.record(year, test_year, accuracy)

            logger.info(
                f"  Test year {test_year}: "
                f"acc={accuracy:.4f}, "
                f"macro_f1={metrics['macro_f1']:.4f}"
            )

            # Log to W&B
            if wandb_run is not None:
                import wandb

                wandb.log({
                    f"accuracy/train{year}_test{test_year}": accuracy,
                    f"macro_f1/train{year}_test{test_year}": metrics["macro_f1"],
                    "train_year": year,
                    "task_idx": task_idx,
                })

        # Compute and log continual learning metrics
        if task_idx > 0:
            cl_metrics = accuracy_matrix.update_step(year)

            logger.info(
                f"CL Metrics: "
                f"BWT={cl_metrics['bwt']:.4f}, "
                f"Forgetting={cl_metrics['forgetting']:.1%}, "
                f"Avg Acc={cl_metrics['avg_accuracy']:.4f}"
            )

            if wandb_run is not None:
                import wandb

                wandb.log({
                    "cl/bwt": cl_metrics["bwt"],
                    "cl/forgetting": cl_metrics["forgetting"],
                    "cl/avg_accuracy": cl_metrics["avg_accuracy"],
                    "train_year": year,
                    "task_idx": task_idx,
                })

        # Save checkpoint
        checkpoint_path = checkpoint_dir / f"naive_online_year{year}.pt"
        torch.save({
            "model_state_dict": model.state_dict(),
            "year": year,
            "task_idx": task_idx,
            "train_loss": train_loss,
        }, checkpoint_path)
        logger.info(f"Saved checkpoint to {checkpoint_path}")

    # ==========================================================================
    # Final Summary
    # ==========================================================================
    logger.info("=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 60)

    summary = accuracy_matrix.get_summary()

    print("\n" + "=" * 60)
    print("NAIVE ONLINE FINE-TUNING - RESULTS SUMMARY")
    print("=" * 60)
    print(f"\nTotal tasks: {len(tasks)}")
    print(f"Year range: {tasks[0].year} - {tasks[-1].year}")
    print(f"\nFinal BWT: {summary['final_bwt']:.4f}")
    print(f"Final Forgetting Rate: {summary['final_forgetting']:.1%}")
    print(f"Final Avg Accuracy: {summary['final_avg_accuracy']:.4f}")
    print(f"\nMin BWT (worst): {summary['min_bwt']:.4f}")
    print(f"Max Forgetting: {summary['max_forgetting']:.1%}")

    print("\n" + "-" * 60)
    print("SUCCESS CRITERIA CHECK:")
    print("-" * 60)

    # Check success criteria from ticket
    bwt_target = summary["final_bwt"] is not None and summary["final_bwt"] < -0.15
    forgetting_target = (
        summary["final_forgetting"] is not None and summary["final_forgetting"] > 0.20
    )

    print(f"  {'✅' if bwt_target else '❌'} BWT < -0.15: {summary['final_bwt']:.4f}")
    print(
        f"  {'✅' if forgetting_target else '❌'} "
        f"Forgetting > 20%: {summary['final_forgetting']:.1%}"
    )

    # Per-year forgetting breakdown
    if len(tasks) > 1:
        final_year = tasks[-1].year
        per_year_forgetting = accuracy_matrix.get_per_year_forgetting(final_year)

        print("\n" + "-" * 60)
        print("PER-YEAR FORGETTING:")
        print("-" * 60)
        for y, forg in sorted(per_year_forgetting.items()):
            status = "🔴" if forg > 0.5 else ("🟡" if forg > 0.2 else "🟢")
            print(f"  {status} Year {y}: {forg:.1%}")

    # ==========================================================================
    # Save Outputs
    # ==========================================================================
    logger.info("=" * 60)
    logger.info("SAVING OUTPUTS")
    logger.info("=" * 60)

    # Save temporal metrics
    metrics_path = metrics_dir / "naive_online_temporal_metrics.json"
    accuracy_matrix.save(metrics_path)

    # Save full results
    results = {
        "method": "naive_online",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": {
            "hidden_dim": args.hidden_dim,
            "dropout": args.dropout,
            "learning_rate": args.lr,
            "batch_size": args.batch_size,
            "epochs_per_year": args.epochs_per_year,
            "weight_decay": args.weight_decay,
            "grad_clip": args.grad_clip,
        },
        "temporal_range": {
            "start_year": tasks[0].year,
            "end_year": tasks[-1].year,
            "n_tasks": len(tasks),
        },
        "summary": summary,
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

    results_path = metrics_dir / "naive_online_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved results to {results_path}")

    # Create visualizations
    fig_path = figures_dir / "naive_online_forgetting_curves.png"
    create_forgetting_visualization(accuracy_matrix, fig_path)

    # Log final artifacts to W&B
    if wandb_run is not None:
        import wandb

        wandb.summary.update({
            "final_bwt": summary["final_bwt"],
            "final_forgetting": summary["final_forgetting"],
            "final_avg_accuracy": summary["final_avg_accuracy"],
            "min_bwt": summary["min_bwt"],
            "max_forgetting": summary["max_forgetting"],
            "n_tasks": len(tasks),
            "bwt_target_met": bwt_target,
            "forgetting_target_met": forgetting_target,
        })

        # Log artifacts
        wandb.save(str(metrics_path))
        wandb.save(str(results_path))
        if fig_path.exists():
            wandb.log({"forgetting_curves": wandb.Image(str(fig_path))})

        wandb.finish()
        logger.info("W&B run finished")

    print("\n" + "-" * 60)
    print("OUTPUTS:")
    print("-" * 60)
    print(f"  Checkpoints: {checkpoint_dir}/naive_online_year*.pt")
    print(f"  Metrics: {metrics_path}")
    print(f"  Results: {results_path}")
    print(f"  Figures: {fig_path}")
    print("=" * 60 + "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
