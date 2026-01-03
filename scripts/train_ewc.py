#!/usr/bin/env python
"""Train Elastic Weight Consolidation (EWC) Baseline.

CPPR-21: Elastic Weight Consolidation Baseline

This script implements EWC as a regularization-based continual learning baseline
that mitigates catastrophic forgetting by adding a quadratic penalty on changes
to parameters deemed important for past tasks.

Architecture: Same MLP as CPPR-18/19/20 (384 -> 256 -> 12 with dropout).
Hyperparameters: Identical to CPPR-18/19/20 for fair comparison.

The key difference from CPPR-19 (Naive Online):
- Computes diagonal Fisher Information Matrix after each task
- Adds EWC penalty: L_EWC = (λ/2) * Σ_i F_i * (θ_i - θ*_i)²
- Uses Online EWC for memory-efficient Fisher consolidation

Expected Results:
    - BWT > -0.15 (better than naive ~-0.20, may be worse than Random Replay)
    - FWT > 0.01 (some forward transfer)
    - Average accuracy > 0.50
    - No replay buffer needed (pure regularization approach)

Usage:
    # Full training with W&B
    uv run python scripts/train_ewc.py

    # Without W&B logging
    uv run python scripts/train_ewc.py --no-wandb

    # Quick test (first 3 years only)
    uv run python scripts/train_ewc.py --quick --no-wandb

    # Custom lambda
    uv run python scripts/train_ewc.py --lambda-ewc 5000

    # Lambda ablation
    uv run python scripts/train_ewc.py --ablation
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
from cppr.training.ewc import (
    EWCState,
    analyze_fisher,
    consolidate_ewc_state,
    create_ewc_state_from_model,
    ewc_penalty,
    save_ewc_state,
)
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

# Default paths (consistent with CPPR-18/19/20)
DEFAULT_PROCESSED_DIR = "data/processed/seoss12"
DEFAULT_FEATURE_DIR = "data/features/seoss12"
DEFAULT_CLASS_WEIGHTS_PATH = "data/features/seoss12/class_weights.json"
DEFAULT_CHECKPOINT_DIR = "models/checkpoints"
DEFAULT_METRICS_DIR = "data/artifacts/ewc"
DEFAULT_FIGURES_DIR = "reports/figures/ewc"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train Elastic Weight Consolidation Baseline (CPPR-21)",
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

    # Model hyperparameters (MUST match CPPR-18/19/20)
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

    # Training hyperparameters (MUST match CPPR-18/19/20)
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

    # EWC-specific settings
    parser.add_argument(
        "--lambda-ewc",
        type=float,
        default=1000.0,
        help="EWC regularization strength (λ)",
    )
    parser.add_argument(
        "--fisher-max-batches",
        type=int,
        default=64,
        help="Maximum batches for Fisher computation (None = all)",
    )
    parser.add_argument(
        "--fisher-gamma",
        type=float,
        default=1.0,
        help="Decay factor for Online EWC Fisher consolidation",
    )
    parser.add_argument(
        "--use-batched-fisher",
        action="store_true",
        default=True,
        help="Use faster batched Fisher computation",
    )
    parser.add_argument(
        "--no-batched-fisher",
        action="store_true",
        help="Use per-sample Fisher computation (slower but more accurate)",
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
        help="Run lambda ablation (λ ∈ {100, 1000, 5000, 10000})",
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


def train_on_year_with_ewc(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    ewc_state: EWCState | None,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_epochs: int,
    grad_clip: float,
    year: int,
    lambda_ewc: float,
) -> tuple[float, float]:
    """Train model on a single year's data with EWC regularization.

    Args:
        model: The model to train.
        train_loader: DataLoader for this year's training data.
        ewc_state: EWC state from previous tasks (None for first task).
        criterion: Loss function.
        optimizer: Optimizer.
        device: Device to use.
        num_epochs: Number of epochs to train.
        grad_clip: Gradient clipping max norm.
        year: Year being trained (for logging).
        lambda_ewc: EWC regularization strength.

    Returns:
        Tuple of (average training loss for final epoch, average EWC penalty).
    """
    model.train()
    final_epoch_loss = 0.0
    final_ewc_penalty = 0.0

    for epoch in range(num_epochs):
        total_loss = 0.0
        total_ce_loss = 0.0
        total_ewc_loss = 0.0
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

            # Forward pass
            logits = model(text)
            ce_loss = criterion(logits, labels)

            # EWC penalty (0 for first task)
            ewc_loss = ewc_penalty(model, ewc_state, lambda_ewc)

            # Total loss
            loss = ce_loss + ewc_loss

            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

            total_loss += loss.item()
            total_ce_loss += ce_loss.item()
            total_ewc_loss += ewc_loss.item()
            num_batches += 1

            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "ce": f"{ce_loss.item():.4f}",
                "ewc": f"{ewc_loss.item():.4f}",
            })

        avg_loss = total_loss / max(num_batches, 1)
        avg_ewc = total_ewc_loss / max(num_batches, 1)
        final_epoch_loss = avg_loss
        final_ewc_penalty = avg_ewc

        logger.debug(
            f"Year {year} Epoch {epoch + 1}: "
            f"loss={avg_loss:.4f}, ce={total_ce_loss / num_batches:.4f}, ewc={avg_ewc:.4f}"
        )

    return final_epoch_loss, final_ewc_penalty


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


def create_fisher_visualization(
    fisher_analysis: dict[str, Any],
    output_dir: Path,
    prefix: str = "ewc",
    year: int | None = None,
) -> None:
    """Create Fisher analysis visualizations.

    Args:
        fisher_analysis: Fisher analysis dictionary from analyze_fisher().
        output_dir: Directory to save figures.
        prefix: Prefix for output filenames.
        year: Year for the title.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available, skipping Fisher visualization")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    # Plot 1: Magnitude histogram
    fig, ax = plt.subplots(figsize=(10, 5))

    hist = fisher_analysis.get("magnitude_histogram", {})
    if hist:
        bins = list(hist.keys())
        counts = [hist[b] for b in bins]

        ax.bar(range(len(bins)), counts, color="steelblue", edgecolor="black")
        ax.set_xticks(range(len(bins)))
        ax.set_xticklabels(bins, rotation=45, ha="right")
        ax.set_xlabel("Fisher Magnitude (log scale)", fontsize=12)
        ax.set_ylabel("Count", fontsize=12)
        title = "Fisher Magnitude Distribution"
        if year:
            title += f" (Year {year})"
        ax.set_title(title, fontsize=14)
        ax.grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        suffix = f"_year{year}" if year else ""
        plt.savefig(output_dir / f"{prefix}_fisher_histogram{suffix}.png", dpi=150)
        plt.close()

    # Plot 2: Per-layer mean Fisher
    per_layer = fisher_analysis.get("per_layer_stats", {})
    if per_layer:
        fig, ax = plt.subplots(figsize=(10, 5))

        layers = list(per_layer.keys())
        means = [per_layer[layer]["mean"] for layer in layers]

        # Use log scale for means
        ax.bar(range(len(layers)), means, color="coral", edgecolor="black")
        ax.set_xticks(range(len(layers)))
        ax.set_xticklabels([layer.replace(".", "\n") for layer in layers], fontsize=8)
        ax.set_yscale("log")
        ax.set_xlabel("Layer", fontsize=12)
        ax.set_ylabel("Mean Fisher (log scale)", fontsize=12)
        title = "Per-Layer Mean Fisher Importance"
        if year:
            title += f" (Year {year})"
        ax.set_title(title, fontsize=14)
        ax.grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        suffix = f"_year{year}" if year else ""
        plt.savefig(output_dir / f"{prefix}_fisher_per_layer{suffix}.png", dpi=150)
        plt.close()

    logger.info(f"Saved Fisher visualizations to {output_dir}")


def run_single_experiment(
    args: argparse.Namespace,
    lambda_ewc: float,
    run_suffix: str = "",
) -> dict[str, Any]:
    """Run a single experiment with specified lambda.

    Args:
        args: Parsed command-line arguments.
        lambda_ewc: EWC regularization strength.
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
    logger.info(f"EXPERIMENT: lambda_ewc={lambda_ewc}")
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
    # Create Model, Optimizer, Loss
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

    class_names = [LABEL_VOCAB_INV[i] for i in range(12)]

    # EWC state (None until first task completes)
    ewc_state: EWCState | None = None
    use_batched = args.use_batched_fisher and not args.no_batched_fisher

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
                or f"ewc-lambda{int(lambda_ewc)}{run_suffix}-{timestamp}"
            )

            wandb_run = wandb.init(
                project=args.wandb_project,
                name=run_name,
                config={
                    "method": "ewc",
                    "hidden_dim": args.hidden_dim,
                    "dropout": args.dropout,
                    "learning_rate": args.lr,
                    "batch_size": args.batch_size,
                    "epochs_per_year": args.epochs_per_year,
                    "weight_decay": args.weight_decay,
                    "grad_clip": args.grad_clip,
                    "lambda_ewc": lambda_ewc,
                    "fisher_max_batches": args.fisher_max_batches,
                    "fisher_gamma": args.fisher_gamma,
                    "use_batched_fisher": use_batched,
                    "start_year": args.start_year,
                    "end_year": end_year,
                    "n_tasks": len(tasks),
                    "seed": args.seed,
                    "device": str(device),
                },
                tags=["baseline", "ewc", "continual-learning", "seoss12"],
            )
            logger.info(f"W&B initialized: {wandb.run.url if wandb.run else 'N/A'}")

        except Exception as e:
            logger.warning(f"W&B initialization failed: {e}")
            wandb_run = None

    # ==========================================================================
    # Temporal Training Loop with EWC
    # ==========================================================================
    logger.info("=" * 60)
    logger.info("STARTING TEMPORAL TRAINING WITH EWC")
    logger.info("=" * 60)

    accuracy_matrix = TemporalAccuracyMatrix(
        first_year=tasks[0].year,
        last_year=tasks[-1].year,
    )

    fisher_analysis_history: list[dict[str, Any]] = []
    fwt_history: list[float] = []
    ewc_penalty_history: list[float] = []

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

        ewc_info = f"EWC state: {'active' if ewc_state else 'none'}"
        logger.info(f"Training on {len(task.train_indices):,} samples, {ewc_info}")

        # Train on this year with EWC
        train_loss, avg_ewc_penalty = train_on_year_with_ewc(
            model=model,
            train_loader=train_loader,
            ewc_state=ewc_state,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            num_epochs=args.epochs_per_year,
            grad_clip=args.grad_clip,
            year=year,
            lambda_ewc=lambda_ewc,
        )

        ewc_penalty_history.append(avg_ewc_penalty)

        logger.info(
            f"Year {year} complete: loss={train_loss:.4f}, ewc_penalty={avg_ewc_penalty:.4f}"
        )

        # Compute Fisher and update EWC state AFTER training on this year
        logger.info(f"Computing Fisher for year {year}...")

        # Create a fresh dataloader for Fisher computation
        fisher_loader = create_temporal_dataloader(
            feature_dir=args.feature_dir,
            indices=task.train_indices,
            batch_size=args.batch_size,
            shuffle=True,  # Shuffle for random subset
            num_workers=args.num_workers,
            split_name=f"fisher_{year}",
            text_embeddings=text_embeddings,
            labels=labels,
        )

        new_ewc_state = create_ewc_state_from_model(
            model=model,
            dataloader=fisher_loader,
            device=device,
            max_batches=args.fisher_max_batches,
            use_batched=use_batched,
        )

        # Analyze Fisher
        analysis = analyze_fisher(new_ewc_state.fisher, top_k=20)
        analysis_dict = analysis.to_dict()
        analysis_dict["year"] = year
        fisher_analysis_history.append(analysis_dict)

        # Log Fisher statistics
        memory_mb = new_ewc_state.memory_footprint_mb()
        logger.info(
            f"Fisher computed: {analysis.total_params:,} params, "
            f"memory={memory_mb:.2f} MB"
        )

        # Consolidate with previous EWC state (Online EWC)
        ewc_state = consolidate_ewc_state(
            old_state=ewc_state,
            new_state=new_ewc_state,
            gamma=args.fisher_gamma,
        )

        # Create Fisher visualization for this year
        create_fisher_visualization(
            analysis_dict,
            figures_dir,
            prefix=f"ewc_lambda{int(lambda_ewc)}",
            year=year,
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
                    "ewc/penalty": avg_ewc_penalty,
                    "ewc/memory_mb": memory_mb,
                    "train_year": year,
                    "task_idx": task_idx,
                })

        # Save checkpoint (model + EWC state)
        checkpoint_path = (
            checkpoint_dir / f"ewc_lambda{int(lambda_ewc)}_year{year}.pt"
        )
        torch.save({
            "model_state_dict": model.state_dict(),
            "ewc_state": {
                "fisher": ewc_state.fisher if ewc_state else None,
                "params_star": ewc_state.params_star if ewc_state else None,
            },
            "year": year,
            "task_idx": task_idx,
            "train_loss": train_loss,
            "ewc_penalty": avg_ewc_penalty,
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
    print(f"EWC (λ={lambda_ewc}) - RESULTS SUMMARY")
    print("=" * 60)
    print(f"\nTotal tasks: {len(tasks)}")
    print(f"Year range: {tasks[0].year} - {tasks[-1].year}")
    print(f"Lambda (λ): {lambda_ewc}")
    print(f"\nFinal BWT: {summary['final_bwt']:.4f}")
    print(f"Final FWT: {final_fwt:.4f}")
    print(f"Final Forgetting Rate: {summary['final_forgetting']:.1%}")
    print(f"Final Avg Accuracy: {summary['final_avg_accuracy']:.4f}")

    print("\n" + "-" * 60)
    print("SUCCESS CRITERIA CHECK:")
    print("-" * 60)

    bwt_target = summary["final_bwt"] is not None and summary["final_bwt"] > -0.15
    fwt_target = final_fwt > 0.01
    avg_acc_target = (
        summary["final_avg_accuracy"] is not None
        and summary["final_avg_accuracy"] > 0.50
    )
    forgetting_target = (
        summary["final_forgetting"] is not None
        and summary["final_forgetting"] < 0.50
    )

    print(f"  {'✅' if bwt_target else '❌'} BWT > -0.15: {summary['final_bwt']:.4f}")
    print(f"  {'✅' if fwt_target else '❌'} FWT > 0.01: {final_fwt:.4f}")
    print(
        f"  {'✅' if avg_acc_target else '❌'} "
        f"Avg Accuracy > 0.50: {summary['final_avg_accuracy']:.4f}"
    )
    print(
        f"  {'✅' if forgetting_target else '❌'} "
        f"Forgetting < 50%: {summary['final_forgetting']:.1%}"
    )

    # EWC-specific metrics
    if ewc_state:
        memory_mb = ewc_state.memory_footprint_mb()
        print("\n" + "-" * 60)
        print("EWC QUALITY:")
        print("-" * 60)
        print(f"  {'✅' if memory_mb < 100 else '❌'} Memory < 100 MB: {memory_mb:.2f} MB")
        print(f"  Final EWC penalty: {ewc_penalty_history[-1]:.4f}")

    # ==========================================================================
    # Save Outputs
    # ==========================================================================
    logger.info("=" * 60)
    logger.info("SAVING OUTPUTS")
    logger.info("=" * 60)

    # Save temporal metrics
    metrics_path = metrics_dir / f"ewc_temporal_metrics{run_suffix}.json"
    accuracy_matrix.save(metrics_path)

    # Save Fisher analysis
    fisher_path = metrics_dir / f"ewc_fisher_analysis{run_suffix}.json"
    with open(fisher_path, "w") as f:
        json.dump({"history": fisher_analysis_history}, f, indent=2)
    logger.info(f"Saved Fisher analysis to {fisher_path}")

    # Save full results
    results = {
        "method": "ewc",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": {
            "hidden_dim": args.hidden_dim,
            "dropout": args.dropout,
            "learning_rate": args.lr,
            "batch_size": args.batch_size,
            "epochs_per_year": args.epochs_per_year,
            "weight_decay": args.weight_decay,
            "grad_clip": args.grad_clip,
            "lambda_ewc": lambda_ewc,
            "fisher_max_batches": args.fisher_max_batches,
            "fisher_gamma": args.fisher_gamma,
        },
        "temporal_range": {
            "start_year": tasks[0].year,
            "end_year": tasks[-1].year,
            "n_tasks": len(tasks),
        },
        "summary": summary,
        "fwt_history": fwt_history,
        "final_fwt": final_fwt,
        "ewc_penalty_history": ewc_penalty_history,
        "ewc_memory_mb": ewc_state.memory_footprint_mb() if ewc_state else 0,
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

    results_path = metrics_dir / f"ewc_results{run_suffix}.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved results to {results_path}")

    # Save final EWC state
    if ewc_state:
        ewc_state_path = metrics_dir / f"ewc_state{run_suffix}.pt"
        save_ewc_state(ewc_state, str(ewc_state_path))

    # Create visualizations
    try:
        from cppr.training.visualization import create_all_visualizations

        create_all_visualizations(
            matrix=accuracy_matrix,
            output_dir=figures_dir,
            prefix=f"ewc_lambda{int(lambda_ewc)}",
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
            "lambda_ewc": lambda_ewc,
            "ewc_memory_mb": ewc_state.memory_footprint_mb() if ewc_state else 0,
            "bwt_target_met": bwt_target,
            "fwt_target_met": fwt_target,
        })

        # Log artifacts
        wandb.save(str(metrics_path))
        wandb.save(str(results_path))
        wandb.save(str(fisher_path))

        # Log figures
        for fig_path in figures_dir.glob(f"ewc_lambda{int(lambda_ewc)}*.png"):
            wandb.log({fig_path.stem: wandb.Image(str(fig_path))})

        wandb.finish()
        logger.info("W&B run finished")

    print("\n" + "-" * 60)
    print("OUTPUTS:")
    print("-" * 60)
    print(f"  Checkpoints: {checkpoint_dir}/ewc_lambda{int(lambda_ewc)}_year*.pt")
    print(f"  Metrics: {metrics_path}")
    print(f"  Results: {results_path}")
    print(f"  Fisher Analysis: {fisher_path}")
    print(f"  Figures: {figures_dir}/")
    print("=" * 60 + "\n")

    return results


def run_ablation(args: argparse.Namespace) -> dict[float, dict[str, Any]]:
    """Run lambda ablation experiments.

    Args:
        args: Parsed command-line arguments.

    Returns:
        Dictionary mapping lambda to results.
    """
    lambda_values = [100.0, 1000.0, 5000.0, 10000.0]
    ablation_results: dict[float, dict[str, Any]] = {}

    print("\n" + "=" * 60)
    print("LAMBDA ABLATION")
    print("=" * 60)
    print(f"Lambda values: {lambda_values}")
    print("=" * 60 + "\n")

    for lambda_ewc in lambda_values:
        logger.info(f"Running ablation with lambda_ewc={lambda_ewc}")
        run_suffix = f"_lambda{int(lambda_ewc)}"

        results = run_single_experiment(args, lambda_ewc, run_suffix)
        ablation_results[lambda_ewc] = results

    # Save ablation summary
    metrics_dir = Path(args.metrics_dir)
    ablation_summary = {
        "lambda_values": lambda_values,
        "results": {
            str(int(k)): {
                "bwt": v["summary"]["final_bwt"],
                "fwt": v["final_fwt"],
                "avg_accuracy": v["summary"]["final_avg_accuracy"],
                "forgetting": v["summary"]["final_forgetting"],
            }
            for k, v in ablation_results.items()
        },
    }

    ablation_path = metrics_dir / "ewc_ablation_summary.json"
    with open(ablation_path, "w") as f:
        json.dump(ablation_summary, f, indent=2)

    # Print comparison table
    print("\n" + "=" * 60)
    print("ABLATION SUMMARY")
    print("=" * 60)
    print(f"{'Lambda':>12} | {'BWT':>8} | {'FWT':>8} | {'Avg Acc':>8} | {'Forgetting':>10}")
    print("-" * 60)
    for k, v in sorted(ablation_results.items()):
        print(
            f"{int(k):>12,} | "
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
        run_single_experiment(args, args.lambda_ewc, "")

    return 0


if __name__ == "__main__":
    sys.exit(main())
