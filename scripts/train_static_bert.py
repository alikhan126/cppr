#!/usr/bin/env python
"""Train Static BERT (SBERT+MLP) Baseline.

CPPR-18: Implement Static BERT (SBERT+MLP) Baseline

This script trains the static text-only baseline using frozen SBERT embeddings
and a simple MLP classifier. It uses the EPIC-3 feature pipeline and logs
experiments to W&B.

Usage:
    # Default training with W&B
    uv run python scripts/train_static_bert.py

    # Training without W&B (offline mode)
    uv run python scripts/train_static_bert.py --no-wandb

    # Custom hyperparameters
    uv run python scripts/train_static_bert.py --lr 0.0005 --batch-size 64 --dropout 0.4

    # Quick test run
    uv run python scripts/train_static_bert.py --epochs 3 --no-wandb
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cppr.data.dataset import LABEL_VOCAB_INV
from cppr.features.multimodal import get_multimodal_dataloaders
from cppr.models.static_bert import StaticBERTClassifier
from cppr.training.trainer import StaticBERTTrainer
from cppr.utils.class_balancing import get_weighted_loss, load_class_weights
from cppr.utils.reproducibility import set_seed

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Default paths
DEFAULT_FEATURE_DIR = "data/features/seoss12"
DEFAULT_SPLITS_DIR = "data/splits/seoss12"
DEFAULT_CLASS_WEIGHTS_PATH = "data/features/seoss12/class_weights.json"
DEFAULT_CHECKPOINT_DIR = "models/checkpoints"
DEFAULT_METRICS_DIR = "data/features/seoss12"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train Static BERT (SBERT+MLP) Baseline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data paths
    parser.add_argument(
        "--feature-dir",
        type=str,
        default=DEFAULT_FEATURE_DIR,
        help="Directory containing feature arrays",
    )
    parser.add_argument(
        "--splits-dir",
        type=str,
        default=DEFAULT_SPLITS_DIR,
        help="Directory containing split indices",
    )
    parser.add_argument(
        "--class-weights-path",
        type=str,
        default=DEFAULT_CLASS_WEIGHTS_PATH,
        help="Path to class weights JSON",
    )

    # Model hyperparameters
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

    # Training hyperparameters
    parser.add_argument(
        "--lr",
        type=float,
        default=0.001,
        help="Learning rate",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Maximum number of epochs",
    )
    parser.add_argument(
        "--early-stopping",
        type=int,
        default=10,
        help="Early stopping patience (epochs without improvement)",
    )
    parser.add_argument(
        "--min-epochs",
        type=int,
        default=10,
        help="Minimum epochs before early stopping",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.01,
        help="Weight decay for AdamW",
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

    # ==========================================================================
    # Load Data
    # ==========================================================================
    logger.info("Loading dataloaders...")

    train_loader, val_loader, test_loader = get_multimodal_dataloaders(
        feature_dir=args.feature_dir,
        splits_dir=args.splits_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_text=True,
        use_code=False,  # Text-only baseline
        use_temporal=False,
        use_metadata=False,
        code_return_sparse=False,
    )

    logger.info(f"Train: {len(train_loader.dataset):,} samples")  # type: ignore[arg-type]
    logger.info(f"Val: {len(val_loader.dataset):,} samples")  # type: ignore[arg-type]
    logger.info(f"Test: {len(test_loader.dataset):,} samples")  # type: ignore[arg-type]

    # ==========================================================================
    # Load Class Weights
    # ==========================================================================
    logger.info(f"Loading class weights from {args.class_weights_path}")
    class_weights = load_class_weights(args.class_weights_path, device=device)
    logger.info(f"Class weights shape: {class_weights.shape}")
    logger.info(f"Weight range: [{class_weights.min():.3f}, {class_weights.max():.3f}]")

    # ==========================================================================
    # Create Model
    # ==========================================================================
    model = StaticBERTClassifier(
        input_dim=384,  # SBERT all-MiniLM-L6-v2 dimension
        hidden_dim=args.hidden_dim,
        num_classes=12,
        dropout=args.dropout,
    )
    logger.info(f"Model: {model}")
    logger.info(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ==========================================================================
    # Create Loss and Optimizer
    # ==========================================================================
    criterion = get_weighted_loss(
        class_weights,
        loss_type="cross_entropy",
        device=device,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",  # Maximize macro F1
        factor=0.5,
        patience=5,
        min_lr=1e-6,
    )

    # ==========================================================================
    # Prepare W&B Config
    # ==========================================================================
    wandb_config = {
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "learning_rate": args.lr,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "weight_decay": args.weight_decay,
        "early_stopping_patience": args.early_stopping,
        "seed": args.seed,
        "device": str(device),
        "feature_dir": args.feature_dir,
        "optimizer": "AdamW",
        "scheduler": "ReduceLROnPlateau",
        "loss": "WeightedCrossEntropy",
    }

    # Generate run name if not provided
    if args.wandb_run_name is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        run_name = f"static-bert-h{args.hidden_dim}-d{args.dropout}-lr{args.lr}-{timestamp}"
    else:
        run_name = args.wandb_run_name

    # ==========================================================================
    # Create Trainer
    # ==========================================================================
    class_names = [LABEL_VOCAB_INV[i] for i in range(12)]

    trainer = StaticBERTTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        scheduler=scheduler,
        class_names=class_names,
        wandb_project=args.wandb_project,
        wandb_run_name=run_name,
        wandb_config=wandb_config,
        use_wandb=not args.no_wandb,
    )

    # ==========================================================================
    # Train
    # ==========================================================================
    logger.info("=" * 60)
    logger.info("TRAINING STATIC BERT BASELINE")
    logger.info("=" * 60)

    summary = trainer.train(
        num_epochs=args.epochs,
        early_stopping_patience=args.early_stopping,
        min_epochs=args.min_epochs,
    )

    # ==========================================================================
    # Save Outputs
    # ==========================================================================
    logger.info("=" * 60)
    logger.info("SAVING OUTPUTS")
    logger.info("=" * 60)

    # Save best model checkpoint
    checkpoint_path = checkpoint_dir / "static_bert_baseline_best.pt"
    trainer.save_best_model(checkpoint_path)

    # Save validation metrics
    metrics_path = metrics_dir / "static_bert_val_metrics.json"
    trainer.save_val_metrics(metrics_path)

    # ==========================================================================
    # Evaluate on Test Set
    # ==========================================================================
    logger.info("=" * 60)
    logger.info("TEST SET EVALUATION")
    logger.info("=" * 60)

    test_metrics = trainer.evaluate(test_loader)

    logger.info(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
    logger.info(f"Test Macro F1: {test_metrics['macro_f1']:.4f}")
    logger.info(f"Test Micro F1: {test_metrics['micro_f1']:.4f}")

    # Save test metrics
    test_metrics_path = metrics_dir / "static_bert_test_metrics.json"
    test_metrics_dict = {
        "model_type": "StaticBERTClassifier",
        "dataset": "seoss12",
        "split": "test",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "metrics": {
            "accuracy": test_metrics["accuracy"],
            "macro_f1": test_metrics["macro_f1"],
            "micro_f1": test_metrics["micro_f1"],
            "weighted_f1": test_metrics["weighted_f1"],
        },
        "per_class": test_metrics["per_class"],
        "confusion_matrix": test_metrics["confusion_matrix"],
        "class_names": class_names,
    }

    with open(test_metrics_path, "w") as f:
        json.dump(test_metrics_dict, f, indent=2)
    logger.info(f"Saved test metrics to {test_metrics_path}")

    # Log test metrics to W&B
    if not args.no_wandb:
        try:
            import wandb

            wandb.log(
                {
                    "test/accuracy": test_metrics["accuracy"],
                    "test/macro_f1": test_metrics["macro_f1"],
                    "test/micro_f1": test_metrics["micro_f1"],
                }
            )
        except Exception:
            pass

    # ==========================================================================
    # Print Summary
    # ==========================================================================
    logger.info("=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 60)

    print("\n" + "=" * 60)
    print("STATIC BERT BASELINE - RESULTS SUMMARY")
    print("=" * 60)
    print(f"\nBest Epoch: {summary['best_epoch']}")
    print(f"Best Val Macro F1: {summary['best_val_macro_f1']:.4f}")
    print(f"Best Val Micro F1: {summary['best_val_micro_f1']:.4f}")
    print(f"Best Val Accuracy: {summary['best_val_accuracy']:.4f}")
    print(f"\nTest Macro F1: {test_metrics['macro_f1']:.4f}")
    print(f"Test Micro F1: {test_metrics['micro_f1']:.4f}")

    print("\n" + "-" * 60)
    print("Per-Class F1 Scores (Val):")
    print("-" * 60)
    for name, f1 in sorted(summary["per_class_f1"].items()):
        status = "✅" if f1 >= 0.30 else "❌"
        print(f"  {status} {name:15s}: {f1:.4f}")

    print("\n" + "-" * 60)
    print("Success Criteria Check:")
    print("-" * 60)

    # Check targets
    val_macro_f1 = summary["best_val_macro_f1"]
    val_micro_f1 = summary["best_val_micro_f1"]
    all_above_threshold = summary["all_classes_above_30pct"]

    print(f"  {'✅' if val_macro_f1 >= 0.50 else '❌'} Macro F1 ≥ 50%: {val_macro_f1:.1%}")
    print(f"  {'✅' if val_micro_f1 >= 0.65 else '❌'} Micro F1 ≥ 65%: {val_micro_f1:.1%}")
    print(f"  {'✅' if all_above_threshold else '❌'} All classes F1 ≥ 30%")

    if summary["failing_classes"]:
        print(f"     Failing classes: {summary['failing_classes']}")

    print("\n" + "-" * 60)
    print("Outputs:")
    print("-" * 60)
    print(f"  Checkpoint: {checkpoint_path}")
    print(f"  Val Metrics: {metrics_path}")
    print(f"  Test Metrics: {test_metrics_path}")
    print("=" * 60 + "\n")

    # Finish W&B
    trainer.finish()

    return 0


if __name__ == "__main__":
    sys.exit(main())
