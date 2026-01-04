"""Static BERT Baseline Trainer.

CPPR-18: Implement Static BERT (SBERT+MLP) Baseline

This module provides the training loop for the static BERT baseline,
with W&B experiment tracking and model checkpointing.

Features:
- Training with inverse-frequency weighted cross-entropy
- W&B logging of config, training curves, and metrics
- Best model checkpointing by validation macro F1
- Per-class F1 evaluation

Usage:
    from cppr.training.trainer import StaticBERTTrainer

    trainer = StaticBERTTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        device="cuda",
        wandb_project="cppr-baselines",
    )

    trainer.train(num_epochs=50)
    trainer.save_best_model("models/checkpoints/static_bert_baseline_best.pt")
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from cppr.training.metrics import check_minority_class_f1, compute_metrics

logger = logging.getLogger(__name__)

# Default class names for SEOSS-12
SEOSS12_CLASS_NAMES = [
    "derby",
    "flink",
    "hbase",
    "hive",
    "infinispan",
    "izpack",
    "jbehave",
    "log4j2",
    "lucene",
    "spark",
    "teiid",
    "weld",
]


class StaticBERTTrainer:
    """Trainer for the Static BERT (SBERT + MLP) baseline.

    Handles training loop, validation, W&B logging, and model checkpointing.

    Attributes:
        model: The StaticBERTClassifier model.
        train_loader: DataLoader for training data.
        val_loader: DataLoader for validation data.
        criterion: Loss function (weighted cross-entropy).
        optimizer: Optimizer (e.g., AdamW).
        device: Device to train on (cuda/cpu/mps).
        best_val_macro_f1: Best validation macro F1 achieved.
        best_model_state: State dict of best model.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader[dict[str, Any]],
        val_loader: DataLoader[dict[str, Any]],
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: str | torch.device = "cuda",
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        class_names: list[str] | None = None,
        wandb_project: str | None = None,
        wandb_run_name: str | None = None,
        wandb_config: dict[str, Any] | None = None,
        use_wandb: bool = True,
    ) -> None:
        """Initialize the trainer.

        Args:
            model: Model to train.
            train_loader: Training DataLoader.
            val_loader: Validation DataLoader.
            criterion: Loss function.
            optimizer: Optimizer.
            device: Device for training.
            scheduler: Optional learning rate scheduler.
            class_names: Class names for per-class metrics.
            wandb_project: W&B project name.
            wandb_run_name: W&B run name.
            wandb_config: Configuration to log to W&B.
            use_wandb: Whether to use W&B logging.
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.class_names = class_names or SEOSS12_CLASS_NAMES

        # Tracking
        self.best_val_macro_f1: float = 0.0
        self.best_model_state: dict[str, Any] = {}
        self.best_epoch: int = 0
        self.train_losses: list[float] = []
        self.val_metrics_history: list[dict[str, Any]] = []

        # W&B setup
        self.use_wandb = use_wandb
        self._wandb_run: Any = None

        if self.use_wandb:
            self._init_wandb(wandb_project, wandb_run_name, wandb_config)

    def _init_wandb(
        self,
        project: str | None,
        run_name: str | None,
        config: dict[str, Any] | None,
    ) -> None:
        """Initialize Weights & Biases logging."""
        try:
            import wandb

            # Get model config
            get_config = getattr(self.model, "get_config", None)
            if callable(get_config):
                model_config: dict[str, Any] = get_config()
            else:
                model_config = {"model_type": type(self.model).__name__}

            # Merge with provided config
            full_config = {**model_config, **(config or {})}

            self._wandb_run = wandb.init(  # type: ignore[attr-defined]
                project=project or "cppr-baselines",
                name=run_name
                or f"static-bert-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}",
                config=full_config,
                tags=["baseline", "static-bert", "seoss12"],
            )

            # Log model architecture
            wandb.watch(self.model, log="all", log_freq=100)  # type: ignore[attr-defined]

            logger.info(f"W&B initialized: {wandb.run.url if wandb.run else 'N/A'}")  # type: ignore[attr-defined]

        except ImportError:
            logger.warning("wandb not installed, disabling W&B logging")
            self.use_wandb = False
        except Exception as e:
            logger.warning(f"W&B initialization failed: {e}, disabling W&B logging")
            self.use_wandb = False

    def train_epoch(self) -> float:
        """Train for one epoch.

        Returns:
            Average training loss for the epoch.
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc="Training", leave=False)
        for batch in pbar:
            # Get text embeddings and labels
            text = batch["text"].to(self.device)
            labels = batch["label"].to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            logits = self.model(text)
            loss = self.criterion(logits, labels)

            # Backward pass
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_loss = total_loss / max(num_batches, 1)
        return avg_loss

    @torch.no_grad()
    def evaluate(
        self,
        loader: DataLoader[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Evaluate model on a dataset.

        Args:
            loader: DataLoader to evaluate on. Defaults to val_loader.

        Returns:
            Dictionary with evaluation metrics.
        """
        if loader is None:
            loader = self.val_loader

        self.model.eval()

        all_preds: list[int] = []
        all_labels: list[int] = []
        total_loss = 0.0
        num_batches = 0

        for batch in tqdm(loader, desc="Evaluating", leave=False):
            text = batch["text"].to(self.device)
            labels = batch["label"].to(self.device)

            logits = self.model(text)
            loss = self.criterion(logits, labels)

            preds = logits.argmax(dim=1)

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

            total_loss += loss.item()
            num_batches += 1

        # Compute metrics
        metrics = compute_metrics(
            y_true=np.array(all_labels),
            y_pred=np.array(all_preds),
            class_names=self.class_names,
        )

        metrics["loss"] = total_loss / max(num_batches, 1)

        return metrics

    def train(
        self,
        num_epochs: int = 50,
        early_stopping_patience: int | None = 10,
        min_epochs: int = 10,
    ) -> dict[str, Any]:
        """Full training loop.

        Args:
            num_epochs: Maximum number of epochs.
            early_stopping_patience: Stop if val macro F1 doesn't improve
                for this many epochs. None to disable.
            min_epochs: Minimum epochs before early stopping kicks in.

        Returns:
            Final training summary.
        """
        logger.info(f"Starting training for {num_epochs} epochs")
        logger.info(f"Device: {self.device}")
        logger.info(f"Train batches: {len(self.train_loader)}")
        logger.info(f"Val batches: {len(self.val_loader)}")

        epochs_without_improvement = 0

        for epoch in range(1, num_epochs + 1):
            # Train
            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)

            # Validate
            val_metrics = self.evaluate()
            self.val_metrics_history.append(val_metrics)

            val_macro_f1 = val_metrics["macro_f1"]
            val_micro_f1 = val_metrics["micro_f1"]
            val_loss = val_metrics["loss"]

            # Check for best model
            if val_macro_f1 > self.best_val_macro_f1:
                self.best_val_macro_f1 = val_macro_f1
                self.best_epoch = epoch
                self.best_model_state = {
                    k: v.cpu().clone() for k, v in self.model.state_dict().items()
                }
                epochs_without_improvement = 0
                logger.info(f"New best model at epoch {epoch}: macro_f1={val_macro_f1:.4f}")
            else:
                epochs_without_improvement += 1

            # Log to W&B
            if self.use_wandb:
                import wandb

                log_dict = {
                    "epoch": epoch,
                    "train/loss": train_loss,
                    "val/loss": val_loss,
                    "val/macro_f1": val_macro_f1,
                    "val/micro_f1": val_micro_f1,
                    "val/accuracy": val_metrics["accuracy"],
                    "val/weighted_f1": val_metrics["weighted_f1"],
                    "best/macro_f1": self.best_val_macro_f1,
                }

                # Log per-class F1
                for class_name, class_metrics in val_metrics["per_class"].items():
                    log_dict[f"val/f1/{class_name}"] = class_metrics["f1"]

                wandb.log(log_dict)  # type: ignore[attr-defined]

            # Learning rate scheduler step
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_macro_f1)
                else:
                    self.scheduler.step()

            # Log progress
            logger.info(
                f"Epoch {epoch}/{num_epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Macro F1: {val_macro_f1:.4f} | "
                f"Val Micro F1: {val_micro_f1:.4f}"
            )

            # Early stopping
            if (
                early_stopping_patience is not None
                and epoch >= min_epochs
                and epochs_without_improvement >= early_stopping_patience
            ):
                logger.info(
                    f"Early stopping at epoch {epoch} "
                    f"(no improvement for {early_stopping_patience} epochs)"
                )
                break

        # Restore best model
        if self.best_model_state:
            self.model.load_state_dict(self.best_model_state)
            logger.info(f"Restored best model from epoch {self.best_epoch}")

        # Final summary
        summary = self._create_training_summary()

        # Log final summary to W&B
        if self.use_wandb:
            import wandb

            wandb.summary.update(summary)  # type: ignore[attr-defined]

        return summary

    def _get_model_config(self) -> dict[str, Any]:
        """Get model configuration if available."""
        get_config = getattr(self.model, "get_config", None)
        if callable(get_config):
            result: dict[str, Any] = get_config()
            return result
        return {}

    def _create_training_summary(self) -> dict[str, Any]:
        """Create training summary dictionary."""
        # Get per-class F1 from best epoch
        best_metrics = (
            self.val_metrics_history[self.best_epoch - 1] if self.val_metrics_history else {}
        )
        per_class_f1 = {
            name: metrics["f1"] for name, metrics in best_metrics.get("per_class", {}).items()
        }

        # Check minority class performance
        all_above_threshold, failing_classes = check_minority_class_f1(per_class_f1)

        return {
            "best_epoch": self.best_epoch,
            "best_val_macro_f1": self.best_val_macro_f1,
            "best_val_micro_f1": best_metrics.get("micro_f1", 0.0),
            "best_val_accuracy": best_metrics.get("accuracy", 0.0),
            "total_epochs": len(self.train_losses),
            "final_train_loss": self.train_losses[-1] if self.train_losses else 0.0,
            "per_class_f1": per_class_f1,
            "all_classes_above_30pct": all_above_threshold,
            "failing_classes": failing_classes,
        }

    def save_best_model(self, path: str | Path) -> None:
        """Save the best model checkpoint.

        Args:
            path: Path to save the checkpoint.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "model_state_dict": self.best_model_state,
            "best_epoch": self.best_epoch,
            "best_val_macro_f1": self.best_val_macro_f1,
            "model_config": self._get_model_config(),
            "class_names": self.class_names,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        torch.save(checkpoint, path)
        logger.info(f"Saved best model to {path}")

        # Also log to W&B
        if self.use_wandb:
            import wandb

            wandb.save(str(path))  # type: ignore[attr-defined]

    def save_val_metrics(self, path: str | Path) -> None:
        """Save validation metrics for the best model.

        Args:
            path: Path to save the metrics JSON.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        if not self.val_metrics_history:
            logger.warning("No validation metrics to save")
            return

        best_metrics = self.val_metrics_history[self.best_epoch - 1]

        # Create comprehensive metrics dict
        metrics_dict = {
            "model_type": "StaticBERTClassifier",
            "dataset": "seoss12",
            "split": "val",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "best_epoch": self.best_epoch,
            "metrics": {
                "accuracy": best_metrics["accuracy"],
                "macro_f1": best_metrics["macro_f1"],
                "micro_f1": best_metrics["micro_f1"],
                "weighted_f1": best_metrics["weighted_f1"],
            },
            "per_class": best_metrics["per_class"],
            "confusion_matrix": best_metrics["confusion_matrix"],
            "class_names": self.class_names,
        }

        with open(path, "w") as f:
            json.dump(metrics_dict, f, indent=2)

        logger.info(f"Saved validation metrics to {path}")

        # Also log to W&B
        if self.use_wandb:
            import wandb

            wandb.save(str(path))  # type: ignore[attr-defined]

    def finish(self) -> None:
        """Clean up W&B run."""
        if self.use_wandb and self._wandb_run is not None:
            import wandb

            wandb.finish()  # type: ignore[attr-defined]
            logger.info("W&B run finished")
