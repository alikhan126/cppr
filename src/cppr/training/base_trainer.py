# mypy: disable-error-code="attr-defined"
"""Base Trainer for Continual Learning.

CPPR-22: Unified Training Infrastructure

Provides a lightweight, reusable training infrastructure for continual learning
experiments. The BaseTrainer handles temporal evaluation, metric computation,
and logging, while allowing strategy-specific update logic via callable.

Key features:
- Temporal evaluation on all previous years (BWT computation)
- Automatic metric tracking (BWT, FWT, forgetting rate, avg accuracy)
- Optional W&B integration
- Strategy-agnostic design via `update_fn` callable

Usage:
    from cppr.training.base_trainer import BaseTrainer

    def my_update_fn(model, batch, optimizer, criterion, device, **kwargs):
        # Your training logic here
        logits = model(batch["text"].to(device))
        loss = criterion(logits, batch["label"].to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return {"loss": loss.item()}

    trainer = BaseTrainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device="mps",
    )

    results = trainer.train_temporal(
        tasks=temporal_tasks,
        update_fn=my_update_fn,
        epochs_per_year=5,
    )

Reference:
    Lopez-Paz & Ranzato (2017). "Gradient Episodic Memory for Continual Learning"
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn
from tqdm import tqdm

from cppr.data.temporal import TemporalTask, create_temporal_dataloader
from cppr.training.continual_metrics import (
    TemporalAccuracyMatrix,
    compute_forward_transfer,
)
from cppr.training.metrics import compute_metrics

logger = logging.getLogger(__name__)


# =============================================================================
# Type Definitions
# =============================================================================


class UpdateFn(Protocol):
    """Protocol for strategy-specific update functions.

    Update functions implement the core training logic for a single batch.
    They receive the model, batch, optimizer, criterion, and device,
    plus any additional kwargs passed to train_temporal().

    Returns:
        Dictionary with training metrics (e.g., {"loss": 0.5, "ewc_penalty": 0.1})
    """

    def __call__(
        self,
        model: nn.Module,
        batch: dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        device: torch.device,
        year: int,
        task_idx: int,
        **kwargs: Any,
    ) -> dict[str, float]: ...


@dataclass
class TrainingConfig:
    """Configuration for temporal training.

    Attributes:
        epochs_per_year: Number of epochs to train per temporal task.
        batch_size: Batch size for training and evaluation.
        grad_clip: Maximum gradient norm for clipping (None to disable).
        num_workers: Number of dataloader workers.
        log_interval: Log metrics every N batches (None for end of epoch only).
    """

    epochs_per_year: int = 5
    batch_size: int = 32
    grad_clip: float | None = 1.0
    num_workers: int = 0
    log_interval: int | None = None


@dataclass
class TrainingResults:
    """Results from temporal training.

    Attributes:
        accuracy_matrix: Full temporal accuracy matrix.
        summary: Summary statistics dictionary.
        fwt_history: Forward transfer values over training.
        per_epoch_metrics: List of per-epoch metrics for each task.
        checkpoints: Paths to saved checkpoints.
    """

    accuracy_matrix: TemporalAccuracyMatrix
    summary: dict[str, Any] = field(default_factory=dict)
    fwt_history: list[float] = field(default_factory=list)
    per_epoch_metrics: list[list[dict[str, float]]] = field(default_factory=list)
    checkpoints: list[Path] = field(default_factory=list)


# =============================================================================
# Default Update Functions
# =============================================================================


def default_update_fn(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    year: int,  # noqa: ARG001
    task_idx: int,  # noqa: ARG001
    grad_clip: float | None = 1.0,
    **kwargs: Any,  # noqa: ARG001
) -> dict[str, float]:
    """Default update function for naive fine-tuning.

    Simple forward-backward pass without any continual learning mechanisms.
    This is equivalent to CPPR-19 (Naive Online).

    Args:
        model: The model to train.
        batch: Batch dictionary with "text" and "label" keys.
        optimizer: Optimizer.
        criterion: Loss function.
        device: Device to use.
        year: Current training year (unused but required for signature).
        task_idx: Current task index (unused but required for signature).
        grad_clip: Max gradient norm for clipping.
        **kwargs: Additional arguments (unused but allows extensibility).

    Returns:
        Dictionary with training metrics.
    """
    model.train()

    text = batch["text"].to(device)
    labels = batch["label"].to(device)

    optimizer.zero_grad()
    logits = model(text)
    loss = criterion(logits, labels)

    loss.backward()

    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

    optimizer.step()

    return {"loss": loss.item()}


# =============================================================================
# Base Trainer
# =============================================================================


class BaseTrainer:
    """Base trainer for continual learning experiments.

    CPPR-22: Unified Training Infrastructure

    Handles temporal evaluation, metric computation, and logging while
    delegating strategy-specific training logic to an update function.

    Attributes:
        model: PyTorch model to train.
        optimizer: Optimizer.
        criterion: Loss function.
        device: Device for training.
        class_names: List of class names for metrics.
        accuracy_matrix: Temporal accuracy tracking.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        device: str | torch.device = "cpu",
        class_names: list[str] | None = None,
    ) -> None:
        """Initialize the base trainer.

        Args:
            model: PyTorch model to train.
            optimizer: Optimizer.
            criterion: Loss function.
            device: Device for training.
            class_names: List of class names for metrics (12 for SEOSS).
        """
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = torch.device(device)

        # Default to 12 classes for SEOSS
        if class_names is None:
            from cppr.data.dataset import LABEL_VOCAB_INV

            class_names = [LABEL_VOCAB_INV[i] for i in range(12)]
        self.class_names = class_names

        # Will be initialized when training starts
        self.accuracy_matrix: TemporalAccuracyMatrix | None = None

        # Move model to device
        self.model = self.model.to(self.device)

        logger.info(
            f"Initialized BaseTrainer: device={self.device}, "
            f"model_params={sum(p.numel() for p in model.parameters()):,}"
        )

    def train_temporal(
        self,
        tasks: list[TemporalTask],
        update_fn: UpdateFn | Callable[..., dict[str, float]] = default_update_fn,
        config: TrainingConfig | None = None,
        feature_dir: str | Path = "data/features/seoss12",
        text_embeddings: npt.NDArray[np.float32] | None = None,
        labels: npt.NDArray[np.int64] | None = None,
        checkpoint_dir: str | Path | None = None,
        checkpoint_prefix: str = "model",
        wandb_run: Any = None,
        on_year_start: Callable[[int, TemporalTask], None] | None = None,
        on_year_end: Callable[[int, TemporalTask, dict[str, Any]], None] | None = None,
        **update_kwargs: Any,
    ) -> TrainingResults:
        """Train the model on temporal tasks with custom update logic.

        Args:
            tasks: List of TemporalTask objects in chronological order.
            update_fn: Function implementing strategy-specific training logic.
            config: Training configuration (defaults to TrainingConfig()).
            feature_dir: Directory containing feature arrays.
            text_embeddings: Pre-loaded text embeddings (for efficiency).
            labels: Pre-loaded labels (for efficiency).
            checkpoint_dir: Directory to save checkpoints (None to skip).
            checkpoint_prefix: Prefix for checkpoint filenames.
            wandb_run: W&B run object for logging (None to skip).
            on_year_start: Callback before training on a year.
            on_year_end: Callback after training on a year.
            **update_kwargs: Additional kwargs passed to update_fn.

        Returns:
            TrainingResults with accuracy matrix and metrics.
        """
        if config is None:
            config = TrainingConfig()

        feature_path = Path(feature_dir)
        if checkpoint_dir is not None:
            checkpoint_path = Path(checkpoint_dir)
            checkpoint_path.mkdir(parents=True, exist_ok=True)
        else:
            checkpoint_path = None

        # Load features if not provided
        if text_embeddings is None:
            text_embeddings = np.load(feature_path / "text_embeddings.npy")
        if labels is None:
            splits_dir = feature_path.parent.parent / "splits" / "seoss12"
            if (splits_dir / "labels.npy").exists():
                labels = np.load(splits_dir / "labels.npy")
            elif (feature_path / "labels.npy").exists():
                labels = np.load(feature_path / "labels.npy")
            else:
                raise FileNotFoundError(f"Labels not found in {splits_dir} or {feature_path}")

        # Initialize accuracy matrix
        self.accuracy_matrix = TemporalAccuracyMatrix(
            first_year=tasks[0].year,
            last_year=tasks[-1].year,
        )

        results = TrainingResults(accuracy_matrix=self.accuracy_matrix)

        logger.info("=" * 60)
        logger.info("STARTING TEMPORAL TRAINING")
        logger.info(f"Tasks: {len(tasks)}, Years: {tasks[0].year}-{tasks[-1].year}")
        logger.info("=" * 60)

        for task_idx, task in enumerate(tasks):
            year = task.year

            logger.info("-" * 40)
            logger.info(f"TASK {task_idx + 1}/{len(tasks)}: YEAR {year}")
            logger.info("-" * 40)

            # Callback before year starts
            if on_year_start is not None:
                on_year_start(year, task)

            # Create training dataloader
            train_loader = create_temporal_dataloader(
                feature_dir=feature_dir,
                indices=task.train_indices,
                batch_size=config.batch_size,
                shuffle=True,
                num_workers=config.num_workers,
                split_name=f"train_{year}",
                text_embeddings=text_embeddings,
                labels=labels,
            )

            logger.info(f"Training on {len(task.train_indices):,} samples")

            # Train on this year
            epoch_metrics = self._train_year(
                train_loader=train_loader,
                update_fn=update_fn,
                year=year,
                task_idx=task_idx,
                config=config,
                wandb_run=wandb_run,
                **update_kwargs,
            )
            results.per_epoch_metrics.append(epoch_metrics)

            final_loss = epoch_metrics[-1].get("loss", 0.0) if epoch_metrics else 0.0
            logger.info(f"Year {year} training complete, final loss: {final_loss:.4f}")

            # Evaluate on all years up to and including this one
            year_results = self._evaluate_temporal(
                task=task,
                feature_dir=feature_dir,
                config=config,
                text_embeddings=text_embeddings,
                labels=labels,
                wandb_run=wandb_run,
            )

            # Compute CL metrics
            if task_idx > 0:
                cl_metrics = self.accuracy_matrix.update_step(year)

                # Compute FWT
                fwt = compute_forward_transfer(
                    self.accuracy_matrix.accuracy,
                    current_year=year,
                    last_year=tasks[-1].year,
                )
                results.fwt_history.append(fwt)

                logger.info(
                    f"CL Metrics: BWT={cl_metrics['bwt']:.4f}, "
                    f"FWT={fwt:.4f}, "
                    f"Forgetting={cl_metrics['forgetting']:.1%}, "
                    f"Avg Acc={cl_metrics['avg_accuracy']:.4f}"
                )

                if wandb_run is not None:
                    self._log_to_wandb(
                        wandb_run,
                        {
                            "cl/bwt": cl_metrics["bwt"],
                            "cl/fwt": fwt,
                            "cl/forgetting": cl_metrics["forgetting"],
                            "cl/avg_accuracy": cl_metrics["avg_accuracy"],
                            "train_year": year,
                            "task_idx": task_idx,
                        },
                    )

            # Save checkpoint
            if checkpoint_path is not None:
                ckpt_file = checkpoint_path / f"{checkpoint_prefix}_year{year}.pt"
                self._save_checkpoint(ckpt_file, year, task_idx, final_loss)
                results.checkpoints.append(ckpt_file)

            # Callback after year ends
            if on_year_end is not None:
                on_year_end(year, task, year_results)  # type: ignore[arg-type]

        # Finalize results
        results.summary = self.accuracy_matrix.get_summary()
        results.summary["final_fwt"] = results.fwt_history[-1] if results.fwt_history else 0.0

        logger.info("=" * 60)
        logger.info("TRAINING COMPLETE")
        logger.info(f"Final BWT: {results.summary.get('final_bwt', 0):.4f}")
        logger.info(f"Final FWT: {results.summary.get('final_fwt', 0):.4f}")
        logger.info("=" * 60)

        return results

    def _train_year(
        self,
        train_loader: Any,
        update_fn: Callable[..., dict[str, float]],
        year: int,
        task_idx: int,
        config: TrainingConfig,
        wandb_run: Any = None,  # noqa: ARG002
        **update_kwargs: Any,
    ) -> list[dict[str, float]]:
        """Train for one year (multiple epochs).

        Args:
            train_loader: DataLoader for training data.
            update_fn: Strategy-specific update function.
            year: Current year.
            task_idx: Current task index.
            config: Training configuration.
            wandb_run: W&B run for logging (reserved for future use).
            **update_kwargs: Additional kwargs for update_fn.

        Returns:
            List of per-epoch metric dictionaries.
        """
        epoch_metrics = []

        for epoch in range(config.epochs_per_year):
            batch_metrics: list[dict[str, float]] = []

            pbar = tqdm(
                train_loader,
                desc=f"Year {year} Epoch {epoch + 1}/{config.epochs_per_year}",
                leave=False,
            )

            for batch in pbar:
                metrics = update_fn(
                    model=self.model,
                    batch=batch,
                    optimizer=self.optimizer,
                    criterion=self.criterion,
                    device=self.device,
                    year=year,
                    task_idx=task_idx,
                    grad_clip=config.grad_clip,
                    **update_kwargs,
                )
                batch_metrics.append(metrics)

                # Update progress bar
                loss = metrics.get("loss", 0.0)
                pbar.set_postfix({"loss": f"{loss:.4f}"})

            # Aggregate epoch metrics
            epoch_avg = {}
            if batch_metrics:
                all_keys = batch_metrics[0].keys()
                for key in all_keys:
                    values = [m[key] for m in batch_metrics if key in m]
                    epoch_avg[key] = float(np.mean(values))

            epoch_metrics.append(epoch_avg)

            logger.debug(
                f"Year {year} Epoch {epoch + 1}: "
                + ", ".join(f"{k}={v:.4f}" for k, v in epoch_avg.items())
            )

        return epoch_metrics

    def _evaluate_temporal(
        self,
        task: TemporalTask,
        feature_dir: str | Path,
        config: TrainingConfig,
        text_embeddings: npt.NDArray[np.float32] | None = None,
        labels: npt.NDArray[np.int64] | None = None,
        wandb_run: Any = None,
    ) -> dict[int, dict[str, float]]:
        """Evaluate on all years up to and including current.

        Args:
            task: Current temporal task.
            feature_dir: Directory with feature arrays.
            config: Training configuration.
            text_embeddings: Pre-loaded embeddings.
            labels: Pre-loaded labels.
            wandb_run: W&B run for logging.

        Returns:
            Dictionary mapping test_year to metrics.
        """
        results = {}
        year = task.year

        logger.info(f"Evaluating on years {list(task.cumulative_test_sets.keys())}")

        for test_year, test_indices in task.cumulative_test_sets.items():
            test_loader = create_temporal_dataloader(
                feature_dir=feature_dir,
                indices=test_indices,
                batch_size=config.batch_size,
                shuffle=False,
                num_workers=config.num_workers,
                split_name=f"test_{test_year}",
                text_embeddings=text_embeddings,
                labels=labels,
            )

            metrics = self._evaluate_on_loader(test_loader)
            accuracy = metrics["accuracy"]

            # Record in accuracy matrix
            if self.accuracy_matrix is not None:
                self.accuracy_matrix.record(year, test_year, accuracy)

            logger.info(
                f"  Test year {test_year}: acc={accuracy:.4f}, macro_f1={metrics['macro_f1']:.4f}"
            )

            results[test_year] = metrics

            if wandb_run is not None:
                self._log_to_wandb(
                    wandb_run,
                    {
                        f"accuracy/train{year}_test{test_year}": accuracy,
                        f"macro_f1/train{year}_test{test_year}": metrics["macro_f1"],
                        "train_year": year,
                    },
                )

        return results

    @torch.no_grad()
    def _evaluate_on_loader(
        self,
        loader: Any,
    ) -> dict[str, float]:
        """Evaluate model on a dataloader.

        Args:
            loader: DataLoader to evaluate on.

        Returns:
            Dictionary with evaluation metrics.
        """
        self.model.eval()

        all_preds: list[int] = []
        all_labels: list[int] = []

        for batch in loader:
            text = batch["text"].to(self.device)
            labels = batch["label"]

            logits = self.model(text)
            preds = logits.argmax(dim=1).cpu()

            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())

        metrics = compute_metrics(
            y_true=np.array(all_labels),
            y_pred=np.array(all_preds),
            class_names=self.class_names,
        )

        return metrics

    def _save_checkpoint(
        self,
        path: Path,
        year: int,
        task_idx: int,
        train_loss: float,
    ) -> None:
        """Save a model checkpoint.

        Args:
            path: Path to save checkpoint.
            year: Current year.
            task_idx: Current task index.
            train_loss: Final training loss.
        """
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "year": year,
                "task_idx": task_idx,
                "train_loss": train_loss,
            },
            path,
        )
        logger.debug(f"Saved checkpoint to {path}")

    def _log_to_wandb(
        self,
        wandb_run: Any,  # noqa: ARG002
        metrics: dict[str, Any],
    ) -> None:
        """Log metrics to W&B.

        Args:
            wandb_run: W&B run object (reserved for future use with run.log).
            metrics: Metrics to log.
        """
        try:
            import wandb

            wandb.log(metrics)
        except Exception as e:
            logger.warning(f"Failed to log to W&B: {e}")


# =============================================================================
# Convenience Functions
# =============================================================================


def create_trainer(
    model: nn.Module,
    learning_rate: float = 0.001,
    weight_decay: float = 0.0001,
    device: str | torch.device | None = None,
    class_weights: torch.Tensor | None = None,
) -> BaseTrainer:
    """Create a BaseTrainer with common defaults.

    Args:
        model: PyTorch model to train.
        learning_rate: Learning rate for Adam optimizer.
        weight_decay: Weight decay for Adam optimizer.
        device: Device for training (auto-detected if None).
        class_weights: Class weights for CrossEntropyLoss.

    Returns:
        Configured BaseTrainer instance.
    """
    # Auto-detect device
    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    return BaseTrainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
    )
