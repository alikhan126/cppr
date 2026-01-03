"""Evaluation Metrics for CPPR Models.

CPPR-18: Implement Static BERT Baseline

Provides metric computation functions for classification evaluation:
- Macro F1 (primary metric)
- Micro F1
- Per-class F1, Precision, Recall
- Confusion matrix

Usage:
    from cppr.training.metrics import compute_metrics, compute_per_class_f1

    metrics = compute_metrics(y_true, y_pred, class_names)
    per_class = compute_per_class_f1(y_true, y_pred, class_names)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def compute_metrics(
    y_true: npt.NDArray[np.int64] | torch.Tensor | list[int],
    y_pred: npt.NDArray[np.int64] | torch.Tensor | list[int],
    class_names: list[str] | None = None,
) -> dict[str, Any]:
    """Compute classification metrics for multi-class classification.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        class_names: Optional list of class names for labeling.

    Returns:
        Dictionary containing:
            - accuracy: Overall accuracy
            - macro_f1: Macro-averaged F1 score (primary metric)
            - micro_f1: Micro-averaged F1 score
            - weighted_f1: Weighted F1 score
            - per_class: Dict of per-class metrics
            - confusion_matrix: Confusion matrix as nested list
    """
    # Convert to numpy arrays
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # Overall metrics
    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    micro_f1 = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    # Per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )

    # Build per-class dict
    num_classes = len(precision)
    if class_names is None:
        class_names = [f"class_{i}" for i in range(num_classes)]

    per_class: dict[str, dict[str, float]] = {}
    for i, name in enumerate(class_names):
        if i < len(precision):
            per_class[name] = {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
    }


def compute_per_class_f1(
    y_true: npt.NDArray[np.int64] | torch.Tensor | list[int],
    y_pred: npt.NDArray[np.int64] | torch.Tensor | list[int],
    class_names: list[str] | None = None,
) -> dict[str, float]:
    """Compute per-class F1 scores.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        class_names: Optional list of class names.

    Returns:
        Dictionary mapping class names to F1 scores.
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    _, _, f1, _ = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)

    if class_names is None:
        class_names = [f"class_{i}" for i in range(len(f1))]

    return {name: float(f1[i]) for i, name in enumerate(class_names) if i < len(f1)}


def check_minority_class_f1(
    per_class_f1: dict[str, float],
    min_threshold: float = 0.30,
) -> tuple[bool, list[str]]:
    """Check if all classes meet minimum F1 threshold.

    Used to verify no catastrophic minority class collapse.

    Args:
        per_class_f1: Dictionary of class name -> F1 score.
        min_threshold: Minimum required F1 score per class.

    Returns:
        Tuple of (all_pass, failing_classes).
    """
    failing = [name for name, f1 in per_class_f1.items() if f1 < min_threshold]
    return len(failing) == 0, failing
