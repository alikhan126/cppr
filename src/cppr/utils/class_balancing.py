"""Class balancing utilities for imbalanced SEOSS-12 classification.

This module provides reusable components for computing class weights from the
train split, configuring weighted loss functions in PyTorch, and exporting
weights as artifacts for reproducibility.

The 12-project SEOSS dataset exhibits moderate class imbalance (Gini ≈ 0.437),
with majority projects like spark (~22%) dominating minority projects like
izpack (~0.6%). Class weighting scales the loss per class to reduce bias
toward majority projects.

Example:
    >>> from cppr.utils.class_balancing import compute_class_weights, get_weighted_loss
    >>> import numpy as np
    >>> train_labels = np.load("data/splits/seoss12/labels.npy")[train_idx]
    >>> weights = compute_class_weights(train_labels, strategy="inverse_frequency")
    >>> criterion = get_weighted_loss(weights, device="cuda")
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn

# Strategy type alias for type checking
WeightingStrategy = Literal["inverse_frequency", "balanced", "sqrt_inverse", "effective_number"]


def compute_gini_coefficient(counts: list[int] | npt.NDArray[Any]) -> float:
    """Compute the Gini coefficient for class imbalance measurement.

    The Gini coefficient measures inequality in a distribution:
    - 0 = perfect equality (all classes have same count)
    - 1 = maximum inequality (one class has all samples)

    Args:
        counts: Array of class counts.

    Returns:
        Gini coefficient in [0, 1].

    Example:
        >>> compute_gini_coefficient([100, 100, 100])  # balanced
        0.0
        >>> compute_gini_coefficient([100, 50, 25])  # imbalanced
        0.286...
    """
    counts_arr = np.array(counts, dtype=np.float64)
    if len(counts_arr) == 0 or counts_arr.sum() == 0:
        return 0.0

    # Sort counts
    sorted_counts = np.sort(counts_arr)
    n = len(sorted_counts)
    cumulative = np.cumsum(sorted_counts)
    total = cumulative[-1]

    # Gini = 1 - 2 * (area under Lorenz curve)
    # Area = sum of (cumulative proportions) / n
    gini = (n + 1 - 2 * np.sum(cumulative) / total) / n
    return float(max(0.0, gini))


def compute_effective_number_of_classes(counts: list[int] | npt.NDArray[Any]) -> float:
    """Compute the effective number of classes using entropy.

    This metric indicates how many classes effectively contribute to the
    dataset. A value close to n_classes means balanced; a value close to 1
    means severe imbalance.

    Args:
        counts: Array of class counts.

    Returns:
        Effective number of classes (1 to n_classes).
    """
    counts_arr = np.array(counts, dtype=np.float64)
    if len(counts_arr) == 0 or counts_arr.sum() == 0:
        return 0.0

    # Compute class probabilities
    probs = counts_arr / counts_arr.sum()

    # Shannon entropy
    # Avoid log(0) by filtering out zero probabilities
    nonzero_probs = probs[probs > 0]
    entropy = -np.sum(nonzero_probs * np.log(nonzero_probs))

    # Effective number = exp(entropy)
    return float(np.exp(entropy))


def compute_class_weights(
    labels: npt.NDArray[Any],
    strategy: WeightingStrategy = "inverse_frequency",
    num_classes: int | None = None,
    return_dict: bool = False,
    label_names: list[str] | None = None,
) -> torch.Tensor | dict[str, Any]:
    """Compute class weights for imbalanced 12-class SEOSS classification.

    Weights are computed from the provided labels (typically train split only)
    to prevent data leakage. Higher weights are assigned to minority classes
    to balance the loss contribution.

    Args:
        labels: 1D array of class labels (e.g., [0, 11] for 12 classes).
        strategy: Weighting strategy to use:
            - "inverse_frequency" or "balanced": w_i = N / (C * count_i)
            - "sqrt_inverse": w_i = sqrt(N / count_i), less aggressive
            - "effective_number": Cui et al. CVPR 2019 reweighting
        num_classes: Number of classes. If None, inferred from labels.
        return_dict: If True, return dict with weights and metadata.
        label_names: Optional list of class names aligned with indices.

    Returns:
        torch.FloatTensor of shape (num_classes,) with one weight per class.
        If return_dict=True, returns dict with keys:
            - weights: torch.FloatTensor
            - strategy: str
            - class_counts: dict[int, int]
            - imbalance_metrics: dict

    Raises:
        ValueError: If strategy is unknown or labels array is empty.

    Example:
        >>> labels = np.array([0, 0, 0, 1, 1, 2])  # 3:2:1 distribution
        >>> weights = compute_class_weights(labels, strategy="inverse_frequency")
        >>> weights  # minority class 2 has highest weight
        tensor([0.6667, 1.0000, 2.0000])
    """
    if len(labels) == 0:
        raise ValueError("Labels array cannot be empty")

    labels = np.asarray(labels).flatten()
    n_samples = len(labels)
    class_counts = Counter(int(lbl) for lbl in labels)

    # Infer number of classes
    if num_classes is None:
        num_classes = max(class_counts.keys()) + 1

    # Ensure all classes have at least a count (0 if missing)
    for c in range(num_classes):
        if c not in class_counts:
            class_counts[c] = 0

    # Compute weights based on strategy
    weights: dict[int, float] = {}

    if strategy in ("inverse_frequency", "balanced"):
        # Standard inverse frequency: w_i = N / (C * count_i)
        # Same as sklearn's compute_class_weight with class_weight="balanced"
        for cls, count in class_counts.items():
            if count > 0:
                weights[cls] = n_samples / (num_classes * count)
            else:
                # Assign max weight for missing classes (edge case)
                weights[cls] = n_samples / num_classes

    elif strategy == "sqrt_inverse":
        # Square root of inverse frequency (less aggressive reweighting)
        for cls, count in class_counts.items():
            if count > 0:
                weights[cls] = np.sqrt(n_samples / count)
            else:
                weights[cls] = np.sqrt(n_samples)

    elif strategy == "effective_number":
        # Cui et al., "Class-Balanced Loss Based on Effective Number of Samples"
        # CVPR 2019. Uses beta to control the rate of weight increase.
        beta = 0.9999  # Common default for large datasets
        for cls, count in class_counts.items():
            if count > 0:
                effective_num = 1.0 - (beta**count)
                weights[cls] = (1.0 - beta) / effective_num
            else:
                # Max weight for missing class
                weights[cls] = 1.0

    else:
        raise ValueError(
            f"Unknown strategy: {strategy}. "
            f"Must be one of: inverse_frequency, balanced, sqrt_inverse, effective_number"
        )

    # Create weight tensor aligned with class indices
    weight_list = [weights[c] for c in range(num_classes)]
    weight_tensor = torch.FloatTensor(weight_list)

    if not return_dict:
        return weight_tensor

    # Build metadata dict
    counts_list = [class_counts[c] for c in range(num_classes)]

    # Compute imbalance metrics
    nonzero_counts = [c for c in counts_list if c > 0]
    imbalance_ratio = max(nonzero_counts) / min(nonzero_counts) if len(nonzero_counts) > 1 else 1.0

    return {
        "weights": weight_tensor,
        "strategy": strategy,
        "n_samples": n_samples,
        "n_classes": num_classes,
        "class_counts": dict(class_counts),
        "label_names": label_names,
        "imbalance_metrics": {
            "gini_coefficient": round(compute_gini_coefficient(counts_list), 4),
            "imbalance_ratio": round(imbalance_ratio, 2),
            "effective_classes": round(compute_effective_number_of_classes(counts_list), 2),
        },
    }


class FocalLoss(nn.Module):
    """Focal Loss for dense object detection and imbalanced classification.

    Implements the focal loss from Lin et al., "Focal Loss for Dense Object
    Detection", ICCV 2017. Focal loss down-weights well-classified examples
    and focuses training on hard negatives.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        alpha: Per-class weights tensor of shape (num_classes,).
            If None, no class weighting is applied.
        gamma: Focusing parameter (default 2.0). Higher gamma increases
            focus on hard examples. gamma=0 is equivalent to cross-entropy.
        reduction: Reduction mode ("mean", "sum", or "none").

    Example:
        >>> focal_loss = FocalLoss(alpha=class_weights, gamma=2.0)
        >>> loss = focal_loss(logits, targets)
    """

    alpha: torch.Tensor | None

    def __init__(
        self,
        alpha: torch.Tensor | None = None,
        gamma: float = 2.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.register_buffer("alpha", alpha)
        self.gamma = gamma
        self.reduction = reduction
        self._ce_loss = nn.CrossEntropyLoss(reduction="none")

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute focal loss.

        Args:
            inputs: Logits of shape (N, C) where C is number of classes.
            targets: Ground truth labels of shape (N,).

        Returns:
            Focal loss (scalar if reduction != "none", else shape (N,)).
        """
        # Standard cross-entropy loss (unreduced)
        ce_loss = self._ce_loss(inputs, targets)

        # Compute pt (probability of true class)
        pt = torch.exp(-ce_loss)

        # Focal term: (1 - pt)^gamma
        focal_term = (1 - pt) ** self.gamma

        # Apply per-class alpha weights if provided
        if self.alpha is not None:
            # Gather alpha for each sample's true class
            alpha_t = self.alpha.to(inputs.device)[targets]
            focal_loss: torch.Tensor = alpha_t * focal_term * ce_loss
        else:
            focal_loss = focal_term * ce_loss

        # Apply reduction
        if self.reduction == "mean":
            result: torch.Tensor = focal_loss.mean()
            return result
        elif self.reduction == "sum":
            result = focal_loss.sum()
            return result
        else:
            return focal_loss


def get_weighted_loss(
    class_weights: torch.Tensor,
    loss_type: str = "cross_entropy",
    reduction: str = "mean",
    device: str | torch.device = "cuda",
    label_smoothing: float = 0.0,
    focal_gamma: float = 2.0,
) -> nn.Module:
    """Create a weighted loss function for imbalanced classification.

    Factory function that returns a configured PyTorch loss module with
    class weights moved to the specified device.

    Args:
        class_weights: Tensor of shape (num_classes,) with per-class weights.
        loss_type: Type of loss function:
            - "cross_entropy": Standard weighted cross-entropy loss
            - "label_smoothing": Cross-entropy with label smoothing
            - "focal": Focal loss (Lin et al. 2017)
        reduction: Reduction mode ("mean", "sum", or "none").
        device: Device to move weights to ("cuda", "cpu", "mps").
        label_smoothing: Label smoothing factor (0.0-1.0), only for
            loss_type="cross_entropy" or "label_smoothing".
        focal_gamma: Focusing parameter for focal loss (default 2.0).

    Returns:
        Configured nn.Module loss function.

    Raises:
        ValueError: If loss_type is unknown.

    Example:
        >>> weights = compute_class_weights(train_labels)
        >>> criterion = get_weighted_loss(weights, device="cuda")
        >>> loss = criterion(logits, labels)
    """
    # Move weights to device
    weights = class_weights.to(device)

    if loss_type == "cross_entropy":
        return nn.CrossEntropyLoss(
            weight=weights,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )

    if loss_type == "label_smoothing":
        # Explicit label smoothing (convenience alias)
        return nn.CrossEntropyLoss(
            weight=weights,
            reduction=reduction,
            label_smoothing=label_smoothing if label_smoothing > 0 else 0.1,
        )

    if loss_type == "focal":
        return FocalLoss(
            alpha=weights,
            gamma=focal_gamma,
            reduction=reduction,
        )

    raise ValueError(
        f"Unknown loss_type: {loss_type}. Must be one of: cross_entropy, label_smoothing, focal"
    )


def save_class_weights(
    weights_info: dict[str, Any],
    output_path: str | Path,
    label_vocab: dict[str, int] | None = None,
    split: str = "train",
    dataset: str = "seoss12",
) -> None:
    """Export class weights and metadata to JSON for reproducibility.

    Creates a JSON artifact containing weights, class counts, and imbalance
    metrics that can be loaded for training runs.

    Args:
        weights_info: Dict from compute_class_weights with return_dict=True.
        output_path: Path to save JSON file.
        label_vocab: Optional mapping of class names to indices.
        split: Name of the split weights were computed from.
        dataset: Dataset identifier.

    Example:
        >>> weights_info = compute_class_weights(train_labels, return_dict=True)
        >>> save_class_weights(weights_info, "data/features/seoss12/class_weights.json")
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Build class names list if label_vocab provided
    class_names: list[str] | None = None
    if label_vocab is not None:
        # Invert vocab: index -> name
        idx_to_name = {v: k for k, v in label_vocab.items()}
        class_names = [idx_to_name.get(i, f"class_{i}") for i in range(weights_info["n_classes"])]
    elif weights_info.get("label_names"):
        class_names = weights_info["label_names"]

    # Build weights dict with string keys for JSON
    weights_tensor = weights_info["weights"]
    weights_dict = {str(i): round(float(w), 6) for i, w in enumerate(weights_tensor)}

    # Build class counts dict with names if available
    class_counts_raw = weights_info["class_counts"]
    if class_names:
        class_counts = {class_names[i]: class_counts_raw.get(i, 0) for i in range(len(class_names))}
    else:
        class_counts = {str(k): v for k, v in class_counts_raw.items()}

    export_data = {
        "version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "strategy": weights_info["strategy"],
        "split": split,
        "dataset": dataset,
        "n_samples": weights_info["n_samples"],
        "n_classes": weights_info["n_classes"],
        "weights": weights_dict,
        "class_names": class_names,
        "class_counts": class_counts,
        "imbalance_metrics": weights_info["imbalance_metrics"],
    }

    with output_path.open("w") as f:
        json.dump(export_data, f, indent=2)


def load_class_weights(
    weights_path: str | Path,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Load class weights from a JSON artifact.

    Args:
        weights_path: Path to class_weights.json file.
        device: Device to load weights to.

    Returns:
        torch.FloatTensor of shape (n_classes,) with weights.

    Example:
        >>> weights = load_class_weights("data/features/seoss12/class_weights.json")
        >>> criterion = get_weighted_loss(weights, device="cuda")
    """
    weights_path = Path(weights_path)
    with weights_path.open() as f:
        data = json.load(f)

    weights_dict = data["weights"]
    n_classes = data["n_classes"]

    # Reconstruct tensor in correct order
    weight_list = [float(weights_dict[str(i)]) for i in range(n_classes)]
    return torch.FloatTensor(weight_list).to(device)


def plot_class_weights(
    weights_info: dict[str, Any],
    output_path: str | Path | None = None,
    label_vocab: dict[str, int] | None = None,
    figsize: tuple[int, int] = (12, 5),
) -> Any:
    """Visualize class weights vs class counts.

    Creates a dual-axis plot showing class counts (bar chart, log-scaled)
    and corresponding weights (line plot).

    Args:
        weights_info: Dict from compute_class_weights with return_dict=True.
        output_path: Path to save figure. If None, returns figure object.
        label_vocab: Optional mapping of class names to indices.
        figsize: Figure size tuple.

    Returns:
        matplotlib Figure object if output_path is None.

    Example:
        >>> weights_info = compute_class_weights(train_labels, return_dict=True)
        >>> plot_class_weights(weights_info, "figures/class_weights_distribution.png")
    """
    import matplotlib.pyplot as plt

    n_classes = weights_info["n_classes"]
    class_counts = weights_info["class_counts"]
    weights_tensor = weights_info["weights"]

    # Build class names
    if label_vocab is not None:
        idx_to_name = {v: k for k, v in label_vocab.items()}
        class_names = [idx_to_name.get(i, f"class_{i}") for i in range(n_classes)]
    elif weights_info.get("label_names"):
        class_names = weights_info["label_names"]
    else:
        class_names = [f"class_{i}" for i in range(n_classes)]

    # Extract counts and weights in order
    counts = [class_counts.get(i, 0) for i in range(n_classes)]
    weights = [float(weights_tensor[i]) for i in range(n_classes)]

    # Sort by count (descending) for better visualization
    sorted_indices = np.argsort(counts)[::-1]
    sorted_names = [class_names[i] for i in sorted_indices]
    sorted_counts = [counts[i] for i in sorted_indices]
    sorted_weights = [weights[i] for i in sorted_indices]

    # Create figure with dual y-axes
    fig, ax1 = plt.subplots(figsize=figsize)

    # Bar chart for counts (log scale)
    x = np.arange(n_classes)
    ax1.bar(x, sorted_counts, alpha=0.7, color="#4a90d9", label="Sample Count")
    ax1.set_yscale("log")
    ax1.set_ylabel("Sample Count (log scale)", color="#4a90d9")
    ax1.tick_params(axis="y", labelcolor="#4a90d9")
    ax1.set_xticks(x)
    ax1.set_xticklabels(sorted_names, rotation=45, ha="right")
    ax1.set_xlabel("Project")

    # Line plot for weights on secondary axis
    ax2 = ax1.twinx()
    ax2.plot(x, sorted_weights, "o-", color="#e74c3c", linewidth=2, markersize=8, label="Weight")
    ax2.set_ylabel("Class Weight", color="#e74c3c")
    ax2.tick_params(axis="y", labelcolor="#e74c3c")

    # Title and legend
    strategy = weights_info["strategy"]
    metrics = weights_info["imbalance_metrics"]
    gini = metrics["gini_coefficient"]
    ratio = metrics["imbalance_ratio"]

    ax1.set_title(
        f"Class Weights vs Sample Counts ({strategy})\n"
        f"Gini: {gini:.3f}, Imbalance Ratio: {ratio:.1f}x",
        fontsize=12,
    )

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    plt.tight_layout()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return None

    return fig
