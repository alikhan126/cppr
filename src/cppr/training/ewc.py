"""Elastic Weight Consolidation (EWC) for Continual Learning.

CPPR-21: Elastic Weight Consolidation Baseline

Implements EWC as a regularization-based continual learning method that mitigates
catastrophic forgetting by adding a quadratic penalty on changes to parameters
deemed important for past tasks.

Key components:
- Diagonal Fisher Information Matrix (FIM) computation
- EWC loss term: L_EWC = (λ/2) * Σ_i F_i * (θ_i - θ*_i)²
- Online EWC with Fisher consolidation across tasks

References:
    Kirkpatrick et al. (2017). "Overcoming catastrophic forgetting in neural networks"
    https://www.pnas.org/doi/10.1073/pnas.1611835114

Usage:
    from cppr.training.ewc import EWCState, compute_fisher, ewc_penalty

    # After training on task t, compute Fisher
    fisher = compute_fisher(model, dataloader, device)

    # Create EWC state
    ewc_state = EWCState(
        fisher=fisher,
        params_star={n: p.detach().clone() for n, p in model.named_parameters()},
    )

    # During training on task t+1, add EWC penalty
    loss = criterion(logits, labels) + ewc_penalty(model, ewc_state, lambda_ewc=1000)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

# Type alias for DataLoader with Any type parameter
DataLoaderType = "DataLoader[Any]"

logger = logging.getLogger(__name__)


class EWCState(NamedTuple):
    """State container for EWC regularization.

    Stores the diagonal Fisher Information Matrix and reference parameters
    (θ*) from previous tasks.

    Attributes:
        fisher: Dict mapping parameter name -> diagonal Fisher estimate (F_i).
        params_star: Dict mapping parameter name -> reference parameters (θ*_i).
    """

    fisher: dict[str, torch.Tensor]
    params_star: dict[str, torch.Tensor]

    def to_device(self, device: torch.device) -> EWCState:
        """Move EWC state to specified device.

        Args:
            device: Target device.

        Returns:
            New EWCState with tensors on the specified device.
        """
        return EWCState(
            fisher={k: v.to(device) for k, v in self.fisher.items()},
            params_star={k: v.to(device) for k, v in self.params_star.items()},
        )

    def memory_footprint_mb(self) -> float:
        """Calculate memory footprint of the EWC state in megabytes.

        Returns:
            Memory footprint in MB.
        """
        total_bytes = 0
        for v in self.fisher.values():
            total_bytes += v.numel() * v.element_size()
        for v in self.params_star.values():
            total_bytes += v.numel() * v.element_size()
        return total_bytes / (1024 * 1024)


@dataclass
class FisherAnalysis:
    """Analysis of Fisher Information Matrix.

    Provides statistics and visualization data for Fisher diagnostics.
    """

    total_params: int = 0
    per_layer_stats: dict[str, dict[str, float]] = field(default_factory=dict)
    magnitude_histogram: dict[str, int] = field(default_factory=dict)
    top_k_params: list[tuple[str, int, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return {
            "total_params": self.total_params,
            "per_layer_stats": self.per_layer_stats,
            "magnitude_histogram": self.magnitude_histogram,
            "top_k_params": [
                {"name": n, "index": i, "value": float(v)} for n, i, v in self.top_k_params
            ],
        }


def compute_fisher(
    model: nn.Module,
    dataloader: DataLoader[Any],
    device: torch.device,
    max_batches: int | None = None,
    empirical: bool = True,
) -> dict[str, torch.Tensor]:
    """Compute diagonal Fisher Information Matrix for a task.

    Uses the empirical Fisher approximation where we compute squared gradients
    of the log-likelihood on the true labels. This is efficient and works well
    in practice.

    Formula (diagonal approximation):
        F_i = E_{(x,y)~D} [(∂ log p(y|x,θ) / ∂θ_i)²]

    Args:
        model: The neural network model.
        dataloader: DataLoader for the task's data.
        device: Device for computation.
        max_batches: Maximum batches to process (None = all).
        empirical: If True, use empirical Fisher (gradients of true labels).
                   If False, use true Fisher (sample from model's predictions).

    Returns:
        Dictionary mapping parameter name to diagonal Fisher estimate.
    """
    model.eval()  # Use eval mode for consistent behavior
    fisher: dict[str, torch.Tensor] = {}

    # Initialize Fisher accumulators
    for name, param in model.named_parameters():
        if param.requires_grad:
            fisher[name] = torch.zeros_like(param, device=device)

    n_samples = 0
    n_batches = 0

    for batch in dataloader:
        # Move data to device
        text = batch["text"].to(device)
        labels = batch["label"].to(device)
        batch_size = text.shape[0]

        # For each sample, compute gradient of log-likelihood
        for i in range(batch_size):
            model.zero_grad()

            # Forward pass for single sample
            logits = model(text[i : i + 1])

            if empirical:
                # Empirical Fisher: use true label
                log_prob = F.log_softmax(logits, dim=1)
                log_likelihood = log_prob[0, labels[i]]
            else:
                # True Fisher: sample from model's distribution
                probs = F.softmax(logits, dim=1)
                sampled_label = torch.multinomial(probs, 1).squeeze()
                log_prob = F.log_softmax(logits, dim=1)
                log_likelihood = log_prob[0, sampled_label]

            # Backward pass to get gradients
            log_likelihood.backward()  # type: ignore[no-untyped-call]

            # Accumulate squared gradients
            for name, param in model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    fisher[name] += param.grad.detach() ** 2

            n_samples += 1

        n_batches += 1
        if max_batches is not None and n_batches >= max_batches:
            break

    # Average over samples
    if n_samples > 0:
        for name in fisher:
            fisher[name] /= n_samples

    logger.info(f"Computed Fisher on {n_samples} samples ({n_batches} batches)")

    return fisher


def compute_fisher_batched(
    model: nn.Module,
    dataloader: DataLoader[Any],
    device: torch.device,
    max_batches: int | None = None,
) -> dict[str, torch.Tensor]:
    """Compute diagonal Fisher using batch-level gradient aggregation.

    This is a faster approximation that computes gradients at the batch level
    rather than sample level. Less accurate but significantly faster.

    Args:
        model: The neural network model.
        dataloader: DataLoader for the task's data.
        device: Device for computation.
        max_batches: Maximum batches to process (None = all).

    Returns:
        Dictionary mapping parameter name to diagonal Fisher estimate.
    """
    model.eval()
    fisher: dict[str, torch.Tensor] = {}

    # Initialize Fisher accumulators
    for name, param in model.named_parameters():
        if param.requires_grad:
            fisher[name] = torch.zeros_like(param, device=device)

    n_samples = 0
    n_batches = 0

    for batch in dataloader:
        text = batch["text"].to(device)
        labels = batch["label"].to(device)
        batch_size = text.shape[0]

        model.zero_grad()

        # Forward pass
        logits = model(text)
        log_probs = F.log_softmax(logits, dim=1)

        # NLL loss for Fisher computation (not cross-entropy for gradient)
        nll = F.nll_loss(log_probs, labels, reduction="sum")

        # Backward pass
        nll.backward()  # type: ignore[no-untyped-call]

        # Accumulate squared gradients
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                # Scale by batch size since we used sum reduction
                fisher[name] += (param.grad.detach() ** 2) * batch_size

        n_samples += batch_size
        n_batches += 1

        if max_batches is not None and n_batches >= max_batches:
            break

    # Average over samples
    if n_samples > 0:
        for name in fisher:
            fisher[name] /= n_samples

    logger.info(f"Computed batched Fisher on {n_samples} samples ({n_batches} batches)")

    return fisher


def consolidate_ewc_state(
    old_state: EWCState | None,
    new_state: EWCState,
    gamma: float = 1.0,
) -> EWCState:
    """Consolidate EWC states for Online EWC.

    Combines the Fisher and reference parameters from previous tasks with
    the new task's Fisher. This enables memory-efficient continual learning
    without storing separate Fisher matrices for each task.

    Formula:
        F_total = γ * F_old + F_new
        θ* = θ_new (always use latest parameters)

    Args:
        old_state: Previous EWC state (None for first task).
        new_state: New EWC state from current task.
        gamma: Decay factor for old Fisher (1.0 = full retention).

    Returns:
        Consolidated EWCState for Online EWC.
    """
    if old_state is None:
        return new_state

    consolidated_fisher: dict[str, torch.Tensor] = {}

    # Combine Fisher matrices
    for name in new_state.fisher:
        if name in old_state.fisher:
            # Weighted sum: γ * F_old + F_new
            consolidated_fisher[name] = gamma * old_state.fisher[name] + new_state.fisher[name]
        else:
            # New parameter (shouldn't happen with fixed architecture)
            consolidated_fisher[name] = new_state.fisher[name]

    # Use latest parameters as reference
    return EWCState(
        fisher=consolidated_fisher,
        params_star=new_state.params_star,
    )


def ewc_penalty(
    model: nn.Module,
    ewc_state: EWCState | None,
    lambda_ewc: float = 1000.0,
) -> torch.Tensor:
    """Compute EWC regularization penalty.

    Formula:
        L_EWC = (λ/2) * Σ_i F_i * (θ_i - θ*_i)²

    Args:
        model: Current model with parameters θ.
        ewc_state: EWC state with Fisher and θ*.
        lambda_ewc: Regularization strength λ.

    Returns:
        EWC penalty tensor (scalar).
    """
    if ewc_state is None:
        return torch.tensor(0.0)

    # Get device from first model parameter
    device = next(model.parameters()).device
    penalty = torch.tensor(0.0, device=device)

    for name, param in model.named_parameters():
        if name in ewc_state.fisher and name in ewc_state.params_star:
            # Get Fisher and reference on same device as param
            f_i = ewc_state.fisher[name].to(device)
            theta_star = ewc_state.params_star[name].to(device)

            # EWC term: F_i * (θ_i - θ*_i)²
            diff = param - theta_star
            penalty = penalty + (f_i * diff.pow(2)).sum()

    # Scale by λ/2
    return 0.5 * lambda_ewc * penalty


def analyze_fisher(
    fisher: dict[str, torch.Tensor],
    top_k: int = 20,
) -> FisherAnalysis:
    """Analyze Fisher Information Matrix for diagnostics.

    Computes statistics per layer and identifies the most important parameters.

    Args:
        fisher: Dictionary mapping parameter name to Fisher diagonal.
        top_k: Number of top important parameters to track.

    Returns:
        FisherAnalysis with statistics and diagnostics.
    """
    analysis = FisherAnalysis()

    total_params = 0
    all_values: list[tuple[str, int, float]] = []

    for name, f in fisher.items():
        f_numpy = f.detach().cpu().numpy().flatten()
        n_params = len(f_numpy)
        total_params += n_params

        # Per-layer statistics
        analysis.per_layer_stats[name] = {
            "n_params": n_params,
            "mean": float(f_numpy.mean()),
            "std": float(f_numpy.std()),
            "min": float(f_numpy.min()),
            "max": float(f_numpy.max()),
            "median": float(f_numpy[n_params // 2]),  # Approx median
            "sparsity": float((f_numpy < 1e-6).sum() / n_params),
        }

        # Track all values for top-k
        for i, v in enumerate(f_numpy):
            all_values.append((name, i, float(v)))

    analysis.total_params = total_params

    # Sort by value and get top-k
    all_values.sort(key=lambda x: x[2], reverse=True)
    analysis.top_k_params = all_values[:top_k]

    # Create log-scale histogram of magnitudes
    bins = ["<1e-8", "1e-8 to 1e-6", "1e-6 to 1e-4", "1e-4 to 1e-2", "1e-2 to 1", ">1"]
    histogram = dict.fromkeys(bins, 0)

    for _, _, v in all_values:
        if v < 1e-8:
            histogram["<1e-8"] += 1
        elif v < 1e-6:
            histogram["1e-8 to 1e-6"] += 1
        elif v < 1e-4:
            histogram["1e-6 to 1e-4"] += 1
        elif v < 1e-2:
            histogram["1e-4 to 1e-2"] += 1
        elif v < 1:
            histogram["1e-2 to 1"] += 1
        else:
            histogram[">1"] += 1

    analysis.magnitude_histogram = histogram

    return analysis


def create_ewc_state_from_model(
    model: nn.Module,
    dataloader: DataLoader[Any],
    device: torch.device,
    max_batches: int | None = 64,
    use_batched: bool = True,
) -> EWCState:
    """Create EWC state from model after training on a task.

    Convenience function that computes Fisher and creates an EWCState
    in a single call.

    Args:
        model: Trained model.
        dataloader: DataLoader for the task's data.
        device: Device for computation.
        max_batches: Maximum batches for Fisher computation.
        use_batched: If True, use faster batched Fisher computation.

    Returns:
        EWCState with Fisher and parameter snapshot.
    """
    # Compute Fisher
    if use_batched:
        fisher = compute_fisher_batched(model, dataloader, device, max_batches)
    else:
        fisher = compute_fisher(model, dataloader, device, max_batches)

    # Snapshot parameters
    params_star = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }

    return EWCState(fisher=fisher, params_star=params_star)


def save_ewc_state(ewc_state: EWCState, path: str) -> None:
    """Save EWC state to disk.

    Args:
        ewc_state: EWC state to save.
        path: Output path (.pt file).
    """
    torch.save(
        {
            "fisher": ewc_state.fisher,
            "params_star": ewc_state.params_star,
        },
        path,
    )
    logger.info(f"Saved EWC state to {path}")


def load_ewc_state(path: str, device: torch.device | None = None) -> EWCState:
    """Load EWC state from disk.

    Args:
        path: Path to saved state (.pt file).
        device: Device to load tensors to (None = as saved).

    Returns:
        Loaded EWCState.
    """
    data = torch.load(path, weights_only=False)
    ewc_state = EWCState(
        fisher=data["fisher"],
        params_star=data["params_star"],
    )

    if device is not None:
        ewc_state = ewc_state.to_device(device)

    logger.info(f"Loaded EWC state from {path}")
    return ewc_state
