"""CPPR Replay Buffer with Code-Proximity Weighted Sampling.

CPPR-25: Priority-Based Sampling Integration

This module extends the ReplayBuffer with code-proximity weighted sampling
for the CPPR (Code-Proximity Prioritized Replay) algorithm.

Key difference from RandomReplay:
- Random Replay: uniform sampling from buffer
- CPPR: priority sampling based on code similarity to current batch

The sampling weight formula is:
    weight[i] = (1 - β) * uniform + β * softmax(similarity[i] / τ)

Where:
- β (beta) controls the blend (0 = uniform, 1 = pure similarity)
- τ (temperature) controls sharpness of similarity distribution
- similarity is Jaccard similarity of code file paths

Usage:
    from cppr.training.cppr_buffer import CPPRBuffer, create_cppr_mixed_batch

    buffer = CPPRBuffer(capacity=5000, beta=0.3)

    # Add examples during training
    buffer.add(
        text=embedding,
        label=3,
        code_set={101, 234, 567},  # File path vocab indices
        project="spark",
        timestamp=2015,
    )

    # Sample with code-proximity weighting
    current_code_sets = [{101, 234}, {567, 890}]
    replay_batch = buffer.sample_cppr(batch_size=16, current_code_sets=current_code_sets)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from cppr.training.code_proximity import (
    compute_batch_similarity,
    compute_sampling_weights,
)
from cppr.training.replay_buffer import BufferStatistics

logger = logging.getLogger(__name__)


@dataclass
class CPPRSamplingStats:
    """Statistics about CPPR sampling.

    Attributes:
        n_sampled: Number of samples drawn.
        avg_similarity: Average similarity of sampled items.
        max_similarity: Maximum similarity of sampled items.
        avg_weight: Average sampling weight.
        n_with_code: Number of buffer items with code signals.
        n_current_with_code: Number of current batch items with code.
    """

    n_sampled: int
    avg_similarity: float
    max_similarity: float
    avg_weight: float
    n_with_code: int
    n_current_with_code: int

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return {
            "n_sampled": self.n_sampled,
            "avg_similarity": self.avg_similarity,
            "max_similarity": self.max_similarity,
            "avg_weight": self.avg_weight,
            "n_with_code": self.n_with_code,
            "n_current_with_code": self.n_current_with_code,
        }


class CPPRBuffer:
    """Replay buffer with code-proximity weighted sampling.

    CPPR-25: Priority-Based Sampling Integration

    Extends ReplayBuffer to store code sets (file path indices) alongside
    text embeddings, and samples with priority based on code similarity
    to the current training batch.

    Attributes:
        capacity: Maximum number of examples to store.
        feature_dim: Dimension of text embeddings (384 for SBERT).
        beta: Code proximity weight (0 = uniform, 1 = pure similarity).
        temperature: Softmax temperature for weight computation.
        size: Current number of examples in buffer.
        total_seen: Total number of examples seen.
    """

    def __init__(
        self,
        capacity: int = 5000,
        feature_dim: int = 384,
        beta: float = 0.3,
        temperature: float = 1.0,
        similarity_metric: str = "jaccard",
        age_bias: float = 1.0,
        device: str | torch.device = "cpu",
    ) -> None:
        """Initialize the CPPR buffer.

        Args:
            capacity: Maximum buffer size.
            feature_dim: Dimension of text embeddings.
            beta: Code proximity weight in [0, 1].
            temperature: Softmax temperature for weight sharpness.
            similarity_metric: "jaccard" or "cosine".
            age_bias: Exponent for age-weighted eviction (CPPR-29).
                0 = uniform eviction (original behavior).
                1 = linear age weighting (recommended).
                2 = quadratic protection for older samples.
            device: Device for tensor storage.
        """
        self.capacity = capacity
        self.feature_dim = feature_dim
        self.beta = beta
        self.temperature = temperature
        self.similarity_metric = similarity_metric
        self.age_bias = age_bias
        self.device = torch.device(device)

        # Core storage (pre-allocate for efficiency)
        self._text = torch.zeros(capacity, feature_dim, dtype=torch.float32)
        self._labels = torch.zeros(capacity, dtype=torch.long)

        # Code set storage - list of sets for efficient Jaccard
        self._code_sets: list[set[int]] = []

        # Metadata storage
        self._projects: list[str | None] = [None] * capacity
        self._timestamps: list[int | None] = [None] * capacity

        # Buffer state
        self.size = 0
        self.total_seen = 0

        # Random state for reproducibility
        self._rng = np.random.RandomState(42)

        # Sampling statistics for analysis
        self._last_sampling_stats: CPPRSamplingStats | None = None

        logger.info(
            f"Initialized CPPRBuffer: capacity={capacity}, beta={beta}, "
            f"temperature={temperature}, metric={similarity_metric}, age_bias={age_bias}"
        )

    def add(
        self,
        text: torch.Tensor,
        label: int,
        code_set: set[int] | None = None,
        project: str | None = None,
        timestamp: int | None = None,
    ) -> bool:
        """Add an example to the buffer with age-weighted eviction.

        CPPR-29: Uses age-weighted eviction when buffer is full.
        Newer samples are more likely to be evicted, protecting older samples
        from catastrophic forgetting.

        When age_bias=0, falls back to uniform random eviction (Algorithm R).

        Args:
            text: Text embedding tensor of shape (feature_dim,).
            label: Class label (integer).
            code_set: Set of file path vocabulary indices.
            project: Project name (optional).
            timestamp: Year/timestamp (optional).

        Returns:
            True if added to buffer, False if rejected.
        """
        self.total_seen += 1

        # Ensure text is detached and on CPU
        text = text.detach().cpu() if text.device != torch.device("cpu") else text.detach()

        # Handle None code_set
        if code_set is None:
            code_set = set()

        if self.size < self.capacity:
            # Buffer not full: add directly
            idx = self.size
            self._text[idx] = text
            self._labels[idx] = label
            self._code_sets.append(code_set)
            self._projects[idx] = project
            self._timestamps[idx] = timestamp
            self.size += 1
            return True
        else:
            # Buffer full: decide whether to add using reservoir probability
            # Accept with probability capacity/total_seen (same as Algorithm R)
            accept_prob = self.capacity / self.total_seen
            if self._rng.random() > accept_prob:
                return False  # Reject this sample

            # Sample was accepted - now choose which buffer item to evict
            if self.age_bias == 0.0 or timestamp is None:
                # Uniform eviction (original Algorithm R behavior)
                victim_idx = self._rng.randint(0, self.capacity)
            else:
                # Age-weighted eviction: newer samples more likely to be evicted
                # Compute ages relative to current timestamp
                ages = np.array(
                    [
                        (timestamp - ts) if ts is not None else 0
                        for ts in self._timestamps[: self.size]
                    ],
                    dtype=np.float64,
                )

                # Clamp negative ages (edge case where timestamps are out of order)
                ages = np.maximum(ages, 0)

                # Eviction weight: inversely proportional to age
                # weight[i] = 1 / (age[i] + 1)^age_bias
                # Newer samples (low age) get higher eviction probability
                # Older samples (high age) are protected
                eviction_weights = 1.0 / (ages + 1) ** self.age_bias

                # Normalize to probability distribution
                eviction_weights = eviction_weights / eviction_weights.sum()

                # Choose victim weighted by recency
                victim_idx = self._rng.choice(self.size, p=eviction_weights)

            # Replace victim with new sample
            self._text[victim_idx] = text
            self._labels[victim_idx] = label
            self._code_sets[victim_idx] = code_set
            self._projects[victim_idx] = project
            self._timestamps[victim_idx] = timestamp
            return True

    def sample_uniform(self, batch_size: int) -> dict[str, Any]:
        """Sample uniformly (same as Random Replay).

        Args:
            batch_size: Number of examples to sample.

        Returns:
            Dictionary with sampled examples.
        """
        if self.size == 0:
            raise ValueError("Cannot sample from empty buffer")

        actual_batch_size = min(batch_size, self.size)

        if actual_batch_size == self.size:
            indices: npt.NDArray[np.intp] = np.arange(self.size, dtype=np.intp)
            self._rng.shuffle(indices)
        else:
            indices = self._rng.choice(self.size, size=actual_batch_size, replace=False)

        return {
            "text": self._text[indices].clone(),
            "label": self._labels[indices].clone(),
            "code_set": [self._code_sets[i] for i in indices],
            "project": [self._projects[i] for i in indices],
            "timestamp": [self._timestamps[i] for i in indices],
            "indices": indices.tolist(),
        }

    def sample_cppr(
        self,
        batch_size: int,
        current_code_sets: list[set[int]],
    ) -> dict[str, Any]:
        """Sample with code-proximity weighted priorities.

        Computes similarity between each buffer item and the current
        batch, then samples with probability proportional to:
            (1 - β) * uniform + β * softmax(similarity / τ)

        Args:
            batch_size: Number of examples to sample.
            current_code_sets: Code sets from current training batch.

        Returns:
            Dictionary with sampled examples and sampling metadata.
        """
        if self.size == 0:
            raise ValueError("Cannot sample from empty buffer")

        actual_batch_size = min(batch_size, self.size)

        # Get buffer code sets
        buffer_code_sets = self._code_sets[: self.size]

        # Compute similarities to current batch
        similarities = compute_batch_similarity(
            current_code_sets=current_code_sets,
            buffer_code_sets=buffer_code_sets,
            aggregation="max",
            metric=self.similarity_metric,
        )

        # Convert to sampling weights
        weights = compute_sampling_weights(
            similarities=similarities,
            beta=self.beta,
            temperature=self.temperature,
        )

        # Sample indices according to weights
        indices = self._rng.choice(
            self.size,
            size=actual_batch_size,
            replace=False,
            p=weights,
        )

        # Compute sampling statistics
        sampled_similarities = similarities[indices]
        sampled_weights = weights[indices]
        n_with_code = sum(1 for s in buffer_code_sets if len(s) > 0)
        n_current_with_code = sum(1 for s in current_code_sets if len(s) > 0)

        self._last_sampling_stats = CPPRSamplingStats(
            n_sampled=actual_batch_size,
            avg_similarity=float(sampled_similarities.mean()),
            max_similarity=float(sampled_similarities.max())
            if len(sampled_similarities) > 0
            else 0.0,
            avg_weight=float(sampled_weights.mean()),
            n_with_code=n_with_code,
            n_current_with_code=n_current_with_code,
        )

        return {
            "text": self._text[indices].clone(),
            "label": self._labels[indices].clone(),
            "code_set": [self._code_sets[i] for i in indices],
            "project": [self._projects[i] for i in indices],
            "timestamp": [self._timestamps[i] for i in indices],
            "indices": indices.tolist(),
            "similarities": sampled_similarities.tolist(),
            "weights": sampled_weights.tolist(),
        }

    def get_last_sampling_stats(self) -> CPPRSamplingStats | None:
        """Get statistics from the last sample_cppr call."""
        return self._last_sampling_stats

    def get_statistics(
        self,
        all_years: list[int] | None = None,
        current_year: int | None = None,
    ) -> BufferStatistics:
        """Compute buffer statistics (same as ReplayBuffer)."""
        # Project distribution
        project_dist: dict[str, int] = {}
        for i in range(self.size):
            proj = self._projects[i] or "unknown"
            project_dist[proj] = project_dist.get(proj, 0) + 1

        # Year distribution
        year_dist: dict[int, int] = {}
        for i in range(self.size):
            year = self._timestamps[i]
            if year is not None:
                year_dist[year] = year_dist.get(year, 0) + 1

        # Coverage calculation
        coverage = 0.0
        if all_years:
            years_in_buffer = set(year_dist.keys())
            covered = len(years_in_buffer.intersection(set(all_years)))
            coverage = covered / len(all_years)

        # Age histogram
        age_hist: dict[int, int] = {}
        if current_year is not None:
            for i in range(self.size):
                ts = self._timestamps[i]
                if ts is not None:
                    age = current_year - ts
                    age_hist[age] = age_hist.get(age, 0) + 1

        return BufferStatistics(
            size=self.size,
            capacity=self.capacity,
            total_seen=self.total_seen,
            project_distribution=project_dist,
            year_distribution=year_dist,
            coverage=coverage,
            age_histogram=age_hist,
        )

    def get_code_coverage_stats(self) -> dict[str, Any]:
        """Get statistics about code coverage in buffer.

        Returns:
            Dictionary with code coverage statistics.
        """
        n_with_code = sum(1 for s in self._code_sets[: self.size] if len(s) > 0)
        avg_set_size = (
            np.mean([len(s) for s in self._code_sets[: self.size]]) if self.size > 0 else 0.0
        )

        return {
            "n_with_code": n_with_code,
            "n_without_code": self.size - n_with_code,
            "pct_with_code": n_with_code / self.size if self.size > 0 else 0.0,
            "avg_code_set_size": float(avg_set_size),
        }

    def get_label_distribution(self) -> dict[int, int]:
        """Get distribution of labels in the buffer."""
        if self.size == 0:
            return {}

        labels = self._labels[: self.size].numpy()
        unique, counts = np.unique(labels, return_counts=True)
        return {int(u): int(c) for u, c in zip(unique, counts, strict=True)}

    def state_dict(self) -> dict[str, Any]:
        """Get buffer state for checkpointing."""
        return {
            "capacity": self.capacity,
            "feature_dim": self.feature_dim,
            "beta": self.beta,
            "temperature": self.temperature,
            "similarity_metric": self.similarity_metric,
            "age_bias": self.age_bias,
            "size": self.size,
            "total_seen": self.total_seen,
            "text": self._text[: self.size].clone(),
            "labels": self._labels[: self.size].clone(),
            "code_sets": [set(s) for s in self._code_sets[: self.size]],
            "projects": self._projects[: self.size].copy(),
            "timestamps": self._timestamps[: self.size].copy(),
            "rng_state": self._rng.get_state(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Load buffer state from checkpoint."""
        self.capacity = state["capacity"]
        self.feature_dim = state["feature_dim"]
        self.beta = state.get("beta", 0.3)
        self.temperature = state.get("temperature", 1.0)
        self.similarity_metric = state.get("similarity_metric", "jaccard")
        self.age_bias = state.get("age_bias", 1.0)
        self.size = state["size"]
        self.total_seen = state["total_seen"]

        # Resize if needed
        if self._text.shape[0] != self.capacity:
            self._text = torch.zeros(self.capacity, self.feature_dim, dtype=torch.float32)
            self._labels = torch.zeros(self.capacity, dtype=torch.long)
            self._projects = [None] * self.capacity
            self._timestamps = [None] * self.capacity

        # Load data
        self._text[: self.size] = state["text"]
        self._labels[: self.size] = state["labels"]
        self._code_sets = [set(s) for s in state["code_sets"]]
        self._projects[: self.size] = state["projects"]
        self._timestamps[: self.size] = state["timestamps"]

        # Restore RNG state
        if "rng_state" in state:
            self._rng.set_state(state["rng_state"])

        logger.info(
            f"Loaded CPPRBuffer state: size={self.size}, "
            f"total_seen={self.total_seen}, beta={self.beta}, age_bias={self.age_bias}"
        )

    def clear(self) -> None:
        """Clear all examples from the buffer."""
        self.size = 0
        self.total_seen = 0
        self._text.zero_()
        self._labels.zero_()
        self._code_sets = []
        self._projects = [None] * self.capacity
        self._timestamps = [None] * self.capacity
        self._last_sampling_stats = None

    def __len__(self) -> int:
        """Return current buffer size."""
        return self.size

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"CPPRBuffer(capacity={self.capacity}, size={self.size}, "
            f"beta={self.beta}, temperature={self.temperature}, age_bias={self.age_bias})"
        )


def create_cppr_mixed_batch(
    current_text: torch.Tensor,
    current_labels: torch.Tensor,
    current_code_sets: list[set[int]],
    buffer: CPPRBuffer,
    replay_ratio: float = 0.5,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create a mixed batch from current data and CPPR buffer.

    Args:
        current_text: Current batch text embeddings (batch_size, feature_dim).
        current_labels: Current batch labels (batch_size,).
        current_code_sets: Code sets for current batch items.
        buffer: CPPRBuffer to sample from.
        replay_ratio: Fraction of batch to fill with replay samples.
        device: Device to place tensors on.

    Returns:
        Tuple of (mixed_text, mixed_labels) tensors.
    """
    device = torch.device(device)
    batch_size = current_text.shape[0]

    if buffer.size == 0:
        # Empty buffer: return current batch as-is
        return current_text.to(device), current_labels.to(device)

    # Calculate split sizes
    n_replay = int(batch_size * replay_ratio)
    n_current = batch_size - n_replay

    # Ensure we don't request more replay samples than available
    n_replay = min(n_replay, buffer.size)
    n_current = batch_size - n_replay

    # Sample from buffer with CPPR weighting
    replay_batch = buffer.sample_cppr(n_replay, current_code_sets)

    # Combine current and replay samples
    mixed_text = torch.cat(
        [
            current_text[:n_current].to(device),
            replay_batch["text"].to(device),
        ],
        dim=0,
    )

    mixed_labels = torch.cat(
        [
            current_labels[:n_current].to(device),
            replay_batch["label"].to(device),
        ],
        dim=0,
    )

    return mixed_text, mixed_labels
