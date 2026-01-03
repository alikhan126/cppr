"""Experience Replay Buffer for Continual Learning.

CPPR-20: Random Experience Replay Baseline

Implements a fixed-size replay buffer with reservoir sampling for experience
replay in continual learning. The buffer maintains a uniform distribution
over all seen examples regardless of when they were encountered.

Key features:
- Reservoir sampling (Algorithm R) for unbiased insertion
- Uniform random sampling for retrieval
- Buffer statistics tracking (project/temporal coverage, age distribution)
- Efficient tensor storage for fast GPU transfer

Usage:
    from cppr.training.replay_buffer import ReplayBuffer

    buffer = ReplayBuffer(capacity=5000, feature_dim=384)

    # Add examples during training
    buffer.add(
        text=text_embedding,  # (384,)
        label=3,
        project="apache",
        timestamp=2015,
    )

    # Sample for replay
    replay_batch = buffer.sample(batch_size=16)

    # Get buffer statistics
    stats = buffer.get_statistics(all_years=[2001, 2002, ...])

References:
    Vitter, J.S. (1985). "Random Sampling with a Reservoir"
    https://www.cs.umd.edu/~samir/498/vitter.pdf
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

logger = logging.getLogger(__name__)


@dataclass
class BufferStatistics:
    """Statistics about the replay buffer contents.

    Attributes:
        size: Current number of examples in buffer.
        capacity: Maximum buffer capacity.
        total_seen: Total examples seen during training.
        project_distribution: Count of examples per project.
        year_distribution: Count of examples per year.
        coverage: Fraction of all_years with at least one example.
        age_histogram: Distribution of example ages (current_year - timestamp).
    """

    size: int
    capacity: int
    total_seen: int
    project_distribution: dict[str, int] = field(default_factory=dict)
    year_distribution: dict[int, int] = field(default_factory=dict)
    coverage: float = 0.0
    age_histogram: dict[int, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return {
            "size": self.size,
            "capacity": self.capacity,
            "total_seen": self.total_seen,
            "fill_ratio": self.size / self.capacity if self.capacity > 0 else 0.0,
            "project_distribution": self.project_distribution,
            "year_distribution": {str(k): v for k, v in self.year_distribution.items()},
            "temporal_coverage": self.coverage,
            "n_projects": len(self.project_distribution),
            "n_years": len(self.year_distribution),
            "age_histogram": {str(k): v for k, v in self.age_histogram.items()},
        }


class ReplayBuffer:
    """Fixed-size replay buffer with reservoir sampling.

    CPPR-20: Random Experience Replay Baseline

    Maintains a fixed-size buffer of past examples and uses reservoir sampling
    (Algorithm R) for insertion to ensure uniform probability of inclusion
    for all examples seen during training.

    Attributes:
        capacity: Maximum number of examples to store.
        feature_dim: Dimension of text embeddings (384 for SBERT).
        size: Current number of examples in buffer.
        total_seen: Total number of examples seen (for reservoir sampling).
    """

    def __init__(
        self,
        capacity: int = 5000,
        feature_dim: int = 384,
        device: str | torch.device = "cpu",
    ) -> None:
        """Initialize the replay buffer.

        Args:
            capacity: Maximum buffer size (k).
            feature_dim: Dimension of text embeddings.
            device: Device for tensor storage (cpu recommended for large buffers).
        """
        self.capacity = capacity
        self.feature_dim = feature_dim
        self.device = torch.device(device)

        # Core storage (pre-allocate for efficiency)
        self._text = torch.zeros(capacity, feature_dim, dtype=torch.float32)
        self._labels = torch.zeros(capacity, dtype=torch.long)

        # Metadata storage
        self._projects: list[str | None] = [None] * capacity
        self._timestamps: list[int | None] = [None] * capacity

        # Buffer state
        self.size = 0
        self.total_seen = 0

        # Random state for reproducibility
        self._rng = np.random.RandomState(42)

        logger.info(
            f"Initialized ReplayBuffer: capacity={capacity}, "
            f"feature_dim={feature_dim}, device={device}"
        )

    def add(
        self,
        text: torch.Tensor,
        label: int,
        project: str | None = None,
        timestamp: int | None = None,
    ) -> bool:
        """Add an example to the buffer using reservoir sampling.

        Uses Algorithm R (Vitter, 1985) to maintain uniform inclusion
        probability over all seen examples.

        Args:
            text: Text embedding tensor of shape (feature_dim,).
            label: Class label (integer).
            project: Project name (optional, for analysis).
            timestamp: Year/timestamp (optional, for analysis).

        Returns:
            True if the example was added to the buffer, False if rejected.
        """
        self.total_seen += 1

        # Ensure text is detached and on CPU for storage
        text = text.detach().cpu() if text.device != torch.device("cpu") else text.detach()

        # Reservoir sampling: Algorithm R
        if self.size < self.capacity:
            # Buffer not full: add directly
            idx = self.size
            self._text[idx] = text
            self._labels[idx] = label
            self._projects[idx] = project
            self._timestamps[idx] = timestamp
            self.size += 1
            return True
        else:
            # Buffer full: replace with probability capacity/total_seen
            j = self._rng.randint(0, self.total_seen)
            if j < self.capacity:
                self._text[j] = text
                self._labels[j] = label
                self._projects[j] = project
                self._timestamps[j] = timestamp
                return True
            return False

    def add_batch(
        self,
        text: torch.Tensor,
        labels: torch.Tensor,
        projects: list[str | None] | None = None,
        timestamps: list[int | None] | None = None,
    ) -> int:
        """Add a batch of examples to the buffer.

        Args:
            text: Text embeddings of shape (batch_size, feature_dim).
            labels: Labels tensor of shape (batch_size,).
            projects: List of project names (optional).
            timestamps: List of timestamps (optional).

        Returns:
            Number of examples added to the buffer.
        """
        batch_size = text.shape[0]
        added = 0

        # Default to None lists if not provided
        if projects is None:
            projects = [None] * batch_size
        if timestamps is None:
            timestamps = [None] * batch_size

        for i in range(batch_size):
            if self.add(
                text=text[i],
                label=int(labels[i].item()),
                project=projects[i],
                timestamp=timestamps[i],
            ):
                added += 1

        return added

    def sample(self, batch_size: int) -> dict[str, Any]:
        """Sample a random batch from the buffer.

        Performs uniform random sampling over all examples currently in buffer.

        Args:
            batch_size: Number of examples to sample.

        Returns:
            Dictionary with:
                - "text": Tensor of shape (batch_size, feature_dim)
                - "label": Tensor of shape (batch_size,)
                - "project": List of project names
                - "timestamp": List of timestamps
                - "indices": Sampled indices (for debugging)

        Raises:
            ValueError: If buffer is empty or batch_size > buffer size.
        """
        if self.size == 0:
            raise ValueError("Cannot sample from empty buffer")

        # Clamp batch_size to available examples
        actual_batch_size = min(batch_size, self.size)

        # Sample random indices (with replacement if batch_size > size)
        if actual_batch_size == self.size:
            indices: npt.NDArray[np.intp] = np.arange(self.size, dtype=np.intp)
            self._rng.shuffle(indices)
        else:
            indices = self._rng.choice(self.size, size=actual_batch_size, replace=False)

        return {
            "text": self._text[indices].clone(),
            "label": self._labels[indices].clone(),
            "project": [self._projects[i] for i in indices],
            "timestamp": [self._timestamps[i] for i in indices],
            "indices": indices.tolist(),
        }

    def get_statistics(
        self,
        all_years: list[int] | None = None,
        current_year: int | None = None,
    ) -> BufferStatistics:
        """Compute buffer statistics.

        Args:
            all_years: List of all possible years for coverage calculation.
            current_year: Current year for age histogram calculation.

        Returns:
            BufferStatistics object with buffer analysis.
        """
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

    def get_label_distribution(self) -> dict[int, int]:
        """Get distribution of labels in the buffer.

        Returns:
            Dictionary mapping label to count.
        """
        if self.size == 0:
            return {}

        labels = self._labels[: self.size].numpy()
        unique, counts = np.unique(labels, return_counts=True)
        return {int(u): int(c) for u, c in zip(unique, counts, strict=True)}

    def state_dict(self) -> dict[str, Any]:
        """Get buffer state for checkpointing.

        Returns:
            Dictionary containing all buffer state.
        """
        return {
            "capacity": self.capacity,
            "feature_dim": self.feature_dim,
            "size": self.size,
            "total_seen": self.total_seen,
            "text": self._text[: self.size].clone(),
            "labels": self._labels[: self.size].clone(),
            "projects": self._projects[: self.size].copy(),
            "timestamps": self._timestamps[: self.size].copy(),
            "rng_state": self._rng.get_state(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Load buffer state from checkpoint.

        Args:
            state: State dictionary from state_dict().
        """
        self.capacity = state["capacity"]
        self.feature_dim = state["feature_dim"]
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
        self._projects[: self.size] = state["projects"]
        self._timestamps[: self.size] = state["timestamps"]

        # Restore RNG state
        if "rng_state" in state:
            self._rng.set_state(state["rng_state"])

        logger.info(f"Loaded buffer state: size={self.size}, total_seen={self.total_seen}")

    def clear(self) -> None:
        """Clear all examples from the buffer."""
        self.size = 0
        self.total_seen = 0
        self._text.zero_()
        self._labels.zero_()
        self._projects = [None] * self.capacity
        self._timestamps = [None] * self.capacity

    def __len__(self) -> int:
        """Return current buffer size."""
        return self.size

    def __repr__(self) -> str:
        """Return string representation."""
        return (
            f"ReplayBuffer(capacity={self.capacity}, "
            f"size={self.size}, "
            f"total_seen={self.total_seen}, "
            f"feature_dim={self.feature_dim})"
        )


def create_mixed_batch(
    current_text: torch.Tensor,
    current_labels: torch.Tensor,
    buffer: ReplayBuffer,
    replay_ratio: float = 0.5,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create a mixed batch from current data and replay buffer.

    Args:
        current_text: Current batch text embeddings (batch_size, feature_dim).
        current_labels: Current batch labels (batch_size,).
        buffer: ReplayBuffer to sample from.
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

    # Sample from buffer
    replay_batch = buffer.sample(n_replay)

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
