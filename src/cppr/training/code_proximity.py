"""Code Proximity Scoring for CPPR.

CPPR-23/24: Code Feature Extraction and Similarity Scoring

This module provides functionality for computing code-proximity scores
between issues based on their file path trace links. These scores are
used for priority-weighted sampling in the CPPR replay buffer.

Key functions:
- load_code_features(): Load BM25 sparse code signals
- sparse_to_set(): Convert sparse vector to set of non-zero indices
- jaccard_similarity(): Compute Jaccard similarity between sets
- compute_batch_similarity(): Compute max similarity to current batch
- compute_sampling_weights(): Convert similarities to sampling probabilities

Usage:
    from cppr.training.code_proximity import (
        CodeFeatureManager,
        jaccard_similarity,
        compute_sampling_weights,
    )

    # Load code features
    manager = CodeFeatureManager("data/features/seoss12")

    # Get code set for an issue
    code_set = manager.get_code_set(issue_idx=42)

    # Compute similarity
    sim = jaccard_similarity(set_a, set_b)
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import numpy.typing as npt
from scipy import sparse

logger = logging.getLogger(__name__)


# =============================================================================
# Similarity Functions
# =============================================================================


def jaccard_similarity(set_a: set[int], set_b: set[int]) -> float:
    """Compute Jaccard similarity between two sets.

    Jaccard similarity is defined as |A ∩ B| / |A ∪ B|.
    Returns 0.0 if both sets are empty (no code signals).

    Args:
        set_a: First set of file path indices.
        set_b: Second set of file path indices.

    Returns:
        Jaccard similarity score in [0, 1].
    """
    if not set_a and not set_b:
        return 0.0

    intersection = len(set_a & set_b)
    union = len(set_a | set_b)

    if union == 0:
        return 0.0

    return intersection / union


def cosine_similarity_sets(set_a: set[int], set_b: set[int]) -> float:
    """Compute cosine similarity between two binary set vectors.

    For binary vectors, cosine similarity = |A ∩ B| / sqrt(|A| * |B|).
    Returns 0.0 if either set is empty.

    Args:
        set_a: First set of file path indices.
        set_b: Second set of file path indices.

    Returns:
        Cosine similarity score in [0, 1].
    """
    if not set_a or not set_b:
        return 0.0

    intersection = len(set_a & set_b)
    denominator = np.sqrt(len(set_a) * len(set_b))

    if denominator == 0:
        return 0.0

    return float(intersection / denominator)


def compute_pairwise_similarity(
    query_sets: list[set[int]],
    buffer_sets: list[set[int]],
    metric: str = "jaccard",
) -> npt.NDArray[np.float32]:
    """Compute pairwise similarity matrix between query and buffer sets.

    Args:
        query_sets: List of code sets from current batch (length Q).
        buffer_sets: List of code sets from replay buffer (length B).
        metric: Similarity metric - "jaccard" or "cosine".

    Returns:
        Similarity matrix of shape (Q, B) where entry (i, j) is
        the similarity between query_sets[i] and buffer_sets[j].
    """
    n_query = len(query_sets)
    n_buffer = len(buffer_sets)

    if n_query == 0 or n_buffer == 0:
        return np.zeros((n_query, n_buffer), dtype=np.float32)

    sim_fn = jaccard_similarity if metric == "jaccard" else cosine_similarity_sets

    # Compute pairwise similarities
    similarities = np.zeros((n_query, n_buffer), dtype=np.float32)

    for i, q_set in enumerate(query_sets):
        for j, b_set in enumerate(buffer_sets):
            similarities[i, j] = sim_fn(q_set, b_set)

    return similarities


def compute_batch_similarity(
    current_code_sets: list[set[int]],
    buffer_code_sets: list[set[int]],
    aggregation: str = "max",
    metric: str = "jaccard",
) -> npt.NDArray[np.float32]:
    """Compute similarity of each buffer item to the current batch.

    For each buffer item, computes its similarity to all items in the
    current batch and aggregates (max by default).

    Args:
        current_code_sets: Code sets from current training batch.
        buffer_code_sets: Code sets from replay buffer.
        aggregation: How to aggregate similarities - "max" or "mean".
        metric: Similarity metric - "jaccard" or "cosine".

    Returns:
        Array of shape (n_buffer,) with aggregated similarity scores.
    """
    n_buffer = len(buffer_code_sets)

    if not current_code_sets or n_buffer == 0:
        return np.zeros(n_buffer, dtype=np.float32)

    # Compute pairwise similarities: (n_current, n_buffer)
    pairwise = compute_pairwise_similarity(
        query_sets=current_code_sets,
        buffer_sets=buffer_code_sets,
        metric=metric,
    )

    # Aggregate across current batch dimension
    if aggregation == "max":
        return np.asarray(pairwise.max(axis=0), dtype=np.float32)
    elif aggregation == "mean":
        return np.asarray(pairwise.mean(axis=0), dtype=np.float32)
    else:
        raise ValueError(f"Unknown aggregation: {aggregation}")


def compute_sampling_weights(
    similarities: npt.NDArray[np.float32],
    beta: float = 0.3,
    temperature: float = 1.0,
    min_weight: float = 1e-8,
) -> npt.NDArray[np.float64]:
    """Convert similarity scores to sampling probabilities.

    Uses a mixture of uniform and similarity-based weights:
        weight[i] = (1 - β) * uniform + β * softmax(similarity[i] / τ)

    When β=0, reduces to uniform sampling (Random Replay).
    When β=1, samples purely based on similarity.

    Args:
        similarities: Array of similarity scores (n_buffer,).
        beta: Code proximity weight in [0, 1].
              0 = uniform, 1 = pure similarity.
        temperature: Softmax temperature. Lower = sharper distribution.
        min_weight: Minimum weight to avoid zero probabilities.

    Returns:
        Sampling probabilities that sum to 1.0.
    """
    n = len(similarities)

    if n == 0:
        return np.array([], dtype=np.float64)

    # Uniform component
    uniform = np.ones(n, dtype=np.float64) / n

    if beta == 0.0 or np.allclose(similarities, 0.0):
        # Pure uniform sampling
        return uniform

    # Similarity-based component with softmax
    # Subtract max for numerical stability
    scaled = similarities.astype(np.float64) / temperature
    scaled = scaled - scaled.max()
    exp_scaled = np.exp(scaled)
    softmax = exp_scaled / exp_scaled.sum()

    # Mixture
    weights = (1 - beta) * uniform + beta * softmax

    # Ensure minimum weight and normalize
    weights = np.maximum(weights, min_weight)
    weights = weights / weights.sum()

    return np.asarray(weights, dtype=np.float64)


# =============================================================================
# Code Feature Manager
# =============================================================================


class CodeFeatureManager:
    """Manager for loading and accessing code features.

    Provides efficient access to sparse BM25 code signals and
    converts them to set representations for similarity computation.

    Attributes:
        feature_dir: Path to feature directory.
        vocab_size: Size of file path vocabulary.
        n_issues: Total number of issues.
        code_sets: Cached code sets for all issues.
    """

    def __init__(
        self,
        feature_dir: str | Path,
        preload: bool = True,
    ) -> None:
        """Initialize the code feature manager.

        Args:
            feature_dir: Directory containing code signal artifacts.
            preload: Whether to preload all code sets into memory.
        """
        self.feature_dir = Path(feature_dir)
        self._signals: sparse.csr_matrix | None = None
        self._code_sets: list[set[int]] | None = None
        self._vocab_size: int = 0
        self._n_issues: int = 0

        if preload:
            self._load_and_cache()

    def _load_and_cache(self) -> None:
        """Load code signals and convert to sets."""
        signals_path = self.feature_dir / "code_signals_bm25.npz"

        if not signals_path.exists():
            raise FileNotFoundError(f"Code signals not found: {signals_path}")

        logger.info(f"Loading code signals from {signals_path}")
        self._signals = sparse.load_npz(signals_path)

        # Ensure CSR format for efficient row access
        if not isinstance(self._signals, sparse.csr_matrix):
            self._signals = self._signals.tocsr()

        self._n_issues = self._signals.shape[0]
        self._vocab_size = self._signals.shape[1]

        logger.info(
            f"Loaded code signals: {self._n_issues:,} issues, "
            f"{self._vocab_size:,} vocab, {self._signals.nnz:,} nnz"
        )

        # Convert all rows to sets
        logger.info("Converting sparse vectors to sets...")
        self._code_sets = []

        for i in range(self._n_issues):
            row = self._signals.getrow(i)
            indices = set(row.indices.tolist())
            self._code_sets.append(indices)

        # Free the sparse matrix - we only need the sets
        self._signals = None

        # Log statistics
        n_with_code = sum(1 for s in self._code_sets if len(s) > 0)
        avg_set_size = np.mean([len(s) for s in self._code_sets])
        logger.info(
            f"Code sets ready: {n_with_code:,}/{self._n_issues:,} have code "
            f"({100 * n_with_code / self._n_issues:.1f}%), avg size={avg_set_size:.1f}"
        )

    @property
    def vocab_size(self) -> int:
        """Get vocabulary size."""
        return self._vocab_size

    @property
    def n_issues(self) -> int:
        """Get number of issues."""
        return self._n_issues

    def get_code_set(self, issue_idx: int) -> set[int]:
        """Get code set for a single issue.

        Args:
            issue_idx: Index of the issue.

        Returns:
            Set of file path vocabulary indices.
        """
        if self._code_sets is None:
            self._load_and_cache()

        if issue_idx < 0 or issue_idx >= self._n_issues:
            raise IndexError(f"Issue index {issue_idx} out of range [0, {self._n_issues})")

        return self._code_sets[issue_idx]  # type: ignore

    def get_code_sets(self, issue_indices: list[int]) -> list[set[int]]:
        """Get code sets for multiple issues.

        Args:
            issue_indices: List of issue indices.

        Returns:
            List of code sets.
        """
        return [self.get_code_set(idx) for idx in issue_indices]

    def get_code_sets_array(self) -> list[set[int]]:
        """Get all code sets as a list.

        Returns:
            List of all code sets.
        """
        if self._code_sets is None:
            self._load_and_cache()
        return self._code_sets  # type: ignore


def sparse_to_set(sparse_row: sparse.spmatrix) -> set[int]:
    """Convert a sparse row vector to a set of non-zero indices.

    Args:
        sparse_row: Sparse row vector.

    Returns:
        Set of column indices with non-zero values.
    """
    if sparse.issparse(sparse_row):
        # Handle different sparse formats
        if hasattr(sparse_row, "indices"):
            return set(sparse_row.indices.tolist())
        else:
            # Convert to COO for index access
            coo = sparse_row.tocoo()
            return set(coo.col.tolist())
    else:
        # Dense array - find non-zero indices
        arr = np.asarray(sparse_row).flatten()
        return set(np.nonzero(arr)[0].tolist())


def load_code_features(
    feature_dir: str | Path,
) -> sparse.csr_matrix:
    """Load BM25 code signals from disk.

    Args:
        feature_dir: Directory containing code signal artifacts.

    Returns:
        Sparse CSR matrix of shape (n_issues, vocab_size).
    """
    feature_path = Path(feature_dir)
    signals_path = feature_path / "code_signals_bm25.npz"

    if not signals_path.exists():
        raise FileNotFoundError(f"Code signals not found: {signals_path}")

    signals = sparse.load_npz(signals_path)

    if not isinstance(signals, sparse.csr_matrix):
        signals = signals.tocsr()

    return signals
