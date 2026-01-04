"""Unit tests for code proximity scoring.

CPPR-23/24: Tests for code feature extraction and similarity scoring.
"""

from __future__ import annotations

import numpy as np
import pytest

from cppr.training.code_proximity import (
    compute_batch_similarity,
    compute_pairwise_similarity,
    compute_sampling_weights,
    cosine_similarity_sets,
    jaccard_similarity,
    sparse_to_set,
)


class TestJaccardSimilarity:
    """Tests for Jaccard similarity computation."""

    def test_identical_sets(self) -> None:
        """Identical sets should have similarity 1.0."""
        set_a = {1, 2, 3, 4, 5}
        set_b = {1, 2, 3, 4, 5}
        assert jaccard_similarity(set_a, set_b) == 1.0

    def test_disjoint_sets(self) -> None:
        """Disjoint sets should have similarity 0.0."""
        set_a = {1, 2, 3}
        set_b = {4, 5, 6}
        assert jaccard_similarity(set_a, set_b) == 0.0

    def test_empty_sets(self) -> None:
        """Empty sets should have similarity 0.0."""
        assert jaccard_similarity(set(), set()) == 0.0
        assert jaccard_similarity({1, 2}, set()) == 0.0
        assert jaccard_similarity(set(), {1, 2}) == 0.0

    def test_partial_overlap(self) -> None:
        """Test partial overlap: |A ∩ B| / |A ∪ B|."""
        set_a = {1, 2, 3}
        set_b = {2, 3, 4}
        # Intersection: {2, 3} = 2 elements
        # Union: {1, 2, 3, 4} = 4 elements
        assert jaccard_similarity(set_a, set_b) == pytest.approx(0.5)

    def test_subset(self) -> None:
        """Subset should have similarity = |subset| / |superset|."""
        set_a = {1, 2}
        set_b = {1, 2, 3, 4}
        # Intersection: {1, 2} = 2
        # Union: {1, 2, 3, 4} = 4
        assert jaccard_similarity(set_a, set_b) == pytest.approx(0.5)


class TestCosineSimilaritySets:
    """Tests for cosine similarity on binary sets."""

    def test_identical_sets(self) -> None:
        """Identical sets should have similarity 1.0."""
        set_a = {1, 2, 3}
        assert cosine_similarity_sets(set_a, set_a) == 1.0

    def test_empty_sets(self) -> None:
        """Empty sets return 0.0."""
        assert cosine_similarity_sets(set(), set()) == 0.0
        assert cosine_similarity_sets({1}, set()) == 0.0
        assert cosine_similarity_sets(set(), {1}) == 0.0

    def test_disjoint_sets(self) -> None:
        """Disjoint sets should have similarity 0.0."""
        assert cosine_similarity_sets({1, 2}, {3, 4}) == 0.0

    def test_partial_overlap(self) -> None:
        """Test partial overlap: |A ∩ B| / sqrt(|A| * |B|)."""
        set_a = {1, 2, 3}
        set_b = {2, 3, 4}
        # Intersection: 2 elements
        # sqrt(3 * 3) = 3
        expected = 2 / 3
        assert cosine_similarity_sets(set_a, set_b) == pytest.approx(expected)


class TestComputePairwiseSimilarity:
    """Tests for pairwise similarity computation."""

    def test_empty_inputs(self) -> None:
        """Empty inputs should return empty matrix."""
        result = compute_pairwise_similarity([], [{1, 2}])
        assert result.shape == (0, 1)

        result = compute_pairwise_similarity([{1, 2}], [])
        assert result.shape == (1, 0)

    def test_single_pair(self) -> None:
        """Single query and buffer item."""
        query = [{1, 2, 3}]
        buffer = [{2, 3, 4}]
        result = compute_pairwise_similarity(query, buffer, metric="jaccard")
        assert result.shape == (1, 1)
        assert result[0, 0] == pytest.approx(0.5)

    def test_multiple_pairs(self) -> None:
        """Multiple query and buffer items."""
        query = [{1, 2}, {3, 4}]
        buffer = [{1, 2}, {3, 4}, {5, 6}]
        result = compute_pairwise_similarity(query, buffer, metric="jaccard")

        assert result.shape == (2, 3)
        # Query 0 vs Buffer 0: identical
        assert result[0, 0] == 1.0
        # Query 0 vs Buffer 1: disjoint
        assert result[0, 1] == 0.0
        # Query 1 vs Buffer 1: identical
        assert result[1, 1] == 1.0


class TestComputeBatchSimilarity:
    """Tests for batch similarity aggregation."""

    def test_empty_current_batch(self) -> None:
        """Empty current batch returns zeros."""
        buffer = [{1, 2}, {3, 4}]
        result = compute_batch_similarity([], buffer)
        assert len(result) == 2
        assert np.allclose(result, 0.0)

    def test_empty_buffer(self) -> None:
        """Empty buffer returns empty array."""
        result = compute_batch_similarity([{1, 2}], [])
        assert len(result) == 0

    def test_max_aggregation(self) -> None:
        """Max aggregation takes highest similarity to any current item."""
        current = [{1, 2}, {5, 6}]
        buffer = [{1, 2, 3}, {5, 6, 7}]
        result = compute_batch_similarity(current, buffer, aggregation="max")

        # Buffer 0: max sim to current {1,2} is 2/3, to {5,6} is 0 -> max = 2/3
        # Buffer 1: max sim to current {1,2} is 0, to {5,6} is 2/3 -> max = 2/3
        assert len(result) == 2
        assert result[0] == pytest.approx(2 / 3)
        assert result[1] == pytest.approx(2 / 3)

    def test_mean_aggregation(self) -> None:
        """Mean aggregation averages similarities."""
        current = [{1, 2}, {3, 4}]
        buffer = [{1, 2}]  # Identical to first, disjoint from second
        result = compute_batch_similarity(current, buffer, aggregation="mean")

        # Buffer 0 vs current[0]: 1.0, vs current[1]: 0.0 -> mean = 0.5
        assert len(result) == 1
        assert result[0] == pytest.approx(0.5)


class TestComputeSamplingWeights:
    """Tests for sampling weight computation."""

    def test_empty_input(self) -> None:
        """Empty similarities return empty weights."""
        result = compute_sampling_weights(np.array([]))
        assert len(result) == 0

    def test_beta_zero_is_uniform(self) -> None:
        """Beta=0 should give uniform weights."""
        similarities = np.array([0.1, 0.5, 0.9])
        result = compute_sampling_weights(similarities, beta=0.0)

        expected = np.array([1 / 3, 1 / 3, 1 / 3])
        assert np.allclose(result, expected)

    def test_weights_sum_to_one(self) -> None:
        """Weights should always sum to 1.0."""
        similarities = np.array([0.1, 0.2, 0.3, 0.4, 0.5])

        for beta in [0.0, 0.3, 0.5, 1.0]:
            result = compute_sampling_weights(similarities, beta=beta)
            assert np.isclose(result.sum(), 1.0)

    def test_weights_non_negative(self) -> None:
        """Weights should be non-negative."""
        similarities = np.array([0.0, 0.0, 1.0])
        result = compute_sampling_weights(similarities, beta=0.5)
        assert np.all(result >= 0)

    def test_high_similarity_gets_more_weight(self) -> None:
        """Higher similarity should get higher weight when beta > 0."""
        similarities = np.array([0.0, 0.5, 1.0])
        result = compute_sampling_weights(similarities, beta=0.5)

        # Higher similarity should have higher weight
        assert result[2] > result[1] > result[0]

    def test_all_zero_similarities_gives_uniform(self) -> None:
        """All-zero similarities should give uniform weights."""
        similarities = np.zeros(5)
        result = compute_sampling_weights(similarities, beta=0.5)

        expected = np.ones(5) / 5
        assert np.allclose(result, expected)

    def test_temperature_effect(self) -> None:
        """Lower temperature should sharpen distribution."""
        similarities = np.array([0.1, 0.5, 0.9])

        # High temperature = more uniform
        high_temp = compute_sampling_weights(similarities, beta=1.0, temperature=2.0)
        # Low temperature = sharper
        low_temp = compute_sampling_weights(similarities, beta=1.0, temperature=0.5)

        # Low temp should put more weight on highest similarity
        assert low_temp[2] > high_temp[2]


class TestSparseToSet:
    """Tests for sparse vector to set conversion."""

    def test_csr_row(self) -> None:
        """Convert CSR row to set."""
        from scipy import sparse

        # Create a sparse row with non-zeros at indices 1, 3, 5
        row = sparse.csr_matrix([[0, 1, 0, 2, 0, 3]])
        result = sparse_to_set(row)
        assert result == {1, 3, 5}

    def test_empty_row(self) -> None:
        """Empty sparse row gives empty set."""
        from scipy import sparse

        row = sparse.csr_matrix([[0, 0, 0]])
        result = sparse_to_set(row)
        assert result == set()

    def test_dense_array(self) -> None:
        """Convert dense array to set."""
        arr = np.array([0, 1, 0, 2, 0, 3])
        result = sparse_to_set(arr)
        assert result == {1, 3, 5}
