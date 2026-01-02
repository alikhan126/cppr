"""Unit tests for code signal validation module.

CPPR-10: Validate Data Quality & Coverage Analysis

Tests cover:
- Vocabulary analysis (size, distribution, extensions)
- Sparsity metrics (per-issue and aggregate)
- Fallback centroid quality (cosine similarity)
- Coverage statistics
- Edge case detection
- Quality criteria validation
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy import sparse

from cppr.features.validation import (
    CoverageStats,
    EdgeCaseStats,
    FallbackQualityStats,
    QualityReport,
    SparsityStats,
    VocabularyStats,
    analyze_coverage,
    analyze_fallback_quality,
    analyze_sparsity,
    analyze_vocabulary,
    detect_edge_cases,
    validate_against_criteria,
)

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def sample_vocabulary() -> dict[str, int]:
    """Create a sample vocabulary for testing."""
    return {
        "src/main/java/App.java": 0,
        "src/main/java/Utils.java": 1,
        "src/test/java/AppTest.java": 2,
        "pom.xml": 3,
        "README.md": 4,
        "src/main/resources/config.yaml": 5,
        "Dockerfile": 6,
        ".gitignore": 7,
        "src/main/java/service/UserService.java": 8,
        "src/main/java/model/User.java": 9,
    }


@pytest.fixture
def sample_code_matrix() -> sparse.csr_matrix:
    """Create a sample sparse code matrix for testing.

    Shape: (5 docs, 10 vocab)
    - Doc 0: references paths 0, 1, 3 (3 files)
    - Doc 1: references paths 2, 3 (2 files)
    - Doc 2: references paths 0, 5, 8, 9 (4 files)
    - Doc 3: references path 4 (1 file - single file issue)
    - Doc 4: references paths 0, 1, 2, 3, 4, 5 (6 files)
    """
    data = [0.5, 0.3, 0.2, 0.4, 0.6, 0.8, 0.1, 0.2, 0.3, 0.7, 0.5, 0.4, 0.3, 0.2, 0.1, 0.6]
    row_ind = [0, 0, 0, 1, 1, 2, 2, 2, 2, 3, 4, 4, 4, 4, 4, 4]
    col_ind = [0, 1, 3, 2, 3, 0, 5, 8, 9, 4, 0, 1, 2, 3, 4, 5]
    return sparse.csr_matrix((data, (row_ind, col_ind)), shape=(5, 10))


@pytest.fixture
def sample_centroids() -> dict[str, list[float]]:
    """Create sample project centroids."""
    return {
        "project_a": [0.3, 0.2, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "project_b": [0.0, 0.0, 0.4, 0.3, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0],
    }


# =============================================================================
# Vocabulary Analysis Tests
# =============================================================================


class TestVocabularyAnalysis:
    """Tests for vocabulary analysis."""

    def test_vocabulary_size(
        self, sample_vocabulary: dict[str, int], sample_code_matrix: sparse.csr_matrix
    ) -> None:
        """Vocabulary size should match input."""
        stats = analyze_vocabulary(sample_vocabulary, sample_code_matrix)
        assert stats.size == 10

    def test_top_paths_returned(
        self, sample_vocabulary: dict[str, int], sample_code_matrix: sparse.csr_matrix
    ) -> None:
        """Top paths should be returned sorted by score."""
        stats = analyze_vocabulary(sample_vocabulary, sample_code_matrix)
        assert len(stats.top_paths) > 0
        assert all("path" in p and "score" in p for p in stats.top_paths)

    def test_extension_distribution(
        self, sample_vocabulary: dict[str, int], sample_code_matrix: sparse.csr_matrix
    ) -> None:
        """Extension distribution should include .java."""
        stats = analyze_vocabulary(sample_vocabulary, sample_code_matrix)
        assert ".java" in stats.extension_distribution
        assert stats.extension_distribution[".java"] == 5  # 5 Java files

    def test_path_length_stats(
        self, sample_vocabulary: dict[str, int], sample_code_matrix: sparse.csr_matrix
    ) -> None:
        """Path length stats should be computed."""
        stats = analyze_vocabulary(sample_vocabulary, sample_code_matrix)
        assert "mean" in stats.path_length_stats
        assert "median" in stats.path_length_stats
        assert stats.path_length_stats["min"] > 0

    def test_directory_depth_stats(
        self, sample_vocabulary: dict[str, int], sample_code_matrix: sparse.csr_matrix
    ) -> None:
        """Directory depth should be computed from path slashes."""
        stats = analyze_vocabulary(sample_vocabulary, sample_code_matrix)
        assert stats.directory_depth_stats["max"] >= 4  # "src/main/java/service/..."


# =============================================================================
# Sparsity Analysis Tests
# =============================================================================


class TestSparsityAnalysis:
    """Tests for sparsity metrics."""

    def test_sparsity_range(self, sample_code_matrix: sparse.csr_matrix) -> None:
        """Sparsity should be between 0 and 1."""
        stats = analyze_sparsity(sample_code_matrix)
        assert 0.0 <= stats.mean <= 1.0
        assert 0.0 <= stats.median <= 1.0
        assert 0.0 <= stats.min <= 1.0
        assert 0.0 <= stats.max <= 1.0

    def test_nnz_per_row_mean(self, sample_code_matrix: sparse.csr_matrix) -> None:
        """Mean nonzero elements should match expected."""
        stats = analyze_sparsity(sample_code_matrix)
        # Total nnz = 16, 5 rows -> mean = 3.2
        assert abs(stats.nnz_per_row_mean - 3.2) < 0.01

    def test_nnz_per_row_max(self, sample_code_matrix: sparse.csr_matrix) -> None:
        """Max nonzero elements should be 6 (doc 4)."""
        stats = analyze_sparsity(sample_code_matrix)
        assert stats.nnz_per_row_max == 6

    def test_nnz_per_row_min(self, sample_code_matrix: sparse.csr_matrix) -> None:
        """Min nonzero elements should be 1 (doc 3 - single file)."""
        stats = analyze_sparsity(sample_code_matrix)
        assert stats.nnz_per_row_min == 1

    def test_high_sparsity(self, sample_code_matrix: sparse.csr_matrix) -> None:
        """Sample matrix should have high sparsity (>50%)."""
        stats = analyze_sparsity(sample_code_matrix)
        # 16 nonzero out of 50 elements = 68% sparsity
        assert stats.mean > 0.5

    def test_nnz_distribution_bins(self, sample_code_matrix: sparse.csr_matrix) -> None:
        """NNZ distribution should have standard bins."""
        stats = analyze_sparsity(sample_code_matrix)
        expected_bins = ["0", "1", "2-4", "5-9", "10-19", "20-49", "50-99", "100-499", "500+"]
        assert list(stats.nnz_distribution.keys()) == expected_bins

    def test_empty_matrix_sparsity(self) -> None:
        """Empty matrix should have 100% sparsity."""
        empty_matrix = sparse.csr_matrix((10, 100))
        stats = analyze_sparsity(empty_matrix)
        assert stats.mean == 1.0
        assert stats.nnz_per_row_mean == 0.0


# =============================================================================
# Fallback Quality Tests
# =============================================================================


class TestFallbackQuality:
    """Tests for fallback centroid quality validation."""

    def test_similarity_in_valid_range(
        self, sample_code_matrix: sparse.csr_matrix, sample_centroids: dict[str, list[float]]
    ) -> None:
        """Similarity should be between -1 and 1."""
        issue_projects = ["project_a", "project_b", "project_a", "project_b", "project_a"]
        mask = np.array([True, True, True, True, True])

        stats = analyze_fallback_quality(
            sample_code_matrix, sample_centroids, issue_projects, mask, sample_size=5
        )

        assert -1.0 <= stats.median_similarity <= 1.0
        assert -1.0 <= stats.mean_similarity <= 1.0

    def test_sample_size_respected(
        self, sample_code_matrix: sparse.csr_matrix, sample_centroids: dict[str, list[float]]
    ) -> None:
        """Sample size should match requested or available."""
        issue_projects = ["project_a", "project_b", "project_a", "project_b", "project_a"]
        mask = np.array([True, True, True, True, True])

        stats = analyze_fallback_quality(
            sample_code_matrix, sample_centroids, issue_projects, mask, sample_size=3
        )

        assert stats.sample_size == 3

    def test_no_linked_issues(
        self, sample_code_matrix: sparse.csr_matrix, sample_centroids: dict[str, list[float]]
    ) -> None:
        """Handle case with no linked issues gracefully."""
        issue_projects = ["project_a"] * 5
        mask = np.array([False, False, False, False, False])  # No links

        stats = analyze_fallback_quality(
            sample_code_matrix, sample_centroids, issue_projects, mask, sample_size=5
        )

        assert stats.sample_size == 0
        assert stats.median_similarity == 0.0

    def test_per_project_stats(
        self, sample_code_matrix: sparse.csr_matrix, sample_centroids: dict[str, list[float]]
    ) -> None:
        """Per-project stats should be computed."""
        issue_projects = ["project_a", "project_b", "project_a", "project_b", "project_a"]
        mask = np.array([True, True, True, True, True])

        stats = analyze_fallback_quality(
            sample_code_matrix, sample_centroids, issue_projects, mask, sample_size=5
        )

        # Should have stats for both projects
        assert len(stats.per_project) >= 1


# =============================================================================
# Coverage Tests
# =============================================================================


class TestCoverageAnalysis:
    """Tests for coverage statistics."""

    def test_coverage_percentages(self) -> None:
        """Coverage percentages should be computed correctly."""
        stats = analyze_coverage(total_issues=100, issues_with_links=60)

        assert stats.total_issues == 100
        assert stats.issues_with_links == 60
        assert stats.issues_with_fallbacks == 40
        assert abs(stats.coverage_with_links - 0.60) < 0.001
        assert stats.total_coverage == 1.0

    def test_with_split_info(self) -> None:
        """Split info should be included in stats."""
        split_info = {
            "train_indices": list(range(60)),
            "val_indices": list(range(60, 80)),
            "test_indices": list(range(80, 100)),
        }
        stats = analyze_coverage(total_issues=100, issues_with_links=60, split_info=split_info)

        assert stats.per_split["train"] == 60
        assert stats.per_split["val"] == 20
        assert stats.per_split["test"] == 20

    def test_zero_issues(self) -> None:
        """Handle zero issues gracefully."""
        stats = analyze_coverage(total_issues=0, issues_with_links=0)
        assert stats.coverage_with_links == 0.0


# =============================================================================
# Edge Case Detection Tests
# =============================================================================


class TestEdgeCaseDetection:
    """Tests for edge case detection."""

    def test_single_file_issues_detected(
        self, sample_code_matrix: sparse.csr_matrix, sample_vocabulary: dict[str, int]
    ) -> None:
        """Single-file issues should be detected."""
        stats = detect_edge_cases(sample_code_matrix, sample_vocabulary)
        assert stats.single_file_issues == 1  # Doc 3 has only 1 file

    def test_no_empty_vectors_in_sample(
        self, sample_code_matrix: sparse.csr_matrix, sample_vocabulary: dict[str, int]
    ) -> None:
        """Sample matrix has no empty vectors."""
        stats = detect_edge_cases(sample_code_matrix, sample_vocabulary)
        assert stats.empty_vectors == 0

    def test_empty_vectors_detected(self, sample_vocabulary: dict[str, int]) -> None:
        """Empty vectors should be detected."""
        # Create matrix with one empty row
        matrix = sparse.csr_matrix((5, 10))
        matrix[0, 0] = 0.5  # Only row 0 has data

        stats = detect_edge_cases(matrix, sample_vocabulary)
        assert stats.empty_vectors == 4  # Rows 1-4 are empty

    def test_long_paths_detected(self, sample_code_matrix: sparse.csr_matrix) -> None:
        """Long paths should be detected."""
        # Create vocabulary with one very long path
        long_path = "a" * 250
        vocab = {"short.java": 0, long_path: 1}

        stats = detect_edge_cases(sample_code_matrix, vocab)
        assert stats.long_paths_count == 1


# =============================================================================
# Validation Criteria Tests
# =============================================================================


class TestValidationCriteria:
    """Tests for quality criteria validation."""

    def test_passing_criteria(self) -> None:
        """All passing criteria should result in passed=True."""
        vocab = VocabularyStats(size=80000)
        sparsity = SparsityStats(
            mean=0.98,
            median=0.99,
            std=0.01,
            min=0.90,
            max=1.0,
            nnz_per_row_mean=4.0,
            nnz_per_row_median=3.0,
            nnz_per_row_max=50,
            nnz_per_row_min=1,
        )
        fallback = FallbackQualityStats(
            sample_size=500,
            median_similarity=0.35,
            mean_similarity=0.33,
            std_similarity=0.15,
            p25=0.20,
            p75=0.50,
            p10=0.10,
            p90=0.60,
        )
        edge = EdgeCaseStats(
            empty_vectors=0, single_file_issues=100, extreme_sparsity_count=0, long_paths_count=5
        )

        passed, messages = validate_against_criteria(vocab, sparsity, fallback, edge)

        assert passed is True
        assert any("PASSED" in m for m in messages)

    def test_failing_sparsity(self) -> None:
        """Low sparsity should fail validation."""
        vocab = VocabularyStats(size=80000)
        sparsity = SparsityStats(
            mean=0.80,
            median=0.82,
            std=0.05,
            min=0.50,
            max=0.95,  # Below 95%
            nnz_per_row_mean=100.0,
            nnz_per_row_median=90.0,
            nnz_per_row_max=200,
            nnz_per_row_min=10,
        )
        fallback = FallbackQualityStats(
            sample_size=500,
            median_similarity=0.35,
            mean_similarity=0.33,
            std_similarity=0.15,
            p25=0.20,
            p75=0.50,
            p10=0.10,
            p90=0.60,
        )
        edge = EdgeCaseStats(
            empty_vectors=0, single_file_issues=100, extreme_sparsity_count=0, long_paths_count=5
        )

        passed, messages = validate_against_criteria(vocab, sparsity, fallback, edge)

        assert passed is False
        assert any("FAIL" in m and "sparsity" in m.lower() for m in messages)

    def test_failing_empty_vectors_high_percentage(self) -> None:
        """Empty vectors >10% of linked issues should fail validation."""
        vocab = VocabularyStats(size=80000)
        sparsity = SparsityStats(
            mean=0.98,
            median=0.99,
            std=0.01,
            min=0.90,
            max=1.0,
            nnz_per_row_mean=4.0,
            nnz_per_row_median=3.0,
            nnz_per_row_max=50,
            nnz_per_row_min=0,
        )
        fallback = FallbackQualityStats(
            sample_size=500,
            median_similarity=0.35,
            mean_similarity=0.33,
            std_similarity=0.15,
            p25=0.20,
            p75=0.50,
            p10=0.10,
            p90=0.60,
        )
        edge = EdgeCaseStats(
            empty_vectors=15,  # 15% of 100 linked issues = fail
            single_file_issues=100,
            extreme_sparsity_count=0,
            long_paths_count=5,
        )
        coverage = CoverageStats(
            total_issues=150,
            issues_with_links=100,  # 15 empty = 15% > 10%
            issues_with_fallbacks=50,
            coverage_with_links=0.67,
            total_coverage=1.0,
        )

        passed, messages = validate_against_criteria(vocab, sparsity, fallback, edge, coverage)

        assert passed is False
        assert any("empty vectors" in m.lower() for m in messages)

    def test_warning_empty_vectors_low_percentage(self) -> None:
        """Empty vectors <10% of linked issues should be warning only."""
        vocab = VocabularyStats(size=80000)
        sparsity = SparsityStats(
            mean=0.98,
            median=0.99,
            std=0.01,
            min=0.90,
            max=1.0,
            nnz_per_row_mean=4.0,
            nnz_per_row_median=3.0,
            nnz_per_row_max=50,
            nnz_per_row_min=0,
        )
        fallback = FallbackQualityStats(
            sample_size=500,
            median_similarity=0.35,
            mean_similarity=0.33,
            std_similarity=0.15,
            p25=0.20,
            p75=0.50,
            p10=0.10,
            p90=0.60,
        )
        edge = EdgeCaseStats(
            empty_vectors=5,  # 5% of 100 linked issues = warning only
            single_file_issues=100,
            extreme_sparsity_count=0,
            long_paths_count=5,
        )
        coverage = CoverageStats(
            total_issues=150,
            issues_with_links=100,  # 5 empty = 5% < 10%
            issues_with_fallbacks=50,
            coverage_with_links=0.67,
            total_coverage=1.0,
        )

        passed, messages = validate_against_criteria(vocab, sparsity, fallback, edge, coverage)

        assert passed is True  # Should pass (warning only)
        assert any("empty vectors" in m.lower() and "WARN" in m for m in messages)

    def test_warning_for_small_vocab(self) -> None:
        """Small vocabulary should trigger warning but not fail."""
        vocab = VocabularyStats(size=5000)  # Below 10K threshold
        sparsity = SparsityStats(
            mean=0.98,
            median=0.99,
            std=0.01,
            min=0.90,
            max=1.0,
            nnz_per_row_mean=4.0,
            nnz_per_row_median=3.0,
            nnz_per_row_max=50,
            nnz_per_row_min=1,
        )
        fallback = FallbackQualityStats(
            sample_size=500,
            median_similarity=0.35,
            mean_similarity=0.33,
            std_similarity=0.15,
            p25=0.20,
            p75=0.50,
            p10=0.10,
            p90=0.60,
        )
        edge = EdgeCaseStats(
            empty_vectors=0, single_file_issues=100, extreme_sparsity_count=0, long_paths_count=5
        )

        passed, messages = validate_against_criteria(vocab, sparsity, fallback, edge)

        # Should pass but with warning
        assert passed is True
        assert any("WARN" in m and "10K" in m for m in messages)


# =============================================================================
# Integration Tests
# =============================================================================


class TestIntegration:
    """Integration tests for the full validation pipeline."""

    def test_quality_report_dataclass(self) -> None:
        """QualityReport should be properly structured."""
        vocab = VocabularyStats(size=80000)
        sparsity = SparsityStats(
            mean=0.98,
            median=0.99,
            std=0.01,
            min=0.90,
            max=1.0,
            nnz_per_row_mean=4.0,
            nnz_per_row_median=3.0,
            nnz_per_row_max=50,
            nnz_per_row_min=1,
        )
        fallback = FallbackQualityStats(
            sample_size=500,
            median_similarity=0.35,
            mean_similarity=0.33,
            std_similarity=0.15,
            p25=0.20,
            p75=0.50,
            p10=0.10,
            p90=0.60,
        )
        coverage = CoverageStats(
            total_issues=100000,
            issues_with_links=55900,
            issues_with_fallbacks=44100,
            coverage_with_links=0.559,
            total_coverage=1.0,
        )
        edge = EdgeCaseStats(
            empty_vectors=0, single_file_issues=100, extreme_sparsity_count=0, long_paths_count=5
        )

        report = QualityReport(
            vocabulary=vocab,
            sparsity=sparsity,
            fallback_quality=fallback,
            coverage=coverage,
            edge_cases=edge,
            validation_passed=True,
            validation_messages=["All checks passed"],
        )

        assert report.validation_passed is True
        assert report.vocabulary.size == 80000
        assert report.coverage.total_issues == 100000

    def test_report_serialization(self) -> None:
        """QualityReport should be JSON serializable."""
        from dataclasses import asdict

        vocab = VocabularyStats(size=80000)
        sparsity = SparsityStats(
            mean=0.98,
            median=0.99,
            std=0.01,
            min=0.90,
            max=1.0,
            nnz_per_row_mean=4.0,
            nnz_per_row_median=3.0,
            nnz_per_row_max=50,
            nnz_per_row_min=1,
        )
        fallback = FallbackQualityStats(
            sample_size=500,
            median_similarity=0.35,
            mean_similarity=0.33,
            std_similarity=0.15,
            p25=0.20,
            p75=0.50,
            p10=0.10,
            p90=0.60,
        )
        coverage = CoverageStats(
            total_issues=100000,
            issues_with_links=55900,
            issues_with_fallbacks=44100,
            coverage_with_links=0.559,
            total_coverage=1.0,
        )
        edge = EdgeCaseStats(
            empty_vectors=0, single_file_issues=100, extreme_sparsity_count=0, long_paths_count=5
        )

        report = QualityReport(
            vocabulary=vocab,
            sparsity=sparsity,
            fallback_quality=fallback,
            coverage=coverage,
            edge_cases=edge,
            validation_passed=True,
            validation_messages=["All checks passed"],
        )

        # Should not raise
        json_str = json.dumps(asdict(report), indent=2)
        assert "vocabulary" in json_str
        assert "sparsity" in json_str


# =============================================================================
# Realistic Data Tests
# =============================================================================


class TestRealisticData:
    """Tests with realistic-scale data."""

    def test_large_sparse_matrix(self) -> None:
        """Test with large sparse matrix similar to real data."""
        # Simulate 10K issues, 50K vocab, ~99% sparsity
        n_docs = 10_000
        vocab_size = 50_000
        nnz = 50_000  # ~5 nonzero per doc on average

        rng = np.random.default_rng(42)
        row_ind = rng.integers(0, n_docs, size=nnz)
        col_ind = rng.integers(0, vocab_size, size=nnz)
        data = rng.random(size=nnz).astype(np.float32)

        matrix = sparse.csr_matrix((data, (row_ind, col_ind)), shape=(n_docs, vocab_size))

        stats = analyze_sparsity(matrix)

        # Should be very sparse
        assert stats.mean > 0.99
        assert stats.nnz_per_row_mean > 0

    def test_vocabulary_with_real_paths(self) -> None:
        """Test vocabulary analysis with realistic file paths."""
        vocab = {
            "src/main/java/org/apache/kafka/clients/consumer/Consumer.java": 0,
            "src/main/java/org/apache/kafka/clients/producer/Producer.java": 1,
            "src/test/java/org/apache/kafka/clients/consumer/ConsumerTest.java": 2,
            "pom.xml": 3,
            "build.gradle": 4,
            "README.md": 5,
            "docs/CONTRIBUTING.md": 6,
            ".github/workflows/build.yml": 7,
            "src/main/resources/application.properties": 8,
            "Dockerfile": 9,
        }

        # Create simple matrix
        matrix = sparse.csr_matrix([[1, 1, 0, 1, 0, 0, 0, 0, 0, 0]], shape=(1, 10))

        stats = analyze_vocabulary(vocab, matrix)

        assert stats.size == 10
        assert ".java" in stats.extension_distribution
        assert ".md" in stats.extension_distribution
        assert stats.directory_depth_stats["max"] >= 5  # Deep Java paths
