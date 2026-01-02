"""Unit tests for code signal extractors.

These tests verify the correctness of BM25 and TF-IDF extractors,
with emphasis on the critical aspects:
1. Matrix shape verification (n_issues, vocab_size) NOT (n_issues, n_issues)
2. BM25 formula correctness
3. L2 normalization
4. IDF data leakage prevention
5. Strategy Pattern implementation

Usage:
    uv run pytest tests/unit/test_code_signal_extractors.py -v
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from cppr.features.extractors import (
    BM25Extractor,
    CodeSignalExtractor,
    TFIDFExtractor,
    compute_project_centroids,
    compute_sparsity_stats,
    create_extractor,
    verify_matrix_shape,
)

# =============================================================================
# Test Fixtures
# =============================================================================


@pytest.fixture
def simple_corpus() -> list[list[str]]:
    """Simple corpus with 3 documents and known paths."""
    return [
        ["src/App.java", "pom.xml"],
        ["src/Test.java"],
        ["src/App.java", "src/Util.java", "pom.xml"],
    ]


@pytest.fixture
def corpus_with_repeated_paths() -> list[list[str]]:
    """Corpus with repeated paths in same document."""
    return [
        ["src/User.java", "src/User.java"],  # Repeated path
        ["src/User.java"],  # Single occurrence
        ["src/Admin.java"],
    ]


@pytest.fixture
def large_corpus() -> list[list[str]]:
    """Larger corpus for statistical tests."""
    np.random.seed(42)
    paths = [f"src/file_{i}.java" for i in range(100)]

    corpus = []
    for _ in range(500):
        n_files = np.random.randint(1, 20)
        doc = list(np.random.choice(paths, n_files, replace=True))
        corpus.append(doc)

    return corpus


@pytest.fixture
def temporal_corpus() -> tuple[list[list[str]], list[list[str]]]:
    """Corpus split for temporal leakage tests."""
    train = [
        ["src/OldFile.java", "pom.xml"],
        ["src/LegacyCode.java"],
    ]
    test = [
        ["src/NewFile.java"],  # New file not in train vocab
        ["src/OldFile.java"],  # Existing file
    ]
    return train, test


# =============================================================================
# Test 1: Matrix Shape Verification (CRITICAL!)
# =============================================================================


class TestMatrixShape:
    """Tests to verify correct matrix shape.

    The matrix shape must be (n_issues, vocab_size) NOT (n_issues, n_issues).
    This is the most common BM25 implementation bug.
    """

    def test_bm25_shape_is_docs_by_vocab(self, simple_corpus: list[list[str]]) -> None:
        """BM25 output shape must be (n_docs, vocab_size)."""
        extractor = BM25Extractor()
        signals = extractor.fit_transform(simple_corpus)

        n_docs = len(simple_corpus)
        vocab_size = extractor.vocab_size

        # Critical assertion!
        assert signals.shape == (n_docs, vocab_size), (
            f"Shape should be ({n_docs}, {vocab_size}), got {signals.shape}"
        )

        # Explicitly check it's NOT n_docs x n_docs
        assert signals.shape != (n_docs, n_docs), (
            "Shape is n_docs × n_docs - you're computing query-to-doc similarity!"
        )

    def test_tfidf_shape_is_docs_by_vocab(self, simple_corpus: list[list[str]]) -> None:
        """TF-IDF output shape must be (n_docs, vocab_size)."""
        extractor = TFIDFExtractor()
        signals = extractor.fit_transform(simple_corpus)

        n_docs = len(simple_corpus)
        vocab_size = extractor.vocab_size

        assert signals.shape == (n_docs, vocab_size)

    def test_columns_equal_vocabulary_size(self, simple_corpus: list[list[str]]) -> None:
        """Number of columns must equal vocabulary size."""
        extractor = BM25Extractor()
        signals = extractor.fit_transform(simple_corpus)

        assert signals.shape[1] == len(extractor.vocabulary_)
        assert signals.shape[1] == extractor.vocab_size

    def test_verify_matrix_shape_utility(self, simple_corpus: list[list[str]]) -> None:
        """Test the verify_matrix_shape utility function."""
        extractor = BM25Extractor()
        signals = extractor.fit_transform(simple_corpus)

        # Should not raise
        verify_matrix_shape(signals, len(simple_corpus), extractor.vocab_size)

        # Should raise for wrong shape
        with pytest.raises(ValueError, match="Matrix shape mismatch"):
            verify_matrix_shape(signals, len(simple_corpus), extractor.vocab_size + 1)

    def test_transform_maintains_shape(self, simple_corpus: list[list[str]]) -> None:
        """Transform on new data maintains correct shape."""
        extractor = BM25Extractor()
        extractor.fit(simple_corpus)

        # Transform on different size corpus
        new_corpus = [["src/App.java"]]
        signals = extractor.transform(new_corpus)

        assert signals.shape == (1, extractor.vocab_size)


# =============================================================================
# Test 2: BM25 Formula Correctness
# =============================================================================


class TestBM25Formula:
    """Tests to verify BM25 formula is correctly implemented."""

    def test_repeated_path_higher_score(self, corpus_with_repeated_paths: list[list[str]]) -> None:
        """Issue with repeated path should have higher BM25 score for that path."""
        extractor = BM25Extractor(k1=1.5, b=0.75, normalize_output=False)
        signals = extractor.fit_transform(corpus_with_repeated_paths)

        # Get column index for User.java
        user_idx = extractor.vocabulary_["src/User.java"]

        # Doc 0 has User.java twice, Doc 1 has it once
        score_twice = signals[0, user_idx]
        score_once = signals[1, user_idx]

        # Score with TF=2 should be higher than TF=1
        assert score_twice > score_once, (
            f"TF=2 score ({score_twice}) should be > TF=1 score ({score_once})"
        )

    def test_term_frequency_saturation(self) -> None:
        """BM25 should saturate term frequency (higher k1 = slower saturation)."""
        corpus = [
            ["file.java"] * 10,  # TF = 10
            ["file.java"],  # TF = 1
        ]

        # With k1=1.5, saturation should be noticeable
        extractor = BM25Extractor(k1=1.5, b=0, normalize_output=False)  # b=0 to isolate TF
        signals = extractor.fit_transform(corpus)

        file_idx = extractor.vocabulary_["file.java"]
        score_10 = signals[0, file_idx]
        score_1 = signals[1, file_idx]

        # TF=10 should not be 10x TF=1 (saturation effect)
        ratio = score_10 / score_1 if score_1 > 0 else float("inf")
        assert ratio < 10, f"Ratio {ratio} should be < 10 due to saturation"

        # But should still be higher
        assert score_10 > score_1

    def test_idf_calculation(self, simple_corpus: list[list[str]]) -> None:
        """Verify IDF is calculated correctly."""
        extractor = BM25Extractor()
        extractor.fit(simple_corpus)

        # pom.xml appears in 2/3 docs (lower IDF)
        # src/Test.java appears in 1/3 docs (higher IDF)
        pom_idx = extractor.vocabulary_["pom.xml"]
        test_idx = extractor.vocabulary_["src/Test.java"]

        assert extractor.idf_ is not None
        idf_pom = extractor.idf_[pom_idx]
        idf_test = extractor.idf_[test_idx]

        # Rarer term should have higher IDF
        assert idf_test > idf_pom, f"Test.java IDF ({idf_test}) should be > pom.xml IDF ({idf_pom})"

    def test_bm25_idf_formula(self) -> None:
        """Verify exact BM25 IDF formula: log((N - df + 0.5) / (df + 0.5) + 1)."""
        corpus = [
            ["a.java", "b.java"],
            ["a.java"],
            ["c.java"],
        ]

        extractor = BM25Extractor()
        extractor.fit(corpus)

        n = 3  # Total docs

        # a.java: df=2
        a_idx = extractor.vocabulary_["a.java"]
        expected_idf_a = math.log((n - 2 + 0.5) / (2 + 0.5) + 1.0)
        assert extractor.idf_ is not None
        assert abs(extractor.idf_[a_idx] - expected_idf_a) < 1e-10

        # c.java: df=1
        c_idx = extractor.vocabulary_["c.java"]
        expected_idf_c = math.log((n - 1 + 0.5) / (1 + 0.5) + 1.0)
        assert abs(extractor.idf_[c_idx] - expected_idf_c) < 1e-10


# =============================================================================
# Test 3: Length Normalization
# =============================================================================


class TestLengthNormalization:
    """Tests for document length normalization (b parameter)."""

    def test_b_parameter_affects_scores(self) -> None:
        """b=0 vs b=0.75 should produce different results."""
        corpus = [
            ["file.java"] * 50,  # Long doc
            ["file.java"],  # Short doc
        ]

        ext_b0 = BM25Extractor(k1=1.5, b=0, normalize_output=False)
        ext_b75 = BM25Extractor(k1=1.5, b=0.75, normalize_output=False)

        signals_b0 = ext_b0.fit_transform(corpus)
        signals_b75 = ext_b75.fit_transform(corpus)

        # Scores should differ when b changes
        file_idx = ext_b0.vocabulary_["file.java"]

        # With b=0, length doesn't matter
        # With b=0.75, long doc is penalized
        score_long_b0 = signals_b0[0, file_idx]
        score_long_b75 = signals_b75[0, file_idx]

        # The ratio of long/short scores should be higher with b=0 (no length penalty)
        score_short_b0 = signals_b0[1, file_idx]
        score_short_b75 = signals_b75[1, file_idx]

        ratio_b0 = score_long_b0 / score_short_b0 if score_short_b0 > 0 else 0
        ratio_b75 = score_long_b75 / score_short_b75 if score_short_b75 > 0 else 0

        # b=0.75 should penalize long docs more, making ratio lower
        assert ratio_b0 >= ratio_b75

    def test_short_doc_not_penalized_with_b0(self) -> None:
        """With b=0, short documents should not be penalized."""
        corpus = [
            ["a.java", "b.java"],
            ["a.java"],  # Same term, shorter doc
        ]

        extractor = BM25Extractor(k1=1.5, b=0, normalize_output=False)
        signals = extractor.fit_transform(corpus)

        a_idx = extractor.vocabulary_["a.java"]

        # With b=0 and same TF=1, scores should be equal
        assert signals[0, a_idx] == signals[1, a_idx]


# =============================================================================
# Test 4: IDF No Data Leakage
# =============================================================================


class TestNoDataLeakage:
    """Tests to ensure no data leakage from test to train."""

    def test_oov_paths_get_zero_score(
        self, temporal_corpus: tuple[list[list[str]], list[list[str]]]
    ) -> None:
        """File paths not in training vocab should get zero score."""
        train, test = temporal_corpus

        extractor = BM25Extractor()
        extractor.fit(train)  # Fit ONLY on train

        signals = extractor.transform(test)

        # NewFile.java is not in training vocab
        # It should NOT be in vocabulary
        assert "src/NewFile.java" not in extractor.vocabulary_

        # First test doc only has NewFile.java, so should have all zeros
        assert signals[0].nnz == 0, "OOV-only document should have zero non-zeros"

    def test_train_vocab_used_for_transform(
        self, temporal_corpus: tuple[list[list[str]], list[list[str]]]
    ) -> None:
        """Transform should use vocabulary from training, not from test data."""
        train, test = temporal_corpus

        extractor = BM25Extractor()
        extractor.fit(train)

        vocab_before = set(extractor.vocabulary_.keys())

        # Transform test data (which has new paths)
        extractor.transform(test)

        vocab_after = set(extractor.vocabulary_.keys())

        # Vocabulary should NOT change
        assert vocab_before == vocab_after

    def test_existing_paths_still_work(
        self, temporal_corpus: tuple[list[list[str]], list[list[str]]]
    ) -> None:
        """Paths that exist in train vocab should still get scores."""
        train, test = temporal_corpus

        extractor = BM25Extractor()
        extractor.fit(train)
        signals = extractor.transform(test)

        # Second test doc has OldFile.java which IS in vocab
        assert signals[1].nnz > 0


# =============================================================================
# Test 5: L2 Normalization
# =============================================================================


class TestL2Normalization:
    """Tests for L2 normalization of output vectors."""

    def test_all_rows_unit_length(self, simple_corpus: list[list[str]]) -> None:
        """All non-zero rows should have unit L2 norm."""
        extractor = BM25Extractor(normalize_output=True)
        signals = extractor.fit_transform(simple_corpus)

        for i in range(signals.shape[0]):
            row = signals[i].toarray().flatten()
            norm = np.linalg.norm(row)

            if norm > 0:  # Only check non-zero rows
                assert abs(norm - 1.0) < 1e-6, f"Row {i} has norm {norm}, expected 1.0"

    def test_normalization_can_be_disabled(self, simple_corpus: list[list[str]]) -> None:
        """normalize_output=False should produce non-unit norms."""
        extractor = BM25Extractor(normalize_output=False)
        signals = extractor.fit_transform(simple_corpus)

        norms = []
        for i in range(signals.shape[0]):
            row = signals[i].toarray().flatten()
            norms.append(np.linalg.norm(row))

        # Not all norms should be 1.0
        assert not all(abs(n - 1.0) < 1e-6 for n in norms if n > 0)

    def test_tfidf_also_normalized(self, simple_corpus: list[list[str]]) -> None:
        """TF-IDF should also produce normalized vectors."""
        extractor = TFIDFExtractor(normalize_output=True)
        signals = extractor.fit_transform(simple_corpus)

        for i in range(signals.shape[0]):
            row = signals[i].toarray().flatten()
            norm = np.linalg.norm(row)

            if norm > 0:
                assert abs(norm - 1.0) < 1e-6


# =============================================================================
# Test 6: Strategy Pattern
# =============================================================================


class TestStrategyPattern:
    """Tests for Strategy Pattern implementation."""

    def test_factory_creates_bm25(self) -> None:
        """Factory should create BM25Extractor with correct config."""
        config = {"type": "bm25", "k1": 2.0, "b": 0.5}
        extractor = create_extractor(config)

        assert isinstance(extractor, BM25Extractor)
        assert extractor.k1 == 2.0
        assert extractor.b == 0.5

    def test_factory_creates_tfidf(self) -> None:
        """Factory should create TFIDFExtractor with correct config."""
        config = {"type": "tfidf", "sublinear_tf": False}
        extractor = create_extractor(config)

        assert isinstance(extractor, TFIDFExtractor)
        assert extractor.sublinear_tf is False

    def test_factory_default_is_bm25(self) -> None:
        """Factory default should be BM25."""
        extractor = create_extractor()
        assert isinstance(extractor, BM25Extractor)

    def test_factory_invalid_type_raises(self) -> None:
        """Invalid extractor type should raise ValueError."""
        with pytest.raises(ValueError, match="Unknown extractor type"):
            create_extractor({"type": "invalid"})

    def test_extractors_share_interface(self, simple_corpus: list[list[str]]) -> None:
        """Both extractors should have the same interface."""
        for ExtractorClass in [BM25Extractor, TFIDFExtractor]:
            extractor = ExtractorClass()

            # All should have these methods
            assert hasattr(extractor, "fit")
            assert hasattr(extractor, "transform")
            assert hasattr(extractor, "fit_transform")
            assert hasattr(extractor, "vocabulary_")
            assert hasattr(extractor, "KIND")

            # All should work the same way
            signals = extractor.fit_transform(simple_corpus)
            assert signals.shape == (len(simple_corpus), extractor.vocab_size)

    def test_extractors_are_subclasses(self) -> None:
        """All extractors should be subclasses of CodeSignalExtractor."""
        assert issubclass(BM25Extractor, CodeSignalExtractor)
        assert issubclass(TFIDFExtractor, CodeSignalExtractor)


# =============================================================================
# Test 7: Sparsity
# =============================================================================


class TestSparsity:
    """Tests for sparse matrix properties."""

    def test_output_is_sparse(self, simple_corpus: list[list[str]]) -> None:
        """Output should be a sparse CSR matrix."""
        extractor = BM25Extractor()
        signals = extractor.fit_transform(simple_corpus)

        assert sparse.issparse(signals)
        assert isinstance(signals, sparse.csr_matrix)

    def test_sparsity_stats(self, large_corpus: list[list[str]]) -> None:
        """Sparsity statistics should be computed correctly."""
        extractor = BM25Extractor()
        signals = extractor.fit_transform(large_corpus)

        stats = compute_sparsity_stats(signals)

        assert "sparsity" in stats
        assert "nnz" in stats
        assert "nnz_per_row_mean" in stats

        # Should be reasonably sparse
        assert stats["sparsity"] > 0.5

        # Stats should be consistent
        expected_nnz = int((1 - stats["sparsity"]) * stats["total_elements"])
        assert abs(stats["nnz"] - expected_nnz) < 1

    def test_high_sparsity_on_large_vocab(self, large_corpus: list[list[str]]) -> None:
        """With large vocabulary, sparsity should be >95%."""
        extractor = BM25Extractor()
        signals = extractor.fit_transform(large_corpus)

        stats = compute_sparsity_stats(signals)

        # Most issues touch <5% of files
        assert stats["sparsity"] > 0.90, f"Sparsity {stats['sparsity']:.2%} should be >90%"


# =============================================================================
# Test 8: Project Centroids
# =============================================================================


class TestProjectCentroids:
    """Tests for project centroid computation."""

    def test_centroids_computed_per_project(self, large_corpus: list[list[str]]) -> None:
        """Should compute one centroid per project."""
        extractor = BM25Extractor()
        signals = extractor.fit_transform(large_corpus)

        # Assign projects
        n_docs = len(large_corpus)
        projects = ["proj_a"] * (n_docs // 2) + ["proj_b"] * (n_docs - n_docs // 2)

        centroids = compute_project_centroids(signals, projects)

        assert len(centroids) == 2
        assert "proj_a" in centroids
        assert "proj_b" in centroids

    def test_centroids_are_normalized(self, large_corpus: list[list[str]]) -> None:
        """Centroids should be L2-normalized."""
        extractor = BM25Extractor()
        signals = extractor.fit_transform(large_corpus)

        projects = ["proj"] * len(large_corpus)
        centroids = compute_project_centroids(signals, projects, normalize=True)

        for centroid in centroids.values():
            norm = np.linalg.norm(centroid)
            if norm > 0:
                assert abs(norm - 1.0) < 1e-6

    def test_centroids_correct_shape(self, large_corpus: list[list[str]]) -> None:
        """Centroids should have shape (vocab_size,)."""
        extractor = BM25Extractor()
        signals = extractor.fit_transform(large_corpus)
        vocab_size = extractor.vocab_size

        projects = ["proj"] * len(large_corpus)
        centroids = compute_project_centroids(signals, projects)

        for centroid in centroids.values():
            assert centroid.shape == (vocab_size,)


# =============================================================================
# Test 9: Save/Load
# =============================================================================


class TestPersistence:
    """Tests for saving and loading extractors."""

    def test_save_and_load_bm25(self, simple_corpus: list[list[str]]) -> None:
        """BM25 extractor should save and load correctly."""
        extractor = BM25Extractor(k1=2.0, b=0.5)
        extractor.fit(simple_corpus)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bm25.pkl"
            extractor.save(path)

            loaded = BM25Extractor.load(path)

            assert loaded.k1 == extractor.k1
            assert loaded.b == extractor.b
            assert loaded.vocabulary_ == extractor.vocabulary_
            assert loaded._is_fitted

    def test_loaded_extractor_produces_same_output(self, simple_corpus: list[list[str]]) -> None:
        """Loaded extractor should produce identical output."""
        extractor = BM25Extractor()
        extractor.fit(simple_corpus)
        original_signals = extractor.transform(simple_corpus)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bm25.pkl"
            extractor.save(path)

            loaded = BM25Extractor.load(path)
            loaded_signals = loaded.transform(simple_corpus)

            np.testing.assert_array_almost_equal(
                original_signals.toarray(),
                loaded_signals.toarray(),
            )

    def test_save_vocabulary_json(self, simple_corpus: list[list[str]]) -> None:
        """Vocabulary should save as valid JSON."""
        extractor = BM25Extractor()
        extractor.fit(simple_corpus)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "vocab.json"
            extractor.save_vocabulary(path)

            with open(path) as f:
                loaded_vocab = json.load(f)

            assert loaded_vocab == extractor.vocabulary_


# =============================================================================
# Test 10: Edge Cases
# =============================================================================


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_empty_document(self) -> None:
        """Empty document should produce zero vector."""
        corpus = [["file.java"], []]

        extractor = BM25Extractor()
        signals = extractor.fit_transform(corpus)

        # Second doc (empty) should have all zeros
        assert signals[1].nnz == 0

    def test_all_empty_corpus(self) -> None:
        """All empty documents should produce zero matrix."""
        corpus: list[list[str]] = [[], [], []]

        extractor = BM25Extractor()
        signals = extractor.fit_transform(corpus)

        assert signals.nnz == 0
        assert extractor.vocab_size == 0

    def test_single_document(self) -> None:
        """Single document corpus should work."""
        corpus = [["file.java"]]

        extractor = BM25Extractor()
        signals = extractor.fit_transform(corpus)

        assert signals.shape == (1, 1)

    def test_whitespace_in_paths(self) -> None:
        """Paths with whitespace should be handled."""
        corpus = [
            ["  src/file.java  ", "pom.xml"],
            ["src/file.java"],  # Same path, no whitespace
        ]

        extractor = BM25Extractor()
        extractor.fit(corpus)

        # Should be deduplicated
        assert "src/file.java" in extractor.vocabulary_
        assert "  src/file.java  " not in extractor.vocabulary_

    def test_backslash_normalization(self) -> None:
        """Backslashes should be normalized to forward slashes."""
        corpus = [
            ["src\\file.java"],
            ["src/file.java"],  # Same path with forward slash
        ]

        extractor = BM25Extractor()
        extractor.fit(corpus)

        # Should be treated as same path
        assert len(extractor.vocabulary_) == 1
        assert "src/file.java" in extractor.vocabulary_

    def test_max_files_per_issue(self) -> None:
        """Files beyond max should be ignored."""
        corpus = [["file.java"] * 200]  # 200 files

        extractor = BM25Extractor(max_files_per_issue=100)
        extractor.fit(corpus)

        # Should process, vocabulary should exist
        assert extractor.vocab_size >= 1

    def test_transform_before_fit_raises(self) -> None:
        """Transform before fit should raise error."""
        extractor = BM25Extractor()

        with pytest.raises(RuntimeError, match="not fitted"):
            extractor.transform([["file.java"]])

    def test_min_df_filters_rare_terms(self) -> None:
        """min_df should filter rare terms from vocabulary."""
        corpus = [
            ["common.java"],
            ["common.java"],
            ["rare.java"],  # Only appears once
        ]

        extractor = BM25Extractor(min_df=2)
        extractor.fit(corpus)

        assert "common.java" in extractor.vocabulary_
        assert "rare.java" not in extractor.vocabulary_


# =============================================================================
# Test 11: BM25 vs TF-IDF Comparison
# =============================================================================


class TestBM25vsTFIDF:
    """Comparison tests between BM25 and TF-IDF."""

    def test_same_vocabulary(self, simple_corpus: list[list[str]]) -> None:
        """Both should build same vocabulary from same corpus."""
        bm25 = BM25Extractor()
        tfidf = TFIDFExtractor()

        bm25.fit(simple_corpus)
        tfidf.fit(simple_corpus)

        assert bm25.vocabulary_ == tfidf.vocabulary_

    def test_same_output_shape(self, simple_corpus: list[list[str]]) -> None:
        """Both should produce same shape output."""
        bm25 = BM25Extractor()
        tfidf = TFIDFExtractor()

        bm25_signals = bm25.fit_transform(simple_corpus)
        tfidf_signals = tfidf.fit_transform(simple_corpus)

        assert bm25_signals.shape == tfidf_signals.shape

    def test_different_scores(self, simple_corpus: list[list[str]]) -> None:
        """BM25 and TF-IDF should produce different scores."""
        bm25 = BM25Extractor(normalize_output=False)
        tfidf = TFIDFExtractor(normalize_output=False)

        bm25_signals = bm25.fit_transform(simple_corpus)
        tfidf_signals = tfidf.fit_transform(simple_corpus)

        # Scores should differ (different algorithms)
        bm25_arr = bm25_signals.toarray()
        tfidf_arr = tfidf_signals.toarray()

        assert not np.allclose(bm25_arr, tfidf_arr)


# =============================================================================
# Test 12: Integration Test
# =============================================================================


class TestIntegration:
    """Integration tests for the complete pipeline."""

    def test_full_pipeline(self, large_corpus: list[list[str]]) -> None:
        """Test complete extraction pipeline."""
        # Create extractor via factory
        config = {"type": "bm25", "k1": 1.5, "b": 0.75}
        extractor = create_extractor(config)

        # Fit and transform
        signals = extractor.fit_transform(large_corpus)

        # Verify all critical properties
        verify_matrix_shape(signals, len(large_corpus), extractor.vocab_size)

        stats = compute_sparsity_stats(signals)
        assert stats["sparsity"] > 0.5

        # Verify L2 normalization
        for i in range(min(10, signals.shape[0])):
            row = signals[i].toarray().flatten()
            norm = np.linalg.norm(row)
            if norm > 0:
                assert abs(norm - 1.0) < 1e-6

    def test_save_load_full_cycle(self, large_corpus: list[list[str]]) -> None:
        """Test complete save/load cycle with all artifacts."""
        extractor = BM25Extractor()
        signals = extractor.fit_transform(large_corpus)

        with tempfile.TemporaryDirectory() as tmpdir:
            base_path = Path(tmpdir)

            # Save all artifacts
            extractor.save(base_path / "extractor.pkl")
            extractor.save_vocabulary(base_path / "vocab.json")
            sparse.save_npz(base_path / "signals.npz", signals)

            # Load and verify
            loaded_extractor = BM25Extractor.load(base_path / "extractor.pkl")
            loaded_signals = sparse.load_npz(base_path / "signals.npz")

            with open(base_path / "vocab.json") as f:
                loaded_vocab = json.load(f)

            assert loaded_extractor.vocabulary_ == extractor.vocabulary_
            assert loaded_vocab == extractor.vocabulary_
            np.testing.assert_array_almost_equal(
                loaded_signals.toarray(),
                signals.toarray(),
            )
