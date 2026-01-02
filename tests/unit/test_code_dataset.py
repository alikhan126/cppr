"""Unit tests for code signal datasets.

CPPR-14: Load & Integrate BM25 Code Signals

Tests for CodeSignalDataset, MultimodalDataset, and integration validation.

Usage:
    uv run pytest tests/unit/test_code_dataset.py -v
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import sparse

from cppr.features.code_dataset import (
    CodeSignalDataset,
    MultimodalDataset,
    create_code_dataloaders,
    create_multimodal_dataloaders,
    validate_code_datasets,
    validate_modality_alignment,
)

# =============================================================================
# Test Fixtures
# =============================================================================


@pytest.fixture
def sample_code_signals() -> sparse.csr_matrix:
    """Create sample sparse code signal matrix."""
    n_issues = 100
    vocab_size = 500
    # Create sparse random matrix with ~5% density
    signals = sparse.random(n_issues, vocab_size, density=0.05, format="csr", dtype=np.float32)
    return signals


@pytest.fixture
def sample_text_embeddings() -> np.ndarray:
    """Create sample text embeddings."""
    n_issues = 100
    embedding_dim = 384
    # Create random embeddings and L2 normalize
    embeddings = np.random.randn(n_issues, embedding_dim).astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / norms
    return embeddings


@pytest.fixture
def sample_labels() -> np.ndarray:
    """Create sample labels (12 classes)."""
    n_issues = 100
    return np.random.randint(0, 12, size=n_issues).astype(np.int64)


@pytest.fixture
def sample_indices() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create sample train/val/test indices."""
    n_issues = 100
    indices = np.arange(n_issues)
    np.random.shuffle(indices)
    train_idx = indices[:60]
    val_idx = indices[60:80]
    test_idx = indices[80:]
    return train_idx, val_idx, test_idx


@pytest.fixture
def temp_artifacts(
    sample_code_signals: sparse.csr_matrix,
    sample_text_embeddings: np.ndarray,
    sample_labels: np.ndarray,
    sample_indices: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> str:
    """Create temporary artifact directory with all required files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmppath = Path(tmpdir)

        # Save code signals
        sparse.save_npz(tmppath / "code_signals_bm25.npz", sample_code_signals)

        # Save text embeddings
        np.save(tmppath / "text_embeddings.npy", sample_text_embeddings)

        # Save labels
        np.save(tmppath / "labels.npy", sample_labels)

        # Save indices
        train_idx, val_idx, test_idx = sample_indices
        np.save(tmppath / "train_idx.npy", train_idx)
        np.save(tmppath / "val_idx.npy", val_idx)
        np.save(tmppath / "test_idx.npy", test_idx)

        yield tmpdir


# =============================================================================
# Test: CodeSignalDataset
# =============================================================================


class TestCodeSignalDataset:
    """Tests for CodeSignalDataset class."""

    def test_init_without_indices(
        self,
        sample_code_signals: sparse.csr_matrix,
        sample_labels: np.ndarray,
    ) -> None:
        """Test initialization without split indices."""
        ds = CodeSignalDataset(
            signals=sample_code_signals,
            labels=sample_labels,
            split_name="full",
        )

        assert len(ds) == 100
        assert ds.vocab_size == 500
        assert ds.split_name == "full"

    def test_init_with_indices(
        self,
        sample_code_signals: sparse.csr_matrix,
        sample_labels: np.ndarray,
        sample_indices: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        """Test initialization with split indices."""
        train_idx, _, _ = sample_indices

        ds = CodeSignalDataset(
            signals=sample_code_signals,
            labels=sample_labels,
            indices=train_idx,
            split_name="train",
        )

        assert len(ds) == len(train_idx)
        assert ds.vocab_size == 500

    def test_getitem_returns_dense_by_default(
        self,
        sample_code_signals: sparse.csr_matrix,
        sample_labels: np.ndarray,
    ) -> None:
        """Test __getitem__ returns dense tensors by default."""
        ds = CodeSignalDataset(
            signals=sample_code_signals,
            labels=sample_labels,
            return_dense=True,
        )

        signal, label = ds[0]

        assert isinstance(signal, torch.Tensor)
        assert isinstance(label, torch.Tensor)
        assert signal.shape == (500,)
        assert signal.dtype == torch.float32
        assert label.dtype == torch.int64

    def test_getitem_returns_sparse_when_configured(
        self,
        sample_code_signals: sparse.csr_matrix,
        sample_labels: np.ndarray,
    ) -> None:
        """Test __getitem__ returns sparse tensors when configured."""
        ds = CodeSignalDataset(
            signals=sample_code_signals,
            labels=sample_labels,
            return_dense=False,
        )

        signal, label = ds[0]

        assert signal.is_sparse
        assert signal.shape == (500,)

    def test_num_classes(
        self,
        sample_code_signals: sparse.csr_matrix,
        sample_labels: np.ndarray,
    ) -> None:
        """Test num_classes property."""
        ds = CodeSignalDataset(signals=sample_code_signals, labels=sample_labels)
        assert ds.num_classes == 12

    def test_sparsity_property(
        self,
        sample_code_signals: sparse.csr_matrix,
        sample_labels: np.ndarray,
    ) -> None:
        """Test sparsity property calculation."""
        ds = CodeSignalDataset(signals=sample_code_signals, labels=sample_labels)

        # ~5% density means ~95% sparsity
        assert 0.90 <= ds.sparsity <= 1.0

    def test_get_stats(
        self,
        sample_code_signals: sparse.csr_matrix,
        sample_labels: np.ndarray,
    ) -> None:
        """Test get_stats returns expected keys."""
        ds = CodeSignalDataset(signals=sample_code_signals, labels=sample_labels)
        stats = ds.get_stats()

        assert "split_name" in stats
        assert "size" in stats
        assert "vocab_size" in stats
        assert "signals_shape" in stats
        assert "signals_nnz" in stats
        assert "sparsity" in stats
        assert "label_distribution" in stats

    def test_from_artifacts(self, temp_artifacts: str) -> None:
        """Test loading datasets from saved artifacts."""
        train_ds, val_ds, test_ds = CodeSignalDataset.from_artifacts(
            signals_path=Path(temp_artifacts) / "code_signals_bm25.npz",
            splits_dir=temp_artifacts,
            labels_path=Path(temp_artifacts) / "labels.npy",
        )

        assert len(train_ds) == 60
        assert len(val_ds) == 20
        assert len(test_ds) == 20
        assert train_ds.split_name == "train"
        assert val_ds.split_name == "val"
        assert test_ds.split_name == "test"


# =============================================================================
# Test: MultimodalDataset
# =============================================================================


class TestMultimodalDataset:
    """Tests for MultimodalDataset class."""

    def test_init_validates_alignment(
        self,
        sample_code_signals: sparse.csr_matrix,
        sample_labels: np.ndarray,
    ) -> None:
        """Test initialization validates text/code alignment."""
        # Create mismatched text embeddings
        wrong_size_text = np.random.randn(50, 384).astype(np.float32)

        with pytest.raises(ValueError, match="Modality size mismatch"):
            MultimodalDataset(
                text_embeddings=wrong_size_text,
                code_signals=sample_code_signals,
                labels=sample_labels,
            )

    def test_init_with_aligned_data(
        self,
        sample_text_embeddings: np.ndarray,
        sample_code_signals: sparse.csr_matrix,
        sample_labels: np.ndarray,
    ) -> None:
        """Test initialization with aligned data."""
        ds = MultimodalDataset(
            text_embeddings=sample_text_embeddings,
            code_signals=sample_code_signals,
            labels=sample_labels,
            split_name="full",
        )

        assert len(ds) == 100
        assert ds.text_dim == 384
        assert ds.code_dim == 500
        assert ds.combined_dim == 884

    def test_getitem_returns_three_tensors(
        self,
        sample_text_embeddings: np.ndarray,
        sample_code_signals: sparse.csr_matrix,
        sample_labels: np.ndarray,
    ) -> None:
        """Test __getitem__ returns (text, code, label) tuple."""
        ds = MultimodalDataset(
            text_embeddings=sample_text_embeddings,
            code_signals=sample_code_signals,
            labels=sample_labels,
        )

        text, code, label = ds[0]

        assert isinstance(text, torch.Tensor)
        assert isinstance(code, torch.Tensor)
        assert isinstance(label, torch.Tensor)
        assert text.shape == (384,)
        assert code.shape == (500,)
        assert label.shape == ()

    def test_from_artifacts(self, temp_artifacts: str) -> None:
        """Test loading multimodal datasets from saved artifacts."""
        train_ds, val_ds, test_ds = MultimodalDataset.from_artifacts(
            text_path=Path(temp_artifacts) / "text_embeddings.npy",
            code_path=Path(temp_artifacts) / "code_signals_bm25.npz",
            splits_dir=temp_artifacts,
            labels_path=Path(temp_artifacts) / "labels.npy",
        )

        assert len(train_ds) == 60
        assert len(val_ds) == 20
        assert len(test_ds) == 20
        assert train_ds.text_dim == 384
        assert train_ds.code_dim == 500


# =============================================================================
# Test: DataLoaders
# =============================================================================


class TestDataLoaders:
    """Tests for DataLoader factory functions."""

    def test_create_code_dataloaders(
        self,
        sample_code_signals: sparse.csr_matrix,
        sample_labels: np.ndarray,
        sample_indices: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        """Test code signal dataloader creation."""
        train_idx, val_idx, test_idx = sample_indices

        train_ds = CodeSignalDataset(sample_code_signals, sample_labels, train_idx, "train")
        val_ds = CodeSignalDataset(sample_code_signals, sample_labels, val_idx, "val")
        test_ds = CodeSignalDataset(sample_code_signals, sample_labels, test_idx, "test")

        train_loader, val_loader, test_loader = create_code_dataloaders(
            train_ds, val_ds, test_ds, batch_size=16
        )

        # Check we can iterate
        batch = next(iter(train_loader))
        signals, labels = batch
        assert signals.shape == (16, 500)
        assert labels.shape == (16,)

    def test_create_multimodal_dataloaders(
        self,
        sample_text_embeddings: np.ndarray,
        sample_code_signals: sparse.csr_matrix,
        sample_labels: np.ndarray,
        sample_indices: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        """Test multimodal dataloader creation."""
        train_idx, val_idx, test_idx = sample_indices

        train_ds = MultimodalDataset(
            sample_text_embeddings,
            sample_code_signals,
            sample_labels,
            train_idx,
            "train",
        )
        val_ds = MultimodalDataset(
            sample_text_embeddings,
            sample_code_signals,
            sample_labels,
            val_idx,
            "val",
        )
        test_ds = MultimodalDataset(
            sample_text_embeddings,
            sample_code_signals,
            sample_labels,
            test_idx,
            "test",
        )

        train_loader, val_loader, test_loader = create_multimodal_dataloaders(
            train_ds, val_ds, test_ds, batch_size=16
        )

        # Check we can iterate
        batch = next(iter(train_loader))
        text, code, labels = batch
        assert text.shape == (16, 384)
        assert code.shape == (16, 500)
        assert labels.shape == (16,)


# =============================================================================
# Test: Validation Functions
# =============================================================================


class TestValidation:
    """Tests for validation functions."""

    def test_validate_modality_alignment(self, temp_artifacts: str) -> None:
        """Test modality alignment validation."""
        report = validate_modality_alignment(
            text_path=Path(temp_artifacts) / "text_embeddings.npy",
            code_path=Path(temp_artifacts) / "code_signals_bm25.npz",
            splits_dir=temp_artifacts,
            labels_path=Path(temp_artifacts) / "labels.npy",
        )

        assert report["all_passed"] is True
        assert "text_shape" in report
        assert "code_shape" in report
        assert "text_dim" in report
        assert "code_dim" in report
        assert "combined_dim" in report
        assert len(report["checks"]) > 0

    def test_validate_code_datasets(
        self,
        sample_code_signals: sparse.csr_matrix,
        sample_labels: np.ndarray,
        sample_indices: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        """Test code dataset validation."""
        train_idx, val_idx, test_idx = sample_indices

        train_ds = CodeSignalDataset(sample_code_signals, sample_labels, train_idx, "train")
        val_ds = CodeSignalDataset(sample_code_signals, sample_labels, val_idx, "val")
        test_ds = CodeSignalDataset(sample_code_signals, sample_labels, test_idx, "test")

        report = validate_code_datasets(
            train_ds,
            val_ds,
            test_ds,
            expected_total=100,
            expected_vocab=500,
            num_classes=12,
        )

        assert "dataset_info" in report
        assert "splits" in report
        assert "validation" in report
        assert report["validation"]["all_checks_passed"] is True


# =============================================================================
# Test: Integration with CPPR-13
# =============================================================================


class TestIntegration:
    """Integration tests for CPPR-14 with CPPR-13."""

    def test_alignment_with_text_embeddings(self, temp_artifacts: str) -> None:
        """Test that code signals align with text embeddings for fusion."""
        # Load both modalities
        train_ds, val_ds, test_ds = MultimodalDataset.from_artifacts(
            text_path=Path(temp_artifacts) / "text_embeddings.npy",
            code_path=Path(temp_artifacts) / "code_signals_bm25.npz",
            splits_dir=temp_artifacts,
        )

        # Verify consistent split sizes
        total = len(train_ds) + len(val_ds) + len(test_ds)
        assert total == 100

        # Verify we can get combined features
        text, code, label = train_ds[0]
        combined = torch.cat([text, code], dim=0)
        assert combined.shape == (train_ds.combined_dim,)

    def test_no_nan_inf_in_features(self, temp_artifacts: str) -> None:
        """Test that features have no NaN or Inf values."""
        train_ds, _, _ = MultimodalDataset.from_artifacts(
            text_path=Path(temp_artifacts) / "text_embeddings.npy",
            code_path=Path(temp_artifacts) / "code_signals_bm25.npz",
            splits_dir=temp_artifacts,
        )

        for i in range(min(10, len(train_ds))):
            text, code, _ = train_ds[i]
            assert not torch.isnan(text).any()
            assert not torch.isinf(text).any()
            assert not torch.isnan(code).any()
            assert not torch.isinf(code).any()

    def test_consistent_issue_ordering(self, temp_artifacts: str) -> None:
        """Test that issue ordering is consistent across modalities."""
        # Load text-only dataset
        from cppr.features.text_dataset import TextEmbeddingDataset

        text_train, text_val, text_test = TextEmbeddingDataset.from_artifacts(
            embeddings_path=Path(temp_artifacts) / "text_embeddings.npy",
            splits_dir=temp_artifacts,
        )

        # Load code-only dataset
        code_train, code_val, code_test = CodeSignalDataset.from_artifacts(
            signals_path=Path(temp_artifacts) / "code_signals_bm25.npz",
            splits_dir=temp_artifacts,
        )

        # Sizes should match
        assert len(text_train) == len(code_train)
        assert len(text_val) == len(code_val)
        assert len(text_test) == len(code_test)

        # Labels should match (same ordering)
        np.testing.assert_array_equal(text_train.labels, code_train.labels)
        np.testing.assert_array_equal(text_val.labels, code_val.labels)
        np.testing.assert_array_equal(text_test.labels, code_test.labels)


# =============================================================================
# Test: Edge Cases
# =============================================================================


class TestEdgeCases:
    """Tests for edge cases."""

    def test_empty_code_signal_row(self) -> None:
        """Test handling of issues with no code signals."""
        # Create signals with one empty row
        signals = sparse.lil_matrix((10, 50), dtype=np.float32)
        signals[0, 0] = 1.0
        signals[1, 1] = 1.0
        # Row 2 is all zeros
        signals[3, 3] = 1.0
        signals = signals.tocsr()

        labels = np.zeros(10, dtype=np.int64)

        ds = CodeSignalDataset(signals=signals, labels=labels)

        # Should still work - empty row returns zero vector
        signal, label = ds[2]
        assert signal.sum() == 0

    def test_single_issue_split(self) -> None:
        """Test handling of single-issue splits."""
        signals = sparse.random(100, 50, density=0.1, format="csr", dtype=np.float32)
        labels = np.zeros(100, dtype=np.int64)
        indices = np.array([42])  # Single issue

        ds = CodeSignalDataset(
            signals=signals,
            labels=labels,
            indices=indices,
            split_name="tiny",
        )

        assert len(ds) == 1
        signal, label = ds[0]
        assert signal.shape == (50,)

    def test_very_sparse_signals(self) -> None:
        """Test handling of extremely sparse signals (99.99% sparsity)."""
        n_issues = 1000
        vocab_size = 50000
        # Very sparse: only ~50 non-zeros total
        signals = sparse.random(
            n_issues, vocab_size, density=0.00001, format="csr", dtype=np.float32
        )
        labels = np.random.randint(0, 12, size=n_issues).astype(np.int64)

        ds = CodeSignalDataset(signals=signals, labels=labels)

        assert ds.sparsity > 0.99
        # Should still work
        signal, label = ds[0]
        assert signal.shape == (vocab_size,)
