"""Unit tests for SEOSS PyTorch Dataset.

CPPR-12: Prepare Feature Tensors & Batching

Tests cover:
- Dataset initialization and lengths
- Tensor shapes and dtypes
- Collate function behavior
- Label vocabulary
- No NaN/Inf validation
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy import sparse
from torch.utils.data import DataLoader

from cppr.data.dataset import (
    LABEL_VOCAB,
    LABEL_VOCAB_INV,
    SEOSSDataset,
    collate_keep_sparse,
    collate_sparse_to_dense,
    create_dataloaders,
    validate_datasets,
)

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def sample_bm25_matrix() -> sparse.csr_matrix:
    """Create sample BM25 matrix (100 issues x 50 vocab)."""
    np.random.seed(42)

    # Create sparse matrix with ~5 nonzero per row
    n_issues = 100
    vocab_size = 50
    nnz_per_row = 5

    data = []
    row_ind = []
    col_ind = []

    for i in range(n_issues):
        cols = np.random.choice(vocab_size, nnz_per_row, replace=False)
        vals = np.random.rand(nnz_per_row).astype(np.float32)
        for c, v in zip(cols, vals, strict=True):
            data.append(v)
            row_ind.append(i)
            col_ind.append(c)

    return sparse.csr_matrix((data, (row_ind, col_ind)), shape=(n_issues, vocab_size))


@pytest.fixture
def sample_labels() -> np.ndarray:
    """Create sample labels (100 issues, 3 classes)."""
    np.random.seed(42)
    return np.random.randint(0, 3, size=100).astype(np.int64)


@pytest.fixture
def sample_split_indices() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create sample split indices (60/25/15 split)."""
    np.random.seed(42)
    all_indices = np.arange(100)
    np.random.shuffle(all_indices)

    train_idx = all_indices[:60]
    val_idx = all_indices[60:85]
    test_idx = all_indices[85:]

    return train_idx, val_idx, test_idx


# =============================================================================
# Dataset Initialization Tests
# =============================================================================


class TestDatasetInitialization:
    """Tests for dataset creation and basic properties."""

    def test_dataset_creation(
        self,
        sample_bm25_matrix: sparse.csr_matrix,
        sample_labels: np.ndarray,
    ) -> None:
        """Dataset should be created successfully."""
        dataset = SEOSSDataset(sample_bm25_matrix, sample_labels)
        assert len(dataset) == 100

    def test_dataset_with_indices(
        self,
        sample_bm25_matrix: sparse.csr_matrix,
        sample_labels: np.ndarray,
        sample_split_indices: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        """Dataset with indices should have correct length."""
        train_idx, _, _ = sample_split_indices
        dataset = SEOSSDataset(sample_bm25_matrix, sample_labels, train_idx, "train")
        assert len(dataset) == len(train_idx)

    def test_vocab_size(
        self,
        sample_bm25_matrix: sparse.csr_matrix,
        sample_labels: np.ndarray,
    ) -> None:
        """Vocab size should match matrix columns."""
        dataset = SEOSSDataset(sample_bm25_matrix, sample_labels)
        assert dataset.vocab_size == 50


# =============================================================================
# Indexing Tests
# =============================================================================


class TestDatasetIndexing:
    """Tests for __getitem__ behavior."""

    def test_getitem_returns_tuple(
        self,
        sample_bm25_matrix: sparse.csr_matrix,
        sample_labels: np.ndarray,
    ) -> None:
        """__getitem__ should return (bm25, label) tuple."""
        dataset = SEOSSDataset(sample_bm25_matrix, sample_labels)
        item = dataset[0]

        assert isinstance(item, tuple)
        assert len(item) == 2

    def test_bm25_tensor_shape(
        self,
        sample_bm25_matrix: sparse.csr_matrix,
        sample_labels: np.ndarray,
    ) -> None:
        """BM25 tensor should have correct shape."""
        dataset = SEOSSDataset(sample_bm25_matrix, sample_labels)
        bm25, _ = dataset[0]

        # Sparse tensor, check size
        assert bm25.shape == (50,)  # vocab_size

    def test_bm25_tensor_dtype(
        self,
        sample_bm25_matrix: sparse.csr_matrix,
        sample_labels: np.ndarray,
    ) -> None:
        """BM25 tensor should be float32."""
        dataset = SEOSSDataset(sample_bm25_matrix, sample_labels)
        bm25, _ = dataset[0]

        assert bm25.dtype == torch.float32

    def test_label_dtype(
        self,
        sample_bm25_matrix: sparse.csr_matrix,
        sample_labels: np.ndarray,
    ) -> None:
        """Label should be int64."""
        dataset = SEOSSDataset(sample_bm25_matrix, sample_labels)
        _, label = dataset[0]

        assert label.dtype == torch.int64

    def test_label_is_scalar(
        self,
        sample_bm25_matrix: sparse.csr_matrix,
        sample_labels: np.ndarray,
    ) -> None:
        """Label should be scalar (0-dim tensor)."""
        dataset = SEOSSDataset(sample_bm25_matrix, sample_labels)
        _, label = dataset[0]

        assert label.dim() == 0

    def test_get_dense(
        self,
        sample_bm25_matrix: sparse.csr_matrix,
        sample_labels: np.ndarray,
    ) -> None:
        """get_dense should return dense tensors."""
        dataset = SEOSSDataset(sample_bm25_matrix, sample_labels)
        bm25, label = dataset.get_dense(0)

        assert not bm25.is_sparse
        assert bm25.shape == (50,)


# =============================================================================
# Collate Function Tests
# =============================================================================


class TestCollateFunctions:
    """Tests for collate functions."""

    def test_collate_sparse_to_dense_shapes(
        self,
        sample_bm25_matrix: sparse.csr_matrix,
        sample_labels: np.ndarray,
    ) -> None:
        """Collate should produce correct batch shapes."""
        dataset = SEOSSDataset(sample_bm25_matrix, sample_labels)
        loader = DataLoader(dataset, batch_size=16, collate_fn=collate_sparse_to_dense)

        bm25_batch, label_batch = next(iter(loader))

        assert bm25_batch.shape == (16, 50)
        assert label_batch.shape == (16,)

    def test_collate_sparse_to_dense_dtypes(
        self,
        sample_bm25_matrix: sparse.csr_matrix,
        sample_labels: np.ndarray,
    ) -> None:
        """Collate should produce correct dtypes."""
        dataset = SEOSSDataset(sample_bm25_matrix, sample_labels)
        loader = DataLoader(dataset, batch_size=16, collate_fn=collate_sparse_to_dense)

        bm25_batch, label_batch = next(iter(loader))

        assert bm25_batch.dtype == torch.float32
        assert label_batch.dtype == torch.int64

    def test_collate_keep_sparse(
        self,
        sample_bm25_matrix: sparse.csr_matrix,
        sample_labels: np.ndarray,
    ) -> None:
        """Sparse collate should produce sparse batch."""
        dataset = SEOSSDataset(sample_bm25_matrix, sample_labels)
        loader = DataLoader(dataset, batch_size=16, collate_fn=collate_keep_sparse)

        bm25_batch, label_batch = next(iter(loader))

        assert bm25_batch.is_sparse
        assert bm25_batch.shape == (16, 50)
        assert label_batch.shape == (16,)


# =============================================================================
# DataLoader Factory Tests
# =============================================================================


class TestDataLoaderFactory:
    """Tests for create_dataloaders function."""

    def test_create_dataloaders(
        self,
        sample_bm25_matrix: sparse.csr_matrix,
        sample_labels: np.ndarray,
        sample_split_indices: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        """Factory should create all three loaders."""
        train_idx, val_idx, test_idx = sample_split_indices

        train_ds = SEOSSDataset(sample_bm25_matrix, sample_labels, train_idx, "train")
        val_ds = SEOSSDataset(sample_bm25_matrix, sample_labels, val_idx, "val")
        test_ds = SEOSSDataset(sample_bm25_matrix, sample_labels, test_idx, "test")

        train_loader, val_loader, test_loader = create_dataloaders(
            train_ds, val_ds, test_ds, batch_size=16
        )

        assert isinstance(train_loader, DataLoader)
        assert isinstance(val_loader, DataLoader)
        assert isinstance(test_loader, DataLoader)

    def test_dataloaders_iteration(
        self,
        sample_bm25_matrix: sparse.csr_matrix,
        sample_labels: np.ndarray,
        sample_split_indices: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        """Loaders should be iterable."""
        train_idx, val_idx, test_idx = sample_split_indices

        train_ds = SEOSSDataset(sample_bm25_matrix, sample_labels, train_idx, "train")
        val_ds = SEOSSDataset(sample_bm25_matrix, sample_labels, val_idx, "val")
        test_ds = SEOSSDataset(sample_bm25_matrix, sample_labels, test_idx, "test")

        train_loader, _, _ = create_dataloaders(train_ds, val_ds, test_ds, batch_size=16)

        batches = list(train_loader)
        assert len(batches) > 0


# =============================================================================
# Label Vocabulary Tests
# =============================================================================


class TestLabelVocabulary:
    """Tests for label vocabulary."""

    def test_label_vocab_size(self) -> None:
        """Vocab should have 12 projects."""
        assert len(LABEL_VOCAB) == 12

    def test_label_vocab_values(self) -> None:
        """Vocab values should be 0-11."""
        assert set(LABEL_VOCAB.values()) == set(range(12))

    def test_label_vocab_inverse(self) -> None:
        """Inverse vocab should map correctly."""
        for name, idx in LABEL_VOCAB.items():
            assert LABEL_VOCAB_INV[idx] == name

    def test_known_projects(self) -> None:
        """Known projects should be in vocab."""
        assert "spark" in LABEL_VOCAB
        assert "hbase" in LABEL_VOCAB
        assert "derby" in LABEL_VOCAB


# =============================================================================
# Validation Tests
# =============================================================================


class TestValidation:
    """Tests for validation functions."""

    def test_validate_datasets_passes(
        self,
        sample_bm25_matrix: sparse.csr_matrix,
        sample_labels: np.ndarray,
        sample_split_indices: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        """Validation should pass for valid datasets."""
        train_idx, val_idx, test_idx = sample_split_indices

        train_ds = SEOSSDataset(sample_bm25_matrix, sample_labels, train_idx, "train")
        val_ds = SEOSSDataset(sample_bm25_matrix, sample_labels, val_idx, "val")
        test_ds = SEOSSDataset(sample_bm25_matrix, sample_labels, test_idx, "test")

        report = validate_datasets(
            train_ds,
            val_ds,
            test_ds,
            expected_total=100,
            expected_vocab=50,
            num_classes=3,
        )

        assert report["validation"]["all_checks_passed"] is True

    def test_no_nan_inf(
        self,
        sample_bm25_matrix: sparse.csr_matrix,
        sample_labels: np.ndarray,
    ) -> None:
        """Should detect no NaN/Inf in valid data."""
        dataset = SEOSSDataset(sample_bm25_matrix, sample_labels)
        loader = DataLoader(dataset, batch_size=32, collate_fn=collate_sparse_to_dense)

        bm25_batch, _ = next(iter(loader))

        assert not torch.isnan(bm25_batch).any()
        assert not torch.isinf(bm25_batch).any()


# =============================================================================
# Edge Cases
# =============================================================================


class TestEdgeCases:
    """Tests for edge cases."""

    def test_empty_row(self) -> None:
        """Handle row with all zeros."""
        # Create matrix with one empty row
        data = [1.0, 1.0]
        row_ind = [0, 1]  # Row 2 is empty
        col_ind = [0, 0]

        bm25 = sparse.csr_matrix((data, (row_ind, col_ind)), shape=(3, 10))
        labels = np.array([0, 0, 0], dtype=np.int64)

        dataset = SEOSSDataset(bm25, labels)

        # Empty row should still work
        bm25_vec, label = dataset[2]
        assert bm25_vec.shape == (10,)
        assert bm25_vec._nnz() == 0  # No nonzero elements

    def test_single_element_batch(self) -> None:
        """Handle batch size 1."""
        data = [1.0]
        row_ind = [0]
        col_ind = [0]

        bm25 = sparse.csr_matrix((data, (row_ind, col_ind)), shape=(1, 10))
        labels = np.array([0], dtype=np.int64)

        dataset = SEOSSDataset(bm25, labels)
        loader = DataLoader(dataset, batch_size=1, collate_fn=collate_sparse_to_dense)

        bm25_batch, label_batch = next(iter(loader))

        assert bm25_batch.shape == (1, 10)
        assert label_batch.shape == (1,)

    def test_last_batch_smaller(
        self,
        sample_bm25_matrix: sparse.csr_matrix,
        sample_labels: np.ndarray,
    ) -> None:
        """Last batch may be smaller than batch_size."""
        dataset = SEOSSDataset(sample_bm25_matrix, sample_labels)
        loader = DataLoader(
            dataset, batch_size=32, collate_fn=collate_sparse_to_dense, drop_last=False
        )

        batches = list(loader)
        last_batch = batches[-1]

        # 100 issues / 32 = 3 full batches + 1 batch of 4
        assert last_batch[0].shape[0] == 100 % 32  # 4

    def test_label_distribution(
        self,
        sample_bm25_matrix: sparse.csr_matrix,
        sample_labels: np.ndarray,
    ) -> None:
        """Label distribution should be computed correctly."""
        # Override LABEL_VOCAB_INV for this test
        import cppr.data.dataset as ds_module

        original_inv = ds_module.LABEL_VOCAB_INV
        ds_module.LABEL_VOCAB_INV = {0: "class_0", 1: "class_1", 2: "class_2"}

        try:
            dataset = SEOSSDataset(sample_bm25_matrix, sample_labels)
            dist = dataset.label_distribution

            assert sum(dist.values()) == 100
            assert all(v > 0 for v in dist.values())  # All classes present
        finally:
            ds_module.LABEL_VOCAB_INV = original_inv
