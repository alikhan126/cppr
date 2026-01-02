"""Unit tests for full multimodal dataset.

CPPR-16: Implement Feature Fusion & Storage

Tests for FullMultimodalDataset, collate functions, and dataloader factory.

Usage:
    uv run pytest tests/unit/test_multimodal.py -v
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import sparse

from cppr.features.multimodal import (
    FullMultimodalDataset,
    generate_multimodal_metadata,
    get_multimodal_dataloaders,
    multimodal_collate,
    multimodal_collate_dense,
    validate_multimodal_dataset,
)

# =============================================================================
# Test Fixtures
# =============================================================================


@pytest.fixture
def sample_features() -> dict[str, np.ndarray | sparse.csr_matrix]:
    """Create sample feature arrays for testing."""
    n_issues = 100
    text_dim = 384
    code_dim = 1000
    temporal_dim = 3
    issue_type_dim = 27

    # Dense features
    text = np.random.randn(n_issues, text_dim).astype(np.float32)
    # Normalize text embeddings
    norms = np.linalg.norm(text, axis=1, keepdims=True)
    text = text / norms

    temporal = np.random.randn(n_issues, temporal_dim).astype(np.float32)
    issue_type = np.eye(issue_type_dim)[np.random.randint(0, issue_type_dim, n_issues)].astype(
        np.float32
    )
    priority = np.random.randint(1, 6, n_issues).astype(np.int8)
    labels = np.random.randint(0, 12, n_issues).astype(np.int64)

    # Sparse code signals
    code_data = np.random.rand(n_issues * 10).astype(np.float32)
    code_row = np.repeat(np.arange(n_issues), 10)
    code_col = np.random.randint(0, code_dim, n_issues * 10)
    code = sparse.csr_matrix((code_data, (code_row, code_col)), shape=(n_issues, code_dim))

    return {
        "text": text,
        "code": code,
        "temporal": temporal,
        "issue_type": issue_type,
        "priority": priority,
        "labels": labels,
    }


@pytest.fixture
def sample_indices() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create sample train/val/test indices."""
    indices = np.arange(100)
    np.random.shuffle(indices)
    return indices[:60], indices[60:80], indices[80:]


@pytest.fixture
def temp_artifacts(
    sample_features: dict[str, np.ndarray | sparse.csr_matrix],
    sample_indices: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> str:
    """Create temporary artifact directory with all feature files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmppath = Path(tmpdir)

        # Save features
        np.save(tmppath / "text_embeddings.npy", sample_features["text"])
        sparse.save_npz(tmppath / "code_signals_bm25.npz", sample_features["code"])
        np.save(tmppath / "temporal_features.npy", sample_features["temporal"])
        np.save(tmppath / "issue_type_onehot.npy", sample_features["issue_type"])
        np.save(tmppath / "priority.npy", sample_features["priority"])
        np.save(tmppath / "labels.npy", sample_features["labels"])

        # Save indices
        train_idx, val_idx, test_idx = sample_indices
        np.save(tmppath / "train_idx.npy", train_idx)
        np.save(tmppath / "val_idx.npy", val_idx)
        np.save(tmppath / "test_idx.npy", test_idx)

        yield tmpdir


# =============================================================================
# Test: FullMultimodalDataset
# =============================================================================


class TestFullMultimodalDataset:
    """Tests for FullMultimodalDataset class."""

    def test_init_all_modalities(
        self,
        sample_features: dict[str, np.ndarray | sparse.csr_matrix],
    ) -> None:
        """Test initialization with all modalities enabled."""
        ds = FullMultimodalDataset(
            text_embeddings=sample_features["text"],
            code_signals=sample_features["code"],
            temporal_features=sample_features["temporal"],
            issue_type_onehot=sample_features["issue_type"],
            priority=sample_features["priority"],
            labels=sample_features["labels"],
            split_name="test",
        )

        assert len(ds) == 100
        assert ds.use_text is True
        assert ds.use_code is True
        assert ds.use_temporal is True
        assert ds.use_metadata is True
        assert ds.text_dim == 384
        assert ds.code_dim == 1000
        assert ds.temporal_dim == 3
        assert ds.issue_type_dim == 27

    def test_init_with_indices(
        self,
        sample_features: dict[str, np.ndarray | sparse.csr_matrix],
        sample_indices: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        """Test initialization with split indices."""
        train_idx, _, _ = sample_indices

        ds = FullMultimodalDataset(
            text_embeddings=sample_features["text"],
            code_signals=sample_features["code"],
            temporal_features=sample_features["temporal"],
            issue_type_onehot=sample_features["issue_type"],
            priority=sample_features["priority"],
            labels=sample_features["labels"],
            indices=train_idx,
            split_name="train",
        )

        assert len(ds) == len(train_idx)

    def test_init_text_only(
        self,
        sample_features: dict[str, np.ndarray | sparse.csr_matrix],
    ) -> None:
        """Test initialization with text only (for baselines)."""
        ds = FullMultimodalDataset(
            text_embeddings=sample_features["text"],
            code_signals=sample_features["code"],
            temporal_features=sample_features["temporal"],
            issue_type_onehot=sample_features["issue_type"],
            priority=sample_features["priority"],
            labels=sample_features["labels"],
            use_text=True,
            use_code=False,
            use_temporal=False,
            use_metadata=False,
        )

        assert ds.use_text is True
        assert ds.use_code is False
        assert ds.use_temporal is False
        assert ds.use_metadata is False
        assert ds.dense_dim == 384
        assert ds.code_dim == 0

    def test_init_code_only(
        self,
        sample_features: dict[str, np.ndarray | sparse.csr_matrix],
    ) -> None:
        """Test initialization with code only."""
        ds = FullMultimodalDataset(
            text_embeddings=sample_features["text"],
            code_signals=sample_features["code"],
            temporal_features=sample_features["temporal"],
            issue_type_onehot=sample_features["issue_type"],
            priority=sample_features["priority"],
            labels=sample_features["labels"],
            use_text=False,
            use_code=True,
            use_temporal=False,
            use_metadata=False,
        )

        assert ds.use_text is False
        assert ds.use_code is True
        assert ds.dense_dim == 0
        assert ds.code_dim == 1000

    def test_getitem_all_modalities(
        self,
        sample_features: dict[str, np.ndarray | sparse.csr_matrix],
    ) -> None:
        """Test __getitem__ returns all modalities."""
        ds = FullMultimodalDataset(
            text_embeddings=sample_features["text"],
            code_signals=sample_features["code"],
            temporal_features=sample_features["temporal"],
            issue_type_onehot=sample_features["issue_type"],
            priority=sample_features["priority"],
            labels=sample_features["labels"],
            code_return_sparse=True,
        )

        item = ds[0]

        assert "label" in item
        assert "text" in item
        assert "code" in item
        assert "temporal" in item
        assert "issue_type" in item
        assert "priority" in item

        assert isinstance(item["label"], torch.Tensor)
        assert isinstance(item["text"], torch.Tensor)
        assert sparse.issparse(item["code"])
        assert isinstance(item["temporal"], torch.Tensor)
        assert isinstance(item["issue_type"], torch.Tensor)
        assert isinstance(item["priority"], torch.Tensor)

        assert item["text"].shape == (384,)
        assert item["code"].shape == (1, 1000)  # CSR row
        assert item["temporal"].shape == (3,)
        assert item["issue_type"].shape == (27,)

    def test_getitem_text_only(
        self,
        sample_features: dict[str, np.ndarray | sparse.csr_matrix],
    ) -> None:
        """Test __getitem__ with text only."""
        ds = FullMultimodalDataset(
            text_embeddings=sample_features["text"],
            code_signals=sample_features["code"],
            temporal_features=sample_features["temporal"],
            issue_type_onehot=sample_features["issue_type"],
            priority=sample_features["priority"],
            labels=sample_features["labels"],
            use_code=False,
            use_temporal=False,
            use_metadata=False,
        )

        item = ds[0]

        assert "label" in item
        assert "text" in item
        assert "code" not in item
        assert "temporal" not in item
        assert "issue_type" not in item
        assert "priority" not in item

    def test_from_artifacts(self, temp_artifacts: str) -> None:
        """Test loading from saved artifacts."""
        ds = FullMultimodalDataset.from_artifacts(
            feature_dir=temp_artifacts,
            splits_dir=temp_artifacts,
            split="train",
        )

        assert ds.split_name == "train"
        assert len(ds) == 60
        assert ds.use_text is True
        assert ds.use_code is True

    def test_from_artifacts_text_only(self, temp_artifacts: str) -> None:
        """Test loading text-only baseline from artifacts."""
        ds = FullMultimodalDataset.from_artifacts(
            feature_dir=temp_artifacts,
            splits_dir=temp_artifacts,
            split="train",
            use_code=False,
            use_temporal=False,
            use_metadata=False,
        )

        assert ds.use_text is True
        assert ds.use_code is False
        assert ds.use_temporal is False
        assert ds.use_metadata is False

    def test_get_stats(
        self,
        sample_features: dict[str, np.ndarray | sparse.csr_matrix],
    ) -> None:
        """Test get_stats method."""
        ds = FullMultimodalDataset(
            text_embeddings=sample_features["text"],
            code_signals=sample_features["code"],
            temporal_features=sample_features["temporal"],
            issue_type_onehot=sample_features["issue_type"],
            priority=sample_features["priority"],
            labels=sample_features["labels"],
        )

        stats = ds.get_stats()

        assert stats["size"] == 100
        assert stats["modalities"]["text"] is True
        assert stats["modalities"]["code"] is True
        assert stats["dimensions"]["text"] == 384
        assert stats["dimensions"]["code"] == 1000
        assert "code_sparsity" in stats

    def test_num_classes(
        self,
        sample_features: dict[str, np.ndarray | sparse.csr_matrix],
    ) -> None:
        """Test num_classes property."""
        ds = FullMultimodalDataset(
            text_embeddings=sample_features["text"],
            code_signals=sample_features["code"],
            temporal_features=sample_features["temporal"],
            issue_type_onehot=sample_features["issue_type"],
            priority=sample_features["priority"],
            labels=sample_features["labels"],
        )

        assert ds.num_classes == 12


# =============================================================================
# Test: Collate Functions
# =============================================================================


class TestCollateFunctions:
    """Tests for collate functions."""

    def test_multimodal_collate_sparse(
        self,
        sample_features: dict[str, np.ndarray | sparse.csr_matrix],
    ) -> None:
        """Test collate with sparse code signals."""
        ds = FullMultimodalDataset(
            text_embeddings=sample_features["text"],
            code_signals=sample_features["code"],
            temporal_features=sample_features["temporal"],
            issue_type_onehot=sample_features["issue_type"],
            priority=sample_features["priority"],
            labels=sample_features["labels"],
            code_return_sparse=True,
        )

        batch = [ds[i] for i in range(8)]
        collated = multimodal_collate(batch)

        assert collated["label"].shape == (8,)
        assert collated["text"].shape == (8, 384)
        assert collated["temporal"].shape == (8, 3)
        assert collated["issue_type"].shape == (8, 27)
        assert collated["priority"].shape == (8,)

        # Code should remain sparse
        assert sparse.issparse(collated["code"])
        assert collated["code"].shape == (8, 1000)
        assert collated["code_sparse"] is True

    def test_multimodal_collate_dense(
        self,
        sample_features: dict[str, np.ndarray | sparse.csr_matrix],
    ) -> None:
        """Test collate with dense code signals."""
        ds = FullMultimodalDataset(
            text_embeddings=sample_features["text"],
            code_signals=sample_features["code"],
            temporal_features=sample_features["temporal"],
            issue_type_onehot=sample_features["issue_type"],
            priority=sample_features["priority"],
            labels=sample_features["labels"],
            code_return_sparse=True,
        )

        batch = [ds[i] for i in range(8)]
        collated = multimodal_collate_dense(batch)

        assert collated["code"].shape == (8, 1000)
        assert isinstance(collated["code"], torch.Tensor)
        assert collated["code_sparse"] is False

    def test_collate_text_only(
        self,
        sample_features: dict[str, np.ndarray | sparse.csr_matrix],
    ) -> None:
        """Test collate with text-only baseline."""
        ds = FullMultimodalDataset(
            text_embeddings=sample_features["text"],
            code_signals=sample_features["code"],
            temporal_features=sample_features["temporal"],
            issue_type_onehot=sample_features["issue_type"],
            priority=sample_features["priority"],
            labels=sample_features["labels"],
            use_code=False,
            use_temporal=False,
            use_metadata=False,
        )

        batch = [ds[i] for i in range(8)]
        collated = multimodal_collate(batch)

        assert "text" in collated
        assert "label" in collated
        assert "code" not in collated
        assert "temporal" not in collated


# =============================================================================
# Test: DataLoader Factory
# =============================================================================


class TestDataLoaderFactory:
    """Tests for get_multimodal_dataloaders."""

    def test_create_dataloaders(self, temp_artifacts: str) -> None:
        """Test dataloader creation."""
        train_loader, val_loader, test_loader = get_multimodal_dataloaders(
            feature_dir=temp_artifacts,
            splits_dir=temp_artifacts,
            batch_size=16,
        )

        assert len(train_loader.dataset) == 60  # type: ignore[arg-type]
        assert len(val_loader.dataset) == 20  # type: ignore[arg-type]
        assert len(test_loader.dataset) == 20  # type: ignore[arg-type]

    def test_iterate_train_loader(self, temp_artifacts: str) -> None:
        """Test iterating through train loader."""
        train_loader, _, _ = get_multimodal_dataloaders(
            feature_dir=temp_artifacts,
            splits_dir=temp_artifacts,
            batch_size=16,
            code_return_sparse=True,
        )

        batch = next(iter(train_loader))

        assert "label" in batch
        assert "text" in batch
        assert "code" in batch
        assert sparse.issparse(batch["code"])

    def test_iterate_full_epoch(self, temp_artifacts: str) -> None:
        """Test iterating through full epoch without errors."""
        train_loader, val_loader, test_loader = get_multimodal_dataloaders(
            feature_dir=temp_artifacts,
            splits_dir=temp_artifacts,
            batch_size=16,
        )

        train_count = 0
        for _batch in train_loader:
            train_count += 1
        assert train_count > 0

        val_count = 0
        for _batch in val_loader:
            val_count += 1
        assert val_count > 0

        test_count = 0
        for _batch in test_loader:
            test_count += 1
        assert test_count > 0

    def test_text_only_baseline(self, temp_artifacts: str) -> None:
        """Test text-only baseline configuration."""
        train_loader, _, _ = get_multimodal_dataloaders(
            feature_dir=temp_artifacts,
            splits_dir=temp_artifacts,
            batch_size=16,
            use_code=False,
            use_temporal=False,
            use_metadata=False,
        )

        batch = next(iter(train_loader))

        assert "text" in batch
        assert "label" in batch
        assert "code" not in batch
        assert "temporal" not in batch


# =============================================================================
# Test: Metadata Generation
# =============================================================================


class TestMetadataGeneration:
    """Tests for metadata generation."""

    def test_generate_metadata(self, temp_artifacts: str) -> None:
        """Test metadata JSON generation."""
        metadata = generate_multimodal_metadata(
            feature_dir=temp_artifacts,
            splits_dir=temp_artifacts,
            output_path=Path(temp_artifacts) / "multimodal_dataset_metadata.json",
        )

        assert "created_at" in metadata
        assert "feature_sources" in metadata
        assert "shapes" in metadata
        assert "dimensions" in metadata
        assert "splits" in metadata
        assert "code_stats" in metadata

        assert metadata["shapes"]["text"] == [100, 384]
        assert metadata["splits"]["train"] == 60
        assert metadata["splits"]["val"] == 20
        assert metadata["splits"]["test"] == 20


# =============================================================================
# Test: Validation
# =============================================================================


class TestValidation:
    """Tests for validation functions."""

    def test_validate_multimodal_dataset(self, temp_artifacts: str) -> None:
        """Test dataset validation."""
        report = validate_multimodal_dataset(
            feature_dir=temp_artifacts,
            splits_dir=temp_artifacts,
        )

        assert "checks" in report
        assert "all_passed" in report
        assert report["all_passed"] is True

    def test_validation_missing_file(self) -> None:
        """Test validation with missing files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create empty directory
            report = validate_multimodal_dataset(
                feature_dir=tmpdir,
                splits_dir=tmpdir,
            )

            assert report["all_passed"] is False


# =============================================================================
# Test: Data Quality
# =============================================================================


class TestDataQuality:
    """Tests for data quality checks."""

    def test_no_nan_in_batch(self, temp_artifacts: str) -> None:
        """Test that batches have no NaN values in dense features."""
        train_loader, _, _ = get_multimodal_dataloaders(
            feature_dir=temp_artifacts,
            splits_dir=temp_artifacts,
            batch_size=32,
        )

        batch = next(iter(train_loader))

        assert not torch.isnan(batch["text"]).any()
        assert not torch.isnan(batch["temporal"]).any()
        assert not torch.isnan(batch["issue_type"]).any()

    def test_code_remains_sparse(self, temp_artifacts: str) -> None:
        """Test that code signals remain sparse after collation."""
        train_loader, _, _ = get_multimodal_dataloaders(
            feature_dir=temp_artifacts,
            splits_dir=temp_artifacts,
            batch_size=32,
            code_return_sparse=True,
        )

        batch = next(iter(train_loader))

        assert sparse.issparse(batch["code"])
        assert batch["code_sparse"] is True

    def test_labels_valid_range(self, temp_artifacts: str) -> None:
        """Test that labels are in valid range."""
        train_loader, _, _ = get_multimodal_dataloaders(
            feature_dir=temp_artifacts,
            splits_dir=temp_artifacts,
            batch_size=32,
        )

        batch = next(iter(train_loader))

        assert batch["label"].min() >= 0
        assert batch["label"].max() < 12

    def test_issue_type_onehot_valid(
        self,
        sample_features: dict[str, np.ndarray | sparse.csr_matrix],
    ) -> None:
        """Test issue type one-hot has exactly one 1 per row."""
        ds = FullMultimodalDataset(
            text_embeddings=sample_features["text"],
            code_signals=sample_features["code"],
            temporal_features=sample_features["temporal"],
            issue_type_onehot=sample_features["issue_type"],
            priority=sample_features["priority"],
            labels=sample_features["labels"],
        )

        batch = [ds[i] for i in range(10)]
        collated = multimodal_collate(batch)

        row_sums = collated["issue_type"].sum(dim=1)
        assert torch.allclose(row_sums, torch.ones(10))


# =============================================================================
# Test: Split Isolation
# =============================================================================


class TestSplitIsolation:
    """Tests for split isolation and index alignment."""

    def test_splits_cover_all_issues(
        self,
        sample_features: dict[str, np.ndarray | sparse.csr_matrix],
        sample_indices: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        """Test that splits cover all issues."""
        train_idx, val_idx, test_idx = sample_indices

        train_ds = FullMultimodalDataset(
            text_embeddings=sample_features["text"],
            code_signals=sample_features["code"],
            temporal_features=sample_features["temporal"],
            issue_type_onehot=sample_features["issue_type"],
            priority=sample_features["priority"],
            labels=sample_features["labels"],
            indices=train_idx,
            split_name="train",
        )

        val_ds = FullMultimodalDataset(
            text_embeddings=sample_features["text"],
            code_signals=sample_features["code"],
            temporal_features=sample_features["temporal"],
            issue_type_onehot=sample_features["issue_type"],
            priority=sample_features["priority"],
            labels=sample_features["labels"],
            indices=val_idx,
            split_name="val",
        )

        test_ds = FullMultimodalDataset(
            text_embeddings=sample_features["text"],
            code_signals=sample_features["code"],
            temporal_features=sample_features["temporal"],
            issue_type_onehot=sample_features["issue_type"],
            priority=sample_features["priority"],
            labels=sample_features["labels"],
            indices=test_idx,
            split_name="test",
        )

        total = len(train_ds) + len(val_ds) + len(test_ds)
        assert total == 100

    def test_no_overlapping_indices(
        self,
        sample_indices: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        """Test that split indices don't overlap."""
        train_idx, val_idx, test_idx = sample_indices

        train_set = set(train_idx)
        val_set = set(val_idx)
        test_set = set(test_idx)

        assert len(train_set & val_set) == 0
        assert len(train_set & test_set) == 0
        assert len(val_set & test_set) == 0
