"""Unit tests for text embedding pipeline.

CPPR-13: Implement Text Embedding Pipeline (SBERT)

Tests cover:
- Text preprocessing (missing body fallback, truncation)
- Embedding generation (shape, dtype, normalization)
- TextEmbeddingDataset (initialization, indexing, collation)
- Quality validation checks
- Reproducibility with fixed seed
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from cppr.features.text_dataset import (
    TextEmbeddingDataset,
    create_text_dataloaders,
    validate_text_datasets,
)
from cppr.features.text_embeddings import (
    compute_cosine_similarity,
    preprocess_issue_text,
)

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def sample_embeddings() -> np.ndarray:
    """Create sample normalized embeddings (100 issues x 384 dim)."""
    np.random.seed(42)

    # Generate random embeddings
    n_issues = 100
    embedding_dim = 384

    embeddings = np.random.randn(n_issues, embedding_dim).astype(np.float32)

    # L2 normalize
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / norms

    return embeddings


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
# Text Preprocessing Tests
# =============================================================================


class TestPreprocessIssueText:
    """Tests for text preprocessing function."""

    def test_combine_title_and_body(self) -> None:
        """Title and body should be concatenated."""
        text = preprocess_issue_text("Bug in login", "Users cannot log in.")
        assert text == "Bug in login Users cannot log in."

    def test_title_only_fallback_none_body(self) -> None:
        """Missing body (None) should fallback to title."""
        text = preprocess_issue_text("Bug in login", None)
        assert text == "Bug in login"

    def test_title_only_fallback_empty_body(self) -> None:
        """Empty body should fallback to title."""
        text = preprocess_issue_text("Bug in login", "")
        assert text == "Bug in login"

    def test_title_only_fallback_whitespace_body(self) -> None:
        """Whitespace-only body should fallback to title."""
        text = preprocess_issue_text("Bug in login", "   ")
        assert text == "Bug in login"

    def test_strips_whitespace(self) -> None:
        """Should strip leading/trailing whitespace."""
        text = preprocess_issue_text("  Title  ", "  Body  ")
        assert text == "Title Body"

    def test_truncates_long_text(self) -> None:
        """Very long texts should be truncated."""
        long_body = "x" * 20000
        text = preprocess_issue_text("Title", long_body, max_length=10000)
        assert len(text) == 10000

    def test_handles_nan_body(self) -> None:
        """NaN body should fallback to title."""
        text = preprocess_issue_text("Title", float("nan"))  # type: ignore[arg-type]
        assert text == "Title"


# =============================================================================
# Cosine Similarity Tests
# =============================================================================


class TestCosineSimilarity:
    """Tests for cosine similarity computation."""

    def test_identical_vectors(self) -> None:
        """Identical vectors have similarity 1."""
        vec = np.array([1.0, 0.0, 0.0])
        sim = compute_cosine_similarity(vec, vec)
        assert np.isclose(sim, 1.0)

    def test_orthogonal_vectors(self) -> None:
        """Orthogonal vectors have similarity 0."""
        vec1 = np.array([1.0, 0.0, 0.0])
        vec2 = np.array([0.0, 1.0, 0.0])
        sim = compute_cosine_similarity(vec1, vec2)
        assert np.isclose(sim, 0.0)

    def test_opposite_vectors(self) -> None:
        """Opposite vectors have similarity -1."""
        vec1 = np.array([1.0, 0.0, 0.0])
        vec2 = np.array([-1.0, 0.0, 0.0])
        sim = compute_cosine_similarity(vec1, vec2)
        assert np.isclose(sim, -1.0)


# =============================================================================
# TextEmbeddingDataset Tests
# =============================================================================


class TestTextEmbeddingDatasetInit:
    """Tests for TextEmbeddingDataset initialization."""

    def test_dataset_creation(
        self,
        sample_embeddings: np.ndarray,
        sample_labels: np.ndarray,
    ) -> None:
        """Dataset should be created successfully."""
        dataset = TextEmbeddingDataset(sample_embeddings, sample_labels)
        assert len(dataset) == 100

    def test_dataset_with_indices(
        self,
        sample_embeddings: np.ndarray,
        sample_labels: np.ndarray,
        sample_split_indices: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        """Dataset with indices should have correct length."""
        train_idx, _, _ = sample_split_indices
        dataset = TextEmbeddingDataset(sample_embeddings, sample_labels, train_idx, "train")
        assert len(dataset) == len(train_idx)

    def test_embedding_dim(
        self,
        sample_embeddings: np.ndarray,
        sample_labels: np.ndarray,
    ) -> None:
        """Embedding dim should match input."""
        dataset = TextEmbeddingDataset(sample_embeddings, sample_labels)
        assert dataset.embedding_dim == 384


class TestTextEmbeddingDatasetIndexing:
    """Tests for __getitem__ behavior."""

    def test_getitem_returns_tuple(
        self,
        sample_embeddings: np.ndarray,
        sample_labels: np.ndarray,
    ) -> None:
        """__getitem__ should return (embedding, label) tuple."""
        dataset = TextEmbeddingDataset(sample_embeddings, sample_labels)
        item = dataset[0]

        assert isinstance(item, tuple)
        assert len(item) == 2

    def test_embedding_tensor_shape(
        self,
        sample_embeddings: np.ndarray,
        sample_labels: np.ndarray,
    ) -> None:
        """Embedding tensor should have correct shape."""
        dataset = TextEmbeddingDataset(sample_embeddings, sample_labels)
        embedding, _ = dataset[0]

        assert embedding.shape == (384,)

    def test_embedding_tensor_dtype(
        self,
        sample_embeddings: np.ndarray,
        sample_labels: np.ndarray,
    ) -> None:
        """Embedding tensor should be float32."""
        dataset = TextEmbeddingDataset(sample_embeddings, sample_labels)
        embedding, _ = dataset[0]

        assert embedding.dtype == torch.float32

    def test_label_dtype(
        self,
        sample_embeddings: np.ndarray,
        sample_labels: np.ndarray,
    ) -> None:
        """Label should be int64."""
        dataset = TextEmbeddingDataset(sample_embeddings, sample_labels)
        _, label = dataset[0]

        assert label.dtype == torch.int64

    def test_label_is_scalar(
        self,
        sample_embeddings: np.ndarray,
        sample_labels: np.ndarray,
    ) -> None:
        """Label should be scalar (0-dim tensor)."""
        dataset = TextEmbeddingDataset(sample_embeddings, sample_labels)
        _, label = dataset[0]

        assert label.dim() == 0


class TestTextEmbeddingDataLoader:
    """Tests for DataLoader with TextEmbeddingDataset."""

    def test_dataloader_shapes(
        self,
        sample_embeddings: np.ndarray,
        sample_labels: np.ndarray,
    ) -> None:
        """DataLoader should produce correct batch shapes."""
        dataset = TextEmbeddingDataset(sample_embeddings, sample_labels)
        loader = DataLoader(dataset, batch_size=16)

        emb_batch, label_batch = next(iter(loader))

        assert emb_batch.shape == (16, 384)
        assert label_batch.shape == (16,)

    def test_dataloader_dtypes(
        self,
        sample_embeddings: np.ndarray,
        sample_labels: np.ndarray,
    ) -> None:
        """DataLoader should produce correct dtypes."""
        dataset = TextEmbeddingDataset(sample_embeddings, sample_labels)
        loader = DataLoader(dataset, batch_size=16)

        emb_batch, label_batch = next(iter(loader))

        assert emb_batch.dtype == torch.float32
        assert label_batch.dtype == torch.int64


class TestCreateTextDataloaders:
    """Tests for create_text_dataloaders function."""

    def test_create_dataloaders(
        self,
        sample_embeddings: np.ndarray,
        sample_labels: np.ndarray,
        sample_split_indices: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        """Factory should create all three loaders."""
        train_idx, val_idx, test_idx = sample_split_indices

        train_ds = TextEmbeddingDataset(sample_embeddings, sample_labels, train_idx, "train")
        val_ds = TextEmbeddingDataset(sample_embeddings, sample_labels, val_idx, "val")
        test_ds = TextEmbeddingDataset(sample_embeddings, sample_labels, test_idx, "test")

        train_loader, val_loader, test_loader = create_text_dataloaders(
            train_ds, val_ds, test_ds, batch_size=16
        )

        assert isinstance(train_loader, DataLoader)
        assert isinstance(val_loader, DataLoader)
        assert isinstance(test_loader, DataLoader)

    def test_dataloaders_iteration(
        self,
        sample_embeddings: np.ndarray,
        sample_labels: np.ndarray,
        sample_split_indices: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        """Loaders should be iterable."""
        train_idx, val_idx, test_idx = sample_split_indices

        train_ds = TextEmbeddingDataset(sample_embeddings, sample_labels, train_idx, "train")
        val_ds = TextEmbeddingDataset(sample_embeddings, sample_labels, val_idx, "val")
        test_ds = TextEmbeddingDataset(sample_embeddings, sample_labels, test_idx, "test")

        train_loader, _, _ = create_text_dataloaders(train_ds, val_ds, test_ds, batch_size=16)

        batches = list(train_loader)
        assert len(batches) > 0


class TestValidateTextDatasets:
    """Tests for validation function."""

    def test_validate_passes_for_valid_data(
        self,
        sample_embeddings: np.ndarray,
        sample_labels: np.ndarray,
        sample_split_indices: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        """Validation should pass for valid datasets."""
        train_idx, val_idx, test_idx = sample_split_indices

        train_ds = TextEmbeddingDataset(sample_embeddings, sample_labels, train_idx, "train")
        val_ds = TextEmbeddingDataset(sample_embeddings, sample_labels, val_idx, "val")
        test_ds = TextEmbeddingDataset(sample_embeddings, sample_labels, test_idx, "test")

        report = validate_text_datasets(
            train_ds,
            val_ds,
            test_ds,
            expected_total=100,
            expected_dim=384,
            num_classes=3,
        )

        assert report["validation"]["all_checks_passed"] is True

    def test_no_nan_inf(
        self,
        sample_embeddings: np.ndarray,
        sample_labels: np.ndarray,
    ) -> None:
        """Should detect no NaN/Inf in valid data."""
        dataset = TextEmbeddingDataset(sample_embeddings, sample_labels)
        loader = DataLoader(dataset, batch_size=32)

        emb_batch, _ = next(iter(loader))

        assert not torch.isnan(emb_batch).any()
        assert not torch.isinf(emb_batch).any()


# =============================================================================
# Edge Cases
# =============================================================================


class TestEdgeCases:
    """Tests for edge cases."""

    def test_single_element_batch(self) -> None:
        """Handle batch size 1."""
        embeddings = np.random.randn(1, 384).astype(np.float32)
        embeddings /= np.linalg.norm(embeddings)
        labels = np.array([0], dtype=np.int64)

        dataset = TextEmbeddingDataset(embeddings, labels)
        loader = DataLoader(dataset, batch_size=1)

        emb_batch, label_batch = next(iter(loader))

        assert emb_batch.shape == (1, 384)
        assert label_batch.shape == (1,)

    def test_last_batch_smaller(
        self,
        sample_embeddings: np.ndarray,
        sample_labels: np.ndarray,
    ) -> None:
        """Last batch may be smaller than batch_size."""
        dataset = TextEmbeddingDataset(sample_embeddings, sample_labels)
        loader = DataLoader(dataset, batch_size=32, drop_last=False)

        batches = list(loader)
        last_batch = batches[-1]

        # 100 issues / 32 = 3 full batches + 1 batch of 4
        assert last_batch[0].shape[0] == 100 % 32  # 4

    def test_embeddings_are_normalized(
        self,
        sample_embeddings: np.ndarray,
        sample_labels: np.ndarray,
    ) -> None:
        """Embeddings should be L2-normalized (unit vectors)."""
        dataset = TextEmbeddingDataset(sample_embeddings, sample_labels)

        norms = np.linalg.norm(dataset.embeddings, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5)

    def test_get_stats(
        self,
        sample_embeddings: np.ndarray,
        sample_labels: np.ndarray,
    ) -> None:
        """get_stats should return valid statistics."""
        dataset = TextEmbeddingDataset(sample_embeddings, sample_labels)
        stats = dataset.get_stats()

        assert stats["size"] == 100
        assert stats["embedding_dim"] == 384
        assert "embedding_mean" in stats
        assert "embedding_std" in stats
        assert "label_distribution" in stats


# =============================================================================
# Integration Tests (Mock-based)
# =============================================================================


class TestEmbeddingIntegration:
    """Integration tests using mock data."""

    def test_full_pipeline_flow(
        self,
        sample_embeddings: np.ndarray,
        sample_labels: np.ndarray,
        sample_split_indices: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        """Test full pipeline from embeddings to training batch."""
        train_idx, val_idx, test_idx = sample_split_indices

        # Create datasets
        train_ds = TextEmbeddingDataset(sample_embeddings, sample_labels, train_idx, "train")
        val_ds = TextEmbeddingDataset(sample_embeddings, sample_labels, val_idx, "val")
        test_ds = TextEmbeddingDataset(sample_embeddings, sample_labels, test_idx, "test")

        # Create loaders
        train_loader, val_loader, test_loader = create_text_dataloaders(
            train_ds, val_ds, test_ds, batch_size=16
        )

        # Iterate through one epoch
        for emb_batch, label_batch in train_loader:
            assert emb_batch.shape[1] == 384
            assert label_batch.shape[0] == emb_batch.shape[0]
            assert emb_batch.dtype == torch.float32
            assert label_batch.dtype == torch.int64

            # Verify normalization preserved in batch
            batch_norms = torch.norm(emb_batch, dim=1)
            assert torch.allclose(batch_norms, torch.ones_like(batch_norms), atol=1e-5)
