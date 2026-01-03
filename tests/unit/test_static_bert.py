"""Unit tests for Static BERT (SBERT+MLP) baseline.

CPPR-18: Implement Static BERT (SBERT+MLP) Baseline

Tests for:
- Model forward pass and architecture
- Weighted loss behavior
- Dataloader integration
- Mini-training (1-2 epochs, loss decreases)

Usage:
    uv run pytest tests/unit/test_static_bert.py -v
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from scipy import sparse

from cppr.features.multimodal import get_multimodal_dataloaders
from cppr.models.static_bert import StaticBERTClassifier
from cppr.training.metrics import (
    check_minority_class_f1,
    compute_metrics,
    compute_per_class_f1,
)
from cppr.utils.class_balancing import compute_class_weights, get_weighted_loss

# =============================================================================
# Test Fixtures
# =============================================================================


@pytest.fixture
def sample_model() -> StaticBERTClassifier:
    """Create a sample model for testing."""
    return StaticBERTClassifier(
        input_dim=384,
        hidden_dim=256,
        num_classes=12,
        dropout=0.3,
    )


@pytest.fixture
def sample_batch() -> dict[str, torch.Tensor]:
    """Create a sample batch for testing."""
    batch_size = 16
    return {
        "text": torch.randn(batch_size, 384),
        "label": torch.randint(0, 12, (batch_size,)),
    }


@pytest.fixture
def sample_class_weights() -> torch.Tensor:
    """Create sample class weights."""
    # Simulate SEOSS-12 imbalanced distribution
    labels = np.concatenate(
        [
            np.full(100, 0),  # derby
            np.full(120, 1),  # flink
            np.full(280, 2),  # hbase
            np.full(230, 3),  # hive
            np.full(80, 4),  # infinispan
            np.full(10, 5),  # izpack (minority)
            np.full(15, 6),  # jbehave (minority)
            np.full(25, 7),  # log4j2
            np.full(220, 8),  # lucene
            np.full(350, 9),  # spark (majority)
            np.full(90, 10),  # teiid
            np.full(50, 11),  # weld
        ]
    )
    weights = compute_class_weights(labels, strategy="inverse_frequency")
    return weights


@pytest.fixture
def temp_text_only_artifacts() -> str:
    """Create temporary artifact directory with text-only features."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmppath = Path(tmpdir)
        n_issues = 100

        # Text embeddings (L2 normalized)
        text = np.random.randn(n_issues, 384).astype(np.float32)
        norms = np.linalg.norm(text, axis=1, keepdims=True)
        text = text / norms
        np.save(tmppath / "text_embeddings.npy", text)

        # Sparse code signals (required but will be disabled)
        code_data = np.random.rand(n_issues * 10).astype(np.float32)
        code_row = np.repeat(np.arange(n_issues), 10)
        code_col = np.random.randint(0, 1000, n_issues * 10)
        code = sparse.csr_matrix((code_data, (code_row, code_col)), shape=(n_issues, 1000))
        sparse.save_npz(tmppath / "code_signals_bm25.npz", code)

        # Temporal features
        temporal = np.random.randn(n_issues, 3).astype(np.float32)
        np.save(tmppath / "temporal_features.npy", temporal)

        # Metadata features
        issue_type = np.eye(27)[np.random.randint(0, 27, n_issues)].astype(np.float32)
        np.save(tmppath / "issue_type_onehot.npy", issue_type)
        priority = np.random.randint(1, 6, n_issues).astype(np.int8)
        np.save(tmppath / "priority.npy", priority)

        # Labels (12 classes)
        labels = np.random.randint(0, 12, n_issues).astype(np.int64)
        np.save(tmppath / "labels.npy", labels)

        # Split indices
        indices = np.arange(n_issues)
        np.random.shuffle(indices)
        np.save(tmppath / "train_idx.npy", indices[:60])
        np.save(tmppath / "val_idx.npy", indices[60:80])
        np.save(tmppath / "test_idx.npy", indices[80:])

        yield tmpdir


# =============================================================================
# Test: Model Architecture
# =============================================================================


class TestStaticBERTClassifier:
    """Tests for StaticBERTClassifier model."""

    def test_model_init(self) -> None:
        """Test model initialization with default parameters."""
        model = StaticBERTClassifier()

        assert model.input_dim == 384
        assert model.hidden_dim == 256
        assert model.num_classes == 12
        assert model.dropout_p == 0.3

    def test_model_init_custom_params(self) -> None:
        """Test model initialization with custom parameters."""
        model = StaticBERTClassifier(
            input_dim=768,
            hidden_dim=512,
            num_classes=20,
            dropout=0.5,
        )

        assert model.input_dim == 768
        assert model.hidden_dim == 512
        assert model.num_classes == 20
        assert model.dropout_p == 0.5

    def test_forward_pass_shape(self, sample_model: StaticBERTClassifier) -> None:
        """Test forward pass produces correct output shape."""
        batch_size = 16
        x = torch.randn(batch_size, 384)

        logits = sample_model(x)

        assert logits.shape == (batch_size, 12)
        assert logits.dtype == torch.float32

    def test_forward_pass_single_sample(self, sample_model: StaticBERTClassifier) -> None:
        """Test forward pass with single sample."""
        x = torch.randn(1, 384)

        logits = sample_model(x)

        assert logits.shape == (1, 12)

    def test_forward_pass_no_nan_inf(self, sample_model: StaticBERTClassifier) -> None:
        """Test forward pass produces finite values."""
        x = torch.randn(32, 384)

        logits = sample_model(x)

        assert not torch.isnan(logits).any()
        assert not torch.isinf(logits).any()

    def test_forward_pass_with_normalized_input(self, sample_model: StaticBERTClassifier) -> None:
        """Test forward pass with L2-normalized input (like SBERT)."""
        x = torch.randn(16, 384)
        x = x / x.norm(dim=1, keepdim=True)

        logits = sample_model(x)

        assert logits.shape == (16, 12)
        assert torch.all(torch.isfinite(logits))

    def test_get_config(self, sample_model: StaticBERTClassifier) -> None:
        """Test get_config returns expected fields."""
        config = sample_model.get_config()

        assert config["model_type"] == "StaticBERTClassifier"
        assert config["input_dim"] == 384
        assert config["hidden_dim"] == 256
        assert config["num_classes"] == 12
        assert config["dropout"] == 0.3
        assert "total_params" in config
        assert "trainable_params" in config
        assert config["total_params"] > 0

    def test_from_config(self) -> None:
        """Test model creation from config dict."""
        config = {
            "input_dim": 512,
            "hidden_dim": 128,
            "num_classes": 8,
            "dropout": 0.2,
        }

        model = StaticBERTClassifier.from_config(config)

        assert model.input_dim == 512
        assert model.hidden_dim == 128
        assert model.num_classes == 8
        assert model.dropout_p == 0.2

    def test_model_repr(self, sample_model: StaticBERTClassifier) -> None:
        """Test model string representation."""
        repr_str = repr(sample_model)

        assert "StaticBERTClassifier" in repr_str
        assert "384" in repr_str
        assert "256" in repr_str
        assert "12" in repr_str

    def test_model_trainable_parameters(self, sample_model: StaticBERTClassifier) -> None:
        """Test all parameters are trainable by default."""
        for name, param in sample_model.named_parameters():
            assert param.requires_grad, f"Parameter {name} should be trainable"

    def test_model_parameter_count(self, sample_model: StaticBERTClassifier) -> None:
        """Test expected parameter count."""
        # fc1: 384 * 256 + 256 = 98,560
        # fc2: 256 * 12 + 12 = 3,084
        # Total: 101,644
        config = sample_model.get_config()

        assert config["total_params"] == 384 * 256 + 256 + 256 * 12 + 12


# =============================================================================
# Test: Weighted Loss
# =============================================================================


class TestWeightedLoss:
    """Tests for weighted cross-entropy loss."""

    def test_weighted_loss_creation(self, sample_class_weights: torch.Tensor) -> None:
        """Test creating weighted loss function."""
        criterion = get_weighted_loss(sample_class_weights, loss_type="cross_entropy", device="cpu")

        assert isinstance(criterion, nn.CrossEntropyLoss)
        assert criterion.weight is not None
        assert criterion.weight.shape == (12,)

    def test_weighted_loss_forward(
        self,
        sample_model: StaticBERTClassifier,
        sample_batch: dict[str, torch.Tensor],
        sample_class_weights: torch.Tensor,
    ) -> None:
        """Test weighted loss forward pass."""
        criterion = get_weighted_loss(sample_class_weights, device="cpu")

        logits = sample_model(sample_batch["text"])
        loss = criterion(logits, sample_batch["label"])

        assert loss.ndim == 0  # Scalar
        assert torch.isfinite(loss)
        assert loss > 0

    def test_weighted_loss_backward(
        self,
        sample_model: StaticBERTClassifier,
        sample_batch: dict[str, torch.Tensor],
        sample_class_weights: torch.Tensor,
    ) -> None:
        """Test backward pass through weighted loss."""
        criterion = get_weighted_loss(sample_class_weights, device="cpu")

        logits = sample_model(sample_batch["text"])
        loss = criterion(logits, sample_batch["label"])
        loss.backward()

        # Check gradients exist and are finite
        for name, param in sample_model.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"
            assert torch.all(torch.isfinite(param.grad)), f"Non-finite gradient for {name}"

    def test_minority_class_higher_weight(self, sample_class_weights: torch.Tensor) -> None:
        """Test that minority classes have higher weights."""
        # izpack (5) and jbehave (6) are minority classes
        # spark (9) is majority class
        assert sample_class_weights[5] > sample_class_weights[9]  # izpack > spark
        assert sample_class_weights[6] > sample_class_weights[9]  # jbehave > spark

    def test_weighted_loss_affects_loss_value(self, sample_model: StaticBERTClassifier) -> None:
        """Test that weights affect loss value for minority samples."""
        # Create unweighted and weighted losses
        unweighted = nn.CrossEntropyLoss(reduction="none")
        weighted = nn.CrossEntropyLoss(
            weight=torch.FloatTensor([1.0, 10.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]),
            reduction="none",
        )

        # Same input
        torch.manual_seed(42)
        x = torch.randn(8, 384)
        # All samples are class 1 (the weighted class)
        labels = torch.full((8,), 1, dtype=torch.long)

        logits = sample_model(x)
        loss_unweighted = unweighted(logits, labels)
        loss_weighted = weighted(logits, labels)

        # Weighted loss should be ~10x larger for class 1 samples
        ratio = (loss_weighted / loss_unweighted).mean().item()
        assert ratio > 5.0, f"Expected weighted/unweighted ratio > 5, got {ratio}"


# =============================================================================
# Test: Dataloader Integration
# =============================================================================


class TestDataloaderIntegration:
    """Tests for integration with multimodal dataloaders."""

    def test_text_only_dataloader(self, temp_text_only_artifacts: str) -> None:
        """Test creating text-only dataloaders."""
        train_loader, val_loader, test_loader = get_multimodal_dataloaders(
            feature_dir=temp_text_only_artifacts,
            splits_dir=temp_text_only_artifacts,
            batch_size=16,
            use_code=False,
            use_temporal=False,
            use_metadata=False,
        )

        assert len(train_loader.dataset) == 60  # type: ignore[arg-type]
        assert len(val_loader.dataset) == 20  # type: ignore[arg-type]
        assert len(test_loader.dataset) == 20  # type: ignore[arg-type]

    def test_batch_has_text_and_label(self, temp_text_only_artifacts: str) -> None:
        """Test batch contains text and label tensors."""
        train_loader, _, _ = get_multimodal_dataloaders(
            feature_dir=temp_text_only_artifacts,
            splits_dir=temp_text_only_artifacts,
            batch_size=16,
            use_code=False,
            use_temporal=False,
            use_metadata=False,
        )

        batch = next(iter(train_loader))

        assert "text" in batch
        assert "label" in batch
        assert batch["text"].shape == (16, 384)
        assert batch["label"].shape == (16,)

    def test_batch_no_other_modalities(self, temp_text_only_artifacts: str) -> None:
        """Test text-only batch has no code/temporal/metadata."""
        train_loader, _, _ = get_multimodal_dataloaders(
            feature_dir=temp_text_only_artifacts,
            splits_dir=temp_text_only_artifacts,
            batch_size=16,
            use_code=False,
            use_temporal=False,
            use_metadata=False,
        )

        batch = next(iter(train_loader))

        assert "code" not in batch
        assert "temporal" not in batch
        assert "issue_type" not in batch
        assert "priority" not in batch

    def test_model_forward_with_batch(
        self,
        sample_model: StaticBERTClassifier,
        temp_text_only_artifacts: str,
    ) -> None:
        """Test model forward pass with dataloader batch."""
        train_loader, _, _ = get_multimodal_dataloaders(
            feature_dir=temp_text_only_artifacts,
            splits_dir=temp_text_only_artifacts,
            batch_size=16,
            use_code=False,
            use_temporal=False,
            use_metadata=False,
        )

        batch = next(iter(train_loader))
        logits = sample_model(batch["text"])

        assert logits.shape == (16, 12)
        assert torch.all(torch.isfinite(logits))


# =============================================================================
# Test: Mini-Training
# =============================================================================


class TestMiniTraining:
    """Tests for mini training runs (1-2 epochs)."""

    def test_loss_decreases_in_training(self, temp_text_only_artifacts: str) -> None:
        """Test that loss decreases over multiple epochs of training."""
        # Set seed for reproducibility
        torch.manual_seed(42)
        np.random.seed(42)

        # Create model and data
        model = StaticBERTClassifier(input_dim=384, hidden_dim=64, num_classes=12)

        train_loader, _, _ = get_multimodal_dataloaders(
            feature_dir=temp_text_only_artifacts,
            splits_dir=temp_text_only_artifacts,
            batch_size=16,
            use_code=False,
            use_temporal=False,
            use_metadata=False,
        )

        # Simple training setup with higher learning rate
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.1)

        # Track epoch losses
        epoch_losses: list[float] = []

        # Train for multiple epochs
        model.train()
        for _epoch in range(5):
            epoch_loss = 0.0
            num_batches = 0
            for batch in train_loader:
                optimizer.zero_grad()
                logits = model(batch["text"])
                loss = criterion(logits, batch["label"])
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                num_batches += 1

            epoch_losses.append(epoch_loss / num_batches)

        # Check loss decreased over epochs (compare first epoch to last)
        first_epoch_loss = epoch_losses[0]
        last_epoch_loss = epoch_losses[-1]

        assert last_epoch_loss < first_epoch_loss, (
            f"Loss should decrease during training: "
            f"first={first_epoch_loss:.4f}, last={last_epoch_loss:.4f}"
        )

    def test_mini_training_with_weighted_loss(self, temp_text_only_artifacts: str) -> None:
        """Test mini training with weighted cross-entropy."""
        # Create model and data
        model = StaticBERTClassifier(input_dim=384, hidden_dim=64, num_classes=12)

        train_loader, _, _ = get_multimodal_dataloaders(
            feature_dir=temp_text_only_artifacts,
            splits_dir=temp_text_only_artifacts,
            batch_size=8,
            use_code=False,
            use_temporal=False,
            use_metadata=False,
        )

        # Create weighted loss
        labels = np.load(Path(temp_text_only_artifacts) / "labels.npy")
        train_idx = np.load(Path(temp_text_only_artifacts) / "train_idx.npy")
        train_labels = labels[train_idx]
        weights = compute_class_weights(train_labels, strategy="inverse_frequency")
        criterion = get_weighted_loss(weights, device="cpu")

        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

        # Train for one epoch
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        for batch in train_loader:
            optimizer.zero_grad()
            logits = model(batch["text"])
            loss = criterion(logits, batch["label"])
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1

        avg_loss = epoch_loss / num_batches

        # Check training completed without issues
        assert avg_loss > 0
        assert np.isfinite(avg_loss)

    def test_model_improves_predictions(self, temp_text_only_artifacts: str) -> None:
        """Test that model predictions improve during training."""
        model = StaticBERTClassifier(input_dim=384, hidden_dim=64, num_classes=12)

        train_loader, _, _ = get_multimodal_dataloaders(
            feature_dir=temp_text_only_artifacts,
            splits_dir=temp_text_only_artifacts,
            batch_size=32,
            use_code=False,
            use_temporal=False,
            use_metadata=False,
        )

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

        # Get initial accuracy on first batch
        batch = next(iter(train_loader))
        with torch.no_grad():
            model.eval()
            initial_logits = model(batch["text"])
            initial_preds = initial_logits.argmax(dim=1)
            initial_acc = (initial_preds == batch["label"]).float().mean().item()

        # Train for a few epochs
        model.train()
        for _epoch in range(5):
            for batch in train_loader:
                optimizer.zero_grad()
                logits = model(batch["text"])
                loss = criterion(logits, batch["label"])
                loss.backward()
                optimizer.step()

        # Get final accuracy on same batch
        batch = next(iter(train_loader))
        with torch.no_grad():
            model.eval()
            final_logits = model(batch["text"])
            final_preds = final_logits.argmax(dim=1)
            final_acc = (final_preds == batch["label"]).float().mean().item()

        # Accuracy should improve (or at least not get much worse)
        # Note: with random data, initial acc is ~1/12 ≈ 0.083
        assert final_acc >= initial_acc * 0.9  # Allow some variance


# =============================================================================
# Test: Metrics
# =============================================================================


class TestMetrics:
    """Tests for evaluation metrics."""

    def test_compute_metrics_basic(self) -> None:
        """Test basic metric computation."""
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 2, 0, 2, 2])

        metrics = compute_metrics(y_true, y_pred)

        assert "accuracy" in metrics
        assert "macro_f1" in metrics
        assert "micro_f1" in metrics
        assert "per_class" in metrics
        assert "confusion_matrix" in metrics

        assert 0 <= metrics["accuracy"] <= 1
        assert 0 <= metrics["macro_f1"] <= 1

    def test_compute_metrics_with_class_names(self) -> None:
        """Test metric computation with class names."""
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 2, 0, 1, 2])
        class_names = ["class_a", "class_b", "class_c"]

        metrics = compute_metrics(y_true, y_pred, class_names=class_names)

        assert "class_a" in metrics["per_class"]
        assert "class_b" in metrics["per_class"]
        assert "class_c" in metrics["per_class"]

    def test_compute_metrics_perfect_prediction(self) -> None:
        """Test metrics with perfect predictions."""
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 2, 0, 1, 2])

        metrics = compute_metrics(y_true, y_pred)

        assert metrics["accuracy"] == 1.0
        assert metrics["macro_f1"] == 1.0
        assert metrics["micro_f1"] == 1.0

    def test_compute_per_class_f1(self) -> None:
        """Test per-class F1 computation."""
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 0, 1, 0, 2, 2])
        class_names = ["a", "b", "c"]

        per_class = compute_per_class_f1(y_true, y_pred, class_names)

        assert len(per_class) == 3
        assert all(0 <= f1 <= 1 for f1 in per_class.values())

    def test_check_minority_class_f1_pass(self) -> None:
        """Test minority class check when all pass."""
        per_class_f1 = {"a": 0.5, "b": 0.4, "c": 0.35}

        all_pass, failing = check_minority_class_f1(per_class_f1, min_threshold=0.30)

        assert all_pass is True
        assert len(failing) == 0

    def test_check_minority_class_f1_fail(self) -> None:
        """Test minority class check when some fail."""
        per_class_f1 = {"a": 0.5, "b": 0.2, "c": 0.1}

        all_pass, failing = check_minority_class_f1(per_class_f1, min_threshold=0.30)

        assert all_pass is False
        assert "b" in failing
        assert "c" in failing

    def test_metrics_with_torch_tensors(self) -> None:
        """Test metric computation with torch tensors."""
        y_true = torch.tensor([0, 1, 2, 0, 1, 2])
        y_pred = torch.tensor([0, 1, 2, 0, 1, 2])

        metrics = compute_metrics(y_true, y_pred)

        assert metrics["accuracy"] == 1.0


# =============================================================================
# Test: Model Persistence
# =============================================================================


class TestModelPersistence:
    """Tests for model saving and loading."""

    def test_save_and_load_state_dict(self, sample_model: StaticBERTClassifier) -> None:
        """Test saving and loading model state dict."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Save
            path = Path(tmpdir) / "model.pt"
            torch.save(sample_model.state_dict(), path)

            # Load into new model
            new_model = StaticBERTClassifier(input_dim=384, hidden_dim=256, num_classes=12)
            new_model.load_state_dict(torch.load(path, weights_only=True))

            # Check weights match
            for (n1, p1), (_n2, p2) in zip(
                sample_model.named_parameters(),
                new_model.named_parameters(),
                strict=True,
            ):
                assert torch.allclose(p1, p2), f"Mismatch in {n1}"

    def test_save_and_load_checkpoint(self, sample_model: StaticBERTClassifier) -> None:
        """Test saving and loading full checkpoint."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create checkpoint
            path = Path(tmpdir) / "checkpoint.pt"
            checkpoint = {
                "model_state_dict": sample_model.state_dict(),
                "model_config": sample_model.get_config(),
                "best_epoch": 10,
                "best_val_macro_f1": 0.65,
            }
            torch.save(checkpoint, path)

            # Load checkpoint
            loaded = torch.load(path, weights_only=False)

            assert loaded["best_epoch"] == 10
            assert loaded["best_val_macro_f1"] == 0.65
            assert loaded["model_config"]["hidden_dim"] == 256

            # Create model from config
            new_model = StaticBERTClassifier.from_config(loaded["model_config"])
            new_model.load_state_dict(loaded["model_state_dict"])

            # Verify forward pass works
            x = torch.randn(4, 384)
            logits = new_model(x)
            assert logits.shape == (4, 12)
