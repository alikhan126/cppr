"""Tests for BaseTrainer and continual metrics.

CPPR-22: Unified Training Infrastructure

Tests cover:
- BWT/FWT computation accuracy
- TemporalAccuracyMatrix functionality
- BaseTrainer initialization and basic operations
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from cppr.training.base_trainer import (
    BaseTrainer,
    TrainingConfig,
    default_update_fn,
)
from cppr.training.continual_metrics import (
    TemporalAccuracyMatrix,
    compute_average_accuracy,
    compute_average_forgetting,
    compute_backward_transfer,
    compute_forgetting_rate,
    compute_forward_transfer,
)

# =============================================================================
# BWT/FWT Computation Tests
# =============================================================================


class TestBackwardTransfer:
    """Test Backward Transfer (BWT) computation."""

    def test_bwt_no_forgetting(self):
        """BWT = 0 when there's no forgetting."""
        # All accuracies remain the same
        accuracy_matrix = {
            (2001, 2001): 0.75,
            (2002, 2001): 0.75,  # No change
            (2002, 2002): 0.70,
        }

        bwt = compute_backward_transfer(accuracy_matrix, current_year=2002, first_year=2001)
        assert bwt == pytest.approx(0.0, abs=1e-6)

    def test_bwt_catastrophic_forgetting(self):
        """BWT < 0 when there's catastrophic forgetting."""
        accuracy_matrix = {
            (2001, 2001): 0.75,
            (2002, 2001): 0.50,  # Dropped by 0.25
            (2002, 2002): 0.70,
        }

        bwt = compute_backward_transfer(accuracy_matrix, current_year=2002, first_year=2001)
        assert bwt == pytest.approx(-0.25, abs=1e-6)

    def test_bwt_positive_transfer(self):
        """BWT > 0 when there's positive backward transfer."""
        accuracy_matrix = {
            (2001, 2001): 0.60,
            (2002, 2001): 0.75,  # Improved by 0.15
            (2002, 2002): 0.70,
        }

        bwt = compute_backward_transfer(accuracy_matrix, current_year=2002, first_year=2001)
        assert bwt == pytest.approx(0.15, abs=1e-6)

    def test_bwt_multi_year(self):
        """BWT averaged across multiple previous years."""
        accuracy_matrix = {
            (2001, 2001): 0.75,
            (2002, 2001): 0.60,  # -0.15
            (2002, 2002): 0.72,
            (2003, 2001): 0.45,  # -0.30
            (2003, 2002): 0.55,  # -0.17
            (2003, 2003): 0.70,
        }

        # BWT at 2003 = average of (0.45-0.75) and (0.55-0.72) = (-0.30 + -0.17) / 2
        bwt = compute_backward_transfer(accuracy_matrix, current_year=2003, first_year=2001)
        expected = (-0.30 + -0.17) / 2
        assert bwt == pytest.approx(expected, abs=1e-6)

    def test_bwt_first_year(self):
        """BWT = 0 for first year (no previous tasks)."""
        accuracy_matrix = {
            (2001, 2001): 0.75,
        }

        bwt = compute_backward_transfer(accuracy_matrix, current_year=2001, first_year=2001)
        assert bwt == 0.0

    def test_bwt_missing_data(self):
        """BWT handles missing accuracy entries gracefully."""
        accuracy_matrix = {
            (2001, 2001): 0.75,
            # Missing (2002, 2001)
            (2002, 2002): 0.70,
        }

        bwt = compute_backward_transfer(accuracy_matrix, current_year=2002, first_year=2001)
        assert bwt == 0.0  # No valid pairs


class TestForwardTransfer:
    """Test Forward Transfer (FWT) computation."""

    def test_fwt_positive(self):
        """FWT > 0 when performance on future tasks exceeds random."""
        accuracy_matrix = {
            (2001, 2002): 0.30,  # Performance on 2002 after training on 2001
            (2001, 2003): 0.25,
        }

        # Random baseline = 1/12 ≈ 0.0833
        fwt = compute_forward_transfer(
            accuracy_matrix, current_year=2001, last_year=2003, random_baseline=1 / 12
        )
        # FWT = ((0.30 - 0.0833) + (0.25 - 0.0833)) / 2
        expected = ((0.30 - 1 / 12) + (0.25 - 1 / 12)) / 2
        assert fwt == pytest.approx(expected, abs=1e-4)

    def test_fwt_last_year(self):
        """FWT = 0 for last year (no future tasks)."""
        accuracy_matrix = {
            (2003, 2003): 0.70,
        }

        fwt = compute_forward_transfer(accuracy_matrix, current_year=2003, last_year=2003)
        assert fwt == 0.0


class TestForgettingRate:
    """Test forgetting rate computation."""

    def test_forgetting_rate_complete(self):
        """Forgetting rate measures drop from peak."""
        accuracy_matrix = {
            (2001, 2001): 0.80,  # Peak
            (2002, 2001): 0.60,  # Current
        }

        forgetting = compute_forgetting_rate(accuracy_matrix, test_year=2001, current_year=2002)
        # (0.80 - 0.60) / 0.80 = 0.25
        assert forgetting == pytest.approx(0.25, abs=1e-6)

    def test_forgetting_rate_zero(self):
        """Forgetting rate = 0 when at or above peak."""
        accuracy_matrix = {
            (2001, 2001): 0.70,
            (2002, 2001): 0.75,  # Above peak
        }

        forgetting = compute_forgetting_rate(accuracy_matrix, test_year=2001, current_year=2002)
        assert forgetting == 0.0  # Clamped to 0

    def test_average_forgetting(self):
        """Average forgetting across multiple years."""
        accuracy_matrix = {
            (2001, 2001): 0.80,
            (2002, 2001): 0.60,  # 25% forgetting
            (2002, 2002): 0.75,
            (2003, 2001): 0.40,  # 50% forgetting
            (2003, 2002): 0.60,  # 20% forgetting
            (2003, 2003): 0.70,
        }

        avg_forgetting = compute_average_forgetting(
            accuracy_matrix, current_year=2003, first_year=2001
        )
        # (0.50 + 0.20) / 2 = 0.35
        assert avg_forgetting == pytest.approx(0.35, abs=1e-6)


class TestAverageAccuracy:
    """Test average accuracy computation."""

    def test_average_accuracy(self):
        """Average accuracy across all tasks at current year."""
        accuracy_matrix = {
            (2003, 2001): 0.50,
            (2003, 2002): 0.60,
            (2003, 2003): 0.70,
        }

        avg_acc = compute_average_accuracy(accuracy_matrix, current_year=2003, first_year=2001)
        assert avg_acc == pytest.approx((0.50 + 0.60 + 0.70) / 3, abs=1e-6)


# =============================================================================
# TemporalAccuracyMatrix Tests
# =============================================================================


class TestTemporalAccuracyMatrix:
    """Test TemporalAccuracyMatrix class."""

    def test_record_and_retrieve(self):
        """Test recording and retrieving accuracy values."""
        matrix = TemporalAccuracyMatrix(first_year=2001, last_year=2003)

        matrix.record(2001, 2001, 0.75)
        matrix.record(2002, 2001, 0.60)
        matrix.record(2002, 2002, 0.72)

        assert matrix.accuracy[(2001, 2001)] == 0.75
        assert matrix.accuracy[(2002, 2001)] == 0.60
        assert matrix.accuracy[(2002, 2002)] == 0.72

    def test_update_step(self):
        """Test update_step computes and stores metrics."""
        matrix = TemporalAccuracyMatrix(first_year=2001, last_year=2003)

        matrix.record(2001, 2001, 0.75)
        matrix.record(2002, 2001, 0.60)
        matrix.record(2002, 2002, 0.72)

        metrics = matrix.update_step(2002)

        assert "bwt" in metrics
        assert "forgetting" in metrics
        assert "avg_accuracy" in metrics
        assert metrics["bwt"] == pytest.approx(-0.15, abs=1e-6)
        assert len(matrix.bwt_history) == 1

    def test_get_summary(self):
        """Test summary generation."""
        matrix = TemporalAccuracyMatrix(first_year=2001, last_year=2003)

        matrix.record(2001, 2001, 0.75)
        matrix.record(2002, 2001, 0.60)
        matrix.record(2002, 2002, 0.72)
        matrix.update_step(2002)

        summary = matrix.get_summary()

        assert summary["n_measurements"] == 3
        assert summary["final_bwt"] == pytest.approx(-0.15, abs=1e-6)

    def test_serialization(self, tmp_path):
        """Test save and load round-trip."""
        matrix = TemporalAccuracyMatrix(first_year=2001, last_year=2003)

        matrix.record(2001, 2001, 0.75)
        matrix.record(2002, 2001, 0.60)
        matrix.update_step(2002)

        path = tmp_path / "matrix.json"
        matrix.save(path)

        loaded = TemporalAccuracyMatrix.load(path)

        assert loaded.accuracy == matrix.accuracy
        assert loaded.bwt_history == matrix.bwt_history
        assert loaded.first_year == matrix.first_year

    def test_get_accuracy_trajectory(self):
        """Test accuracy trajectory for a test year."""
        matrix = TemporalAccuracyMatrix(first_year=2001, last_year=2003)

        matrix.record(2001, 2001, 0.75)
        matrix.record(2002, 2001, 0.60)
        matrix.record(2003, 2001, 0.45)

        trajectory = matrix.get_accuracy_trajectory(2001)

        assert len(trajectory) == 3
        assert trajectory[0] == (2001, 0.75)
        assert trajectory[1] == (2002, 0.60)
        assert trajectory[2] == (2003, 0.45)


# =============================================================================
# BaseTrainer Tests
# =============================================================================


class SimpleModel(nn.Module):
    """Simple model for testing."""

    def __init__(self, input_dim: int = 384, num_classes: int = 12):
        super().__init__()
        self.linear = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        return self.linear(x)


class TestBaseTrainer:
    """Test BaseTrainer class."""

    def test_initialization(self):
        """Test trainer initialization."""
        model = SimpleModel()
        optimizer = torch.optim.Adam(model.parameters())
        criterion = nn.CrossEntropyLoss()

        trainer = BaseTrainer(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            device="cpu",
        )

        assert trainer.model is model
        assert trainer.optimizer is optimizer
        assert trainer.criterion is criterion
        assert trainer.device == torch.device("cpu")

    def test_model_moved_to_device(self):
        """Test model is moved to specified device."""
        model = SimpleModel()
        optimizer = torch.optim.Adam(model.parameters())
        criterion = nn.CrossEntropyLoss()

        trainer = BaseTrainer(
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            device="cpu",
        )

        # Verify model parameters are on CPU
        for param in trainer.model.parameters():
            assert param.device == torch.device("cpu")


class TestTrainingConfig:
    """Test TrainingConfig dataclass."""

    def test_defaults(self):
        """Test default configuration values."""
        config = TrainingConfig()

        assert config.epochs_per_year == 5
        assert config.batch_size == 32
        assert config.grad_clip == 1.0
        assert config.num_workers == 0

    def test_custom_values(self):
        """Test custom configuration values."""
        config = TrainingConfig(
            epochs_per_year=10,
            batch_size=64,
            grad_clip=0.5,
        )

        assert config.epochs_per_year == 10
        assert config.batch_size == 64
        assert config.grad_clip == 0.5


class TestDefaultUpdateFn:
    """Test default update function."""

    def test_update_returns_metrics(self):
        """Test that default update returns loss metric."""
        model = SimpleModel()
        optimizer = torch.optim.Adam(model.parameters())
        criterion = nn.CrossEntropyLoss()

        batch = {
            "text": torch.randn(4, 384),
            "label": torch.randint(0, 12, (4,)),
        }

        metrics = default_update_fn(
            model=model,
            batch=batch,
            optimizer=optimizer,
            criterion=criterion,
            device=torch.device("cpu"),
            year=2001,
            task_idx=0,
        )

        assert "loss" in metrics
        assert isinstance(metrics["loss"], float)

    def test_update_applies_gradients(self):
        """Test that update modifies model parameters."""
        model = SimpleModel()
        initial_weight = model.linear.weight.clone()

        optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
        criterion = nn.CrossEntropyLoss()

        batch = {
            "text": torch.randn(4, 384),
            "label": torch.randint(0, 12, (4,)),
        }

        default_update_fn(
            model=model,
            batch=batch,
            optimizer=optimizer,
            criterion=criterion,
            device=torch.device("cpu"),
            year=2001,
            task_idx=0,
        )

        # Weights should have changed
        assert not torch.allclose(model.linear.weight, initial_weight)
