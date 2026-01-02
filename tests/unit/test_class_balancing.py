"""Tests for CPPR class balancing utilities."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from cppr.utils.class_balancing import (
    FocalLoss,
    compute_class_weights,
    compute_effective_number_of_classes,
    compute_gini_coefficient,
    get_weighted_loss,
    load_class_weights,
    save_class_weights,
)


class TestComputeGiniCoefficient:
    """Tests for the Gini coefficient computation."""

    def test_gini_balanced_distribution(self) -> None:
        """Test Gini coefficient for perfectly balanced classes."""
        counts = [100, 100, 100, 100]
        gini = compute_gini_coefficient(counts)
        assert gini == pytest.approx(0.0, abs=1e-6)

    def test_gini_imbalanced_distribution(self) -> None:
        """Test Gini coefficient for imbalanced classes."""
        # 3:2:1 distribution
        counts = [300, 200, 100]
        gini = compute_gini_coefficient(counts)
        assert 0.1 < gini < 0.5  # Moderate imbalance

    def test_gini_extreme_imbalance(self) -> None:
        """Test Gini coefficient for extreme imbalance."""
        counts = [1000, 10, 1]
        gini = compute_gini_coefficient(counts)
        assert gini > 0.5  # High imbalance

    def test_gini_empty_counts(self) -> None:
        """Test Gini coefficient with empty input."""
        gini = compute_gini_coefficient([])
        assert gini == 0.0

    def test_gini_single_class(self) -> None:
        """Test Gini coefficient with single class."""
        gini = compute_gini_coefficient([100])
        assert gini == 0.0


class TestComputeEffectiveClasses:
    """Tests for effective number of classes computation."""

    def test_effective_balanced(self) -> None:
        """Test effective classes for balanced distribution."""
        counts = [100, 100, 100, 100]
        effective = compute_effective_number_of_classes(counts)
        assert effective == pytest.approx(4.0, abs=0.01)

    def test_effective_imbalanced(self) -> None:
        """Test effective classes for imbalanced distribution."""
        # Severely imbalanced - effective should be less than actual
        counts = [1000, 10, 1]
        effective = compute_effective_number_of_classes(counts)
        assert 1.0 < effective < 3.0


class TestComputeClassWeights:
    """Tests for class weight computation."""

    def test_inverse_frequency_basic(self) -> None:
        """Test inverse frequency weighting on small synthetic distribution."""
        # 3:2:1 distribution -> weights should be 1:1.5:3 (normalized)
        labels = np.array([0, 0, 0, 1, 1, 2])
        weights = compute_class_weights(labels, strategy="inverse_frequency")

        assert isinstance(weights, torch.Tensor)
        assert weights.shape == (3,)

        # Check relative ordering: class 2 (minority) > class 1 > class 0 (majority)
        assert weights[2] > weights[1] > weights[0]

    def test_inverse_frequency_formula(self) -> None:
        """Test that inverse frequency formula is correct: w_i = N / (C * count_i)."""
        labels = np.array([0, 0, 0, 1, 1, 2])  # N=6, C=3
        weights = compute_class_weights(labels, strategy="inverse_frequency")

        # w_0 = 6 / (3 * 3) = 0.6667
        # w_1 = 6 / (3 * 2) = 1.0
        # w_2 = 6 / (3 * 1) = 2.0
        assert weights[0] == pytest.approx(6 / (3 * 3), rel=1e-4)
        assert weights[1] == pytest.approx(6 / (3 * 2), rel=1e-4)
        assert weights[2] == pytest.approx(6 / (3 * 1), rel=1e-4)

    def test_balanced_alias_same_as_inverse_frequency(self) -> None:
        """Test that 'balanced' is an alias for 'inverse_frequency'."""
        labels = np.array([0, 0, 0, 1, 1, 2])
        weights_inv = compute_class_weights(labels, strategy="inverse_frequency")
        weights_bal = compute_class_weights(labels, strategy="balanced")

        assert torch.allclose(weights_inv, weights_bal)

    def test_sqrt_inverse_less_aggressive(self) -> None:
        """Test that sqrt_inverse produces less aggressive weighting."""
        labels = np.array([0] * 100 + [1] * 10 + [2] * 1)

        weights_inv = compute_class_weights(labels, strategy="inverse_frequency")
        weights_sqrt = compute_class_weights(labels, strategy="sqrt_inverse")

        # sqrt_inverse should have smaller range (less extreme weights)
        inv_range = weights_inv.max() / weights_inv.min()
        sqrt_range = weights_sqrt.max() / weights_sqrt.min()

        assert sqrt_range < inv_range

    def test_effective_number_strategy(self) -> None:
        """Test effective number weighting (Cui et al. CVPR 2019)."""
        labels = np.array([0] * 100 + [1] * 50 + [2] * 10)
        weights = compute_class_weights(labels, strategy="effective_number")

        assert isinstance(weights, torch.Tensor)
        assert weights.shape == (3,)
        # Minority should still have higher weight
        assert weights[2] > weights[1] > weights[0]

    def test_weights_positive_and_finite(self) -> None:
        """Test that all weights are positive and finite."""
        labels = np.random.randint(0, 12, size=10000)
        weights = compute_class_weights(labels)

        assert torch.all(weights > 0)
        assert torch.all(torch.isfinite(weights))

    def test_return_dict_contains_metadata(self) -> None:
        """Test return_dict=True returns comprehensive metadata."""
        labels = np.array([0, 0, 0, 1, 1, 2])
        result = compute_class_weights(labels, return_dict=True)

        assert "weights" in result
        assert "strategy" in result
        assert "n_samples" in result
        assert "n_classes" in result
        assert "class_counts" in result
        assert "imbalance_metrics" in result

        assert result["n_samples"] == 6
        assert result["n_classes"] == 3
        assert result["class_counts"] == {0: 3, 1: 2, 2: 1}

    def test_imbalance_metrics_in_result(self) -> None:
        """Test that imbalance metrics are included in return_dict."""
        labels = np.array([0] * 100 + [1] * 10 + [2] * 1)
        result = compute_class_weights(labels, return_dict=True)

        metrics = result["imbalance_metrics"]
        assert "gini_coefficient" in metrics
        assert "imbalance_ratio" in metrics
        assert "effective_classes" in metrics

        # Imbalance ratio should be 100/1 = 100
        assert metrics["imbalance_ratio"] == 100.0

    def test_empty_labels_raises_error(self) -> None:
        """Test that empty labels array raises ValueError."""
        with pytest.raises(ValueError, match="empty"):
            compute_class_weights(np.array([]))

    def test_unknown_strategy_raises_error(self) -> None:
        """Test that unknown strategy raises ValueError."""
        labels = np.array([0, 1, 2])
        with pytest.raises(ValueError, match="Unknown strategy"):
            compute_class_weights(labels, strategy="unknown_strategy")

    def test_explicit_num_classes(self) -> None:
        """Test explicit num_classes parameter."""
        labels = np.array([0, 0, 1, 1])  # Only classes 0 and 1
        weights = compute_class_weights(labels, num_classes=5)

        assert weights.shape == (5,)
        # Missing classes should have max weight
        assert weights[2] > 0  # Class 2 not in labels but should have weight

    def test_label_names_in_return_dict(self) -> None:
        """Test that label_names are preserved in return_dict."""
        labels = np.array([0, 0, 1])
        names = ["project_a", "project_b"]
        result = compute_class_weights(labels, label_names=names, return_dict=True)

        assert result["label_names"] == names


class TestGetWeightedLoss:
    """Tests for weighted loss factory function."""

    def test_cross_entropy_loss_type(self) -> None:
        """Test creating weighted cross-entropy loss."""
        weights = torch.FloatTensor([1.0, 2.0, 3.0])
        criterion = get_weighted_loss(weights, loss_type="cross_entropy", device="cpu")

        assert isinstance(criterion, torch.nn.CrossEntropyLoss)

    def test_weighted_loss_forward(self) -> None:
        """Test that weighted loss forward pass works correctly."""
        weights = torch.FloatTensor([1.0, 2.0, 3.0])
        criterion = get_weighted_loss(weights, device="cpu")

        # Dummy forward pass with requires_grad enabled
        logits = torch.randn(4, 3, requires_grad=True)  # batch_size=4, num_classes=3
        labels = torch.tensor([0, 1, 2, 0])

        loss = criterion(logits, labels)

        assert loss.ndim == 0  # Scalar
        assert torch.isfinite(loss)
        assert loss.requires_grad  # Requires grad because logits has requires_grad=True

    def test_focal_loss_type(self) -> None:
        """Test creating focal loss."""
        weights = torch.FloatTensor([1.0, 2.0, 3.0])
        criterion = get_weighted_loss(weights, loss_type="focal", device="cpu")

        assert isinstance(criterion, FocalLoss)

    def test_label_smoothing_loss(self) -> None:
        """Test creating loss with label smoothing."""
        weights = torch.FloatTensor([1.0, 2.0, 3.0])
        criterion = get_weighted_loss(
            weights, loss_type="label_smoothing", device="cpu", label_smoothing=0.1
        )

        assert isinstance(criterion, torch.nn.CrossEntropyLoss)

    def test_unknown_loss_type_raises_error(self) -> None:
        """Test that unknown loss type raises ValueError."""
        weights = torch.FloatTensor([1.0, 2.0, 3.0])
        with pytest.raises(ValueError, match="Unknown loss_type"):
            get_weighted_loss(weights, loss_type="unknown", device="cpu")

    def test_weights_moved_to_device(self) -> None:
        """Test that weights are moved to specified device."""
        weights = torch.FloatTensor([1.0, 2.0, 3.0])
        criterion = get_weighted_loss(weights, device="cpu")

        assert criterion.weight.device.type == "cpu"


class TestFocalLoss:
    """Tests for FocalLoss class."""

    def test_focal_loss_forward(self) -> None:
        """Test focal loss forward pass."""
        focal_loss = FocalLoss(gamma=2.0)

        logits = torch.randn(4, 3)
        labels = torch.tensor([0, 1, 2, 0])

        loss = focal_loss(logits, labels)

        assert loss.ndim == 0
        assert torch.isfinite(loss)

    def test_focal_loss_with_alpha(self) -> None:
        """Test focal loss with class weights (alpha)."""
        alpha = torch.FloatTensor([1.0, 2.0, 3.0])
        focal_loss = FocalLoss(alpha=alpha, gamma=2.0)

        logits = torch.randn(4, 3)
        labels = torch.tensor([0, 1, 2, 0])

        loss = focal_loss(logits, labels)

        assert torch.isfinite(loss)

    def test_focal_loss_gamma_zero_equals_ce(self) -> None:
        """Test that gamma=0 is equivalent to cross-entropy."""
        focal_loss = FocalLoss(gamma=0.0, reduction="mean")
        ce_loss = torch.nn.CrossEntropyLoss(reduction="mean")

        torch.manual_seed(42)
        logits = torch.randn(10, 5)
        labels = torch.randint(0, 5, (10,))

        focal = focal_loss(logits, labels)
        ce = ce_loss(logits, labels)

        assert focal == pytest.approx(ce.item(), rel=1e-4)

    def test_focal_loss_reduction_modes(self) -> None:
        """Test different reduction modes."""
        logits = torch.randn(4, 3)
        labels = torch.tensor([0, 1, 2, 0])

        # Mean reduction
        focal_mean = FocalLoss(gamma=2.0, reduction="mean")
        loss_mean = focal_mean(logits, labels)
        assert loss_mean.ndim == 0

        # Sum reduction
        focal_sum = FocalLoss(gamma=2.0, reduction="sum")
        loss_sum = focal_sum(logits, labels)
        assert loss_sum.ndim == 0

        # No reduction
        focal_none = FocalLoss(gamma=2.0, reduction="none")
        loss_none = focal_none(logits, labels)
        assert loss_none.shape == (4,)


class TestSaveLoadClassWeights:
    """Tests for saving and loading class weights."""

    def test_save_and_load_roundtrip(self) -> None:
        """Test saving and loading weights preserves values."""
        labels = np.array([0, 0, 0, 1, 1, 2])
        weights_info = compute_class_weights(labels, return_dict=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test_weights.json"
            save_class_weights(weights_info, output_path)

            loaded_weights = load_class_weights(output_path)

            assert torch.allclose(weights_info["weights"], loaded_weights)

    def test_save_class_weights_json_schema(self) -> None:
        """Test that saved JSON contains required fields."""
        labels = np.array([0, 0, 0, 1, 1, 2])
        weights_info = compute_class_weights(labels, return_dict=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test_weights.json"
            save_class_weights(weights_info, output_path, split="train", dataset="seoss12")

            with open(output_path) as f:
                data = json.load(f)

            # Check required fields
            assert "version" in data
            assert "generated_at" in data
            assert "strategy" in data
            assert "split" in data
            assert "dataset" in data
            assert "n_samples" in data
            assert "n_classes" in data
            assert "weights" in data
            assert "class_counts" in data
            assert "imbalance_metrics" in data

            assert data["split"] == "train"
            assert data["dataset"] == "seoss12"

    def test_save_with_label_vocab(self) -> None:
        """Test saving with label vocabulary for class names."""
        labels = np.array([0, 0, 1])
        weights_info = compute_class_weights(labels, return_dict=True)
        label_vocab = {"project_a": 0, "project_b": 1}

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test_weights.json"
            save_class_weights(weights_info, output_path, label_vocab=label_vocab)

            with open(output_path) as f:
                data = json.load(f)

            assert data["class_names"] == ["project_a", "project_b"]
            assert "project_a" in data["class_counts"]
            assert "project_b" in data["class_counts"]

    def test_load_weights_to_device(self) -> None:
        """Test loading weights to specified device."""
        labels = np.array([0, 0, 1])
        weights_info = compute_class_weights(labels, return_dict=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "test_weights.json"
            save_class_weights(weights_info, output_path)

            loaded = load_class_weights(output_path, device="cpu")
            assert loaded.device.type == "cpu"


class TestIntegrationWithRealData:
    """Integration tests with real-like data distributions."""

    def test_seoss12_like_distribution(self) -> None:
        """Test with SEOSS-12-like class distribution."""
        # Simulate SEOSS-12 train distribution (approximate)
        class_counts = {
            0: 5349,  # derby
            1: 6050,  # flink
            2: 14132,  # hbase
            3: 11363,  # hive
            4: 4133,  # infinispan
            5: 497,  # izpack (minority)
            6: 657,  # jbehave (minority)
            7: 1197,  # log4j2
            8: 11040,  # lucene
            9: 17744,  # spark (majority)
            10: 4420,  # teiid
            11: 2419,  # weld
        }

        # Generate labels
        labels = []
        for cls, count in class_counts.items():
            labels.extend([cls] * count)
        labels = np.array(labels)

        result = compute_class_weights(labels, return_dict=True)

        # Check weights
        weights = result["weights"]
        assert weights.shape == (12,)
        assert torch.all(weights > 0)
        assert torch.all(torch.isfinite(weights))

        # Minority classes (izpack=5, jbehave=6) should have highest weights
        assert weights[5] > weights[9]  # izpack > spark
        assert weights[6] > weights[9]  # jbehave > spark

        # Check imbalance metrics
        metrics = result["imbalance_metrics"]
        assert metrics["imbalance_ratio"] == pytest.approx(17744 / 497, rel=0.01)  # ~35.7
        assert 0.3 < metrics["gini_coefficient"] < 0.5  # Moderate imbalance

    def test_weighted_training_loop_simulation(self) -> None:
        """Test that weighted loss works in a simulated training loop."""
        # Create imbalanced labels
        labels = np.array([0] * 100 + [1] * 50 + [2] * 10)
        weights = compute_class_weights(labels, strategy="inverse_frequency")

        # Create loss function
        criterion = get_weighted_loss(weights, device="cpu")

        # Simple model simulation
        num_classes = 3
        embed_dim = 16
        model = torch.nn.Linear(embed_dim, num_classes)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        # Training step
        batch_features = torch.randn(8, embed_dim)
        batch_labels = torch.tensor([0, 0, 0, 1, 1, 2, 0, 1])

        logits = model(batch_features)
        loss = criterion(logits, batch_labels)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # Check gradients are valid
        assert model.weight.grad is not None
        assert torch.all(torch.isfinite(model.weight.grad))

        optimizer.step()

        # Loss should still be finite after step
        with torch.no_grad():
            new_logits = model(batch_features)
            new_loss = criterion(new_logits, batch_labels)
            assert torch.isfinite(new_loss)
