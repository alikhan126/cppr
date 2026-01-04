"""Unit tests for continual learning metrics and temporal streaming.

CPPR-19: Naive Online Fine-Tuning Baseline

Tests:
    - Backward Transfer (BWT) computation with known synthetic values
    - Forgetting rate calculation
    - TemporalAccuracyMatrix functionality
    - Temporal dataloader and task generation
    - Data leakage validation
"""

from __future__ import annotations

import numpy as np
import pytest

from cppr.training.continual_metrics import (
    TemporalAccuracyMatrix,
    compute_average_accuracy,
    compute_average_forgetting,
    compute_backward_transfer,
    compute_forgetting_rate,
    compute_forward_transfer,
)

# =============================================================================
# Backward Transfer (BWT) Tests
# =============================================================================


class TestBackwardTransfer:
    """Tests for BWT computation."""

    def test_bwt_single_task_returns_zero(self) -> None:
        """BWT is undefined (0) when there's only one task."""
        accuracy = {(2001, 2001): 0.75}
        bwt = compute_backward_transfer(accuracy, current_year=2001, first_year=2001)
        assert bwt == 0.0

    def test_bwt_no_forgetting(self) -> None:
        """BWT is 0 when there's no forgetting (performance unchanged)."""
        accuracy = {
            (2001, 2001): 0.75,  # After training on 2001
            (2002, 2001): 0.75,  # Still 0.75 after training on 2002
            (2002, 2002): 0.72,
        }
        bwt = compute_backward_transfer(accuracy, current_year=2002, first_year=2001)
        assert bwt == pytest.approx(0.0)

    def test_bwt_with_forgetting(self) -> None:
        """BWT is negative when there's forgetting."""
        accuracy = {
            (2001, 2001): 0.75,  # After training on 2001
            (2002, 2001): 0.60,  # Dropped to 0.60 after training on 2002
            (2002, 2002): 0.72,
        }
        # BWT = (0.60 - 0.75) / 1 = -0.15
        bwt = compute_backward_transfer(accuracy, current_year=2002, first_year=2001)
        assert bwt == pytest.approx(-0.15)

    def test_bwt_with_improvement(self) -> None:
        """BWT is positive when new learning helps old tasks."""
        accuracy = {
            (2001, 2001): 0.60,  # After training on 2001
            (2002, 2001): 0.70,  # Improved to 0.70 after training on 2002
            (2002, 2002): 0.72,
        }
        # BWT = (0.70 - 0.60) / 1 = 0.10
        bwt = compute_backward_transfer(accuracy, current_year=2002, first_year=2001)
        assert bwt == pytest.approx(0.10)

    def test_bwt_multiple_years(self) -> None:
        """BWT computed correctly over multiple past years."""
        accuracy = {
            (2001, 2001): 0.75,
            (2002, 2001): 0.60,
            (2002, 2002): 0.72,
            (2003, 2001): 0.45,
            (2003, 2002): 0.55,
            (2003, 2003): 0.70,
        }
        # After training on 2003:
        # BWT = [(0.45 - 0.75) + (0.55 - 0.72)] / 2
        #     = [-0.30 + -0.17] / 2
        #     = -0.47 / 2
        #     = -0.235
        bwt = compute_backward_transfer(accuracy, current_year=2003, first_year=2001)
        expected = ((-0.30) + (-0.17)) / 2
        assert bwt == pytest.approx(expected, abs=1e-6)

    def test_bwt_ticket_example(self) -> None:
        """Test the exact example from the ticket spec.

        Example from ticket (5 years):
        BWT at year 2005:
        - 2001: 0.75 -> 0.20 (diff = -0.55)
        - 2002: 0.72 -> 0.28 (diff = -0.44)
        - 2003: 0.70 -> 0.38 (diff = -0.32)
        - 2004: 0.68 -> 0.52 (diff = -0.16)
        BWT = (-0.55 + -0.44 + -0.32 + -0.16) / 4 = -0.3675
        """
        accuracy = {
            (2001, 2001): 0.75,
            (2002, 2001): 0.60,
            (2002, 2002): 0.72,
            (2003, 2001): 0.45,
            (2003, 2002): 0.55,
            (2003, 2003): 0.70,
            (2004, 2001): 0.30,
            (2004, 2002): 0.40,
            (2004, 2003): 0.50,
            (2004, 2004): 0.68,
            (2005, 2001): 0.20,
            (2005, 2002): 0.28,
            (2005, 2003): 0.38,
            (2005, 2004): 0.52,
            (2005, 2005): 0.65,
        }

        bwt = compute_backward_transfer(accuracy, current_year=2005, first_year=2001)
        expected = (-0.55 + -0.44 + -0.32 + -0.16) / 4
        assert bwt == pytest.approx(expected, abs=1e-6)

    def test_bwt_missing_baseline(self) -> None:
        """BWT skips years with missing baseline accuracy."""
        accuracy = {
            # Missing (2001, 2001) baseline
            (2002, 2001): 0.60,
            (2002, 2002): 0.72,
        }
        # Should return 0 since no valid pairs
        bwt = compute_backward_transfer(accuracy, current_year=2002, first_year=2001)
        assert bwt == 0.0


# =============================================================================
# Forward Transfer Tests
# =============================================================================


class TestForwardTransfer:
    """Tests for FWT computation."""

    def test_fwt_last_task_returns_zero(self) -> None:
        """FWT is undefined (0) when there are no future tasks."""
        accuracy = {(2017, 2017): 0.75}
        fwt = compute_forward_transfer(
            accuracy, current_year=2017, last_year=2017, random_baseline=1 / 12
        )
        assert fwt == 0.0

    def test_fwt_with_future_tasks(self) -> None:
        """FWT computed relative to random baseline."""
        accuracy = {
            (2015, 2016): 0.25,
            (2015, 2017): 0.20,
        }
        random = 1 / 12  # ~0.0833
        # FWT = [(0.25 - 0.0833) + (0.20 - 0.0833)] / 2
        fwt = compute_forward_transfer(
            accuracy, current_year=2015, last_year=2017, random_baseline=random
        )
        expected = ((0.25 - random) + (0.20 - random)) / 2
        assert fwt == pytest.approx(expected, abs=1e-4)


# =============================================================================
# Forgetting Rate Tests
# =============================================================================


class TestForgettingRate:
    """Tests for forgetting rate calculation."""

    def test_no_forgetting(self) -> None:
        """Forgetting rate is 0 when performance is maintained."""
        accuracy = {
            (2001, 2001): 0.75,
            (2002, 2001): 0.75,
        }
        forg = compute_forgetting_rate(accuracy, test_year=2001, current_year=2002)
        assert forg == pytest.approx(0.0)

    def test_complete_forgetting(self) -> None:
        """Forgetting rate approaches 1 when performance drops to 0."""
        accuracy = {
            (2001, 2001): 0.75,
            (2002, 2001): 0.0,
        }
        forg = compute_forgetting_rate(accuracy, test_year=2001, current_year=2002)
        assert forg == pytest.approx(1.0)

    def test_partial_forgetting(self) -> None:
        """Forgetting rate is fraction of peak lost."""
        accuracy = {
            (2001, 2001): 0.80,
            (2002, 2001): 0.60,
        }
        # Lost 0.20 out of 0.80 = 25%
        forg = compute_forgetting_rate(accuracy, test_year=2001, current_year=2002)
        expected = (0.80 - 0.60) / 0.80
        assert forg == pytest.approx(expected)

    def test_forgetting_uses_peak_not_initial(self) -> None:
        """Forgetting rate uses peak accuracy, not initial."""
        accuracy = {
            (2001, 2001): 0.60,
            (2002, 2001): 0.80,  # Peak
            (2003, 2001): 0.50,
        }
        # Lost 0.30 from peak of 0.80 = 37.5%
        forg = compute_forgetting_rate(accuracy, test_year=2001, current_year=2003)
        expected = (0.80 - 0.50) / 0.80
        assert forg == pytest.approx(expected)


# =============================================================================
# Average Metrics Tests
# =============================================================================


class TestAverageMetrics:
    """Tests for average forgetting and accuracy."""

    def test_average_forgetting(self) -> None:
        """Average forgetting across all past tasks."""
        accuracy = {
            (2001, 2001): 0.80,
            (2002, 2001): 0.60,
            (2002, 2002): 0.75,
            (2003, 2001): 0.40,
            (2003, 2002): 0.50,
            (2003, 2003): 0.70,
        }
        # Year 2001: peak=0.80, current=0.40, forgetting=(0.80-0.40)/0.80 = 0.50
        # Year 2002: peak=0.75, current=0.50, forgetting=(0.75-0.50)/0.75 = 0.333
        # Avg = (0.50 + 0.333) / 2 = 0.4167
        avg_forg = compute_average_forgetting(accuracy, current_year=2003, first_year=2001)
        expected = ((0.80 - 0.40) / 0.80 + (0.75 - 0.50) / 0.75) / 2
        assert avg_forg == pytest.approx(expected, abs=1e-4)

    def test_average_accuracy(self) -> None:
        """Average accuracy across all tasks at current time."""
        accuracy = {
            (2003, 2001): 0.40,
            (2003, 2002): 0.50,
            (2003, 2003): 0.70,
        }
        avg_acc = compute_average_accuracy(accuracy, current_year=2003, first_year=2001)
        expected = (0.40 + 0.50 + 0.70) / 3
        assert avg_acc == pytest.approx(expected)


# =============================================================================
# TemporalAccuracyMatrix Tests
# =============================================================================


class TestTemporalAccuracyMatrix:
    """Tests for the TemporalAccuracyMatrix class."""

    def test_record_and_retrieve(self) -> None:
        """Can record and retrieve accuracy values."""
        matrix = TemporalAccuracyMatrix()
        matrix.record(2015, 2015, 0.75)
        matrix.record(2016, 2015, 0.60)

        assert matrix.accuracy[(2015, 2015)] == 0.75
        assert matrix.accuracy[(2016, 2015)] == 0.60

    def test_compute_bwt(self) -> None:
        """BWT computed correctly via matrix method."""
        matrix = TemporalAccuracyMatrix(first_year=2001, last_year=2003)
        matrix.record(2001, 2001, 0.75)
        matrix.record(2002, 2001, 0.60)
        matrix.record(2002, 2002, 0.72)

        bwt = matrix.compute_bwt(current_year=2002)
        assert bwt == pytest.approx(-0.15)

    def test_update_step_stores_history(self) -> None:
        """update_step stores metrics in history lists."""
        matrix = TemporalAccuracyMatrix(first_year=2001, last_year=2003)
        matrix.record(2001, 2001, 0.75)
        matrix.record(2002, 2001, 0.60)
        matrix.record(2002, 2002, 0.72)

        metrics = matrix.update_step(current_year=2002)

        assert len(matrix.bwt_history) == 1
        assert len(matrix.forgetting_history) == 1
        assert len(matrix.avg_accuracy_history) == 1
        assert metrics["bwt"] == pytest.approx(-0.15)

    def test_get_accuracy_trajectory(self) -> None:
        """Can get accuracy trajectory for a test year."""
        matrix = TemporalAccuracyMatrix(first_year=2001, last_year=2004)
        matrix.record(2001, 2001, 0.75)
        matrix.record(2002, 2001, 0.60)
        matrix.record(2003, 2001, 0.45)

        trajectory = matrix.get_accuracy_trajectory(test_year=2001)

        assert trajectory == [(2001, 0.75), (2002, 0.60), (2003, 0.45)]

    def test_to_dict_and_from_dict(self) -> None:
        """Can serialize and deserialize."""
        matrix = TemporalAccuracyMatrix(first_year=2001, last_year=2003)
        matrix.record(2001, 2001, 0.75)
        matrix.record(2002, 2001, 0.60)
        matrix.bwt_history.append(-0.15)

        data = matrix.to_dict()
        restored = TemporalAccuracyMatrix.from_dict(data)

        assert restored.accuracy[(2001, 2001)] == 0.75
        assert restored.accuracy[(2002, 2001)] == 0.60
        assert restored.bwt_history == [-0.15]

    def test_get_per_year_forgetting(self) -> None:
        """Per-year forgetting computed correctly."""
        matrix = TemporalAccuracyMatrix(first_year=2001, last_year=2003)
        matrix.record(2001, 2001, 0.80)
        matrix.record(2002, 2001, 0.60)
        matrix.record(2002, 2002, 0.75)
        matrix.record(2003, 2001, 0.40)
        matrix.record(2003, 2002, 0.50)
        matrix.record(2003, 2003, 0.70)

        per_year = matrix.get_per_year_forgetting(current_year=2003)

        # 2001: (0.80 - 0.40) / 0.80 = 0.50
        # 2002: (0.75 - 0.50) / 0.75 = 0.333
        assert per_year[2001] == pytest.approx(0.50)
        assert per_year[2002] == pytest.approx(1 / 3, abs=1e-4)

    def test_get_summary(self) -> None:
        """Summary statistics are computed correctly."""
        matrix = TemporalAccuracyMatrix(first_year=2001, last_year=2003)
        matrix.record(2001, 2001, 0.75)
        matrix.record(2002, 2001, 0.60)
        matrix.record(2002, 2002, 0.72)
        matrix.bwt_history = [-0.15]
        matrix.forgetting_history = [0.20]
        matrix.avg_accuracy_history = [0.66]

        summary = matrix.get_summary()

        assert summary["n_measurements"] == 3
        assert summary["final_bwt"] == -0.15
        assert summary["final_forgetting"] == 0.20
        assert summary["min_bwt"] == -0.15


# =============================================================================
# Temporal Task Tests
# =============================================================================


class TestTemporalTask:
    """Tests for temporal task generation."""

    def test_temporal_task_creation(self) -> None:
        """Can create a TemporalTask with correct attributes."""
        from cppr.data.temporal import TemporalTask

        train_idx = np.array([0, 1, 2, 3, 4])
        test_idx = np.array([5, 6])

        task = TemporalTask(
            year=2015,
            task_idx=0,
            train_indices=train_idx,
            test_indices=test_idx,
        )

        assert task.year == 2015
        assert task.n_train == 5
        assert task.n_test == 2

    def test_temporal_task_to_dict(self) -> None:
        """TemporalTask can be serialized to dict."""
        from cppr.data.temporal import TemporalTask

        task = TemporalTask(
            year=2015,
            task_idx=0,
            train_indices=np.array([0, 1, 2]),
            test_indices=np.array([3, 4]),
            cumulative_test_sets={2015: np.array([3, 4])},
        )

        data = task.to_dict()

        assert data["year"] == 2015
        assert data["n_train"] == 3
        assert data["n_test"] == 2
        assert data["train_indices"] == [0, 1, 2]


class TestTemporalStreamDataset:
    """Tests for the TemporalStreamDataset."""

    def test_dataset_creation(self) -> None:
        """Can create a TemporalStreamDataset."""
        from cppr.data.temporal import TemporalStreamDataset

        text_embeddings = np.random.randn(100, 384).astype(np.float32)
        labels = np.random.randint(0, 12, size=100).astype(np.int64)
        indices = np.array([0, 10, 20, 30])

        dataset = TemporalStreamDataset(
            text_embeddings=text_embeddings,
            labels=labels,
            indices=indices,
            split_name="test",
        )

        assert len(dataset) == 4
        assert dataset.num_classes == 12

    def test_dataset_getitem(self) -> None:
        """Dataset returns correct items."""
        from cppr.data.temporal import TemporalStreamDataset

        text_embeddings = np.random.randn(100, 384).astype(np.float32)
        labels = np.array([5] * 100, dtype=np.int64)
        indices = np.array([0, 1, 2])

        dataset = TemporalStreamDataset(
            text_embeddings=text_embeddings,
            labels=labels,
            indices=indices,
        )

        item = dataset[0]

        assert "text" in item
        assert "label" in item
        assert item["text"].shape == (384,)
        assert item["label"].item() == 5

    def test_dataset_label_distribution(self) -> None:
        """Can get label distribution."""
        from cppr.data.temporal import TemporalStreamDataset

        text_embeddings = np.random.randn(10, 384).astype(np.float32)
        labels = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2, 3], dtype=np.int64)
        indices = np.arange(10)

        dataset = TemporalStreamDataset(
            text_embeddings=text_embeddings,
            labels=labels,
            indices=indices,
        )

        dist = dataset.get_label_distribution()

        assert dist["derby"] == 3  # Label 0
        assert dist["flink"] == 2  # Label 1
        assert dist["hbase"] == 4  # Label 2
        assert dist["hive"] == 1  # Label 3


class TestTemporalLeakageValidation:
    """Tests for temporal leakage validation."""

    def test_no_leakage_passes(self) -> None:
        """Validation passes when there's no leakage."""
        from cppr.data.temporal import TemporalTask, validate_no_temporal_leakage

        tasks = [
            TemporalTask(
                year=2015,
                task_idx=0,
                train_indices=np.array([0, 1, 2]),
                test_indices=np.array([3, 4]),
                cumulative_test_sets={2015: np.array([3, 4])},
            ),
            TemporalTask(
                year=2016,
                task_idx=1,
                train_indices=np.array([5, 6, 7]),
                test_indices=np.array([8, 9]),
                cumulative_test_sets={
                    2015: np.array([3, 4]),
                    2016: np.array([8, 9]),
                },
            ),
        ]

        # Should not raise
        result = validate_no_temporal_leakage(tasks)
        assert result is True

    def test_leakage_detected_overlap(self) -> None:
        """Validation fails when train/test overlap."""
        from cppr.data.temporal import TemporalTask, validate_no_temporal_leakage

        tasks = [
            TemporalTask(
                year=2015,
                task_idx=0,
                train_indices=np.array([0, 1, 2, 3]),  # 3 is also in test!
                test_indices=np.array([3, 4]),
                cumulative_test_sets={2015: np.array([3, 4])},
            ),
        ]

        with pytest.raises(ValueError, match="Leakage"):
            validate_no_temporal_leakage(tasks)

    def test_leakage_detected_future_test(self) -> None:
        """Validation fails when test year > train year."""
        from cppr.data.temporal import TemporalTask, validate_no_temporal_leakage

        tasks = [
            TemporalTask(
                year=2015,
                task_idx=0,
                train_indices=np.array([0, 1, 2]),
                test_indices=np.array([3, 4]),
                cumulative_test_sets={
                    2015: np.array([3, 4]),
                    2016: np.array([5, 6]),  # Future year!
                },
            ),
        ]

        with pytest.raises(ValueError, match="future test data"):
            validate_no_temporal_leakage(tasks)


# =============================================================================
# Integration Tests
# =============================================================================


class TestEdgeCases:
    """Edge case tests for continual metrics (CPPR-28)."""

    def test_empty_accuracy_matrix_bwt(self) -> None:
        """BWT returns 0 for empty accuracy matrix."""
        accuracy: dict[tuple[int, int], float] = {}
        bwt = compute_backward_transfer(accuracy, current_year=2005, first_year=2001)
        assert bwt == 0.0

    def test_empty_accuracy_matrix_fwt(self) -> None:
        """FWT returns 0 for empty accuracy matrix."""
        accuracy: dict[tuple[int, int], float] = {}
        fwt = compute_forward_transfer(accuracy, current_year=2005, last_year=2017)
        assert fwt == 0.0

    def test_empty_accuracy_matrix_forgetting(self) -> None:
        """Forgetting returns 0 for empty accuracy matrix."""
        accuracy: dict[tuple[int, int], float] = {}
        forg = compute_forgetting_rate(accuracy, test_year=2001, current_year=2005)
        assert forg == 0.0

    def test_empty_accuracy_matrix_avg_accuracy(self) -> None:
        """Average accuracy returns 0 for empty matrix."""
        accuracy: dict[tuple[int, int], float] = {}
        avg = compute_average_accuracy(accuracy, current_year=2005, first_year=2001)
        assert avg == 0.0

    def test_matrix_with_all_missing_current_year(self) -> None:
        """BWT handles missing current year measurements gracefully."""
        accuracy = {
            (2001, 2001): 0.75,
            (2002, 2002): 0.72,
            # Missing (2003, 2001) and (2003, 2002)
        }
        bwt = compute_backward_transfer(accuracy, current_year=2003, first_year=2001)
        assert bwt == 0.0  # No valid pairs

    def test_forgetting_with_improvement(self) -> None:
        """Forgetting is 0 when current accuracy exceeds baseline."""
        accuracy = {
            (2001, 2001): 0.60,
            (2002, 2001): 0.80,  # Improved, not forgotten
        }
        forg = compute_forgetting_rate(accuracy, test_year=2001, current_year=2002)
        assert forg == 0.0  # Clamped to 0

    def test_temporal_matrix_empty_summary(self) -> None:
        """Empty matrix returns minimal summary."""
        matrix = TemporalAccuracyMatrix()
        summary = matrix.get_summary()
        assert summary["n_measurements"] == 0

    def test_per_year_forgetting_empty(self) -> None:
        """Per-year forgetting returns empty dict for first year."""
        matrix = TemporalAccuracyMatrix(first_year=2001, last_year=2017)
        matrix.record(2001, 2001, 0.75)
        per_year = matrix.get_per_year_forgetting(current_year=2001)
        assert per_year == {}

    def test_bwt_first_year_is_current(self) -> None:
        """BWT is 0 when first_year equals current_year."""
        accuracy = {(2001, 2001): 0.75}
        bwt = compute_backward_transfer(accuracy, current_year=2001, first_year=2001)
        assert bwt == 0.0

    def test_fwt_last_year_before_current(self) -> None:
        """FWT is 0 when last_year < current_year."""
        accuracy = {(2020, 2020): 0.75}
        fwt = compute_forward_transfer(accuracy, current_year=2020, last_year=2017)
        assert fwt == 0.0


class TestContinualLearningIntegration:
    """Integration tests for the full continual learning pipeline."""

    def test_full_forgetting_scenario(self) -> None:
        """Test a full scenario with realistic forgetting pattern."""
        matrix = TemporalAccuracyMatrix(first_year=2010, last_year=2015)

        # Simulate training progression with forgetting
        scenario = {
            2010: {2010: 0.70},
            2011: {2010: 0.55, 2011: 0.68},
            2012: {2010: 0.40, 2011: 0.50, 2012: 0.65},
            2013: {2010: 0.30, 2011: 0.40, 2012: 0.50, 2013: 0.62},
            2014: {2010: 0.20, 2011: 0.30, 2012: 0.40, 2013: 0.50, 2014: 0.60},
        }

        for train_year, test_results in scenario.items():
            for test_year, acc in test_results.items():
                matrix.record(train_year, test_year, acc)

            if train_year > 2010:
                matrix.update_step(train_year)

        # Verify expected patterns
        summary = matrix.get_summary()

        # BWT should be significantly negative
        assert summary["final_bwt"] is not None
        assert summary["final_bwt"] < 0

        # Forgetting should be significant
        assert summary["final_forgetting"] is not None
        assert summary["final_forgetting"] > 0.2

        # History should have 4 entries (2011-2014)
        assert len(matrix.bwt_history) == 4
        assert len(matrix.forgetting_history) == 4

        # BWT should become more negative over time
        for i in range(1, len(matrix.bwt_history)):
            assert matrix.bwt_history[i] <= matrix.bwt_history[i - 1]

    def test_early_year_trajectory_decline(self) -> None:
        """Early year accuracy should decline as training progresses."""
        matrix = TemporalAccuracyMatrix(first_year=2010, last_year=2014)

        # Early year (2010) accuracy declines
        matrix.record(2010, 2010, 0.75)
        matrix.record(2011, 2010, 0.60)
        matrix.record(2012, 2010, 0.45)
        matrix.record(2013, 2010, 0.30)
        matrix.record(2014, 2010, 0.15)

        trajectory = matrix.get_accuracy_trajectory(test_year=2010)

        # Should be monotonically decreasing
        accuracies = [acc for _, acc in trajectory]
        for i in range(1, len(accuracies)):
            assert accuracies[i] < accuracies[i - 1]

        # Final forgetting should be severe
        final_forgetting = compute_forgetting_rate(
            matrix.accuracy, test_year=2010, current_year=2014
        )
        assert final_forgetting > 0.7  # 80% forgetting
