"""Continual Learning Metrics.

CPPR-19: Naive Online Fine-Tuning Baseline
CPPR-29: CL Metrics Implementation

Implements standard continual learning metrics from the literature:
- Backward Transfer (BWT): Measures forgetting/improvement on past tasks
- Forward Transfer (FWT): Measures zero-shot performance on future tasks
- Forgetting Rate: Measures percentage drop from peak performance
- Average Accuracy: Mean performance across all tasks

Reference:
    Lopez-Paz & Ranzato (2017). "Gradient Episodic Memory for Continual Learning"
    https://arxiv.org/abs/1706.08840

Usage:
    from cppr.training.continual_metrics import (
        compute_backward_transfer,
        compute_forgetting_rate,
        TemporalAccuracyMatrix,
    )

    # Track accuracies during training
    matrix = TemporalAccuracyMatrix()
    matrix.record(train_year=2015, test_year=2015, accuracy=0.75)
    matrix.record(train_year=2016, test_year=2015, accuracy=0.60)

    # Compute BWT
    bwt = matrix.compute_bwt(current_year=2016)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

logger = logging.getLogger(__name__)


# =============================================================================
# Backward Transfer (BWT)
# =============================================================================


def compute_backward_transfer(
    accuracy_matrix: dict[tuple[int, int], float],
    current_year: int,
    first_year: int = 2001,
) -> float:
    """Compute Backward Transfer (BWT) from accuracy matrix.

    BWT measures how much learning new tasks affects performance on old tasks.
    A negative BWT indicates catastrophic forgetting.

    Formula (Lopez-Paz & Ranzato, 2017):
        BWT = (1 / (T-1)) * sum_{i=1}^{T-1} (R_{T,i} - R_{i,i})

    Where:
        - T is the current task index
        - R_{i,i} is accuracy on task i immediately after learning task i
        - R_{T,i} is accuracy on task i after learning through task T

    Args:
        accuracy_matrix: Dict mapping (train_year, test_year) -> accuracy.
        current_year: Current training year (T).
        first_year: First year in the sequence.

    Returns:
        BWT value. Negative = forgetting, positive = improvement, 0 = no change.
    """
    prev_years = list(range(first_year, current_year))

    if not prev_years:
        return 0.0

    bwt_sum = 0.0
    valid_count = 0

    for test_year in prev_years:
        # R_{i,i}: accuracy on year i right after training on year i
        baseline_acc = accuracy_matrix.get((test_year, test_year))

        # R_{T,i}: accuracy on year i after training through year T
        current_acc = accuracy_matrix.get((current_year, test_year))

        if baseline_acc is not None and current_acc is not None:
            bwt_sum += current_acc - baseline_acc
            valid_count += 1

    return bwt_sum / valid_count if valid_count > 0 else 0.0


def compute_forward_transfer(
    accuracy_matrix: dict[tuple[int, int], float],
    current_year: int,
    last_year: int = 2017,
    random_baseline: float = 1.0 / 12,  # 12-class random guess
) -> float:
    """Compute Forward Transfer (FWT) from accuracy matrix.

    FWT measures zero-shot performance on tasks not yet learned.

    Formula:
        FWT = (1 / (N-T)) * sum_{i=T+1}^{N} (R_{T,i} - R_random)

    Where R_random is random guess performance.

    Args:
        accuracy_matrix: Dict mapping (train_year, test_year) -> accuracy.
        current_year: Current training year (T).
        last_year: Last year in the sequence.
        random_baseline: Random guess accuracy (1/num_classes).

    Returns:
        FWT value. Higher = better zero-shot transfer.
    """
    future_years = list(range(current_year + 1, last_year + 1))

    if not future_years:
        return 0.0

    fwt_sum = 0.0
    valid_count = 0

    for test_year in future_years:
        current_acc = accuracy_matrix.get((current_year, test_year))

        if current_acc is not None:
            fwt_sum += current_acc - random_baseline
            valid_count += 1

    return fwt_sum / valid_count if valid_count > 0 else 0.0


# =============================================================================
# Forgetting Rate
# =============================================================================


def compute_forgetting_rate(
    accuracy_matrix: dict[tuple[int, int], float],
    test_year: int,
    current_year: int,
) -> float:
    """Compute forgetting rate for a specific test year.

    Forgetting rate measures the percentage drop from peak performance
    on a task to current performance.

    Formula:
        Forgetting(i) = (max_acc(i) - R_{T,i}) / max_acc(i)

    Where max_acc(i) is the highest accuracy ever achieved on task i.

    Args:
        accuracy_matrix: Dict mapping (train_year, test_year) -> accuracy.
        test_year: The year to compute forgetting for.
        current_year: Current training year.

    Returns:
        Forgetting rate as a fraction (0-1). Higher = more forgetting.
    """
    # Find peak accuracy on this test year
    peak_acc = 0.0
    for (train_y, test_y), acc in accuracy_matrix.items():
        if test_y == test_year and train_y <= current_year:
            peak_acc = max(peak_acc, acc)

    # Get current accuracy
    current_acc = accuracy_matrix.get((current_year, test_year), 0.0)

    if peak_acc <= 0:
        return 0.0

    forgetting = (peak_acc - current_acc) / peak_acc
    return max(0.0, forgetting)  # Clamp to [0, 1]


def compute_average_forgetting(
    accuracy_matrix: dict[tuple[int, int], float],
    current_year: int,
    first_year: int = 2001,
) -> float:
    """Compute average forgetting rate across all past tasks.

    Args:
        accuracy_matrix: Dict mapping (train_year, test_year) -> accuracy.
        current_year: Current training year.
        first_year: First year in sequence.

    Returns:
        Average forgetting rate (0-1).
    """
    prev_years = list(range(first_year, current_year))

    if not prev_years:
        return 0.0

    forgetting_rates = [
        compute_forgetting_rate(accuracy_matrix, y, current_year) for y in prev_years
    ]

    return float(np.mean(forgetting_rates))


# =============================================================================
# Average Accuracy
# =============================================================================


def compute_average_accuracy(
    accuracy_matrix: dict[tuple[int, int], float],
    current_year: int,
    first_year: int = 2001,
) -> float:
    """Compute average accuracy across all tasks seen so far.

    Args:
        accuracy_matrix: Dict mapping (train_year, test_year) -> accuracy.
        current_year: Current training year.
        first_year: First year in sequence.

    Returns:
        Average accuracy.
    """
    test_years = range(first_year, current_year + 1)

    accuracies = []
    for test_year in test_years:
        acc = accuracy_matrix.get((current_year, test_year))
        if acc is not None:
            accuracies.append(acc)

    return float(np.mean(accuracies)) if accuracies else 0.0


# =============================================================================
# Temporal Accuracy Matrix
# =============================================================================


@dataclass
class TemporalAccuracyMatrix:
    """Container for tracking temporal accuracy during continual learning.

    Stores accuracy values for all (train_year, test_year) pairs and
    provides methods for computing continual learning metrics.

    Attributes:
        accuracy: Dict mapping (train_year, test_year) -> accuracy.
        first_year: First year in the sequence.
        last_year: Last year in the sequence.
        bwt_history: List of BWT values computed at each step.
        forgetting_history: List of average forgetting values.
    """

    accuracy: dict[tuple[int, int], float] = field(default_factory=dict)
    first_year: int = 2001
    last_year: int = 2017
    bwt_history: list[float] = field(default_factory=list)
    forgetting_history: list[float] = field(default_factory=list)
    avg_accuracy_history: list[float] = field(default_factory=list)

    def record(
        self,
        train_year: int,
        test_year: int,
        accuracy: float,
    ) -> None:
        """Record an accuracy measurement.

        Args:
            train_year: Year of training data.
            test_year: Year of test data.
            accuracy: Accuracy value (0-1).
        """
        self.accuracy[(train_year, test_year)] = accuracy
        logger.debug(f"Recorded acc[{train_year},{test_year}] = {accuracy:.4f}")

    def compute_bwt(self, current_year: int) -> float:
        """Compute BWT at current training year.

        Args:
            current_year: Current training year.

        Returns:
            BWT value.
        """
        return compute_backward_transfer(self.accuracy, current_year, self.first_year)

    def compute_forgetting(self, current_year: int) -> float:
        """Compute average forgetting at current training year.

        Args:
            current_year: Current training year.

        Returns:
            Average forgetting rate.
        """
        return compute_average_forgetting(self.accuracy, current_year, self.first_year)

    def compute_avg_accuracy(self, current_year: int) -> float:
        """Compute average accuracy at current training year.

        Args:
            current_year: Current training year.

        Returns:
            Average accuracy.
        """
        return compute_average_accuracy(self.accuracy, current_year, self.first_year)

    def update_step(self, current_year: int) -> dict[str, float]:
        """Compute and store all metrics for a training step.

        Args:
            current_year: Current training year.

        Returns:
            Dict with computed metrics.
        """
        bwt = self.compute_bwt(current_year)
        forgetting = self.compute_forgetting(current_year)
        avg_acc = self.compute_avg_accuracy(current_year)

        self.bwt_history.append(bwt)
        self.forgetting_history.append(forgetting)
        self.avg_accuracy_history.append(avg_acc)

        return {
            "bwt": bwt,
            "forgetting": forgetting,
            "avg_accuracy": avg_acc,
        }

    def get_per_year_forgetting(self, current_year: int) -> dict[int, float]:
        """Get forgetting rate for each past year.

        Args:
            current_year: Current training year.

        Returns:
            Dict mapping year -> forgetting rate.
        """
        result = {}
        for y in range(self.first_year, current_year):
            result[y] = compute_forgetting_rate(self.accuracy, y, current_year)
        return result

    def get_accuracy_trajectory(self, test_year: int) -> list[tuple[int, float]]:
        """Get accuracy trajectory for a specific test year over training.

        Args:
            test_year: Year to get trajectory for.

        Returns:
            List of (train_year, accuracy) tuples in chronological order.
        """
        trajectory = []
        for train_year in range(test_year, self.last_year + 1):
            acc = self.accuracy.get((train_year, test_year))
            if acc is not None:
                trajectory.append((train_year, acc))
        return sorted(trajectory, key=lambda x: x[0])

    def get_summary(self) -> dict[str, Any]:
        """Get summary statistics.

        Returns:
            Summary dictionary.
        """
        if not self.accuracy:
            return {"n_measurements": 0}

        train_years = sorted({ty for ty, _ in self.accuracy})
        test_years = sorted({ty for _, ty in self.accuracy})

        return {
            "n_measurements": len(self.accuracy),
            "train_year_range": [min(train_years), max(train_years)],
            "test_year_range": [min(test_years), max(test_years)],
            "final_bwt": self.bwt_history[-1] if self.bwt_history else None,
            "final_forgetting": self.forgetting_history[-1] if self.forgetting_history else None,
            "final_avg_accuracy": self.avg_accuracy_history[-1]
            if self.avg_accuracy_history
            else None,
            "min_bwt": min(self.bwt_history) if self.bwt_history else None,
            "max_forgetting": max(self.forgetting_history) if self.forgetting_history else None,
        }

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-serializable dictionary.

        Returns:
            Full state as dictionary.
        """
        # Convert tuple keys to string for JSON
        accuracy_dict = {f"{k[0]}_{k[1]}": v for k, v in self.accuracy.items()}

        return {
            "accuracy": accuracy_dict,
            "first_year": self.first_year,
            "last_year": self.last_year,
            "bwt_history": self.bwt_history,
            "forgetting_history": self.forgetting_history,
            "avg_accuracy_history": self.avg_accuracy_history,
            "summary": self.get_summary(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TemporalAccuracyMatrix:
        """Create from dictionary.

        Args:
            data: Dictionary from to_dict().

        Returns:
            TemporalAccuracyMatrix instance.
        """
        # Convert string keys back to tuples
        accuracy = {}
        for k, v in data["accuracy"].items():
            parts = k.split("_")
            train_year, test_year = int(parts[0]), int(parts[1])
            accuracy[(train_year, test_year)] = v

        return cls(
            accuracy=accuracy,
            first_year=data.get("first_year", 2001),
            last_year=data.get("last_year", 2017),
            bwt_history=data.get("bwt_history", []),
            forgetting_history=data.get("forgetting_history", []),
            avg_accuracy_history=data.get("avg_accuracy_history", []),
        )

    def save(self, path: str | Path) -> None:
        """Save to JSON file.

        Args:
            path: Output path.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

        logger.info(f"Saved temporal accuracy matrix to {path}")

    @classmethod
    def load(cls, path: str | Path) -> TemporalAccuracyMatrix:
        """Load from JSON file.

        Args:
            path: Input path.

        Returns:
            TemporalAccuracyMatrix instance.
        """
        with open(path) as f:
            data = json.load(f)

        logger.info(f"Loaded temporal accuracy matrix from {path}")
        return cls.from_dict(data)


# =============================================================================
# Per-Project Metrics (CPPR-28)
# =============================================================================


def compute_per_project_accuracy(
    y_true: npt.NDArray[Any],
    y_pred: npt.NDArray[Any],
    project_names: list[str],
) -> dict[str, dict[str, float]]:
    """Compute per-project accuracy and sample counts.

    Args:
        y_true: Ground truth labels (n_samples,).
        y_pred: Predicted labels (n_samples,).
        project_names: List of project names indexed by label.

    Returns:
        Dict mapping project_name -> {accuracy, n_samples, n_correct}.
    """
    from collections import defaultdict

    # Count correct and total per class
    correct_per_class: dict[int, int] = defaultdict(int)
    total_per_class: dict[int, int] = defaultdict(int)

    for true_label, pred_label in zip(y_true, y_pred, strict=True):
        total_per_class[int(true_label)] += 1
        if true_label == pred_label:
            correct_per_class[int(true_label)] += 1

    # Build result dict
    result = {}
    for label_idx, project_name in enumerate(project_names):
        total = total_per_class.get(label_idx, 0)
        correct = correct_per_class.get(label_idx, 0)
        accuracy = correct / total if total > 0 else 0.0
        result[project_name] = {
            "accuracy": accuracy,
            "n_samples": total,
            "n_correct": correct,
        }

    return result


def compute_per_project_forgetting(
    project_accuracies: dict[int, dict[str, dict[str, float]]],
    current_year: int,
    project_names: list[str],
) -> dict[str, dict[str, float]]:
    """Compute per-project forgetting rates.

    Note: This requires per-project accuracies to be tracked at each year.
    If not available, use overall forgetting as proxy.

    Args:
        accuracy_matrix: Overall (train_year, test_year) -> accuracy mapping.
        project_accuracies: Dict mapping year -> project -> {accuracy, ...}.
        current_year: Current training year.
        project_names: List of project names.

    Returns:
        Dict mapping project_name -> {forgetting, peak_accuracy, current_accuracy}.
    """
    result = {}

    for project_name in project_names:
        # Find peak accuracy for this project across all years
        peak_acc = 0.0
        current_acc = 0.0

        for year, project_stats in project_accuracies.items():
            if project_name in project_stats:
                acc = project_stats[project_name]["accuracy"]
                if year <= current_year:
                    peak_acc = max(peak_acc, acc)
                if year == current_year:
                    current_acc = acc

            # Compute forgetting
            forgetting = max(0.0, (peak_acc - current_acc) / peak_acc) if peak_acc > 0 else 0.0

        result[project_name] = {
            "forgetting": forgetting,
            "peak_accuracy": peak_acc,
            "current_accuracy": current_acc,
        }

    return result


# =============================================================================
# Visualization Utilities
# =============================================================================


def create_forgetting_curves_data(
    matrix: TemporalAccuracyMatrix,
    selected_years: list[int] | None = None,
) -> dict[int, list[tuple[int, float]]]:
    """Prepare data for forgetting curve visualization.

    Returns accuracy trajectories for selected test years.

    Args:
        matrix: Temporal accuracy matrix.
        selected_years: Years to include. If None, uses representative sample.

    Returns:
        Dict mapping test_year -> list of (train_year, accuracy) tuples.
    """
    if selected_years is None:
        # Select early, middle, and late years
        all_test_years = sorted({ty for _, ty in matrix.accuracy})
        if len(all_test_years) >= 5:
            selected_years = [
                all_test_years[0],  # First
                all_test_years[len(all_test_years) // 4],  # 25%
                all_test_years[len(all_test_years) // 2],  # Middle
                all_test_years[3 * len(all_test_years) // 4],  # 75%
                all_test_years[-1],  # Last
            ]
        else:
            selected_years = all_test_years

    return {year: matrix.get_accuracy_trajectory(year) for year in selected_years}


def create_bwt_over_time_data(
    matrix: TemporalAccuracyMatrix,
) -> list[tuple[int, float]]:
    """Prepare data for BWT over time visualization.

    Returns:
        List of (year, bwt) tuples in chronological order.
    """
    train_years = sorted({ty for ty, _ in matrix.accuracy})

    # Skip first year (no BWT for first task)
    results = []
    for year in train_years[1:]:
        bwt = matrix.compute_bwt(year)
        results.append((year, bwt))

    return results


# =============================================================================
# CLI Entry Point
# =============================================================================


def main() -> None:
    """CLI entry point for testing metric computation."""
    import argparse

    parser = argparse.ArgumentParser(description="Test continual learning metrics")
    parser.add_argument(
        "--input",
        type=str,
        help="Path to temporal metrics JSON file",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run demo with synthetic data",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    if args.demo:
        # Create synthetic data showing catastrophic forgetting
        print("\n" + "=" * 60)
        print("SYNTHETIC FORGETTING DEMO")
        print("=" * 60)

        matrix = TemporalAccuracyMatrix(first_year=2001, last_year=2005)

        # Simulate training progression with forgetting
        # Year 2001: Train on 2001, test on 2001
        matrix.record(2001, 2001, 0.75)
        print("After 2001: acc[2001,2001] = 0.75")

        # Year 2002: Train on 2002, test on 2001 and 2002
        matrix.record(2002, 2001, 0.60)  # Forgot some of 2001
        matrix.record(2002, 2002, 0.72)
        print("After 2002: acc[2002,2001] = 0.60, acc[2002,2002] = 0.72")

        # Year 2003
        matrix.record(2003, 2001, 0.45)  # More forgetting
        matrix.record(2003, 2002, 0.55)
        matrix.record(2003, 2003, 0.70)

        # Year 2004
        matrix.record(2004, 2001, 0.30)
        matrix.record(2004, 2002, 0.40)
        matrix.record(2004, 2003, 0.50)
        matrix.record(2004, 2004, 0.68)

        # Year 2005
        matrix.record(2005, 2001, 0.20)
        matrix.record(2005, 2002, 0.28)
        matrix.record(2005, 2003, 0.38)
        matrix.record(2005, 2004, 0.52)
        matrix.record(2005, 2005, 0.65)

        print("\n" + "-" * 60)
        print("METRICS BY YEAR:")
        print("-" * 60)

        for year in range(2002, 2006):
            metrics = matrix.update_step(year)
            print(
                f"Year {year}: "
                f"BWT={metrics['bwt']:.3f}, "
                f"Forgetting={metrics['forgetting']:.1%}, "
                f"Avg Acc={metrics['avg_accuracy']:.3f}"
            )

        print("\n" + "-" * 60)
        print("PER-YEAR FORGETTING (at year 2005):")
        print("-" * 60)

        for year, forg in matrix.get_per_year_forgetting(2005).items():
            print(f"  Year {year}: {forg:.1%} forgotten")

        print("\n" + "-" * 60)
        print("SUMMARY:")
        print("-" * 60)
        for k, v in matrix.get_summary().items():
            print(f"  {k}: {v}")

        # Expected BWT at year 2005:
        # BWT = (1/4) * [(0.20-0.75) + (0.28-0.72) + (0.38-0.70) + (0.52-0.68)]
        #     = (1/4) * [-0.55 + -0.44 + -0.32 + -0.16]
        #     = (1/4) * -1.47
        #     = -0.3675
        print("\n" + "-" * 60)
        print("EXPECTED BWT CALCULATION (year 2005):")
        print("-" * 60)
        expected = (-0.55 + -0.44 + -0.32 + -0.16) / 4
        print(f"  Expected: {expected:.4f}")
        print(f"  Computed: {matrix.bwt_history[-1]:.4f}")

    elif args.input:
        matrix = TemporalAccuracyMatrix.load(args.input)
        print("\n" + "=" * 60)
        print("LOADED METRICS SUMMARY")
        print("=" * 60)
        for k, v in matrix.get_summary().items():
            print(f"  {k}: {v}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
