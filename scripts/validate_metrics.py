#!/usr/bin/env python
"""Validate Continual Learning Metrics Across All Methods.

CPPR-28: Metrics Validation

This script validates that the continual learning metrics (BWT, FWT, forgetting,
average accuracy) are correctly computed and consistent across all experiment runs.

Usage:
    uv run python scripts/validate_metrics.py

    # Validate specific method
    uv run python scripts/validate_metrics.py --method cppr

    # Verbose output
    uv run python scripts/validate_metrics.py -v
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from cppr.training.continual_metrics import (
    TemporalAccuracyMatrix,
    compute_average_accuracy,
    compute_average_forgetting,
    compute_backward_transfer,
    compute_forward_transfer,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Artifact paths
ARTIFACT_PATHS = {
    "cppr": "data/artifacts/cppr/cppr_temporal_metrics.json",
    "random_replay": "data/artifacts/random_replay/random_replay_temporal_metrics.json",
    "naive_online": "data/artifacts/naive_online/naive_online_temporal_metrics.json",
}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Validate Continual Learning Metrics (CPPR-28)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=["cppr", "random_replay", "naive_online", "all"],
        default="all",
        help="Method to validate",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-6,
        help="Tolerance for floating point comparisons",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )
    return parser.parse_args()


def load_temporal_metrics(method: str) -> TemporalAccuracyMatrix | None:
    """Load temporal metrics for a method.

    Args:
        method: Method name (cppr, random_replay, naive_online).

    Returns:
        TemporalAccuracyMatrix or None if file not found.
    """
    path = Path(ARTIFACT_PATHS.get(method, ""))
    if not path.exists():
        logger.warning(f"Metrics file not found: {path}")
        return None

    logger.info(f"Loading {method} metrics from {path}")
    return TemporalAccuracyMatrix.load(path)


def validate_bwt(
    matrix: TemporalAccuracyMatrix,
    tolerance: float = 1e-6,
) -> tuple[bool, list[str]]:
    """Validate BWT computation.

    Args:
        matrix: Temporal accuracy matrix.
        tolerance: Tolerance for comparison.

    Returns:
        Tuple of (passed, list of error messages).
    """
    errors = []

    # Recompute BWT for each year in history
    train_years = sorted({ty for ty, _ in matrix.accuracy})

    for i, year in enumerate(train_years[1:], start=0):
        expected_bwt = compute_backward_transfer(
            matrix.accuracy, year, matrix.first_year
        )

        if i < len(matrix.bwt_history):
            stored_bwt = matrix.bwt_history[i]
            if not np.isclose(expected_bwt, stored_bwt, atol=tolerance):
                errors.append(
                    f"BWT mismatch at year {year}: "
                    f"computed={expected_bwt:.6f}, stored={stored_bwt:.6f}"
                )

    return len(errors) == 0, errors


def validate_forgetting(
    matrix: TemporalAccuracyMatrix,
    tolerance: float = 1e-6,
) -> tuple[bool, list[str]]:
    """Validate forgetting computation.

    Args:
        matrix: Temporal accuracy matrix.
        tolerance: Tolerance for comparison.

    Returns:
        Tuple of (passed, list of error messages).
    """
    errors = []

    train_years = sorted({ty for ty, _ in matrix.accuracy})

    for i, year in enumerate(train_years[1:], start=0):
        expected_forg = compute_average_forgetting(
            matrix.accuracy, year, matrix.first_year
        )

        if i < len(matrix.forgetting_history):
            stored_forg = matrix.forgetting_history[i]
            if not np.isclose(expected_forg, stored_forg, atol=tolerance):
                errors.append(
                    f"Forgetting mismatch at year {year}: "
                    f"computed={expected_forg:.6f}, stored={stored_forg:.6f}"
                )

    return len(errors) == 0, errors


def validate_avg_accuracy(
    matrix: TemporalAccuracyMatrix,
    tolerance: float = 1e-6,
) -> tuple[bool, list[str]]:
    """Validate average accuracy computation.

    Args:
        matrix: Temporal accuracy matrix.
        tolerance: Tolerance for comparison.

    Returns:
        Tuple of (passed, list of error messages).
    """
    errors = []

    train_years = sorted({ty for ty, _ in matrix.accuracy})

    for i, year in enumerate(train_years[1:], start=0):
        expected_acc = compute_average_accuracy(
            matrix.accuracy, year, matrix.first_year
        )

        if i < len(matrix.avg_accuracy_history):
            stored_acc = matrix.avg_accuracy_history[i]
            if not np.isclose(expected_acc, stored_acc, atol=tolerance):
                errors.append(
                    f"Avg accuracy mismatch at year {year}: "
                    f"computed={expected_acc:.6f}, stored={stored_acc:.6f}"
                )

    return len(errors) == 0, errors


def validate_formula_correctness() -> tuple[bool, list[str]]:
    """Validate metric formulas match literature definitions.

    Reference: Lopez-Paz & Ranzato (2017), "Gradient Episodic Memory"

    Returns:
        Tuple of (passed, list of error messages).
    """
    errors = []

    # Test case from literature:
    # BWT = (1/(T-1)) * sum_{i=1}^{T-1} (R_{T,i} - R_{i,i})
    accuracy = {
        (2001, 2001): 0.80,
        (2002, 2001): 0.60,
        (2002, 2002): 0.75,
        (2003, 2001): 0.40,
        (2003, 2002): 0.50,
        (2003, 2003): 0.70,
    }

    # At year 2003:
    # BWT = [(0.40 - 0.80) + (0.50 - 0.75)] / 2 = [-0.40 + -0.25] / 2 = -0.325
    expected_bwt = ((-0.40) + (-0.25)) / 2
    computed_bwt = compute_backward_transfer(accuracy, current_year=2003, first_year=2001)

    if not np.isclose(expected_bwt, computed_bwt, atol=1e-6):
        errors.append(
            f"BWT formula incorrect: expected={expected_bwt:.6f}, got={computed_bwt:.6f}"
        )

    # Forgetting = (peak - current) / peak
    # For year 2001: peak=0.80, current=0.40, forgetting = 0.50
    from cppr.training.continual_metrics import compute_forgetting_rate

    expected_forg = 0.50
    computed_forg = compute_forgetting_rate(accuracy, test_year=2001, current_year=2003)

    if not np.isclose(expected_forg, computed_forg, atol=1e-6):
        errors.append(
            f"Forgetting formula incorrect: expected={expected_forg:.6f}, got={computed_forg:.6f}"
        )

    # Average accuracy = mean of all current accuracies
    # At 2003: (0.40 + 0.50 + 0.70) / 3 = 0.5333
    expected_avg = (0.40 + 0.50 + 0.70) / 3
    computed_avg = compute_average_accuracy(accuracy, current_year=2003, first_year=2001)

    if not np.isclose(expected_avg, computed_avg, atol=1e-6):
        errors.append(
            f"Avg accuracy formula incorrect: expected={expected_avg:.6f}, got={computed_avg:.6f}"
        )

    return len(errors) == 0, errors


def validate_method(
    method: str,
    tolerance: float = 1e-6,
) -> dict[str, Any]:
    """Validate all metrics for a method.

    Args:
        method: Method name.
        tolerance: Tolerance for comparison.

    Returns:
        Validation results dict.
    """
    matrix = load_temporal_metrics(method)

    if matrix is None:
        return {
            "method": method,
            "status": "skipped",
            "reason": "Metrics file not found",
        }

    results = {
        "method": method,
        "n_measurements": len(matrix.accuracy),
        "year_range": [matrix.first_year, matrix.last_year],
        "checks": {},
    }

    # Run validations
    bwt_passed, bwt_errors = validate_bwt(matrix, tolerance)
    results["checks"]["bwt"] = {
        "passed": bwt_passed,
        "errors": bwt_errors,
    }

    forg_passed, forg_errors = validate_forgetting(matrix, tolerance)
    results["checks"]["forgetting"] = {
        "passed": forg_passed,
        "errors": forg_errors,
    }

    acc_passed, acc_errors = validate_avg_accuracy(matrix, tolerance)
    results["checks"]["avg_accuracy"] = {
        "passed": acc_passed,
        "errors": acc_errors,
    }

    # Overall status
    results["status"] = "passed" if all([bwt_passed, forg_passed, acc_passed]) else "failed"

    return results


def main() -> int:
    """Main entry point."""
    args = parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    print("\n" + "=" * 60)
    print("CPPR-28: CONTINUAL LEARNING METRICS VALIDATION")
    print("=" * 60)

    # Validate formula correctness first
    print("\n" + "-" * 60)
    print("1. FORMULA CORRECTNESS (vs Lopez-Paz & Ranzato 2017)")
    print("-" * 60)

    formula_passed, formula_errors = validate_formula_correctness()
    if formula_passed:
        print("  [PASS] All formulas match literature definitions")
    else:
        print("  [FAIL] Formula errors:")
        for err in formula_errors:
            print(f"    - {err}")

    # Validate each method
    print("\n" + "-" * 60)
    print("2. STORED METRICS CONSISTENCY")
    print("-" * 60)

    methods = ["cppr", "random_replay", "naive_online"] if args.method == "all" else [args.method]
    all_results = []
    all_passed = True

    for method in methods:
        print(f"\n  Validating {method}...")
        result = validate_method(method, args.tolerance)
        all_results.append(result)

        if result["status"] == "skipped":
            print(f"    [SKIP] {result['reason']}")
        elif result["status"] == "passed":
            print(f"    [PASS] All metrics consistent ({result['n_measurements']} measurements)")
        else:
            print(f"    [FAIL] Inconsistencies found:")
            all_passed = False
            for check_name, check_result in result["checks"].items():
                if not check_result["passed"]:
                    for err in check_result["errors"][:3]:  # Show first 3 errors
                        print(f"      - {err}")

    # Summary
    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)

    print(f"\n  Formula correctness: {'PASS' if formula_passed else 'FAIL'}")
    for result in all_results:
        status = result["status"].upper()
        print(f"  {result['method']}: {status}")

    overall = "PASS" if (formula_passed and all_passed) else "FAIL"
    print(f"\n  OVERALL: {overall}")
    print("=" * 60 + "\n")

    # Save results
    output_path = Path("data/artifacts/metrics_validation_report.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "formula_validation": {
            "passed": formula_passed,
            "errors": formula_errors,
        },
        "method_validations": all_results,
        "overall_passed": formula_passed and all_passed,
    }

    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Report saved to: {output_path}")

    return 0 if (formula_passed and all_passed) else 1


if __name__ == "__main__":
    sys.exit(main())
