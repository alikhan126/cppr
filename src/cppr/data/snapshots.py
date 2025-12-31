"""Temporal repository snapshots for CPPR.

This module creates temporal snapshots of the repository state,
capturing label distributions and evolution over time.

Usage (CLI):
    uv run python -m cppr.data.snapshots \\
        --input data/processed/train.parquet \\
        --output-dir data/snapshots \\
        --frequency monthly

This module is invoked as part of the DVC pipeline (see dvc.yaml).
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from loguru import logger


def create_snapshots(
    df: pd.DataFrame,
    frequency: str = "monthly",
    date_column: str = "created_at",
    label_column: str = "routing_label",
) -> list[dict[str, Any]]:
    """Create temporal snapshots of repository state.

    Args:
        df: DataFrame with issues.
        frequency: Snapshot frequency ('monthly', 'quarterly', 'yearly').
        date_column: Name of date column.
        label_column: Name of label column.

    Returns:
        List of snapshot dictionaries.
    """
    # Ensure date column is datetime
    df = df.copy()
    df[date_column] = pd.to_datetime(df[date_column])

    # Determine period frequency
    freq_map = {
        "monthly": "ME",
        "quarterly": "QE",
        "yearly": "YE",
    }
    period_freq = freq_map.get(frequency, "ME")

    # Group by period
    df["period"] = df[date_column].dt.to_period(period_freq[0])

    snapshots = []
    cumulative_issues: list[dict[str, Any]] = []

    for period in sorted(df["period"].unique()):
        # Get issues up to this period
        period_end = period.to_timestamp(how="end")
        mask = df[date_column] <= period_end
        cumulative_df = df[mask]

        # Calculate label distribution
        label_counts = Counter(cumulative_df[label_column])

        snapshot = {
            "timestamp": period_end.isoformat(),
            "period": str(period),
            "total_issues": len(cumulative_df),
            "new_issues": len(df[df["period"] == period]),
            "num_labels": len(label_counts),
            "label_distribution": dict(label_counts),
            "active_labels": list(label_counts.keys()),
        }
        snapshots.append(snapshot)
        cumulative_issues.extend(df[df["period"] == period].to_dict("records"))

    logger.info(f"Created {len(snapshots)} snapshots at {frequency} frequency")

    return snapshots


def compute_drift_metrics(snapshots: list[dict[str, Any]]) -> pd.DataFrame:
    """Compute drift metrics between consecutive snapshots.

    Args:
        snapshots: List of snapshot dictionaries.

    Returns:
        DataFrame with drift metrics.
    """
    metrics = []

    for i in range(1, len(snapshots)):
        prev = snapshots[i - 1]
        curr = snapshots[i]

        prev_dist = prev["label_distribution"]
        curr_dist = curr["label_distribution"]

        # Calculate label changes
        prev_labels = set(prev_dist.keys())
        curr_labels = set(curr_dist.keys())

        new_labels = curr_labels - prev_labels
        removed_labels = prev_labels - curr_labels

        # Calculate distribution shift (simple KL-like metric)
        all_labels = prev_labels | curr_labels
        total_prev = sum(prev_dist.values()) or 1
        total_curr = sum(curr_dist.values()) or 1

        shift = 0.0
        for label in all_labels:
            p_prev = prev_dist.get(label, 0) / total_prev
            p_curr = curr_dist.get(label, 0) / total_curr
            shift += abs(p_curr - p_prev)

        metrics.append(
            {
                "period": curr["period"],
                "total_issues": curr["total_issues"],
                "new_issues": curr["new_issues"],
                "num_labels": curr["num_labels"],
                "new_labels": len(new_labels),
                "removed_labels": len(removed_labels),
                "distribution_shift": shift,
            }
        )

    return pd.DataFrame(metrics)


def main() -> None:
    """Main entry point for snapshot creation."""
    parser = argparse.ArgumentParser(description="Create temporal snapshots")
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input parquet file with issues",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Output directory for snapshots",
    )
    parser.add_argument(
        "--frequency",
        type=str,
        default="monthly",
        choices=["monthly", "quarterly", "yearly"],
        help="Snapshot frequency",
    )
    parser.add_argument(
        "--date-column",
        type=str,
        default="created_at",
        help="Name of date column",
    )
    parser.add_argument(
        "--label-column",
        type=str,
        default="routing_label",
        help="Name of label column",
    )
    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    logger.info(f"Loading data from {args.input}")
    df = pd.read_parquet(args.input)

    # Create snapshots
    snapshots = create_snapshots(
        df,
        frequency=args.frequency,
        date_column=args.date_column,
        label_column=args.label_column,
    )

    # Compute drift metrics
    drift_df = compute_drift_metrics(snapshots)

    # Save outputs
    snapshots_path = output_dir / "snapshots.json"
    drift_path = output_dir / "drift_metrics.csv"
    summary_path = output_dir / "summary.json"

    with open(snapshots_path, "w") as f:
        json.dump(snapshots, f, indent=2, default=str)

    drift_df.to_csv(drift_path, index=False)

    summary = {
        "frequency": args.frequency,
        "num_snapshots": len(snapshots),
        "date_range": {
            "start": snapshots[0]["timestamp"] if snapshots else None,
            "end": snapshots[-1]["timestamp"] if snapshots else None,
        },
        "total_issues": snapshots[-1]["total_issues"] if snapshots else 0,
        "total_labels": snapshots[-1]["num_labels"] if snapshots else 0,
    }

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Saved snapshots to {snapshots_path}")
    logger.info(f"Saved drift metrics to {drift_path}")
    logger.info(f"Saved summary to {summary_path}")

    # Print summary
    print("\nSnapshot Summary:")
    print(f"  Snapshots created: {len(snapshots)}")
    print(f"  Frequency: {args.frequency}")
    if snapshots:
        print(f"  Date range: {snapshots[0]['period']} to {snapshots[-1]['period']}")
        print(f"  Total issues: {snapshots[-1]['total_issues']}")
        print(f"  Final label count: {snapshots[-1]['num_labels']}")


if __name__ == "__main__":
    main()
