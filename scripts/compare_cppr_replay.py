#!/usr/bin/env python
"""Compare CPPR vs Random Replay Results.

CPPR-27: Generate comparison analysis between CPPR and Random Replay baseline.

This script:
1. Loads results from both methods
2. Computes improvement deltas
3. Generates comparison visualizations
4. Outputs summary table

Usage:
    uv run python scripts/compare_cppr_replay.py

    # Custom paths
    uv run python scripts/compare_cppr_replay.py \
        --cppr-results data/artifacts/cppr/cppr_results.json \
        --replay-results data/artifacts/random_replay/replay_v2_results.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


# Default paths
DEFAULT_CPPR_RESULTS = "data/artifacts/cppr/cppr_results.json"
DEFAULT_REPLAY_RESULTS = "data/artifacts/random_replay/replay_v2_results.json"
DEFAULT_CPPR_METRICS = "data/artifacts/cppr/cppr_temporal_metrics.json"
DEFAULT_REPLAY_METRICS = "data/artifacts/random_replay/replay_v2_temporal_metrics.json"
DEFAULT_OUTPUT_DIR = "reports/figures/cppr"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Compare CPPR vs Random Replay (CPPR-27)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--cppr-results",
        type=str,
        default=DEFAULT_CPPR_RESULTS,
        help="Path to CPPR results JSON",
    )
    parser.add_argument(
        "--replay-results",
        type=str,
        default=DEFAULT_REPLAY_RESULTS,
        help="Path to Random Replay results JSON",
    )
    parser.add_argument(
        "--cppr-metrics",
        type=str,
        default=DEFAULT_CPPR_METRICS,
        help="Path to CPPR temporal metrics JSON",
    )
    parser.add_argument(
        "--replay-metrics",
        type=str,
        default=DEFAULT_REPLAY_METRICS,
        help="Path to Random Replay temporal metrics JSON",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to save comparison figures",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating plots",
    )

    return parser.parse_args()


def load_results(path: str | Path) -> dict[str, Any]:
    """Load results from JSON file."""
    with open(path) as f:
        return json.load(f)


def compute_improvement(cppr_val: float, replay_val: float, higher_better: bool = True) -> dict[str, Any]:
    """Compute improvement metrics.

    Args:
        cppr_val: CPPR value.
        replay_val: Random Replay value.
        higher_better: If True, higher values are better.

    Returns:
        Dictionary with delta, pct_change, and improved flag.
    """
    delta = cppr_val - replay_val

    if replay_val != 0:
        pct_change = (delta / abs(replay_val)) * 100
    else:
        pct_change = float('inf') if delta > 0 else 0.0

    improved = delta > 0 if higher_better else delta < 0

    return {
        "cppr": cppr_val,
        "replay": replay_val,
        "delta": delta,
        "pct_change": pct_change,
        "improved": improved,
    }


def create_comparison_table(cppr: dict[str, Any], replay: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Create comparison table between methods.

    Args:
        cppr: CPPR results dictionary.
        replay: Random Replay results dictionary.

    Returns:
        Dictionary with comparison metrics.
    """
    comparison = {}

    # Get summary values
    cppr_summary = cppr.get("summary", {})
    replay_summary = replay.get("summary", {})

    # Accuracy (higher is better)
    comparison["accuracy"] = compute_improvement(
        cppr_summary.get("final_avg_accuracy", 0.0),
        replay_summary.get("final_avg_accuracy", 0.0),
        higher_better=True,
    )

    # BWT (higher is better, less negative is better)
    comparison["bwt"] = compute_improvement(
        cppr_summary.get("final_bwt", 0.0),
        replay_summary.get("final_bwt", 0.0),
        higher_better=True,
    )

    # FWT (higher is better)
    comparison["fwt"] = compute_improvement(
        cppr.get("final_fwt", 0.0),
        replay.get("final_fwt", 0.0),
        higher_better=True,
    )

    # Forgetting (lower is better)
    comparison["forgetting"] = compute_improvement(
        cppr_summary.get("final_forgetting", 0.0),
        replay_summary.get("final_forgetting", 0.0),
        higher_better=False,
    )

    return comparison


def print_comparison_table(comparison: dict[str, dict[str, Any]]) -> None:
    """Print formatted comparison table."""
    print("\n" + "=" * 80)
    print("CPPR vs RANDOM REPLAY - COMPARISON SUMMARY")
    print("=" * 80)

    header = f"{'Metric':<15} | {'CPPR':>10} | {'Replay':>10} | {'Delta':>10} | {'% Change':>10} | {'Result':>8}"
    print(header)
    print("-" * 80)

    for metric, values in comparison.items():
        cppr_val = values["cppr"]
        replay_val = values["replay"]
        delta = values["delta"]
        pct = values["pct_change"]
        improved = values["improved"]

        # Format based on metric type
        if metric == "forgetting":
            cppr_str = f"{cppr_val:.1%}"
            replay_str = f"{replay_val:.1%}"
            delta_str = f"{delta:.1%}"
        elif metric == "accuracy":
            cppr_str = f"{cppr_val:.1%}"
            replay_str = f"{replay_val:.1%}"
            delta_str = f"{delta:+.2%}"
        else:
            cppr_str = f"{cppr_val:.4f}"
            replay_str = f"{replay_val:.4f}"
            delta_str = f"{delta:+.4f}"

        result = "✅ Better" if improved else "❌ Worse"
        if abs(delta) < 1e-6:
            result = "➡️ Same"

        pct_str = f"{pct:+.1f}%" if abs(pct) < float('inf') else "N/A"

        print(f"{metric:<15} | {cppr_str:>10} | {replay_str:>10} | {delta_str:>10} | {pct_str:>10} | {result:>8}")

    print("=" * 80)


def create_accuracy_over_time_plot(
    cppr_metrics: dict[str, Any],
    replay_metrics: dict[str, Any],
    output_path: Path,
) -> None:
    """Create accuracy over time comparison plot.

    Args:
        cppr_metrics: CPPR temporal metrics.
        replay_metrics: Random Replay temporal metrics.
        output_path: Path to save the plot.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skipping plots")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Average accuracy over training
    ax1 = axes[0]

    cppr_acc = cppr_metrics.get("avg_accuracy_history", [])
    replay_acc = replay_metrics.get("avg_accuracy_history", [])

    # Infer years from history length
    cppr_years = list(range(len(cppr_acc)))
    replay_years = list(range(len(replay_acc)))

    if cppr_acc:
        ax1.plot(cppr_years, cppr_acc, "b-o", label="CPPR", linewidth=2, markersize=6)
    if replay_acc:
        ax1.plot(replay_years, replay_acc, "r--s", label="Random Replay", linewidth=2, markersize=6)

    ax1.set_xlabel("Task Index", fontsize=12)
    ax1.set_ylabel("Average Accuracy", fontsize=12)
    ax1.set_title("Average Accuracy Over Time", fontsize=14)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 1)

    # Plot 2: BWT over training
    ax2 = axes[1]

    cppr_bwt = cppr_metrics.get("bwt_history", [])
    replay_bwt = replay_metrics.get("bwt_history", [])

    if cppr_bwt:
        ax2.plot(range(len(cppr_bwt)), cppr_bwt, "b-o", label="CPPR", linewidth=2, markersize=6)
    if replay_bwt:
        ax2.plot(range(len(replay_bwt)), replay_bwt, "r--s", label="Random Replay", linewidth=2, markersize=6)

    ax2.axhline(y=0, color="gray", linestyle="-", linewidth=1)
    ax2.set_xlabel("Task Index", fontsize=12)
    ax2.set_ylabel("Backward Transfer (BWT)", fontsize=12)
    ax2.set_title("BWT Over Time (Higher = Less Forgetting)", fontsize=14)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Saved accuracy comparison plot to {output_path}")


def create_forgetting_comparison_plot(
    cppr: dict[str, Any],
    replay: dict[str, Any],
    output_path: Path,
) -> None:
    """Create forgetting rate comparison bar chart.

    Args:
        cppr: CPPR results dictionary.
        replay: Random Replay results dictionary.
        output_path: Path to save the plot.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Plot 1: Per-year forgetting comparison
    ax1 = axes[0]

    cppr_forgetting = cppr.get("per_year_forgetting", {})
    replay_forgetting = replay.get("per_year_forgetting", {})

    years = sorted(set(cppr_forgetting.keys()) | set(replay_forgetting.keys()))

    if years:
        x = np.arange(len(years))
        width = 0.35

        cppr_vals = [cppr_forgetting.get(y, 0) for y in years]
        replay_vals = [replay_forgetting.get(y, 0) for y in years]

        ax1.bar(x - width/2, cppr_vals, width, label="CPPR", color="steelblue")
        ax1.bar(x + width/2, replay_vals, width, label="Random Replay", color="coral")

        ax1.set_xlabel("Year", fontsize=12)
        ax1.set_ylabel("Forgetting Rate", fontsize=12)
        ax1.set_title("Per-Year Forgetting", fontsize=14)
        ax1.set_xticks(x)
        ax1.set_xticklabels(years, rotation=45)
        ax1.legend()
        ax1.grid(True, alpha=0.3, axis="y")

    # Plot 2: Summary metrics comparison
    ax2 = axes[1]

    metrics = ["Accuracy", "BWT", "Forgetting"]
    cppr_vals = [
        cppr.get("summary", {}).get("final_avg_accuracy", 0),
        cppr.get("summary", {}).get("final_bwt", 0),
        cppr.get("summary", {}).get("final_forgetting", 0),
    ]
    replay_vals = [
        replay.get("summary", {}).get("final_avg_accuracy", 0),
        replay.get("summary", {}).get("final_bwt", 0),
        replay.get("summary", {}).get("final_forgetting", 0),
    ]

    x = np.arange(len(metrics))
    width = 0.35

    ax2.bar(x - width/2, cppr_vals, width, label="CPPR", color="steelblue")
    ax2.bar(x + width/2, replay_vals, width, label="Random Replay", color="coral")

    ax2.set_xlabel("Metric", fontsize=12)
    ax2.set_ylabel("Value", fontsize=12)
    ax2.set_title("Final Metrics Comparison", fontsize=14)
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics)
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Saved forgetting comparison plot to {output_path}")


def save_comparison_report(
    comparison: dict[str, dict[str, Any]],
    cppr: dict[str, Any],
    replay: dict[str, Any],
    output_path: Path,
) -> None:
    """Save comparison report as JSON.

    Args:
        comparison: Comparison table dictionary.
        cppr: CPPR results.
        replay: Random Replay results.
        output_path: Path to save the report.
    """
    report = {
        "comparison": comparison,
        "cppr_config": cppr.get("config", {}),
        "replay_config": replay.get("config", {}),
        "cppr_temporal_range": cppr.get("temporal_range", {}),
        "replay_temporal_range": replay.get("temporal_range", {}),
        "overall_improvement": all(
            m["improved"] or abs(m["delta"]) < 1e-6
            for m in comparison.values()
        ),
        "recommendation": (
            "CPPR shows improvement over Random Replay. Proceed to ablation studies."
            if comparison["accuracy"]["improved"]
            else "CPPR does not improve over Random Replay. Consider adjusting beta or debugging."
        ),
    }

    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"Saved comparison report to {output_path}")


def main() -> int:
    """Main entry point."""
    args = parse_args()

    # Check if files exist
    cppr_path = Path(args.cppr_results)
    replay_path = Path(args.replay_results)

    if not cppr_path.exists():
        print(f"Error: CPPR results not found at {cppr_path}")
        print("Run 'uv run python scripts/train_cppr.py' first")
        return 1

    if not replay_path.exists():
        print(f"Error: Random Replay results not found at {replay_path}")
        print("Expected at {replay_path}")
        # Try alternate path
        alt_path = Path("data/artifacts/random_replay/random_replay_results.json")
        if alt_path.exists():
            replay_path = alt_path
            print(f"Found results at {alt_path}")
        else:
            return 1

    # Load results
    print("Loading results...")
    cppr = load_results(cppr_path)
    replay = load_results(replay_path)

    print(f"CPPR: {cppr.get('temporal_range', {}).get('n_tasks', 'N/A')} tasks, beta={cppr.get('config', {}).get('beta', 'N/A')}")
    print(f"Replay: {replay.get('temporal_range', {}).get('n_tasks', 'N/A')} tasks")

    # Create comparison table
    comparison = create_comparison_table(cppr, replay)

    # Print table
    print_comparison_table(comparison)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate plots
    if not args.no_plots:
        # Load temporal metrics if available
        cppr_metrics_path = Path(args.cppr_metrics)
        replay_metrics_path = Path(args.replay_metrics)

        # Try alternate replay metrics path
        if not replay_metrics_path.exists():
            alt_metrics = Path("data/artifacts/random_replay/random_replay_temporal_metrics.json")
            if alt_metrics.exists():
                replay_metrics_path = alt_metrics

        if cppr_metrics_path.exists() and replay_metrics_path.exists():
            cppr_metrics = load_results(cppr_metrics_path)
            replay_metrics = load_results(replay_metrics_path)

            create_accuracy_over_time_plot(
                cppr_metrics, replay_metrics,
                output_dir / "cppr_vs_replay_accuracy.png"
            )

        create_forgetting_comparison_plot(
            cppr, replay,
            output_dir / "cppr_vs_replay_forgetting.png"
        )

    # Save report
    save_comparison_report(
        comparison, cppr, replay,
        output_dir / "cppr_vs_replay_comparison.json"
    )

    # Final verdict
    print("\n" + "=" * 80)
    print("VERDICT")
    print("=" * 80)

    acc_improved = comparison["accuracy"]["improved"]
    bwt_improved = comparison["bwt"]["improved"]

    if acc_improved and bwt_improved:
        print("✅ CPPR IMPROVES OVER RANDOM REPLAY")
        print("   Proceed to EPIC-6 for ablation studies and hyperparameter tuning.")
    elif acc_improved:
        print("⚠️ CPPR IMPROVES ACCURACY BUT NOT BWT")
        print("   Consider adjusting beta or temperature parameters.")
    elif bwt_improved:
        print("⚠️ CPPR IMPROVES BWT BUT NOT ACCURACY")
        print("   May need more training epochs or different beta.")
    else:
        print("❌ CPPR DOES NOT IMPROVE OVER RANDOM REPLAY")
        print("   Debug: check similarity distributions, try different beta values.")
        print("   Contingency: frame as characterization study.")

    print("=" * 80 + "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
