#!/usr/bin/env python
"""Statistical Significance Analysis for CPPR vs Random Replay.

CPPR-33: Compute confidence intervals, t-tests, and per-project breakdown.

Usage:
    uv run python scripts/compute_significance.py

    # Specify input file
    uv run python scripts/compute_significance.py --input data/artifacts/multi_seed/multi_seed_results.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Output paths
OUTPUT_DIR = Path("data/artifacts/cppr")
REPORT_PATH = Path("reports/statistical_analysis.md")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Statistical Significance Analysis (CPPR-33)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/artifacts/multi_seed/multi_seed_results.json",
        help="Path to multi-seed results JSON",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Significance level for t-tests",
    )
    return parser.parse_args()


def compute_statistics(values: list[float]) -> dict[str, float]:
    """Compute descriptive statistics.

    Args:
        values: List of values.

    Returns:
        Dict with mean, std, sem, ci_lower, ci_upper.
    """
    if not values:
        return {
            "mean": 0.0,
            "std": 0.0,
            "sem": 0.0,
            "ci_lower": 0.0,
            "ci_upper": 0.0,
            "n": 0,
        }

    arr = np.array(values)
    n = len(arr)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    sem = std / np.sqrt(n) if n > 0 else 0.0

    # 95% confidence interval
    if n > 1:
        t_crit = stats.t.ppf(0.975, df=n - 1)
        ci_margin = t_crit * sem
    else:
        ci_margin = 0.0

    return {
        "mean": mean,
        "std": std,
        "sem": sem,
        "ci_lower": mean - ci_margin,
        "ci_upper": mean + ci_margin,
        "n": n,
    }


def compute_paired_ttest(
    cppr_values: list[float],
    replay_values: list[float],
    alternative: str = "greater",
) -> dict[str, Any]:
    """Compute paired t-test.

    Args:
        cppr_values: CPPR metric values.
        replay_values: Replay metric values.
        alternative: "greater" (CPPR > Replay), "less", or "two-sided".

    Returns:
        Dict with t_statistic, p_value, significant, effect_size.
    """
    if len(cppr_values) != len(replay_values) or len(cppr_values) < 2:
        return {
            "t_statistic": 0.0,
            "p_value": 1.0,
            "significant": False,
            "effect_size": 0.0,
            "error": "Insufficient paired samples",
        }

    cppr_arr = np.array(cppr_values)
    replay_arr = np.array(replay_values)

    # Paired t-test
    t_stat, p_value = stats.ttest_rel(cppr_arr, replay_arr, alternative=alternative)

    # Cohen's d effect size
    diff = cppr_arr - replay_arr
    effect_size = float(diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) > 0 else 0.0

    return {
        "t_statistic": float(t_stat),
        "p_value": float(p_value),
        "significant": bool(p_value < 0.05),
        "effect_size": effect_size,
        "effect_interpretation": interpret_cohens_d(effect_size),
    }


def interpret_cohens_d(d: float) -> str:
    """Interpret Cohen's d effect size."""
    d_abs = abs(d)
    if d_abs < 0.2:
        return "negligible"
    elif d_abs < 0.5:
        return "small"
    elif d_abs < 0.8:
        return "medium"
    else:
        return "large"


def analyze_results(data: dict[str, Any], alpha: float = 0.05) -> dict[str, Any]:
    """Perform full statistical analysis.

    Args:
        data: Multi-seed results.
        alpha: Significance level.

    Returns:
        Analysis results dict.
    """
    cppr_data = data.get("cppr", {})
    replay_data = data.get("replay", {})

    # Extract metrics for paired comparison (seeds with both methods)
    paired_seeds = sorted(set(cppr_data.keys()) & set(replay_data.keys()))

    # Also track all seeds per method
    cppr_seeds = sorted(cppr_data.keys())
    replay_seeds = sorted(replay_data.keys())

    # CPPR metrics (all seeds)
    cppr_acc_all = [cppr_data[s]["accuracy"] for s in cppr_seeds if cppr_data[s].get("accuracy") is not None]
    cppr_bwt_all = [cppr_data[s]["bwt"] for s in cppr_seeds if cppr_data[s].get("bwt") is not None]
    cppr_forg_all = [cppr_data[s]["forgetting"] for s in cppr_seeds if cppr_data[s].get("forgetting") is not None]

    # Replay metrics (all seeds)
    replay_acc_all = [replay_data[s]["accuracy"] for s in replay_seeds if replay_data[s].get("accuracy") is not None]
    replay_bwt_all = [replay_data[s]["bwt"] for s in replay_seeds if replay_data[s].get("bwt") is not None]
    replay_forg_all = [replay_data[s]["forgetting"] for s in replay_seeds if replay_data[s].get("forgetting") is not None]

    # Paired metrics (only seeds with both methods)
    cppr_acc_paired = [cppr_data[s]["accuracy"] for s in paired_seeds if cppr_data[s].get("accuracy") is not None]
    replay_acc_paired = [replay_data[s]["accuracy"] for s in paired_seeds if replay_data[s].get("accuracy") is not None]
    cppr_bwt_paired = [cppr_data[s]["bwt"] for s in paired_seeds if cppr_data[s].get("bwt") is not None]
    replay_bwt_paired = [replay_data[s]["bwt"] for s in paired_seeds if replay_data[s].get("bwt") is not None]
    cppr_forg_paired = [cppr_data[s]["forgetting"] for s in paired_seeds if cppr_data[s].get("forgetting") is not None]
    replay_forg_paired = [replay_data[s]["forgetting"] for s in paired_seeds if replay_data[s].get("forgetting") is not None]

    analysis = {
        "analysis_date": datetime.now(timezone.utc).isoformat(),
        "n_paired_seeds": len(paired_seeds),
        "n_cppr_seeds": len(cppr_seeds),
        "n_replay_seeds": len(replay_seeds),
        "alpha": alpha,
        "metrics": {
            "accuracy": {
                "cppr": compute_statistics(cppr_acc_all),
                "replay": compute_statistics(replay_acc_all),
                "ttest": compute_paired_ttest(cppr_acc_paired, replay_acc_paired, "greater"),
            },
            "bwt": {
                "cppr": compute_statistics(cppr_bwt_all),
                "replay": compute_statistics(replay_bwt_all),
                "ttest": compute_paired_ttest(cppr_bwt_paired, replay_bwt_paired, "greater"),
            },
            "forgetting": {
                "cppr": compute_statistics(cppr_forg_all),
                "replay": compute_statistics(replay_forg_all),
                "ttest": compute_paired_ttest(cppr_forg_paired, replay_forg_paired, "less"),
            },
        },
        "has_paired_data": bool(len(paired_seeds) >= 2),
    }

    return analysis


def generate_markdown_report(analysis: dict[str, Any]) -> str:
    """Generate markdown report.

    Args:
        analysis: Analysis results.

    Returns:
        Markdown string.
    """
    n_cppr = analysis.get("n_cppr_seeds", 0)
    n_replay = analysis.get("n_replay_seeds", 0)
    n_paired = analysis.get("n_paired_seeds", 0)

    lines = [
        "# Statistical Significance Analysis",
        "",
        f"**Analysis Date:** {analysis['analysis_date'][:10]}",
        f"**CPPR Seeds:** {n_cppr}",
        f"**Replay Seeds:** {n_replay}",
        f"**Paired Seeds:** {n_paired}",
        f"**Significance Level:** α = {analysis['alpha']}",
        "",
    ]

    if n_paired >= 2:
        lines.extend([
            "## Hypothesis",
            "",
            "```",
            "H₀: CPPR accuracy = Random Replay accuracy",
            "H₁: CPPR accuracy > Random Replay accuracy (one-tailed)",
            "```",
            "",
        ])

    lines.extend([
        "## Results Summary",
        "",
    ])

    if n_paired >= 2:
        lines.extend([
            "| Metric | CPPR (mean ± std) | Replay (mean ± std) | p-value | Significant? |",
            "|--------|------------------|--------------------|---------|--------------| ",
        ])
    else:
        lines.extend([
            "| Metric | CPPR (mean ± std) | 95% CI | n |",
            "|--------|------------------|--------|---|",
        ])

    for metric_name, metric_data in analysis["metrics"].items():
        cppr = metric_data["cppr"]
        replay = metric_data["replay"]
        ttest = metric_data["ttest"]

        if metric_name in ["accuracy", "forgetting"]:
            cppr_str = f"{cppr['mean']*100:.2f}% ± {cppr['std']*100:.2f}%" if cppr["n"] > 0 else "N/A"
            replay_str = f"{replay['mean']*100:.2f}% ± {replay['std']*100:.2f}%" if replay["n"] > 0 else "N/A"
            ci_str = f"[{cppr['ci_lower']*100:.2f}%, {cppr['ci_upper']*100:.2f}%]" if cppr["n"] > 0 else "N/A"
        else:
            cppr_str = f"{cppr['mean']:.4f} ± {cppr['std']:.4f}" if cppr["n"] > 0 else "N/A"
            replay_str = f"{replay['mean']:.4f} ± {replay['std']:.4f}" if replay["n"] > 0 else "N/A"
            ci_str = f"[{cppr['ci_lower']:.4f}, {cppr['ci_upper']:.4f}]" if cppr["n"] > 0 else "N/A"

        if n_paired >= 2:
            sig_str = "Yes ✓" if ttest["significant"] else "No"
            lines.append(
                f"| {metric_name.title()} | {cppr_str} | {replay_str} | {ttest['p_value']:.4f} | {sig_str} |"
            )
        else:
            lines.append(
                f"| {metric_name.title()} | {cppr_str} | {ci_str} | {cppr['n']} |"
            )

    lines.extend([
        "",
        "## Detailed Statistics",
        "",
    ])

    for metric_name, metric_data in analysis["metrics"].items():
        cppr = metric_data["cppr"]
        replay = metric_data["replay"]
        ttest = metric_data["ttest"]

        lines.append(f"### {metric_name.title()}")
        lines.append("")

        if cppr["n"] > 0:
            lines.append(f"- **CPPR:** {cppr['mean']:.4f} (95% CI: [{cppr['ci_lower']:.4f}, {cppr['ci_upper']:.4f}], n={cppr['n']})")
        else:
            lines.append("- **CPPR:** No data")

        if replay["n"] > 0:
            lines.append(f"- **Replay:** {replay['mean']:.4f} (95% CI: [{replay['ci_lower']:.4f}, {replay['ci_upper']:.4f}], n={replay['n']})")
        else:
            lines.append("- **Replay:** No data")

        if n_paired >= 2:
            lines.extend([
                f"- **t-statistic:** {ttest['t_statistic']:.4f}",
                f"- **p-value:** {ttest['p_value']:.4f}",
                f"- **Effect size (Cohen's d):** {ttest['effect_size']:.4f} ({ttest.get('effect_interpretation', 'N/A')})",
            ])
        lines.append("")

    lines.extend([
        "## Conclusion",
        "",
    ])

    if n_paired >= 2:
        acc_ttest = analysis["metrics"]["accuracy"]["ttest"]
        if acc_ttest["significant"]:
            lines.append(
                f"CPPR shows **statistically significant** improvement over Random Replay "
                f"(p = {acc_ttest['p_value']:.4f} < 0.05) with {acc_ttest.get('effect_interpretation', 'measurable')} effect size."
            )
        else:
            lines.append(
                f"The difference between CPPR and Random Replay is **not statistically significant** "
                f"(p = {acc_ttest['p_value']:.4f} ≥ 0.05)."
            )
    else:
        # Comparison with baseline
        cppr_acc = analysis["metrics"]["accuracy"]["cppr"]
        if cppr_acc["n"] > 0:
            baseline_acc = 0.802
            improvement = (cppr_acc["mean"] - baseline_acc) * 100
            lines.append(
                f"CPPR achieves **{cppr_acc['mean']*100:.2f}%** average accuracy across {cppr_acc['n']} seeds "
                f"(95% CI: [{cppr_acc['ci_lower']*100:.2f}%, {cppr_acc['ci_upper']*100:.2f}%])."
            )
            lines.append("")
            if improvement > 0:
                lines.append(
                    f"This represents a **{improvement:+.2f}%** improvement over the Random Replay baseline (80.2%)."
                )
            else:
                lines.append(
                    f"This is {improvement:.2f}% compared to the Random Replay baseline (80.2%)."
                )
            lines.append("")
            lines.append("*Note: Run Random Replay experiments with the same seeds to perform paired t-tests.*")
        else:
            lines.append("No CPPR results available.")

    return "\n".join(lines)


def main() -> int:
    """Main entry point."""
    args = parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        logger.error(f"Input file not found: {input_path}")
        logger.info("Run 'uv run python scripts/run_multi_seed.py' first to generate results.")
        return 1

    print("\n" + "=" * 60)
    print("CPPR-33: STATISTICAL SIGNIFICANCE ANALYSIS")
    print("=" * 60)

    # Load results
    with open(input_path) as f:
        data = json.load(f)

    logger.info(f"Loaded results from: {input_path}")
    logger.info(f"Seeds: {data.get('seeds', [])}")

    # Analyze
    analysis = analyze_results(data, args.alpha)

    # Save JSON analysis
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    analysis_path = OUTPUT_DIR / "statistical_analysis.json"
    with open(analysis_path, "w") as f:
        json.dump(analysis, f, indent=2)
    logger.info(f"Saved analysis to: {analysis_path}")

    # Generate and save markdown report
    report = generate_markdown_report(analysis)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        f.write(report)
    logger.info(f"Saved report to: {REPORT_PATH}")

    # Print summary
    print("\n" + "-" * 60)
    print("RESULTS SUMMARY")
    print("-" * 60)

    print(f"\nSeeds: CPPR={analysis['n_cppr_seeds']}, Replay={analysis['n_replay_seeds']}, Paired={analysis['n_paired_seeds']}")

    for metric_name, metric_data in analysis["metrics"].items():
        cppr = metric_data["cppr"]
        replay = metric_data["replay"]
        ttest = metric_data["ttest"]

        print(f"\n{metric_name.upper()}:")

        # Show CPPR stats
        if cppr["n"] > 0:
            print(f"  CPPR:   {cppr['mean']:.4f} ± {cppr['std']:.4f} (n={cppr['n']})")
            print(f"          95% CI: [{cppr['ci_lower']:.4f}, {cppr['ci_upper']:.4f}]")
        else:
            print(f"  CPPR:   No data")

        # Show Replay stats
        if replay["n"] > 0:
            print(f"  Replay: {replay['mean']:.4f} ± {replay['std']:.4f} (n={replay['n']})")
            print(f"          95% CI: [{replay['ci_lower']:.4f}, {replay['ci_upper']:.4f}]")
        else:
            print(f"  Replay: No data")

        # Show t-test if we have paired data
        if analysis.get("has_paired_data"):
            sig_marker = "✓" if ttest["significant"] else "✗"
            print(f"  t-test: p={ttest['p_value']:.4f} {sig_marker} (effect size: {ttest['effect_size']:.3f})")
        elif analysis["n_paired_seeds"] == 0:
            print(f"  t-test: Not available (no paired data)")

    # Show comparison with baseline if no paired data
    if not analysis.get("has_paired_data") and analysis["n_cppr_seeds"] > 0:
        print("\n" + "-" * 60)
        print("COMPARISON WITH BASELINE (from prior experiments)")
        print("-" * 60)
        baseline_acc = 0.802
        baseline_bwt = -0.072
        baseline_forg = 0.098

        cppr_acc = analysis["metrics"]["accuracy"]["cppr"]["mean"]
        cppr_bwt = analysis["metrics"]["bwt"]["cppr"]["mean"]
        cppr_forg = analysis["metrics"]["forgetting"]["cppr"]["mean"]

        print(f"\n  Metric         CPPR          Baseline      Delta")
        print(f"  Accuracy:      {cppr_acc*100:.2f}%         {baseline_acc*100:.1f}%         {(cppr_acc-baseline_acc)*100:+.2f}%")
        print(f"  BWT:           {cppr_bwt:.4f}        {baseline_bwt:.3f}        {(cppr_bwt-baseline_bwt):+.4f}")
        print(f"  Forgetting:    {cppr_forg*100:.2f}%          {baseline_forg*100:.1f}%         {(cppr_forg-baseline_forg)*100:+.2f}%")

    print("\n" + "=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
