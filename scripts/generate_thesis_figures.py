#!/usr/bin/env python3
"""EPIC-7: Generate publication-quality figures for CPPR thesis.

This script creates all major figures needed for the thesis:
1. Main comparison bar chart (Accuracy/BWT/Forgetting)
2. Temporal accuracy progression line plot
3. Beta sweep performance curves
4. Buffer size trade-off plot
5. Train-year x Test-year accuracy heatmap
6. Confidence interval comparison chart
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


# Publication-quality settings
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
})

# Color scheme (professional, accessible)
COLORS = {
    "cppr": "#2E7D32",  # Dark green
    "replay": "#1565C0",  # Dark blue
    "naive": "#C62828",  # Dark red
    "ewc": "#7B1FA2",  # Purple
    "highlight": "#FF6F00",  # Orange accent
}


def load_json(path: Path) -> dict[str, Any]:
    """Load JSON file safely."""
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def fig1_main_comparison(
    multi_seed: dict[str, Any],
    naive: dict[str, Any],
    output_dir: Path,
) -> None:
    """Generate main method comparison bar chart."""
    import statistics

    # Extract data
    cppr_seeds = multi_seed.get("cppr", {})
    replay_seeds = multi_seed.get("replay", {})

    cppr_acc = statistics.mean([v["accuracy"] for v in cppr_seeds.values()])
    cppr_acc_std = statistics.stdev([v["accuracy"] for v in cppr_seeds.values()])
    replay_acc = statistics.mean([v["accuracy"] for v in replay_seeds.values()])
    replay_acc_std = statistics.stdev([v["accuracy"] for v in replay_seeds.values()])
    naive_acc = naive.get("summary", {}).get("final_avg_accuracy", 0)

    cppr_fgt = statistics.mean([v["forgetting"] for v in cppr_seeds.values()])
    cppr_fgt_std = statistics.stdev([v["forgetting"] for v in cppr_seeds.values()])
    replay_fgt = statistics.mean([v["forgetting"] for v in replay_seeds.values()])
    replay_fgt_std = statistics.stdev([v["forgetting"] for v in replay_seeds.values()])
    naive_fgt = naive.get("summary", {}).get("final_forgetting", 0)

    cppr_bwt = -statistics.mean([v["bwt"] for v in cppr_seeds.values()])  # Negate for visualization
    replay_bwt = -statistics.mean([v["bwt"] for v in replay_seeds.values()])
    naive_bwt = -naive.get("summary", {}).get("final_bwt", 0)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    methods = ["Naive\nOnline", "Random\nReplay", "CPPR\n(β=0.2)"]
    colors = [COLORS["naive"], COLORS["replay"], COLORS["cppr"]]

    # Accuracy
    ax1 = axes[0]
    accs = [naive_acc, replay_acc, cppr_acc]
    acc_errs = [0, replay_acc_std, cppr_acc_std]
    bars1 = ax1.bar(methods, [a * 100 for a in accs], color=colors, edgecolor="black", linewidth=0.5)
    ax1.errorbar(methods, [a * 100 for a in accs], yerr=[e * 100 for e in acc_errs],
                 fmt="none", color="black", capsize=4)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("(a) Final Accuracy")
    ax1.set_ylim(0, 100)
    ax1.axhline(y=80, color="gray", linestyle="--", alpha=0.5, label="Replay baseline")

    # Forgetting
    ax2 = axes[1]
    fgts = [naive_fgt, replay_fgt, cppr_fgt]
    fgt_errs = [0, replay_fgt_std, cppr_fgt_std]
    bars2 = ax2.bar(methods, [f * 100 for f in fgts], color=colors, edgecolor="black", linewidth=0.5)
    ax2.errorbar(methods, [f * 100 for f in fgts], yerr=[e * 100 for e in fgt_errs],
                 fmt="none", color="black", capsize=4)
    ax2.set_ylabel("Forgetting (%)")
    ax2.set_title("(b) Forgetting (lower is better)")
    ax2.set_ylim(0, 30)

    # BWT (negated so positive is better)
    ax3 = axes[2]
    bwts = [naive_bwt, replay_bwt, cppr_bwt]
    bars3 = ax3.bar(methods, [b * 100 for b in bwts], color=colors, edgecolor="black", linewidth=0.5)
    ax3.set_ylabel("−BWT (%) — higher is better")
    ax3.set_title("(c) Backward Transfer")
    ax3.axhline(y=0, color="black", linestyle="-", linewidth=0.5)

    plt.tight_layout()
    plt.savefig(output_dir / "fig1_main_comparison.png")
    plt.savefig(output_dir / "fig1_main_comparison.pdf")
    plt.close()
    print("✅ Fig 1: Main comparison chart")


def fig2_temporal_progression(
    cppr_temporal: dict[str, Any],
    replay_temporal: dict[str, Any],
    naive: dict[str, Any],
    output_dir: Path,
) -> None:
    """Generate temporal accuracy progression line plot."""
    years = list(range(2001, 2018))

    # Extract accuracy history
    cppr_acc_hist = cppr_temporal.get("avg_accuracy_history", [])
    naive_acc_hist = naive.get("avg_accuracy_history", [])

    # For replay, we need the full history from the k5000 run
    replay_acc_hist = replay_temporal.get("avg_accuracy_history", [])

    fig, ax = plt.subplots(figsize=(10, 5))

    # Pad if needed
    def pad_to_length(arr: list, length: int) -> list:
        if len(arr) < length:
            return arr + [arr[-1]] * (length - len(arr))
        return arr[:length]

    cppr_acc_hist = pad_to_length(cppr_acc_hist, 16)
    replay_acc_hist = pad_to_length(replay_acc_hist, 16)
    naive_acc_hist = pad_to_length(naive_acc_hist, 16)

    x = years[1:]  # Start from 2002 since first entry is after first task

    ax.plot(x, [a * 100 for a in cppr_acc_hist], "o-", color=COLORS["cppr"],
            label="CPPR (β=0.2)", linewidth=2, markersize=5)
    ax.plot(x, [a * 100 for a in replay_acc_hist], "s--", color=COLORS["replay"],
            label="Random Replay", linewidth=2, markersize=5)
    ax.plot(x, [a * 100 for a in naive_acc_hist], "^:", color=COLORS["naive"],
            label="Naive Online", linewidth=2, markersize=5)

    ax.set_xlabel("Training Year")
    ax.set_ylabel("Average Accuracy (%)")
    ax.set_title("Temporal Progression: Average Accuracy Over 17 Learning Tasks")
    ax.set_ylim(50, 100)
    ax.set_xticks(years[1:])
    ax.set_xticklabels([str(y)[2:] for y in years[1:]], rotation=45)
    ax.legend(loc="lower left")

    plt.tight_layout()
    plt.savefig(output_dir / "fig2_temporal_progression.png")
    plt.savefig(output_dir / "fig2_temporal_progression.pdf")
    plt.close()
    print("✅ Fig 2: Temporal progression")


def fig3_beta_sweep(beta_data: dict[str, Any], output_dir: Path) -> None:
    """Generate beta hyperparameter sweep plot."""
    results = beta_data.get("results", {})
    betas = sorted([float(b) for b in results.keys()])

    accs = [results[str(b)]["final_accuracy"] * 100 for b in betas]
    fgts = [results[str(b)]["final_forgetting"] * 100 for b in betas]

    fig, ax1 = plt.subplots(figsize=(8, 5))

    color_acc = COLORS["cppr"]
    color_fgt = COLORS["highlight"]

    ax1.set_xlabel("β (Code-Proximity Weight)")
    ax1.set_ylabel("Accuracy (%)", color=color_acc)
    line1 = ax1.plot(betas, accs, "o-", color=color_acc, label="Accuracy", linewidth=2, markersize=8)
    ax1.tick_params(axis="y", labelcolor=color_acc)
    ax1.set_ylim(83, 86)

    ax2 = ax1.twinx()
    ax2.set_ylabel("Forgetting (%)", color=color_fgt)
    line2 = ax2.plot(betas, fgts, "s--", color=color_fgt, label="Forgetting", linewidth=2, markersize=8)
    ax2.tick_params(axis="y", labelcolor=color_fgt)
    ax2.set_ylim(3, 6)

    # Mark optimal
    optimal_idx = accs.index(max(accs))
    ax1.axvline(x=betas[optimal_idx], color="gray", linestyle=":", alpha=0.7)
    ax1.annotate(f"Optimal β={betas[optimal_idx]}", xy=(betas[optimal_idx], accs[optimal_idx]),
                 xytext=(betas[optimal_idx] + 0.1, accs[optimal_idx] + 0.3),
                 fontsize=10, ha="left")

    # Combined legend
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper right")

    ax1.set_title("Beta Hyperparameter Sweep: Accuracy vs Forgetting Trade-off")
    plt.tight_layout()
    plt.savefig(output_dir / "fig3_beta_sweep.png")
    plt.savefig(output_dir / "fig3_beta_sweep.pdf")
    plt.close()
    print("✅ Fig 3: Beta sweep")


def fig4_buffer_size(buffer_data: dict[str, Any], replay_data: dict[str, dict[str, Any]], output_dir: Path) -> None:
    """Generate buffer size ablation plot."""
    cppr_results = buffer_data.get("cppr_results", {})
    buffer_sizes = [2500, 5000, 10000]

    cppr_accs = [cppr_results.get(str(k), {}).get("accuracy", 0) * 100 for k in buffer_sizes]
    replay_accs = [replay_data.get(str(k), {}).get("summary", {}).get("final_avg_accuracy", 0) * 100 for k in buffer_sizes]

    x = np.arange(len(buffer_sizes))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars1 = ax.bar(x - width/2, cppr_accs, width, label="CPPR", color=COLORS["cppr"], edgecolor="black", linewidth=0.5)
    bars2 = ax.bar(x + width/2, replay_accs, width, label="Random Replay", color=COLORS["replay"], edgecolor="black", linewidth=0.5)

    ax.set_xlabel("Buffer Size (K)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Buffer Size Ablation: CPPR vs Random Replay")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k:,}" for k in buffer_sizes])
    ax.legend()
    ax.set_ylim(75, 90)

    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f"{height:.1f}%", xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)
    for bar in bars2:
        height = bar.get_height()
        ax.annotate(f"{height:.1f}%", xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_dir / "fig4_buffer_size.png")
    plt.savefig(output_dir / "fig4_buffer_size.pdf")
    plt.close()
    print("✅ Fig 4: Buffer size ablation")


def fig5_accuracy_heatmap(cppr_temporal: dict[str, Any], output_dir: Path) -> None:
    """Generate train-year x test-year accuracy heatmap."""
    accuracy = cppr_temporal.get("accuracy", {})
    years = list(range(2001, 2018))
    n = len(years)

    # Build matrix
    matrix = np.full((n, n), np.nan)
    for train_idx, train_year in enumerate(years):
        for test_idx, test_year in enumerate(years):
            if test_year <= train_year:
                key = f"{train_year}_{test_year}"
                if key in accuracy:
                    matrix[train_idx, test_idx] = accuracy[key] * 100

    fig, ax = plt.subplots(figsize=(10, 8))
    cmap = plt.cm.RdYlGn
    im = ax.imshow(matrix, cmap=cmap, vmin=50, vmax=100, aspect="auto")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([str(y)[2:] for y in years], rotation=45)
    ax.set_yticklabels([str(y)[2:] for y in years])
    ax.set_xlabel("Test Year")
    ax.set_ylabel("Training Year")
    ax.set_title("CPPR Accuracy Matrix: Performance on Each Year After Training")

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Accuracy (%)")

    plt.tight_layout()
    plt.savefig(output_dir / "fig5_accuracy_heatmap.png")
    plt.savefig(output_dir / "fig5_accuracy_heatmap.pdf")
    plt.close()
    print("✅ Fig 5: Accuracy heatmap")


def fig6_confidence_intervals(multi_seed: dict[str, Any], output_dir: Path) -> None:
    """Generate confidence interval comparison chart."""
    import statistics
    from scipy import stats as scipy_stats

    cppr_seeds = multi_seed.get("cppr", {})
    replay_seeds = multi_seed.get("replay", {})

    def compute_ci(values: list[float]) -> tuple[float, float, float]:
        mean = statistics.mean(values)
        std = statistics.stdev(values) if len(values) > 1 else 0
        n = len(values)
        se = std / np.sqrt(n)
        t_val = scipy_stats.t.ppf(0.975, n - 1)  # 95% CI
        ci_low = mean - t_val * se
        ci_high = mean + t_val * se
        return mean, ci_low, ci_high

    cppr_accs = [v["accuracy"] * 100 for v in cppr_seeds.values()]
    replay_accs = [v["accuracy"] * 100 for v in replay_seeds.values()]
    cppr_fgts = [v["forgetting"] * 100 for v in cppr_seeds.values()]
    replay_fgts = [v["forgetting"] * 100 for v in replay_seeds.values()]

    cppr_acc_mean, cppr_acc_lo, cppr_acc_hi = compute_ci(cppr_accs)
    replay_acc_mean, replay_acc_lo, replay_acc_hi = compute_ci(replay_accs)
    cppr_fgt_mean, cppr_fgt_lo, cppr_fgt_hi = compute_ci(cppr_fgts)
    replay_fgt_mean, replay_fgt_lo, replay_fgt_hi = compute_ci(replay_fgts)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # Accuracy CI
    ax1 = axes[0]
    y_positions = [0, 1]
    means = [replay_acc_mean, cppr_acc_mean]
    errors = [[replay_acc_mean - replay_acc_lo, cppr_acc_mean - cppr_acc_lo],
              [replay_acc_hi - replay_acc_mean, cppr_acc_hi - cppr_acc_mean]]
    colors = [COLORS["replay"], COLORS["cppr"]]

    ax1.barh(y_positions, means, xerr=errors, color=colors, edgecolor="black",
             linewidth=0.5, capsize=5, height=0.6)
    ax1.set_yticks(y_positions)
    ax1.set_yticklabels(["Random Replay", "CPPR (β=0.2)"])
    ax1.set_xlabel("Accuracy (%)")
    ax1.set_title("(a) Accuracy with 95% CI")
    ax1.set_xlim(75, 90)

    # Add annotations
    ax1.annotate(f"{cppr_acc_mean:.2f}%", xy=(cppr_acc_mean, 1), xytext=(5, 0),
                 textcoords="offset points", va="center", fontsize=10)
    ax1.annotate(f"{replay_acc_mean:.2f}%", xy=(replay_acc_mean, 0), xytext=(5, 0),
                 textcoords="offset points", va="center", fontsize=10)

    # Forgetting CI
    ax2 = axes[1]
    means = [replay_fgt_mean, cppr_fgt_mean]
    errors = [[replay_fgt_mean - replay_fgt_lo, cppr_fgt_mean - cppr_fgt_lo],
              [replay_fgt_hi - replay_fgt_mean, cppr_fgt_hi - cppr_fgt_mean]]

    ax2.barh(y_positions, means, xerr=errors, color=colors, edgecolor="black",
             linewidth=0.5, capsize=5, height=0.6)
    ax2.set_yticks(y_positions)
    ax2.set_yticklabels(["Random Replay", "CPPR (β=0.2)"])
    ax2.set_xlabel("Forgetting (%)")
    ax2.set_title("(b) Forgetting with 95% CI (lower is better)")
    ax2.set_xlim(0, 15)

    ax2.annotate(f"{cppr_fgt_mean:.2f}%", xy=(cppr_fgt_mean, 1), xytext=(5, 0),
                 textcoords="offset points", va="center", fontsize=10)
    ax2.annotate(f"{replay_fgt_mean:.2f}%", xy=(replay_fgt_mean, 0), xytext=(5, 0),
                 textcoords="offset points", va="center", fontsize=10)

    plt.tight_layout()
    plt.savefig(output_dir / "fig6_confidence_intervals.png")
    plt.savefig(output_dir / "fig6_confidence_intervals.pdf")
    plt.close()
    print("✅ Fig 6: Confidence intervals")


def main() -> None:
    """Generate all thesis figures."""
    base_path = Path(__file__).parent.parent
    artifacts = base_path / "data" / "artifacts"
    output_dir = base_path / "reports" / "figures" / "thesis"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("EPIC-7: GENERATING THESIS FIGURES")
    print("=" * 60)
    print(f"Output directory: {output_dir}")
    print()

    # Load data
    multi_seed = load_json(artifacts / "multi_seed" / "multi_seed_results.json")
    naive = load_json(artifacts / "naive_online" / "naive_online_results.json")
    cppr_temporal = load_json(artifacts / "cppr" / "cppr_temporal_metrics.json")
    replay_temporal = load_json(artifacts / "random_replay" / "buffer_ablation" / "k5000" / "random_replay_results.json")
    beta_data = load_json(artifacts / "cppr" / "beta_sweep" / "beta_sweep_comparison.json")
    buffer_data = load_json(artifacts / "buffer_ablation" / "buffer_size_comparison.json")

    # Load replay buffer ablation for fig4
    replay_buffer_data = {}
    for k in [2500, 5000, 10000]:
        replay_buffer_data[str(k)] = load_json(
            artifacts / "random_replay" / "buffer_ablation" / f"k{k}" / "random_replay_results.json"
        )

    # Generate figures
    fig1_main_comparison(multi_seed, naive, output_dir)
    fig2_temporal_progression(cppr_temporal, replay_temporal, naive, output_dir)
    fig3_beta_sweep(beta_data, output_dir)
    fig4_buffer_size(buffer_data, replay_buffer_data, output_dir)
    fig5_accuracy_heatmap(cppr_temporal, output_dir)
    fig6_confidence_intervals(multi_seed, output_dir)

    print()
    print("=" * 60)
    print(f"✅ All figures saved to {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
