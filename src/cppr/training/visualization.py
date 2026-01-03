"""Visualization Utilities for Continual Learning.

CPPR-19: Naive Online Fine-Tuning Baseline

Provides plotting utilities for visualizing catastrophic forgetting
and continual learning metrics.

Plots:
    - Forgetting curves (accuracy vs training year for each test year)
    - BWT over time
    - Per-year forgetting heatmap
    - Final confusion matrix

Usage:
    from cppr.training.visualization import (
        plot_forgetting_curves,
        plot_bwt_over_time,
        plot_forgetting_heatmap,
    )

    # Load metrics
    matrix = TemporalAccuracyMatrix.load("naive_online_temporal_metrics.json")

    # Generate plots
    plot_forgetting_curves(matrix, output_path="figures/forgetting_curves.png")
    plot_bwt_over_time(matrix, output_path="figures/bwt_over_time.png")
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from cppr.training.continual_metrics import TemporalAccuracyMatrix

logger = logging.getLogger(__name__)


def plot_forgetting_curves(
    matrix: TemporalAccuracyMatrix,
    output_path: str | Path,
    selected_years: list[int] | None = None,
    title: str = "Accuracy Trajectories (Forgetting Curves)",
    figsize: tuple[int, int] = (10, 6),
) -> None:
    """Plot forgetting curves showing accuracy decline over training.

    For each selected test year, plots accuracy as a function of training year.
    Expected pattern: early years show declining accuracy as training progresses.

    Args:
        matrix: TemporalAccuracyMatrix with recorded accuracies.
        output_path: Path to save the figure.
        selected_years: Years to plot. If None, auto-selects representative years.
        title: Plot title.
        figsize: Figure size (width, height).
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available, skipping plot")
        return

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Get all test years
    test_years = sorted({ty for _, ty in matrix.accuracy})

    # Select representative years if not specified
    if selected_years is None:
        if len(test_years) >= 6:
            # Select first, 25%, 50%, 75%, last
            n = len(test_years)
            selected_years = [
                test_years[0],
                test_years[n // 4],
                test_years[n // 2],
                test_years[3 * n // 4],
                test_years[-1],
            ]
        else:
            selected_years = test_years

    fig, ax = plt.subplots(figsize=figsize)

    # Plot trajectory for each selected test year
    cmap = plt.get_cmap("viridis")
    colors = [cmap(x) for x in np.linspace(0, 1, len(selected_years))]

    for i, test_year in enumerate(selected_years):
        trajectory = matrix.get_accuracy_trajectory(test_year)
        if trajectory:
            train_years, accuracies = zip(*trajectory, strict=False)
            ax.plot(
                train_years,
                accuracies,
                marker="o",
                markersize=6,
                linewidth=2,
                label=f"Test Year {test_year}",
                color=colors[i],
            )

    ax.set_xlabel("Training Year", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    logger.info(f"Saved forgetting curves to {output_path}")


def plot_bwt_over_time(
    matrix: TemporalAccuracyMatrix,
    output_path: str | Path,
    title: str = "Backward Transfer Over Time",
    figsize: tuple[int, int] = (10, 5),
    target_bwt: float = -0.15,
) -> None:
    """Plot BWT over training time.

    Shows how backward transfer evolves as more tasks are learned.
    Expected pattern: BWT becomes increasingly negative (forgetting).

    Args:
        matrix: TemporalAccuracyMatrix with recorded accuracies.
        output_path: Path to save the figure.
        title: Plot title.
        figsize: Figure size.
        target_bwt: Target BWT threshold to mark on plot.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available, skipping plot")
        return

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Compute BWT at each training year
    train_years = sorted({ty for ty, _ in matrix.accuracy})

    bwt_values = []
    for year in train_years[1:]:  # Skip first year (no BWT)
        bwt = matrix.compute_bwt(year)
        bwt_values.append((year, bwt))

    if not bwt_values:
        logger.warning("No BWT values to plot")
        return

    years, bwts = zip(*bwt_values, strict=False)

    fig, ax = plt.subplots(figsize=figsize)

    # Plot BWT
    ax.plot(years, bwts, marker="s", markersize=8, linewidth=2, color="red", label="BWT")

    # Add reference lines
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5, linewidth=1)
    ax.axhline(
        y=target_bwt,
        color="orange",
        linestyle="--",
        alpha=0.7,
        linewidth=1.5,
        label=f"Target: {target_bwt}",
    )

    # Fill area for negative BWT (forgetting)
    ax.fill_between(
        years,
        bwts,
        0,
        where=[b < 0 for b in bwts],
        alpha=0.2,
        color="red",
        label="Forgetting region",
    )

    ax.set_xlabel("Training Year", fontsize=12)
    ax.set_ylabel("Backward Transfer (BWT)", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    logger.info(f"Saved BWT plot to {output_path}")


def plot_forgetting_heatmap(
    matrix: TemporalAccuracyMatrix,
    output_path: str | Path,
    title: str = "Accuracy Matrix (Train Year × Test Year)",
    figsize: tuple[int, int] = (12, 10),
) -> None:
    """Plot accuracy heatmap showing all (train_year, test_year) combinations.

    Diagonal shows accuracy immediately after learning.
    Lower triangle shows backward transfer.
    Upper triangle shows forward transfer.

    Args:
        matrix: TemporalAccuracyMatrix with recorded accuracies.
        output_path: Path to save the figure.
        title: Plot title.
        figsize: Figure size.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available, skipping plot")
        return

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Get all years
    train_years = sorted({ty for ty, _ in matrix.accuracy})
    test_years = sorted({ty for _, ty in matrix.accuracy})

    # Create accuracy matrix
    acc_matrix = np.full((len(train_years), len(test_years)), np.nan)

    year_to_train_idx = {y: i for i, y in enumerate(train_years)}
    year_to_test_idx = {y: i for i, y in enumerate(test_years)}

    for (train_y, test_y), acc in matrix.accuracy.items():
        if train_y in year_to_train_idx and test_y in year_to_test_idx:
            i = year_to_train_idx[train_y]
            j = year_to_test_idx[test_y]
            acc_matrix[i, j] = acc

    fig, ax = plt.subplots(figsize=figsize)

    # Plot heatmap
    im = ax.imshow(acc_matrix, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Accuracy", fontsize=12)

    # Set ticks
    ax.set_xticks(range(len(test_years)))
    ax.set_xticklabels([str(y) for y in test_years], rotation=45, ha="right")
    ax.set_yticks(range(len(train_years)))
    ax.set_yticklabels([str(y) for y in train_years])

    ax.set_xlabel("Test Year", fontsize=12)
    ax.set_ylabel("Training Year", fontsize=12)
    ax.set_title(title, fontsize=14)

    # Add values to cells
    for i in range(len(train_years)):
        for j in range(len(test_years)):
            value = acc_matrix[i, j]
            if not np.isnan(value):
                color = "white" if value < 0.5 else "black"
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", color=color, fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    logger.info(f"Saved forgetting heatmap to {output_path}")


def plot_per_year_forgetting(
    matrix: TemporalAccuracyMatrix,
    current_year: int,
    output_path: str | Path,
    title: str = "Forgetting Rate by Test Year",
    figsize: tuple[int, int] = (10, 6),
) -> None:
    """Plot forgetting rate for each test year.

    Shows percentage drop from peak accuracy for each past year.

    Args:
        matrix: TemporalAccuracyMatrix with recorded accuracies.
        current_year: Current training year for forgetting calculation.
        output_path: Path to save the figure.
        title: Plot title.
        figsize: Figure size.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available, skipping plot")
        return

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    per_year = matrix.get_per_year_forgetting(current_year)

    if not per_year:
        logger.warning("No forgetting data to plot")
        return

    years = sorted(per_year.keys())
    forgetting = [per_year[y] * 100 for y in years]  # Convert to percentage

    fig, ax = plt.subplots(figsize=figsize)

    # Create bar plot with color gradient
    cmap = plt.get_cmap("Reds")
    colors = [cmap(x) for x in np.array(forgetting) / 100]
    bars = ax.bar(range(len(years)), forgetting, color=colors, edgecolor="black", linewidth=0.5)

    # Add value labels on bars
    for bar, forg in zip(bars, forgetting, strict=False):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 1,
            f"{forg:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    # Add threshold line
    ax.axhline(y=20, color="orange", linestyle="--", linewidth=2, label="20% target")

    ax.set_xticks(range(len(years)))
    ax.set_xticklabels([str(y) for y in years])
    ax.set_xlabel("Test Year", fontsize=12)
    ax.set_ylabel("Forgetting Rate (%)", fontsize=12)
    ax.set_title(f"{title} (after training on {current_year})", fontsize=14)
    ax.legend(loc="best")
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()

    logger.info(f"Saved per-year forgetting plot to {output_path}")


def create_all_visualizations(
    matrix: TemporalAccuracyMatrix,
    output_dir: str | Path,
    prefix: str = "naive_online",
) -> dict[str, Path]:
    """Create all visualization plots for a temporal accuracy matrix.

    Args:
        matrix: TemporalAccuracyMatrix with recorded accuracies.
        output_dir: Directory to save figures.
        prefix: Prefix for output filenames.

    Returns:
        Dictionary mapping plot type to output path.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}

    # Forgetting curves
    paths["forgetting_curves"] = output_dir / f"{prefix}_forgetting_curves.png"
    plot_forgetting_curves(matrix, paths["forgetting_curves"])

    # BWT over time
    paths["bwt_over_time"] = output_dir / f"{prefix}_bwt_over_time.png"
    plot_bwt_over_time(matrix, paths["bwt_over_time"])

    # Accuracy heatmap
    paths["accuracy_heatmap"] = output_dir / f"{prefix}_accuracy_heatmap.png"
    plot_forgetting_heatmap(matrix, paths["accuracy_heatmap"])

    # Per-year forgetting (at final year)
    train_years = sorted({ty for ty, _ in matrix.accuracy})
    if train_years:
        final_year = train_years[-1]
        paths["per_year_forgetting"] = output_dir / f"{prefix}_per_year_forgetting.png"
        plot_per_year_forgetting(matrix, final_year, paths["per_year_forgetting"])

    logger.info(f"Created {len(paths)} visualization plots in {output_dir}")
    return paths
