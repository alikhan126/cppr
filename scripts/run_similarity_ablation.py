#!/usr/bin/env python
"""Similarity Metric Comparison for CPPR.

CPPR-32: Compare Jaccard vs Cosine similarity, plus temporal-only ablation.

Usage:
    # Run all similarity variants
    uv run python scripts/run_similarity_ablation.py

    # Run specific variants
    uv run python scripts/run_similarity_ablation.py --variants jaccard,cosine

    # Dry run
    uv run python scripts/run_similarity_ablation.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Similarity variants to test
VARIANTS = ["jaccard", "cosine", "temporal_only"]

# Output directories
OUTPUT_DIR = Path("data/artifacts/cppr/similarity_ablation")
FIGURES_DIR = Path("reports/figures/cppr/similarity_ablation")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Similarity Metric Comparison (CPPR-32)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--variants",
        type=str,
        default=",".join(VARIANTS),
        help="Comma-separated variants to test (jaccard, cosine, temporal_only)",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.3,
        help="Beta value for CPPR (use optimal from CPPR-30)",
    )
    parser.add_argument(
        "--age-bias",
        type=float,
        default=1.0,
        help="Age-weighted eviction exponent",
    )
    parser.add_argument(
        "--buffer-size",
        type=int,
        default=5000,
        help="Buffer size",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without executing",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable W&B logging",
    )
    return parser.parse_args()


def run_similarity_experiment(
    variant: str,
    beta: float,
    age_bias: float,
    buffer_size: int,
    seed: int,
    no_wandb: bool,
    dry_run: bool,
) -> dict | None:
    """Run CPPR experiment with given similarity variant.

    Args:
        variant: Similarity variant (jaccard, cosine, temporal_only).
        beta: Code proximity weight.
        age_bias: Age-weighted eviction exponent.
        buffer_size: Buffer capacity.
        seed: Random seed.
        no_wandb: If True, disable W&B logging.
        dry_run: If True, print command without executing.

    Returns:
        Results dict if successful, None otherwise.
    """
    output_dir = OUTPUT_DIR / variant
    output_dir.mkdir(parents=True, exist_ok=True)

    figures_dir = FIGURES_DIR / variant
    figures_dir.mkdir(parents=True, exist_ok=True)

    if variant == "temporal_only":
        # Temporal-only: beta=0 (no code signals, just uniform + age-weighted eviction)
        cmd = [
            "uv", "run", "python", "scripts/train_cppr.py",
            "--beta", "0.0",  # No code proximity
            "--age-bias", str(age_bias),
            "--buffer-size", str(buffer_size),
            "--seed", str(seed),
            "--metrics-dir", str(output_dir),
            "--figures-dir", str(figures_dir),
            "--wandb-run-name", f"cppr-temporal-only",
        ]
    else:
        cmd = [
            "uv", "run", "python", "scripts/train_cppr.py",
            "--similarity-metric", variant,
            "--beta", str(beta),
            "--age-bias", str(age_bias),
            "--buffer-size", str(buffer_size),
            "--seed", str(seed),
            "--metrics-dir", str(output_dir),
            "--figures-dir", str(figures_dir),
            "--wandb-run-name", f"cppr-{variant}-ablation",
        ]

    if no_wandb:
        cmd.append("--no-wandb")

    logger.info(f"Running: variant={variant}")
    logger.debug(f"Command: {' '.join(cmd)}")

    if dry_run:
        print(f"[DRY RUN] {' '.join(cmd)}")
        return None

    try:
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
        )
        logger.info(f"Completed: variant={variant}")

        results_file = output_dir / "cppr_results.json"
        if results_file.exists():
            with open(results_file) as f:
                return json.load(f)
        return None

    except subprocess.CalledProcessError as e:
        logger.error(f"Failed: variant={variant}")
        logger.error(f"Error: {e.stderr}")
        return None


def generate_comparison_report(results: dict[str, dict]) -> None:
    """Generate comparison report from similarity ablation."""
    if not results:
        logger.warning("No results to compare")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    comparison = {
        "sweep_date": datetime.now(timezone.utc).isoformat(),
        "variants": list(results.keys()),
        "results": {},
    }

    for variant, res in results.items():
        if res and "summary" in res:
            summary = res["summary"]
            comparison["results"][variant] = {
                "accuracy": summary.get("final_avg_accuracy"),
                "bwt": summary.get("final_bwt"),
                "forgetting": summary.get("final_forgetting"),
            }

    # Calculate code signal contribution
    if "jaccard" in results and "temporal_only" in results:
        jaccard_acc = results["jaccard"]["summary"].get("final_avg_accuracy", 0)
        temporal_acc = results["temporal_only"]["summary"].get("final_avg_accuracy", 0)
        comparison["code_signal_contribution"] = {
            "accuracy_delta": jaccard_acc - temporal_acc,
            "percent_improvement": (
                (jaccard_acc - temporal_acc) / temporal_acc * 100
                if temporal_acc > 0 else 0
            ),
        }

    comparison_path = OUTPUT_DIR / "similarity_comparison.json"
    with open(comparison_path, "w") as f:
        json.dump(comparison, f, indent=2)
    logger.info(f"Saved comparison to: {comparison_path}")

    # Print summary table
    print("\n" + "=" * 70)
    print("SIMILARITY ABLATION RESULTS")
    print("=" * 70)
    print(f"{'Variant':<15} {'Accuracy':<12} {'BWT':<12} {'Forgetting':<12}")
    print("-" * 70)

    for variant, res in results.items():
        if res and "summary" in res:
            summary = res["summary"]
            acc = summary.get("final_avg_accuracy", 0) * 100
            bwt = summary.get("final_bwt", 0)
            forg = summary.get("final_forgetting", 0) * 100
            print(f"{variant:<15} {acc:<12.2f}% {bwt:<12.4f} {forg:<12.2f}%")
        else:
            print(f"{variant:<15} {'N/A':<12} {'N/A':<12} {'N/A':<12}")

    print("-" * 70)

    if "code_signal_contribution" in comparison:
        contrib = comparison["code_signal_contribution"]
        print(f"\nCode Signal Contribution:")
        print(f"  Accuracy delta (Jaccard - Temporal): {contrib['accuracy_delta']*100:.2f}%")
        print(f"  Relative improvement: {contrib['percent_improvement']:.2f}%")

    print("=" * 70)


def main() -> int:
    """Main entry point."""
    args = parse_args()

    variants = [v.strip().lower() for v in args.variants.split(",")]

    print("\n" + "=" * 60)
    print("CPPR-32: SIMILARITY METRIC COMPARISON")
    print("=" * 60)
    print(f"Variants: {variants}")
    print(f"Beta: {args.beta}")
    print(f"Age bias: {args.age_bias}")
    print(f"Buffer size: {args.buffer_size}")
    print(f"Seed: {args.seed}")
    print(f"Dry run: {args.dry_run}")
    print("=" * 60 + "\n")

    results: dict[str, dict] = {}

    for variant in variants:
        result = run_similarity_experiment(
            variant=variant,
            beta=args.beta,
            age_bias=args.age_bias,
            buffer_size=args.buffer_size,
            seed=args.seed,
            no_wandb=args.no_wandb,
            dry_run=args.dry_run,
        )
        if result:
            results[variant] = result

    if not args.dry_run:
        generate_comparison_report(results)

    return 0


if __name__ == "__main__":
    sys.exit(main())
