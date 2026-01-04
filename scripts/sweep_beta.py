#!/usr/bin/env python
"""Beta Hyperparameter Sweep for CPPR.

CPPR-30: Sweep beta in {0.2, 0.3, 0.5, 0.7} to find optimal code-proximity weight.

Usage:
    # Run all beta values
    uv run python scripts/sweep_beta.py

    # Run specific beta values
    uv run python scripts/sweep_beta.py --betas 0.2,0.5

    # Dry run (print commands without executing)
    uv run python scripts/sweep_beta.py --dry-run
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

# Default beta values to sweep
DEFAULT_BETAS = [0.2, 0.3, 0.5, 0.7]

# Output directories
OUTPUT_DIR = Path("data/artifacts/cppr/beta_sweep")
FIGURES_DIR = Path("reports/figures/cppr/beta_sweep")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Beta Hyperparameter Sweep (CPPR-30)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--betas",
        type=str,
        default=",".join(str(b) for b in DEFAULT_BETAS),
        help="Comma-separated beta values to sweep",
    )
    parser.add_argument(
        "--age-bias",
        type=float,
        default=1.0,
        help="Age-weighted eviction exponent (fixed for sweep)",
    )
    parser.add_argument(
        "--buffer-size",
        type=int,
        default=5000,
        help="Buffer size (fixed for sweep)",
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


def run_beta_experiment(
    beta: float,
    age_bias: float,
    buffer_size: int,
    seed: int,
    no_wandb: bool,
    dry_run: bool,
) -> dict | None:
    """Run a single CPPR experiment with given beta.

    Args:
        beta: Code proximity weight.
        age_bias: Age-weighted eviction exponent.
        buffer_size: Buffer capacity.
        seed: Random seed.
        no_wandb: If True, disable W&B logging.
        dry_run: If True, print command without executing.

    Returns:
        Results dict if successful, None otherwise.
    """
    output_dir = OUTPUT_DIR / f"beta{beta}"
    output_dir.mkdir(parents=True, exist_ok=True)

    figures_dir = FIGURES_DIR / f"beta{beta}"
    figures_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "uv", "run", "python", "scripts/train_cppr.py",
        "--beta", str(beta),
        "--age-bias", str(age_bias),
        "--buffer-size", str(buffer_size),
        "--seed", str(seed),
        "--metrics-dir", str(output_dir),
        "--figures-dir", str(figures_dir),
        "--wandb-run-name", f"cppr-beta{beta}-sweep",
    ]

    if no_wandb:
        cmd.append("--no-wandb")

    logger.info(f"Running: beta={beta}")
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
        logger.info(f"Completed: beta={beta}")

        # Load results
        results_file = output_dir / "cppr_results.json"
        if results_file.exists():
            with open(results_file) as f:
                return json.load(f)
        return None

    except subprocess.CalledProcessError as e:
        logger.error(f"Failed: beta={beta}")
        logger.error(f"Error: {e.stderr}")
        return None


def generate_comparison_report(results: dict[float, dict]) -> None:
    """Generate comparison report from sweep results.

    Args:
        results: Dict mapping beta -> results dict.
    """
    if not results:
        logger.warning("No results to compare")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Create comparison table
    comparison = {
        "sweep_date": datetime.now(timezone.utc).isoformat(),
        "beta_values": list(results.keys()),
        "results": {},
    }

    for beta, res in sorted(results.items()):
        if res and "summary" in res:
            summary = res["summary"]
            comparison["results"][str(beta)] = {
                "final_accuracy": summary.get("final_avg_accuracy"),
                "final_bwt": summary.get("final_bwt"),
                "final_forgetting": summary.get("final_forgetting"),
                "max_forgetting": summary.get("max_forgetting"),
            }

    # Save comparison
    comparison_path = OUTPUT_DIR / "beta_sweep_comparison.json"
    with open(comparison_path, "w") as f:
        json.dump(comparison, f, indent=2)
    logger.info(f"Saved comparison to: {comparison_path}")

    # Print summary table
    print("\n" + "=" * 70)
    print("BETA SWEEP RESULTS")
    print("=" * 70)
    print(f"{'Beta':<10} {'Accuracy':<12} {'BWT':<12} {'Forgetting':<12}")
    print("-" * 70)

    for beta, res in sorted(results.items()):
        if res and "summary" in res:
            summary = res["summary"]
            acc = summary.get("final_avg_accuracy", 0) * 100
            bwt = summary.get("final_bwt", 0)
            forg = summary.get("final_forgetting", 0) * 100
            print(f"{beta:<10.1f} {acc:<12.2f}% {bwt:<12.4f} {forg:<12.2f}%")
        else:
            print(f"{beta:<10.1f} {'N/A':<12} {'N/A':<12} {'N/A':<12}")

    print("=" * 70)


def main() -> int:
    """Main entry point."""
    args = parse_args()

    # Parse beta values
    betas = [float(b.strip()) for b in args.betas.split(",")]

    print("\n" + "=" * 60)
    print("CPPR-30: BETA HYPERPARAMETER SWEEP")
    print("=" * 60)
    print(f"Beta values: {betas}")
    print(f"Age bias: {args.age_bias}")
    print(f"Buffer size: {args.buffer_size}")
    print(f"Seed: {args.seed}")
    print(f"Dry run: {args.dry_run}")
    print("=" * 60 + "\n")

    results: dict[float, dict] = {}

    for beta in betas:
        result = run_beta_experiment(
            beta=beta,
            age_bias=args.age_bias,
            buffer_size=args.buffer_size,
            seed=args.seed,
            no_wandb=args.no_wandb,
            dry_run=args.dry_run,
        )
        if result:
            results[beta] = result

    if not args.dry_run:
        generate_comparison_report(results)

    return 0


if __name__ == "__main__":
    sys.exit(main())
