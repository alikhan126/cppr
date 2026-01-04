#!/usr/bin/env python
"""Buffer Size Ablation Study for CPPR and Random Replay.

CPPR-31: Test buffer sizes {2500, 5000, 10000} for both methods.

Usage:
    # Run all buffer sizes for both methods
    uv run python scripts/sweep_buffer_size.py

    # Run specific buffer sizes
    uv run python scripts/sweep_buffer_size.py --sizes 2500,5000

    # Run only CPPR
    uv run python scripts/sweep_buffer_size.py --methods cppr

    # Dry run
    uv run python scripts/sweep_buffer_size.py --dry-run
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

# Default buffer sizes to sweep
DEFAULT_BUFFER_SIZES = [2500, 5000, 10000]

# Output directories
OUTPUT_DIR = Path("data/artifacts")
FIGURES_DIR = Path("reports/figures")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Buffer Size Ablation Study (CPPR-31)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--sizes",
        type=str,
        default=",".join(str(s) for s in DEFAULT_BUFFER_SIZES),
        help="Comma-separated buffer sizes to test",
    )
    parser.add_argument(
        "--methods",
        type=str,
        default="cppr,replay",
        help="Comma-separated methods to test (cppr, replay)",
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
        help="Age-weighted eviction exponent for CPPR",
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


def run_cppr_experiment(
    buffer_size: int,
    beta: float,
    age_bias: float,
    seed: int,
    no_wandb: bool,
    dry_run: bool,
) -> dict | None:
    """Run CPPR experiment with given buffer size."""
    output_dir = OUTPUT_DIR / "cppr" / "buffer_ablation" / f"k{buffer_size}"
    output_dir.mkdir(parents=True, exist_ok=True)

    figures_dir = FIGURES_DIR / "cppr" / "buffer_ablation" / f"k{buffer_size}"
    figures_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "uv", "run", "python", "scripts/train_cppr.py",
        "--buffer-size", str(buffer_size),
        "--beta", str(beta),
        "--age-bias", str(age_bias),
        "--seed", str(seed),
        "--metrics-dir", str(output_dir),
        "--figures-dir", str(figures_dir),
        "--wandb-run-name", f"cppr-k{buffer_size}-ablation",
    ]

    if no_wandb:
        cmd.append("--no-wandb")

    logger.info(f"Running CPPR: buffer_size={buffer_size}")

    if dry_run:
        print(f"[DRY RUN] {' '.join(cmd)}")
        return None

    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        logger.info(f"Completed CPPR: buffer_size={buffer_size}")

        results_file = output_dir / "cppr_results.json"
        if results_file.exists():
            with open(results_file) as f:
                return json.load(f)
        return None

    except subprocess.CalledProcessError as e:
        logger.error(f"Failed CPPR: buffer_size={buffer_size}")
        logger.error(f"Error: {e.stderr}")
        return None


def run_replay_experiment(
    buffer_size: int,
    seed: int,
    no_wandb: bool,
    dry_run: bool,
) -> dict | None:
    """Run Random Replay experiment with given buffer size."""
    output_dir = OUTPUT_DIR / "random_replay" / "buffer_ablation" / f"k{buffer_size}"
    output_dir.mkdir(parents=True, exist_ok=True)

    figures_dir = FIGURES_DIR / "random_replay" / "buffer_ablation" / f"k{buffer_size}"
    figures_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "uv", "run", "python", "scripts/train_random_replay.py",
        "--buffer-size", str(buffer_size),
        "--seed", str(seed),
        "--metrics-dir", str(output_dir),
        "--figures-dir", str(figures_dir),
        "--wandb-run-name", f"replay-k{buffer_size}-ablation",
    ]

    if no_wandb:
        cmd.append("--no-wandb")

    logger.info(f"Running Replay: buffer_size={buffer_size}")

    if dry_run:
        print(f"[DRY RUN] {' '.join(cmd)}")
        return None

    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        logger.info(f"Completed Replay: buffer_size={buffer_size}")

        results_file = output_dir / "replay_v2_results.json"
        if results_file.exists():
            with open(results_file) as f:
                return json.load(f)
        return None

    except subprocess.CalledProcessError as e:
        logger.error(f"Failed Replay: buffer_size={buffer_size}")
        logger.error(f"Error: {e.stderr}")
        return None


def generate_comparison_report(
    cppr_results: dict[int, dict],
    replay_results: dict[int, dict],
) -> None:
    """Generate comparison report from buffer size ablation."""
    output_dir = OUTPUT_DIR / "buffer_ablation"
    output_dir.mkdir(parents=True, exist_ok=True)

    comparison = {
        "sweep_date": datetime.now(timezone.utc).isoformat(),
        "buffer_sizes": sorted(set(cppr_results.keys()) | set(replay_results.keys())),
        "cppr_results": {},
        "replay_results": {},
    }

    for size, res in cppr_results.items():
        if res and "summary" in res:
            summary = res["summary"]
            comparison["cppr_results"][str(size)] = {
                "accuracy": summary.get("final_avg_accuracy"),
                "bwt": summary.get("final_bwt"),
                "forgetting": summary.get("final_forgetting"),
            }

    for size, res in replay_results.items():
        if res and "final_metrics" in res:
            metrics = res["final_metrics"]
            comparison["replay_results"][str(size)] = {
                "accuracy": metrics.get("accuracy"),
                "bwt": metrics.get("bwt"),
                "forgetting": metrics.get("avg_forgetting"),
            }

    comparison_path = output_dir / "buffer_size_comparison.json"
    with open(comparison_path, "w") as f:
        json.dump(comparison, f, indent=2)
    logger.info(f"Saved comparison to: {comparison_path}")

    # Print summary table
    print("\n" + "=" * 80)
    print("BUFFER SIZE ABLATION RESULTS")
    print("=" * 80)
    print(f"{'Size':<10} {'Method':<12} {'Accuracy':<12} {'BWT':<12} {'Forgetting':<12}")
    print("-" * 80)

    all_sizes = sorted(set(cppr_results.keys()) | set(replay_results.keys()))
    for size in all_sizes:
        # CPPR row
        if size in cppr_results and cppr_results[size]:
            res = cppr_results[size]
            if "summary" in res:
                s = res["summary"]
                acc = s.get("final_avg_accuracy", 0) * 100
                bwt = s.get("final_bwt", 0)
                forg = s.get("final_forgetting", 0) * 100
                print(f"{size:<10} {'CPPR':<12} {acc:<12.2f}% {bwt:<12.4f} {forg:<12.2f}%")

        # Replay row
        if size in replay_results and replay_results[size]:
            res = replay_results[size]
            if "final_metrics" in res:
                m = res["final_metrics"]
                acc = m.get("accuracy", 0) * 100
                bwt = m.get("bwt", 0)
                forg = m.get("avg_forgetting", 0) * 100
                print(f"{size:<10} {'Replay':<12} {acc:<12.2f}% {bwt:<12.4f} {forg:<12.2f}%")

    print("=" * 80)


def main() -> int:
    """Main entry point."""
    args = parse_args()

    buffer_sizes = [int(s.strip()) for s in args.sizes.split(",")]
    methods = [m.strip().lower() for m in args.methods.split(",")]

    print("\n" + "=" * 60)
    print("CPPR-31: BUFFER SIZE ABLATION STUDY")
    print("=" * 60)
    print(f"Buffer sizes: {buffer_sizes}")
    print(f"Methods: {methods}")
    print(f"Beta (CPPR): {args.beta}")
    print(f"Age bias (CPPR): {args.age_bias}")
    print(f"Seed: {args.seed}")
    print(f"Dry run: {args.dry_run}")
    print("=" * 60 + "\n")

    cppr_results: dict[int, dict] = {}
    replay_results: dict[int, dict] = {}

    for size in buffer_sizes:
        if "cppr" in methods:
            result = run_cppr_experiment(
                buffer_size=size,
                beta=args.beta,
                age_bias=args.age_bias,
                seed=args.seed,
                no_wandb=args.no_wandb,
                dry_run=args.dry_run,
            )
            if result:
                cppr_results[size] = result

        if "replay" in methods:
            result = run_replay_experiment(
                buffer_size=size,
                seed=args.seed,
                no_wandb=args.no_wandb,
                dry_run=args.dry_run,
            )
            if result:
                replay_results[size] = result

    if not args.dry_run:
        generate_comparison_report(cppr_results, replay_results)

    return 0


if __name__ == "__main__":
    sys.exit(main())
