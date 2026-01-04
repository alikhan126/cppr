#!/usr/bin/env python
"""Multi-Seed Experiment Runner for Statistical Significance.

CPPR-33: Run CPPR and Random Replay with multiple seeds for statistical analysis.

Usage:
    # Run all seeds for both methods
    uv run python scripts/run_multi_seed.py

    # Run specific seeds
    uv run python scripts/run_multi_seed.py --seeds 42,123

    # Run only CPPR
    uv run python scripts/run_multi_seed.py --methods cppr

    # Dry run
    uv run python scripts/run_multi_seed.py --dry-run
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

# Default seeds for statistical analysis
DEFAULT_SEEDS = [42, 123, 456, 789, 1024]

# Output directories
OUTPUT_DIR = Path("data/artifacts")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Multi-Seed Experiment Runner (CPPR-33)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=",".join(str(s) for s in DEFAULT_SEEDS),
        help="Comma-separated random seeds",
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
        "--buffer-size",
        type=int,
        default=5000,
        help="Buffer size",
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
    parser.add_argument(
        "--collect-only",
        action="store_true",
        help="Only collect existing results without running experiments",
    )
    return parser.parse_args()


def run_cppr_seed(
    seed: int,
    beta: float,
    age_bias: float,
    buffer_size: int,
    no_wandb: bool,
    dry_run: bool,
) -> dict | None:
    """Run CPPR experiment with given seed."""
    output_dir = OUTPUT_DIR / "cppr" / "multi_seed" / f"seed{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "uv", "run", "python", "scripts/train_cppr.py",
        "--seed", str(seed),
        "--beta", str(beta),
        "--age-bias", str(age_bias),
        "--buffer-size", str(buffer_size),
        "--metrics-dir", str(output_dir),
        "--figures-dir", str(output_dir / "figures"),
        "--wandb-run-name", f"cppr-seed{seed}",
    ]

    if no_wandb:
        cmd.append("--no-wandb")

    logger.info(f"Running CPPR: seed={seed}")

    if dry_run:
        print(f"[DRY RUN] {' '.join(cmd)}")
        return None

    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        logger.info(f"Completed CPPR: seed={seed}")

        results_file = output_dir / "cppr_results.json"
        if results_file.exists():
            with open(results_file) as f:
                return json.load(f)
        return None

    except subprocess.CalledProcessError as e:
        logger.error(f"Failed CPPR: seed={seed}")
        logger.error(f"Error: {e.stderr}")
        return None


def run_replay_seed(
    seed: int,
    buffer_size: int,
    no_wandb: bool,
    dry_run: bool,
) -> dict | None:
    """Run Random Replay experiment with given seed."""
    output_dir = OUTPUT_DIR / "random_replay" / "multi_seed" / f"seed{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "uv", "run", "python", "scripts/train_random_replay.py",
        "--seed", str(seed),
        "--buffer-size", str(buffer_size),
        "--metrics-dir", str(output_dir),
        "--figures-dir", str(output_dir / "figures"),
        "--wandb-run-name", f"replay-seed{seed}",
    ]

    if no_wandb:
        cmd.append("--no-wandb")

    logger.info(f"Running Replay: seed={seed}")

    if dry_run:
        print(f"[DRY RUN] {' '.join(cmd)}")
        return None

    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        logger.info(f"Completed Replay: seed={seed}")

        # Try both possible filenames
        results_file = output_dir / "random_replay_results.json"
        if not results_file.exists():
            results_file = output_dir / "replay_v2_results.json"

        if results_file.exists():
            with open(results_file) as f:
                return json.load(f)
        return None

    except subprocess.CalledProcessError as e:
        logger.error(f"Failed Replay: seed={seed}")
        logger.error(f"Error: {e.stderr}")
        return None


def collect_existing_results(
    seeds: list[int],
    methods: list[str],
) -> tuple[dict[int, dict], dict[int, dict]]:
    """Collect existing results from disk without running experiments.

    Args:
        seeds: List of seeds to collect.
        methods: List of methods to collect.

    Returns:
        Tuple of (cppr_results, replay_results).
    """
    cppr_results: dict[int, dict] = {}
    replay_results: dict[int, dict] = {}

    for seed in seeds:
        if "cppr" in methods:
            results_file = OUTPUT_DIR / "cppr" / "multi_seed" / f"seed{seed}" / "cppr_results.json"
            if results_file.exists():
                with open(results_file) as f:
                    cppr_results[seed] = json.load(f)
                logger.info(f"Loaded CPPR seed={seed}")
            else:
                logger.warning(f"CPPR seed={seed} not found: {results_file}")

        if "replay" in methods:
            results_file = OUTPUT_DIR / "random_replay" / "multi_seed" / f"seed{seed}" / "random_replay_results.json"
            if not results_file.exists():
                results_file = OUTPUT_DIR / "random_replay" / "multi_seed" / f"seed{seed}" / "replay_v2_results.json"

            if results_file.exists():
                with open(results_file) as f:
                    replay_results[seed] = json.load(f)
                logger.info(f"Loaded Replay seed={seed}")
            else:
                logger.warning(f"Replay seed={seed} not found")

    return cppr_results, replay_results


def save_collected_results(
    cppr_results: dict[int, dict],
    replay_results: dict[int, dict],
) -> None:
    """Save collected results for statistical analysis."""
    output_dir = OUTPUT_DIR / "multi_seed"
    output_dir.mkdir(parents=True, exist_ok=True)

    collected = {
        "run_date": datetime.now(timezone.utc).isoformat(),
        "seeds": sorted(set(cppr_results.keys()) | set(replay_results.keys())),
        "cppr": {},
        "replay": {},
    }

    for seed, res in cppr_results.items():
        if res and "summary" in res:
            summary = res["summary"]
            collected["cppr"][str(seed)] = {
                "accuracy": summary.get("final_avg_accuracy"),
                "bwt": summary.get("final_bwt"),
                "forgetting": summary.get("final_forgetting"),
            }

    for seed, res in replay_results.items():
        if res and "summary" in res:
            # New format with "summary" key (same as CPPR)
            summary = res["summary"]
            collected["replay"][str(seed)] = {
                "accuracy": summary.get("final_avg_accuracy"),
                "bwt": summary.get("final_bwt"),
                "forgetting": summary.get("final_forgetting"),
            }
        elif res and "final_metrics" in res:
            # Legacy format with "final_metrics" key
            metrics = res["final_metrics"]
            collected["replay"][str(seed)] = {
                "accuracy": metrics.get("accuracy"),
                "bwt": metrics.get("bwt"),
                "forgetting": metrics.get("avg_forgetting"),
            }

    results_path = output_dir / "multi_seed_results.json"
    with open(results_path, "w") as f:
        json.dump(collected, f, indent=2)
    logger.info(f"Saved collected results to: {results_path}")


def main() -> int:
    """Main entry point."""
    args = parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",")]
    methods = [m.strip().lower() for m in args.methods.split(",")]

    print("\n" + "=" * 60)
    print("CPPR-33: MULTI-SEED EXPERIMENT RUNNER")
    print("=" * 60)
    print(f"Seeds: {seeds}")
    print(f"Methods: {methods}")
    print(f"Beta (CPPR): {args.beta}")
    print(f"Age bias (CPPR): {args.age_bias}")
    print(f"Buffer size: {args.buffer_size}")
    print(f"Dry run: {args.dry_run}")
    print(f"Collect only: {args.collect_only}")
    print("=" * 60 + "\n")

    cppr_results: dict[int, dict] = {}
    replay_results: dict[int, dict] = {}

    if args.collect_only:
        # Just collect existing results
        cppr_results, replay_results = collect_existing_results(seeds, methods)
    else:
        # Run experiments
        for seed in seeds:
            if "cppr" in methods:
                result = run_cppr_seed(
                    seed=seed,
                    beta=args.beta,
                    age_bias=args.age_bias,
                    buffer_size=args.buffer_size,
                    no_wandb=args.no_wandb,
                    dry_run=args.dry_run,
                )
                if result:
                    cppr_results[seed] = result

            if "replay" in methods:
                result = run_replay_seed(
                    seed=seed,
                    buffer_size=args.buffer_size,
                    no_wandb=args.no_wandb,
                    dry_run=args.dry_run,
                )
                if result:
                    replay_results[seed] = result

    if not args.dry_run:
        save_collected_results(cppr_results, replay_results)
        print(f"\nCollected: {len(cppr_results)} CPPR runs, {len(replay_results)} Replay runs")

    print("\nMulti-seed runs complete!")
    print(f"Next step: Run 'uv run python scripts/compute_significance.py' for analysis")

    return 0


if __name__ == "__main__":
    sys.exit(main())
