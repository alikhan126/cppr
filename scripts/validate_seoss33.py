#!/usr/bin/env python
"""Validate SEOSS 33 Parquet extraction.

This script validates that the extracted Parquet files meet the
quality and performance requirements for the CPPR ML pipeline.

Usage:
    uv run python scripts/validate_seoss33.py
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


def validate_parquet() -> bool:
    """Validate Parquet extraction quality.

    Returns:
        True if all validation checks pass, False otherwise.
    """
    output_dir = Path("data/processed/seoss33")
    summary_file = output_dir / "_summary.parquet"

    if not summary_file.exists():
        print(f"❌ Summary not found: {summary_file}")
        return False

    print(f"\n{'=' * 70}")
    print("SEOSS 33 PARQUET VALIDATION")
    print("=" * 70)

    # Load summary
    summary = pd.read_parquet(summary_file)

    print("\n📊 Summary Statistics")
    print("-" * 40)
    print(f"Projects:       {len(summary)}")
    print(f"Total issues:   {summary['total_issues'].sum():,}")
    print(f"With code:      {summary['issues_with_code'].sum():,}")
    print(f"Avg coverage:   {summary['code_coverage'].mean():.1%}")
    print(f"Total size:     {summary['file_size_mb'].sum():.1f} MB")

    # Run validation checks
    print(f"\n{'=' * 70}")
    print("VALIDATION CHECKS")
    print("=" * 70)

    checks = {
        "Total issues ≥ 250K": summary["total_issues"].sum() >= 250_000,
        "Code coverage ≥ 40%": summary["code_coverage"].mean() >= 0.40,
        "All 33 projects": len(summary) == 33,
        "Total size < 2GB": summary["file_size_mb"].sum() < 2000,
    }

    all_passed = True
    for check, passed in checks.items():
        status = "✅" if passed else "❌"
        print(f"{status} {check}")
        all_passed &= passed

    # Schema validation
    print(f"\n{'=' * 70}")
    print("SCHEMA VALIDATION")
    print("=" * 70)

    # Find a non-summary parquet file
    parquet_files = [f for f in output_dir.glob("*.parquet") if f.name != "_summary.parquet"]

    if not parquet_files:
        print("❌ No project Parquet files found")
        return False

    sample_file = parquet_files[0]
    schema = pq.read_schema(sample_file)

    print(f"Sample: {sample_file.name}")
    print(f"Columns: {schema.names}")

    # Check required columns
    required_cols = ["issue_key", "title", "code_signals", "created_at", "project"]
    missing_cols = [col for col in required_cols if col not in schema.names]

    if missing_cols:
        print(f"❌ Missing required columns: {missing_cols}")
        all_passed = False
    else:
        print("✅ All required columns present")

    # Load sample and check structure
    df = pd.read_parquet(sample_file)

    print(f"\n📋 Sample data from {sample_file.name}:")
    print(df[["issue_key", "title", "status"]].head(3).to_string(index=False))

    # Check nested structure
    print("\n🔧 Code signals structure:")
    sample_signal = df["code_signals"].iloc[0]

    if isinstance(sample_signal, dict):
        print("  Type: dict ✅")
        print(f"  Keys: {list(sample_signal.keys())}")

        required_keys = ["commits", "files", "commit_count", "file_count"]
        missing_keys = [k for k in required_keys if k not in sample_signal]

        if missing_keys:
            print(f"  ❌ Missing keys: {missing_keys}")
            all_passed = False
        else:
            print("  ✅ All required keys present")

        # Show example with code
        has_code = df[df["code_signals"].apply(lambda x: x["commit_count"] > 0)]
        if len(has_code) > 0:
            example = has_code.iloc[0]
            print("\n  Example (with code links):")
            print(f"    Issue: {example['issue_key']}")
            print(f"    Commits: {example['code_signals']['commit_count']}")
            print(f"    Files: {example['code_signals']['file_count']}")
            files_list = list(example["code_signals"]["files"])
            if len(files_list) > 0:
                print(f"    Sample file: {files_list[0]}")
    else:
        print(f"  ❌ Expected dict, got {type(sample_signal)}")
        all_passed = False

    # Performance test
    print(f"\n{'=' * 70}")
    print("PERFORMANCE TEST")
    print("=" * 70)

    start = time.time()
    all_data = []
    for parquet_file in parquet_files:
        df = pd.read_parquet(parquet_file)
        all_data.append(df)
    combined = pd.concat(all_data, ignore_index=True)
    elapsed = time.time() - start

    print(f"✅ Loaded {len(combined):,} issues in {elapsed:.2f}s")
    print(f"   Memory: {combined.memory_usage(deep=True).sum() / 1e6:.1f} MB")

    if elapsed > 30:
        print("⚠️  Load time > 30s (expected < 10s)")

    # Test column selection (should be faster)
    start = time.time()
    for parquet_file in parquet_files:
        _ = pd.read_parquet(parquet_file, columns=["issue_key", "title"])
    selective_elapsed = time.time() - start

    print(f"✅ Selective load (2 cols) in {selective_elapsed:.2f}s")

    # Final verdict
    print(f"\n{'=' * 70}")
    if all_passed:
        print("✅ ALL VALIDATION CHECKS PASSED")
        print("=" * 70)
        print("\n🚀 Dataset ready for CPPR pipeline!")
        return True
    else:
        print("❌ SOME VALIDATION CHECKS FAILED")
        print("=" * 70)
        print("\n⚠️  Review the issues above before proceeding.")
        return False


def main() -> None:
    """Run validation."""
    success = validate_parquet()
    exit(0 if success else 1)


if __name__ == "__main__":
    main()
