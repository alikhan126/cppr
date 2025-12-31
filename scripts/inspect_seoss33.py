#!/usr/bin/env python
"""Quick inspection of SEOSS 33 Parquet data.

This script provides quick inspection utilities for exploring
the extracted SEOSS 33 data.

Usage:
    uv run python scripts/inspect_seoss33.py              # Show summary
    uv run python scripts/inspect_seoss33.py kafka        # Inspect Kafka project
    uv run python scripts/inspect_seoss33.py kafka --full # Show more details
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def inspect_summary(output_dir: Path) -> None:
    """Show summary of all projects.

    Args:
        output_dir: Directory containing Parquet files.
    """
    summary_file = output_dir / "_summary.parquet"

    if not summary_file.exists():
        print(f"❌ Summary not found: {summary_file}")
        print("   Run scripts/extract_seoss33.py first")
        return

    summary = pd.read_parquet(summary_file)

    print(f"\n{'=' * 70}")
    print("SEOSS 33 SUMMARY")
    print("=" * 70)
    print(f"Total projects:     {len(summary)}")
    print(f"Total issues:       {summary['total_issues'].sum():,}")
    print(f"Issues with code:   {summary['issues_with_code'].sum():,}")
    print(f"Total size:         {summary['file_size_mb'].sum():.1f} MB")
    print(f"Avg code coverage:  {summary['code_coverage'].mean():.1%}")

    print("\n📊 All projects (sorted by issue count):")
    print("-" * 70)

    # Format for display
    display_df = summary.copy()
    display_df["coverage"] = display_df["code_coverage"].apply(lambda x: f"{x:.0%}")
    display_df["size"] = display_df["file_size_mb"].apply(lambda x: f"{x:.1f} MB")

    print(
        display_df[["project", "total_issues", "issues_with_code", "coverage", "size"]].to_string(
            index=False
        )
    )


def inspect_project(output_dir: Path, project: str, full: bool = False) -> None:
    """Inspect a specific project.

    Args:
        output_dir: Directory containing Parquet files.
        project: Project name to inspect.
        full: If True, show more detailed output.
    """
    file = output_dir / f"{project}.parquet"

    if not file.exists():
        print(f"❌ Not found: {file}")
        print("\nAvailable projects:")
        for f in sorted(output_dir.glob("*.parquet")):
            if f.name != "_summary.parquet":
                print(f"  - {f.stem}")
        return

    df = pd.read_parquet(file)

    print(f"\n{'=' * 70}")
    print(f"PROJECT: {project.upper()}")
    print("=" * 70)

    # Basic stats
    print("\n📊 Overview")
    print("-" * 40)
    print(f"Total issues:    {len(df):,}")
    print(f"Date range:      {df['created_at'].min()} to {df['created_at'].max()}")
    print(f"Columns:         {len(df.columns)}")

    # Issue type distribution
    print("\n📋 Issue Types")
    print("-" * 40)
    type_counts = df["issue_type"].value_counts()
    for issue_type, count in type_counts.head(10).items():
        pct = count / len(df) * 100
        print(f"  {issue_type:20s} {count:6,} ({pct:5.1f}%)")

    # Status distribution
    print("\n📋 Status Distribution")
    print("-" * 40)
    status_counts = df["status"].value_counts()
    for status, count in status_counts.head(10).items():
        pct = count / len(df) * 100
        print(f"  {status:20s} {count:6,} ({pct:5.1f}%)")

    # Code signal stats
    print("\n🔧 Code Signal Statistics")
    print("-" * 40)

    df["has_code"] = df["code_signals"].apply(lambda x: x["commit_count"] > 0)
    issues_with_code = df["has_code"].sum()
    coverage = issues_with_code / len(df)

    print(f"Issues with code: {issues_with_code:,} ({coverage:.1%})")

    with_code = df[df["has_code"]]
    if len(with_code) > 0:
        avg_commits = with_code["code_signals"].apply(lambda x: x["commit_count"]).mean()
        avg_files = with_code["code_signals"].apply(lambda x: x["file_count"]).mean()
        avg_added = with_code["code_signals"].apply(lambda x: x.get("lines_added", 0)).mean()
        avg_removed = with_code["code_signals"].apply(lambda x: x.get("lines_removed", 0)).mean()

        print(f"Avg commits/issue:  {avg_commits:.1f}")
        print(f"Avg files/issue:    {avg_files:.1f}")
        print(f"Avg lines added:    {avg_added:.0f}")
        print(f"Avg lines removed:  {avg_removed:.0f}")

    # Sample issues
    print("\n📝 Sample Issues")
    print("-" * 70)
    sample = df[["issue_key", "title", "issue_type", "status"]].head(10)
    for _, row in sample.iterrows():
        title = row["title"][:50] + "..." if len(row["title"]) > 50 else row["title"]
        print(f"  {row['issue_key']:15s} [{row['issue_type']:10s}] {title}")

    # Full details
    if full:
        print("\n🔍 Detailed Column Info")
        print("-" * 40)
        for col in df.columns:
            dtype = df[col].dtype
            non_null = df[col].notna().sum()
            print(f"  {col:20s} {str(dtype):15s} {non_null:,} non-null")

        # Show example with code
        print("\n🔗 Example Issue with Code Links")
        print("-" * 70)

        with_code = df[df["has_code"]]
        if len(with_code) > 0:
            example = with_code.iloc[0]
            print(f"Issue:       {example['issue_key']}")
            print(f"Title:       {example['title'][:70]}")
            print(f"Type:        {example['issue_type']}")
            print(f"Status:      {example['status']}")

            signals = example["code_signals"]
            print("\nCode Signals:")
            print(f"  Commits:       {signals['commit_count']}")
            print(f"  Files:         {signals['file_count']}")
            print(f"  Lines added:   {signals.get('lines_added', 'N/A')}")
            print(f"  Lines removed: {signals.get('lines_removed', 'N/A')}")

            if len(signals["commits"]) > 0:
                print("\n  Commit hashes (first 5):")
                for h in list(signals["commits"])[:5]:
                    print(f"    - {h}")

            if len(signals["files"]) > 0:
                print("\n  Changed files (first 10):")
                for f in list(signals["files"])[:10]:
                    print(f"    - {f}")

    # Memory usage
    print("\n💾 Memory Usage")
    print("-" * 40)
    mem_mb = df.memory_usage(deep=True).sum() / 1e6
    file_size = file.stat().st_size / 1e6
    print(f"In memory:   {mem_mb:.1f} MB")
    print(f"On disk:     {file_size:.1f} MB")


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Inspect SEOSS 33 Parquet data")
    parser.add_argument(
        "project",
        nargs="?",
        help="Project name to inspect (e.g., kafka). Omit for summary.",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Show full details for a project",
    )
    args = parser.parse_args()

    output_dir = Path("data/processed/seoss33")

    if not output_dir.exists():
        print(f"❌ Output directory not found: {output_dir}")
        print("   Run scripts/extract_seoss33.py first")
        return

    if args.project:
        inspect_project(output_dir, args.project, full=args.full)
    else:
        inspect_summary(output_dir)


if __name__ == "__main__":
    main()
