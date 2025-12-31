#!/usr/bin/env python
"""Extract SEOSS 33 SQLite databases to Parquet format.

This script extracts issue data with linked commits and file changes
from SEOSS 33 SQLite databases into efficient Parquet files optimized
for the CPPR ML pipeline.

Usage:
    uv run python scripts/extract_seoss33.py
    uv run python scripts/extract_seoss33.py --project kafka
    uv run python scripts/extract_seoss33.py --export-json
"""

from __future__ import annotations

import argparse
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd
from tqdm import tqdm


def extract_project_to_parquet(
    db_path: Path,
    output_dir: Path,
    export_json: bool = False,
) -> dict:
    """Extract one project from SQLite to Parquet.

    Args:
        db_path: Path to the SQLite database file.
        output_dir: Directory to save the Parquet file.
        export_json: If True, also export a JSON sample for debugging.

    Returns:
        Dictionary with extraction statistics.
    """
    conn = sqlite3.connect(db_path)
    project_name = db_path.stem

    print(f"\n{'=' * 70}")
    print(f"Extracting: {project_name}")
    print("=" * 70)

    # Step 1: Load issues into DataFrame
    print("📥 Loading issues...")
    issues_df = pd.read_sql_query(
        """
        SELECT
            issue_id,
            type as issue_type,
            created_date as created_at,
            resolved_date as resolved_at,
            summary as title,
            description as body,
            priority,
            status,
            resolution,
            assignee,
            reporter
        FROM issue
        WHERE summary IS NOT NULL
        """,
        conn,
    )
    print(f"   {len(issues_df):,} issues loaded")

    # Step 2: Get commits for each issue via change_set_link
    print("🔗 Linking commits...")
    commit_links = pd.read_sql_query(
        """
        SELECT
            csl.issue_id,
            cs.commit_hash,
            cs.message as commit_message,
            cs.committed_date as commit_date,
            cs.author,
            cs.is_merge
        FROM change_set_link csl
        JOIN change_set cs ON csl.commit_hash = cs.commit_hash
        """,
        conn,
    )
    print(f"   {len(commit_links):,} issue-commit links found")

    # Step 3: Get file changes for each commit
    print("📁 Linking files...")
    file_changes = pd.read_sql_query(
        """
        SELECT
            commit_hash,
            file_path,
            old_file_path,
            change_type,
            is_deleted,
            sum_added_lines,
            sum_removed_lines
        FROM code_change
        """,
        conn,
    )
    print(f"   {len(file_changes):,} file changes found")

    conn.close()

    # Step 4: Build code_signals nested structure
    print("🔨 Building code signals...")

    # Pre-group data for performance
    commits_by_issue = commit_links.groupby("issue_id")
    files_by_commit = file_changes.groupby("commit_hash")

    def build_code_signals(issue_id: str) -> dict:
        """Build code_signals dict for one issue."""
        # Get commits for this issue
        try:
            commits = commits_by_issue.get_group(issue_id)
        except KeyError:
            return {
                "commits": [],
                "files": [],
                "commit_count": 0,
                "file_count": 0,
                "lines_added": 0,
                "lines_removed": 0,
            }

        commit_hashes = commits["commit_hash"].tolist()

        # Get files for these commits
        all_files = []
        total_added = 0
        total_removed = 0

        for commit_hash in commit_hashes:
            try:
                commit_files = files_by_commit.get_group(commit_hash)
                all_files.extend(commit_files["file_path"].tolist())
                total_added += commit_files["sum_added_lines"].fillna(0).sum()
                total_removed += commit_files["sum_removed_lines"].fillna(0).sum()
            except KeyError:
                continue

        unique_files = list(set(all_files))

        return {
            "commits": commit_hashes,
            "files": unique_files,
            "commit_count": len(commit_hashes),
            "file_count": len(unique_files),
            "lines_added": int(total_added),
            "lines_removed": int(total_removed),
        }

    # Apply to all issues with progress bar
    tqdm.pandas(desc="Building signals")
    issues_df["code_signals"] = issues_df["issue_id"].progress_apply(build_code_signals)

    # Step 5: Add metadata columns
    issues_df["project"] = project_name
    issues_df["source"] = "SEOSS33"
    issues_df["extracted_at"] = datetime.now()

    # Rename issue_id to issue_key for consistency
    issues_df = issues_df.rename(columns={"issue_id": "issue_key"})

    # Step 6: Convert dates to proper datetime
    date_cols = ["created_at", "resolved_at", "extracted_at"]
    for col in date_cols:
        if col in issues_df.columns:
            issues_df[col] = pd.to_datetime(issues_df[col], errors="coerce")

    # Step 7: Save to Parquet
    output_file = output_dir / f"{project_name}.parquet"

    print("💾 Saving to Parquet...")
    issues_df.to_parquet(
        output_file,
        engine="pyarrow",
        compression="snappy",
        index=False,
    )

    # Get file size
    file_size_mb = output_file.stat().st_size / (1024**2)

    print(f"✅ Saved {len(issues_df):,} issues to {output_file.name}")
    print(f"   Size: {file_size_mb:.1f} MB")

    # Calculate stats
    issues_with_code = issues_df["code_signals"].apply(lambda x: x["commit_count"] > 0).sum()
    code_coverage = issues_with_code / len(issues_df) if len(issues_df) > 0 else 0

    print(f"   Code coverage: {code_coverage:.1%} ({issues_with_code:,} issues)")

    # Optional: Export JSON sample for debugging
    if export_json:
        export_json_sample(issues_df, output_dir / f"{project_name}_sample.json")

    return {
        "project": project_name,
        "total_issues": len(issues_df),
        "issues_with_code": int(issues_with_code),
        "code_coverage": float(code_coverage),
        "total_commits": len(commit_links["commit_hash"].unique()),
        "total_files": len(file_changes["file_path"].unique()),
        "file_size_mb": float(file_size_mb),
    }


def export_json_sample(df: pd.DataFrame, output_file: Path, n: int = 100) -> None:
    """Export first N issues as JSON for inspection.

    Args:
        df: DataFrame with issues.
        output_file: Path to save the JSON file.
        n: Number of issues to export.
    """
    sample = df.head(n).copy()

    # Convert to JSON-serializable format
    for col in ["created_at", "resolved_at", "extracted_at"]:
        if col in sample.columns:
            sample[col] = sample[col].astype(str)

    sample.to_json(output_file, orient="records", indent=2)
    print(f"   Sample JSON: {output_file.name} ({n} issues)")


def main() -> None:
    """Extract all SEOSS 33 projects to Parquet."""
    parser = argparse.ArgumentParser(description="Extract SEOSS 33 SQLite to Parquet format")
    parser.add_argument(
        "--project",
        type=str,
        help="Extract only a specific project (e.g., kafka)",
    )
    parser.add_argument(
        "--export-json",
        action="store_true",
        help="Also export JSON samples for debugging",
    )
    args = parser.parse_args()

    sqlite_dir = Path("data/raw/seoss33_sqlite")
    output_dir = Path("data/processed/seoss33")
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.project:
        db_files = [sqlite_dir / f"{args.project}.sqlite3"]
        if not db_files[0].exists():
            print(f"❌ Project not found: {db_files[0]}")
            return
    else:
        db_files = sorted(sqlite_dir.glob("*.sqlite3"))

    if not db_files:
        print(f"❌ No .sqlite3 files found in {sqlite_dir}")
        return

    print(f"\n{'=' * 70}")
    print("SEOSS 33 EXTRACTION TO PARQUET")
    print("=" * 70)
    print(f"Found {len(db_files)} SQLite database(s)")
    print(f"Output: {output_dir}\n")

    results = []

    for db_file in db_files:
        try:
            stats = extract_project_to_parquet(
                db_file,
                output_dir,
                export_json=args.export_json,
            )
            results.append(stats)

        except Exception as e:
            print(f"❌ {db_file.name}: {e}")
            import traceback

            traceback.print_exc()
            continue

    if not results:
        print("❌ No projects were extracted successfully")
        return

    # Create summary DataFrame
    summary_df = pd.DataFrame(results)
    summary_df = summary_df.sort_values("total_issues", ascending=False)

    # Save summary
    summary_df.to_parquet(
        output_dir / "_summary.parquet",
        engine="pyarrow",
        compression="snappy",
        index=False,
    )

    # Print final stats
    print(f"\n{'=' * 70}")
    print("EXTRACTION COMPLETE")
    print("=" * 70)
    print(f"Total projects:  {len(summary_df)}")
    print(f"Total issues:    {summary_df['total_issues'].sum():,}")
    print(f"With code:       {summary_df['issues_with_code'].sum():,}")
    print(f"Avg coverage:    {summary_df['code_coverage'].mean():.1%}")
    print(f"Total size:      {summary_df['file_size_mb'].sum():.1f} MB")
    print("\nTop 5 projects:")
    print(
        summary_df.head()[
            ["project", "total_issues", "issues_with_code", "code_coverage"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
