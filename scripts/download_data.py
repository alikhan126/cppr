#!/usr/bin/env python3
"""Download GitHub issue data for CPPR training.

This script fetches issue data from specified GitHub repositories
and saves them in Parquet format for efficient processing.

Usage:
    uv run python scripts/download_data.py
    uv run python scripts/download_data.py --repo kubernetes/kubernetes --limit 1000
"""

import os
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

# Add src to path for local imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def get_github_token() -> str | None:
    """Get GitHub token from environment."""
    return os.environ.get("GITHUB_TOKEN")


def fetch_issues(
    repo: str,
    token: str | None = None,
    limit: int | None = None,
    state: str = "closed",
) -> list[dict]:
    """Fetch issues from a GitHub repository.

    Args:
        repo: Repository in format 'owner/name'.
        token: GitHub personal access token.
        limit: Maximum number of issues to fetch (None = all).
        state: Issue state filter ('open', 'closed', 'all').

    Returns:
        List of issue dictionaries.
    """
    headers = {"Accept": "application/vnd.github.v3+json"}
    if token:
        headers["Authorization"] = f"token {token}"

    issues = []
    page = 1
    per_page = 100

    base_url = f"https://api.github.com/repos/{repo}/issues"

    with tqdm(desc=f"Fetching {repo} issues", unit="issues") as pbar:
        while True:
            params = {
                "state": state,
                "per_page": per_page,
                "page": page,
                "sort": "created",
                "direction": "asc",
            }

            response = requests.get(base_url, headers=headers, params=params, timeout=30)

            if response.status_code == 403:
                # Rate limited
                reset_time = int(response.headers.get("X-RateLimit-Reset", 0))
                wait_time = max(reset_time - time.time(), 60)
                print(f"\nRate limited. Waiting {wait_time:.0f}s...")
                time.sleep(wait_time)
                continue

            response.raise_for_status()
            page_issues = response.json()

            if not page_issues:
                break

            # Filter out pull requests (they appear in issues endpoint)
            page_issues = [i for i in page_issues if "pull_request" not in i]

            issues.extend(page_issues)
            pbar.update(len(page_issues))

            if limit and len(issues) >= limit:
                issues = issues[:limit]
                break

            page += 1

            # Respect rate limits
            remaining = int(response.headers.get("X-RateLimit-Remaining", 100))
            if remaining < 10:
                time.sleep(1)

    return issues


def process_issues(issues: list[dict]) -> pd.DataFrame:
    """Process raw issue data into a DataFrame.

    Args:
        issues: List of raw issue dictionaries from GitHub API.

    Returns:
        Processed DataFrame with standardized columns.
    """
    records = []

    for issue in issues:
        labels = [label["name"] for label in issue.get("labels", [])]

        record = {
            "number": issue["number"],
            "title": issue["title"],
            "body": issue.get("body"),
            "state": issue["state"],
            "created_at": issue["created_at"],
            "closed_at": issue.get("closed_at"),
            "html_url": issue["html_url"],
            "user_login": issue["user"]["login"] if issue.get("user") else None,
            "labels": labels,
            "comments": issue.get("comments", 0),
            "reactions_total": issue.get("reactions", {}).get("total_count", 0),
        }
        records.append(record)

    df = pd.DataFrame(records)

    # Convert datetime columns
    df["created_at"] = pd.to_datetime(df["created_at"])
    df["closed_at"] = pd.to_datetime(df["closed_at"])

    return df


def main() -> None:
    """Main entry point for data download."""
    import argparse

    parser = argparse.ArgumentParser(description="Download GitHub issue data")
    parser.add_argument(
        "--repo",
        type=str,
        default="kubernetes/kubernetes",
        help="Repository to download (owner/name)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/raw",
        help="Output directory for data",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of issues to download",
    )
    parser.add_argument(
        "--state",
        type=str,
        default="closed",
        choices=["open", "closed", "all"],
        help="Issue state filter",
    )
    args = parser.parse_args()

    # Get token
    token = get_github_token()
    if not token:
        print("Warning: GITHUB_TOKEN not set. Rate limits will be restrictive.")
        print("Set it with: export GITHUB_TOKEN=ghp_your_token_here")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Fetch issues
    print(f"Downloading issues from {args.repo}...")
    issues = fetch_issues(args.repo, token=token, limit=args.limit, state=args.state)
    print(f"Downloaded {len(issues)} issues")

    # Process and save
    df = process_issues(issues)

    # Generate filename from repo name
    repo_name = args.repo.replace("/", "_")
    timestamp = datetime.now().strftime("%Y%m%d")
    output_file = output_dir / f"{repo_name}_issues_{timestamp}.parquet"

    df.to_parquet(output_file, index=False)
    print(f"Saved to {output_file}")

    # Print summary
    print("\nSummary:")
    print(f"  Total issues: {len(df)}")
    print(f"  Date range: {df['created_at'].min()} to {df['created_at'].max()}")
    print(f"  Unique labels: {df['labels'].explode().nunique()}")


if __name__ == "__main__":
    main()
