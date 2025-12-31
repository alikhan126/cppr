"""GitHub Issues Scraper for CPPR.

A robust GitHub API client to scrape issues with rate limiting,
checkpoint/resume capability, and data validation.

Usage (CLI):
    uv run python -m cppr.data.scraper \\
        --repo kubernetes/kubernetes \\
        --output data/raw/kubernetes_issues.json \\
        --checkpoint-every 1000

Usage (Python):
    from cppr.data.scraper import GitHubIssuesScraper

    scraper = GitHubIssuesScraper(
        repo="kubernetes/kubernetes",
        output_path="data/raw/kubernetes_issues.json"
    )
    scraper.scrape_all_issues()
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from loguru import logger
from tqdm import tqdm

# Load .env file for GITHUB_TOKEN
load_dotenv()


@dataclass
class ScraperConfig:
    """Configuration for the GitHub Issues Scraper."""

    # API settings
    api_url: str = "https://api.github.com"
    timeout: int = 30
    retry_attempts: int = 3
    backoff_factor: float = 2.0

    # Rate limiting
    rate_limit_buffer: int = 100  # Requests to keep in reserve
    rate_limit_sleep_buffer: int = 60  # Extra seconds to wait after reset

    # Checkpointing
    checkpoint_interval: int = 1000

    # Validation
    min_word_count: int = 10
    require_sig_label: bool = False  # Set False to collect ALL issues

    # Filtering
    exclude_bots: bool = True
    bot_patterns: list[str] = field(
        default_factory=lambda: [
            "k8s-ci-robot",
            "k8s-merge-robot",
            "k8s-cherrypick-robot",
            "fejta-bot",
            "k8s-triage-robot",
        ]
    )
    exclude_labels: list[str] = field(
        default_factory=lambda: [
            "lifecycle/rotten",
            "triage/duplicate",
        ]
    )


class GitHubAPIError(Exception):
    """Custom exception for GitHub API errors."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class GitHubIssuesScraper:
    """Scrape GitHub issues with robust error handling.

    Features:
    - Automatic rate limit handling with exponential backoff
    - Checkpoint/resume capability for long-running scrapes
    - Progress tracking with tqdm
    - Data validation and filtering
    - SIG label extraction for Kubernetes

    Example:
        >>> scraper = GitHubIssuesScraper(
        ...     repo="kubernetes/kubernetes",
        ...     output_path="data/raw/k8s_issues.json"
        ... )
        >>> issues = scraper.scrape_all_issues()
        >>> print(f"Scraped {len(issues)} issues")
    """

    def __init__(
        self,
        repo: str,
        output_path: str | Path,
        checkpoint_path: str | Path | None = None,
        github_token: str | None = None,
        config: ScraperConfig | None = None,
        state: str = "all",
        since: datetime | None = None,
        until: datetime | None = None,
    ):
        """Initialize the scraper.

        Args:
            repo: Repository in format 'owner/name'.
            output_path: Path to save the final JSON output.
            checkpoint_path: Path for checkpoint file (default: output_path + .checkpoint).
            github_token: GitHub personal access token (default: from GITHUB_TOKEN env).
            config: Scraper configuration (default: ScraperConfig()).
            state: Issue state filter ('open', 'closed', 'all').
            since: Only fetch issues created after this date.
            until: Only fetch issues created before this date.
        """
        self.repo = repo
        self.output_path = Path(output_path)
        self.checkpoint_path = Path(checkpoint_path or f"{output_path}.checkpoint")
        self.partial_path = Path(f"{output_path}.partial")
        self.config = config or ScraperConfig()
        self.state = state
        self.since = since
        self.until = until

        # Get token
        self.token = github_token or os.environ.get("GITHUB_TOKEN")
        if not self.token:
            logger.warning(
                "GITHUB_TOKEN not set. Rate limits will be restrictive (60/hour vs 5000/hour)."
            )

        # Setup session
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Accept": "application/vnd.github.v3+json",
                "User-Agent": "CPPR-Scraper/1.0",
            }
        )
        if self.token:
            self.session.headers["Authorization"] = f"token {self.token}"

        # State
        self.issues_collected: list[dict[str, Any]] = []
        self.last_issue_number: int = 0
        self.rate_limit_remaining: int = 5000 if self.token else 60
        self.stats = {
            "total_fetched": 0,
            "filtered_no_sig": 0,
            "filtered_short": 0,
            "filtered_bot": 0,
            "filtered_excluded_label": 0,
            "api_calls": 0,
            "rate_limit_waits": 0,
        }

    def scrape_all_issues(
        self, dry_run: bool = False, limit: int | None = None
    ) -> list[dict[str, Any]]:
        """Scrape all issues from the repository.

        Args:
            dry_run: If True, only scrape first 100 issues for testing.
            limit: Maximum number of issues to scrape.

        Returns:
            List of validated issue dictionaries.
        """
        # Fetch current rate limit
        self._check_rate_limit()

        # Show startup info
        token_status = "✅ Token loaded" if self.token else "❌ No token (rate limited!)"
        rate_total = 5000 if self.token else 60
        logger.info(f"📥 Starting scrape of {self.repo}")
        logger.info(f"   Output: {self.output_path}")
        logger.info(f"   State filter: {self.state}")
        logger.info(f"   {token_status}")
        logger.info(f"   Rate limit: {self.rate_limit_remaining}/{rate_total} requests/hour")

        if dry_run:
            logger.info("🧪 DRY RUN MODE - scraping first 100 issues only")
            limit = 100

        # Load checkpoint if exists
        self._load_checkpoint()

        if self.issues_collected:
            logger.info(f"📂 Resuming from checkpoint: {len(self.issues_collected)} issues")

        # Get total count for progress bar
        total_count = self._get_issue_count()
        logger.info(f"📊 Total issues in repo (estimate): {total_count:,}")
        logger.info(f"📊 Target to download: {limit if limit else total_count:,}")

        # Calculate effective limit
        effective_limit = limit if limit else total_count

        # Scrape with progress bar
        try:
            self._scrape_paginated(effective_limit)
        except KeyboardInterrupt:
            logger.warning("⚠️ Interrupted! Saving checkpoint...")
            self._save_checkpoint()
            raise

        # Save final output
        self._save_final()

        # Print summary
        self._print_summary()

        return self.issues_collected

    def _get_issue_count(self) -> int:
        """Get total issue count from repository."""
        url = f"{self.config.api_url}/repos/{self.repo}"

        try:
            response = self._make_request(url)
            data = response.json()

            open_count: int = data.get("open_issues_count", 0)
            if self.state == "all":
                return open_count + self._estimate_closed_issues()
            elif self.state == "open":
                return open_count
            else:
                return self._estimate_closed_issues()
        except Exception as e:
            logger.warning(f"Could not get issue count: {e}")
            return 100000  # Default estimate for Kubernetes

    def _estimate_closed_issues(self) -> int:
        """Estimate closed issues (GitHub doesn't provide this directly)."""
        # For Kubernetes, we know it's roughly 100K+ total
        # This is just for progress bar estimation
        return 100000

    def _scrape_paginated(self, limit: int) -> None:
        """Scrape issues with pagination."""
        base_url = f"{self.config.api_url}/repos/{self.repo}/issues"
        page = 1
        per_page = 100  # GitHub max

        # If resuming, calculate starting page
        if self.last_issue_number > 0:
            # Skip to where we left off by using 'since' parameter
            logger.info(f"Resuming from issue #{self.last_issue_number}")

        def get_rate_limit_str() -> str:
            """Get current rate limit as a string."""
            remaining = self.rate_limit_remaining
            total = 5000 if self.token else 60
            return f"Rate: {remaining}/{total}"

        with tqdm(
            total=limit,
            initial=len(self.issues_collected),
            desc=f"Issues [0/{limit}] {get_rate_limit_str()}",
            unit="issues",
            bar_format="{desc} |{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
        ) as pbar:
            while len(self.issues_collected) < limit:
                # Update progress bar description with current stats
                collected = len(self.issues_collected)
                pbar.set_description(f"Issues [{collected}/{limit}] {get_rate_limit_str()}")

                # Build request params
                params: dict[str, Any] = {
                    "state": self.state,
                    "per_page": per_page,
                    "page": page,
                    "sort": "created",
                    "direction": "asc",
                }

                if self.since:
                    params["since"] = self.since.isoformat()

                # Make request with retry
                try:
                    response = self._make_request(base_url, params=params)
                except GitHubAPIError as e:
                    logger.error(f"API error: {e}")
                    break

                page_issues = response.json()

                if not page_issues:
                    logger.info("No more issues to fetch")
                    break

                # Process each issue
                new_issues = 0
                for raw_issue in page_issues:
                    # Skip pull requests (they appear in issues endpoint)
                    if "pull_request" in raw_issue:
                        continue

                    # Skip if we've already processed this issue (checkpoint resume)
                    if raw_issue["number"] <= self.last_issue_number:
                        continue

                    # Check date filter
                    if self.until:
                        created_at = datetime.fromisoformat(
                            raw_issue["created_at"].replace("Z", "+00:00")
                        )
                        if created_at > self.until:
                            logger.info(f"Reached until date: {self.until}")
                            return

                    # Extract and validate
                    issue_data = self._extract_issue_data(raw_issue)
                    self.stats["total_fetched"] += 1

                    if self._validate_issue(issue_data):
                        self.issues_collected.append(issue_data)
                        self.last_issue_number = issue_data["number"]
                        new_issues += 1

                pbar.update(new_issues)
                # Update description after fetching to show latest rate limit
                collected = len(self.issues_collected)
                pbar.set_description(f"Issues [{collected}/{limit}] {get_rate_limit_str()}")
                page += 1

                # Checkpoint periodically
                if len(self.issues_collected) % self.config.checkpoint_interval == 0:
                    self._save_checkpoint()

                # Check limit
                if len(self.issues_collected) >= limit:
                    break

    def _make_request(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        method: str = "GET",
    ) -> requests.Response:
        """Make an API request with rate limit handling and retries."""
        self.stats["api_calls"] += 1

        for attempt in range(self.config.retry_attempts):
            try:
                # Check rate limit before request
                self._check_rate_limit()

                response = self.session.request(
                    method,
                    url,
                    params=params,
                    timeout=self.config.timeout,
                )

                # Update rate limit from response headers
                if "X-RateLimit-Remaining" in response.headers:
                    self.rate_limit_remaining = int(response.headers["X-RateLimit-Remaining"])

                if response.status_code == 200:
                    return response

                if response.status_code == 403:
                    # Rate limited
                    self._handle_rate_limit(response)
                    continue

                if response.status_code == 404:
                    raise GitHubAPIError(f"Repository not found: {url}", 404)

                if response.status_code >= 500:
                    # Server error, retry with backoff
                    wait_time = self.config.backoff_factor**attempt
                    logger.warning(f"Server error {response.status_code}, retrying in {wait_time}s")
                    time.sleep(wait_time)
                    continue

                response.raise_for_status()

            except requests.RequestException as e:
                if attempt < self.config.retry_attempts - 1:
                    wait_time = self.config.backoff_factor**attempt
                    logger.warning(f"Request failed: {e}, retrying in {wait_time}s")
                    time.sleep(wait_time)
                else:
                    raise GitHubAPIError(
                        f"Request failed after {self.config.retry_attempts} attempts: {e}"
                    ) from e

        raise GitHubAPIError(f"Max retries exceeded for {url}")

    def _check_rate_limit(self) -> None:
        """Check rate limit and wait if necessary."""
        url = f"{self.config.api_url}/rate_limit"

        try:
            response = self.session.get(url, timeout=10)
            if response.status_code == 200:
                data = response.json()
                remaining = data["resources"]["core"]["remaining"]
                reset_time = data["resources"]["core"]["reset"]

                # Update stored rate limit
                self.rate_limit_remaining = remaining

                if remaining < self.config.rate_limit_buffer:
                    self._wait_for_reset(reset_time)
        except Exception as e:
            logger.debug(f"Could not check rate limit: {e}")

    def _handle_rate_limit(self, response: requests.Response) -> None:
        """Handle rate limit response."""
        reset_time = int(response.headers.get("X-RateLimit-Reset", 0))
        self._wait_for_reset(reset_time)

    def _wait_for_reset(self, reset_time: int) -> None:
        """Wait until rate limit resets."""
        wait_time = max(reset_time - time.time(), 0) + self.config.rate_limit_sleep_buffer

        self.stats["rate_limit_waits"] += 1
        logger.warning(f"⏳ Rate limit reached. Waiting {wait_time / 60:.1f} minutes...")

        # Save checkpoint before sleeping
        self._save_checkpoint()

        # Sleep with periodic updates
        with tqdm(total=int(wait_time), desc="Rate limit wait", unit="s") as pbar:
            start = time.time()
            while time.time() - start < wait_time:
                time.sleep(min(10, wait_time - (time.time() - start)))
                pbar.update(min(10, int(wait_time - pbar.n)))

    def _extract_issue_data(self, raw_issue: dict[str, Any]) -> dict[str, Any]:
        """Extract relevant fields from raw GitHub issue."""
        labels = [label["name"] for label in raw_issue.get("labels", [])]

        return {
            "number": raw_issue["number"],
            "title": raw_issue["title"],
            "body": raw_issue.get("body") or "",
            "state": raw_issue["state"],
            "labels": labels,
            "sig_labels": self._extract_sig_labels(labels),
            "kind_labels": self._extract_prefixed_labels(labels, "kind/"),
            "priority_labels": self._extract_prefixed_labels(labels, "priority/"),
            "area_labels": self._extract_prefixed_labels(labels, "area/"),
            "created_at": raw_issue["created_at"],
            "updated_at": raw_issue["updated_at"],
            "closed_at": raw_issue.get("closed_at"),
            "comments_count": raw_issue.get("comments", 0),
            "url": raw_issue["html_url"],
            "user_login": raw_issue["user"]["login"] if raw_issue.get("user") else None,
            "user_type": raw_issue["user"]["type"] if raw_issue.get("user") else None,
            "reactions_total": raw_issue.get("reactions", {}).get("total_count", 0),
            # Placeholder for PR linking (CPPR-8)
            "linked_prs": [],
            # Metadata
            "scraped_at": datetime.utcnow().isoformat(),
        }

    def _extract_sig_labels(self, labels: list[str]) -> list[str]:
        """Extract SIG team labels (sig/node → node)."""
        return self._extract_prefixed_labels(labels, "sig/")

    def _extract_prefixed_labels(self, labels: list[str], prefix: str) -> list[str]:
        """Extract labels with a given prefix and remove the prefix."""
        return [label[len(prefix) :] for label in labels if label.startswith(prefix)]

    def _validate_issue(self, issue: dict[str, Any]) -> bool:
        """Validate issue meets quality criteria."""
        # Check for excluded labels
        for label in issue["labels"]:
            if label in self.config.exclude_labels:
                self.stats["filtered_excluded_label"] += 1
                return False

        # Check for bot authors
        if self.config.exclude_bots:
            user = issue.get("user_login", "")
            if user and any(bot in user.lower() for bot in self.config.bot_patterns):
                self.stats["filtered_bot"] += 1
                return False

        # Require SIG label
        if self.config.require_sig_label and not issue["sig_labels"]:
            self.stats["filtered_no_sig"] += 1
            return False

        # Minimum word count
        text = f"{issue['title']} {issue['body']}"
        word_count = len(text.split())
        if word_count < self.config.min_word_count:
            self.stats["filtered_short"] += 1
            return False

        return True

    def _save_checkpoint(self) -> None:
        """Save progress checkpoint."""
        checkpoint_data = {
            "repo": self.repo,
            "issues_collected": len(self.issues_collected),
            "last_issue_number": self.last_issue_number,
            "stats": self.stats,
            "timestamp": datetime.utcnow().isoformat(),
        }

        # Save checkpoint metadata
        with open(self.checkpoint_path, "w") as f:
            json.dump(checkpoint_data, f, indent=2)

        # Save partial data
        with open(self.partial_path, "w") as f:
            json.dump(self.issues_collected, f)

        logger.debug(f"💾 Checkpoint saved: {len(self.issues_collected)} issues")

    def _load_checkpoint(self) -> None:
        """Load checkpoint if exists."""
        if not self.checkpoint_path.exists():
            return

        try:
            with open(self.checkpoint_path) as f:
                checkpoint = json.load(f)

            # Verify it's for the same repo
            if checkpoint.get("repo") != self.repo:
                logger.warning("Checkpoint is for different repo, ignoring")
                return

            self.last_issue_number = checkpoint.get("last_issue_number", 0)
            self.stats = checkpoint.get("stats", self.stats)

            # Load partial data
            if self.partial_path.exists():
                with open(self.partial_path) as f:
                    self.issues_collected = json.load(f)

        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"Could not load checkpoint: {e}")

    def _save_final(self) -> None:
        """Save final dataset and cleanup checkpoints."""
        # Create output directory
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        # TODO(productionize): Switch to Parquet format for better compression
        # and query performance. JSON is used during development for easier
        # debugging and human-readability. Change would require:
        # 1. df = pd.DataFrame(self.issues_collected)
        # 2. df.to_parquet(self.output_path, index=False)
        # 3. Update checkpoint system for streaming Parquet writes
        # 4. Update dvc.yaml output paths to .parquet

        # Save final JSON
        with open(self.output_path, "w") as f:
            json.dump(self.issues_collected, f, indent=2)

        logger.info(f"✅ Saved {len(self.issues_collected)} issues to {self.output_path}")

        # Cleanup checkpoint files
        if self.checkpoint_path.exists():
            self.checkpoint_path.unlink()
        if self.partial_path.exists():
            self.partial_path.unlink()

    def _print_summary(self) -> None:
        """Print scraping summary."""
        print("\n" + "=" * 50)
        print("📊 SCRAPING SUMMARY")
        print("=" * 50)
        print(f"Repository:           {self.repo}")
        print(f"Issues collected:     {len(self.issues_collected):,}")
        print(f"Total fetched:        {self.stats['total_fetched']:,}")
        print(f"API calls made:       {self.stats['api_calls']:,}")
        print(f"Rate limit waits:     {self.stats['rate_limit_waits']}")
        print("\nFiltered out:")
        print(f"  - No SIG label:     {self.stats['filtered_no_sig']:,}")
        print(f"  - Too short:        {self.stats['filtered_short']:,}")
        print(f"  - Bot authors:      {self.stats['filtered_bot']:,}")
        print(f"  - Excluded labels:  {self.stats['filtered_excluded_label']:,}")

        if self.issues_collected:
            # Calculate unique SIGs
            all_sigs = set()
            for issue in self.issues_collected:
                all_sigs.update(issue.get("sig_labels", []))
            print(f"\nUnique SIG labels:    {len(all_sigs)}")
            print(f"SIGs found:           {sorted(all_sigs)[:10]}...")

        print(f"\nOutput saved to:      {self.output_path}")
        print("=" * 50)


def main() -> None:
    """CLI entry point for the scraper."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Scrape GitHub issues with checkpointing and rate limit handling",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Scrape all Kubernetes issues
  uv run python -m cppr.data.scraper --repo kubernetes/kubernetes --output data/raw/k8s_issues.json

  # Dry run (first 100 issues only)
  uv run python -m cppr.data.scraper --repo kubernetes/kubernetes --output test.json --dry-run

  # Resume from checkpoint
  uv run python -m cppr.data.scraper --repo kubernetes/kubernetes --output data/raw/k8s_issues.json

  # Scrape with date range
  uv run python -m cppr.data.scraper --repo kubernetes/kubernetes --output test.json --since 2020-01-01
        """,
    )
    parser.add_argument(
        "--repo",
        type=str,
        default="kubernetes/kubernetes",
        help="Repository in format owner/name (default: kubernetes/kubernetes)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/raw/kubernetes_issues.json",
        help="Output JSON file path",
    )
    parser.add_argument(
        "--state",
        type=str,
        choices=["open", "closed", "all"],
        default="all",
        help="Issue state filter (default: all)",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=1000,
        help="Save checkpoint every N issues (default: 1000)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of issues to scrape",
    )
    parser.add_argument(
        "--since",
        type=str,
        default=None,
        help="Only fetch issues created after this date (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--until",
        type=str,
        default=None,
        help="Only fetch issues created before this date (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Test mode: scrape first 100 issues only",
    )
    parser.add_argument(
        "--no-sig-filter",
        action="store_true",
        help="Don't require SIG labels (useful for non-Kubernetes repos)",
    )
    parser.add_argument(
        "--min-words",
        type=int,
        default=10,
        help="Minimum word count for valid issues (default: 10)",
    )

    args = parser.parse_args()

    # Parse dates
    since = datetime.fromisoformat(args.since) if args.since else None
    until = datetime.fromisoformat(args.until) if args.until else None

    # Create config
    config = ScraperConfig(
        checkpoint_interval=args.checkpoint_every,
        require_sig_label=not args.no_sig_filter,
        min_word_count=args.min_words,
    )

    # Create and run scraper
    scraper = GitHubIssuesScraper(
        repo=args.repo,
        output_path=args.output,
        config=config,
        state=args.state,
        since=since,
        until=until,
    )

    try:
        scraper.scrape_all_issues(dry_run=args.dry_run, limit=args.limit)
    except KeyboardInterrupt:
        print("\n⚠️ Scraping interrupted. Checkpoint saved - run again to resume.")


if __name__ == "__main__":
    main()
