"""Unit tests for the GitHub Issues Scraper."""

import json
from pathlib import Path

import pytest

from cppr.data.scraper import GitHubIssuesScraper, ScraperConfig


@pytest.fixture
def scraper_config() -> ScraperConfig:
    """Create a test scraper config."""
    return ScraperConfig(
        checkpoint_interval=10,
        min_word_count=5,
        require_sig_label=True,
    )


@pytest.fixture
def temp_output_path(tmp_path: Path) -> Path:
    """Create a temporary output path."""
    return tmp_path / "test_issues.json"


@pytest.fixture
def scraper(temp_output_path: Path, scraper_config: ScraperConfig) -> GitHubIssuesScraper:
    """Create a test scraper instance."""
    return GitHubIssuesScraper(
        repo="test/repo",
        output_path=temp_output_path,
        config=scraper_config,
        github_token="test_token",
    )


class TestSigLabelExtraction:
    """Tests for SIG label extraction."""

    def test_extract_sig_labels_basic(self, scraper: GitHubIssuesScraper) -> None:
        """Test basic SIG label extraction."""
        labels = ["sig/node", "kind/bug", "sig/storage", "priority/p1"]
        result = scraper._extract_sig_labels(labels)
        assert result == ["node", "storage"]

    def test_extract_sig_labels_empty(self, scraper: GitHubIssuesScraper) -> None:
        """Test extraction with no SIG labels."""
        labels = ["kind/bug", "priority/p1"]
        result = scraper._extract_sig_labels(labels)
        assert result == []

    def test_extract_sig_labels_all_sigs(self, scraper: GitHubIssuesScraper) -> None:
        """Test with only SIG labels."""
        labels = ["sig/api-machinery", "sig/node", "sig/network"]
        result = scraper._extract_sig_labels(labels)
        assert result == ["api-machinery", "node", "network"]

    def test_extract_prefixed_labels_kind(self, scraper: GitHubIssuesScraper) -> None:
        """Test extraction of kind labels."""
        labels = ["sig/node", "kind/bug", "kind/feature", "priority/p1"]
        result = scraper._extract_prefixed_labels(labels, "kind/")
        assert result == ["bug", "feature"]

    def test_extract_prefixed_labels_priority(self, scraper: GitHubIssuesScraper) -> None:
        """Test extraction of priority labels."""
        labels = ["sig/node", "priority/p0", "priority/critical-urgent"]
        result = scraper._extract_prefixed_labels(labels, "priority/")
        assert result == ["p0", "critical-urgent"]


class TestIssueValidation:
    """Tests for issue validation logic."""

    def test_validate_issue_valid(self, scraper: GitHubIssuesScraper) -> None:
        """Test validation of a valid issue."""
        issue = {
            "number": 123,
            "title": "Fix kubelet memory leak in node controller",
            "body": "Detailed description of the memory leak issue that affects production.",
            "labels": ["sig/node", "kind/bug"],
            "sig_labels": ["node"],
            "kind_labels": ["bug"],
            "priority_labels": [],
            "area_labels": [],
            "created_at": "2020-01-01T00:00:00Z",
            "user_login": "developer123",
            "user_type": "User",
        }
        assert scraper._validate_issue(issue) is True

    def test_validate_issue_no_sig_label(self, scraper: GitHubIssuesScraper) -> None:
        """Test validation rejects issues without SIG labels."""
        issue = {
            "number": 123,
            "title": "Fix something",
            "body": "Description of the issue that needs fixing.",
            "labels": ["kind/bug"],
            "sig_labels": [],
            "created_at": "2020-01-01T00:00:00Z",
            "user_login": "developer",
            "user_type": "User",
        }
        assert scraper._validate_issue(issue) is False

    def test_validate_issue_too_short(self, scraper: GitHubIssuesScraper) -> None:
        """Test validation rejects short issues."""
        issue = {
            "number": 123,
            "title": "Fix bug",
            "body": "",
            "labels": ["sig/node"],
            "sig_labels": ["node"],
            "created_at": "2020-01-01T00:00:00Z",
            "user_login": "developer",
            "user_type": "User",
        }
        assert scraper._validate_issue(issue) is False

    def test_validate_issue_bot_author(self, scraper: GitHubIssuesScraper) -> None:
        """Test validation rejects bot-authored issues."""
        issue = {
            "number": 123,
            "title": "Automatic update from k8s-ci-robot for dependencies",
            "body": "This is an automated update that changes many dependency versions.",
            "labels": ["sig/node"],
            "sig_labels": ["node"],
            "created_at": "2020-01-01T00:00:00Z",
            "user_login": "k8s-ci-robot",
            "user_type": "Bot",
        }
        assert scraper._validate_issue(issue) is False

    def test_validate_issue_excluded_label(self, scraper: GitHubIssuesScraper) -> None:
        """Test validation rejects issues with excluded labels."""
        issue = {
            "number": 123,
            "title": "Old issue that should be considered for removal",
            "body": "This issue has been open for a long time without activity.",
            "labels": ["sig/node", "lifecycle/rotten"],
            "sig_labels": ["node"],
            "created_at": "2020-01-01T00:00:00Z",
            "user_login": "developer",
            "user_type": "User",
        }
        assert scraper._validate_issue(issue) is False


class TestIssueDataExtraction:
    """Tests for issue data extraction."""

    def test_extract_issue_data(self, scraper: GitHubIssuesScraper) -> None:
        """Test extraction of issue data from raw API response."""
        raw_issue = {
            "number": 12345,
            "title": "Test Issue Title",
            "body": "Test issue body content",
            "state": "open",
            "labels": [
                {"name": "sig/node"},
                {"name": "kind/bug"},
                {"name": "priority/p1"},
            ],
            "created_at": "2020-01-15T10:30:00Z",
            "updated_at": "2020-01-20T14:22:00Z",
            "closed_at": None,
            "comments": 5,
            "html_url": "https://github.com/test/repo/issues/12345",
            "user": {
                "login": "testuser",
                "type": "User",
            },
            "reactions": {"total_count": 10},
        }

        result = scraper._extract_issue_data(raw_issue)

        assert result["number"] == 12345
        assert result["title"] == "Test Issue Title"
        assert result["body"] == "Test issue body content"
        assert result["state"] == "open"
        assert result["labels"] == ["sig/node", "kind/bug", "priority/p1"]
        assert result["sig_labels"] == ["node"]
        assert result["kind_labels"] == ["bug"]
        assert result["priority_labels"] == ["p1"]
        assert result["user_login"] == "testuser"
        assert result["comments_count"] == 5
        assert result["reactions_total"] == 10
        assert result["linked_prs"] == []  # Placeholder for CPPR-8

    def test_extract_issue_data_missing_body(self, scraper: GitHubIssuesScraper) -> None:
        """Test extraction handles missing body."""
        raw_issue = {
            "number": 123,
            "title": "Issue without body",
            "body": None,
            "state": "open",
            "labels": [],
            "created_at": "2020-01-15T10:30:00Z",
            "updated_at": "2020-01-20T14:22:00Z",
            "closed_at": None,
            "comments": 0,
            "html_url": "https://github.com/test/repo/issues/123",
            "user": None,
            "reactions": {},
        }

        result = scraper._extract_issue_data(raw_issue)

        assert result["body"] == ""
        assert result["user_login"] is None


class TestCheckpointing:
    """Tests for checkpoint/resume functionality."""

    def test_save_and_load_checkpoint(
        self, temp_output_path: Path, scraper_config: ScraperConfig
    ) -> None:
        """Test checkpoint save and load cycle."""
        scraper = GitHubIssuesScraper(
            repo="test/repo",
            output_path=temp_output_path,
            config=scraper_config,
            github_token="test_token",
        )

        # Add some test issues
        scraper.issues_collected = [
            {"number": 1, "title": "Issue 1"},
            {"number": 2, "title": "Issue 2"},
        ]
        scraper.last_issue_number = 2
        scraper.stats["total_fetched"] = 10

        # Save checkpoint
        scraper._save_checkpoint()

        # Verify checkpoint files exist
        assert scraper.checkpoint_path.exists()
        assert scraper.partial_path.exists()

        # Create new scraper and load checkpoint
        new_scraper = GitHubIssuesScraper(
            repo="test/repo",
            output_path=temp_output_path,
            config=scraper_config,
            github_token="test_token",
        )
        new_scraper._load_checkpoint()

        assert len(new_scraper.issues_collected) == 2
        assert new_scraper.last_issue_number == 2
        assert new_scraper.stats["total_fetched"] == 10

    def test_checkpoint_different_repo_ignored(
        self, temp_output_path: Path, scraper_config: ScraperConfig
    ) -> None:
        """Test checkpoint for different repo is ignored."""
        # Create checkpoint for one repo
        scraper1 = GitHubIssuesScraper(
            repo="test/repo1",
            output_path=temp_output_path,
            config=scraper_config,
            github_token="test_token",
        )
        scraper1.issues_collected = [{"number": 1}]
        scraper1.last_issue_number = 1
        scraper1._save_checkpoint()

        # Try to load for different repo
        scraper2 = GitHubIssuesScraper(
            repo="test/repo2",
            output_path=temp_output_path,
            config=scraper_config,
            github_token="test_token",
        )
        scraper2._load_checkpoint()

        # Should not load checkpoint from different repo
        assert len(scraper2.issues_collected) == 0


class TestScraperConfig:
    """Tests for scraper configuration."""

    def test_default_config(self) -> None:
        """Test default configuration values."""
        config = ScraperConfig()

        assert config.api_url == "https://api.github.com"
        assert config.timeout == 30
        assert config.checkpoint_interval == 1000
        assert config.min_word_count == 10
        assert config.require_sig_label is False  # Default is False to collect ALL issues
        assert config.exclude_bots is True
        assert "k8s-ci-robot" in config.bot_patterns

    def test_custom_config(self) -> None:
        """Test custom configuration."""
        config = ScraperConfig(
            timeout=60,
            checkpoint_interval=500,
            min_word_count=5,
            require_sig_label=False,
        )

        assert config.timeout == 60
        assert config.checkpoint_interval == 500
        assert config.min_word_count == 5
        assert config.require_sig_label is False


class TestFinalSave:
    """Tests for final output saving."""

    def test_save_final_creates_output(
        self, temp_output_path: Path, scraper_config: ScraperConfig
    ) -> None:
        """Test final save creates output file."""
        scraper = GitHubIssuesScraper(
            repo="test/repo",
            output_path=temp_output_path,
            config=scraper_config,
            github_token="test_token",
        )

        scraper.issues_collected = [
            {"number": 1, "title": "Issue 1", "sig_labels": ["node"]},
            {"number": 2, "title": "Issue 2", "sig_labels": ["storage"]},
        ]

        # Create checkpoint first
        scraper._save_checkpoint()
        assert scraper.checkpoint_path.exists()

        # Save final
        scraper._save_final()

        # Output exists
        assert temp_output_path.exists()

        # Checkpoint cleaned up
        assert not scraper.checkpoint_path.exists()
        assert not scraper.partial_path.exists()

        # Verify content
        with open(temp_output_path) as f:
            data = json.load(f)
        assert len(data) == 2
        assert data[0]["number"] == 1
