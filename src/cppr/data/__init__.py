"""Data handling for CPPR.

This module provides data models, loading, preprocessing, and scraping functionality.
"""

from cppr.data.schemas import CodeSignal, Issue, LabeledIssue, RepoState
from cppr.data.scraper import GitHubIssuesScraper, ScraperConfig

__all__ = [
    # Data models
    "Issue",
    "LabeledIssue",
    "CodeSignal",
    "RepoState",
    # Scraper
    "GitHubIssuesScraper",
    "ScraperConfig",
]
