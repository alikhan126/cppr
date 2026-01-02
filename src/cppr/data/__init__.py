"""Data handling for CPPR.

This module provides data models, loading, preprocessing, and scraping functionality.
"""

from cppr.data.schemas import CodeSignal, Issue, LabeledIssue, RepoState
from cppr.data.scraper import GitHubIssuesScraper, ScraperConfig
from cppr.data.seoss_loader import (
    SEOSSLoader,
    SEOSSLoaderBase,
    SEOSSParquetLoader,
    SEOSSSQLiteLoader,
    get_available_projects,
    load_project_summary,
)
from cppr.data.splitter import (
    SplitResult,
    SplitStatistics,
    TemporalSplitter,
    create_temporal_splits,
    verify_project_diversity,
)

__all__ = [
    # Data models
    "Issue",
    "LabeledIssue",
    "CodeSignal",
    "RepoState",
    # Scraper
    "GitHubIssuesScraper",
    "ScraperConfig",
    # SEOSS Loaders
    "SEOSSLoader",
    "SEOSSLoaderBase",
    "SEOSSSQLiteLoader",
    "SEOSSParquetLoader",
    "get_available_projects",
    "load_project_summary",
    # Splitter
    "TemporalSplitter",
    "SplitResult",
    "SplitStatistics",
    "create_temporal_splits",
    "verify_project_diversity",
]
