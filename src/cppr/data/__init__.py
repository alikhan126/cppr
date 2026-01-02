"""Data handling for CPPR.

This module provides data models, loading, preprocessing, and scraping functionality.
"""

from cppr.data.dataset import (
    LABEL_VOCAB,
    LABEL_VOCAB_INV,
    SEOSSDataset,
    collate_sparse_to_dense,
    create_dataloaders,
    validate_datasets,
)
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
    MissingTimestampAssignment,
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
    "MissingTimestampAssignment",
    "create_temporal_splits",
    "verify_project_diversity",
    # Dataset
    "SEOSSDataset",
    "LABEL_VOCAB",
    "LABEL_VOCAB_INV",
    "collate_sparse_to_dense",
    "create_dataloaders",
    "validate_datasets",
]
