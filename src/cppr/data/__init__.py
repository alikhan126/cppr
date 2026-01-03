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
from cppr.data.temporal import (
    TemporalStreamDataset,
    TemporalTask,
    create_temporal_dataloader,
    create_temporal_dataloaders_for_task,
    get_temporal_tasks,
    load_temporal_tasks,
    save_temporal_tasks,
    validate_no_temporal_leakage,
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
    # Temporal Streaming (CPPR-19, CPPR-30)
    "TemporalTask",
    "TemporalStreamDataset",
    "get_temporal_tasks",
    "save_temporal_tasks",
    "load_temporal_tasks",
    "create_temporal_dataloader",
    "create_temporal_dataloaders_for_task",
    "validate_no_temporal_leakage",
]
