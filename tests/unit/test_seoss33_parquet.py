"""Tests for SEOSS 33 Parquet extraction.

These tests validate the structure and quality of extracted Parquet files.
They are designed to run after the extraction is complete.

Usage:
    uv run pytest tests/unit/test_seoss33_parquet.py -v
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import pytest

# Path to processed data
SEOSS_DIR = Path("data/processed/seoss33")


@pytest.fixture
def summary_df() -> pd.DataFrame:
    """Load the summary DataFrame."""
    summary_file = SEOSS_DIR / "_summary.parquet"
    if not summary_file.exists():
        pytest.skip("Summary file not found - run extraction first")
    return pd.read_parquet(summary_file)


@pytest.fixture
def sample_project_df() -> pd.DataFrame:
    """Load a sample project DataFrame."""
    # Try to find kafka.parquet first, otherwise use the first available
    kafka_file = SEOSS_DIR / "kafka.parquet"
    if kafka_file.exists():
        return pd.read_parquet(kafka_file)

    parquet_files = [f for f in SEOSS_DIR.glob("*.parquet") if f.name != "_summary.parquet"]
    if not parquet_files:
        pytest.skip("No project Parquet files found - run extraction first")

    return pd.read_parquet(parquet_files[0])


class TestSummaryValidation:
    """Tests for the summary Parquet file."""

    def test_summary_exists(self) -> None:
        """Summary file should exist."""
        if not SEOSS_DIR.exists():
            pytest.skip(f"SEOSS directory not found: {SEOSS_DIR}")
        summary_file = SEOSS_DIR / "_summary.parquet"
        if not summary_file.exists():
            pytest.skip(f"Summary file not found: {summary_file}")
        assert summary_file.exists()

    def test_project_count(self, summary_df: pd.DataFrame) -> None:
        """Should have all 33 projects."""
        assert len(summary_df) == 33, f"Expected 33 projects, got {len(summary_df)}"

    def test_minimum_issues(self, summary_df: pd.DataFrame) -> None:
        """Should have at least 250K total issues."""
        total = summary_df["total_issues"].sum()
        assert total >= 250_000, f"Expected ≥250K issues, got {total:,}"

    def test_code_coverage(self, summary_df: pd.DataFrame) -> None:
        """Average code coverage should be at least 40%."""
        avg_coverage = summary_df["code_coverage"].mean()
        assert avg_coverage >= 0.40, f"Expected ≥40% coverage, got {avg_coverage:.1%}"

    def test_total_size(self, summary_df: pd.DataFrame) -> None:
        """Total size should be under 2GB."""
        total_mb = summary_df["file_size_mb"].sum()
        assert total_mb < 2000, f"Expected <2GB, got {total_mb:.0f}MB"

    def test_summary_columns(self, summary_df: pd.DataFrame) -> None:
        """Summary should have expected columns."""
        expected = [
            "project",
            "total_issues",
            "issues_with_code",
            "code_coverage",
            "file_size_mb",
        ]
        for col in expected:
            assert col in summary_df.columns, f"Missing column: {col}"


class TestParquetSchema:
    """Tests for Parquet file schema."""

    def test_required_columns(self, sample_project_df: pd.DataFrame) -> None:
        """Project files should have required columns."""
        required_cols = [
            "issue_key",
            "title",
            "code_signals",
            "created_at",
            "project",
            "source",
        ]
        for col in required_cols:
            assert col in sample_project_df.columns, f"Missing column: {col}"

    def test_code_signals_structure(self, sample_project_df: pd.DataFrame) -> None:
        """code_signals should be a dict with expected keys."""
        sample_signal = sample_project_df["code_signals"].iloc[0]

        assert isinstance(sample_signal, dict), f"Expected dict, got {type(sample_signal)}"

        expected_keys = ["commits", "files", "commit_count", "file_count"]
        for key in expected_keys:
            assert key in sample_signal, f"Missing key in code_signals: {key}"

    def test_code_signals_types(self, sample_project_df: pd.DataFrame) -> None:
        """code_signals values should have correct types."""
        import numpy as np

        sample_signal = sample_project_df["code_signals"].iloc[0]

        # Parquet loads lists as numpy arrays, which is fine
        assert isinstance(sample_signal["commits"], list | np.ndarray)
        assert isinstance(sample_signal["files"], list | np.ndarray)
        assert isinstance(sample_signal["commit_count"], int | np.integer)
        assert isinstance(sample_signal["file_count"], int | np.integer)

    def test_datetime_columns(self, sample_project_df: pd.DataFrame) -> None:
        """Date columns should be datetime type."""
        df = sample_project_df

        # created_at should be datetime
        assert pd.api.types.is_datetime64_any_dtype(df["created_at"]), (
            "created_at should be datetime"
        )

    def test_no_null_issue_keys(self, sample_project_df: pd.DataFrame) -> None:
        """issue_key should not have null values."""
        assert sample_project_df["issue_key"].notna().all(), "issue_key has null values"

    def test_no_null_titles(self, sample_project_df: pd.DataFrame) -> None:
        """title should not have null values."""
        assert sample_project_df["title"].notna().all(), "title has null values"


class TestCodeSignalsIntegrity:
    """Tests for code_signals data integrity."""

    def test_commit_count_matches_list(self, sample_project_df: pd.DataFrame) -> None:
        """commit_count should match length of commits list."""
        for _idx, row in sample_project_df.head(100).iterrows():
            signals = row["code_signals"]
            assert signals["commit_count"] == len(signals["commits"]), (
                f"Mismatch at {row['issue_key']}"
            )

    def test_file_count_matches_list(self, sample_project_df: pd.DataFrame) -> None:
        """file_count should match length of files list."""
        for _idx, row in sample_project_df.head(100).iterrows():
            signals = row["code_signals"]
            assert signals["file_count"] == len(signals["files"]), f"Mismatch at {row['issue_key']}"

    def test_has_issues_with_code(self, sample_project_df: pd.DataFrame) -> None:
        """At least some issues should have code links."""
        has_code = sample_project_df["code_signals"].apply(lambda x: x["commit_count"] > 0).sum()

        assert has_code > 0, "No issues have code links"

    def test_has_issues_without_code(self, sample_project_df: pd.DataFrame) -> None:
        """At least some issues should NOT have code links (realistic)."""
        no_code = sample_project_df["code_signals"].apply(lambda x: x["commit_count"] == 0).sum()

        assert no_code > 0, "All issues have code links (suspicious)"


class TestPerformance:
    """Performance tests for Parquet loading."""

    def test_single_file_load_time(self) -> None:
        """Single file should load in under 5 seconds."""
        # Load a file to measure performance
        parquet_files = [f for f in SEOSS_DIR.glob("*.parquet") if f.name != "_summary.parquet"]
        if not parquet_files:
            pytest.skip("No project files found")

        start = time.time()
        _ = pd.read_parquet(parquet_files[0])
        elapsed = time.time() - start

        assert elapsed < 5.0, f"Load took {elapsed:.2f}s, expected <5s"

    def test_selective_column_load(self) -> None:
        """Loading specific columns should be fast."""
        parquet_files = [f for f in SEOSS_DIR.glob("*.parquet") if f.name != "_summary.parquet"]
        if not parquet_files:
            pytest.skip("No project files found")

        start = time.time()
        _ = pd.read_parquet(
            parquet_files[0],
            columns=["issue_key", "title"],
        )
        elapsed = time.time() - start

        assert elapsed < 2.0, f"Selective load took {elapsed:.2f}s, expected <2s"


class TestDataQuality:
    """Tests for data quality."""

    def test_issue_key_format(self, sample_project_df: pd.DataFrame) -> None:
        """Issue keys should follow JIRA format (PROJECT-NUMBER)."""
        sample = sample_project_df["issue_key"].head(10)

        for key in sample:
            assert "-" in key, f"Invalid issue key format: {key}"
            parts = key.split("-")
            assert len(parts) >= 2, f"Invalid issue key format: {key}"

    def test_project_consistency(self, sample_project_df: pd.DataFrame) -> None:
        """All rows should have the same project value."""
        unique_projects = sample_project_df["project"].unique()
        assert len(unique_projects) == 1, f"Multiple projects found: {unique_projects}"

    def test_source_is_seoss33(self, sample_project_df: pd.DataFrame) -> None:
        """All rows should have source='SEOSS33'."""
        unique_sources = sample_project_df["source"].unique()
        assert list(unique_sources) == ["SEOSS33"], f"Unexpected sources: {unique_sources}"

    def test_dates_in_reasonable_range(self, sample_project_df: pd.DataFrame) -> None:
        """Dates should be within reasonable range (2000-2025)."""
        df = sample_project_df
        min_date = df["created_at"].min()
        max_date = df["created_at"].max()

        # Check year range
        if pd.notna(min_date):
            assert min_date.year >= 2000, f"Date too old: {min_date}"
        if pd.notna(max_date):
            assert max_date.year <= 2025, f"Date too new: {max_date}"
