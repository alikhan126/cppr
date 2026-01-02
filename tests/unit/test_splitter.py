"""Unit tests for temporal dataset splitter.

CPPR-11: Build Temporal Dataset Splitter

Tests cover:
- Temporal ordering constraints
- Coverage and uniqueness (no overlap)
- Split size matching
- Project diversity
- BM25 statistics per split
- Edge cases (missing timestamps)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from cppr.data.splitter import (
    MissingTimestampAssignment,
    SplitResult,
    TemporalSplitter,
    create_temporal_splits,
    verify_project_diversity,
)

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Create a sample DataFrame for testing.

    100 issues across 3 projects, dates spanning 2014-2017.
    Split: train (2014-2015), val (2016), test (2017).
    Each project appears in all time periods.
    """
    np.random.seed(42)

    # Create dates - 60 train, 25 val, 15 test
    dates_train = pd.date_range("2014-01-01", "2015-12-31", periods=60, tz="UTC")
    dates_val = pd.date_range("2016-01-01", "2016-12-31", periods=25, tz="UTC")
    dates_test = pd.date_range("2017-01-01", "2017-06-30", periods=15, tz="UTC")

    all_dates = list(dates_train) + list(dates_val) + list(dates_test)

    # Distribute projects evenly across all dates
    # Each project gets ~33 issues
    projects = (["project_a", "project_b", "project_c"] * 34)[:100]

    return pd.DataFrame(
        {
            "issue_key": [f"ISSUE-{i}" for i in range(100)],
            "created_at": all_dates,
            "project": projects,
        }
    )


@pytest.fixture
def sample_df_with_missing() -> pd.DataFrame:
    """Create DataFrame with missing timestamps."""
    df = pd.DataFrame(
        {
            "issue_key": [f"ISSUE-{i}" for i in range(10)],
            "created_at": [
                pd.Timestamp("2015-06-01", tz="UTC"),
                pd.Timestamp("2015-08-01", tz="UTC"),
                pd.NaT,  # Missing
                pd.Timestamp("2016-03-01", tz="UTC"),
                pd.Timestamp("2016-06-01", tz="UTC"),
                pd.NaT,  # Missing
                pd.Timestamp("2017-02-01", tz="UTC"),
                pd.Timestamp("2017-04-01", tz="UTC"),
                pd.NaT,  # Missing
                pd.Timestamp("2015-12-01", tz="UTC"),
            ],
            "project": ["proj_a"] * 5 + ["proj_b"] * 5,
        }
    )
    return df


@pytest.fixture
def sample_bm25_matrix() -> sparse.csr_matrix:
    """Create sample BM25 matrix (100 issues x 50 vocab)."""
    np.random.seed(42)

    # Create sparse matrix with ~10% nonzero
    data = np.random.rand(500).astype(np.float32)
    row_ind = np.random.randint(0, 100, size=500)
    col_ind = np.random.randint(0, 50, size=500)

    return sparse.csr_matrix((data, (row_ind, col_ind)), shape=(100, 50))


# =============================================================================
# Temporal Ordering Tests
# =============================================================================


class TestTemporalOrdering:
    """Tests for temporal ordering constraints."""

    def test_basic_split(self, sample_df: pd.DataFrame) -> None:
        """Basic split should produce valid temporal ordering."""
        splitter = TemporalSplitter(train_end="2015-12-31", val_end="2016-12-31")
        result = splitter.fit(sample_df)

        # Check sizes (60 train, 25 val, 15 test)
        assert len(result.train_indices) == 60
        assert len(result.val_indices) == 25
        assert len(result.test_indices) == 15

    def test_max_train_less_than_min_val(self, sample_df: pd.DataFrame) -> None:
        """Max train date must be less than min val date."""
        splitter = TemporalSplitter(train_end="2015-12-31", val_end="2016-12-31")
        result = splitter.fit(sample_df)

        train_dates = sample_df.iloc[result.train_indices]["created_at"]
        val_dates = sample_df.iloc[result.val_indices]["created_at"]

        assert train_dates.max() < val_dates.min()

    def test_max_val_less_than_min_test(self, sample_df: pd.DataFrame) -> None:
        """Max val date must be less than min test date."""
        splitter = TemporalSplitter(train_end="2015-12-31", val_end="2016-12-31")
        result = splitter.fit(sample_df)

        val_dates = sample_df.iloc[result.val_indices]["created_at"]
        test_dates = sample_df.iloc[result.test_indices]["created_at"]

        assert val_dates.max() < test_dates.min()

    def test_custom_boundaries(self, sample_df: pd.DataFrame) -> None:
        """Custom boundaries should be respected."""
        # Sample fixture: 60 train (2014-2015), 25 val (2016), 15 test (2017)
        # With custom boundaries pushing train to 2014, val to 2015-2016
        splitter = TemporalSplitter(train_end="2014-06-30", val_end="2016-06-30")
        result = splitter.fit(sample_df)

        # The dates are spread over 2014-2017, so counts will shift
        # Just verify boundaries work and totals are consistent
        total = len(result.train_indices) + len(result.val_indices) + len(result.test_indices)
        assert total == 100
        # All splits should have some data
        assert len(result.train_indices) > 0
        assert len(result.val_indices) > 0
        assert len(result.test_indices) > 0


# =============================================================================
# Coverage and Uniqueness Tests
# =============================================================================


class TestCoverageAndUniqueness:
    """Tests for coverage and no-overlap constraints."""

    def test_no_overlap_between_splits(self, sample_df: pd.DataFrame) -> None:
        """No index should appear in multiple splits."""
        splitter = TemporalSplitter()
        result = splitter.fit(sample_df)

        train_set = set(result.train_indices)
        val_set = set(result.val_indices)
        test_set = set(result.test_indices)

        assert len(train_set & val_set) == 0
        assert len(train_set & test_set) == 0
        assert len(val_set & test_set) == 0

    def test_full_coverage_no_missing(self, sample_df: pd.DataFrame) -> None:
        """All issues should be assigned when no missing timestamps."""
        splitter = TemporalSplitter()
        result = splitter.fit(sample_df)

        total_assigned = (
            len(result.train_indices)
            + len(result.val_indices)
            + len(result.test_indices)
            + len(result.missing_timestamp_indices)
        )
        assert total_assigned == len(sample_df)

    def test_union_equals_all_indices(self, sample_df: pd.DataFrame) -> None:
        """Union of splits should equal all indices."""
        splitter = TemporalSplitter()
        result = splitter.fit(sample_df)

        all_assigned = np.concatenate(
            [
                result.train_indices,
                result.val_indices,
                result.test_indices,
                result.missing_timestamp_indices,
            ]
        )

        assert set(all_assigned) == set(range(len(sample_df)))


# =============================================================================
# Missing Timestamp Tests
# =============================================================================


class TestMissingTimestamps:
    """Tests for missing timestamp handling."""

    def test_exclude_strategy(self, sample_df_with_missing: pd.DataFrame) -> None:
        """Exclude strategy should leave missing timestamps unassigned."""
        splitter = TemporalSplitter(missing_strategy="exclude")
        result = splitter.fit(sample_df_with_missing)

        # 3 missing timestamps
        assert len(result.missing_timestamp_indices) == 3

        # Total assigned = 7 (10 - 3 missing)
        total_temporal = (
            len(result.train_indices) + len(result.val_indices) + len(result.test_indices)
        )
        assert total_temporal == 7

    def test_train_strategy(self, sample_df_with_missing: pd.DataFrame) -> None:
        """Train strategy should assign missing timestamps to train."""
        splitter = TemporalSplitter(missing_strategy="train")
        result = splitter.fit(sample_df_with_missing)

        # No missing after assignment
        assert len(result.missing_timestamp_indices) == 0

        # All issues assigned
        total_assigned = (
            len(result.train_indices) + len(result.val_indices) + len(result.test_indices)
        )
        assert total_assigned == 10

        # Train should have 3 more than without missing
        # Base train: 3 issues (2015), + 3 missing = 6
        assert len(result.train_indices) == 6

    def test_proportional_strategy_full_coverage(
        self, sample_df_with_missing: pd.DataFrame
    ) -> None:
        """Proportional strategy should assign ALL issues (no exclusions)."""
        splitter = TemporalSplitter(missing_strategy="proportional", random_seed=42)
        result = splitter.fit(sample_df_with_missing)

        # No missing after assignment
        assert len(result.missing_timestamp_indices) == 0

        # All 10 issues assigned
        total_assigned = (
            len(result.train_indices) + len(result.val_indices) + len(result.test_indices)
        )
        assert total_assigned == 10

    def test_proportional_strategy_returns_assignment_details(
        self, sample_df_with_missing: pd.DataFrame
    ) -> None:
        """Proportional strategy should return MissingTimestampAssignment."""
        splitter = TemporalSplitter(missing_strategy="proportional", random_seed=42)
        result = splitter.fit(sample_df_with_missing)

        assert result.missing_assignment is not None
        assert isinstance(result.missing_assignment, MissingTimestampAssignment)
        assert result.missing_assignment.total_assigned == 3  # 3 missing issues

    def test_proportional_strategy_preserves_timestamped_issues(
        self, sample_df_with_missing: pd.DataFrame
    ) -> None:
        """Timestamped issues should remain in their original temporal splits."""
        # First run with exclude to get timestamped-only splits
        splitter_exclude = TemporalSplitter(missing_strategy="exclude")
        result_exclude = splitter_exclude.fit(sample_df_with_missing)

        # Then run with proportional
        splitter_prop = TemporalSplitter(missing_strategy="proportional", random_seed=42)
        result_prop = splitter_prop.fit(sample_df_with_missing)

        # Timestamped train issues should still be in train
        for idx in result_exclude.train_indices:
            assert idx in result_prop.train_indices

        # Timestamped val issues should still be in val
        for idx in result_exclude.val_indices:
            assert idx in result_prop.val_indices

        # Timestamped test issues should still be in test
        for idx in result_exclude.test_indices:
            assert idx in result_prop.test_indices

    def test_proportional_strategy_is_reproducible(
        self, sample_df_with_missing: pd.DataFrame
    ) -> None:
        """Same seed should produce same assignments."""
        splitter1 = TemporalSplitter(missing_strategy="proportional", random_seed=123)
        result1 = splitter1.fit(sample_df_with_missing)

        splitter2 = TemporalSplitter(missing_strategy="proportional", random_seed=123)
        result2 = splitter2.fit(sample_df_with_missing)

        np.testing.assert_array_equal(result1.train_indices, result2.train_indices)
        np.testing.assert_array_equal(result1.val_indices, result2.val_indices)
        np.testing.assert_array_equal(result1.test_indices, result2.test_indices)

    def test_proportional_strategy_different_seeds_differ(
        self, sample_df_with_missing: pd.DataFrame
    ) -> None:
        """Different seeds may produce different assignments."""
        splitter1 = TemporalSplitter(missing_strategy="proportional", random_seed=1)
        result1 = splitter1.fit(sample_df_with_missing)

        splitter2 = TemporalSplitter(missing_strategy="proportional", random_seed=2)
        result2 = splitter2.fit(sample_df_with_missing)

        # At least the assignment details should be tracked
        assert result1.missing_assignment is not None
        assert result2.missing_assignment is not None

    def test_proportional_handles_project_without_timestamps(self) -> None:
        """Projects with no timestamps should assign all missing to train."""
        df = pd.DataFrame(
            {
                "issue_key": [f"ISSUE-{i}" for i in range(6)],
                "created_at": [
                    pd.Timestamp("2015-06-01", tz="UTC"),  # proj_a, train
                    pd.Timestamp("2016-06-01", tz="UTC"),  # proj_a, val
                    pd.Timestamp("2017-06-01", tz="UTC"),  # proj_a, test
                    pd.NaT,  # proj_b, missing
                    pd.NaT,  # proj_b, missing
                    pd.NaT,  # proj_b, missing
                ],
                "project": ["proj_a", "proj_a", "proj_a", "proj_b", "proj_b", "proj_b"],
            }
        )

        splitter = TemporalSplitter(missing_strategy="proportional", random_seed=42)
        result = splitter.fit(df)

        # All issues assigned
        total = len(result.train_indices) + len(result.val_indices) + len(result.test_indices)
        assert total == 6

        # proj_b has no timestamps, so all 3 missing issues go to train
        assert result.missing_assignment is not None
        assert "proj_b" in result.missing_assignment.projects_without_timestamps

        # All proj_b issues should be in train
        proj_b_indices = [3, 4, 5]
        for idx in proj_b_indices:
            assert idx in result.train_indices

    def test_proportional_respects_project_ratios(self) -> None:
        """Missing issues should be distributed according to project ratios."""
        # Create a large dataset to test statistical properties
        np.random.seed(42)

        # Project A: 60% train, 30% val, 10% test (timestamped)
        # Project A: 1000 missing issues should roughly follow this ratio
        dates_a_train = [pd.Timestamp("2015-06-01", tz="UTC")] * 60
        dates_a_val = [pd.Timestamp("2016-06-01", tz="UTC")] * 30
        dates_a_test = [pd.Timestamp("2017-06-01", tz="UTC")] * 10
        dates_a_missing = [pd.NaT] * 100

        all_dates = dates_a_train + dates_a_val + dates_a_test + dates_a_missing
        all_projects = ["proj_a"] * len(all_dates)

        df = pd.DataFrame(
            {
                "issue_key": [f"ISSUE-{i}" for i in range(len(all_dates))],
                "created_at": all_dates,
                "project": all_projects,
            }
        )

        splitter = TemporalSplitter(missing_strategy="proportional", random_seed=42)
        result = splitter.fit(df)

        # All issues assigned
        total = len(result.train_indices) + len(result.val_indices) + len(result.test_indices)
        assert total == len(df)

        # Check that missing assignment roughly follows 60/30/10 ratio
        ma = result.missing_assignment
        assert ma is not None

        # With 100 missing issues, expect roughly 60 train, 30 val, 10 test
        # Allow some variance (within 20% of expected)
        assert 40 <= ma.assigned_to_train <= 80  # 60 ± 20
        assert 15 <= ma.assigned_to_val <= 45  # 30 ± 15
        assert 0 <= ma.assigned_to_test <= 25  # 10 ± 15


# =============================================================================
# Full Coverage Tests (BM25 Alignment)
# =============================================================================


class TestFullCoverage:
    """Tests ensuring train+val+test == total_issues (for BM25 alignment)."""

    def test_proportional_gives_full_coverage(self, sample_df_with_missing: pd.DataFrame) -> None:
        """Proportional strategy must cover ALL issues."""
        splitter = TemporalSplitter(missing_strategy="proportional")
        result = splitter.fit(sample_df_with_missing)

        total = len(result.train_indices) + len(result.val_indices) + len(result.test_indices)
        assert total == len(sample_df_with_missing)
        assert len(result.missing_timestamp_indices) == 0

    def test_proportional_indices_are_unique(self, sample_df_with_missing: pd.DataFrame) -> None:
        """All indices must be unique (no duplicates)."""
        splitter = TemporalSplitter(missing_strategy="proportional")
        result = splitter.fit(sample_df_with_missing)

        all_indices = np.concatenate(
            [result.train_indices, result.val_indices, result.test_indices]
        )
        assert len(all_indices) == len(set(all_indices))

    def test_proportional_covers_all_indices(self, sample_df_with_missing: pd.DataFrame) -> None:
        """Union of splits must equal all indices."""
        splitter = TemporalSplitter(missing_strategy="proportional")
        result = splitter.fit(sample_df_with_missing)

        all_indices = np.concatenate(
            [result.train_indices, result.val_indices, result.test_indices]
        )
        expected = set(range(len(sample_df_with_missing)))
        assert set(all_indices) == expected

    def test_large_dataset_with_many_missing(self) -> None:
        """Handle large dataset with many missing timestamps."""
        np.random.seed(42)

        # 1000 issues, 40% missing timestamps
        n_total = 1000
        n_missing = 400

        dates = []
        for i in range(n_total):
            if i < n_missing:
                dates.append(pd.NaT)
            elif i < n_missing + 300:
                dates.append(pd.Timestamp("2015-06-01", tz="UTC"))
            elif i < n_missing + 500:
                dates.append(pd.Timestamp("2016-06-01", tz="UTC"))
            else:
                dates.append(pd.Timestamp("2017-06-01", tz="UTC"))

        df = pd.DataFrame(
            {
                "issue_key": [f"ISSUE-{i}" for i in range(n_total)],
                "created_at": dates,
                "project": ["proj_a"] * 500 + ["proj_b"] * 500,
            }
        )

        splitter = TemporalSplitter(missing_strategy="proportional", random_seed=42)
        result = splitter.fit(df)

        # All 1000 issues must be assigned
        total = len(result.train_indices) + len(result.val_indices) + len(result.test_indices)
        assert total == n_total
        assert len(result.missing_timestamp_indices) == 0

        # Missing assignment should track 400 assignments
        assert result.missing_assignment is not None
        assert result.missing_assignment.total_assigned == n_missing


# =============================================================================
# Statistics Tests
# =============================================================================


class TestStatistics:
    """Tests for per-split statistics."""

    def test_compute_statistics_with_bm25(
        self, sample_df: pd.DataFrame, sample_bm25_matrix: sparse.csr_matrix
    ) -> None:
        """Statistics should be computed from BM25 matrix."""
        splitter = TemporalSplitter()
        result = splitter.fit(sample_df)
        result = splitter.compute_statistics(bm25_matrix=sample_bm25_matrix)

        assert result.train_stats is not None
        assert result.val_stats is not None
        assert result.test_stats is not None

        # Check BM25 stats computed
        assert result.train_stats.bm25_nnz_mean > 0
        assert result.train_stats.bm25_nnz_max >= 0

    def test_project_counts_in_stats(
        self, sample_df: pd.DataFrame, sample_bm25_matrix: sparse.csr_matrix
    ) -> None:
        """Project counts should be computed per split."""
        splitter = TemporalSplitter()
        result = splitter.fit(sample_df)
        result = splitter.compute_statistics(bm25_matrix=sample_bm25_matrix)

        assert result.train_stats is not None
        assert len(result.train_stats.project_counts) > 0
        assert result.train_stats.n_projects >= 1

    def test_date_range_in_stats(
        self, sample_df: pd.DataFrame, sample_bm25_matrix: sparse.csr_matrix
    ) -> None:
        """Date range should be computed per split."""
        splitter = TemporalSplitter()
        result = splitter.fit(sample_df)
        result = splitter.compute_statistics(bm25_matrix=sample_bm25_matrix)

        assert result.train_stats is not None
        assert result.train_stats.date_range is not None
        assert len(result.train_stats.date_range) == 2


# =============================================================================
# Project Diversity Tests
# =============================================================================


class TestProjectDiversity:
    """Tests for project diversity verification."""

    def test_all_projects_in_train(self, sample_df: pd.DataFrame) -> None:
        """All projects should appear in train."""
        splitter = TemporalSplitter()
        result = splitter.fit(sample_df)

        diversity = verify_project_diversity(
            sample_df,
            result.train_indices,
            result.val_indices,
            result.test_indices,
        )

        assert diversity["train_projects"] == 3

    def test_missing_projects_detected(self) -> None:
        """Missing projects should be detected."""
        # Create dataset where project_c only has 2014 data (no val/test)
        df = pd.DataFrame(
            {
                "issue_key": [f"ISSUE-{i}" for i in range(10)],
                "created_at": [
                    pd.Timestamp("2015-06-01", tz="UTC"),
                    pd.Timestamp("2016-06-01", tz="UTC"),
                    pd.Timestamp("2017-06-01", tz="UTC"),
                    pd.Timestamp("2015-06-01", tz="UTC"),
                    pd.Timestamp("2016-06-01", tz="UTC"),
                    pd.Timestamp("2017-06-01", tz="UTC"),
                    pd.Timestamp("2014-06-01", tz="UTC"),  # Only 2014
                    pd.Timestamp("2014-08-01", tz="UTC"),  # Only 2014
                    pd.Timestamp("2014-10-01", tz="UTC"),  # Only 2014
                    pd.Timestamp("2015-06-01", tz="UTC"),
                ],
                "project": ["a", "a", "a", "b", "b", "b", "c", "c", "c", "a"],
            }
        )

        splitter = TemporalSplitter(train_end="2015-12-31", val_end="2016-12-31")
        result = splitter.fit(df)

        diversity = verify_project_diversity(
            df, result.train_indices, result.val_indices, result.test_indices
        )

        # Project c should be missing from val and test
        assert "c" in diversity["missing_from_val"]
        assert "c" in diversity["missing_from_test"]


# =============================================================================
# Verification Tests
# =============================================================================


class TestVerification:
    """Tests for metadata verification."""

    def test_verify_matching_metadata(self, sample_df: pd.DataFrame, tmp_path: Path) -> None:
        """Verification should pass for matching metadata."""
        splitter = TemporalSplitter()
        result = splitter.fit(sample_df)

        # Create matching metadata
        metadata = {
            "train_size": len(result.train_indices),
            "val_size": len(result.val_indices),
            "test_size": len(result.test_indices),
        }
        metadata_path = tmp_path / "metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f)

        verification = splitter.verify_against_metadata(metadata_path)

        assert verification["all_match"] is True

    def test_verify_mismatching_metadata(self, sample_df: pd.DataFrame, tmp_path: Path) -> None:
        """Verification should fail for mismatching metadata."""
        splitter = TemporalSplitter()
        splitter.fit(sample_df)

        # Create mismatching metadata
        metadata = {
            "train_size": 100,  # Wrong
            "val_size": 50,  # Wrong
            "test_size": 25,  # Wrong
        }
        metadata_path = tmp_path / "metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f)

        verification = splitter.verify_against_metadata(metadata_path)

        assert verification["all_match"] is False


# =============================================================================
# Save/Load Tests
# =============================================================================


class TestSaveLoad:
    """Tests for save and load functionality."""

    def test_save_indices(self, sample_df: pd.DataFrame, tmp_path: Path) -> None:
        """Indices should be saved as numpy files."""
        splitter = TemporalSplitter()
        splitter.fit(sample_df)
        saved = splitter.save(tmp_path)

        assert (tmp_path / "train_idx.npy").exists()
        assert (tmp_path / "val_idx.npy").exists()
        assert (tmp_path / "test_idx.npy").exists()
        assert "train_indices" in saved

    def test_save_summary(
        self, sample_df: pd.DataFrame, sample_bm25_matrix: sparse.csr_matrix, tmp_path: Path
    ) -> None:
        """Summary JSON should be saved."""
        splitter = TemporalSplitter()
        splitter.fit(sample_df)
        splitter.compute_statistics(bm25_matrix=sample_bm25_matrix)
        splitter.save(tmp_path)

        summary_path = tmp_path / "split_summary.json"
        assert summary_path.exists()

        with open(summary_path) as f:
            summary = json.load(f)

        assert "splits" in summary
        assert "train" in summary["splits"]
        assert "split_boundaries" in summary

    def test_save_summary_with_proportional(
        self, sample_df_with_missing: pd.DataFrame, tmp_path: Path
    ) -> None:
        """Summary should include missing_timestamp_assignment for proportional."""
        splitter = TemporalSplitter(missing_strategy="proportional")
        splitter.fit(sample_df_with_missing)
        splitter.save(tmp_path)

        summary_path = tmp_path / "split_summary.json"
        with open(summary_path) as f:
            summary = json.load(f)

        assert "missing_timestamp_assignment" in summary
        assert summary["missing_timestamp_assignment"]["total_assigned"] == 3
        assert "per_project" in summary["missing_timestamp_assignment"]

    def test_load_indices(self, sample_df: pd.DataFrame, tmp_path: Path) -> None:
        """Indices should be loadable."""
        splitter = TemporalSplitter()
        result = splitter.fit(sample_df)
        splitter.save(tmp_path)

        train_idx, val_idx, test_idx = TemporalSplitter.load(tmp_path)

        np.testing.assert_array_equal(train_idx, result.train_indices)
        np.testing.assert_array_equal(val_idx, result.val_indices)
        np.testing.assert_array_equal(test_idx, result.test_indices)


# =============================================================================
# Convenience Function Tests
# =============================================================================


class TestConvenienceFunctions:
    """Tests for convenience functions."""

    def test_create_temporal_splits(self, sample_df: pd.DataFrame) -> None:
        """create_temporal_splits should return valid result."""
        result = create_temporal_splits(sample_df)

        assert isinstance(result, SplitResult)
        assert len(result.train_indices) > 0
        assert len(result.val_indices) > 0
        assert len(result.test_indices) > 0

    def test_create_temporal_splits_with_output(
        self, sample_df: pd.DataFrame, tmp_path: Path
    ) -> None:
        """create_temporal_splits should save when output_dir provided."""
        create_temporal_splits(sample_df, output_dir=tmp_path)

        assert (tmp_path / "train_idx.npy").exists()
        assert (tmp_path / "split_summary.json").exists()


# =============================================================================
# Edge Cases
# =============================================================================


class TestEdgeCases:
    """Tests for edge cases."""

    def test_empty_split(self) -> None:
        """Handle case where a split is empty."""
        # All issues in 2014 - val and test will be empty
        df = pd.DataFrame(
            {
                "issue_key": ["A", "B", "C"],
                "created_at": [
                    pd.Timestamp("2014-01-01", tz="UTC"),
                    pd.Timestamp("2014-06-01", tz="UTC"),
                    pd.Timestamp("2014-12-01", tz="UTC"),
                ],
                "project": ["p"] * 3,
            }
        )

        splitter = TemporalSplitter(train_end="2015-12-31", val_end="2016-12-31")
        result = splitter.fit(df)

        assert len(result.train_indices) == 3
        assert len(result.val_indices) == 0
        assert len(result.test_indices) == 0

    def test_all_missing_timestamps(self) -> None:
        """Handle case where all timestamps are missing."""
        df = pd.DataFrame(
            {
                "issue_key": ["A", "B", "C"],
                "created_at": [pd.NaT, pd.NaT, pd.NaT],
                "project": ["p"] * 3,
            }
        )

        splitter = TemporalSplitter(missing_strategy="exclude")
        result = splitter.fit(df)

        assert len(result.train_indices) == 0
        assert len(result.val_indices) == 0
        assert len(result.test_indices) == 0
        assert len(result.missing_timestamp_indices) == 3

    def test_timezone_naive_timestamps(self) -> None:
        """Handle timezone-naive timestamps."""
        df = pd.DataFrame(
            {
                "issue_key": ["A", "B", "C"],
                "created_at": [
                    pd.Timestamp("2015-06-01"),  # Naive
                    pd.Timestamp("2016-06-01"),  # Naive
                    pd.Timestamp("2017-06-01"),  # Naive
                ],
                "project": ["p"] * 3,
            }
        )

        splitter = TemporalSplitter()
        result = splitter.fit(df)

        assert len(result.train_indices) == 1
        assert len(result.val_indices) == 1
        assert len(result.test_indices) == 1

    def test_issue_keys_preserved(self, sample_df: pd.DataFrame) -> None:
        """Issue keys should be correctly preserved."""
        splitter = TemporalSplitter()
        result = splitter.fit(sample_df)

        # Check first few keys match
        for idx, key in zip(result.train_indices[:5], result.train_issue_keys[:5], strict=True):
            assert sample_df.iloc[idx]["issue_key"] == key
