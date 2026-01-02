"""Temporal Dataset Splitter for CPPR.

CPPR-11: Build Temporal Dataset Splitter

Creates deterministic temporal splits for continual learning evaluation.
Ensures temporal causality: older issues for training, middle for validation,
recent issues for testing.

Key Constraints:
- Train data: used for IDF computation (no future leakage)
- Val data: hyperparameter tuning, early stopping
- Test data: final evaluation, drift adaptation metrics

Usage:
    from cppr.data.splitter import TemporalSplitter

    splitter = TemporalSplitter(
        train_end="2015-12-31",
        val_end="2016-12-31",
    )

    # Split the data
    split_result = splitter.fit(df)

    # Access indices
    train_idx = split_result.train_indices
    val_idx = split_result.val_indices
    test_idx = split_result.test_indices

    # Save splits
    splitter.save(output_dir)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import sparse

logger = logging.getLogger(__name__)


# =============================================================================
# Data Classes
# =============================================================================


@dataclass
class SplitStatistics:
    """Statistics for a single split."""

    name: str
    total_issues: int
    issues_with_links: int
    issues_without_links: int
    date_range: tuple[str, str] | None = None
    bm25_nnz_mean: float = 0.0
    bm25_nnz_median: float = 0.0
    bm25_nnz_std: float = 0.0
    bm25_nnz_max: int = 0
    bm25_nnz_min: int = 0
    project_counts: dict[str, int] = field(default_factory=dict)
    n_projects: int = 0


@dataclass
class MissingTimestampAssignment:
    """Details of how missing-timestamp issues were assigned."""

    total_assigned: int = 0
    assigned_to_train: int = 0
    assigned_to_val: int = 0
    assigned_to_test: int = 0
    per_project: dict[str, dict[str, int]] = field(default_factory=dict)
    projects_without_timestamps: list[str] = field(default_factory=list)


@dataclass
class SplitResult:
    """Result of temporal splitting."""

    train_indices: npt.NDArray[np.intp]
    val_indices: npt.NDArray[np.intp]
    test_indices: npt.NDArray[np.intp]
    train_issue_keys: list[str]
    val_issue_keys: list[str]
    test_issue_keys: list[str]
    missing_timestamp_indices: npt.NDArray[np.intp]
    missing_timestamp_strategy: str
    split_boundaries: dict[str, str]
    train_stats: SplitStatistics | None = None
    val_stats: SplitStatistics | None = None
    test_stats: SplitStatistics | None = None
    excluded_stats: SplitStatistics | None = None
    missing_assignment: MissingTimestampAssignment | None = None


# =============================================================================
# Temporal Splitter
# =============================================================================


class TemporalSplitter:
    """Deterministic temporal dataset splitter.

    Partitions issues into train/val/test based on creation timestamp.
    Ensures no future data leakage for continual learning experiments.

    Attributes:
        train_end: Last date for training data (inclusive).
        val_end: Last date for validation data (inclusive).
        missing_strategy: How to handle missing timestamps.
            - "exclude": Exclude from all splits (leaves gaps in BM25 alignment)
            - "train": Assign all to train (conservative)
            - "proportional": Distribute by project's temporal split ratios (recommended)
        random_seed: Seed for reproducible random assignment (used with "proportional").
    """

    def __init__(
        self,
        train_end: str = "2015-12-31",
        val_end: str = "2016-12-31",
        missing_strategy: str = "proportional",
        random_seed: int = 42,
    ) -> None:
        """Initialize splitter with date boundaries.

        Args:
            train_end: Last date for train split (YYYY-MM-DD).
            val_end: Last date for val split (YYYY-MM-DD).
            missing_strategy: How to handle missing timestamps.
                - "exclude": Exclude from all splits
                - "train": Assign all to train
                - "proportional": Distribute by project's temporal split ratios
            random_seed: Seed for reproducible random assignment.
        """
        self.train_end = train_end
        self.val_end = val_end
        self.missing_strategy = missing_strategy
        self.random_seed = random_seed

        self._result: SplitResult | None = None
        self._df: pd.DataFrame | None = None

    def fit(
        self,
        df: pd.DataFrame,
        timestamp_col: str = "created_at",
        issue_key_col: str = "issue_key",
        project_col: str = "project",
    ) -> SplitResult:
        """Split DataFrame temporally.

        Args:
            df: DataFrame with issues.
            timestamp_col: Column containing timestamps.
            issue_key_col: Column containing issue keys.
            project_col: Column containing project names.

        Returns:
            SplitResult with indices and statistics.
        """
        self._df = df.copy()
        n_total = len(df)

        logger.info(f"Splitting {n_total:,} issues temporally")
        logger.info(f"Boundaries: train <= {self.train_end}, val <= {self.val_end}")
        logger.info(f"Missing timestamp strategy: {self.missing_strategy}")

        # Parse timestamps
        timestamps = pd.to_datetime(df[timestamp_col], errors="coerce")

        # Handle timezone-aware/naive
        if timestamps.dt.tz is not None:
            train_cutoff = pd.Timestamp(self.train_end, tz=timestamps.dt.tz)
            val_cutoff = pd.Timestamp(self.val_end, tz=timestamps.dt.tz)
        else:
            train_cutoff = pd.Timestamp(self.train_end)
            val_cutoff = pd.Timestamp(self.val_end)

        # Identify missing timestamps
        missing_mask = timestamps.isna()
        n_missing = int(missing_mask.sum())
        missing_indices = np.where(missing_mask)[0]

        logger.info(f"Missing timestamps: {n_missing:,} ({n_missing / n_total * 100:.1f}%)")

        # Create temporal masks (only for non-missing)
        valid_mask = ~missing_mask
        train_mask = valid_mask & (timestamps <= train_cutoff)
        val_mask = valid_mask & (timestamps > train_cutoff) & (timestamps <= val_cutoff)
        test_mask = valid_mask & (timestamps > val_cutoff)

        # Extract indices for timestamped issues
        train_indices = np.where(train_mask)[0]
        val_indices = np.where(val_mask)[0]
        test_indices = np.where(test_mask)[0]

        logger.info(
            f"Timestamped splits: train={len(train_indices):,}, "
            f"val={len(val_indices):,}, test={len(test_indices):,}"
        )

        # Handle missing timestamps based on strategy
        missing_assignment: MissingTimestampAssignment | None = None
        remaining_missing = missing_indices.copy()

        if n_missing > 0:
            if self.missing_strategy == "train":
                logger.info(f"Assigning all {n_missing:,} missing-timestamp issues to train")
                train_indices = np.concatenate([train_indices, missing_indices])
                train_indices = np.sort(train_indices)
                remaining_missing = np.array([], dtype=np.int64)

            elif self.missing_strategy == "proportional":
                logger.info(
                    f"Distributing {n_missing:,} missing-timestamp issues proportionally by project"
                )
                (
                    train_indices,
                    val_indices,
                    test_indices,
                    missing_assignment,
                ) = self._assign_missing_proportionally(
                    df=df,
                    project_col=project_col,
                    train_indices=train_indices,
                    val_indices=val_indices,
                    test_indices=test_indices,
                    missing_indices=missing_indices,
                )
                remaining_missing = np.array([], dtype=np.int64)

            # else: "exclude" - leave missing_indices as is

        # Extract issue keys
        train_keys = df.iloc[train_indices][issue_key_col].tolist()
        val_keys = df.iloc[val_indices][issue_key_col].tolist()
        test_keys = df.iloc[test_indices][issue_key_col].tolist()

        # Log final split sizes
        logger.info(
            f"Final split sizes: train={len(train_indices):,}, "
            f"val={len(val_indices):,}, test={len(test_indices):,}"
        )

        # Verify coverage
        total_assigned = (
            len(train_indices) + len(val_indices) + len(test_indices) + len(remaining_missing)
        )
        if total_assigned != n_total:
            logger.warning(f"Coverage mismatch: {total_assigned:,} assigned vs {n_total:,} total")

        # Verify no overlap
        self._verify_no_overlap(train_indices, val_indices, test_indices)

        # Verify temporal ordering (only for timestamped issues)
        # Get indices of timestamped issues in each split
        train_timestamped = train_indices[~missing_mask.iloc[train_indices].values]
        val_timestamped = val_indices[~missing_mask.iloc[val_indices].values]
        test_timestamped = test_indices[~missing_mask.iloc[test_indices].values]
        self._verify_temporal_ordering(
            df, timestamps, train_timestamped, val_timestamped, test_timestamped
        )

        # Create result
        self._result = SplitResult(
            train_indices=train_indices,
            val_indices=val_indices,
            test_indices=test_indices,
            train_issue_keys=train_keys,
            val_issue_keys=val_keys,
            test_issue_keys=test_keys,
            missing_timestamp_indices=remaining_missing,
            missing_timestamp_strategy=self.missing_strategy,
            split_boundaries={
                "train_end": self.train_end,
                "val_start": str((pd.Timestamp(self.train_end) + pd.Timedelta(days=1)).date()),
                "val_end": self.val_end,
                "test_start": str((pd.Timestamp(self.val_end) + pd.Timedelta(days=1)).date()),
            },
            missing_assignment=missing_assignment,
        )

        return self._result

    def _assign_missing_proportionally(
        self,
        df: pd.DataFrame,
        project_col: str,
        train_indices: npt.NDArray[np.intp],
        val_indices: npt.NDArray[np.intp],
        test_indices: npt.NDArray[np.intp],
        missing_indices: npt.NDArray[np.intp],
    ) -> tuple[
        npt.NDArray[np.intp], npt.NDArray[np.intp], npt.NDArray[np.intp], MissingTimestampAssignment
    ]:
        """Assign missing-timestamp issues proportionally by project.

        For each project, compute train/val/test ratios from timestamped issues,
        then randomly assign missing-timestamp issues according to those ratios.

        Args:
            df: DataFrame with issues.
            project_col: Column containing project names.
            train_indices: Indices of timestamped train issues.
            val_indices: Indices of timestamped val issues.
            test_indices: Indices of timestamped test issues.
            missing_indices: Indices of issues with missing timestamps.

        Returns:
            Tuple of (updated_train, updated_val, updated_test, assignment_details).
        """
        rng = np.random.default_rng(self.random_seed)

        # Track assignments
        assignment = MissingTimestampAssignment()
        new_train: list[int] = []
        new_val: list[int] = []
        new_test: list[int] = []

        # Compute per-project ratios from timestamped issues
        project_ratios: dict[str, tuple[float, float, float]] = {}
        all_projects = df[project_col].unique()

        for project in all_projects:
            project_mask = df[project_col] == project

            # Count timestamped issues per split for this project
            train_count = int(np.sum(project_mask.iloc[train_indices].values))
            val_count = int(np.sum(project_mask.iloc[val_indices].values))
            test_count = int(np.sum(project_mask.iloc[test_indices].values))
            total = train_count + val_count + test_count

            if total == 0:
                # Project has no timestamped issues - will assign all to train
                project_ratios[project] = (1.0, 0.0, 0.0)
                assignment.projects_without_timestamps.append(project)
                logger.warning(
                    f"Project '{project}' has no timestamped issues - assigning missing to train"
                )
            else:
                project_ratios[project] = (
                    train_count / total,
                    val_count / total,
                    test_count / total,
                )

        # Initialize per-project tracking
        for project in all_projects:
            assignment.per_project[project] = {"train": 0, "val": 0, "test": 0}

        # Assign each missing-timestamp issue
        for idx in missing_indices:
            project = df.iloc[idx][project_col]
            ratios = project_ratios.get(project, (1.0, 0.0, 0.0))

            # Randomly assign based on ratios
            split_choice = rng.choice(["train", "val", "test"], p=ratios)

            if split_choice == "train":
                new_train.append(idx)
                assignment.assigned_to_train += 1
            elif split_choice == "val":
                new_val.append(idx)
                assignment.assigned_to_val += 1
            else:
                new_test.append(idx)
                assignment.assigned_to_test += 1

            assignment.per_project[project][split_choice] += 1

        assignment.total_assigned = len(missing_indices)

        # Combine with original indices and sort
        updated_train = np.sort(
            np.concatenate([train_indices, np.array(new_train, dtype=np.int64)])
        )
        updated_val = np.sort(np.concatenate([val_indices, np.array(new_val, dtype=np.int64)]))
        updated_test = np.sort(np.concatenate([test_indices, np.array(new_test, dtype=np.int64)]))

        logger.info(
            f"Proportional assignment: train=+{assignment.assigned_to_train:,}, "
            f"val=+{assignment.assigned_to_val:,}, test=+{assignment.assigned_to_test:,}"
        )

        return updated_train, updated_val, updated_test, assignment

    def compute_statistics(
        self,
        bm25_matrix: sparse.csr_matrix | None = None,
        project_col: str = "project",
        has_link_col: str | None = None,
    ) -> SplitResult:
        """Compute detailed statistics for each split.

        Args:
            bm25_matrix: Optional BM25 code signal matrix.
            project_col: Column containing project names.
            has_link_col: Optional column indicating trace link presence.

        Returns:
            Updated SplitResult with statistics.
        """
        if self._result is None or self._df is None:
            raise ValueError("Must call fit() before compute_statistics()")

        df = self._df
        result = self._result

        # Compute stats for each split
        result.train_stats = self._compute_split_stats(
            "train", result.train_indices, df, bm25_matrix, project_col, has_link_col
        )
        result.val_stats = self._compute_split_stats(
            "val", result.val_indices, df, bm25_matrix, project_col, has_link_col
        )
        result.test_stats = self._compute_split_stats(
            "test", result.test_indices, df, bm25_matrix, project_col, has_link_col
        )

        # Stats for excluded issues (if any)
        if len(result.missing_timestamp_indices) > 0:
            result.excluded_stats = self._compute_split_stats(
                "excluded",
                result.missing_timestamp_indices,
                df,
                bm25_matrix,
                project_col,
                has_link_col,
            )

        return result

    def _compute_split_stats(
        self,
        name: str,
        indices: npt.NDArray[np.intp],
        df: pd.DataFrame,
        bm25_matrix: sparse.csr_matrix | None,
        project_col: str,
        has_link_col: str | None,
    ) -> SplitStatistics:
        """Compute statistics for a single split."""
        if len(indices) == 0:
            return SplitStatistics(
                name=name,
                total_issues=0,
                issues_with_links=0,
                issues_without_links=0,
            )

        split_df = df.iloc[indices]

        # Date range
        timestamps = pd.to_datetime(split_df["created_at"], errors="coerce").dropna()
        if len(timestamps) > 0:
            date_range = (str(timestamps.min().date()), str(timestamps.max().date()))
        else:
            date_range = None

        # Project distribution
        project_counts = split_df[project_col].value_counts().to_dict()
        n_projects = len(project_counts)

        # Issues with/without links
        if has_link_col and has_link_col in split_df.columns:
            issues_with_links = int(split_df[has_link_col].sum())
            issues_without_links = len(indices) - issues_with_links
        elif bm25_matrix is not None:
            # Infer from BM25 matrix (nonzero rows have links)
            split_matrix = bm25_matrix[indices]
            nnz_per_row = np.asarray(split_matrix.getnnz(axis=1))
            issues_with_links = int(np.sum(nnz_per_row > 0))
            issues_without_links = int(np.sum(nnz_per_row == 0))
        else:
            issues_with_links = 0
            issues_without_links = len(indices)

        # BM25 statistics
        bm25_nnz_mean = 0.0
        bm25_nnz_median = 0.0
        bm25_nnz_std = 0.0
        bm25_nnz_max = 0
        bm25_nnz_min = 0

        if bm25_matrix is not None:
            split_matrix = bm25_matrix[indices]
            nnz_per_row = np.asarray(split_matrix.getnnz(axis=1))
            if len(nnz_per_row) > 0:
                bm25_nnz_mean = float(np.mean(nnz_per_row))
                bm25_nnz_median = float(np.median(nnz_per_row))
                bm25_nnz_std = float(np.std(nnz_per_row))
                bm25_nnz_max = int(np.max(nnz_per_row))
                bm25_nnz_min = int(np.min(nnz_per_row))

        return SplitStatistics(
            name=name,
            total_issues=len(indices),
            issues_with_links=issues_with_links,
            issues_without_links=issues_without_links,
            date_range=date_range,
            bm25_nnz_mean=bm25_nnz_mean,
            bm25_nnz_median=bm25_nnz_median,
            bm25_nnz_std=bm25_nnz_std,
            bm25_nnz_max=bm25_nnz_max,
            bm25_nnz_min=bm25_nnz_min,
            project_counts=project_counts,
            n_projects=n_projects,
        )

    def _verify_no_overlap(
        self,
        train_idx: npt.NDArray[np.intp],
        val_idx: npt.NDArray[np.intp],
        test_idx: npt.NDArray[np.intp],
    ) -> None:
        """Verify no overlap between splits."""
        train_set = set(train_idx)
        val_set = set(val_idx)
        test_set = set(test_idx)

        train_val_overlap = len(train_set & val_set)
        train_test_overlap = len(train_set & test_set)
        val_test_overlap = len(val_set & test_set)

        if train_val_overlap > 0:
            raise ValueError(f"Train/val overlap: {train_val_overlap} indices")
        if train_test_overlap > 0:
            raise ValueError(f"Train/test overlap: {train_test_overlap} indices")
        if val_test_overlap > 0:
            raise ValueError(f"Val/test overlap: {val_test_overlap} indices")

        logger.info("✓ No overlap between splits")

    def _verify_temporal_ordering(
        self,
        df: pd.DataFrame,  # noqa: ARG002 - kept for potential debugging
        timestamps: pd.Series,
        train_idx: npt.NDArray[np.intp],
        val_idx: npt.NDArray[np.intp],
        test_idx: npt.NDArray[np.intp],
    ) -> None:
        """Verify temporal ordering: max(train) < min(val) < max(val) < min(test)."""
        if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
            logger.warning("Cannot verify temporal ordering: empty split(s)")
            return

        train_dates = timestamps.iloc[train_idx].dropna()
        val_dates = timestamps.iloc[val_idx].dropna()
        test_dates = timestamps.iloc[test_idx].dropna()

        if len(train_dates) == 0 or len(val_dates) == 0 or len(test_dates) == 0:
            logger.warning("Cannot verify temporal ordering: no valid timestamps")
            return

        max_train = train_dates.max()
        min_val = val_dates.min()
        max_val = val_dates.max()
        min_test = test_dates.min()

        if max_train >= min_val:
            raise ValueError(f"Temporal violation: max(train)={max_train} >= min(val)={min_val}")
        if max_val >= min_test:
            raise ValueError(f"Temporal violation: max(val)={max_val} >= min(test)={min_test}")

        logger.info("✓ Temporal ordering verified:")
        logger.info(f"  Train: ... to {max_train.date()}")
        logger.info(f"  Val: {min_val.date()} to {max_val.date()}")
        logger.info(f"  Test: {min_test.date()} to ...")

    def verify_against_metadata(
        self,
        metadata_path: str | Path,
        tolerance: float = 0.005,
    ) -> dict[str, bool]:
        """Verify split sizes match CPPR-9 extraction metadata.

        Args:
            metadata_path: Path to extraction_results.json or split_info.json.
            tolerance: Allowed relative difference (default 0.5%).

        Returns:
            Dict with verification results.
        """
        if self._result is None:
            raise ValueError("Must call fit() before verify_against_metadata()")

        with open(metadata_path) as f:
            metadata = json.load(f)

        # Handle both extraction_results.json and split_info.json formats
        if "train_size" in metadata:
            expected_train = metadata["train_size"]
            expected_val = metadata["val_size"]
            expected_test = metadata["test_size"]
        elif "train_indices" in metadata:
            expected_train = len(metadata["train_indices"])
            expected_val = len(metadata["val_indices"])
            expected_test = len(metadata["test_indices"])
        else:
            logger.warning("Cannot find split sizes in metadata")
            return {
                "train_match": False,
                "val_match": False,
                "test_match": False,
                "all_match": False,
            }

        actual_train = len(self._result.train_indices)
        actual_val = len(self._result.val_indices)
        actual_test = len(self._result.test_indices)

        def check_match(actual: int, expected: int, name: str) -> bool:
            if expected == 0:
                return actual == 0
            diff = abs(actual - expected) / expected
            match = diff <= tolerance
            if not match:
                logger.warning(f"{name} mismatch: {actual:,} vs {expected:,} (diff={diff:.2%})")
            return match

        results = {
            "train_match": check_match(actual_train, expected_train, "Train"),
            "val_match": check_match(actual_val, expected_val, "Val"),
            "test_match": check_match(actual_test, expected_test, "Test"),
        }
        results["all_match"] = all(results.values())

        if results["all_match"]:
            logger.info("✓ Split sizes match CPPR-9 metadata")
        else:
            logger.warning("⚠ Split sizes differ from CPPR-9 metadata")

        return results

    def save(
        self,
        output_dir: str | Path,
        save_indices: bool = True,
        save_summary: bool = True,
    ) -> dict[str, Path]:
        """Save split indices and summary to disk.

        Args:
            output_dir: Directory to save outputs.
            save_indices: Whether to save numpy index files.
            save_summary: Whether to save JSON summary.

        Returns:
            Dict of output file paths.
        """
        if self._result is None:
            raise ValueError("Must call fit() before save()")

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        saved_files: dict[str, Path] = {}

        # Save indices
        if save_indices:
            train_path = output_dir / "train_idx.npy"
            val_path = output_dir / "val_idx.npy"
            test_path = output_dir / "test_idx.npy"

            np.save(train_path, self._result.train_indices)
            np.save(val_path, self._result.val_indices)
            np.save(test_path, self._result.test_indices)

            saved_files["train_indices"] = train_path
            saved_files["val_indices"] = val_path
            saved_files["test_indices"] = test_path

            logger.info(f"Saved index files to {output_dir}")

        # Save summary
        if save_summary:
            summary = self._build_summary()
            summary_path = output_dir / "split_summary.json"

            with open(summary_path, "w") as f:
                json.dump(summary, f, indent=2, default=str)

            saved_files["summary"] = summary_path
            logger.info(f"Saved summary to {summary_path}")

        return saved_files

    def _build_summary(self) -> dict[str, Any]:
        """Build summary dictionary for JSON export."""
        if self._result is None:
            raise ValueError("No split result available")

        result = self._result

        summary: dict[str, Any] = {
            "dataset": "SEOSS-12",
            "total_issues": len(result.train_indices)
            + len(result.val_indices)
            + len(result.test_indices),
            "split_method": "temporal",
            "split_boundaries": result.split_boundaries,
            "missing_timestamp_strategy": result.missing_timestamp_strategy,
            "splits": {},
        }

        # Add stats for each split
        for stats in [result.train_stats, result.val_stats, result.test_stats]:
            if stats is not None:
                summary["splits"][stats.name] = {
                    "total_issues": stats.total_issues,
                    "date_range": stats.date_range,
                    "issues_with_links": stats.issues_with_links,
                    "issues_without_links": stats.issues_without_links,
                    "bm25_nnz_mean": round(stats.bm25_nnz_mean, 3),
                    "bm25_nnz_median": stats.bm25_nnz_median,
                    "bm25_nnz_std": round(stats.bm25_nnz_std, 3),
                    "n_projects": stats.n_projects,
                    "project_counts": stats.project_counts,
                }

        # Edge cases and missing timestamp handling
        summary["edge_cases"] = {
            "excluded_issues": len(result.missing_timestamp_indices),
            "missing_timestamp_strategy": result.missing_timestamp_strategy,
        }

        if result.excluded_stats is not None:
            summary["edge_cases"]["excluded_stats"] = {
                "total_issues": result.excluded_stats.total_issues,
                "project_counts": result.excluded_stats.project_counts,
            }

        # Missing timestamp assignment details (for proportional strategy)
        if result.missing_assignment is not None:
            ma = result.missing_assignment
            summary["missing_timestamp_assignment"] = {
                "total_assigned": ma.total_assigned,
                "assigned_to_train": ma.assigned_to_train,
                "assigned_to_val": ma.assigned_to_val,
                "assigned_to_test": ma.assigned_to_test,
                "projects_without_timestamps": ma.projects_without_timestamps,
                "per_project": ma.per_project,
            }

        return summary

    @classmethod
    def load(
        cls, output_dir: str | Path
    ) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], npt.NDArray[np.intp]]:
        """Load split indices from disk.

        Args:
            output_dir: Directory containing saved splits.

        Returns:
            Tuple of (train_idx, val_idx, test_idx).
        """
        output_dir = Path(output_dir)

        train_idx = np.load(output_dir / "train_idx.npy")
        val_idx = np.load(output_dir / "val_idx.npy")
        test_idx = np.load(output_dir / "test_idx.npy")

        logger.info(
            f"Loaded splits: train={len(train_idx):,}, val={len(val_idx):,}, test={len(test_idx):,}"
        )

        return train_idx, val_idx, test_idx


# =============================================================================
# Convenience Functions
# =============================================================================


def create_temporal_splits(
    df: pd.DataFrame,
    train_end: str = "2015-12-31",
    val_end: str = "2016-12-31",
    missing_strategy: str = "proportional",
    random_seed: int = 42,
    output_dir: str | Path | None = None,
    bm25_matrix: sparse.csr_matrix | None = None,
) -> SplitResult:
    """Convenience function to create temporal splits.

    Args:
        df: DataFrame with issues.
        train_end: Last date for train split.
        val_end: Last date for val split.
        missing_strategy: How to handle missing timestamps.
            - "exclude": Leave out (breaks BM25 alignment)
            - "train": Assign all to train
            - "proportional": Distribute by project ratios (recommended)
        random_seed: Seed for reproducible assignment.
        output_dir: Optional directory to save outputs.
        bm25_matrix: Optional BM25 matrix for statistics.

    Returns:
        SplitResult with indices and statistics.
    """
    splitter = TemporalSplitter(
        train_end=train_end,
        val_end=val_end,
        missing_strategy=missing_strategy,
        random_seed=random_seed,
    )

    result = splitter.fit(df)

    if bm25_matrix is not None:
        result = splitter.compute_statistics(bm25_matrix=bm25_matrix)

    if output_dir is not None:
        splitter.save(output_dir)

    return result


def verify_project_diversity(
    df: pd.DataFrame,
    train_idx: npt.NDArray[np.intp],
    val_idx: npt.NDArray[np.intp],
    test_idx: npt.NDArray[np.intp],
    project_col: str = "project",
    min_val_projects: int = 10,
    min_test_projects: int = 10,
) -> dict[str, Any]:
    """Verify project diversity across splits.

    Args:
        df: DataFrame with issues.
        train_idx: Training indices.
        val_idx: Validation indices.
        test_idx: Test indices.
        project_col: Column containing project names.
        min_val_projects: Minimum projects expected in val.
        min_test_projects: Minimum projects expected in test.

    Returns:
        Dict with diversity statistics.
    """
    train_projects = set(df.iloc[train_idx][project_col].unique())
    val_projects = set(df.iloc[val_idx][project_col].unique())
    test_projects = set(df.iloc[test_idx][project_col].unique())

    all_projects = train_projects | val_projects | test_projects

    missing_from_val = train_projects - val_projects
    missing_from_test = train_projects - test_projects

    result = {
        "all_projects": sorted(all_projects),
        "train_projects": len(train_projects),
        "val_projects": len(val_projects),
        "test_projects": len(test_projects),
        "missing_from_val": sorted(missing_from_val),
        "missing_from_test": sorted(missing_from_test),
        "val_diversity_ok": len(val_projects) >= min_val_projects,
        "test_diversity_ok": len(test_projects) >= min_test_projects,
    }

    if missing_from_val:
        logger.warning(f"Projects missing from val: {missing_from_val}")
    if missing_from_test:
        logger.warning(f"Projects missing from test: {missing_from_test}")

    return result


# =============================================================================
# CLI Entry Point
# =============================================================================


def main() -> None:
    """CLI entry point for temporal splitter."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Create temporal dataset splits for CPPR",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/processed/seoss12",
        help="Directory with SEOSS parquet files",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/splits/seoss12",
        help="Output directory for split files",
    )
    parser.add_argument(
        "--bm25-matrix",
        type=str,
        default=None,
        help="Path to BM25 matrix (npz) for statistics",
    )
    parser.add_argument(
        "--train-end",
        type=str,
        default="2015-12-31",
        help="Last date for training data",
    )
    parser.add_argument(
        "--val-end",
        type=str,
        default="2016-12-31",
        help="Last date for validation data",
    )
    parser.add_argument(
        "--missing-strategy",
        type=str,
        choices=["exclude", "train", "proportional"],
        default="proportional",
        help="How to handle missing timestamps (proportional recommended)",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed for reproducible proportional assignment",
    )
    parser.add_argument(
        "--verify-metadata",
        type=str,
        default=None,
        help="Path to CPPR-9 extraction_results.json for verification",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    # Load data
    logger.info(f"Loading data from {args.data_dir}")
    data_dir = Path(args.data_dir)

    # Find all parquet files
    parquet_files = list(data_dir.glob("*.parquet"))
    if not parquet_files:
        logger.error(f"No parquet files found in {data_dir}")
        return

    # Load and concatenate
    all_dfs = []
    for pf in parquet_files:
        if pf.name.startswith("_"):
            continue
        df = pd.read_parquet(pf)
        df["project"] = pf.stem
        all_dfs.append(df)

    df = pd.concat(all_dfs, ignore_index=True)
    logger.info(f"Loaded {len(df):,} issues from {len(all_dfs)} projects")

    # Load BM25 matrix if provided
    bm25_matrix = None
    if args.bm25_matrix:
        logger.info(f"Loading BM25 matrix from {args.bm25_matrix}")
        bm25_matrix = sparse.load_npz(args.bm25_matrix).tocsr()

    # Create splits
    splitter = TemporalSplitter(
        train_end=args.train_end,
        val_end=args.val_end,
        missing_strategy=args.missing_strategy,
        random_seed=args.random_seed,
    )

    result = splitter.fit(df)

    if bm25_matrix is not None:
        result = splitter.compute_statistics(bm25_matrix=bm25_matrix)

    # Verify against metadata if provided
    if args.verify_metadata:
        splitter.verify_against_metadata(args.verify_metadata)

    # Check project diversity
    diversity = verify_project_diversity(
        df,
        result.train_indices,
        result.val_indices,
        result.test_indices,
    )
    logger.info(
        f"Project diversity: train={diversity['train_projects']}, "
        f"val={diversity['val_projects']}, test={diversity['test_projects']}"
    )

    # Save outputs
    saved = splitter.save(args.output_dir)
    logger.info(f"Saved {len(saved)} files to {args.output_dir}")

    # Print summary
    print("\n" + "=" * 60)
    print("TEMPORAL SPLIT SUMMARY")
    print("=" * 60)
    print(f"Total issues: {len(df):,}")
    print(
        f"Train: {len(result.train_indices):,} ({len(result.train_indices) / len(df) * 100:.1f}%)"
    )
    print(f"Val: {len(result.val_indices):,} ({len(result.val_indices) / len(df) * 100:.1f}%)")
    print(f"Test: {len(result.test_indices):,} ({len(result.test_indices) / len(df) * 100:.1f}%)")
    print(f"Excluded (unassigned): {len(result.missing_timestamp_indices):,}")

    # Show missing timestamp assignment details
    if result.missing_assignment is not None:
        ma = result.missing_assignment
        print("-" * 60)
        print(f"Missing timestamp issues assigned: {ma.total_assigned:,}")
        print(f"  → Train: +{ma.assigned_to_train:,}")
        print(f"  → Val: +{ma.assigned_to_val:,}")
        print(f"  → Test: +{ma.assigned_to_test:,}")
        if ma.projects_without_timestamps:
            print(f"  Projects with no timestamps: {ma.projects_without_timestamps}")

    # Verify coverage
    total = len(result.train_indices) + len(result.val_indices) + len(result.test_indices)
    if total == len(df):
        print("-" * 60)
        print(f"✓ Full coverage: {total:,} = {len(df):,} (100%)")
    else:
        print(f"⚠ Partial coverage: {total:,} / {len(df):,}")

    print("=" * 60)


if __name__ == "__main__":
    main()
