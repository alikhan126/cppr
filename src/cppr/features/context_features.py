"""Context Feature Extraction for CPPR.

CPPR-15: Build Issue-to-Context Feature Extractor

Extracts temporal and metadata context features from SEOSS issues,
aligned with text embeddings (CPPR-13) and code signals (CPPR-14).

Features extracted:
- Temporal: created_at_days, project_age_days, time_since_project_start_days
- Metadata: issue_type (one-hot, 27 types), priority (ordinal 1-5)

Usage:
    from cppr.features.context_features import ContextFeatureExtractor

    # Extract features from SEOSS data
    extractor = ContextFeatureExtractor.from_seoss(
        data_dir="data/processed/seoss12",
        output_dir="data/features/seoss12",
    )

    # Get features for a single issue
    features = extractor.get_features("DERBY-5772")

    # Get batch features
    batch = extractor.get_batch(["DERBY-5772", "SPARK-1234"])
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import sparse

logger = logging.getLogger(__name__)


# =============================================================================
# Constants
# =============================================================================

# Global origin for computing days (2001-01-01 UTC)
GLOBAL_ORIGIN = datetime(2001, 1, 1, tzinfo=timezone.utc)

# Issue type vocabulary (27 types from SEOSS EDA)
ISSUE_TYPE_VOCAB: dict[str, int] = {
    "Bug": 0,
    "Improvement": 1,
    "Sub-task": 2,
    "New Feature": 3,
    "Task": 4,
    "Feature Request": 5,
    "Enhancement": 6,
    "Test": 7,
    "Wish": 8,
    "Documentation": 9,
    "Quality Risk": 10,
    "Component Upgrade": 11,
    "Question": 12,
    "Umbrella": 13,
    "Brainstorming": 14,
    "Dependency upgrade": 15,
    "Story": 16,
    "Epic": 17,
    "Request": 18,
    "Patch": 19,
    "IT Help": 20,
    "Component Upgrade Subtask": 21,
    "Technical task": 22,
    "Release": 23,
    "New Git Repo": 24,
    "New JIRA Project": 25,
    "Github Integration": 26,
}

ISSUE_TYPE_VOCAB_INV: dict[int, str] = {v: k for k, v in ISSUE_TYPE_VOCAB.items()}

# Priority mapping to ordinal values
# Standard JIRA priorities + additional values found in SEOSS
PRIORITY_MAPPING: dict[str, int] = {
    "Blocker": 5,
    "Highest": 5,
    "Critical": 4,
    "High": 4,
    "Major": 3,
    "Medium": 3,
    "Minor": 2,
    "Low": 2,
    "Trivial": 1,
    "Lowest": 1,
    "Optional": 1,
}

# Default priority for missing values (mode is Major)
DEFAULT_PRIORITY = 3


# =============================================================================
# Data Classes
# =============================================================================


@dataclass
class TemporalStats:
    """Statistics for temporal features."""

    created_at_days: dict[str, float] = field(default_factory=dict)
    project_age_days: dict[str, float] = field(default_factory=dict)
    project_start_dates: dict[str, str] = field(default_factory=dict)
    missing_created_at_count: int = 0
    missing_created_at_pct: float = 0.0
    imputed_per_project: dict[str, int] = field(default_factory=dict)


@dataclass
class MetadataStats:
    """Statistics for metadata features."""

    issue_type_counts: dict[str, int] = field(default_factory=dict)
    issue_type_coverage_top10: float = 0.0
    priority_counts: dict[str, int] = field(default_factory=dict)
    missing_priority_count: int = 0
    priority_imputed_count: int = 0
    unmapped_priorities: dict[str, int] = field(default_factory=dict)


@dataclass
class FeatureMetadata:
    """Metadata for context features including normalization params."""

    issue_type_vocab: dict[str, int] = field(default_factory=dict)
    priority_mapping: dict[str, int] = field(default_factory=dict)
    temporal_normalization: dict[str, dict[str, float]] = field(default_factory=dict)
    project_start_dates: dict[str, str] = field(default_factory=dict)
    global_origin: str = ""
    total_issues: int = 0
    created_at: str = ""


@dataclass
class FeatureStats:
    """Summary statistics for all context features."""

    temporal: TemporalStats = field(default_factory=TemporalStats)
    metadata: MetadataStats = field(default_factory=MetadataStats)


# =============================================================================
# Feature Extraction Functions
# =============================================================================


def compute_days_since_origin(
    timestamps: pd.Series,
    origin: datetime = GLOBAL_ORIGIN,
) -> npt.NDArray[np.float64]:
    """Convert timestamps to days since global origin.

    Args:
        timestamps: Pandas Series of datetime values.
        origin: Reference datetime for computing days.

    Returns:
        Array of days since origin (NaN for missing values).
    """
    # Convert to UTC if not already
    if timestamps.dt.tz is None:
        timestamps = timestamps.dt.tz_localize("UTC")
    elif str(timestamps.dt.tz) != "UTC":
        timestamps = timestamps.dt.tz_convert("UTC")

    # Compute days since origin
    origin_ts = pd.Timestamp(origin)
    days = (timestamps - origin_ts).dt.total_seconds() / 86400.0

    return np.asarray(days.values, dtype=np.float64)


def compute_project_age_days(
    df: pd.DataFrame,
    project_start_dates: dict[str, pd.Timestamp],
) -> npt.NDArray[np.float64]:
    """Compute days since project start for each issue.

    Args:
        df: DataFrame with 'created_at' and 'project' columns.
        project_start_dates: Dict mapping project -> earliest issue date.

    Returns:
        Array of project age in days (NaN for missing values).
    """
    result = np.full(len(df), np.nan, dtype=np.float64)

    for project, start_date in project_start_dates.items():
        mask = df["project"] == project
        project_issues = df.loc[mask, "created_at"]

        if project_issues.dt.tz is None:
            project_issues = project_issues.dt.tz_localize("UTC")

        days = (project_issues - start_date).dt.total_seconds() / 86400.0
        result[mask.values] = days.values

    return result


def impute_temporal_features(
    days: npt.NDArray[np.float64],
    projects: pd.Series,
) -> tuple[npt.NDArray[np.float64], dict[str, int]]:
    """Impute missing temporal values with per-project median.

    Args:
        days: Array of days (may contain NaN).
        projects: Series of project names.

    Returns:
        Tuple of (imputed array, dict of imputed counts per project).
    """
    result = days.copy()
    imputed_counts: dict[str, int] = {}

    for project in projects.unique():
        mask = projects == project
        project_values = result[mask]
        missing_mask = np.isnan(project_values)

        if missing_mask.any():
            # Compute median from non-missing values
            valid_values = project_values[~missing_mask]
            if len(valid_values) > 0:
                median_val = np.median(valid_values)
            else:
                # All missing for this project - use global median
                global_valid = result[~np.isnan(result)]
                median_val = np.median(global_valid) if len(global_valid) > 0 else 0.0

            # Impute
            project_indices = np.where(mask)[0]
            for idx in project_indices[missing_mask]:
                result[idx] = median_val

            imputed_counts[project] = int(missing_mask.sum())

    return result, imputed_counts


def normalize_features(
    features: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], float, float]:
    """Z-score normalize features.

    Args:
        features: Array of feature values.

    Returns:
        Tuple of (normalized array, mean, std).
    """
    mean = float(np.mean(features))
    std = float(np.std(features))

    if std == 0:
        std = 1.0  # Avoid division by zero

    normalized = (features - mean) / std
    return normalized, mean, std


def encode_issue_type_onehot(
    issue_types: pd.Series,
    vocab: dict[str, int] | None = None,
) -> npt.NDArray[np.float32]:
    """Encode issue types as one-hot vectors.

    Args:
        issue_types: Series of issue type strings.
        vocab: Issue type vocabulary (default: ISSUE_TYPE_VOCAB).

    Returns:
        One-hot encoded array of shape (n_issues, n_types).
    """
    if vocab is None:
        vocab = ISSUE_TYPE_VOCAB

    n_issues = len(issue_types)
    n_types = len(vocab)
    onehot = np.zeros((n_issues, n_types), dtype=np.float32)

    for i, issue_type in enumerate(issue_types):
        if issue_type in vocab:
            onehot[i, vocab[issue_type]] = 1.0
        else:
            # Unknown type - log warning and skip (row remains all zeros)
            logger.warning(f"Unknown issue type: {issue_type}")

    return onehot


def encode_priority_ordinal(
    priorities: pd.Series,
    mapping: dict[str, int] | None = None,
    default: int = DEFAULT_PRIORITY,
) -> tuple[npt.NDArray[np.int8], dict[str, int]]:
    """Encode priorities as ordinal integers.

    Args:
        priorities: Series of priority strings.
        mapping: Priority to ordinal mapping (default: PRIORITY_MAPPING).
        default: Default value for missing/unknown priorities.

    Returns:
        Tuple of (ordinal array, dict of unmapped priority counts).
    """
    if mapping is None:
        mapping = PRIORITY_MAPPING

    n_issues = len(priorities)
    result = np.full(n_issues, default, dtype=np.int8)
    unmapped: dict[str, int] = {}

    for i, priority in enumerate(priorities):
        if pd.isna(priority) or priority == "None" or priority is None:
            # Keep default (imputed)
            continue
        elif priority in mapping:
            result[i] = mapping[priority]
        else:
            # Unknown priority - use default and log
            unmapped[str(priority)] = unmapped.get(str(priority), 0) + 1
            result[i] = default

    return result, unmapped


# =============================================================================
# Context Feature Extractor
# =============================================================================


class ContextFeatureExtractor:
    """Extract and manage context features for SEOSS issues.

    Provides temporal and metadata context features aligned with
    text embeddings and code signals.

    Attributes:
        temporal_features: Normalized temporal features (n_issues, 3).
        temporal_features_raw: Raw temporal features before normalization.
        issue_type_onehot: One-hot encoded issue types (n_issues, 27).
        priority: Ordinal priority values (n_issues,).
        issue_index: Mapping from issue_id to row index.
        metadata: Feature metadata including normalization params.
        stats: Feature extraction statistics.
    """

    def __init__(
        self,
        temporal_features: npt.NDArray[np.float32],
        temporal_features_raw: npt.NDArray[np.float64],
        issue_type_onehot: npt.NDArray[np.float32],
        priority: npt.NDArray[np.int8],
        issue_index: dict[str, int],
        metadata: FeatureMetadata,
        stats: FeatureStats,
    ) -> None:
        """Initialize the extractor with precomputed features."""
        self.temporal_features = temporal_features
        self.temporal_features_raw = temporal_features_raw
        self.issue_type_onehot = issue_type_onehot
        self.priority = priority
        self.issue_index = issue_index
        self.index_to_issue = {v: k for k, v in issue_index.items()}
        self.metadata = metadata
        self.stats = stats

    @property
    def n_issues(self) -> int:
        """Return total number of issues."""
        return len(self.issue_index)

    @property
    def temporal_dim(self) -> int:
        """Return temporal feature dimension."""
        return int(self.temporal_features.shape[1])

    @property
    def issue_type_dim(self) -> int:
        """Return issue type one-hot dimension."""
        return int(self.issue_type_onehot.shape[1])

    @property
    def context_dim(self) -> int:
        """Return total context feature dimension."""
        return self.temporal_dim + self.issue_type_dim + 1  # +1 for priority

    def get_features(self, issue_id: str) -> dict[str, Any]:
        """Get all context features for a single issue.

        Args:
            issue_id: Issue identifier (e.g., "DERBY-5772").

        Returns:
            Dictionary with all context features for the issue.

        Raises:
            KeyError: If issue_id not found.
        """
        if issue_id not in self.issue_index:
            raise KeyError(f"Issue not found: {issue_id}")

        idx = self.issue_index[issue_id]

        return {
            "issue_id": issue_id,
            "index": idx,
            "temporal": self.temporal_features[idx].tolist(),
            "temporal_raw": self.temporal_features_raw[idx].tolist(),
            "issue_type_onehot": self.issue_type_onehot[idx].tolist(),
            "issue_type": self._get_issue_type_name(idx),
            "priority": int(self.priority[idx]),
        }

    def get_batch(
        self,
        issue_ids: list[str],
    ) -> dict[str, npt.NDArray[Any]]:
        """Get context features for a batch of issues.

        Args:
            issue_ids: List of issue identifiers.

        Returns:
            Dictionary with batched arrays for each feature type.

        Raises:
            KeyError: If any issue_id not found.
        """
        indices = [self.issue_index[iid] for iid in issue_ids]

        return {
            "indices": np.array(indices),
            "temporal": self.temporal_features[indices],
            "issue_type_onehot": self.issue_type_onehot[indices],
            "priority": self.priority[indices],
        }

    def get_features_by_index(self, idx: int) -> dict[str, Any]:
        """Get context features by row index.

        Args:
            idx: Row index (0 to n_issues-1).

        Returns:
            Dictionary with all context features.
        """
        issue_id = self.index_to_issue.get(idx, f"unknown_{idx}")

        return {
            "issue_id": issue_id,
            "index": idx,
            "temporal": self.temporal_features[idx].tolist(),
            "temporal_raw": self.temporal_features_raw[idx].tolist(),
            "issue_type_onehot": self.issue_type_onehot[idx].tolist(),
            "issue_type": self._get_issue_type_name(idx),
            "priority": int(self.priority[idx]),
        }

    def _get_issue_type_name(self, idx: int) -> str:
        """Get issue type name from one-hot encoding."""
        type_idx = int(np.argmax(self.issue_type_onehot[idx]))
        return ISSUE_TYPE_VOCAB_INV.get(type_idx, "Unknown")

    @classmethod
    def from_seoss(
        cls,
        data_dir: str | Path,
        output_dir: str | Path | None = None,
        save_artifacts: bool = True,
    ) -> ContextFeatureExtractor:
        """Extract context features from SEOSS parquet files.

        Args:
            data_dir: Directory with SEOSS parquet files.
            output_dir: Directory to save artifacts (default: data_dir parent).
            save_artifacts: Whether to save feature arrays and metadata.

        Returns:
            Configured ContextFeatureExtractor instance.
        """
        data_path = Path(data_dir)
        if output_dir is None:
            output_dir = data_path.parent / "features" / data_path.name
        output_path = Path(output_dir)

        logger.info(f"Extracting context features from {data_path}")

        # Load all parquet files in consistent order
        projects = sorted(
            [f.stem for f in data_path.glob("*.parquet") if not f.name.startswith("_")]
        )
        logger.info(f"Found {len(projects)} projects: {projects}")

        dfs = []
        for project in projects:
            df = pd.read_parquet(data_path / f"{project}.parquet")
            dfs.append(df)
            logger.debug(f"Loaded {len(df):,} issues from {project}")

        all_df = pd.concat(dfs, ignore_index=True)
        logger.info(f"Total issues: {len(all_df):,}")

        # Build issue index
        issue_index = {iid: idx for idx, iid in enumerate(all_df["issue_key"])}

        # Compute project start dates (earliest issue per project)
        project_start_dates: dict[str, pd.Timestamp] = {}
        for project in projects:
            project_mask = all_df["project"] == project
            project_dates = all_df.loc[project_mask, "created_at"].dropna()
            if len(project_dates) > 0:
                start_date = project_dates.min()
                if start_date.tz is None:
                    start_date = start_date.tz_localize("UTC")
                project_start_dates[project] = start_date
            else:
                # Fallback to global minimum
                project_start_dates[project] = pd.Timestamp(GLOBAL_ORIGIN)

        logger.info("Computing temporal features...")

        # Compute created_at_days
        created_at_days = compute_days_since_origin(all_df["created_at"])
        missing_count = int(np.isnan(created_at_days).sum())
        logger.info(
            f"Missing created_at: {missing_count:,} ({100 * missing_count / len(all_df):.1f}%)"
        )

        # Impute missing values
        created_at_days_imputed, imputed_counts = impute_temporal_features(
            created_at_days, all_df["project"]
        )
        logger.info(f"Imputed {sum(imputed_counts.values()):,} missing created_at values")

        # Compute project_age_days
        project_age_days = compute_project_age_days(all_df, project_start_dates)
        project_age_days_imputed, _ = impute_temporal_features(project_age_days, all_df["project"])

        # Stack raw temporal features
        temporal_raw = np.column_stack(
            [
                created_at_days_imputed,
                project_age_days_imputed,
                project_age_days_imputed,  # time_since_project_start (same as project_age)
            ]
        )

        # Normalize each temporal feature
        temporal_normalized = np.zeros_like(temporal_raw, dtype=np.float32)
        norm_params: dict[str, dict[str, float]] = {}

        feature_names = ["created_at_days", "project_age_days", "time_since_project_start_days"]
        for i, name in enumerate(feature_names):
            normalized, mean, std = normalize_features(temporal_raw[:, i])
            temporal_normalized[:, i] = normalized.astype(np.float32)
            norm_params[name] = {"mean": mean, "std": std}
            logger.info(f"{name}: mean={mean:.2f}, std={std:.2f}")

        logger.info("Encoding metadata features...")

        # Encode issue types
        issue_type_onehot = encode_issue_type_onehot(all_df["issue_type"])
        logger.info(f"Issue type one-hot shape: {issue_type_onehot.shape}")

        # Encode priorities
        priority, unmapped = encode_priority_ordinal(all_df["priority"])
        missing_priority = int((all_df["priority"].isna() | (all_df["priority"] == "None")).sum())
        logger.info(f"Priority encoding complete. Missing/None: {missing_priority:,}")
        if unmapped:
            logger.warning(f"Unmapped priorities: {unmapped}")

        # Compute statistics
        temporal_stats = TemporalStats(
            created_at_days={
                "min": float(np.min(created_at_days_imputed)),
                "max": float(np.max(created_at_days_imputed)),
                "mean": float(np.mean(created_at_days_imputed)),
                "median": float(np.median(created_at_days_imputed)),
                "p25": float(np.percentile(created_at_days_imputed, 25)),
                "p75": float(np.percentile(created_at_days_imputed, 75)),
            },
            project_age_days={
                "min": float(np.min(project_age_days_imputed)),
                "max": float(np.max(project_age_days_imputed)),
                "mean": float(np.mean(project_age_days_imputed)),
                "median": float(np.median(project_age_days_imputed)),
            },
            project_start_dates={p: str(d) for p, d in project_start_dates.items()},
            missing_created_at_count=missing_count,
            missing_created_at_pct=100 * missing_count / len(all_df),
            imputed_per_project=imputed_counts,
        )

        # Issue type counts
        type_counts = all_df["issue_type"].value_counts().to_dict()
        top10_count = sum(list(type_counts.values())[:10])
        top10_coverage = 100 * top10_count / len(all_df)

        metadata_stats = MetadataStats(
            issue_type_counts=type_counts,
            issue_type_coverage_top10=top10_coverage,
            priority_counts=all_df["priority"].value_counts(dropna=False).to_dict(),
            missing_priority_count=missing_priority,
            priority_imputed_count=missing_priority,
            unmapped_priorities=unmapped,
        )

        stats = FeatureStats(temporal=temporal_stats, metadata=metadata_stats)

        # Build metadata
        metadata = FeatureMetadata(
            issue_type_vocab=ISSUE_TYPE_VOCAB,
            priority_mapping=PRIORITY_MAPPING,
            temporal_normalization=norm_params,
            project_start_dates={p: str(d) for p, d in project_start_dates.items()},
            global_origin=str(GLOBAL_ORIGIN),
            total_issues=len(all_df),
            created_at=datetime.now(timezone.utc).isoformat(),
        )

        # Save artifacts if requested
        if save_artifacts:
            output_path.mkdir(parents=True, exist_ok=True)

            np.save(output_path / "temporal_features.npy", temporal_normalized)
            np.save(output_path / "temporal_features_raw.npy", temporal_raw)
            np.save(output_path / "issue_type_onehot.npy", issue_type_onehot)
            np.save(output_path / "priority.npy", priority)

            # Save issue index
            with open(output_path / "issue_index.json", "w") as f:
                json.dump(issue_index, f, indent=2)

            # Save metadata
            with open(output_path / "feature_metadata.json", "w") as f:
                json.dump(asdict(metadata), f, indent=2)

            # Save stats
            with open(output_path / "feature_stats.json", "w") as f:
                json.dump(asdict(stats), f, indent=2)

            logger.info(f"Saved context feature artifacts to {output_path}")

        return cls(
            temporal_features=temporal_normalized,
            temporal_features_raw=temporal_raw,
            issue_type_onehot=issue_type_onehot,
            priority=priority,
            issue_index=issue_index,
            metadata=metadata,
            stats=stats,
        )

    @classmethod
    def from_artifacts(
        cls,
        artifacts_dir: str | Path,
    ) -> ContextFeatureExtractor:
        """Load extractor from saved artifacts.

        Args:
            artifacts_dir: Directory containing feature artifacts.

        Returns:
            Loaded ContextFeatureExtractor instance.
        """
        path = Path(artifacts_dir)

        logger.info(f"Loading context features from {path}")

        temporal_features = np.load(path / "temporal_features.npy")
        temporal_features_raw = np.load(path / "temporal_features_raw.npy")
        issue_type_onehot = np.load(path / "issue_type_onehot.npy")
        priority = np.load(path / "priority.npy")

        with open(path / "issue_index.json") as f:
            issue_index = json.load(f)

        with open(path / "feature_metadata.json") as f:
            metadata_dict = json.load(f)
            metadata = FeatureMetadata(**metadata_dict)

        # Load stats if available
        stats_path = path / "feature_stats.json"
        if stats_path.exists():
            with open(stats_path) as f:
                stats_dict = json.load(f)
                stats = FeatureStats(
                    temporal=TemporalStats(**stats_dict.get("temporal", {})),
                    metadata=MetadataStats(**stats_dict.get("metadata", {})),
                )
        else:
            stats = FeatureStats()

        logger.info(
            f"Loaded {len(issue_index):,} issues, "
            f"temporal_dim={temporal_features.shape[1]}, "
            f"issue_type_dim={issue_type_onehot.shape[1]}"
        )

        return cls(
            temporal_features=temporal_features,
            temporal_features_raw=temporal_features_raw,
            issue_type_onehot=issue_type_onehot,
            priority=priority,
            issue_index=issue_index,
            metadata=metadata,
            stats=stats,
        )

    def validate(
        self,
        text_embeddings_path: str | Path | None = None,
        code_signals_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Validate context features and alignment with other modalities.

        Args:
            text_embeddings_path: Optional path to text embeddings for alignment check.
            code_signals_path: Optional path to code signals for alignment check.

        Returns:
            Validation report dictionary.
        """
        report: dict[str, Any] = {
            "n_issues": self.n_issues,
            "temporal_shape": list(self.temporal_features.shape),
            "issue_type_shape": list(self.issue_type_onehot.shape),
            "priority_shape": list(self.priority.shape),
            "checks": [],
            "all_passed": True,
        }

        checks = report["checks"]

        # Check 1: No NaN in temporal features
        nan_count = int(np.isnan(self.temporal_features).sum())
        if nan_count == 0:
            checks.append("✅ No NaN in temporal features")
        else:
            checks.append(f"❌ {nan_count:,} NaN values in temporal features")
            report["all_passed"] = False

        # Check 2: Issue type one-hot has exactly one 1 per row
        row_sums = self.issue_type_onehot.sum(axis=1)
        valid_onehot = np.allclose(row_sums, 1.0)
        if valid_onehot:
            checks.append("✅ Issue type one-hot valid (exactly one 1 per row)")
        else:
            invalid_count = int((row_sums != 1.0).sum())
            checks.append(f"❌ {invalid_count:,} rows with invalid one-hot encoding")
            report["all_passed"] = False

        # Check 3: Priority values in [1, 5]
        min_p, max_p = int(self.priority.min()), int(self.priority.max())
        if min_p >= 1 and max_p <= 5:
            checks.append(f"✅ Priority values in [1, 5]: actual [{min_p}, {max_p}]")
        else:
            checks.append(f"❌ Priority values out of range: [{min_p}, {max_p}]")
            report["all_passed"] = False

        # Check 4: Temporal feature ranges are reasonable
        # Days since 2001-01-01 should be roughly 0 to ~6000 (2001-2017)
        raw_days = self.temporal_features_raw[:, 0]  # created_at_days
        min_days, max_days = float(np.min(raw_days)), float(np.max(raw_days))
        if 0 <= min_days <= max_days <= 7000:
            checks.append(f"✅ Temporal range reasonable: [{min_days:.0f}, {max_days:.0f}] days")
        else:
            checks.append(f"⚠️ Temporal range unusual: [{min_days:.0f}, {max_days:.0f}] days")

        # Check 5: Alignment with text embeddings
        if text_embeddings_path:
            text_emb = np.load(text_embeddings_path)
            if text_emb.shape[0] == self.n_issues:
                checks.append(f"✅ Aligned with text embeddings: {text_emb.shape[0]:,} rows")
            else:
                checks.append(
                    f"❌ Misaligned with text embeddings: "
                    f"{text_emb.shape[0]:,} vs {self.n_issues:,}"
                )
                report["all_passed"] = False

        # Check 6: Alignment with code signals
        if code_signals_path:
            code_sig = sparse.load_npz(code_signals_path)
            if code_sig.shape[0] == self.n_issues:
                checks.append(f"✅ Aligned with code signals: {code_sig.shape[0]:,} rows")
            else:
                checks.append(
                    f"❌ Misaligned with code signals: {code_sig.shape[0]:,} vs {self.n_issues:,}"
                )
                report["all_passed"] = False

        return report


# =============================================================================
# Context Feature Dataset (PyTorch)
# =============================================================================

try:
    import torch
    from torch.utils.data import Dataset

    class ContextFeatureDataset(
        Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
    ):
        """PyTorch Dataset for context features.

        Provides (temporal, issue_type_onehot, priority) tuples for each issue.
        Can be combined with MultimodalDataset for full feature fusion.

        Attributes:
            temporal: Normalized temporal features (n_issues, 3).
            issue_type: One-hot issue type features (n_issues, 27).
            priority: Ordinal priority values (n_issues,).
        """

        def __init__(
            self,
            temporal: npt.NDArray[np.float32],
            issue_type: npt.NDArray[np.float32],
            priority: npt.NDArray[np.int8],
            labels: npt.NDArray[np.int64],
            indices: npt.NDArray[np.intp] | None = None,
            split_name: str = "unknown",
        ) -> None:
            """Initialize dataset.

            Args:
                temporal: Full temporal feature array (n_total, 3).
                issue_type: Full issue type one-hot array (n_total, 27).
                priority: Full priority array (n_total,).
                labels: Full labels array (n_total,).
                indices: Indices for this split. If None, use all rows.
                split_name: Name of this split for logging.
            """
            self.split_name = split_name

            if indices is not None:
                self.temporal = temporal[indices]
                self.issue_type = issue_type[indices]
                self.priority = priority[indices]
                self.labels = labels[indices]
                self._original_indices = indices
            else:
                self.temporal = temporal
                self.issue_type = issue_type
                self.priority = priority
                self.labels = labels
                self._original_indices = np.arange(len(labels))

            # Pre-convert to tensors
            self._temporal_tensor = torch.from_numpy(self.temporal)
            self._issue_type_tensor = torch.from_numpy(self.issue_type)
            self._priority_tensor = torch.from_numpy(self.priority.astype(np.int64))
            self._labels_tensor = torch.from_numpy(self.labels.astype(np.int64))

            logger.info(
                f"Created {split_name} ContextFeatureDataset: {len(self):,} issues, "
                f"temporal_dim={self.temporal.shape[1]}, "
                f"issue_type_dim={self.issue_type.shape[1]}"
            )

        def __len__(self) -> int:
            """Return number of issues in this split."""
            return int(self.temporal.shape[0])

        def __getitem__(
            self, idx: int
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            """Get context features for a single issue.

            Returns:
                Tuple of (temporal, issue_type_onehot, priority, label).
            """
            return (
                self._temporal_tensor[idx],
                self._issue_type_tensor[idx],
                self._priority_tensor[idx],
                self._labels_tensor[idx],
            )

        @property
        def context_dim(self) -> int:
            """Return combined context feature dimension."""
            return int(self.temporal.shape[1] + self.issue_type.shape[1] + 1)

        def get_combined(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
            """Get combined context vector for a single issue.

            Returns:
                Tuple of (combined_context, label) where combined_context
                is a concatenation of temporal, issue_type, and priority.
            """
            temporal = self._temporal_tensor[idx]
            issue_type = self._issue_type_tensor[idx]
            priority = self._priority_tensor[idx].float().unsqueeze(0)
            label = self._labels_tensor[idx]

            combined = torch.cat([temporal, issue_type, priority], dim=0)
            return combined, label

        @classmethod
        def from_artifacts(
            cls,
            context_dir: str | Path,
            splits_dir: str | Path,
            labels_path: str | Path | None = None,
        ) -> tuple[ContextFeatureDataset, ContextFeatureDataset, ContextFeatureDataset]:
            """Create train/val/test datasets from saved artifacts.

            Args:
                context_dir: Directory with context feature arrays.
                splits_dir: Directory with train/val/test_idx.npy files.
                labels_path: Path to labels array. If None, look in splits_dir.

            Returns:
                Tuple of (train_dataset, val_dataset, test_dataset).
            """
            context_path = Path(context_dir)
            splits_path = Path(splits_dir)

            # Load features
            temporal = np.load(context_path / "temporal_features.npy")
            issue_type = np.load(context_path / "issue_type_onehot.npy")
            priority = np.load(context_path / "priority.npy")

            # Load split indices
            train_idx = np.load(splits_path / "train_idx.npy")
            val_idx = np.load(splits_path / "val_idx.npy")
            test_idx = np.load(splits_path / "test_idx.npy")

            # Load labels
            if labels_path is None:
                labels_path = splits_path / "labels.npy"
            labels = np.load(labels_path)

            logger.info(
                f"Loaded context features: temporal={temporal.shape}, "
                f"issue_type={issue_type.shape}, priority={priority.shape}"
            )

            train_ds = cls(temporal, issue_type, priority, labels, train_idx, "train")
            val_ds = cls(temporal, issue_type, priority, labels, val_idx, "val")
            test_ds = cls(temporal, issue_type, priority, labels, test_idx, "test")

            return train_ds, val_ds, test_ds

    HAS_TORCH = True

except ImportError:
    HAS_TORCH = False
    logger.debug("PyTorch not available, ContextFeatureDataset disabled")


# =============================================================================
# CLI Entry Point
# =============================================================================


def main() -> None:
    """CLI entry point for context feature extraction."""
    parser = argparse.ArgumentParser(
        description="Extract context features from SEOSS data",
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
        default="data/features/seoss12",
        help="Directory to save feature artifacts",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Run validation after extraction",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    # Extract features
    extractor = ContextFeatureExtractor.from_seoss(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        save_artifacts=True,
    )

    # Print summary
    print("\n" + "=" * 60)
    print("CONTEXT FEATURE EXTRACTION COMPLETE")
    print("=" * 60)
    print(f"Total issues: {extractor.n_issues:,}")
    print(f"Temporal features: {extractor.temporal_features.shape}")
    print(f"Issue type one-hot: {extractor.issue_type_onehot.shape}")
    print(f"Priority: {extractor.priority.shape}")
    print(f"Context dim (combined): {extractor.context_dim}")
    print("-" * 60)

    # Print sample issue
    sample_id = list(extractor.issue_index.keys())[0]
    sample = extractor.get_features(sample_id)
    print(f"\nSample issue ({sample_id}):")
    print(f"  Temporal (normalized): {sample['temporal']}")
    print(f"  Issue type: {sample['issue_type']}")
    print(f"  Priority: {sample['priority']}")

    # Validate if requested
    if args.validate:
        output_path = Path(args.output_dir)
        text_path = output_path / "text_embeddings.npy"
        code_path = output_path / "code_signals_bm25.npz"

        report = extractor.validate(
            text_embeddings_path=text_path if text_path.exists() else None,
            code_signals_path=code_path if code_path.exists() else None,
        )

        print("\n" + "-" * 60)
        print("VALIDATION RESULTS")
        print("-" * 60)
        for check in report["checks"]:
            print(check)

        if report["all_passed"]:
            print("\n✅ All validation checks PASSED")
        else:
            print("\n❌ Some validation checks FAILED")

    print("=" * 60)


if __name__ == "__main__":
    main()
