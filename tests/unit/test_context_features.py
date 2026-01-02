"""Unit tests for context feature extraction.

CPPR-15: Build Issue-to-Context Feature Extractor

Tests for temporal and metadata feature extraction, encoding,
normalization, and PyTorch dataset integration.

Usage:
    uv run pytest tests/unit/test_context_features.py -v
"""

from __future__ import annotations

import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from cppr.features.context_features import (
    DEFAULT_PRIORITY,
    GLOBAL_ORIGIN,
    ISSUE_TYPE_VOCAB,
    PRIORITY_MAPPING,
    ContextFeatureDataset,
    ContextFeatureExtractor,
    compute_days_since_origin,
    compute_project_age_days,
    encode_issue_type_onehot,
    encode_priority_ordinal,
    impute_temporal_features,
    normalize_features,
)

# =============================================================================
# Test Fixtures
# =============================================================================


@pytest.fixture
def sample_timestamps() -> pd.Series:
    """Create sample timestamps for testing."""
    return pd.Series(
        [
            pd.Timestamp("2010-01-01", tz="UTC"),
            pd.Timestamp("2015-06-15", tz="UTC"),
            pd.NaT,  # Missing value
            pd.Timestamp("2012-03-20", tz="UTC"),
        ]
    )


@pytest.fixture
def sample_issue_types() -> pd.Series:
    """Create sample issue types."""
    return pd.Series(["Bug", "Improvement", "Task", "Bug", "New Feature"])


@pytest.fixture
def sample_priorities() -> pd.Series:
    """Create sample priorities with various cases."""
    return pd.Series(["Major", "Minor", "Critical", None, "Blocker", "Unknown"])


@pytest.fixture
def sample_projects() -> pd.Series:
    """Create sample project assignments."""
    return pd.Series(["proj_a", "proj_a", "proj_b", "proj_b"])


@pytest.fixture
def sample_context_arrays() -> dict[str, np.ndarray]:
    """Create sample context feature arrays."""
    n_issues = 100
    return {
        "temporal": np.random.randn(n_issues, 3).astype(np.float32),
        "issue_type": np.eye(27)[np.random.randint(0, 27, n_issues)].astype(np.float32),
        "priority": np.random.randint(1, 6, n_issues).astype(np.int8),
        "labels": np.random.randint(0, 12, n_issues).astype(np.int64),
    }


@pytest.fixture
def sample_indices() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create sample train/val/test indices."""
    indices = np.arange(100)
    np.random.shuffle(indices)
    return indices[:60], indices[60:80], indices[80:]


@pytest.fixture
def temp_artifacts(
    sample_context_arrays: dict[str, np.ndarray],
    sample_indices: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> str:
    """Create temporary artifact directory with context feature files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmppath = Path(tmpdir)

        # Save context features
        np.save(tmppath / "temporal_features.npy", sample_context_arrays["temporal"])
        np.save(tmppath / "temporal_features_raw.npy", sample_context_arrays["temporal"])
        np.save(tmppath / "issue_type_onehot.npy", sample_context_arrays["issue_type"])
        np.save(tmppath / "priority.npy", sample_context_arrays["priority"])
        np.save(tmppath / "labels.npy", sample_context_arrays["labels"])

        # Save indices
        train_idx, val_idx, test_idx = sample_indices
        np.save(tmppath / "train_idx.npy", train_idx)
        np.save(tmppath / "val_idx.npy", val_idx)
        np.save(tmppath / "test_idx.npy", test_idx)

        # Save issue index
        import json

        issue_index = {f"ISSUE-{i}": i for i in range(100)}
        with open(tmppath / "issue_index.json", "w") as f:
            json.dump(issue_index, f)

        # Save metadata
        metadata = {
            "issue_type_vocab": ISSUE_TYPE_VOCAB,
            "priority_mapping": PRIORITY_MAPPING,
            "temporal_normalization": {
                "created_at_days": {"mean": 3000.0, "std": 1500.0},
                "project_age_days": {"mean": 1000.0, "std": 800.0},
                "time_since_project_start_days": {"mean": 1000.0, "std": 800.0},
            },
            "project_start_dates": {},
            "global_origin": str(GLOBAL_ORIGIN),
            "total_issues": 100,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with open(tmppath / "feature_metadata.json", "w") as f:
            json.dump(metadata, f)

        # Save stats
        stats = {
            "temporal": {},
            "metadata": {},
        }
        with open(tmppath / "feature_stats.json", "w") as f:
            json.dump(stats, f)

        yield tmpdir


# =============================================================================
# Test: Temporal Feature Extraction
# =============================================================================


class TestTemporalFeatures:
    """Tests for temporal feature extraction."""

    def test_compute_days_since_origin(self, sample_timestamps: pd.Series) -> None:
        """Test days computation from timestamps."""
        days = compute_days_since_origin(sample_timestamps)

        # Check shape
        assert days.shape == (4,)

        # First date: 2010-01-01, ~3287 days since 2001-01-01
        assert 3200 < days[0] < 3400

        # Second date: 2015-06-15, ~5278 days since 2001-01-01
        assert 5200 < days[1] < 5400

        # Missing value should be NaN
        assert np.isnan(days[2])

    def test_compute_project_age_days(self) -> None:
        """Test project age computation."""
        df = pd.DataFrame(
            {
                "created_at": [
                    pd.Timestamp("2010-01-01", tz="UTC"),
                    pd.Timestamp("2010-06-01", tz="UTC"),
                    pd.Timestamp("2012-01-01", tz="UTC"),
                ],
                "project": ["proj_a", "proj_a", "proj_b"],
            }
        )

        project_start_dates = {
            "proj_a": pd.Timestamp("2010-01-01", tz="UTC"),
            "proj_b": pd.Timestamp("2012-01-01", tz="UTC"),
        }

        age_days = compute_project_age_days(df, project_start_dates)

        # First issue is project start, age = 0
        assert age_days[0] == pytest.approx(0.0, abs=0.1)

        # Second issue is ~151 days after proj_a start
        assert 150 < age_days[1] < 155

        # Third issue is proj_b start, age = 0
        assert age_days[2] == pytest.approx(0.0, abs=0.1)

    def test_impute_temporal_features(self, sample_projects: pd.Series) -> None:
        """Test imputation of missing temporal values."""
        # Create days array with one missing value
        days = np.array([100.0, 200.0, np.nan, 150.0])

        imputed, counts = impute_temporal_features(days, sample_projects)

        # No NaN after imputation
        assert not np.isnan(imputed).any()

        # Imputed value should be median of proj_b (only 150.0 is valid)
        assert imputed[2] == pytest.approx(150.0, abs=0.1)

        # Count should show 1 imputed for proj_b
        assert counts.get("proj_b", 0) == 1

    def test_normalize_features(self) -> None:
        """Test z-score normalization."""
        features = np.array([10.0, 20.0, 30.0, 40.0, 50.0])

        normalized, mean, std = normalize_features(features)

        # Check mean and std
        assert mean == pytest.approx(30.0, abs=0.1)
        assert std == pytest.approx(14.14, abs=0.2)

        # Normalized values should have mean ~0, std ~1
        assert np.mean(normalized) == pytest.approx(0.0, abs=0.01)
        assert np.std(normalized) == pytest.approx(1.0, abs=0.01)


# =============================================================================
# Test: Metadata Feature Encoding
# =============================================================================


class TestMetadataEncoding:
    """Tests for metadata feature encoding."""

    def test_encode_issue_type_onehot(self, sample_issue_types: pd.Series) -> None:
        """Test one-hot encoding of issue types."""
        onehot = encode_issue_type_onehot(sample_issue_types)

        # Check shape
        assert onehot.shape == (5, 27)

        # Each row should have exactly one 1
        assert np.allclose(onehot.sum(axis=1), 1.0)

        # Check specific encodings
        bug_idx = ISSUE_TYPE_VOCAB["Bug"]
        improvement_idx = ISSUE_TYPE_VOCAB["Improvement"]

        assert onehot[0, bug_idx] == 1.0  # First is Bug
        assert onehot[1, improvement_idx] == 1.0  # Second is Improvement

    def test_encode_issue_type_unknown_type(self) -> None:
        """Test handling of unknown issue types."""
        types = pd.Series(["Bug", "UnknownType", "Task"])

        onehot = encode_issue_type_onehot(types)

        # Unknown type should have all zeros
        assert onehot[1].sum() == 0.0

    def test_encode_priority_ordinal(self, sample_priorities: pd.Series) -> None:
        """Test ordinal encoding of priorities."""
        encoded, unmapped = encode_priority_ordinal(sample_priorities)

        # Check shape
        assert encoded.shape == (6,)

        # Check values
        assert encoded[0] == 3  # Major
        assert encoded[1] == 2  # Minor
        assert encoded[2] == 4  # Critical
        assert encoded[3] == DEFAULT_PRIORITY  # None -> default
        assert encoded[4] == 5  # Blocker

        # Unknown should use default and be logged
        assert encoded[5] == DEFAULT_PRIORITY
        assert "Unknown" in unmapped

    def test_priority_values_in_range(self) -> None:
        """Test that all mapped priorities are in [1, 5]."""
        for priority, value in PRIORITY_MAPPING.items():
            assert 1 <= value <= 5, f"{priority} mapped to {value}"


# =============================================================================
# Test: Context Feature Extractor
# =============================================================================


class TestContextFeatureExtractor:
    """Tests for ContextFeatureExtractor class."""

    def test_from_artifacts(self, temp_artifacts: str) -> None:
        """Test loading extractor from artifacts."""
        extractor = ContextFeatureExtractor.from_artifacts(temp_artifacts)

        assert extractor.n_issues == 100
        assert extractor.temporal_dim == 3
        assert extractor.issue_type_dim == 27
        assert extractor.context_dim == 31  # 3 + 27 + 1

    def test_get_features_single_issue(self, temp_artifacts: str) -> None:
        """Test get_features for a single issue."""
        extractor = ContextFeatureExtractor.from_artifacts(temp_artifacts)

        features = extractor.get_features("ISSUE-0")

        assert features["issue_id"] == "ISSUE-0"
        assert features["index"] == 0
        assert len(features["temporal"]) == 3
        assert len(features["issue_type_onehot"]) == 27
        assert 1 <= features["priority"] <= 5

    def test_get_features_invalid_issue(self, temp_artifacts: str) -> None:
        """Test get_features raises error for invalid issue."""
        extractor = ContextFeatureExtractor.from_artifacts(temp_artifacts)

        with pytest.raises(KeyError, match="Issue not found"):
            extractor.get_features("INVALID-ID")

    def test_get_batch(self, temp_artifacts: str) -> None:
        """Test get_batch for multiple issues."""
        extractor = ContextFeatureExtractor.from_artifacts(temp_artifacts)

        batch = extractor.get_batch(["ISSUE-0", "ISSUE-5", "ISSUE-10"])

        assert len(batch["indices"]) == 3
        assert batch["temporal"].shape == (3, 3)
        assert batch["issue_type_onehot"].shape == (3, 27)
        assert batch["priority"].shape == (3,)

    def test_validate(self, temp_artifacts: str) -> None:
        """Test validation method."""
        extractor = ContextFeatureExtractor.from_artifacts(temp_artifacts)

        report = extractor.validate()

        assert report["n_issues"] == 100
        assert "checks" in report
        assert isinstance(report["all_passed"], bool)


# =============================================================================
# Test: Context Feature Dataset
# =============================================================================


class TestContextFeatureDataset:
    """Tests for ContextFeatureDataset PyTorch integration."""

    def test_init_without_indices(self, sample_context_arrays: dict[str, np.ndarray]) -> None:
        """Test initialization without split indices."""
        ds = ContextFeatureDataset(
            temporal=sample_context_arrays["temporal"],
            issue_type=sample_context_arrays["issue_type"],
            priority=sample_context_arrays["priority"],
            labels=sample_context_arrays["labels"],
            split_name="full",
        )

        assert len(ds) == 100
        assert ds.context_dim == 31  # 3 + 27 + 1

    def test_init_with_indices(
        self,
        sample_context_arrays: dict[str, np.ndarray],
        sample_indices: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        """Test initialization with split indices."""
        train_idx, _, _ = sample_indices

        ds = ContextFeatureDataset(
            temporal=sample_context_arrays["temporal"],
            issue_type=sample_context_arrays["issue_type"],
            priority=sample_context_arrays["priority"],
            labels=sample_context_arrays["labels"],
            indices=train_idx,
            split_name="train",
        )

        assert len(ds) == len(train_idx)

    def test_getitem(self, sample_context_arrays: dict[str, np.ndarray]) -> None:
        """Test __getitem__ returns correct tensors."""
        ds = ContextFeatureDataset(
            temporal=sample_context_arrays["temporal"],
            issue_type=sample_context_arrays["issue_type"],
            priority=sample_context_arrays["priority"],
            labels=sample_context_arrays["labels"],
        )

        temporal, issue_type, priority, label = ds[0]

        assert isinstance(temporal, torch.Tensor)
        assert isinstance(issue_type, torch.Tensor)
        assert isinstance(priority, torch.Tensor)
        assert isinstance(label, torch.Tensor)

        assert temporal.shape == (3,)
        assert issue_type.shape == (27,)
        assert priority.shape == ()
        assert label.shape == ()

    def test_get_combined(self, sample_context_arrays: dict[str, np.ndarray]) -> None:
        """Test get_combined returns concatenated context vector."""
        ds = ContextFeatureDataset(
            temporal=sample_context_arrays["temporal"],
            issue_type=sample_context_arrays["issue_type"],
            priority=sample_context_arrays["priority"],
            labels=sample_context_arrays["labels"],
        )

        combined, label = ds.get_combined(0)

        assert combined.shape == (31,)  # 3 + 27 + 1
        assert isinstance(label, torch.Tensor)

    def test_from_artifacts(self, temp_artifacts: str) -> None:
        """Test loading datasets from saved artifacts."""
        train_ds, val_ds, test_ds = ContextFeatureDataset.from_artifacts(
            context_dir=temp_artifacts,
            splits_dir=temp_artifacts,
        )

        assert len(train_ds) == 60
        assert len(val_ds) == 20
        assert len(test_ds) == 20
        assert train_ds.split_name == "train"


# =============================================================================
# Test: Data Quality Checks
# =============================================================================


class TestDataQuality:
    """Tests for data quality validation."""

    def test_issue_type_vocab_complete(self) -> None:
        """Test that issue type vocabulary covers expected types."""
        expected_types = [
            "Bug",
            "Improvement",
            "Sub-task",
            "New Feature",
            "Task",
            "Feature Request",
            "Enhancement",
            "Test",
            "Wish",
            "Documentation",
        ]

        for issue_type in expected_types:
            assert issue_type in ISSUE_TYPE_VOCAB

    def test_priority_mapping_complete(self) -> None:
        """Test that priority mapping covers expected priorities."""
        expected_priorities = [
            "Blocker",
            "Critical",
            "Major",
            "Minor",
            "Trivial",
            "Highest",
            "High",
            "Medium",
            "Low",
            "Lowest",
        ]

        for priority in expected_priorities:
            assert priority in PRIORITY_MAPPING

    def test_onehot_exactly_one_active(self) -> None:
        """Test that one-hot encoding always has exactly one active bit."""
        # All known types
        types = pd.Series(list(ISSUE_TYPE_VOCAB.keys()))
        onehot = encode_issue_type_onehot(types)

        row_sums = onehot.sum(axis=1)
        assert np.allclose(row_sums, 1.0)

    def test_temporal_no_nan_after_imputation(self) -> None:
        """Test that imputation removes all NaN values."""
        days = np.array([100.0, np.nan, 200.0, np.nan, 300.0])
        projects = pd.Series(["a", "a", "b", "b", "b"])

        imputed, _ = impute_temporal_features(days, projects)

        assert not np.isnan(imputed).any()


# =============================================================================
# Test: Integration
# =============================================================================


class TestIntegration:
    """Integration tests for context features."""

    def test_dataloader_iteration(self, temp_artifacts: str) -> None:
        """Test that context dataset works with DataLoader."""
        from torch.utils.data import DataLoader

        train_ds, _, _ = ContextFeatureDataset.from_artifacts(
            context_dir=temp_artifacts,
            splits_dir=temp_artifacts,
        )

        loader = DataLoader(train_ds, batch_size=16, shuffle=True)

        temporal, issue_type, priority, labels = next(iter(loader))

        assert temporal.shape == (16, 3)
        assert issue_type.shape == (16, 27)
        assert priority.shape == (16,)
        assert labels.shape == (16,)

    def test_no_nan_in_batch(self, temp_artifacts: str) -> None:
        """Test that batches have no NaN values."""
        from torch.utils.data import DataLoader

        train_ds, _, _ = ContextFeatureDataset.from_artifacts(
            context_dir=temp_artifacts,
            splits_dir=temp_artifacts,
        )

        loader = DataLoader(train_ds, batch_size=32)

        for temporal, issue_type, priority, _labels in loader:
            assert not torch.isnan(temporal).any()
            assert not torch.isnan(issue_type).any()
            assert not torch.isnan(priority.float()).any()
            break


# =============================================================================
# Test: Edge Cases
# =============================================================================


class TestEdgeCases:
    """Tests for edge cases."""

    def test_all_missing_timestamps_project(self) -> None:
        """Test handling of project with all missing timestamps."""
        days = np.array([np.nan, np.nan, 100.0, 200.0])
        projects = pd.Series(["proj_a", "proj_a", "proj_b", "proj_b"])

        imputed, counts = impute_temporal_features(days, projects)

        # proj_a has no valid values, should use global median (150.0)
        assert imputed[0] == pytest.approx(150.0, abs=0.1)
        assert imputed[1] == pytest.approx(150.0, abs=0.1)

    def test_zero_std_normalization(self) -> None:
        """Test normalization when all values are the same."""
        features = np.array([5.0, 5.0, 5.0, 5.0])

        normalized, mean, std = normalize_features(features)

        # Should not produce NaN or Inf
        assert not np.isnan(normalized).any()
        assert not np.isinf(normalized).any()
        assert mean == 5.0
        assert std == 1.0  # Fallback to avoid division by zero

    def test_empty_priority(self) -> None:
        """Test handling of empty string priority."""
        priorities = pd.Series(["Major", "", "Minor"])

        encoded, unmapped = encode_priority_ordinal(priorities)

        # Empty string is not in mapping, uses default
        assert encoded[1] == DEFAULT_PRIORITY
