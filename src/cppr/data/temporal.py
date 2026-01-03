"""Temporal Streaming Dataset for Continual Learning.

CPPR-19: Naive Online Fine-Tuning Baseline
CPPR-30: Temporal Stream Framework

Provides temporal streaming functionality for continual learning experiments,
organizing issues by year for sequential training in chronological order.

Key features:
- Year-based task windowing (2001-2017)
- Strict chronological ordering
- No future data leakage guarantees
- Integration with existing multimodal feature pipeline

Usage:
    from cppr.data.temporal import (
        TemporalStreamDataset,
        get_temporal_tasks,
        create_temporal_dataloader,
    )

    # Get temporal task definitions
    tasks = get_temporal_tasks(
        processed_dir="data/processed/seoss12",
        start_year=2001,
        end_year=2017,
    )

    # Create dataloader for a specific year
    train_loader = create_temporal_dataloader(
        feature_dir="data/features/seoss12",
        year_indices=tasks[2015]["train_indices"],
        batch_size=32,
    )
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
import torch
from torch.utils.data import DataLoader, Dataset

from cppr.data.dataset import LABEL_VOCAB

logger = logging.getLogger(__name__)


# =============================================================================
# Temporal Task Definition
# =============================================================================


@dataclass
class TemporalTask:
    """Definition of a single temporal task (one time window).

    Attributes:
        year: The year this task represents.
        task_idx: Zero-based task index (0 = first year, etc.)
        train_indices: Global indices of training samples for this year.
        test_indices: Global indices of test samples for this year.
        cumulative_test_sets: Dict mapping each year ≤ this year to test indices.
        n_train: Number of training samples.
        n_test: Number of test samples.
    """

    year: int
    task_idx: int
    train_indices: npt.NDArray[np.intp]
    test_indices: npt.NDArray[np.intp]
    cumulative_test_sets: dict[int, npt.NDArray[np.intp]] = field(default_factory=dict)
    n_train: int = 0
    n_test: int = 0

    def __post_init__(self) -> None:
        """Compute derived attributes after initialization."""
        self.n_train = len(self.train_indices)
        self.n_test = len(self.test_indices)

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return {
            "year": self.year,
            "task_idx": self.task_idx,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "train_indices": self.train_indices.tolist(),
            "test_indices": self.test_indices.tolist(),
            "cumulative_test_years": list(self.cumulative_test_sets.keys()),
        }


# =============================================================================
# Temporal Task Generation
# =============================================================================


def get_temporal_tasks(
    processed_dir: str | Path,
    feature_dir: str | Path | None = None,
    start_year: int = 2001,
    end_year: int = 2017,
    test_fraction: float = 0.2,
    min_samples_per_year: int = 10,
    random_seed: int = 42,
) -> list[TemporalTask]:
    """Generate temporal task definitions from SEOSS-12 data.

    Loads issue data, organizes by year, and creates train/test splits
    for each temporal task. Test sets are cumulative: task T includes
    test samples from all years 1...T.

    Args:
        processed_dir: Directory containing project parquet files.
        feature_dir: Directory containing feature arrays. If provided,
            will use the issue ordering from the feature pipeline.
        start_year: First year to include (default: 2001).
        end_year: Last year to include (default: 2017).
        test_fraction: Fraction of each year's data to use for testing.
        min_samples_per_year: Minimum samples required to include a year.
        random_seed: Seed for reproducible train/test splits.

    Returns:
        List of TemporalTask objects in chronological order.
    """
    processed_path = Path(processed_dir)
    rng = np.random.RandomState(random_seed)

    # Load all issues with timestamps
    all_issues = []
    for parquet_file in sorted(processed_path.glob("*.parquet")):
        df = pd.read_parquet(parquet_file)
        all_issues.append(df)

    if not all_issues:
        raise FileNotFoundError(f"No parquet files found in {processed_dir}")

    combined = pd.concat(all_issues, ignore_index=True)
    combined["created_at"] = pd.to_datetime(combined["created_at"])

    # Handle missing timestamps by dropping those rows
    missing_dates = combined["created_at"].isna()
    if missing_dates.any():
        n_missing = missing_dates.sum()
        logger.warning(f"Dropping {n_missing:,} issues with missing created_at timestamps")
        combined = combined[~missing_dates].copy()

    combined["year"] = combined["created_at"].dt.year.astype(int)

    # Get the feature ordering if available
    if feature_dir is not None:
        feature_path = Path(feature_dir)
        issue_index_path = feature_path / "issue_index.json"

        if issue_index_path.exists():
            with open(issue_index_path) as f:
                issue_index = json.load(f)

            # Create mapping from issue_key to global index
            issue_to_idx = dict(issue_index.items())

            # Add global index to combined dataframe
            combined["global_idx"] = combined["issue_key"].map(issue_to_idx)

            # Filter to only issues in the feature set
            combined = combined[combined["global_idx"].notna()].copy()
            combined["global_idx"] = combined["global_idx"].astype(int)
            logger.info(f"Matched {len(combined):,} issues to feature indices")
        else:
            # Fall back to positional indexing
            combined = combined.reset_index(drop=True)
            combined["global_idx"] = combined.index
            logger.warning(f"Issue index not found at {issue_index_path}, using positional indices")
    else:
        combined = combined.reset_index(drop=True)
        combined["global_idx"] = combined.index

    # Generate tasks for each year
    tasks: list[TemporalTask] = []
    cumulative_test: dict[int, npt.NDArray[np.intp]] = {}

    valid_years = [
        y
        for y in range(start_year, end_year + 1)
        if len(combined[combined["year"] == y]) >= min_samples_per_year
    ]

    logger.info(f"Creating temporal tasks for years: {valid_years}")

    for task_idx, year in enumerate(valid_years):
        year_mask = combined["year"] == year
        year_indices = combined.loc[year_mask, "global_idx"].values.astype(np.intp)

        # Shuffle and split into train/test
        shuffled = rng.permutation(year_indices)
        n_test = max(1, int(len(shuffled) * test_fraction))

        test_indices = shuffled[:n_test]
        train_indices = shuffled[n_test:]

        # Update cumulative test sets
        cumulative_test[year] = test_indices

        task = TemporalTask(
            year=year,
            task_idx=task_idx,
            train_indices=train_indices,
            test_indices=test_indices,
            cumulative_test_sets={y: idx.copy() for y, idx in cumulative_test.items()},
        )

        tasks.append(task)

        logger.info(
            f"Year {year}: train={len(train_indices):,}, "
            f"test={len(test_indices):,}, "
            f"cumulative_test_years={len(cumulative_test)}"
        )

    # Validate no overlap between train and test within each task
    for task in tasks:
        train_set = set(task.train_indices)
        for test_year, test_idx in task.cumulative_test_sets.items():
            overlap = train_set.intersection(set(test_idx))
            if overlap:
                raise ValueError(
                    f"Data leakage detected: {len(overlap)} indices overlap "
                    f"between train (year {task.year}) and test (year {test_year})"
                )

    logger.info(f"Created {len(tasks)} temporal tasks, no leakage detected")

    return tasks


def save_temporal_tasks(
    tasks: list[TemporalTask],
    output_path: str | Path,
) -> None:
    """Save temporal task definitions to JSON.

    Args:
        tasks: List of temporal tasks.
        output_path: Path to save JSON file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "n_tasks": len(tasks),
        "years": [t.year for t in tasks],
        "total_train": sum(t.n_train for t in tasks),
        "total_test": sum(t.n_test for t in tasks),
        "tasks": [t.to_dict() for t in tasks],
    }

    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)

    logger.info(f"Saved temporal tasks to {output_path}")


def load_temporal_tasks(input_path: str | Path) -> list[TemporalTask]:
    """Load temporal task definitions from JSON.

    Args:
        input_path: Path to JSON file.

    Returns:
        List of TemporalTask objects.
    """
    with open(input_path) as f:
        data = json.load(f)

    tasks = []
    # Build cumulative test sets incrementally
    cumulative_test: dict[int, npt.NDArray[np.intp]] = {}

    for task_data in data["tasks"]:
        year = task_data["year"]
        test_indices = np.array(task_data["test_indices"], dtype=np.intp)
        cumulative_test[year] = test_indices

        task = TemporalTask(
            year=year,
            task_idx=task_data["task_idx"],
            train_indices=np.array(task_data["train_indices"], dtype=np.intp),
            test_indices=test_indices,
            cumulative_test_sets={y: idx.copy() for y, idx in cumulative_test.items()},
        )
        tasks.append(task)

    logger.info(f"Loaded {len(tasks)} temporal tasks from {input_path}")
    return tasks


# =============================================================================
# Temporal Stream Dataset
# =============================================================================


class TemporalStreamDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset for a subset of issues defined by indices.

    Wraps the multimodal feature arrays and provides text embeddings
    for a specific set of indices (e.g., one year's training data).

    Attributes:
        indices: Global indices of issues in this dataset.
        text_embeddings: Full text embedding array.
        labels: Full labels array.
        split_name: Name for logging.
    """

    def __init__(
        self,
        text_embeddings: npt.NDArray[np.float32],
        labels: npt.NDArray[np.int64],
        indices: npt.NDArray[np.intp],
        split_name: str = "unknown",
    ) -> None:
        """Initialize temporal stream dataset.

        Args:
            text_embeddings: Full text embeddings (N, 384).
            labels: Full labels array (N,).
            indices: Indices of samples to include in this dataset.
            split_name: Name for logging.
        """
        self.split_name = split_name
        self.indices = indices

        # Slice to this dataset's indices
        self.text_embeddings = text_embeddings[indices]
        self.labels = labels[indices]

        # Pre-convert to tensors
        self._text_tensor = torch.from_numpy(self.text_embeddings)
        self._labels_tensor = torch.from_numpy(self.labels.astype(np.int64))

        logger.debug(f"Created {split_name} TemporalStreamDataset: {len(self):,} samples")

    def __len__(self) -> int:
        """Return number of samples."""
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Get text embedding and label for a sample.

        Args:
            idx: Index within this dataset (0 to len-1).

        Returns:
            Dictionary with 'text' and 'label' tensors.
        """
        return {
            "text": self._text_tensor[idx],
            "label": self._labels_tensor[idx],
        }

    @property
    def num_classes(self) -> int:
        """Return number of unique classes."""
        return len(LABEL_VOCAB)

    def get_label_distribution(self) -> dict[str, int]:
        """Return count of samples per class."""
        from cppr.data.dataset import LABEL_VOCAB_INV

        unique, counts = np.unique(self.labels, return_counts=True)
        return {
            LABEL_VOCAB_INV.get(int(u), f"class_{u}"): int(c)
            for u, c in zip(unique, counts, strict=True)
        }


def collate_temporal(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate function for temporal stream batches.

    Args:
        batch: List of sample dictionaries.

    Returns:
        Batched dictionary with stacked tensors.
    """
    return {
        "text": torch.stack([b["text"] for b in batch]),
        "label": torch.stack([b["label"] for b in batch]),
    }


# =============================================================================
# DataLoader Factory
# =============================================================================


def create_temporal_dataloader(
    feature_dir: str | Path,
    indices: npt.NDArray[np.intp],
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
    split_name: str = "temporal",
    text_embeddings: npt.NDArray[np.float32] | None = None,
    labels: npt.NDArray[np.int64] | None = None,
) -> DataLoader[dict[str, Any]]:
    """Create a DataLoader for a temporal subset of issues.

    Args:
        feature_dir: Directory containing feature arrays.
        indices: Global indices of samples to include.
        batch_size: Batch size.
        shuffle: Whether to shuffle data.
        num_workers: Number of data loading workers.
        split_name: Name for logging.
        text_embeddings: Pre-loaded text embeddings (optional, for efficiency).
        labels: Pre-loaded labels (optional, for efficiency).

    Returns:
        DataLoader for the specified temporal subset.
    """
    feature_path = Path(feature_dir)

    # Load features if not provided
    if text_embeddings is None:
        text_embeddings = np.load(feature_path / "text_embeddings.npy")
    if labels is None:
        # Labels are in splits directory (try multiple locations)
        splits_dir = feature_path.parent.parent / "splits" / "seoss12"
        if (splits_dir / "labels.npy").exists():
            labels = np.load(splits_dir / "labels.npy")
        elif (feature_path / "labels.npy").exists():
            labels = np.load(feature_path / "labels.npy")
        else:
            raise FileNotFoundError(f"Labels not found in {splits_dir} or {feature_path}")

    # Create dataset
    dataset = TemporalStreamDataset(
        text_embeddings=text_embeddings,
        labels=labels,
        indices=indices,
        split_name=split_name,
    )

    # Create dataloader
    loader: DataLoader[dict[str, Any]] = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_temporal,
        pin_memory=True,
    )

    return loader


def create_temporal_dataloaders_for_task(
    feature_dir: str | Path,
    task: TemporalTask,
    batch_size: int = 32,
    num_workers: int = 0,
    text_embeddings: npt.NDArray[np.float32] | None = None,
    labels: npt.NDArray[np.int64] | None = None,
) -> tuple[DataLoader[dict[str, Any]], dict[int, DataLoader[dict[str, Any]]]]:
    """Create train loader and evaluation loaders for a temporal task.

    Args:
        feature_dir: Directory containing feature arrays.
        task: Temporal task definition.
        batch_size: Batch size.
        num_workers: Number of data loading workers.
        text_embeddings: Pre-loaded text embeddings (optional).
        labels: Pre-loaded labels (optional).

    Returns:
        Tuple of (train_loader, test_loaders) where test_loaders is a dict
        mapping year to DataLoader for cumulative evaluation.
    """
    feature_path = Path(feature_dir)

    # Load features if not provided
    if text_embeddings is None:
        text_embeddings = np.load(feature_path / "text_embeddings.npy")
    if labels is None:
        # Try multiple locations for labels
        splits_dir = feature_path.parent.parent / "splits" / "seoss12"
        if (splits_dir / "labels.npy").exists():
            labels = np.load(splits_dir / "labels.npy")
        elif (feature_path / "labels.npy").exists():
            labels = np.load(feature_path / "labels.npy")
        else:
            raise FileNotFoundError(f"Labels not found in {splits_dir} or {feature_path}")

    # Create training dataloader
    train_loader = create_temporal_dataloader(
        feature_dir=feature_dir,
        indices=task.train_indices,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        split_name=f"train_year{task.year}",
        text_embeddings=text_embeddings,
        labels=labels,
    )

    # Create test dataloaders for each cumulative year
    test_loaders: dict[int, DataLoader[dict[str, Any]]] = {}
    for test_year, test_indices in task.cumulative_test_sets.items():
        test_loaders[test_year] = create_temporal_dataloader(
            feature_dir=feature_dir,
            indices=test_indices,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            split_name=f"test_year{test_year}",
            text_embeddings=text_embeddings,
            labels=labels,
        )

    return train_loader, test_loaders


# =============================================================================
# Leakage Validation
# =============================================================================


def validate_no_temporal_leakage(tasks: list[TemporalTask]) -> bool:
    """Validate that no temporal data leakage exists in task definitions.

    Checks:
    1. No overlap between train and any test set within a task.
    2. No overlap between train in year T and test for years > T.
    3. Test sets are strictly in the past or present (no future data).

    Args:
        tasks: List of temporal tasks.

    Returns:
        True if all validation checks pass.

    Raises:
        ValueError: If leakage is detected.
    """
    all_passed = True

    for task in tasks:
        train_set = set(task.train_indices)

        # Check 1: No overlap with any test set
        for test_year, test_idx in task.cumulative_test_sets.items():
            overlap = train_set.intersection(set(test_idx))
            if overlap:
                raise ValueError(
                    f"Leakage: {len(overlap)} train indices (year {task.year}) "
                    f"overlap with test (year {test_year})"
                )

        # Check 2: Test years should be <= train year
        for test_year in task.cumulative_test_sets:
            if test_year > task.year:
                raise ValueError(
                    f"Leakage: Task for year {task.year} includes "
                    f"future test data from year {test_year}"
                )

    logger.info("Temporal leakage validation passed")
    return all_passed


# =============================================================================
# CLI Entry Point
# =============================================================================


def main() -> None:
    """CLI entry point for temporal task generation."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate temporal task definitions for continual learning"
    )
    parser.add_argument(
        "--processed-dir",
        type=str,
        default="data/processed/seoss12",
        help="Directory with project parquet files",
    )
    parser.add_argument(
        "--feature-dir",
        type=str,
        default="data/features/seoss12",
        help="Directory with feature arrays",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/features/seoss12/temporal_tasks.json",
        help="Output path for task definitions",
    )
    parser.add_argument(
        "--start-year",
        type=int,
        default=2001,
        help="First year to include",
    )
    parser.add_argument(
        "--end-year",
        type=int,
        default=2017,
        help="Last year to include",
    )
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.2,
        help="Fraction of each year for testing",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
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

    # Generate tasks
    tasks = get_temporal_tasks(
        processed_dir=args.processed_dir,
        feature_dir=args.feature_dir,
        start_year=args.start_year,
        end_year=args.end_year,
        test_fraction=args.test_fraction,
        random_seed=args.seed,
    )

    # Validate
    validate_no_temporal_leakage(tasks)

    # Save
    save_temporal_tasks(tasks, args.output)

    # Print summary
    print("\n" + "=" * 60)
    print("TEMPORAL TASK SUMMARY")
    print("=" * 60)
    print(f"Total tasks: {len(tasks)}")
    print(f"Year range: {tasks[0].year} - {tasks[-1].year}")
    print(f"Total train samples: {sum(t.n_train for t in tasks):,}")
    print(f"Total test samples: {sum(t.n_test for t in tasks):,}")
    print("-" * 60)
    print("Per-year breakdown:")
    for task in tasks:
        print(f"  {task.year}: train={task.n_train:,}, test={task.n_test:,}")
    print("=" * 60)


if __name__ == "__main__":
    main()
