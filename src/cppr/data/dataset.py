"""PyTorch Dataset for SEOSS-12 issues.

CPPR-12: Prepare Feature Tensors & Batching

Provides a minimal PyTorch Dataset interface that loads precomputed BM25 features
and temporal splits, mapping issues to integer project labels.

Usage:
    from cppr.data.dataset import SEOSSDataset, create_dataloaders

    # Create datasets for each split
    train_ds, val_ds, test_ds = SEOSSDataset.from_artifacts(
        bm25_path="data/features/seoss12/code_signals_bm25.npz",
        splits_dir="data/splits/seoss12",
        labels_path="data/features/seoss12/labels.npy",
    )

    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        train_ds, val_ds, test_ds, batch_size=32
    )
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from scipy import sparse
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)


# =============================================================================
# Label Vocabulary
# =============================================================================

# Project name -> integer label mapping (alphabetical order)
LABEL_VOCAB: dict[str, int] = {
    "derby": 0,
    "flink": 1,
    "hbase": 2,
    "hive": 3,
    "infinispan": 4,
    "izpack": 5,
    "jbehave": 6,
    "log4j2": 7,
    "lucene": 8,
    "spark": 9,
    "teiid": 10,
    "weld": 11,
}

# Reverse mapping: integer label -> project name
LABEL_VOCAB_INV: dict[int, str] = {v: k for k, v in LABEL_VOCAB.items()}


def save_label_vocab(path: str | Path) -> None:
    """Save label vocabulary to JSON file."""
    with open(path, "w") as f:
        json.dump(LABEL_VOCAB, f, indent=2)
    logger.info(f"Saved label vocabulary to {path}")


def load_label_vocab(path: str | Path) -> dict[str, int]:
    """Load label vocabulary from JSON file."""
    with open(path) as f:
        vocab: dict[str, int] = json.load(f)
    return vocab


# =============================================================================
# SEOSSDataset
# =============================================================================


class SEOSSDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """PyTorch Dataset for SEOSS-12 issues with BM25 features.

    Wraps a sparse BM25 matrix and integer project labels, providing
    (bm25_vector, label) tuples for model training.

    Attributes:
        bm25_matrix: Sparse CSR matrix of BM25 features (n_issues, vocab_size).
        labels: Integer project labels (n_issues,).
        indices: Issue indices for this split (subset of full dataset).
        vocab_size: Number of unique file paths in vocabulary.
        split_name: Name of this split (train/val/test).
    """

    def __init__(
        self,
        bm25_matrix: sparse.csr_matrix,
        labels: npt.NDArray[np.int64],
        indices: npt.NDArray[np.intp] | None = None,
        split_name: str = "unknown",
    ) -> None:
        """Initialize dataset.

        Args:
            bm25_matrix: Full sparse BM25 matrix (n_total, vocab_size).
            labels: Full labels array (n_total,).
            indices: Indices for this split. If None, use all rows.
            split_name: Name of this split for logging.
        """
        self.split_name = split_name

        if indices is not None:
            # Slice to this split's indices
            self.bm25_matrix = bm25_matrix[indices].tocsr()
            self.labels = labels[indices]
            self._original_indices = indices
        else:
            self.bm25_matrix = bm25_matrix.tocsr()
            self.labels = labels
            self._original_indices = np.arange(len(labels))

        self.vocab_size = self.bm25_matrix.shape[1]
        self._labels_tensor = torch.from_numpy(self.labels.astype(np.int64))

        logger.info(
            f"Created {split_name} dataset: {len(self):,} issues, vocab_size={self.vocab_size:,}"
        )

    def __len__(self) -> int:
        """Return number of issues in this split."""
        return int(self.bm25_matrix.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Get (bm25_vector, label) for a single issue.

        Args:
            idx: Index within this split (0 to len-1).

        Returns:
            Tuple of:
                - bm25_vector: Sparse or dense float32 tensor (vocab_size,)
                - label: int64 scalar tensor
        """
        # Get BM25 row as sparse vector
        bm25_row = self.bm25_matrix.getrow(idx)

        # Convert to torch sparse tensor
        coo = bm25_row.tocoo()
        # Use numpy array directly to avoid slow list conversion warning
        col_indices = np.asarray(coo.col, dtype=np.int64)
        indices = torch.from_numpy(col_indices).unsqueeze(0)  # Shape: (1, nnz)
        values = torch.from_numpy(np.asarray(coo.data, dtype=np.float32))
        bm25_sparse = torch.sparse_coo_tensor(indices, values, size=(self.vocab_size,)).coalesce()

        label = self._labels_tensor[idx]

        return bm25_sparse, label

    def get_dense(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Get (bm25_vector, label) as dense tensors.

        Useful for debugging or when dense format is preferred.
        """
        bm25_row = self.bm25_matrix.getrow(idx).toarray().flatten()
        bm25_dense = torch.from_numpy(bm25_row.astype(np.float32))
        label = self._labels_tensor[idx]
        return bm25_dense, label

    @property
    def num_classes(self) -> int:
        """Return number of unique classes (projects)."""
        return len(LABEL_VOCAB)

    @property
    def label_distribution(self) -> dict[str, int]:
        """Return count of issues per project label."""
        unique, counts = np.unique(self.labels, return_counts=True)
        return {LABEL_VOCAB_INV[int(u)]: int(c) for u, c in zip(unique, counts, strict=True)}

    def get_stats(self) -> dict[str, Any]:
        """Return dataset statistics."""
        nnz_per_row = np.asarray(self.bm25_matrix.getnnz(axis=1))
        return {
            "split_name": self.split_name,
            "size": len(self),
            "vocab_size": self.vocab_size,
            "bm25_shape": list(self.bm25_matrix.shape),
            "bm25_nnz": int(self.bm25_matrix.nnz),
            "bm25_nnz_mean": float(np.mean(nnz_per_row)),
            "bm25_nnz_median": float(np.median(nnz_per_row)),
            "label_range": [int(self.labels.min()), int(self.labels.max())],
            "label_distribution": self.label_distribution,
        }

    @classmethod
    def from_artifacts(
        cls,
        bm25_path: str | Path,
        splits_dir: str | Path,
        labels_path: str | Path | None = None,
        data_dir: str | Path | None = None,
    ) -> tuple[SEOSSDataset, SEOSSDataset, SEOSSDataset]:
        """Create train/val/test datasets from saved artifacts.

        Args:
            bm25_path: Path to BM25 sparse matrix (.npz).
            splits_dir: Directory containing train/val/test_idx.npy files.
            labels_path: Path to labels array (.npy). If None, derive from data_dir.
            data_dir: Directory with SEOSS parquet files (used to derive labels).

        Returns:
            Tuple of (train_dataset, val_dataset, test_dataset).
        """
        bm25_path = Path(bm25_path)
        splits_dir = Path(splits_dir)

        # Load BM25 matrix
        logger.info(f"Loading BM25 matrix from {bm25_path}")
        bm25_matrix = sparse.load_npz(bm25_path).tocsr()
        logger.info(f"BM25 matrix shape: {bm25_matrix.shape}")

        # Load split indices
        train_idx = np.load(splits_dir / "train_idx.npy")
        val_idx = np.load(splits_dir / "val_idx.npy")
        test_idx = np.load(splits_dir / "test_idx.npy")

        logger.info(
            f"Split sizes: train={len(train_idx):,}, val={len(val_idx):,}, test={len(test_idx):,}"
        )

        # Load or derive labels
        if labels_path is not None and Path(labels_path).exists():
            labels = np.load(labels_path)
            logger.info(f"Loaded labels from {labels_path}")
        elif data_dir is not None:
            labels = cls._derive_labels_from_parquet(Path(data_dir), bm25_matrix.shape[0])
        else:
            raise ValueError("Must provide either labels_path or data_dir")

        # Create datasets
        train_ds = cls(bm25_matrix, labels, train_idx, split_name="train")
        val_ds = cls(bm25_matrix, labels, val_idx, split_name="val")
        test_ds = cls(bm25_matrix, labels, test_idx, split_name="test")

        return train_ds, val_ds, test_ds

    @staticmethod
    def _derive_labels_from_parquet(data_dir: Path, expected_size: int) -> npt.NDArray[np.int64]:
        """Derive integer labels from SEOSS parquet files.

        Loads all parquet files in order and creates label array.
        """
        import pandas as pd

        projects = sorted(LABEL_VOCAB.keys())
        all_labels = []

        for project in projects:
            pf = data_dir / f"{project}.parquet"
            if pf.exists():
                df = pd.read_parquet(pf, columns=["issue_key"])
                label = LABEL_VOCAB[project]
                all_labels.extend([label] * len(df))
                logger.debug(f"Loaded {len(df):,} issues from {project}")

        labels = np.array(all_labels, dtype=np.int64)

        if len(labels) != expected_size:
            raise ValueError(f"Label count mismatch: got {len(labels)}, expected {expected_size}")

        logger.info(f"Derived {len(labels):,} labels from parquet files")
        return labels


# =============================================================================
# Collate Functions
# =============================================================================


def collate_sparse_to_dense(
    batch: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Collate sparse BM25 tensors by converting to dense.

    Args:
        batch: List of (sparse_bm25, label) tuples.

    Returns:
        Tuple of:
            - bm25_batch: Dense float32 tensor (batch_size, vocab_size)
            - label_batch: int64 tensor (batch_size,)
    """
    bm25_vectors, labels = zip(*batch, strict=True)

    # Convert sparse to dense and stack
    bm25_dense = [vec.to_dense() for vec in bm25_vectors]
    bm25_batch = torch.stack(bm25_dense)

    label_batch = torch.stack(list(labels))

    return bm25_batch, label_batch


def collate_keep_sparse(
    batch: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Collate by stacking sparse tensors (experimental).

    Note: PyTorch sparse tensor stacking has limitations.
    Fall back to collate_sparse_to_dense if issues arise.
    """
    bm25_vectors, labels = zip(*batch, strict=True)

    # Stack sparse tensors into 2D sparse tensor
    # This creates a list of 1D sparse tensors
    # Convert each to 2D first, then concatenate
    batch_size = len(bm25_vectors)
    vocab_size = bm25_vectors[0].shape[0]

    # Collect all indices and values
    all_indices = []
    all_values = []

    for i, vec in enumerate(bm25_vectors):
        vec_coalesced = vec.coalesce()
        col_indices = vec_coalesced.indices()[0]  # 1D sparse has shape (1, nnz)
        values = vec_coalesced.values()

        # Add row index
        row_indices = torch.full_like(col_indices, i)
        all_indices.append(torch.stack([row_indices, col_indices]))
        all_values.append(values)

    if all_indices:
        indices = torch.cat(all_indices, dim=1)
        values = torch.cat(all_values)
    else:
        indices = torch.empty((2, 0), dtype=torch.long)
        values = torch.empty(0, dtype=torch.float32)

    bm25_batch = torch.sparse_coo_tensor(indices, values, size=(batch_size, vocab_size)).coalesce()

    label_batch = torch.stack(list(labels))

    return bm25_batch, label_batch


# =============================================================================
# DataLoader Factory
# =============================================================================


def create_dataloaders(
    train_ds: SEOSSDataset,
    val_ds: SEOSSDataset,
    test_ds: SEOSSDataset,
    batch_size: int = 32,
    num_workers: int = 0,
    use_sparse: bool = False,
    shuffle_train: bool = True,
) -> tuple[DataLoader[Any], DataLoader[Any], DataLoader[Any]]:
    """Create DataLoaders for train/val/test splits.

    Args:
        train_ds: Training dataset.
        val_ds: Validation dataset.
        test_ds: Test dataset.
        batch_size: Batch size for all loaders.
        num_workers: Number of worker processes.
        use_sparse: If True, keep sparse tensors (experimental).
        shuffle_train: Whether to shuffle training data.

    Returns:
        Tuple of (train_loader, val_loader, test_loader).
    """
    collate_fn = collate_keep_sparse if use_sparse else collate_sparse_to_dense

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    logger.info(
        f"Created DataLoaders: batch_size={batch_size}, "
        f"sparse={use_sparse}, shuffle_train={shuffle_train}"
    )

    return train_loader, val_loader, test_loader


# =============================================================================
# Validation
# =============================================================================


def validate_datasets(
    train_ds: SEOSSDataset,
    val_ds: SEOSSDataset,
    test_ds: SEOSSDataset,
    expected_total: int = 112408,
    expected_vocab: int = 78483,
    num_classes: int = 12,
) -> dict[str, Any]:
    """Validate dataset properties and return report.

    Args:
        train_ds: Training dataset.
        val_ds: Validation dataset.
        test_ds: Test dataset.
        expected_total: Expected total issues across all splits.
        expected_vocab: Expected vocabulary size.
        num_classes: Expected number of classes.

    Returns:
        Validation report dictionary.
    """
    report: dict[str, Any] = {
        "dataset_info": {
            "bm25_vocab_size": train_ds.vocab_size,
            "total_issues": len(train_ds) + len(val_ds) + len(test_ds),
            "num_projects": num_classes,
        },
        "splits": {
            "train": train_ds.get_stats(),
            "val": val_ds.get_stats(),
            "test": test_ds.get_stats(),
        },
        "validation": {
            "all_checks_passed": True,
            "checks": [],
        },
    }

    checks = report["validation"]["checks"]

    # Check 1: Total issues
    total = len(train_ds) + len(val_ds) + len(test_ds)
    if total == expected_total:
        checks.append(f"✅ Total issues: {total:,} == {expected_total:,}")
    else:
        checks.append(f"❌ Total issues: {total:,} != {expected_total:,}")
        report["validation"]["all_checks_passed"] = False

    # Check 2: Vocab size
    for ds in [train_ds, val_ds, test_ds]:
        if ds.vocab_size == expected_vocab:
            checks.append(f"✅ {ds.split_name} vocab_size: {ds.vocab_size:,}")
        else:
            checks.append(f"❌ {ds.split_name} vocab_size: {ds.vocab_size:,} != {expected_vocab:,}")
            report["validation"]["all_checks_passed"] = False

    # Check 3: Label ranges
    for ds in [train_ds, val_ds, test_ds]:
        min_label, max_label = ds.labels.min(), ds.labels.max()
        if min_label >= 0 and max_label < num_classes:
            checks.append(
                f"✅ {ds.split_name} labels in [0, {num_classes - 1}]: [{min_label}, {max_label}]"
            )
        else:
            checks.append(f"❌ {ds.split_name} labels out of range: [{min_label}, {max_label}]")
            report["validation"]["all_checks_passed"] = False

    # Check 4: No NaN/Inf in sample batch
    for ds in [train_ds, val_ds, test_ds]:
        loader = DataLoader(ds, batch_size=32, collate_fn=collate_sparse_to_dense)
        bm25_batch, label_batch = next(iter(loader))

        has_nan = torch.isnan(bm25_batch).any().item()
        has_inf = torch.isinf(bm25_batch).any().item()

        if not has_nan and not has_inf:
            checks.append(f"✅ {ds.split_name} sample batch: no NaN/Inf")
        else:
            checks.append(f"❌ {ds.split_name} sample batch: NaN={has_nan}, Inf={has_inf}")
            report["validation"]["all_checks_passed"] = False

    report["validation"]["no_nan_inf"] = not has_nan and not has_inf
    report["validation"]["labels_in_range"] = all(
        ds.labels.min() >= 0 and ds.labels.max() < num_classes for ds in [train_ds, val_ds, test_ds]
    )
    report["validation"]["coverage_complete"] = total == expected_total

    return report


# =============================================================================
# CLI Entry Point
# =============================================================================


def main() -> None:
    """CLI entry point for dataset validation."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Validate SEOSS-12 PyTorch datasets",
    )
    parser.add_argument(
        "--bm25-path",
        type=str,
        default="data/features/seoss12/code_signals_bm25.npz",
        help="Path to BM25 matrix",
    )
    parser.add_argument(
        "--splits-dir",
        type=str,
        default="data/splits/seoss12",
        help="Directory with split indices",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/processed/seoss12",
        help="Directory with SEOSS parquet files",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/features/seoss12/dataset_validation.json",
        help="Output path for validation report",
    )
    parser.add_argument(
        "--save-labels",
        action="store_true",
        help="Save derived labels to .npy file",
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

    # Create datasets
    train_ds, val_ds, test_ds = SEOSSDataset.from_artifacts(
        bm25_path=args.bm25_path,
        splits_dir=args.splits_dir,
        data_dir=args.data_dir,
    )

    # Save labels if requested
    if args.save_labels:
        # Reconstruct full labels array
        labels = SEOSSDataset._derive_labels_from_parquet(
            Path(args.data_dir),
            train_ds.bm25_matrix.shape[0]
            + val_ds.bm25_matrix.shape[0]
            + test_ds.bm25_matrix.shape[0],
        )
        labels_path = Path(args.splits_dir) / "labels.npy"
        np.save(labels_path, labels)
        logger.info(f"Saved labels to {labels_path}")

        # Also save vocab
        vocab_path = Path(args.splits_dir) / "label_vocab.json"
        save_label_vocab(vocab_path)

    # Validate
    report = validate_datasets(train_ds, val_ds, test_ds)

    # Save report
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Saved validation report to {output_path}")

    # Print summary
    print("\n" + "=" * 60)
    print("DATASET VALIDATION REPORT")
    print("=" * 60)
    print(f"Total issues: {report['dataset_info']['total_issues']:,}")
    print(f"Vocab size: {report['dataset_info']['bm25_vocab_size']:,}")
    print(f"Num classes: {report['dataset_info']['num_projects']}")
    print("-" * 60)
    for check in report["validation"]["checks"]:
        print(check)
    print("-" * 60)
    if report["validation"]["all_checks_passed"]:
        print("✅ All validation checks PASSED")
    else:
        print("❌ Some validation checks FAILED")
    print("=" * 60)


if __name__ == "__main__":
    main()
