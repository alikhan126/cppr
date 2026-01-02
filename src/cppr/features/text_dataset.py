"""PyTorch Dataset for text embeddings.

CPPR-13: Text Embedding Pipeline

Provides a PyTorch Dataset wrapper for precomputed text embeddings,
following the same pattern as SEOSSDataset (CPPR-12).

Usage:
    from cppr.features.text_dataset import TextEmbeddingDataset

    # Load embeddings and create datasets
    train_ds, val_ds, test_ds = TextEmbeddingDataset.from_artifacts(
        embeddings_path="data/features/seoss12/text_embeddings.npy",
        splits_dir="data/splits/seoss12",
        labels_path="data/splits/seoss12/labels.npy",
    )

    # Create dataloaders
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch.utils.data import DataLoader, Dataset

from cppr.data.dataset import LABEL_VOCAB, LABEL_VOCAB_INV

logger = logging.getLogger(__name__)


# =============================================================================
# TextEmbeddingDataset
# =============================================================================


class TextEmbeddingDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """PyTorch Dataset for precomputed text embeddings.

    Wraps dense text embeddings and integer project labels, providing
    (embedding, label) tuples for model training.

    This is analogous to SEOSSDataset but for dense text embeddings
    instead of sparse BM25 features.

    Attributes:
        embeddings: Dense embedding matrix (n_issues, embedding_dim).
        labels: Integer project labels (n_issues,).
        embedding_dim: Dimension of text embeddings.
        split_name: Name of this split (train/val/test).
    """

    def __init__(
        self,
        embeddings: npt.NDArray[np.float32],
        labels: npt.NDArray[np.int64],
        indices: npt.NDArray[np.intp] | None = None,
        split_name: str = "unknown",
    ) -> None:
        """Initialize dataset.

        Args:
            embeddings: Full embedding matrix (n_total, embedding_dim).
            labels: Full labels array (n_total,).
            indices: Indices for this split. If None, use all rows.
            split_name: Name of this split for logging.
        """
        self.split_name = split_name

        if indices is not None:
            # Slice to this split's indices
            self.embeddings = embeddings[indices]
            self.labels = labels[indices]
            self._original_indices = indices
        else:
            self.embeddings = embeddings
            self.labels = labels
            self._original_indices = np.arange(len(labels))

        self.embedding_dim = self.embeddings.shape[1]

        # Pre-convert to tensors for efficiency
        self._embeddings_tensor = torch.from_numpy(self.embeddings)
        self._labels_tensor = torch.from_numpy(self.labels.astype(np.int64))

        logger.info(
            f"Created {split_name} TextEmbeddingDataset: "
            f"{len(self):,} issues, embedding_dim={self.embedding_dim}"
        )

    def __len__(self) -> int:
        """Return number of issues in this split."""
        return int(self.embeddings.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Get (embedding, label) for a single issue.

        Args:
            idx: Index within this split (0 to len-1).

        Returns:
            Tuple of:
                - embedding: float32 tensor (embedding_dim,)
                - label: int64 scalar tensor
        """
        return self._embeddings_tensor[idx], self._labels_tensor[idx]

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
        return {
            "split_name": self.split_name,
            "size": len(self),
            "embedding_dim": self.embedding_dim,
            "embedding_shape": list(self.embeddings.shape),
            "embedding_mean": float(np.mean(self.embeddings)),
            "embedding_std": float(np.std(self.embeddings)),
            "label_range": [int(self.labels.min()), int(self.labels.max())],
            "label_distribution": self.label_distribution,
        }

    @classmethod
    def from_artifacts(
        cls,
        embeddings_path: str | Path,
        splits_dir: str | Path,
        labels_path: str | Path | None = None,
    ) -> tuple[TextEmbeddingDataset, TextEmbeddingDataset, TextEmbeddingDataset]:
        """Create train/val/test datasets from saved artifacts.

        Args:
            embeddings_path: Path to text embeddings (.npy file).
            splits_dir: Directory containing train/val/test_idx.npy files.
            labels_path: Path to labels array (.npy). If None, look in splits_dir.

        Returns:
            Tuple of (train_dataset, val_dataset, test_dataset).
        """
        embeddings_path = Path(embeddings_path)
        splits_dir = Path(splits_dir)

        # Load embeddings
        logger.info(f"Loading text embeddings from {embeddings_path}")
        embeddings = np.load(embeddings_path)
        logger.info(f"Embeddings shape: {embeddings.shape}")

        # Ensure float32
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)

        # Load split indices
        train_idx = np.load(splits_dir / "train_idx.npy")
        val_idx = np.load(splits_dir / "val_idx.npy")
        test_idx = np.load(splits_dir / "test_idx.npy")

        logger.info(
            f"Split sizes: train={len(train_idx):,}, val={len(val_idx):,}, test={len(test_idx):,}"
        )

        # Load labels
        if labels_path is None:
            labels_path = splits_dir / "labels.npy"

        if Path(labels_path).exists():
            labels = np.load(labels_path)
            logger.info(f"Loaded labels from {labels_path}")
        else:
            raise FileNotFoundError(f"Labels file not found: {labels_path}")

        # Create datasets
        train_ds = cls(embeddings, labels, train_idx, split_name="train")
        val_ds = cls(embeddings, labels, val_idx, split_name="val")
        test_ds = cls(embeddings, labels, test_idx, split_name="test")

        return train_ds, val_ds, test_ds


# =============================================================================
# DataLoader Factory
# =============================================================================


def create_text_dataloaders(
    train_ds: TextEmbeddingDataset,
    val_ds: TextEmbeddingDataset,
    test_ds: TextEmbeddingDataset,
    batch_size: int = 32,
    num_workers: int = 0,
    shuffle_train: bool = True,
) -> tuple[DataLoader[Any], DataLoader[Any], DataLoader[Any]]:
    """Create DataLoaders for train/val/test splits.

    Args:
        train_ds: Training dataset.
        val_ds: Validation dataset.
        test_ds: Test dataset.
        batch_size: Batch size for all loaders.
        num_workers: Number of worker processes.
        shuffle_train: Whether to shuffle training data.

    Returns:
        Tuple of (train_loader, val_loader, test_loader).
    """
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=num_workers,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    logger.info(
        f"Created TextEmbedding DataLoaders: batch_size={batch_size}, shuffle_train={shuffle_train}"
    )

    return train_loader, val_loader, test_loader


# =============================================================================
# Validation
# =============================================================================


def validate_text_datasets(
    train_ds: TextEmbeddingDataset,
    val_ds: TextEmbeddingDataset,
    test_ds: TextEmbeddingDataset,
    expected_total: int = 112408,
    expected_dim: int = 384,
    num_classes: int = 12,
) -> dict[str, Any]:
    """Validate text embedding dataset properties.

    Args:
        train_ds: Training dataset.
        val_ds: Validation dataset.
        test_ds: Test dataset.
        expected_total: Expected total issues across all splits.
        expected_dim: Expected embedding dimension.
        num_classes: Expected number of classes.

    Returns:
        Validation report dictionary.
    """
    report: dict[str, Any] = {
        "dataset_info": {
            "embedding_dim": train_ds.embedding_dim,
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

    # Check 2: Embedding dimension
    for ds in [train_ds, val_ds, test_ds]:
        if ds.embedding_dim == expected_dim:
            checks.append(f"✅ {ds.split_name} embedding_dim: {ds.embedding_dim}")
        else:
            checks.append(f"❌ {ds.split_name} embedding_dim: {ds.embedding_dim} != {expected_dim}")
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
        loader = DataLoader(ds, batch_size=32)
        emb_batch, label_batch = next(iter(loader))

        has_nan = torch.isnan(emb_batch).any().item()
        has_inf = torch.isinf(emb_batch).any().item()

        if not has_nan and not has_inf:
            checks.append(f"✅ {ds.split_name} sample batch: no NaN/Inf")
        else:
            checks.append(f"❌ {ds.split_name} sample batch: NaN={has_nan}, Inf={has_inf}")
            report["validation"]["all_checks_passed"] = False

    # Check 5: L2 normalization
    for ds in [train_ds, val_ds, test_ds]:
        norms = np.linalg.norm(ds.embeddings, axis=1)
        is_normalized = np.allclose(norms, 1.0, atol=1e-5)
        if is_normalized:
            checks.append(f"✅ {ds.split_name} embeddings are L2-normalized")
        else:
            checks.append(
                f"❌ {ds.split_name} embeddings NOT L2-normalized (mean norm: {np.mean(norms):.4f})"
            )
            report["validation"]["all_checks_passed"] = False

    return report


# =============================================================================
# CLI Entry Point
# =============================================================================


def main() -> None:
    """CLI entry point for dataset validation."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Validate text embedding PyTorch datasets",
    )
    parser.add_argument(
        "--embeddings-path",
        type=str,
        default="data/features/seoss12/text_embeddings.npy",
        help="Path to text embeddings",
    )
    parser.add_argument(
        "--splits-dir",
        type=str,
        default="data/splits/seoss12",
        help="Directory with split indices",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/features/seoss12/text_dataset_validation.json",
        help="Output path for validation report",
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
    train_ds, val_ds, test_ds = TextEmbeddingDataset.from_artifacts(
        embeddings_path=args.embeddings_path,
        splits_dir=args.splits_dir,
    )

    # Validate
    report = validate_text_datasets(train_ds, val_ds, test_ds)

    # Save report
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Saved validation report to {output_path}")

    # Print summary
    print("\n" + "=" * 60)
    print("TEXT EMBEDDING DATASET VALIDATION REPORT")
    print("=" * 60)
    print(f"Total issues: {report['dataset_info']['total_issues']:,}")
    print(f"Embedding dim: {report['dataset_info']['embedding_dim']}")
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
