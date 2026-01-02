"""PyTorch Dataset for code signals (BM25 features).

CPPR-14: Load & Integrate BM25 Code Signals

Provides PyTorch Dataset wrappers for code signals, including:
- CodeSignalDataset: Sparse BM25 code signal vectors
- MultimodalDataset: Combined text embeddings + code signals for CPPR-16

Usage:
    from cppr.features.code_dataset import CodeSignalDataset, MultimodalDataset

    # Load code signals only
    train_ds, val_ds, test_ds = CodeSignalDataset.from_artifacts(
        signals_path="data/features/seoss12/code_signals_bm25.npz",
        splits_dir="data/splits/seoss12",
    )

    # Load combined multimodal features (text + code)
    train_ds, val_ds, test_ds = MultimodalDataset.from_artifacts(
        text_path="data/features/seoss12/text_embeddings.npy",
        code_path="data/features/seoss12/code_signals_bm25.npz",
        splits_dir="data/splits/seoss12",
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

from cppr.data.dataset import LABEL_VOCAB, LABEL_VOCAB_INV

logger = logging.getLogger(__name__)


# =============================================================================
# CodeSignalDataset
# =============================================================================


class CodeSignalDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """PyTorch Dataset for precomputed BM25 code signals.

    Wraps sparse BM25 code signal vectors and integer project labels,
    providing (code_signal, label) tuples for model training.

    This is the code signal counterpart to TextEmbeddingDataset.

    Attributes:
        signals: Sparse CSR matrix of code signals (n_issues, vocab_size).
        labels: Integer project labels (n_issues,).
        vocab_size: Number of unique file paths in vocabulary.
        split_name: Name of this split (train/val/test).
    """

    def __init__(
        self,
        signals: sparse.csr_matrix,
        labels: npt.NDArray[np.int64],
        indices: npt.NDArray[np.intp] | None = None,
        split_name: str = "unknown",
        return_dense: bool = True,
    ) -> None:
        """Initialize dataset.

        Args:
            signals: Full sparse signal matrix (n_total, vocab_size).
            labels: Full labels array (n_total,).
            indices: Indices for this split. If None, use all rows.
            split_name: Name of this split for logging.
            return_dense: If True, return dense tensors. If False, return sparse.
        """
        self.split_name = split_name
        self.return_dense = return_dense

        if indices is not None:
            # Slice to this split's indices
            self.signals = signals[indices].tocsr()
            self.labels = labels[indices]
            self._original_indices = indices
        else:
            self.signals = signals.tocsr()
            self.labels = labels
            self._original_indices = np.arange(len(labels))

        self.vocab_size = self.signals.shape[1]
        self._labels_tensor = torch.from_numpy(self.labels.astype(np.int64))

        logger.info(
            f"Created {split_name} CodeSignalDataset: "
            f"{len(self):,} issues, vocab_size={self.vocab_size:,}"
        )

    def __len__(self) -> int:
        """Return number of issues in this split."""
        return int(self.signals.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Get (code_signal, label) for a single issue.

        Args:
            idx: Index within this split (0 to len-1).

        Returns:
            Tuple of:
                - code_signal: float32 tensor (vocab_size,) - dense or sparse
                - label: int64 scalar tensor
        """
        label = self._labels_tensor[idx]

        if self.return_dense:
            # Return dense tensor (simpler for most use cases)
            signal_row = self.signals.getrow(idx).toarray().flatten()
            signal_tensor = torch.from_numpy(signal_row.astype(np.float32))
            return signal_tensor, label
        else:
            # Return sparse tensor
            csr_row = self.signals.getrow(idx)
            coo = csr_row.tocoo()
            col_indices = np.asarray(coo.col, dtype=np.int64)
            indices = torch.from_numpy(col_indices).unsqueeze(0)
            values = torch.from_numpy(np.asarray(coo.data, dtype=np.float32))
            sparse_tensor = torch.sparse_coo_tensor(
                indices, values, size=(self.vocab_size,)
            ).coalesce()
            return sparse_tensor, label

    @property
    def num_classes(self) -> int:
        """Return number of unique classes (projects)."""
        return len(LABEL_VOCAB)

    @property
    def label_distribution(self) -> dict[str, int]:
        """Return count of issues per project label."""
        unique, counts = np.unique(self.labels, return_counts=True)
        return {LABEL_VOCAB_INV[int(u)]: int(c) for u, c in zip(unique, counts, strict=True)}

    @property
    def sparsity(self) -> float:
        """Return overall sparsity of the signal matrix."""
        total = self.signals.shape[0] * self.signals.shape[1]
        return 1.0 - (self.signals.nnz / total) if total > 0 else 1.0

    def get_stats(self) -> dict[str, Any]:
        """Return dataset statistics."""
        nnz_per_row = np.asarray(self.signals.getnnz(axis=1))
        return {
            "split_name": self.split_name,
            "size": len(self),
            "vocab_size": self.vocab_size,
            "signals_shape": list(self.signals.shape),
            "signals_nnz": int(self.signals.nnz),
            "signals_nnz_mean": float(np.mean(nnz_per_row)),
            "signals_nnz_median": float(np.median(nnz_per_row)),
            "sparsity": self.sparsity,
            "label_range": [int(self.labels.min()), int(self.labels.max())],
            "label_distribution": self.label_distribution,
        }

    @classmethod
    def from_artifacts(
        cls,
        signals_path: str | Path,
        splits_dir: str | Path,
        labels_path: str | Path | None = None,
        return_dense: bool = True,
    ) -> tuple[CodeSignalDataset, CodeSignalDataset, CodeSignalDataset]:
        """Create train/val/test datasets from saved artifacts.

        Args:
            signals_path: Path to code signals sparse matrix (.npz).
            splits_dir: Directory containing train/val/test_idx.npy files.
            labels_path: Path to labels array (.npy). If None, look in splits_dir.
            return_dense: If True, return dense tensors in __getitem__.

        Returns:
            Tuple of (train_dataset, val_dataset, test_dataset).
        """
        signals_path = Path(signals_path)
        splits_dir = Path(splits_dir)

        # Load signals
        logger.info(f"Loading code signals from {signals_path}")
        signals = sparse.load_npz(signals_path).tocsr()
        logger.info(f"Signals shape: {signals.shape}")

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
        train_ds = cls(signals, labels, train_idx, "train", return_dense)
        val_ds = cls(signals, labels, val_idx, "val", return_dense)
        test_ds = cls(signals, labels, test_idx, "test", return_dense)

        return train_ds, val_ds, test_ds


# =============================================================================
# MultimodalDataset
# =============================================================================


class MultimodalDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """PyTorch Dataset combining text embeddings and code signals.

    CPPR-16: Feature Fusion

    Provides (text_embedding, code_signal, label) tuples for multimodal training.
    Both modalities are aligned by issue index.

    Attributes:
        text_embeddings: Dense text embedding matrix (n_issues, text_dim).
        code_signals: Sparse code signal matrix (n_issues, vocab_size).
        labels: Integer project labels (n_issues,).
        text_dim: Dimension of text embeddings.
        code_dim: Dimension of code signals (vocabulary size).
        split_name: Name of this split (train/val/test).
    """

    def __init__(
        self,
        text_embeddings: npt.NDArray[np.float32],
        code_signals: sparse.csr_matrix,
        labels: npt.NDArray[np.int64],
        indices: npt.NDArray[np.intp] | None = None,
        split_name: str = "unknown",
        code_return_dense: bool = True,
    ) -> None:
        """Initialize multimodal dataset.

        Args:
            text_embeddings: Full text embedding matrix (n_total, text_dim).
            code_signals: Full sparse code signal matrix (n_total, vocab_size).
            labels: Full labels array (n_total,).
            indices: Indices for this split. If None, use all rows.
            split_name: Name of this split for logging.
            code_return_dense: If True, return dense code tensors.
        """
        self.split_name = split_name
        self.code_return_dense = code_return_dense

        # Validate alignment
        if text_embeddings.shape[0] != code_signals.shape[0]:
            raise ValueError(
                f"Modality size mismatch: text has {text_embeddings.shape[0]} rows, "
                f"code has {code_signals.shape[0]} rows"
            )

        if indices is not None:
            self.text_embeddings = text_embeddings[indices]
            self.code_signals = code_signals[indices].tocsr()
            self.labels = labels[indices]
            self._original_indices = indices
        else:
            self.text_embeddings = text_embeddings
            self.code_signals = code_signals.tocsr()
            self.labels = labels
            self._original_indices = np.arange(len(labels))

        self.text_dim = self.text_embeddings.shape[1]
        self.code_dim = self.code_signals.shape[1]

        # Pre-convert to tensors for efficiency
        self._text_tensor = torch.from_numpy(self.text_embeddings)
        self._labels_tensor = torch.from_numpy(self.labels.astype(np.int64))

        logger.info(
            f"Created {split_name} MultimodalDataset: {len(self):,} issues, "
            f"text_dim={self.text_dim}, code_dim={self.code_dim:,}"
        )

    def __len__(self) -> int:
        """Return number of issues in this split."""
        return int(self.text_embeddings.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get (text_embedding, code_signal, label) for a single issue.

        Args:
            idx: Index within this split (0 to len-1).

        Returns:
            Tuple of:
                - text_embedding: float32 tensor (text_dim,)
                - code_signal: float32 tensor (code_dim,) - dense or sparse
                - label: int64 scalar tensor
        """
        text = self._text_tensor[idx]
        label = self._labels_tensor[idx]

        if self.code_return_dense:
            code_row = self.code_signals.getrow(idx).toarray().flatten()
            code = torch.from_numpy(code_row.astype(np.float32))
        else:
            csr_row = self.code_signals.getrow(idx)
            coo = csr_row.tocoo()
            col_indices = np.asarray(coo.col, dtype=np.int64)
            indices = torch.from_numpy(col_indices).unsqueeze(0)
            values = torch.from_numpy(np.asarray(coo.data, dtype=np.float32))
            code = torch.sparse_coo_tensor(indices, values, size=(self.code_dim,)).coalesce()

        return text, code, label

    @property
    def num_classes(self) -> int:
        """Return number of unique classes (projects)."""
        return len(LABEL_VOCAB)

    @property
    def combined_dim(self) -> int:
        """Return combined feature dimension (text_dim + code_dim)."""
        return int(self.text_dim + self.code_dim)

    def get_stats(self) -> dict[str, Any]:
        """Return dataset statistics."""
        nnz_per_row = np.asarray(self.code_signals.getnnz(axis=1))
        return {
            "split_name": self.split_name,
            "size": len(self),
            "text_dim": self.text_dim,
            "code_dim": self.code_dim,
            "combined_dim": self.combined_dim,
            "code_nnz_mean": float(np.mean(nnz_per_row)),
            "code_sparsity": 1.0
            - (self.code_signals.nnz / self.code_signals.shape[0] / self.code_dim),
            "label_range": [int(self.labels.min()), int(self.labels.max())],
        }

    @classmethod
    def from_artifacts(
        cls,
        text_path: str | Path,
        code_path: str | Path,
        splits_dir: str | Path,
        labels_path: str | Path | None = None,
        code_return_dense: bool = True,
    ) -> tuple[MultimodalDataset, MultimodalDataset, MultimodalDataset]:
        """Create train/val/test multimodal datasets from saved artifacts.

        Args:
            text_path: Path to text embeddings (.npy).
            code_path: Path to code signals sparse matrix (.npz).
            splits_dir: Directory containing train/val/test_idx.npy files.
            labels_path: Path to labels array (.npy). If None, look in splits_dir.
            code_return_dense: If True, return dense code tensors.

        Returns:
            Tuple of (train_dataset, val_dataset, test_dataset).
        """
        text_path = Path(text_path)
        code_path = Path(code_path)
        splits_dir = Path(splits_dir)

        # Load text embeddings
        logger.info(f"Loading text embeddings from {text_path}")
        text_embeddings = np.load(text_path)
        if text_embeddings.dtype != np.float32:
            text_embeddings = text_embeddings.astype(np.float32)
        logger.info(f"Text embeddings shape: {text_embeddings.shape}")

        # Load code signals
        logger.info(f"Loading code signals from {code_path}")
        code_signals = sparse.load_npz(code_path).tocsr()
        logger.info(f"Code signals shape: {code_signals.shape}")

        # Validate alignment
        if text_embeddings.shape[0] != code_signals.shape[0]:
            raise ValueError(
                f"Modality alignment error: text has {text_embeddings.shape[0]} rows, "
                f"code has {code_signals.shape[0]} rows"
            )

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
        train_ds = cls(text_embeddings, code_signals, labels, train_idx, "train", code_return_dense)
        val_ds = cls(text_embeddings, code_signals, labels, val_idx, "val", code_return_dense)
        test_ds = cls(text_embeddings, code_signals, labels, test_idx, "test", code_return_dense)

        return train_ds, val_ds, test_ds


# =============================================================================
# DataLoader Factory
# =============================================================================


def create_code_dataloaders(
    train_ds: CodeSignalDataset,
    val_ds: CodeSignalDataset,
    test_ds: CodeSignalDataset,
    batch_size: int = 32,
    num_workers: int = 0,
    shuffle_train: bool = True,
) -> tuple[DataLoader[Any], DataLoader[Any], DataLoader[Any]]:
    """Create DataLoaders for code signal datasets.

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
        f"Created CodeSignal DataLoaders: batch_size={batch_size}, shuffle_train={shuffle_train}"
    )

    return train_loader, val_loader, test_loader


def create_multimodal_dataloaders(
    train_ds: MultimodalDataset,
    val_ds: MultimodalDataset,
    test_ds: MultimodalDataset,
    batch_size: int = 32,
    num_workers: int = 0,
    shuffle_train: bool = True,
) -> tuple[DataLoader[Any], DataLoader[Any], DataLoader[Any]]:
    """Create DataLoaders for multimodal datasets.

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
        f"Created Multimodal DataLoaders: batch_size={batch_size}, shuffle_train={shuffle_train}"
    )

    return train_loader, val_loader, test_loader


# =============================================================================
# Integration Validation
# =============================================================================


def validate_modality_alignment(
    text_path: str | Path,
    code_path: str | Path,
    splits_dir: str | Path,
    labels_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate that text embeddings and code signals are properly aligned.

    CPPR-14/CPPR-13 Integration Check

    Args:
        text_path: Path to text embeddings (.npy).
        code_path: Path to code signals sparse matrix (.npz).
        splits_dir: Directory containing split indices.
        labels_path: Path to labels array (.npy).

    Returns:
        Validation report dictionary.
    """
    text_path = Path(text_path)
    code_path = Path(code_path)
    splits_dir = Path(splits_dir)

    report: dict[str, Any] = {
        "text_path": str(text_path),
        "code_path": str(code_path),
        "splits_dir": str(splits_dir),
        "checks": [],
        "all_passed": True,
    }

    checks = report["checks"]

    # Load modalities
    text_embeddings = np.load(text_path)
    code_signals = sparse.load_npz(code_path)

    report["text_shape"] = list(text_embeddings.shape)
    report["code_shape"] = list(code_signals.shape)

    # Check 1: Row count alignment
    if text_embeddings.shape[0] == code_signals.shape[0]:
        checks.append(f"✅ Row count aligned: {text_embeddings.shape[0]:,} issues")
    else:
        checks.append(
            f"❌ Row count mismatch: text={text_embeddings.shape[0]:,}, "
            f"code={code_signals.shape[0]:,}"
        )
        report["all_passed"] = False

    # Check 2: Split indices valid for both modalities
    train_idx = np.load(splits_dir / "train_idx.npy")
    val_idx = np.load(splits_dir / "val_idx.npy")
    test_idx = np.load(splits_dir / "test_idx.npy")

    total_split = len(train_idx) + len(val_idx) + len(test_idx)
    if total_split == text_embeddings.shape[0]:
        checks.append(f"✅ Split indices cover all issues: {total_split:,}")
    else:
        checks.append(
            f"❌ Split indices don't cover all issues: {total_split:,} vs {text_embeddings.shape[0]:,}"
        )
        report["all_passed"] = False

    # Check 3: No overlapping indices
    all_indices = set(train_idx) | set(val_idx) | set(test_idx)
    if len(all_indices) == total_split:
        checks.append("✅ No overlapping indices between splits")
    else:
        checks.append(f"❌ Overlapping indices: {total_split - len(all_indices):,} duplicates")
        report["all_passed"] = False

    # Check 4: Valid index range
    max_idx = max(train_idx.max(), val_idx.max(), test_idx.max())
    if max_idx < text_embeddings.shape[0]:
        checks.append(f"✅ All indices valid: max={max_idx:,} < {text_embeddings.shape[0]:,}")
    else:
        checks.append(f"❌ Invalid indices: max={max_idx:,} >= {text_embeddings.shape[0]:,}")
        report["all_passed"] = False

    # Check 5: Labels alignment
    if labels_path is None:
        labels_path = splits_dir / "labels.npy"

    if Path(labels_path).exists():
        labels = np.load(labels_path)
        if len(labels) == text_embeddings.shape[0]:
            checks.append(f"✅ Labels aligned: {len(labels):,} labels")
        else:
            checks.append(
                f"❌ Labels misaligned: {len(labels):,} labels vs {text_embeddings.shape[0]:,} issues"
            )
            report["all_passed"] = False
    else:
        checks.append(f"⚠️ Labels file not found: {labels_path}")

    # Check 6: Text embeddings normalized
    norms = np.linalg.norm(text_embeddings, axis=1)
    if np.allclose(norms, 1.0, atol=1e-5):
        checks.append("✅ Text embeddings are L2-normalized")
    else:
        checks.append(f"❌ Text embeddings not normalized: mean norm={np.mean(norms):.4f}")
        report["all_passed"] = False

    # Check 7: Code signals have expected sparsity
    total = code_signals.shape[0] * code_signals.shape[1]
    sparsity = 1.0 - (code_signals.nnz / total) if total > 0 else 1.0
    report["code_sparsity"] = sparsity
    if sparsity >= 0.95:
        checks.append(f"✅ Code signals sparsity: {sparsity:.4%}")
    else:
        checks.append(f"⚠️ Code signals sparsity low: {sparsity:.4%}")

    # Summary
    report["text_dim"] = text_embeddings.shape[1]
    report["code_dim"] = code_signals.shape[1]
    report["combined_dim"] = text_embeddings.shape[1] + code_signals.shape[1]
    report["total_issues"] = text_embeddings.shape[0]
    report["split_sizes"] = {
        "train": len(train_idx),
        "val": len(val_idx),
        "test": len(test_idx),
    }

    return report


def validate_code_datasets(
    train_ds: CodeSignalDataset,
    val_ds: CodeSignalDataset,
    test_ds: CodeSignalDataset,
    expected_total: int = 112408,
    expected_vocab: int = 78483,
    num_classes: int = 12,
) -> dict[str, Any]:
    """Validate code signal dataset properties.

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
            "vocab_size": train_ds.vocab_size,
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
        loader = DataLoader(ds, batch_size=32)
        signal_batch, label_batch = next(iter(loader))

        has_nan = torch.isnan(signal_batch).any().item()
        has_inf = torch.isinf(signal_batch).any().item()

        if not has_nan and not has_inf:
            checks.append(f"✅ {ds.split_name} sample batch: no NaN/Inf")
        else:
            checks.append(f"❌ {ds.split_name} sample batch: NaN={has_nan}, Inf={has_inf}")
            report["validation"]["all_checks_passed"] = False

    # Check 5: Sparsity in expected range
    for ds in [train_ds, val_ds, test_ds]:
        if ds.sparsity >= 0.95:
            checks.append(f"✅ {ds.split_name} sparsity: {ds.sparsity:.4%}")
        else:
            checks.append(f"⚠️ {ds.split_name} sparsity low: {ds.sparsity:.4%}")

    return report


# =============================================================================
# CLI Entry Point
# =============================================================================


def main() -> None:
    """CLI entry point for code signal dataset validation."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Validate code signal PyTorch datasets and modality alignment",
    )
    parser.add_argument(
        "--text-path",
        type=str,
        default="data/features/seoss12/text_embeddings.npy",
        help="Path to text embeddings",
    )
    parser.add_argument(
        "--code-path",
        type=str,
        default="data/features/seoss12/code_signals_bm25.npz",
        help="Path to code signals",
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
        default="data/features/seoss12/multimodal_validation.json",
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

    # Validate modality alignment
    report = validate_modality_alignment(
        text_path=args.text_path,
        code_path=args.code_path,
        splits_dir=args.splits_dir,
    )

    # Save report
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Saved validation report to {output_path}")

    # Print summary
    print("\n" + "=" * 60)
    print("MULTIMODAL ALIGNMENT VALIDATION REPORT")
    print("=" * 60)
    print(f"Text shape: {report['text_shape']}")
    print(f"Code shape: {report['code_shape']}")
    print(f"Combined dim: {report['combined_dim']:,}")
    print("-" * 60)
    for check in report["checks"]:
        print(check)
    print("-" * 60)
    if report["all_passed"]:
        print("✅ All alignment checks PASSED")
    else:
        print("❌ Some alignment checks FAILED")
    print("=" * 60)


if __name__ == "__main__":
    main()
