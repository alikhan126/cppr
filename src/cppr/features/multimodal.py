"""Full Multimodal Dataset for CPPR.

CPPR-16: Implement Feature Fusion & Storage

Combines all feature modalities into a unified dataset:
- Text embeddings (CPPR-13): Dense 384-dim SBERT embeddings
- Code signals (CPPR-14): Sparse BM25 file path vectors
- Context features (CPPR-15): Temporal + metadata features

This is the primary data interface for all model training.

Usage:
    from cppr.features.multimodal import (
        FullMultimodalDataset,
        multimodal_collate,
        get_multimodal_dataloaders,
    )

    # Create dataloaders for all modalities
    train_loader, val_loader, test_loader = get_multimodal_dataloaders(
        feature_dir="data/features/seoss12",
        splits_dir="data/splits/seoss12",
        batch_size=32,
    )

    # Text-only baseline
    train_loader, val_loader, test_loader = get_multimodal_dataloaders(
        feature_dir="data/features/seoss12",
        splits_dir="data/splits/seoss12",
        use_code=False,
        use_temporal=False,
        use_metadata=False,
    )
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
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
# Type Definitions
# =============================================================================


@dataclass
class MultimodalBatch:
    """Typed batch returned by multimodal collate function.

    Attributes:
        text: Stacked text embeddings (B, 384) or None if disabled.
        code: Sparse CSR matrix (B, V) or dense (B, V) code signals, or None.
        code_sparse: Whether code is in sparse format.
        temporal: Stacked temporal features (B, 3) or None.
        issue_type: Stacked issue type one-hot (B, 27) or None.
        priority: Priority values (B,) or None.
        label: Class labels (B,).
        batch_size: Number of samples in batch.
    """

    text: torch.Tensor | None = None
    code: sparse.csr_matrix | torch.Tensor | None = None
    code_sparse: bool = True
    temporal: torch.Tensor | None = None
    issue_type: torch.Tensor | None = None
    priority: torch.Tensor | None = None
    label: torch.Tensor = field(default_factory=lambda: torch.tensor([]))
    batch_size: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Convert to dict for model input (excludes None values)."""
        result: dict[str, Any] = {"label": self.label}
        if self.text is not None:
            result["text"] = self.text
        if self.code is not None:
            result["code"] = self.code
            result["code_sparse"] = self.code_sparse
        if self.temporal is not None:
            result["temporal"] = self.temporal
        if self.issue_type is not None:
            result["issue_type"] = self.issue_type
        if self.priority is not None:
            result["priority"] = self.priority
        return result


# =============================================================================
# Full Multimodal Dataset
# =============================================================================


class FullMultimodalDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset combining all feature modalities.

    CPPR-16: Feature Fusion

    Provides dict-based access to all available features for each issue,
    with configurable modality flags for ablation studies.

    Modalities:
        - text: Dense SBERT embeddings (384-dim)
        - code: Sparse BM25 code signals (V-dim)
        - temporal: Normalized temporal features (3-dim)
        - issue_type: One-hot issue type (27-dim)
        - priority: Ordinal priority (scalar)

    Attributes:
        split_name: Name of this split (train/val/test).
        use_text: Whether to include text embeddings.
        use_code: Whether to include code signals.
        use_temporal: Whether to include temporal features.
        use_metadata: Whether to include issue_type and priority.
    """

    def __init__(
        self,
        text_embeddings: npt.NDArray[np.float32] | None,
        code_signals: sparse.csr_matrix | None,
        temporal_features: npt.NDArray[np.float32] | None,
        issue_type_onehot: npt.NDArray[np.float32] | None,
        priority: npt.NDArray[np.int8] | None,
        labels: npt.NDArray[np.int64],
        indices: npt.NDArray[np.intp] | None = None,
        split_name: str = "unknown",
        use_text: bool = True,
        use_code: bool = True,
        use_temporal: bool = True,
        use_metadata: bool = True,
        code_return_sparse: bool = True,
    ) -> None:
        """Initialize full multimodal dataset.

        Args:
            text_embeddings: Text embeddings (N, 384) or None.
            code_signals: Sparse code signals (N, V) or None.
            temporal_features: Temporal features (N, 3) or None.
            issue_type_onehot: Issue type one-hot (N, 27) or None.
            priority: Priority ordinal (N,) or None.
            labels: Labels array (N,).
            indices: Split indices. If None, use all rows.
            split_name: Name of this split.
            use_text: Enable text modality.
            use_code: Enable code modality.
            use_temporal: Enable temporal features.
            use_metadata: Enable issue_type and priority.
            code_return_sparse: If True, return scipy CSR row for code.
        """
        self.split_name = split_name
        self.use_text = use_text and text_embeddings is not None
        self.use_code = use_code and code_signals is not None
        self.use_temporal = use_temporal and temporal_features is not None
        self.use_metadata = use_metadata and (issue_type_onehot is not None or priority is not None)
        self.code_return_sparse = code_return_sparse

        # Type annotations for optional attributes
        self.text_embeddings: npt.NDArray[np.float32] | None = None
        self.code_signals: sparse.csr_matrix | None = None
        self.temporal_features: npt.NDArray[np.float32] | None = None
        self.issue_type_onehot: npt.NDArray[np.float32] | None = None
        self.priority: npt.NDArray[np.int8] | None = None

        # Slice to split indices
        if indices is not None:
            self._indices = indices
            self.labels = labels[indices]

            if self.use_text and text_embeddings is not None:
                self.text_embeddings = text_embeddings[indices]

            if self.use_code and code_signals is not None:
                self.code_signals = code_signals[indices].tocsr()

            if self.use_temporal and temporal_features is not None:
                self.temporal_features = temporal_features[indices]

            if self.use_metadata:
                if issue_type_onehot is not None:
                    self.issue_type_onehot = issue_type_onehot[indices]
                if priority is not None:
                    self.priority = priority[indices]
        else:
            self._indices = np.arange(len(labels))
            self.labels = labels
            if self.use_text and text_embeddings is not None:
                self.text_embeddings = text_embeddings
            if self.use_code and code_signals is not None:
                self.code_signals = code_signals.tocsr()
            if self.use_temporal and temporal_features is not None:
                self.temporal_features = temporal_features
            if self.use_metadata:
                if issue_type_onehot is not None:
                    self.issue_type_onehot = issue_type_onehot
                if priority is not None:
                    self.priority = priority

        # Pre-convert dense arrays to tensors
        self._labels_tensor = torch.from_numpy(self.labels.astype(np.int64))

        self._text_tensor: torch.Tensor | None = None
        self._temporal_tensor: torch.Tensor | None = None
        self._issue_type_tensor: torch.Tensor | None = None
        self._priority_tensor: torch.Tensor | None = None

        if self.text_embeddings is not None:
            self._text_tensor = torch.from_numpy(self.text_embeddings)

        if self.temporal_features is not None:
            self._temporal_tensor = torch.from_numpy(self.temporal_features)

        if self.issue_type_onehot is not None:
            self._issue_type_tensor = torch.from_numpy(self.issue_type_onehot)

        if self.priority is not None:
            self._priority_tensor = torch.from_numpy(self.priority.astype(np.int64))

        # Compute dimensions
        self.text_dim = self.text_embeddings.shape[1] if self.text_embeddings is not None else 0
        self.code_dim = self.code_signals.shape[1] if self.code_signals is not None else 0
        self.temporal_dim = (
            self.temporal_features.shape[1] if self.temporal_features is not None else 0
        )
        self.issue_type_dim = (
            self.issue_type_onehot.shape[1] if self.issue_type_onehot is not None else 0
        )

        # Log configuration
        modalities = []
        if self.use_text:
            modalities.append(f"text({self.text_dim})")
        if self.use_code:
            modalities.append(f"code({self.code_dim})")
        if self.use_temporal:
            modalities.append(f"temporal({self.temporal_dim})")
        if self.use_metadata:
            modalities.append(f"issue_type({self.issue_type_dim})")
            modalities.append("priority(1)")

        logger.info(
            f"Created {split_name} FullMultimodalDataset: "
            f"{len(self):,} issues, modalities=[{', '.join(modalities)}]"
        )

    def __len__(self) -> int:
        """Return number of issues in this split."""
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Get all enabled features for a single issue.

        Args:
            idx: Index within this split (0 to len-1).

        Returns:
            Dictionary with keys for each enabled modality:
                - text: float32 tensor (text_dim,) if use_text
                - code: CSR row or float32 tensor (code_dim,) if use_code
                - temporal: float32 tensor (temporal_dim,) if use_temporal
                - issue_type: float32 tensor (issue_type_dim,) if use_metadata
                - priority: int64 scalar tensor if use_metadata
                - label: int64 scalar tensor (always present)
        """
        item: dict[str, Any] = {
            "label": self._labels_tensor[idx],
        }

        if self._text_tensor is not None:
            item["text"] = self._text_tensor[idx]

        if self.code_signals is not None:
            if self.code_return_sparse:
                # Return scipy CSR row for sparse batching
                item["code"] = self.code_signals.getrow(idx)
            else:
                # Return dense tensor
                code_row = self.code_signals.getrow(idx).toarray().flatten()
                item["code"] = torch.from_numpy(code_row.astype(np.float32))

        if self._temporal_tensor is not None:
            item["temporal"] = self._temporal_tensor[idx]

        if self._issue_type_tensor is not None:
            item["issue_type"] = self._issue_type_tensor[idx]

        if self._priority_tensor is not None:
            item["priority"] = self._priority_tensor[idx]

        return item

    @property
    def num_classes(self) -> int:
        """Return number of unique classes (projects)."""
        return len(LABEL_VOCAB)

    @property
    def dense_dim(self) -> int:
        """Return combined dimension of all dense features."""
        dim = 0
        if self.use_text:
            dim += self.text_dim
        if self.use_temporal:
            dim += self.temporal_dim
        if self.use_metadata:
            dim += self.issue_type_dim + 1  # +1 for priority
        return dim

    @property
    def total_dim(self) -> int:
        """Return total dimension of all features."""
        return self.dense_dim + self.code_dim

    @property
    def label_distribution(self) -> dict[str, int]:
        """Return count of issues per project label."""
        unique, counts = np.unique(self.labels, return_counts=True)
        return {LABEL_VOCAB_INV[int(u)]: int(c) for u, c in zip(unique, counts, strict=True)}

    def get_stats(self) -> dict[str, Any]:
        """Return dataset statistics."""
        stats: dict[str, Any] = {
            "split_name": self.split_name,
            "size": len(self),
            "modalities": {
                "text": self.use_text,
                "code": self.use_code,
                "temporal": self.use_temporal,
                "metadata": self.use_metadata,
            },
            "dimensions": {
                "text": self.text_dim,
                "code": self.code_dim,
                "temporal": self.temporal_dim,
                "issue_type": self.issue_type_dim,
                "dense_total": self.dense_dim,
                "total": self.total_dim,
            },
            "label_range": [int(self.labels.min()), int(self.labels.max())],
            "label_distribution": self.label_distribution,
        }

        if self.code_signals is not None:
            nnz_per_row = np.asarray(self.code_signals.getnnz(axis=1))
            total = self.code_signals.shape[0] * self.code_signals.shape[1]
            stats["code_sparsity"] = 1.0 - (self.code_signals.nnz / total) if total > 0 else 1.0
            stats["code_nnz_mean"] = float(np.mean(nnz_per_row))

        return stats

    @classmethod
    def from_artifacts(
        cls,
        feature_dir: str | Path,
        splits_dir: str | Path,
        split: str,
        use_text: bool = True,
        use_code: bool = True,
        use_temporal: bool = True,
        use_metadata: bool = True,
        code_return_sparse: bool = True,
    ) -> FullMultimodalDataset:
        """Create a dataset for a single split from saved artifacts.

        Args:
            feature_dir: Directory with feature arrays.
            splits_dir: Directory with split indices and labels.
            split: Which split to load ('train', 'val', or 'test').
            use_text: Enable text modality.
            use_code: Enable code modality.
            use_temporal: Enable temporal features.
            use_metadata: Enable issue_type and priority.
            code_return_sparse: Return code as sparse in __getitem__.

        Returns:
            Configured FullMultimodalDataset for the requested split.
        """
        feature_path = Path(feature_dir)
        splits_path = Path(splits_dir)

        # Load split indices
        if split == "train":
            indices = np.load(splits_path / "train_idx.npy")
        elif split == "val":
            indices = np.load(splits_path / "val_idx.npy")
        elif split == "test":
            indices = np.load(splits_path / "test_idx.npy")
        else:
            raise ValueError(f"Invalid split: {split}. Must be train, val, or test.")

        # Load labels
        labels = np.load(splits_path / "labels.npy")

        # Load text embeddings
        text_path = feature_path / "text_embeddings.npy"
        if use_text and text_path.exists():
            text_embeddings = np.load(text_path)
            if text_embeddings.dtype != np.float32:
                text_embeddings = text_embeddings.astype(np.float32)
            logger.debug(f"Loaded text embeddings: {text_embeddings.shape}")
        else:
            text_embeddings = None
            if use_text:
                logger.warning(f"Text embeddings not found at {text_path}")

        # Load code signals
        code_path = feature_path / "code_signals_bm25.npz"
        if use_code and code_path.exists():
            code_signals = sparse.load_npz(code_path).tocsr()
            logger.debug(f"Loaded code signals: {code_signals.shape}")
        else:
            code_signals = None
            if use_code:
                logger.warning(f"Code signals not found at {code_path}")

        # Load temporal features
        temporal_path = feature_path / "temporal_features.npy"
        if use_temporal and temporal_path.exists():
            temporal_features = np.load(temporal_path)
            if temporal_features.dtype != np.float32:
                temporal_features = temporal_features.astype(np.float32)
            logger.debug(f"Loaded temporal features: {temporal_features.shape}")
        else:
            temporal_features = None
            if use_temporal:
                logger.warning(f"Temporal features not found at {temporal_path}")

        # Load metadata features
        issue_type_path = feature_path / "issue_type_onehot.npy"
        priority_path = feature_path / "priority.npy"

        if use_metadata and issue_type_path.exists():
            issue_type_onehot = np.load(issue_type_path)
            if issue_type_onehot.dtype != np.float32:
                issue_type_onehot = issue_type_onehot.astype(np.float32)
            logger.debug(f"Loaded issue_type_onehot: {issue_type_onehot.shape}")
        else:
            issue_type_onehot = None
            if use_metadata:
                logger.warning(f"Issue type not found at {issue_type_path}")

        if use_metadata and priority_path.exists():
            priority = np.load(priority_path)
            logger.debug(f"Loaded priority: {priority.shape}")
        else:
            priority = None
            if use_metadata:
                logger.warning(f"Priority not found at {priority_path}")

        return cls(
            text_embeddings=text_embeddings,
            code_signals=code_signals,
            temporal_features=temporal_features,
            issue_type_onehot=issue_type_onehot,
            priority=priority,
            labels=labels,
            indices=indices,
            split_name=split,
            use_text=use_text,
            use_code=use_code,
            use_temporal=use_temporal,
            use_metadata=use_metadata,
            code_return_sparse=code_return_sparse,
        )


# =============================================================================
# Collate Functions
# =============================================================================


def multimodal_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate function for mixed dense/sparse multimodal batches.

    Stacks dense features and keeps code signals sparse (scipy CSR).

    Args:
        batch: List of dicts from FullMultimodalDataset.__getitem__().

    Returns:
        Dict with batched features:
            - text: (B, text_dim) tensor if present
            - code: (B, V) sparse CSR matrix if present (scipy format)
            - temporal: (B, temporal_dim) tensor if present
            - issue_type: (B, 27) tensor if present
            - priority: (B,) tensor if present
            - label: (B,) tensor (always present)
    """
    collated: dict[str, Any] = {}

    # Labels always present
    collated["label"] = torch.stack([b["label"] for b in batch])

    # Stack dense features
    if "text" in batch[0]:
        collated["text"] = torch.stack([b["text"] for b in batch])

    if "temporal" in batch[0]:
        collated["temporal"] = torch.stack([b["temporal"] for b in batch])

    if "issue_type" in batch[0]:
        collated["issue_type"] = torch.stack([b["issue_type"] for b in batch])

    if "priority" in batch[0]:
        collated["priority"] = torch.stack([b["priority"] for b in batch])

    # Handle code signals (keep sparse)
    if "code" in batch[0]:
        first_code = batch[0]["code"]
        if sparse.issparse(first_code):
            # Stack sparse rows using scipy vstack
            collated["code"] = sparse.vstack([b["code"] for b in batch]).tocsr()
            collated["code_sparse"] = True
        else:
            # Dense tensors - just stack
            collated["code"] = torch.stack([b["code"] for b in batch])
            collated["code_sparse"] = False

    return collated


def multimodal_collate_dense(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate function that densifies all features including code.

    Use this for models that cannot handle sparse inputs.
    WARNING: Memory intensive for large code vocabularies.

    Args:
        batch: List of dicts from FullMultimodalDataset.__getitem__().

    Returns:
        Dict with all features as dense tensors.
    """
    collated: dict[str, Any] = {}

    # Labels
    collated["label"] = torch.stack([b["label"] for b in batch])

    # Dense features
    if "text" in batch[0]:
        collated["text"] = torch.stack([b["text"] for b in batch])

    if "temporal" in batch[0]:
        collated["temporal"] = torch.stack([b["temporal"] for b in batch])

    if "issue_type" in batch[0]:
        collated["issue_type"] = torch.stack([b["issue_type"] for b in batch])

    if "priority" in batch[0]:
        collated["priority"] = torch.stack([b["priority"] for b in batch])

    # Densify code signals
    if "code" in batch[0]:
        first_code = batch[0]["code"]
        if sparse.issparse(first_code):
            # Convert each sparse row to dense tensor
            dense_rows = []
            for b in batch:
                row = b["code"].toarray().flatten().astype(np.float32)
                dense_rows.append(torch.from_numpy(row))
            collated["code"] = torch.stack(dense_rows)
        else:
            collated["code"] = torch.stack([b["code"] for b in batch])
        collated["code_sparse"] = False

    return collated


# =============================================================================
# DataLoader Factory
# =============================================================================


def get_multimodal_dataloaders(
    feature_dir: str | Path = "data/features/seoss12",
    splits_dir: str | Path = "data/splits/seoss12",
    batch_size: int = 32,
    num_workers: int = 0,
    use_text: bool = True,
    use_code: bool = True,
    use_temporal: bool = True,
    use_metadata: bool = True,
    code_return_sparse: bool = True,
    shuffle_train: bool = True,
    pin_memory: bool = True,
) -> tuple[DataLoader[dict[str, Any]], DataLoader[dict[str, Any]], DataLoader[dict[str, Any]]]:
    """Create train/val/test DataLoaders for multimodal dataset.

    This is the primary entry point for loading features for model training.

    Args:
        feature_dir: Directory with feature arrays.
        splits_dir: Directory with split indices and labels.
        batch_size: Batch size for all loaders.
        num_workers: Number of worker processes for data loading.
        use_text: Enable text embeddings.
        use_code: Enable code signals.
        use_temporal: Enable temporal features.
        use_metadata: Enable issue_type and priority.
        code_return_sparse: Keep code signals as sparse in batches.
        shuffle_train: Whether to shuffle training data.
        pin_memory: Pin memory for faster GPU transfer.

    Returns:
        Tuple of (train_loader, val_loader, test_loader).

    Example:
        # Full multimodal
        train_loader, val_loader, test_loader = get_multimodal_dataloaders(
            feature_dir="data/features/seoss12",
            splits_dir="data/splits/seoss12",
        )

        # Text-only baseline
        train_loader, val_loader, test_loader = get_multimodal_dataloaders(
            feature_dir="data/features/seoss12",
            splits_dir="data/splits/seoss12",
            use_code=False,
            use_temporal=False,
            use_metadata=False,
        )

        # Code-only baseline
        train_loader, val_loader, test_loader = get_multimodal_dataloaders(
            feature_dir="data/features/seoss12",
            splits_dir="data/splits/seoss12",
            use_text=False,
            use_temporal=False,
            use_metadata=False,
        )
    """
    logger.info(f"Creating multimodal dataloaders from {feature_dir}")
    logger.info(
        f"Modalities: text={use_text}, code={use_code}, "
        f"temporal={use_temporal}, metadata={use_metadata}"
    )

    # Create datasets
    train_ds = FullMultimodalDataset.from_artifacts(
        feature_dir=feature_dir,
        splits_dir=splits_dir,
        split="train",
        use_text=use_text,
        use_code=use_code,
        use_temporal=use_temporal,
        use_metadata=use_metadata,
        code_return_sparse=code_return_sparse,
    )

    val_ds = FullMultimodalDataset.from_artifacts(
        feature_dir=feature_dir,
        splits_dir=splits_dir,
        split="val",
        use_text=use_text,
        use_code=use_code,
        use_temporal=use_temporal,
        use_metadata=use_metadata,
        code_return_sparse=code_return_sparse,
    )

    test_ds = FullMultimodalDataset.from_artifacts(
        feature_dir=feature_dir,
        splits_dir=splits_dir,
        split="test",
        use_text=use_text,
        use_code=use_code,
        use_temporal=use_temporal,
        use_metadata=use_metadata,
        code_return_sparse=code_return_sparse,
    )

    # Choose collate function
    collate_fn = multimodal_collate if code_return_sparse else multimodal_collate_dense

    # Create dataloaders
    train_loader: DataLoader[dict[str, Any]] = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )

    val_loader: DataLoader[dict[str, Any]] = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )

    test_loader: DataLoader[dict[str, Any]] = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )

    logger.info(
        f"Created DataLoaders: batch_size={batch_size}, "
        f"train={len(train_ds):,}, val={len(val_ds):,}, test={len(test_ds):,}"
    )

    return train_loader, val_loader, test_loader


# =============================================================================
# Metadata Generation
# =============================================================================


def generate_multimodal_metadata(
    feature_dir: str | Path,
    splits_dir: str | Path,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate metadata JSON documenting multimodal dataset configuration.

    Args:
        feature_dir: Directory with feature arrays.
        splits_dir: Directory with split indices.
        output_path: Where to save JSON. If None, don't save.

    Returns:
        Metadata dictionary.
    """
    feature_path = Path(feature_dir)
    splits_path = Path(splits_dir)

    # Load shapes
    text_shape = list(np.load(feature_path / "text_embeddings.npy").shape)
    code_csr = sparse.load_npz(feature_path / "code_signals_bm25.npz")
    temporal_shape = list(np.load(feature_path / "temporal_features.npy").shape)
    issue_type_shape = list(np.load(feature_path / "issue_type_onehot.npy").shape)
    priority_shape = list(np.load(feature_path / "priority.npy").shape)
    labels_shape = list(np.load(splits_path / "labels.npy").shape)

    # Load splits
    train_idx = np.load(splits_path / "train_idx.npy")
    val_idx = np.load(splits_path / "val_idx.npy")
    test_idx = np.load(splits_path / "test_idx.npy")

    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "feature_sources": {
            "text": "text_embeddings.npy (CPPR-13)",
            "code": "code_signals_bm25.npz (CPPR-14)",
            "temporal": "temporal_features.npy (CPPR-15)",
            "metadata": ["issue_type_onehot.npy", "priority.npy (CPPR-15)"],
        },
        "shapes": {
            "text": text_shape,
            "code": [code_csr.shape[0], code_csr.shape[1], "(sparse CSR)"],
            "temporal": temporal_shape,
            "issue_type": issue_type_shape,
            "priority": priority_shape,
            "labels": labels_shape,
        },
        "dimensions": {
            "text_dim": text_shape[1],
            "code_dim": code_csr.shape[1],
            "temporal_dim": temporal_shape[1],
            "issue_type_dim": issue_type_shape[1],
            "priority_dim": 1,
            "dense_total": text_shape[1] + temporal_shape[1] + issue_type_shape[1] + 1,
            "total": text_shape[1]
            + code_csr.shape[1]
            + temporal_shape[1]
            + issue_type_shape[1]
            + 1,
        },
        "splits": {
            "train": len(train_idx),
            "val": len(val_idx),
            "test": len(test_idx),
            "total": len(train_idx) + len(val_idx) + len(test_idx),
        },
        "code_stats": {
            "vocab_size": code_csr.shape[1],
            "total_nnz": int(code_csr.nnz),
            "sparsity": float(1.0 - code_csr.nnz / (code_csr.shape[0] * code_csr.shape[1])),
        },
    }

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"Saved multimodal metadata to {output_path}")

    return metadata


# =============================================================================
# Validation
# =============================================================================


def validate_multimodal_dataset(
    feature_dir: str | Path,
    splits_dir: str | Path,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Validate multimodal dataset configuration and data quality.

    Args:
        feature_dir: Directory with feature arrays.
        splits_dir: Directory with split indices.
        batch_size: Batch size for iteration test.

    Returns:
        Validation report dictionary.
    """
    report: dict[str, Any] = {
        "feature_dir": str(feature_dir),
        "splits_dir": str(splits_dir),
        "checks": [],
        "all_passed": True,
    }
    checks = report["checks"]

    feature_path = Path(feature_dir)
    splits_path = Path(splits_dir)

    # Check 1: All files exist
    required_files = [
        ("text_embeddings.npy", feature_path),
        ("code_signals_bm25.npz", feature_path),
        ("temporal_features.npy", feature_path),
        ("issue_type_onehot.npy", feature_path),
        ("priority.npy", feature_path),
        ("labels.npy", splits_path),
        ("train_idx.npy", splits_path),
        ("val_idx.npy", splits_path),
        ("test_idx.npy", splits_path),
    ]

    for fname, fdir in required_files:
        fpath = fdir / fname
        if fpath.exists():
            checks.append(f"✅ Found {fname}")
        else:
            checks.append(f"❌ Missing {fname}")
            report["all_passed"] = False

    if not report["all_passed"]:
        return report

    # Check 2: Row counts match
    text = np.load(feature_path / "text_embeddings.npy")
    code = sparse.load_npz(feature_path / "code_signals_bm25.npz")
    temporal = np.load(feature_path / "temporal_features.npy")
    issue_type = np.load(feature_path / "issue_type_onehot.npy")
    priority = np.load(feature_path / "priority.npy")
    labels = np.load(splits_path / "labels.npy")

    row_counts = {
        "text": text.shape[0],
        "code": code.shape[0],
        "temporal": temporal.shape[0],
        "issue_type": issue_type.shape[0],
        "priority": len(priority),
        "labels": len(labels),
    }

    if len(set(row_counts.values())) == 1:
        checks.append(f"✅ All modalities have {text.shape[0]:,} rows")
    else:
        checks.append(f"❌ Row count mismatch: {row_counts}")
        report["all_passed"] = False

    # Check 3: Split indices valid
    train_idx = np.load(splits_path / "train_idx.npy")
    val_idx = np.load(splits_path / "val_idx.npy")
    test_idx = np.load(splits_path / "test_idx.npy")

    total_split = len(train_idx) + len(val_idx) + len(test_idx)
    if total_split == text.shape[0]:
        checks.append(f"✅ Splits cover all issues: {total_split:,}")
    else:
        checks.append(f"❌ Split coverage mismatch: {total_split:,} vs {text.shape[0]:,}")
        report["all_passed"] = False

    # Check 4: No overlapping indices
    all_indices = set(train_idx) | set(val_idx) | set(test_idx)
    if len(all_indices) == total_split:
        checks.append("✅ No overlapping split indices")
    else:
        checks.append(f"❌ {total_split - len(all_indices):,} overlapping indices")
        report["all_passed"] = False

    # Check 5: No NaN in dense features
    for name, arr in [("text", text), ("temporal", temporal), ("issue_type", issue_type)]:
        if np.isnan(arr).any():
            checks.append(f"❌ NaN found in {name}")
            report["all_passed"] = False
        else:
            checks.append(f"✅ No NaN in {name}")

    # Check 6: Issue type one-hot valid
    row_sums = issue_type.sum(axis=1)
    if np.allclose(row_sums, 1.0):
        checks.append("✅ Issue type one-hot valid (exactly one 1 per row)")
    else:
        invalid = int((row_sums != 1.0).sum())
        checks.append(f"❌ {invalid:,} rows with invalid one-hot encoding")
        report["all_passed"] = False

    # Check 7: Priority in valid range
    min_p, max_p = int(priority.min()), int(priority.max())
    if min_p >= 1 and max_p <= 5:
        checks.append(f"✅ Priority in [1, 5]: actual [{min_p}, {max_p}]")
    else:
        checks.append(f"❌ Priority out of range: [{min_p}, {max_p}]")
        report["all_passed"] = False

    # Check 8: Iteration test
    try:
        train_loader, val_loader, test_loader = get_multimodal_dataloaders(
            feature_dir=feature_dir,
            splits_dir=splits_dir,
            batch_size=batch_size,
            code_return_sparse=True,
        )

        # Iterate one batch from each
        for name, loader in [("train", train_loader), ("val", val_loader), ("test", test_loader)]:
            batch = next(iter(loader))
            assert "label" in batch
            checks.append(f"✅ {name} loader iteration OK")

    except Exception as e:
        checks.append(f"❌ DataLoader iteration failed: {e}")
        report["all_passed"] = False

    # Summary
    report["shapes"] = {
        "text": list(text.shape),
        "code": list(code.shape),
        "temporal": list(temporal.shape),
        "issue_type": list(issue_type.shape),
        "priority": list(priority.shape),
    }
    report["split_sizes"] = {
        "train": len(train_idx),
        "val": len(val_idx),
        "test": len(test_idx),
    }

    return report


# =============================================================================
# CLI Entry Point
# =============================================================================


def main() -> None:
    """CLI entry point for multimodal dataset validation and metadata generation."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Validate and generate metadata for multimodal CPPR dataset",
    )
    parser.add_argument(
        "--feature-dir",
        type=str,
        default="data/features/seoss12",
        help="Directory with feature arrays",
    )
    parser.add_argument(
        "--splits-dir",
        type=str,
        default="data/splits/seoss12",
        help="Directory with split indices",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Run validation checks",
    )
    parser.add_argument(
        "--generate-metadata",
        action="store_true",
        help="Generate multimodal_dataset_metadata.json",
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

    feature_dir = Path(args.feature_dir)
    splits_dir = Path(args.splits_dir)

    if args.generate_metadata:
        metadata = generate_multimodal_metadata(
            feature_dir=feature_dir,
            splits_dir=splits_dir,
            output_path=feature_dir / "multimodal_dataset_metadata.json",
        )
        print("\n" + "=" * 60)
        print("MULTIMODAL DATASET METADATA")
        print("=" * 60)
        print(json.dumps(metadata, indent=2))

    if args.validate:
        report = validate_multimodal_dataset(
            feature_dir=feature_dir,
            splits_dir=splits_dir,
        )
        print("\n" + "=" * 60)
        print("MULTIMODAL DATASET VALIDATION")
        print("=" * 60)
        for check in report["checks"]:
            print(check)
        print("-" * 60)
        if report["all_passed"]:
            print("✅ All validation checks PASSED")
        else:
            print("❌ Some validation checks FAILED")
        print("=" * 60)


if __name__ == "__main__":
    main()
