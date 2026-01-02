# SEOSS-12 Dataset Interface

CPPR-12: Feature Tensors & Batching

## Overview

This document describes the PyTorch Dataset interface for SEOSS-12 issues with BM25 features. The interface bridges precomputed artifacts (from CPPR-9 and CPPR-11) to model-ready data structures.

## Quick Start

```python
from cppr.data import SEOSSDataset, create_dataloaders

# Load from artifacts
train_ds, val_ds, test_ds = SEOSSDataset.from_artifacts(
    bm25_path="data/features/seoss12/code_signals_bm25.npz",
    splits_dir="data/splits/seoss12",
    data_dir="data/processed/seoss12",
)

# Create DataLoaders
train_loader, val_loader, test_loader = create_dataloaders(
    train_ds, val_ds, test_ds,
    batch_size=32,
)

# Training loop
for bm25_batch, label_batch in train_loader:
    # bm25_batch: (batch_size, 78483) float32
    # label_batch: (batch_size,) int64
    outputs = model(bm25_batch)
    loss = criterion(outputs, label_batch)
    ...
```

## Dataset Specifications

### Dimensions

| Property | Value |
|----------|-------|
| Total issues | 112,408 |
| Vocabulary size | 78,483 |
| Number of classes | 12 |
| BM25 sparsity | ~98% (~4.27 nnz/row) |

### Split Sizes

| Split | Size | Percentage |
|-------|------|------------|
| Train | 79,001 | 70.3% |
| Validation | 22,875 | 20.4% |
| Test | 10,532 | 9.4% |

### Tensor Shapes

| Item | Shape | Dtype |
|------|-------|-------|
| Single BM25 vector | `(78483,)` | `float32` (sparse) |
| Single label | `()` | `int64` |
| BM25 batch | `(batch_size, 78483)` | `float32` (dense) |
| Label batch | `(batch_size,)` | `int64` |

## Label Vocabulary

Projects are encoded as integers 0-11 in alphabetical order:

| Label | Project |
|-------|---------|
| 0 | derby |
| 1 | flink |
| 2 | hbase |
| 3 | hive |
| 4 | infinispan |
| 5 | izpack |
| 6 | jbehave |
| 7 | log4j2 |
| 8 | lucene |
| 9 | spark |
| 10 | teiid |
| 11 | weld |

Access programmatically:

```python
from cppr.data import LABEL_VOCAB, LABEL_VOCAB_INV

# Name to int
LABEL_VOCAB["spark"]  # 9

# Int to name
LABEL_VOCAB_INV[9]  # "spark"
```

## API Reference

### SEOSSDataset

```python
class SEOSSDataset(torch.utils.data.Dataset):
    """PyTorch Dataset for SEOSS-12 issues with BM25 features."""

    def __init__(
        self,
        bm25_matrix: scipy.sparse.csr_matrix,
        labels: np.ndarray,
        indices: np.ndarray | None = None,
        split_name: str = "unknown",
    ) -> None:
        """
        Args:
            bm25_matrix: Full sparse BM25 matrix (n_total, vocab_size).
            labels: Full labels array (n_total,).
            indices: Indices for this split. If None, use all rows.
            split_name: Name for logging ("train", "val", "test").
        """

    def __len__(self) -> int:
        """Return number of issues in this split."""

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            bm25: Sparse float32 tensor (vocab_size,)
            label: int64 scalar tensor
        """

    def get_dense(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (bm25, label) as dense tensors."""

    @property
    def vocab_size(self) -> int:
        """Number of unique file paths in vocabulary."""

    @property
    def num_classes(self) -> int:
        """Number of project classes (12)."""

    @property
    def label_distribution(self) -> dict[str, int]:
        """Count of issues per project."""

    def get_stats(self) -> dict[str, Any]:
        """Return dataset statistics dict."""

    @classmethod
    def from_artifacts(
        cls,
        bm25_path: str | Path,
        splits_dir: str | Path,
        labels_path: str | Path | None = None,
        data_dir: str | Path | None = None,
    ) -> tuple["SEOSSDataset", "SEOSSDataset", "SEOSSDataset"]:
        """
        Load train/val/test datasets from saved artifacts.

        Args:
            bm25_path: Path to BM25 matrix (.npz).
            splits_dir: Directory with train/val/test_idx.npy.
            labels_path: Path to labels (.npy). If None, derive from data_dir.
            data_dir: Directory with parquet files (fallback for labels).

        Returns:
            (train_dataset, val_dataset, test_dataset)
        """
```

### Collate Functions

```python
def collate_sparse_to_dense(
    batch: list[tuple[torch.Tensor, torch.Tensor]]
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Convert sparse BM25 vectors to dense batch.

    Returns:
        bm25_batch: (batch_size, vocab_size) float32 dense
        label_batch: (batch_size,) int64
    """

def collate_keep_sparse(
    batch: list[tuple[torch.Tensor, torch.Tensor]]
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Keep BM25 as sparse 2D tensor (experimental).

    Returns:
        bm25_batch: (batch_size, vocab_size) sparse COO
        label_batch: (batch_size,) int64
    """
```

### DataLoader Factory

```python
def create_dataloaders(
    train_ds: SEOSSDataset,
    val_ds: SEOSSDataset,
    test_ds: SEOSSDataset,
    batch_size: int = 32,
    num_workers: int = 0,
    use_sparse: bool = False,
    shuffle_train: bool = True,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create DataLoaders for train/val/test.

    Args:
        batch_size: Batch size for all loaders.
        num_workers: Parallel data loading workers.
        use_sparse: Keep sparse tensors (experimental).
        shuffle_train: Shuffle training data.

    Returns:
        (train_loader, val_loader, test_loader)
    """
```

## Sparse vs Dense

BM25 features are stored sparse for memory efficiency:

- **Sparse storage**: ~2 MB per split
- **Dense storage**: ~25 GB per split

The default collate function (`collate_sparse_to_dense`) converts to dense during batching:

```python
# Sparse in dataset, dense in batch (recommended)
bm25, label = dataset[0]        # bm25 is sparse (1D)
bm25_batch, labels = batch      # bm25_batch is dense (2D)
```

For models that support sparse input, use `collate_keep_sparse`:

```python
train_loader, val_loader, test_loader = create_dataloaders(
    train_ds, val_ds, test_ds,
    use_sparse=True,  # Keep sparse through batching
)
```

## Zero BM25 Vectors

~52,000 issues have no trace links (all-zero BM25 rows). These are valid data points and NOT filtered:

```python
# Check for zero rows
nnz_per_row = dataset.bm25_matrix.getnnz(axis=1)
zero_rows = (nnz_per_row == 0).sum()
print(f"Issues with no trace links: {zero_rows:,}")
```

Fallback handling for these issues is done in CPPR-16 (feature fusion) using project centroids.

## Validation

Run validation to check dataset integrity:

```bash
uv run python -m cppr.data.dataset \
    --bm25-path data/features/seoss12/code_signals_bm25.npz \
    --splits-dir data/splits/seoss12 \
    --data-dir data/processed/seoss12 \
    --output data/features/seoss12/dataset_validation.json
```

Output:
```
============================================================
DATASET VALIDATION REPORT
============================================================
Total issues: 112,408
Vocab size: 78,483
Num classes: 12
------------------------------------------------------------
✅ Total issues: 112,408 == 112,408
✅ train vocab_size: 78,483
✅ val vocab_size: 78,483
✅ test vocab_size: 78,483
✅ train labels in [0, 11]: [0, 11]
✅ val labels in [0, 11]: [0, 11]
✅ test labels in [0, 11]: [0, 11]
✅ train sample batch: no NaN/Inf
✅ val sample batch: no NaN/Inf
✅ test sample batch: no NaN/Inf
------------------------------------------------------------
✅ All validation checks PASSED
============================================================
```

## Artifacts

| File | Description |
|------|-------------|
| `data/features/seoss12/code_signals_bm25.npz` | Sparse BM25 matrix (112408 × 78483) |
| `data/splits/seoss12/train_idx.npy` | Train split indices |
| `data/splits/seoss12/val_idx.npy` | Validation split indices |
| `data/splits/seoss12/test_idx.npy` | Test split indices |
| `data/splits/seoss12/labels.npy` | Integer labels (112408,) |
| `data/splits/seoss12/label_vocab.json` | Project name ↔ integer mapping |
| `data/features/seoss12/dataset_validation.json` | Validation report |

## Related Stories

- **CPPR-9**: BM25 feature extraction (creates `code_signals_bm25.npz`)
- **CPPR-11**: Temporal splits (creates split indices)
- **CPPR-13**: Text embeddings (similar Dataset pattern)
- **CPPR-16**: Feature fusion (combines text + BM25)
