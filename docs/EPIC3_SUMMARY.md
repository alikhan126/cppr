# EPIC-3 Feature Engineering Summary

> **Reference Card for CPPR Baseline Models (EPIC-4)**
>
> Generated: 2026-01-02 | Dataset: SEOSS-12 | Issues: 112,408

---

## 📊 Feature Stack Overview

| Modality | Dimensions | Artifact | Story |
|----------|------------|----------|-------|
| **Text Embeddings** | 384 | `text_embeddings.npy` | CPPR-13 |
| **Code Signals** | 78,483 (sparse) | `code_signals_bm25.npz` | CPPR-14 |
| **Temporal Features** | 3 | `temporal_features.npy` | CPPR-15 |
| **Issue Type** | 27 (one-hot) | `issue_type_onehot.npy` | CPPR-15 |
| **Priority** | 1 (ordinal) | `priority.npy` | CPPR-15 |
| **Labels** | 12 classes | `labels.npy` | CPPR-11 |

**Dense Total**: 415 dimensions (text + temporal + issue_type + priority)
**Full Multimodal**: 78,898 dimensions (dense + code)

---

## 1. Text Embeddings (CPPR-13)

**Model**: `sentence-transformers/all-MiniLM-L6-v2`

| Property | Value |
|----------|-------|
| Shape | `(112,408, 384)` |
| Data Type | `float32` |
| Normalization | L2 (unit vectors) |
| Missing Bodies | 7,742 (6.89%) → title-only fallback |
| Generation Time | 305 seconds (MPS) |

**Semantic Properties**:
- Same-project mean similarity: 0.212
- Different-project mean similarity: 0.120
- Separation: 0.093 ✓

**Artifact**: `data/features/seoss12/text_embeddings.npy`

---

## 2. Code Signals (CPPR-14)

**Extractor**: BM25 over file paths from SEOSS trace links

| Property | Value |
|----------|-------|
| Shape | `(112,408, 78,483)` |
| Format | Sparse CSR (`scipy.sparse`) |
| Vocabulary Size | 78,483 unique file paths |
| Sparsity | 99.9946% |
| Mean NNZ/row | 4.27 |
| Max NNZ/row | 100 |

**Coverage**:
- Issues with trace links: 62,734 (55.8%)
- Issues without links: 49,674 (44.2%) → project centroid fallback

**Artifacts**:
- Signals: `data/features/seoss12/code_signals_bm25.npz`
- Vocabulary: `data/features/seoss12/file_path_vocabulary.json`
- Centroids: `data/features/seoss12/project_centroids.json`
- Fallback matrix: `data/features/seoss12/code_signals_fallback.npz`
- Extractor: `data/features/seoss12/bm25_extractor.pkl`

---

## 3. Temporal Features (CPPR-15)

**Shape**: `(112,408, 3)` — normalized float32

| Feature | Description | Raw Stats |
|---------|-------------|-----------|
| `created_at_days` | Days since 2001-01-01 | μ=4,797, σ=928 |
| `project_age_days` | Days since project's first issue | μ=2,289, σ=1,170 |
| `time_since_project_start` | Same as project_age | (redundant, kept for symmetry) |

**Missing Values**: 39.5% imputed with project-specific medians

**Normalization Stats** (saved in `feature_metadata.json`):
```json
{
  "created_at_days": {"mean": 4796.66, "std": 928.13},
  "project_age_days": {"mean": 2288.97, "std": 1169.50}
}
```

**Artifact**: `data/features/seoss12/temporal_features.npy`

---

## 4. Metadata Features (CPPR-15)

### Issue Type (One-Hot)
**Shape**: `(112,408, 27)`

Top 5 types (98.6% coverage):
1. Bug: 55,885 (49.7%)
2. Improvement: 25,677 (22.8%)
3. Sub-task: 11,615 (10.3%)
4. New Feature: 5,634 (5.0%)
5. Task: 5,339 (4.8%)

**Artifact**: `data/features/seoss12/issue_type_onehot.npy`

### Priority (Ordinal)
**Shape**: `(112,408,)` — values 1–5

| Value | Levels |
|-------|--------|
| 5 | Blocker, Highest |
| 4 | Critical, High |
| 3 | Major, Medium |
| 2 | Minor, Low |
| 1 | Trivial, Lowest, Optional |

Missing: 282 → imputed as 3 (Major)

**Artifact**: `data/features/seoss12/priority.npy`

---

## 5. Labels & Splits (CPPR-11)

**Temporal Splits** (no data leakage):

| Split | Size | Date Range | Projects |
|-------|------|------------|----------|
| Train | 79,001 (70.3%) | 2001-10 → 2015-12 | 12 |
| Val | 22,875 (20.4%) | 2016-01 → 2016-12 | 10 |
| Test | 10,532 (9.4%) | 2017-01 → 2017-11 | 10 |

**⚠️ Missing from Val/Test**: izpack, jbehave (inactive after 2015)

**Artifacts**:
- Labels: `data/splits/seoss12/labels.npy`
- Indices: `data/splits/seoss12/{train,val,test}_idx.npy`
- Vocabulary: `data/splits/seoss12/label_vocab.json`

---

## 6. Class Weights (CPPR-17)

**Strategy**: Inverse frequency (train split only)

| Class | Count | Weight |
|-------|-------|--------|
| spark | 17,744 | 0.371 |
| hbase | 14,132 | 0.466 |
| lucene | 11,040 | 0.596 |
| hive | 11,363 | 0.579 |
| flink | 6,050 | 1.088 |
| derby | 5,349 | 1.231 |
| teiid | 4,420 | 1.489 |
| infinispan | 4,133 | 1.593 |
| weld | 2,419 | 2.722 |
| log4j2 | 1,197 | 5.500 |
| jbehave | 657 | 10.020 |
| izpack | 497 | 13.246 |

**Imbalance Metrics**:
- Imbalance Ratio: **35.7×** (spark vs izpack)
- Gini Coefficient: 0.456
- Effective Classes: 8.45

**Artifact**: `data/features/seoss12/class_weights.json`

---

## 7. Unified Dataset API (CPPR-16)

### Primary Interface

```python
from cppr.features.multimodal import get_multimodal_dataloaders

train_loader, val_loader, test_loader = get_multimodal_dataloaders(
    feature_dir="data/features/seoss12",
    splits_dir="data/splits/seoss12",
    batch_size=32,
    use_text=True,     # 384-dim SBERT
    use_code=True,     # 78,483-dim sparse BM25
    use_temporal=True, # 3-dim normalized
    use_metadata=True, # 27-dim issue_type + 1-dim priority
)
```

### Batch Structure

```python
batch = next(iter(train_loader))

# Always present:
batch["labels"]    # (B,) int64

# Optional (based on use_* flags):
batch["text"]      # (B, 384) float32
batch["code"]      # list of B scipy.sparse.csr_matrix rows
batch["temporal"]  # (B, 3) float32
batch["issue_type"]# (B, 27) float32
batch["priority"]  # (B,) int8
```

### Ablation Configurations

```python
# Text-only baseline (CPPR-18)
get_multimodal_dataloaders(..., use_code=False, use_temporal=False, use_metadata=False)

# Code-only baseline
get_multimodal_dataloaders(..., use_text=False, use_temporal=False, use_metadata=False)

# Text + metadata
get_multimodal_dataloaders(..., use_code=False, use_temporal=False)

# Full multimodal (CPPR-22)
get_multimodal_dataloaders(...)  # all flags True by default
```

---

## 8. Class-Weighted Loss (CPPR-17)

```python
from cppr.utils import load_class_weights, get_weighted_loss

# Load saved weights
weights = load_class_weights("data/features/seoss12/class_weights.json")
# Returns: torch.Tensor of shape (12,)

# Create weighted CrossEntropyLoss
criterion = get_weighted_loss(weights, device="cuda")

# Training loop
logits = model(batch)           # (B, 12)
labels = batch["labels"].cuda() # (B,)
loss = criterion(logits, labels)
```

### Loss Function Options

```python
# Standard weighted CE
criterion = get_weighted_loss(weights, loss_type="cross_entropy")

# With label smoothing
criterion = get_weighted_loss(weights, loss_type="cross_entropy", label_smoothing=0.1)

# Focal loss (for extreme imbalance)
criterion = get_weighted_loss(weights, loss_type="focal", focal_gamma=2.0)
```

---

## 📁 Artifact File Reference

```
data/features/seoss12/
├── text_embeddings.npy          # (112408, 384) float32
├── text_embeddings_metadata.json
├── code_signals_bm25.npz        # (112408, 78483) sparse CSR
├── code_signals_fallback.npz    # fallback signals
├── bm25_extractor.pkl           # fitted BM25 model
├── file_path_vocabulary.json    # 78,483 terms
├── project_centroids.json       # 12 project centroids
├── temporal_features.npy        # (112408, 3) float32
├── issue_type_onehot.npy        # (112408, 27) float32
├── priority.npy                 # (112408,) int8
├── feature_metadata.json        # normalization stats
├── feature_stats.json           # raw statistics
├── class_weights.json           # 12 weights + metadata
├── multimodal_dataset_metadata.json
├── multimodal_validation.json
└── figures/
    └── class_weights_distribution.png

data/splits/seoss12/
├── train_idx.npy                # (79001,) int64
├── val_idx.npy                  # (22875,) int64
├── test_idx.npy                 # (10532,) int64
├── labels.npy                   # (112408,) int64
├── label_vocab.json             # class name → index
└── split_summary.json
```

---

## 🎯 Expected Performance Context

### Metric Expectations

- **Micro F1 > Macro F1**: Due to class imbalance (35.7×)
- **Val/Test**: 10 classes only (izpack, jbehave missing)
- **Use weighted loss**: Critical for minority class recall

### Baseline Targets (Estimated)

| Model | Micro F1 | Macro F1 | Notes |
|-------|----------|----------|-------|
| Majority Class | ~15% | ~8% | Predicts "spark" always |
| Random | ~8% | ~8% | Uniform random |
| Text-only MLP | 65-75% | 50-60% | SBERT embeddings |
| Code-only | 40-50% | 30-40% | Sparse BM25 |
| Full Multimodal | 70-80% | 55-65% | All modalities |

---

## 📝 Quick Start for Baseline Implementation

```python
#!/usr/bin/env python
"""Minimal baseline template."""

import torch
from cppr.features.multimodal import get_multimodal_dataloaders
from cppr.utils import load_class_weights, get_weighted_loss, set_seed

# Reproducibility
set_seed(42)

# Load data
train_loader, val_loader, test_loader = get_multimodal_dataloaders(
    feature_dir="data/features/seoss12",
    splits_dir="data/splits/seoss12",
    batch_size=32,
    use_text=True,
    use_code=False,
    use_temporal=False,
    use_metadata=False,
)

# Class weights
weights = load_class_weights("data/features/seoss12/class_weights.json")
criterion = get_weighted_loss(weights, device="cuda")

# Your model here
class TextClassifier(torch.nn.Module):
    def __init__(self, input_dim=384, num_classes=12):
        super().__init__()
        self.fc = torch.nn.Linear(input_dim, num_classes)

    def forward(self, text):
        return self.fc(text)

model = TextClassifier().cuda()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# Training loop
for batch in train_loader:
    text = batch["text"].cuda()
    labels = batch["labels"].cuda()

    logits = model(text)
    loss = criterion(logits, labels)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

---

*This document serves as the reference card for EPIC-4 baseline model development (CPPR-18 through CPPR-22).*
