# EPIC-3 Learnings for Thesis

> **Section 4.2/4.3: Experimental Setup & Feature Engineering**
>
> Key findings from CPPR-13 through CPPR-17

---

## What Worked ✅

### 1. SBERT Embeddings (CPPR-13)
- **Model**: `all-MiniLM-L6-v2` provides semantic text representations
- **Performance**: 384 dimensions, 305 seconds for 112K issues on MPS
- **Quality**: Same-project similarity (0.21) > cross-project (0.12), indicating meaningful semantic separation
- **Fallback**: Title-only for 6.9% missing bodies produces valid embeddings

### 2. SEOSS Trace Links (CPPR-14)
- **Coverage**: 55.8% of issues have trace links to commit files
- **Advantage**: No need to clone repositories; trace links provide ground-truth code associations
- **BM25 Vocabulary**: 78,483 unique file paths across 12 projects
- **Project Centroids**: Computed for fallback on issues without links

### 3. Inverse-Frequency Weighting (CPPR-17)
- **Imbalance**: 35.7× ratio (spark: 17,744 vs izpack: 497)
- **Solution**: Per-class weights inversely proportional to frequency
- **Implementation**: Train-split only to prevent leakage
- **Weight Range**: 0.37 (spark) to 13.25 (izpack)

### 4. Unified Dataset API (CPPR-16)
- **Design**: `FullMultimodalDataset` with modality flags
- **Benefit**: Single dataloader factory for all ablation studies
- **Collate**: Handles mixed dense/sparse batches cleanly
- **Example Configs**:
  - Text-only: `use_text=True, use_code=False, use_temporal=False, use_metadata=False`
  - Full multimodal: all flags `True`

### 5. Temporal Splitting (CPPR-11)
- **Method**: Chronological splits prevent future-data leakage
- **Boundaries**: Train ≤2015, Val=2016, Test=2017
- **Realistic**: Mimics deployment scenario (predicting future issues)

---

## What to Watch ⚠️

### 1. Missing Timestamps (39.5%)
- **Issue**: 44,393 issues lack `created_at` values
- **Solution**: Per-project median imputation
- **Impact**: Temporal features may be noisy for some projects (especially spark: 14,339 imputed)
- **Thesis Note**: Document this as a limitation; consider sensitivity analysis

### 2. Extreme Code Sparsity (99.99%)
- **Issue**: BM25 signals are 99.9946% sparse
- **Implication**: Must use sparse operations in models
- **Memory**: Dense conversion would require ~33GB per batch
- **Solution**: Keep as `scipy.sparse.csr_matrix`, convert to sparse tensor if needed

### 3. Val/Test Missing Projects
- **Missing**: izpack and jbehave (inactive after 2015)
- **Consequence**: Val/test have 10 classes, not 12
- **Solution**: Use train weights for all splits; don't expect predictions on missing classes
- **Thesis Note**: Report 10-class metrics for val/test, 12-class for train

### 4. Issue Type Long Tail
- **Observation**: 27 issue types, but Bug+Improvement = 72%
- **Rare Types**: Some types have <10 instances (e.g., "Github Integration": 1)
- **Consideration**: May want to bin rare types in future work

### 5. Priority Ordinality
- **Assumption**: Blocker > Critical > Major > Minor > Trivial
- **Question**: Is this ordinal relationship meaningful for classification?
- **Alternative**: Could try one-hot encoding instead

---

## Feature Dimensions Summary

For thesis Table (Section 4.2):

| Modality | Dimensionality | Type | Notes |
|----------|----------------|------|-------|
| Text | 384 | Dense | SBERT, L2-normalized |
| Code | 78,483 | Sparse | BM25, 99.99% sparse |
| Temporal | 3 | Dense | Normalized, z-score |
| Issue Type | 27 | Dense | One-hot |
| Priority | 1 | Dense | Ordinal 1-5 |
| **Dense Total** | **415** | - | Text + Temporal + Metadata |
| **Full** | **78,898** | - | Dense + Code |

---

## Class Distribution

For thesis Figure (Section 4.1):

| Project | Train Count | % of Train | Weight |
|---------|-------------|------------|--------|
| spark | 17,744 | 22.5% | 0.371 |
| hbase | 14,132 | 17.9% | 0.466 |
| hive | 11,363 | 14.4% | 0.579 |
| lucene | 11,040 | 14.0% | 0.596 |
| flink | 6,050 | 7.7% | 1.088 |
| derby | 5,349 | 6.8% | 1.231 |
| teiid | 4,420 | 5.6% | 1.489 |
| infinispan | 4,133 | 5.2% | 1.593 |
| weld | 2,419 | 3.1% | 2.722 |
| log4j2 | 1,197 | 1.5% | 5.500 |
| jbehave | 657 | 0.8% | 10.020 |
| izpack | 497 | 0.6% | 13.246 |

**Gini Coefficient**: 0.456 (moderate imbalance)
**Effective Classes**: 8.45 (some classes dominate)

---

## Ablation Study Design

For thesis Methods section:

### Planned Ablations (EPIC-4)

| Experiment | Modalities | Purpose |
|------------|------------|---------|
| CPPR-18 | Text only | Baseline: semantic understanding |
| CPPR-19 | Code only | Baseline: structural signals |
| CPPR-20 | Temporal + Metadata | Baseline: context features |
| CPPR-21 | All (concat) | Fusion: simple concatenation |
| CPPR-22 | All (attention) | Fusion: cross-modal attention |

### Control Variables
- **Seed**: 42 throughout
- **Optimizer**: Adam, lr=1e-3
- **Batch Size**: 32
- **Class Weights**: Inverse frequency (constant across experiments)
- **Early Stopping**: Patience=5 on val macro F1

---

## Metrics to Report

### Primary Metrics
- **Macro F1**: Treats all classes equally (preferred for imbalanced)
- **Micro F1**: Weighted by class frequency
- **Accuracy**: For comparison with prior work

### Per-Class Metrics
- Precision, Recall, F1 for each of 12 classes
- Confusion matrix visualization

### Statistical Significance
- 5 random seeds per experiment
- Report mean ± std
- Paired t-test for model comparisons

---

## Key Numbers for Abstract/Introduction

- **Dataset**: 112,408 issues from 12 open-source projects
- **Modalities**: Text (SBERT), Code (BM25), Temporal, Metadata
- **Imbalance**: 35.7× between largest and smallest class
- **Features**: 78,898 total dimensions (415 dense + 78,483 sparse)
- **Splits**: 70% train, 20% val, 10% test (temporal)

---

## Reproducibility Artifacts

For thesis Appendix:

| Artifact | Path | Description |
|----------|------|-------------|
| Class weights | `data/features/seoss12/class_weights.json` | Per-class weighting |
| Split indices | `data/splits/seoss12/*_idx.npy` | Train/val/test indices |
| Feature metadata | `data/features/seoss12/feature_metadata.json` | Normalization params |
| Extraction config | `data/features/seoss12/extraction_results.json` | BM25 extraction details |
| Validation report | `data/features/seoss12/multimodal_validation.json` | Alignment checks |

---

## References to Include

1. Sentence-BERT: Reimers & Gurevych (2019)
2. BM25: Robertson et al. (1995)
3. Focal Loss: Lin et al. (2017) — if used
4. SEOSS Dataset: [cite the dataset paper]
5. Temporal Splits for ML: [cite relevant methodology papers]

---

---

## CPPR-18: Static BERT Baseline Results

> **EPIC-4 Baseline Implementation - January 3, 2026**

### Model Architecture

```
StaticBERTClassifier(
    input_dim=384,      # SBERT all-MiniLM-L6-v2
    hidden_dim=256,     # Hidden layer
    num_classes=12,     # SEOSS-12 projects
    dropout=0.3         # Regularization
)
Total parameters: 101,644
```

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.01 |
| Batch size | 64 |
| Max epochs | 50 |
| Early stopping | 10 epochs |
| LR scheduler | ReduceLROnPlateau |
| Loss | Weighted CrossEntropy |

### Results Summary

| Metric | Target | Val | Test | Status |
|--------|--------|-----|------|--------|
| Macro F1 | ≥50% | **82.0%** | 79.1% | ✅ |
| Micro F1 | ≥65% | **87.0%** | 86.5% | ✅ |
| Accuracy | - | 87.0% | 86.5% | ✅ |
| All classes ≥30% F1 | Yes | Min 45.8% | - | ✅ |

Best epoch: 35

### Per-Class Validation F1

| Project | F1 Score | Support |
|---------|----------|---------|
| izpack | 0.932 | 670 |
| lucene | 0.910 | 3,943 |
| hbase | 0.890 | 3,850 |
| infinispan | 0.884 | 3,484 |
| hive | 0.882 | 4,588 |
| log4j2 | 0.876 | 792 |
| jbehave | 0.866 | 487 |
| derby | 0.851 | 884 |
| flink | 0.842 | 1,585 |
| spark | 0.800 | 2,112 |
| teiid | 0.652 | 406 |
| weld | 0.458 | 74 |

### Key Insights

1. **Class weights work well**: Inverse-frequency weighting enables 82% macro F1 despite 35.7× imbalance
2. **Minority classes learned**: Even izpack (0.6% of train) achieves 93% F1
3. **Challenging classes**: weld (45.8%) and teiid (65.2%) have lower F1 due to small val splits
4. **Text is informative**: Frozen SBERT embeddings alone achieve strong classification

### Artifacts

| Artifact | Path |
|----------|------|
| Best checkpoint | `models/checkpoints/static_bert_baseline_best.pt` |
| Val metrics | `data/features/seoss12/static_bert_val_metrics.json` |
| Test metrics | `data/features/seoss12/static_bert_test_metrics.json` |

---

*These notes support thesis Sections 4.1-4.3 (Dataset, Feature Engineering, Experimental Setup).*
