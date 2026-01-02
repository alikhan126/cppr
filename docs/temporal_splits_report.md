# Temporal Dataset Splitter Report

**CPPR-11 · Build Temporal Dataset Splitter**

## Executive Summary

This report documents the temporal dataset splitting for the CPPR (Continual Pre-Training Pairs Ranker) project. The splitter partitions SEOSS-12 issues (112,408 total) into chronologically ordered train/validation/test splits for continual learning evaluation.

### Key Results

| Split | Issues | Percentage | Date Range | Projects |
|-------|--------|------------|------------|----------|
| Train | 47,852 | 42.6% | 2001-10-09 to 2015-12-30 | 12 |
| Val | 12,730 | 11.3% | 2015-12-31 to 2016-12-30 | 10 |
| Test | 7,433 | 6.6% | 2016-12-31 to 2017-11-20 | 10 |
| Excluded | 44,393 | 39.5% | Missing timestamps | - |

**All split sizes match CPPR-9 BM25 extraction metadata exactly.**

---

## 1. Split Methodology

### 1.1 Temporal Boundaries

The splitter uses date-based partitioning to simulate real-world continual learning scenarios:

```
Train:  created_at <= 2015-12-31
Val:    2016-01-01 <= created_at <= 2016-12-31
Test:   created_at >= 2017-01-01
```

### 1.2 Why Temporal Splits?

1. **Continual Learning Validity**: Random splits would leak future information
2. **IDF Computation**: BM25 IDF was computed on train-only data in CPPR-9
3. **Real-World Simulation**: Models only see past data during deployment
4. **Drift Events**: Temporal splits enable measuring Mean Time to Adapt (MTTA)

### 1.3 Missing Timestamp Handling

- **44,393 issues (39.5%)** have missing `created_at` timestamps
- **Strategy**: Exclude from temporal splits (conservative)
- These issues still have valid BM25 vectors and are available for other analyses

---

## 2. Split Verification

### 2.1 Consistency with CPPR-9

The splitter verified exact match with CPPR-9 BM25 extraction metadata:

| Check | Expected | Actual | Status |
|-------|----------|--------|--------|
| Train size | 47,852 | 47,852 | ✅ Match |
| Val size | 12,730 | 12,730 | ✅ Match |
| Test size | 7,433 | 7,433 | ✅ Match |

### 2.2 Temporal Ordering

Verified that temporal ordering holds:

```
max(train dates) = 2015-12-30 < min(val dates) = 2015-12-31 ✅
max(val dates) = 2016-12-30 < min(test dates) = 2016-12-31 ✅
```

### 2.3 No Overlap

Verified disjoint index sets:

```
train ∩ val = ∅ ✅
train ∩ test = ∅ ✅
val ∩ test = ∅ ✅
```

---

## 3. Per-Split Statistics

### 3.1 BM25 Quality Distribution

| Metric | Train | Val | Test |
|--------|-------|-----|------|
| NNZ Mean | 4.02 | 4.35 | 3.93 |
| NNZ Median | 1.0 | 1.0 | 1.0 |
| NNZ Std | 11.38 | 12.12 | 11.13 |
| Zero Rows | 22,914 (47.9%) | 6,049 (47.5%) | 3,637 (48.9%) |
| Issues with Links | 24,938 | 6,681 | 3,796 |

**Interpretation**:
- BM25 quality is consistent across splits (mean NNZ ~4)
- ~48% zero rows are expected (issues without trace links)
- Fallback centroids (from CPPR-9) handle zero-row issues

### 3.2 Project Distribution

**Train Split (12 projects)**:
| Project | Issues | % of Train |
|---------|--------|------------|
| hbase | 8,475 | 17.7% |
| lucene | 7,001 | 14.6% |
| infinispan | 6,012 | 12.6% |
| hive | 5,927 | 12.4% |
| derby | 4,419 | 9.2% |
| spark | 3,860 | 8.1% |
| teiid | 3,669 | 7.7% |
| flink | 3,018 | 6.3% |
| weld | 2,166 | 4.5% |
| log4j2 | 1,233 | 2.6% |
| jbehave | 1,072 | 2.2% |
| izpack | 1,000 | 2.1% |

**Val/Test Splits (10 projects)**:
- izpack and jbehave inactive post-2015 (no val/test issues)
- This is expected and documented in CPPR-8B EDA

---

## 4. Edge Cases

### 4.1 Inactive Projects

Projects with no issues after 2015:
- **izpack**: 1,000 train issues, 0 val/test
- **jbehave**: 1,072 train issues, 0 val/test

**Impact**: Val/test splits have 10/12 projects. This is realistic and should be handled by the model (cold start scenarios).

### 4.2 Missing Timestamps

| Statistic | Value |
|-----------|-------|
| Issues with missing timestamps | 44,393 |
| Percentage of total | 39.5% |
| Strategy | Exclude from temporal splits |

**Rationale**: Assigning missing-timestamp issues to train could introduce bias. Excluding them is conservative and aligns with the thesis proposal's focus on temporal evaluation.

### 4.3 Boundary Precision

- Date boundaries use inclusive lower, exclusive upper convention
- Example: `2015-12-31 23:59:59` → train, `2016-01-01 00:00:00` → val

---

## 5. Artifacts

### 5.1 Output Files

```
data/splits/seoss12/
├── train_idx.npy          # 47,852 indices
├── val_idx.npy            # 12,730 indices
├── test_idx.npy           # 7,433 indices
├── split_summary.json     # Detailed statistics
└── figures/
    ├── fig18_temporal_split_timeline.png
    ├── fig19_split_project_distribution.png
    ├── fig20_bm25_nnz_per_split.png
    └── fig21_split_coverage_pie.png
```

### 5.2 Usage

```python
from cppr.data import TemporalSplitter

# Load existing splits
train_idx, val_idx, test_idx = TemporalSplitter.load("data/splits/seoss12")

# Create new splits with custom boundaries
splitter = TemporalSplitter(train_end="2015-12-31", val_end="2016-12-31")
result = splitter.fit(df)
```

---

## 6. Visualizations

### 6.1 Temporal Distribution

![Temporal Split Timeline](../data/splits/seoss12/figures/fig18_temporal_split_timeline.png)

The timeline shows issue volume over time with split boundaries marked. Key observations:
- Issue volume increases significantly after 2013
- Train period captures the bulk of historical data
- Val (2016) and Test (2017) represent deployment-like conditions

### 6.2 Project Distribution Across Splits

![Project Distribution](../data/splits/seoss12/figures/fig19_split_project_distribution.png)

### 6.3 BM25 Sparsity Distribution

![BM25 NNZ Distribution](../data/splits/seoss12/figures/fig20_bm25_nnz_per_split.png)

### 6.4 Coverage Summary

![Coverage Pie](../data/splits/seoss12/figures/fig21_split_coverage_pie.png)

---

## 7. Conclusion

The temporal splitter successfully partitions SEOSS-12 into train/val/test splits that:

1. ✅ Match CPPR-9 BM25 extraction metadata exactly
2. ✅ Preserve strict temporal ordering (no data leakage)
3. ✅ Have consistent BM25 quality across splits
4. ✅ Handle edge cases (missing timestamps, inactive projects)
5. ✅ Provide comprehensive statistics and visualizations

The splits are ready for use in CPPR experiments (CPPR-12+).

---

## Appendix: API Reference

### TemporalSplitter

```python
class TemporalSplitter:
    def __init__(
        self,
        train_end: str = "2015-12-31",
        val_end: str = "2016-12-31",
        missing_strategy: str = "exclude",  # or "train"
    ) -> None:
        ...

    def fit(
        self,
        df: pd.DataFrame,
        timestamp_col: str = "created_at",
        issue_key_col: str = "issue_key",
        project_col: str = "project",
    ) -> SplitResult:
        ...

    def compute_statistics(
        self,
        bm25_matrix: sparse.csr_matrix | None = None,
        project_col: str = "project",
    ) -> SplitResult:
        ...

    def verify_against_metadata(
        self,
        metadata_path: str | Path,
        tolerance: float = 0.005,
    ) -> dict[str, bool]:
        ...

    def save(
        self,
        output_dir: str | Path,
        save_indices: bool = True,
        save_summary: bool = True,
    ) -> dict[str, Path]:
        ...

    @classmethod
    def load(cls, output_dir: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ...
```

### CLI Usage

```bash
python -m cppr.data.splitter \
  --data-dir data/processed/seoss12 \
  --output-dir data/splits/seoss12 \
  --bm25-matrix data/features/seoss12/code_signals_bm25.npz \
  --verify-metadata data/features/seoss12/extraction_results.json \
  -v
```
