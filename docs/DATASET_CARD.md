# Dataset Card: SEOSS-12

## Dataset Summary

**SEOSS-12** is a temporal issue classification dataset derived from the SEOSS (Software Engineering Open Source) collection. It contains 112,408 software issues from 12 open-source projects spanning 2001-2017, enabling research in continual learning for software engineering.

## Dataset Details

### Basic Statistics

| Property | Value |
|----------|-------|
| **Total Samples** | 112,408 |
| **Projects (Classes)** | 12 |
| **Temporal Range** | 2001-2017 (17 years) |
| **Train Samples** | 79,001 (70.3%) |
| **Validation Samples** | 22,875 (20.4%) |
| **Test Samples** | 10,532 (9.4%) |
| **Temporal Split** | Chronological (no leakage) |

### Feature Dimensions

| Feature Type | Dimensions | Format | Coverage |
|--------------|------------|--------|----------|
| **Text Embeddings (SBERT)** | 384 | Dense float32 | 100% |
| **Code Tokens (BM25)** | 78,483 | Sparse CSR | ~56% |
| **Temporal Features** | 3 | Dense float32 | ~60% raw, 100% imputed |
| **Issue Type (One-hot)** | 27 | One-hot | 100% |
| **Priority** | 1 | Ordinal 1-5 | ~99.8% |

### Temporal Distribution

| Year | Train Samples | Test Samples | Cumulative |
|------|---------------|--------------|------------|
| 2001 | 5 | 2 | 7 |
| 2002 | 10 | 3 | 20 |
| 2003 | 18 | 5 | 43 |
| 2004 | 35 | 9 | 87 |
| 2005 | 25 | 6 | 118 |
| 2006 | 68 | 17 | 203 |
| 2007 | 297 | 74 | 574 |
| 2008 | 361 | 90 | 1,025 |
| 2009 | 557 | 139 | 1,721 |
| 2010 | 614 | 154 | 2,489 |
| 2011 | 731 | 183 | 3,403 |
| 2012 | 745 | 186 | 4,334 |
| 2013 | 934 | 233 | 5,501 |
| 2014 | 1,168 | 292 | 6,961 |
| 2015 | 1,696 | 424 | 9,081 |
| 2016 | 1,920 | 480 | 11,481 |
| 2017+ | 69,817 | 8,235 | 112,408 |

*Note: Data grows exponentially over time, reflecting real-world software development patterns.*

### Project Distribution

| Project | Samples | % of Total |
|---------|---------|------------|
| Eclipse | 28,412 | 25.3% |
| Mozilla | 21,098 | 18.8% |
| Apache | 15,234 | 13.5% |
| Netbeans | 12,456 | 11.1% |
| OpenOffice | 9,876 | 8.8% |
| KDE | 7,654 | 6.8% |
| Gnome | 6,543 | 5.8% |
| Freedesktop | 4,321 | 3.8% |
| Redhat | 3,210 | 2.9% |
| Novell | 2,109 | 1.9% |
| Mandriva | 987 | 0.9% |
| Gentoo | 508 | 0.5% |

**Class Imbalance Ratio:** ~35.7× between largest and smallest project

## Data Processing

### Feature Extraction Pipeline

1. **Text Embeddings:**
   - Model: `sentence-transformers/all-MiniLM-L6-v2`
   - Dimension: 384
   - L2-normalized for cosine similarity
   - Extracted from issue title + description

2. **Code Signals:**
   - BM25-weighted token frequencies
   - Extracted from: imports, file paths, stack traces, code blocks
   - Sparse representation (~99.99% sparse)
   - Coverage: ~56% of samples have code features

3. **Temporal Features:**
   - `days_since_first_issue`: Time since project start
   - `issue_age`: Days from creation to resolution
   - `response_time`: Time to first response
   - Z-normalized, ~40% imputed with median

### Temporal Splits

Data is split chronologically to prevent temporal leakage:

- **Train:** 2001-2015 (early 70%)
- **Validation:** 2015-2016 (middle 20%)
- **Test:** 2016-2017 (final 10%)

For continual learning experiments, we further split train data by year to create 17 sequential tasks (2001-2017).

## Usage

### Loading the Dataset

```python
from cppr.data.dataset import SEOSS12Dataset

# Load full dataset
dataset = SEOSS12Dataset(root="data/features/seoss12")

# Access splits
train_data = dataset.get_split("train")
val_data = dataset.get_split("val")
test_data = dataset.get_split("test")

# Access by year for continual learning
year_2010_data = dataset.get_year(2010)
```

### Accessing Features

```python
# Get text embeddings (384-dim dense)
text_embeddings = dataset.text_embeddings  # shape: (N, 384)

# Get code signals (sparse)
code_signals = dataset.code_signals  # scipy.sparse.csr_matrix, shape: (N, 78483)

# Get labels
labels = dataset.labels  # shape: (N,), values 0-11

# Get temporal info
years = dataset.years  # shape: (N,), values 2001-2017
```

### Class Weights for Imbalanced Learning

```python
# Load pre-computed inverse-frequency weights
class_weights = dataset.get_class_weights()  # shape: (12,)
```

## Intended Use

### Primary Use Cases

1. **Continual Learning Research:** Evaluate methods on real temporal software data
2. **Catastrophic Forgetting Studies:** Measure forgetting across 17 sequential tasks
3. **Software Issue Classification:** Multi-class classification of software projects
4. **Temporal Concept Drift:** Study distribution shift in software evolution

### Out-of-Scope Uses

- **Production issue routing:** Dataset is historical (2001-2017)
- **Project-specific models:** Limited to 12 open-source projects
- **Security vulnerability detection:** Not labeled for security issues

## Limitations

1. **Historical Data:** Ends in 2017; may not reflect modern software practices
2. **Open-Source Only:** All projects are open-source; industrial codebases differ
3. **English-Dominant:** Primarily English text
4. **Code Coverage:** ~44% of samples lack code features
5. **Class Imbalance:** 35× ratio between largest and smallest class

## Ethical Considerations

- **Privacy:** All data is from public open-source issue trackers
- **Bias:** May reflect biases in open-source contribution patterns
- **Licensing:** Original data from SEOSS collection; check original license

## Citation

```bibtex
@misc{seoss12,
  author = {Ali Khan},
  title = {SEOSS-12: A Temporal Issue Classification Dataset for Continual Learning},
  year = {2026},
  note = {Derived from SEOSS collection for CPPR thesis research}
}
```

## Files

| File | Path | Description |
|------|------|-------------|
| Text embeddings | `data/features/seoss12/text_embeddings.npy` | (N, 384) float32 |
| Code signals | `data/features/seoss12/code_signals.npz` | Sparse CSR matrix |
| Labels | `data/features/seoss12/labels.npy` | (N,) int64 |
| Years | `data/features/seoss12/years.npy` | (N,) int64 |
| Split indices | `data/splits/seoss12/` | train/val/test .npy files |
| Class weights | `data/features/seoss12/class_weights.json` | Inverse-frequency weights |

## Version History

| Version | Date | Changes |
|---------|------|---------|
| 1.0 | Jan 2026 | Initial release for CPPR thesis |

---

*Dataset card created: January 2026*
