# Baseline Readiness Checklist

> **Pre-flight checks before starting EPIC-4 (CPPR-18–22)**
>
> Run `scripts/sanity_check_pipeline.py` to validate all items programmatically.

---

## ✅ Feature Artifacts

### Text Embeddings (CPPR-13)
- [x] `data/features/seoss12/text_embeddings.npy` exists
- [x] Shape: `(112,408, 384)` float32
- [x] L2 normalized (all rows unit length)
- [x] No NaN or Inf values
- [x] Missing bodies (7,742) have valid embeddings

### Code Signals (CPPR-14)
- [x] `data/features/seoss12/code_signals_bm25.npz` exists
- [x] Shape: `(112,408, 78,483)` sparse CSR
- [x] Sparsity: 99.9946%
- [x] All values non-negative (BM25 scores)
- [x] Vocabulary: `file_path_vocabulary.json` (78,483 terms)
- [x] Project centroids: `project_centroids.json` (12 projects)

### Temporal Features (CPPR-15)
- [x] `data/features/seoss12/temporal_features.npy` exists
- [x] Shape: `(112,408, 3)` float32
- [x] Normalized (z-score)
- [x] No NaN values (imputed missing timestamps)
- [x] Normalization stats saved in `feature_metadata.json`

### Metadata Features (CPPR-15)
- [x] `data/features/seoss12/issue_type_onehot.npy` exists
- [x] Shape: `(112,408, 27)` float32
- [x] One-hot encoded (each row sums to 1.0)
- [x] `data/features/seoss12/priority.npy` exists
- [x] Shape: `(112,408,)` with values 1-5

---

## ✅ Dataset & Splits

### Split Indices (CPPR-11)
- [x] `data/splits/seoss12/train_idx.npy` — 79,001 indices
- [x] `data/splits/seoss12/val_idx.npy` — 22,875 indices
- [x] `data/splits/seoss12/test_idx.npy` — 10,532 indices
- [x] Total indices = 112,408 (complete coverage)
- [x] No overlapping indices between splits
- [x] All indices in valid range [0, 112,407]

### Labels
- [x] `data/splits/seoss12/labels.npy` — 112,408 labels
- [x] 12 unique classes (0-11)
- [x] Label vocabulary in `label_vocab.json`
- [x] Temporal order preserved (no data leakage)

### Dataset API
- [x] `FullMultimodalDataset.from_artifacts()` loads without errors
- [x] `get_multimodal_dataloaders()` returns 3 loaders
- [x] Modality flags work correctly:
  - [x] `use_text=True/False`
  - [x] `use_code=True/False`
  - [x] `use_temporal=True/False`
  - [x] `use_metadata=True/False`
- [x] Batch iteration works for all splits

---

## ✅ Class Balancing (CPPR-17)

### Class Weights
- [x] `data/features/seoss12/class_weights.json` exists
- [x] Contains 12 weights (one per class)
- [x] Computed from train split only
- [x] Strategy: inverse_frequency
- [x] Weight range: [0.371, 13.246]
- [x] Imbalance ratio documented: 35.7×

### Weighted Loss
- [x] `load_class_weights()` returns `torch.Tensor(12,)`
- [x] `get_weighted_loss()` creates `CrossEntropyLoss` without errors
- [x] Forward pass with random logits produces valid loss (no NaN)
- [x] Weights correctly moved to target device (cuda/mps/cpu)

---

## ✅ Documentation

### Feature Documentation
- [x] `docs/EPIC3_SUMMARY.md` — feature engineering reference
- [x] All feature shapes documented
- [x] All artifact paths documented
- [x] Usage examples for dataloaders

### Metadata Files
- [x] `text_embeddings_metadata.json` — embedding model info
- [x] `feature_metadata.json` — normalization parameters
- [x] `feature_stats.json` — raw feature statistics
- [x] `multimodal_dataset_metadata.json` — combined dimensions
- [x] `multimodal_validation.json` — alignment checks

### Expected Baselines
- [x] Performance expectations documented
- [x] Known issues noted (missing val/test projects)
- [x] Metric context (macro vs micro F1)

---

## 🧪 Sanity Check Commands

### Quick Validation
```bash
# Run full pipeline sanity check
python scripts/sanity_check_pipeline.py

# Or quick Python check
python -c "
from cppr.features.multimodal import get_multimodal_dataloaders
train_loader, _, _ = get_multimodal_dataloaders()
batch = next(iter(train_loader))
print('✅ Pipeline ready!' if 'labels' in batch else '❌ Failed')
"
```

### Individual Checks
```bash
# Check feature files exist
ls -la data/features/seoss12/*.npy data/features/seoss12/*.npz

# Check split files
ls -la data/splits/seoss12/*.npy

# Check class weights
cat data/features/seoss12/class_weights.json | python -m json.tool | head -20
```

---

## 🚀 Ready to Start EPIC-4

Once all checkboxes are verified:

1. **CPPR-18**: Static BERT Baseline → Text-only classification
2. **CPPR-19**: Code Signal Baseline → BM25 features only
3. **CPPR-20**: Temporal/Metadata Baseline → Context features
4. **CPPR-21**: Simple Fusion Baseline → Concatenation
5. **CPPR-22**: Attention Fusion Model → Cross-modal attention

**Start with**: `python scripts/sanity_check_pipeline.py` to confirm everything works.
