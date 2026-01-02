# Class Imbalance Mitigation Strategy

**Generated**: 2026-01-01 20:05:57
**Story**: CPPR-8B Deep Dive EDA

## Current Imbalance Metrics

| Metric | All 33 | 12 High-Coverage |
|--------|--------|------------------|
| Gini Coefficient | 0.479 | 0.437 |
| Imbalance Ratio | 36.9x | 17.9x |
| Effective Classes | 22.4 | 8.7 |
| Top 5 % | 44.2% | 75.8% |

## Recommended Strategy: Inverse Frequency Weighting

### Rationale

1. **Simple**: Easy to implement and interpret
2. **Effective**: Proven for moderate imbalance (Gini < 0.6)
3. **Compatible**: Works with cross-entropy and focal loss

### Implementation

```python
# Calculate weights
n_samples = len(train_data)
n_classes = len(projects)
class_counts = train_data['project'].value_counts()
weights = {proj: n_samples / (n_classes * count)
           for proj, count in class_counts.items()}
```

### Alternative Strategies

| Strategy | Pros | Cons | When to Use |
|----------|------|------|-------------|
| **Inverse Frequency** | Simple, effective | May overfit minority | Default choice |
| **Sqrt Inverse Freq** | Balanced | Less aggressive | High imbalance |
| **Focal Loss (γ=2)** | Focuses on hard examples | Complex tuning | DL models |
| **Oversampling** | Increases minority samples | Memory intensive | Small datasets |
| **Stratified Sampling** | Balanced batches | Wastes majority data | Very imbalanced |

## Class Weights (Inverse Frequency)

- **spark**: 0.4219
- **hbase**: 0.4867
- **hive**: 0.5197
- **lucene**: 0.5406
- **infinispan**: 1.1122
- **flink**: 1.1565
- **derby**: 1.3441
- **teiid**: 1.9121
- **weld**: 3.7201
- **log4j2**: 4.4311
- **izpack**: 7.0062
- **jbehave**: 7.5361

## Evaluation Considerations

1. Report **macro-averaged** metrics (treats all classes equally)
2. Also report **weighted** metrics (accounts for class size)
3. Include per-class confusion matrix
4. Track minority class performance separately
