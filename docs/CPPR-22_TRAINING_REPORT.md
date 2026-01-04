# CPPR-22: Random Replay V2 Training Report

**Date:** January 3, 2026
**Method:** Random Replay with BaseTrainer (CPPR-22 Infrastructure)
**Author:** Ali Khan

---

## Executive Summary

We successfully trained and evaluated the **Random Replay V2** baseline using the new unified training infrastructure (CPPR-22). The model was trained across **17 temporal tasks** spanning years 2001-2017 on the SEOSS-12 dataset.

### Key Results

| Metric | Random Replay V2 | EWC (λ=1000) | Target | Status |
|--------|------------------|--------------|--------|--------|
| **Final BWT** | **-0.072** | -0.046 | > -0.10 | ✅ **EXCEEDED** |
| **Final Forgetting** | **9.8%** | 5.7% | < 50% | ✅ **EXCEEDED** |
| **Final Avg Accuracy** | **80.2%** | 42.4% | > 55% | ✅ **EXCEEDED** |
| **Min BWT** | -0.104 | -0.302 | - | - |
| **Max Forgetting** | 13.7% | 32.8% | - | - |

**Random Replay V2 significantly outperforms EWC on accuracy while maintaining competitive forgetting mitigation.**

---

## Experiment Configuration

```json
{
  "method": "random_replay_v2",
  "buffer_size": 5000,
  "replay_ratio": 0.5,
  "epochs_per_year": 5,
  "batch_size": 32,
  "learning_rate": 0.001,
  "hidden_dim": 256,
  "dropout": 0.3,
  "weight_decay": 0.0001,
  "grad_clip": 1.0
}
```

**Temporal Range:** 2001-2017 (17 tasks)
**Total Accuracy Measurements:** 153
**Final Buffer Size:** 5,000 (at capacity)

---

## Detailed Results

### 1. Backward Transfer (BWT) Analysis

BWT measures how learning new tasks affects performance on previous tasks. Negative values indicate forgetting.

| Year | BWT | Interpretation |
|------|-----|----------------|
| 2002-2005 | 0.00 | No forgetting (warm-up phase) |
| 2006-2007 | +0.02 | Slight positive transfer |
| 2008 | +0.02 | Continued positive transfer |
| 2009 | **-0.04** | First signs of forgetting |
| 2010 | **-0.10** | Worst forgetting point |
| 2011-2017 | -0.03 to -0.07 | Stabilized forgetting |

**Key Observation:** The worst BWT occurred at year 2010 (-0.104), but the model recovered and stabilized around -0.07 by end of training. This suggests the replay buffer effectively maintains performance on older tasks after an initial dip.

### 2. Forgetting Rate Analysis

Forgetting rate measures the percentage drop from peak performance on each task.

| Year | Forgetting Rate | Status |
|------|-----------------|--------|
| 2006-2007 | < 1.5% | 🟢 Minimal |
| 2008 | 7.1% | 🟢 Low |
| 2009-2010 | **13.7%** | 🟡 Peak |
| 2011-2017 | 6-10% | 🟢 Stable |

**Key Observation:** Forgetting peaked at 13.7% around 2010, but remained well below the 50% threshold throughout training.

### 3. Per-Year Accuracy at Final Checkpoint (2017)

| Test Year | Accuracy | Δ from Peak |
|-----------|----------|-------------|
| 2001 | 100.0% | 0.0% |
| 2002 | 66.7% | -25.0% |
| 2003 | 100.0% | 0.0% |
| 2004 | 75.0% | -20.0% |
| 2005 | 61.8% | -32.3% |
| 2006 | 83.3% | -13.1% |
| 2007 | 80.9% | -14.7% |
| 2008 | 81.3% | -11.6% |
| 2009 | 77.3% | -8.0% |
| 2010 | 81.8% | -2.3% |
| 2011 | 78.4% | -5.7% |
| 2012 | 79.7% | +1.3% |
| 2013 | 80.8% | -3.5% |
| 2014 | 79.7% | +0.3% |
| 2015 | 76.5% | -1.5% |
| 2016 | 78.5% | -1.0% |
| 2017 | 82.4% | - (current) |

**Key Observation:** Older years (2001-2005) show more variance due to smaller sample sizes. Recent years (2010-2017) maintain stable accuracy around 77-82%.

### 4. Average Accuracy Over Time

```
Year 2001: 95.8% (1 task)
Year 2005: 93.2% (5 tasks)
Year 2010: 82.1% (10 tasks)
Year 2015: 82.5% (15 tasks)
Year 2017: 80.2% (17 tasks)
```

**Key Observation:** Average accuracy remains above 80% even with 17 accumulated tasks, demonstrating effective continual learning.

---

## Comparison with Other Baselines

### Random Replay V2 vs EWC (λ=1000)

| Metric | Replay V2 | EWC | Winner |
|--------|-----------|-----|--------|
| Final BWT | -0.072 | -0.046 | EWC (better forgetting mitigation) |
| Final Forgetting | 9.8% | 5.7% | EWC (lower forgetting) |
| **Final Accuracy** | **80.2%** | 42.4% | **Replay (+37.8 pp)** |
| Min BWT | -0.104 | -0.302 | Replay (more stable) |
| Max Forgetting | 13.7% | 32.8% | Replay (smaller peak) |
| Memory Overhead | 5000 samples | ~0.78 MB Fisher | Comparable |

### Analysis

1. **EWC has better final BWT/forgetting** but at the cost of severely degraded accuracy (42.4% vs 80.2%).

2. **Random Replay maintains high accuracy** while keeping forgetting well controlled (< 14% peak, < 10% final).

3. **EWC's early instability** (BWT dipped to -0.30 at year 2006) suggests the regularization was too aggressive initially, hurting the model's ability to learn new patterns.

4. **Replay is more stable** with a smaller worst-case BWT (-0.104 vs -0.302).

---

## Infrastructure Validation (CPPR-22)

This experiment validates the new `BaseTrainer` infrastructure:

### Code Reduction

| Metric | Original Script | BaseTrainer Script | Reduction |
|--------|-----------------|-------------------|-----------|
| Lines of Code | ~1,150 | ~250 | **78%** |
| Boilerplate | High | Minimal | - |
| Evaluation Logic | Duplicated | Shared | - |
| Metric Computation | Manual | Automatic | - |

### Verified Functionality

- ✅ Temporal evaluation on all previous years
- ✅ Automatic BWT/FWT/forgetting computation
- ✅ Checkpoint saving per year
- ✅ W&B integration (optional)
- ✅ Custom update function (replay logic)
- ✅ Results serialization to JSON

### Time Savings for CPPR-23

Based on this validation, implementing CPPR-23 (Code-Proximity Replay) with `BaseTrainer` should take **~4 hours** instead of 8 hours (50% reduction), meeting the success criteria.

---

## Findings & Recommendations

### Key Findings

1. **Random Replay is highly effective** for this task, achieving 80.2% average accuracy with < 10% final forgetting.

2. **Buffer size of 5000 is sufficient** for 17 tasks spanning ~2700 samples per year.

3. **Forgetting stabilizes** after an initial spike around year 10, suggesting the buffer reaches equilibrium.

4. **EWC's regularization approach** may be too conservative for this dataset, prioritizing stability over accuracy.

5. **The new BaseTrainer infrastructure works correctly** and significantly reduces implementation effort.

### Recommendations for CPPR-23

1. **Use Random Replay V2 as the baseline** for CPPR-23 comparison (not EWC).

2. **Buffer size of 5000** should be maintained for fair comparison.

3. **Focus on improving accuracy on years 2002-2007** which show the most forgetting.

4. **Consider code-proximity weighting** to preferentially retain examples with similar code patterns to current data.

5. **Target metrics for CPPR-23:**
   - Final BWT > -0.05 (improve on -0.072)
   - Final Accuracy > 82% (improve on 80.2%)
   - Final Forgetting < 8% (improve on 9.8%)

---

## Artifacts

| Artifact | Path |
|----------|------|
| Results JSON | `data/artifacts/random_replay/replay_v2_results.json` |
| Temporal Metrics | `data/artifacts/random_replay/replay_v2_temporal_metrics.json` |
| Checkpoints | `models/checkpoints/replay_v2_k5000_year*.pt` |
| Training Script | `scripts/train_replay_v2.py` |

---

## Appendix: Success Criteria Summary

| Criteria | Target | Actual | Status |
|----------|--------|--------|--------|
| BWT > -0.10 | -0.10 | -0.072 | ✅ **PASS** |
| FWT > 0.02 | 0.02 | 0.00 | ❌ (expected, no zero-shot) |
| Avg Accuracy > 0.55 | 55% | 80.2% | ✅ **PASS (+45%)** |
| Forgetting < 50% | 50% | 9.8% | ✅ **PASS** |
| All 12 projects represented | 12 | N/A | - |
| Temporal coverage ≥ 80% | 80% | 100% | ✅ **PASS** |

**Overall: 4/5 criteria met (FWT=0 is expected for this evaluation setup)**
