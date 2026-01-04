# Statistical Significance Analysis

**Analysis Date:** 2026-01-04
**CPPR Seeds:** 5
**Replay Seeds:** 5
**Paired Seeds:** 5
**Significance Level:** α = 0.05

## Hypothesis

```
H₀: CPPR accuracy = Random Replay accuracy
H₁: CPPR accuracy > Random Replay accuracy (one-tailed)
```

## Results Summary

| Metric | CPPR (mean ± std) | Replay (mean ± std) | p-value | Significant? |
|--------|------------------|--------------------|---------|--------------|
| Accuracy | 84.32% ± 1.21% | 80.26% ± 1.50% | 0.0004 | Yes ✓ |
| Bwt | -0.0176 ± 0.0220 | -0.0620 ± 0.0283 | 0.0003 | Yes ✓ |
| Forgetting | 4.83% ± 1.10% | 9.39% ± 1.37% | 0.0003 | Yes ✓ |

## Detailed Statistics

### Accuracy

- **CPPR:** 0.8432 (95% CI: [0.8281, 0.8582], n=5)
- **Replay:** 0.8026 (95% CI: [0.7839, 0.8212], n=5)
- **t-statistic:** 9.1944
- **p-value:** 0.0004
- **Effect size (Cohen's d):** 4.1119 (large)

### Bwt

- **CPPR:** -0.0176 (95% CI: [-0.0449, 0.0097], n=5)
- **Replay:** -0.0620 (95% CI: [-0.0971, -0.0268], n=5)
- **t-statistic:** 9.9033
- **p-value:** 0.0003
- **Effect size (Cohen's d):** 4.4289 (large)

### Forgetting

- **CPPR:** 0.0483 (95% CI: [0.0346, 0.0620], n=5)
- **Replay:** 0.0939 (95% CI: [0.0769, 0.1108], n=5)
- **t-statistic:** -9.7999
- **p-value:** 0.0003
- **Effect size (Cohen's d):** -4.3826 (large)

## Conclusion

CPPR shows **statistically significant** improvement over Random Replay (p = 0.0004 < 0.05) with large effect size.
