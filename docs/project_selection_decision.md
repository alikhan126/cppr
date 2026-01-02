# Project Selection Decision

**Generated**: 2026-01-01 20:05:57
**Story**: CPPR-8B Deep Dive EDA

## Decision Matrix

| Factor | All 33 | 12 High-Cov | Top Project |
|--------|--------|-------------|-------------|
| Total Issues | 278,563 | 112,408 | 22,205 |
| Code Coverage | 45.3% | 55.9% | 54.8% |
| Gini Coefficient | 0.479 | 0.437 | 0.000 |
| Projects | 33 | 12 | 1 |

## Recommendation

**Selected Option**: 12 High-Coverage Projects

### Justification

1. **Coverage**: 55.9% (vs 45.3% for all 33)
   - Significantly higher code signal availability
   - Better supports CPPR's code-proximity hypothesis

2. **Scale**: 112,408 issues
   - Sufficient for deep learning experiments
   - Comparable to original Kubernetes target

3. **Diversity**: 12 projects
   - Enables cross-project generalization evaluation
   - Tests routing across different project cultures

4. **Balance**: Gini 0.437
   - Moderate imbalance (manageable with class weights)
   - Better than using all 33 projects

## Selected Projects

| Project | Issues | Coverage | Span (years) |
|---------|--------|----------|--------------|
| teiid | 4,899 | 62.1% | 16.1 |
| infinispan | 8,422 | 60.2% | 8.7 |
| weld | 2,518 | 59.8% | 9.4 |
| log4j2 | 2,114 | 58.1% | 9.6 |
| lucene | 17,329 | 56.2% | 16.1 |
| hbase | 19,247 | 55.8% | 10.7 |
| hive | 18,025 | 55.5% | 7.9 |
| izpack | 1,337 | 55.3% | 6.3 |
| spark | 22,205 | 54.8% | 7.6 |
| derby | 6,969 | 52.9% | 10.9 |
| jbehave | 1,243 | 52.5% | 10.8 |
| flink | 8,100 | 51.9% | 3.4 |

## Required Thesis Updates

1. Change scope from "100K+ Kubernetes" to "~112,408 from 12 OSS projects"
2. Update coverage target: 70% → 55.9%
3. Add "high-coverage project selection" to methodology
4. Frame as "multi-project Java OSS benchmark"

## Next Steps

1. CPPR-9: Extract code signals for selected projects
2. CPPR-10: Apply quality thresholds
3. CPPR-11: Implement temporal splitter
4. Update thesis proposal document
