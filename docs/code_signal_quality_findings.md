# Code Signal Quality Findings: BM25 vs TF-IDF

**CPPR-10: Data Quality Validation Results**
**Date:** January 2, 2026
**Datasets:** SEOSS12 (12 projects, 112K issues) & SEOSS33 (33 projects, 278K issues)

---

## Executive Summary

This report documents the quality validation findings for code signal extraction comparing **BM25** (primary extractor) and **TF-IDF** (ablation baseline) across two dataset configurations.

### Key Findings

| Metric | SEOSS12 BM25 | SEOSS12 TF-IDF | SEOSS33 BM25 |
|--------|--------------|----------------|--------------|
| **Validation** | ✅ PASSED | ❌ FAILED | ✅ PASSED |
| **Total Issues** | 112,408 | 112,408 | 278,563 |
| **Vocabulary** | 78,483 | 78,483 | 192,195 |
| **Empty Vectors** | 5.1% | 64.7% | 4.2% |
| **Avg Files/Issue** | 4.27 | 0.94 | 3.35 |
| **Trace Link Coverage** | 55.8% | 55.8% | 45.3% |

**Recommendations:**
1. ✅ **Use BM25** as the primary code signal extractor
2. ✅ **Use SEOSS12** for thesis (higher trace link coverage, manageable size)
3. ⚠️ **Deprecate TF-IDF** for ablation studies (tokenization issues)

---

## 1. Dataset Comparison: SEOSS12 vs SEOSS33

### Overview

| Metric | SEOSS12 | SEOSS33 | Difference |
|--------|---------|---------|------------|
| **Projects** | 12 | 33 | +21 projects |
| **Total Issues** | 112,408 | 278,563 | +148% |
| **Issues with Links** | 62,734 | 126,232 | +101% |
| **Trace Link Coverage** | 55.8% | 45.3% | **-10.5pp** |
| **Vocabulary Size** | 78,483 | 192,195 | +145% |

### Why SEOSS12 is Preferred

1. **Higher trace link coverage** (55.8% vs 45.3%) — More issues have direct code signals
2. **Manageable vocabulary** (78K vs 192K) — Lower memory footprint
3. **Focused scope** — 12 high-coverage projects selected via EDA (CPPR-8B)
4. **Faster iteration** — 2.5x fewer issues to process

### Project Coverage Analysis

**SEOSS12 Projects (High Coverage):**
- derby, flink, hbase, hive, infinispan, izpack
- jbehave, log4j2, lucene, spark, teiid, weld

**Additional SEOSS33 Projects (Lower Coverage):**
- archiva, axis2, cassandra, drools, errai, groovy
- hadoop, hibernate, hornetq, jboss-transaction-manager
- jbpm, kafka, keycloak, maven, pig, railo
- resteasy, seam2, switchyard, wildfly, zookeeper

---

## 2. SEOSS33 Full Dataset Analysis (BM25)

### Validation Result

```
============================================================
CODE SIGNAL QUALITY VALIDATION REPORT (SEOSS33)
============================================================

✅ Vocabulary size: 192,195 (within acceptable range)
✅ Sparsity: 99.9983% (≥95% threshold)
⚠️ WARN: Fallback median similarity (0.000) below 0.05 - centroid approximation may be weak
⚠️ WARN: 5,338 unexpected empty vectors (4.2% of linked issues) - minor data quality issue

🎉 All quality checks PASSED
```

### Vocabulary Statistics

| Metric | SEOSS12 | SEOSS33 |
|--------|---------|---------|
| Total paths | 78,483 | 192,195 |
| Rare paths (df<5) | 53,507 (68%) | 146,352 (76%) |
| Mean path length | 76.6 chars | 80.5 chars |
| Max directory depth | 17 | 17 |

### Top Paths (SEOSS33)

| Rank | Path | Score |
|------|------|-------|
| 1 | `CHANGES.txt` | 2,691.4 |
| 2 | `pom.xml` | 2,127.4 |
| 3 | `hadoop-mapreduce-project/CHANGES.txt` | 1,018.9 |
| 4 | `hadoop-hdfs-project/hadoop-hdfs/CHANGES.txt` | 975.7 |
| 5 | `solr/CHANGES.txt` | 814.6 |
| 6 | `lucene/CHANGES.txt` | 685.5 |
| 7 | `hadoop-common-project/hadoop-common/CHANGES.txt` | 672.6 |
| 8 | `build.xml` | 605.3 |
| 9 | `hadoop-yarn-project/CHANGES.txt` | 602.6 |
| 10 | `src/changes/changes.xml` | 425.2 |

**Observation:** Hadoop-related paths dominate SEOSS33 due to multiple Hadoop subprojects (hdfs, yarn, mapreduce, common).

### File Extension Distribution (SEOSS33)

| Extension | SEOSS12 | SEOSS33 | Notes |
|-----------|---------|---------|-------|
| `.java` | 52,455 (67%) | 131,108 (68%) | Consistent |
| `.xml` | 4,821 (6%) | 18,036 (9%) | More config files |
| `.scala` | 3,207 (4%) | 3,785 (2%) | Lower % in full set |
| `.groovy` | - | 1,491 (1%) | New in SEOSS33 |
| `.drl` | - | 938 (<1%) | Drools rules files |

### Sparsity Analysis

| Metric | SEOSS12 | SEOSS33 |
|--------|---------|---------|
| Mean Sparsity | 99.9946% | 99.9983% |
| Median Sparsity | 99.9987% | 100.0% |
| NNZ per row (mean) | 4.27 | 3.35 |
| NNZ per row (median) | 1.0 | 0.0 |

**Key Insight:** SEOSS33 has higher sparsity due to larger vocabulary (192K vs 78K paths).

### NNZ Distribution Comparison

| NNZ Range | SEOSS12 | % | SEOSS33 | % |
|-----------|---------|---|---------|---|
| **0** | 52,889 | 47.1% | 157,669 | **56.6%** |
| 1 | 15,061 | 13.4% | 29,492 | 10.6% |
| 2-4 | 23,189 | 20.6% | 49,658 | 17.8% |
| 5-9 | 10,212 | 9.1% | 20,207 | 7.3% |
| 10-19 | 5,596 | 5.0% | 11,184 | 4.0% |
| 20-49 | 3,476 | 3.1% | 6,761 | 2.4% |
| 50-99 | 1,443 | 1.3% | 2,399 | 0.9% |
| 100+ | 542 | 0.5% | 1,193 | 0.4% |

### Coverage Statistics

| Metric | SEOSS12 | SEOSS33 |
|--------|---------|---------|
| Total issues | 112,408 | 278,563 |
| With trace links | 62,734 (55.8%) | 126,232 (45.3%) |
| Using fallbacks | 49,674 (44.2%) | 152,331 (54.7%) |
| Total coverage | 100% | 100% |

### Per-Split Distribution (SEOSS33)

| Split | Count | % of Total |
|-------|-------|------------|
| Train | 160,118 | 57.5% |
| Val | 26,749 | 9.6% |
| Test | 19,147 | 6.9% |
| (No temporal data) | 72,549 | 26.0% |

### Edge Cases

| Metric | SEOSS12 | SEOSS33 |
|--------|---------|---------|
| Empty vectors | 3,215 (5.1%) | 5,338 (4.2%) |
| Single-file issues | 15,061 | 29,492 |
| Long paths (>200 chars) | 0 | 192 |
| Extreme sparsity | 0 | 0 |

---

## 3. BM25 vs TF-IDF Comparison (SEOSS12)

### Critical Finding: TF-IDF Fails Validation

| Metric | BM25 | TF-IDF | Winner |
|--------|------|--------|--------|
| **Validation Status** | ✅ PASSED | ❌ FAILED | BM25 |
| **Empty Vectors** | 3,215 (5.1%) | 40,578 (64.7%) | BM25 |
| **Avg Files/Issue** | 4.27 | 0.94 | BM25 |
| **Sparsity** | 99.99% | 99.998% | Similar |

### Top Paths Ranking Differences

| Rank | BM25 | Score | TF-IDF | Score |
|------|------|-------|--------|-------|
| 1 | `CHANGES.txt` | 921.9 | `pom.xml` | 1060.0 |
| 2 | `pom.xml` | 739.7 | `src/changes/changes.xml` | 842.7 |
| 3 | `solr/CHANGES.txt` | 724.7 | `build.xml` | 275.6 |
| 4 | `lucene/CHANGES.txt` | 639.5 | `parent/pom.xml` | 274.8 |
| 5 | `src/changes/changes.xml` | 389.0 | `docs/configuration.md` | 201.1 |

**Observations:**
- BM25 emphasizes changelog files due to length normalization
- TF-IDF favors build configuration files
- Both identify similar high-importance files, just ranked differently

### NNZ Distribution Comparison

```
BM25 NNZ Distribution (SEOSS12):
0    ██████████████████████████████████████████████ 47.1%
1-4  ██████████████████████████████████ 34.0%
5+   ██████████████████ 18.9%

TF-IDF NNZ Distribution (SEOSS12):
0    ████████████████████████████████████████████████████████████████████████████████ 80.3%
1-4  ████████████████ 16.1%
5+   ████ 3.6%
```

### Why TF-IDF Fails

1. **Tokenization issues** — sklearn's tokenizer may not match file paths correctly
2. **Sublinear TF** — Rare terms get suppressed too aggressively
3. **L2 normalization** — Near-zero values become exactly zero
4. **Result:** 80% of issues have completely empty code signal vectors

---

## 4. Fallback Centroid Quality

Both datasets show weak fallback centroid similarity:

| Metric | SEOSS12 | SEOSS33 |
|--------|---------|---------|
| Sample size | 468 | 472 |
| Median similarity | 0.000 | 0.000 |
| Mean similarity | 0.009 | 0.007 |
| 90th percentile | 0.016 | 0.000 |

### Per-Project Fallback Quality (SEOSS33 Top 10)

| Project | Mean Similarity | Count |
|---------|-----------------|-------|
| hadoop | 0.046 | 9 |
| zookeeper | 0.027 | 9 |
| hive | 0.027 | 14 |
| flink | 0.023 | 12 |
| jboss-txn-mgr | 0.020 | 22 |
| lucene | 0.016 | 14 |
| weld | 0.014 | 14 |
| cassandra | 0.010 | 15 |
| pig | 0.010 | 14 |
| spark | 0.010 | 15 |

**Conclusion:** Project centroids are not effective proxies for individual issue code signals. Consider alternative fallback strategies.

---

## 5. Recommendations

### Dataset Selection

| Use Case | Recommendation | Reason |
|----------|----------------|--------|
| **Thesis experiments** | SEOSS12 | Higher coverage (55.8%), manageable size |
| **Full-scale evaluation** | SEOSS33 | More projects, generalizable |
| **Ablation studies** | SEOSS12 | Faster iteration |

### Extractor Selection

| Scenario | Recommendation |
|----------|----------------|
| **Primary extractor** | BM25 (k1=1.5, b=0.75) |
| **Ablation baseline** | BM25 with different k1/b values |
| **TF-IDF** | Not recommended (64.7% empty vectors) |

### Immediate Actions

1. ✅ **Use BM25 as primary extractor** — Both datasets validate successfully
2. ⚠️ **Investigate TF-IDF tokenization** — Fix before using for ablation
3. 🔍 **Review empty vectors** — 4-5% of linked issues have empty signals
4. 💡 **Improve fallback strategy** — Current centroids show ~0% similarity

### Future Improvements

1. **Path normalization** — Reduce vocabulary by normalizing common prefixes
2. **Minimum document frequency** — Filter paths appearing in <5 issues
3. **Hybrid signals** — Combine sparse BM25 with dense embeddings
4. **Alternative fallbacks** — Use text embeddings instead of path centroids

---

## 6. Summary Statistics

### Final Comparison Table

| Metric | SEOSS12 BM25 | SEOSS33 BM25 | SEOSS12 TF-IDF |
|--------|--------------|--------------|----------------|
| **Validation** | ✅ PASS | ✅ PASS | ❌ FAIL |
| **Issues** | 112,408 | 278,563 | 112,408 |
| **Vocabulary** | 78,483 | 192,195 | 78,483 |
| **Trace Links** | 55.8% | 45.3% | 55.8% |
| **Empty Vectors** | 5.1% | 4.2% | 64.7% |
| **Avg NNZ/Issue** | 4.27 | 3.35 | 0.94 |
| **Usable Issues** | 59,519 | 120,894 | 22,156 |

### Conclusion

**BM25 is the clear winner** for code signal extraction across both dataset configurations:

- ✅ Passes validation on both SEOSS12 and SEOSS33
- ✅ Captures 4-5x more file references per issue than TF-IDF
- ✅ Only 4-5% empty vectors vs 65% for TF-IDF
- ✅ Consistent performance across 12 and 33 projects

**SEOSS12 is recommended for thesis work** due to:
- Higher trace link coverage (55.8% vs 45.3%)
- Smaller vocabulary (78K vs 192K paths)
- Faster experimentation cycle
- Focused on high-quality projects

---

## Appendix: Validation Outputs

### SEOSS12 BM25

```
✅ Vocabulary size: 78,483 (within acceptable range)
✅ Sparsity: 99.9946% (≥95% threshold)
⚠️ WARN: Fallback median similarity (0.000) below 0.05
⚠️ WARN: 3,215 unexpected empty vectors (5.1% of linked issues)
🎉 All quality checks PASSED
```

### SEOSS33 BM25

```
✅ Vocabulary size: 192,195 (within acceptable range)
✅ Sparsity: 99.9983% (≥95% threshold)
⚠️ WARN: Fallback median similarity (0.000) below 0.05
⚠️ WARN: 5,338 unexpected empty vectors (4.2% of linked issues)
🎉 All quality checks PASSED
```

### SEOSS12 TF-IDF

```
✅ Vocabulary size: 78,483 (within acceptable range)
✅ Sparsity: 99.9988% (≥95% threshold)
⚠️ WARN: Fallback median similarity (0.000) below 0.05
❌ FAIL: 40,578 unexpected empty vectors (64.7% of linked issues)
⚠️ Some quality checks FAILED - review required
```

---

*Report generated by CPPR-10 validation pipeline*
*Last updated: January 2, 2026*
