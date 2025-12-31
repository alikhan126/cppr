# GitHub Issues Scraping Report

**Project:** CPPR - Code-change Priority Prediction & Routing
**Date:** December 31, 2025
**Status:** 🔴 Deprecated - Moving to SEOSS 33 Dataset

> **Decision:** After evaluating the limitations of scraping Kubernetes issues (see below),
> we decided to use the **SEOSS 33 Dataset** instead. This dataset provides pre-built
> trace links between issues, commits, and code - exactly what we need for CPPR.
>
> See: [SEOSS 33 on Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/PDDZ4Q)

---

## 📋 Executive Summary

This report documents our efforts to scrape GitHub issues from the Kubernetes ecosystem for training a multi-label classification model. Our initial goal was to collect **100,000+ issues** with SIG (Special Interest Group) labels for supervised learning.

### Key Findings

| Metric | Expected | Actual | Gap |
|--------|----------|--------|-----|
| Issues from k/k repo | 100,000+ | ~15-20K | 80-85% |
| Issues with SIG labels | 100,000+ | ~7,700 | 92% |
| Real issues (not PRs) | 100,000+ | ~25-30K | 70-75% |

**Root Cause:** GitHub's Issues API returns both Issues and Pull Requests in the same endpoint. Kubernetes has ~80% PRs, meaning only ~20% of items are actual issues.

---

## 🔍 What We Did

### Phase 1: Initial Scraper Implementation (CPPR-7)

We built a robust GitHub Issues Scraper with the following features:

```
src/cppr/data/scraper.py
├── GitHubIssuesScraper class
├── Rate limit handling (5000 req/hour with token)
├── Checkpoint/resume capability
├── Progress bar with real-time stats
├── Data validation and filtering
└── SIG label extraction
```

**Scraper Capabilities:**
- ✅ Automatic rate limit detection and waiting
- ✅ Checkpoint saves every 1000 issues
- ✅ Resume from interruption
- ✅ Filter bot authors
- ✅ Filter excluded labels (lifecycle/rotten, triage/duplicate)
- ✅ Minimum word count validation
- ✅ SIG label extraction for Kubernetes

### Phase 2: First Scraping Attempt

**Configuration:**
- Repository: `kubernetes/kubernetes`
- State: `all` (open + closed)
- Filter: Require SIG labels (`require_sig_label=True`)

**Results (Run 1 - With SIG Filter):**

```
==================================================
📊 SCRAPING SUMMARY
==================================================
Repository:           kubernetes/kubernetes
Issues collected:     7,697
Total fetched:        18,932
API calls made:       1,357
Rate limit waits:     1

Filtered out:
  - No SIG label:     9,086 (48%)
  - Too short:        83
  - Bot authors:      0
  - Excluded labels:  2,066

Unique SIG labels:    25
==================================================
```

### Phase 3: Analysis & Adjustments

We discovered that the "102K issues" estimate was incorrect because:

1. **GitHub's `open_issues_count` includes Pull Requests**
2. **The Issues API endpoint returns both Issues and PRs**
3. **Kubernetes has ~80% PRs, only ~20% actual issues**

**Adjusted Configuration:**
- Disabled SIG filter (`require_sig_label=False`)
- Added `--no-sig-filter` CLI flag
- Re-ran scraper to collect ALL issues

---

## 📊 Data Analysis

### SIG Label Distribution (from 7,697 issues)

| SIG Label | Count | Percentage |
|-----------|-------|------------|
| node | 2,263 | 29.4% |
| api-machinery | 2,040 | 26.5% |
| cluster-lifecycle | 817 | 10.6% |
| network | 732 | 9.5% |
| storage | 513 | 6.7% |
| apps | 370 | 4.8% |
| scalability | 318 | 4.1% |
| cli | 292 | 3.8% |
| scheduling | 271 | 3.5% |
| autoscaling | 184 | 2.4% |
| auth | 178 | 2.3% |
| testing | 133 | 1.7% |
| multicluster | 107 | 1.4% |
| release | 79 | 1.0% |
| contributor-experience | 69 | 0.9% |
| docs | 69 | 0.9% |
| instrumentation | 57 | 0.7% |
| architecture | 41 | 0.5% |
| service-catalog | 30 | 0.4% |
| windows | 24 | 0.3% |
| cloud-provider | 13 | 0.2% |
| security | 9 | 0.1% |
| etcd | 8 | 0.1% |
| k8s-infra | 2 | 0.0% |
| ui | 1 | 0.0% |

**Observations:**
- **Class imbalance:** Top 2 SIGs (node, api-machinery) represent 56% of data
- **Long tail:** 10 SIGs have fewer than 100 samples each
- **Multi-label:** 11% of issues have 2+ SIG labels

### Other Available Labels

Beyond SIG labels, Kubernetes issues have:

| Label Type | Examples | Count |
|------------|----------|-------|
| `kind/*` | bug, feature, documentation | ~3K |
| `area/*` | kubectl, kubelet, api | ~2K |
| `priority/*` | critical, important | ~1K |

---

## ⚠️ Limitations Discovered

### 1. GitHub REST API Limitations

| Limitation | Impact |
|------------|--------|
| Issues API returns both Issues + PRs | Only ~20% are actual issues |
| Pagination depth limits | May not reach all 135K items |
| Rate limit: 5000/hour | Multi-day scraping required |

### 2. Kubernetes Repository Structure

| Issue Type | Count | Percentage |
|------------|-------|------------|
| Pull Requests | ~110K | ~80% |
| Actual Issues | ~25K | ~20% |
| Issues with SIG labels | ~8K | ~6% |

### 3. Data Quality Issues

- **Early issues (2014-2016):** Often lack SIG labels
- **Bot-generated issues:** Filtered but still present in API
- **Stale issues:** Many marked `lifecycle/rotten`
- **Duplicates:** Some marked `triage/duplicate`

---

## 🚀 Solutions Implemented

### Solution 1: Remove SIG Filter

Changed default configuration:
```python
# Before
require_sig_label: bool = True

# After
require_sig_label: bool = False
```

**Expected improvement:** 7.7K → ~15-20K issues

### Solution 2: Multi-Repository Scraping

Created `make scrape-ecosystem` to scrape 12+ repositories:

| Repository | Est. Issues |
|------------|-------------|
| kubernetes/kubernetes | ~20K |
| kubernetes/website | ~5K |
| kubernetes/minikube | ~4K |
| kubernetes/test-infra | ~3K |
| kubernetes/kops | ~3K |
| kubernetes/enhancements | ~2K |
| istio/istio | ~10K |
| prometheus/prometheus | ~5K |
| etcd-io/etcd | ~5K |
| helm/helm | ~3K |
| + 5 more repos | ~10K |
| **Total** | **~70-80K** |

### Solution 3: Merge Tool

Added `make merge-issues` to combine all scraped data:
```bash
# Scrape all repos
make scrape-ecosystem

# Merge into single dataset
make merge-issues
# Output: data/raw/all_issues.json
```

---

## 📈 Current Scraping Status

**Active Run (December 31, 2025):**

```
📥 Starting scrape of kubernetes/kubernetes
   Output: data/raw/kubernetes_issues.json
   State filter: all
   ✅ Token loaded
   Rate limit: 5000/5000 requests/hour
📊 Total issues in repo (estimate): 102,542
📊 Target to download: 102,542

Issues [4096/102542] Rate: 4741/5000 [03:50<1:51:38]
```

**Progress:**
- ~1,000 issues/minute collection rate
- ~16 valid issues per 100 API items (rest are PRs)
- Estimated completion: ~2 hours for main repo

---

## 🎯 Recommendations

### For Thesis Dataset (Minimum Viable)

| Option | Dataset Size | Effort | Recommendation |
|--------|-------------|--------|----------------|
| Single repo + SIG filter | 7.7K | Done ✅ | Sufficient for proof-of-concept |
| Single repo - no filter | 15-20K | Hours | Better for baseline |
| Multi-repo ecosystem | 70-80K | Days | **Recommended for thesis** |
| + CNCF projects | 100K+ | Week | Best for publication |

### Model Training Considerations

1. **Class Imbalance:** Use weighted loss or oversampling for rare SIGs
2. **Multi-label:** Some issues have 2+ SIGs (11% of data)
3. **Alternative Labels:** Consider `area/*` or `kind/*` as targets
4. **Semi-supervised:** Use 7.7K labeled to bootstrap labels for unlabeled

### Alternative Data Sources

| Source | Pros | Cons |
|--------|------|------|
| GitHub GraphQL API | More efficient | Different rate limits |
| GitHub Archive (BigQuery) | Historical data | Requires GCP |
| GH Torrent | Pre-scraped data | May be outdated |
| Direct DB access | Complete data | Not publicly available |

---

## 📁 Files Created

```
cppr/
├── src/cppr/data/
│   ├── scraper.py          # Main scraper implementation
│   └── __main__.py          # CLI entry point
├── configs/
│   └── repos.yaml           # Multi-repo configuration
├── data/raw/
│   └── kubernetes_issues.json  # Scraped data (in progress)
├── Makefile                 # Added scrape commands
└── docs/
    ├── DATA_SCRAPING_GUIDE.md
    └── SCRAPING_REPORT.md   # This report
```

---

## 📚 References

- [GitHub REST API - Issues](https://docs.github.com/en/rest/issues)
- [GitHub Rate Limiting](https://docs.github.com/en/rest/rate-limit)
- [Kubernetes SIG List](https://github.com/kubernetes/community/blob/master/sig-list.md)
- [Kubernetes Issue Triage](https://www.kubernetes.dev/docs/guide/issue-triage/)

---

## 📝 Appendix: Scraper CLI Usage

```bash
# Basic usage
uv run python -m cppr.data.scraper \
    --repo kubernetes/kubernetes \
    --output data/raw/kubernetes_issues.json

# With options
uv run python -m cppr.data.scraper \
    --repo kubernetes/kubernetes \
    --output data/raw/k8s.json \
    --state all \
    --no-sig-filter \
    --min-words 10 \
    --checkpoint-every 1000 \
    --limit 10000

# Dry run (100 issues)
uv run python -m cppr.data.scraper \
    --repo kubernetes/kubernetes \
    --output data/test/sample.json \
    --dry-run

# Makefile shortcuts
make scrape              # Main repo
make scrape-dry-run      # Test with 100 issues
make scrape-ecosystem    # All repos
make merge-issues        # Combine datasets
```

---

*Report generated: December 31, 2025*
*Next update: After ecosystem scraping completes*
