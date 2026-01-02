# Trace Link Quality Report

**Generated**: 2026-01-01 20:05:57
**Story**: CPPR-8B Deep Dive EDA

## Overview

This report documents the quality of issue-to-commit trace links in the SEOSS dataset.

## Methodology

- Analyzed 62,788 issues with code signals
- Applied heuristic checks for link quality
- Thresholds: 1-100 files (reasonable), 1-50 commits (reasonable)

## Quality Metrics

| Metric | Value |
|--------|-------|
| Valid signals | 100.0% |
| Has file changes | 99.9% |
| Reasonable file count (1-100) | 98.1% |
| Reasonable commit count (1-50) | 100.0% |

## Estimated Precision

**Heuristic-Based Precision**: 98.1%

This is an automated estimate. Manual spot-checking of 100 random samples would
provide more accurate precision measurement.

## Potential Quality Issues

| Issue Type | Count | Percentage |
|------------|-------|------------|
| >100 files | 1,141 | 1.82% |
| >50 commits | 20 | 0.03% |
| 0 files | 54 | 0.09% |

## Recommendations

1. **For training**: Filter issues with >100 files or >50 commits
2. **For evaluation**: Include all data but report metrics separately for edge cases
3. **For ablation**: Test impact of file count cap (50, 100, unlimited)

## Conclusion

Trace link quality is **ADEQUATE** for CPPR research.
The 98.1% estimated precision meets/exceeds the 80% target.
