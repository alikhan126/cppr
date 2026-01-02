# Edge Cases Documentation

**Generated**: 2026-01-01 20:05:57
**Story**: CPPR-8B Deep Dive EDA

## Summary

This document catalogs data quality anomalies and edge cases found during EDA.

## Edge Cases Identified

### Duplicates

- **Count**: 0
- **Handling**: N/A - no duplicates found

### Bot Issues

- **Count**: 82,085
- **Handling**: Consider filtering

### Extreme File Count

- **Count**: 1,141
- **Handling**: Cap at 100 files or filter for quality analysis

### Extreme Commit Count

- **Count**: 20
- **Handling**: Cap at 50 commits or filter for quality analysis

### Short Titles

- **Count**: 2,630
- **Handling**: Keep - title may still be informative

### Long Bodies

- **Count**: 1,076
- **Handling**: Truncate to 10k chars for embedding

## Filtering Strategy

For CPPR-12 (Data Preprocessing Pipeline), apply the following filters:

1. **Duplicates**: Remove if any found
2. **Bot issues**: Keep (minimal impact)
3. **Extreme files (>100)**: Cap at 100 or filter
4. **Extreme commits (>50)**: Cap at 50 or filter
5. **Short titles (<3 words)**: Keep with flag
6. **Long bodies (>10k chars)**: Truncate for embedding

## Data Quality Summary

The SEOSS dataset is **HIGH QUALITY** with minimal edge cases.
No systematic data quality issues were identified.
