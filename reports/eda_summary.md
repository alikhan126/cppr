# SEOSS Dataset EDA Summary

**Generated**: 2026-01-01 19:04:28

## Dataset Overview

| Metric | Value |
|--------|-------|
| Total Issues | 278,563 |
| Total Projects | 33 |
| Date Range | 2001-04-06 to 2017-11-24 |
| Time Span | 16.6 years |

## Class Balance Analysis

| Metric | Value |
|--------|-------|
| Min Issues/Project | 1,060 |
| Max Issues/Project | 39,086 |
| Median Issues/Project | 5,234 |
| Gini Coefficient | 0.479 |
| Imbalance Ratio | 36.9x |
| Top 5 Projects | 44.2% of issues |

**Interpretation**: Gini coefficient of 0.479 indicates moderate class imbalance. May need stratified sampling or class weighting.

## Code Signal Coverage

| Metric | Value |
|--------|-------|
| Overall Coverage | 45.3% |
| Projects >= 70% | 0/33 |
| Projects >= 50% | 12/33 |
| Median Coverage | 45.0% |
| Coverage Range | 7.7% - 62.1% |

**Status**: ⚠ Below 70% target - consider filtering low-coverage projects

## Code Quality Metrics

| Metric | Value |
|--------|-------|
| Issues with Code | 126,294 |
| Median Commits/Issue | 1.0 |
| Median Files/Issue | 3.0 |

## Drift Events Detected

| Event Type | Count |
|------------|-------|
| Project Emergence | 33 |
| Volume Shifts | 4 |
| Coverage Changes | 7 |
| **Total** | 44 |

See `data/processed/drift_events.json` for full event details.

## Data Quality

| Check | Result |
|-------|--------|
| Duplicate Issues | 0 |
| Missing Titles | 0 |
| Missing Bodies | 19,709 (7.1%) |
| Quality Issues | 1 |

## Recommendations

1. **Class Balancing**: Use stratified sampling or class weights for training
2. **Coverage Filtering**: Consider excluding projects with <50% code coverage
3. **Missing Bodies**: 7.1% missing - use title-only for these
4. **Temporal Splits**: Account for drift events when creating train/test splits
5. **Feature Engineering**: Leverage file paths and commit metadata for CPPR

## Figures Generated

1. `fig01_project_distribution.png` - Issue distribution + Lorenz curve
2. `fig02_issue_types.png` - Issue type breakdown
3. `fig03_temporal_volume.png` - Volume over time
4. `fig04_code_coverage.png` - Coverage analysis
5. `fig05_coverage_heatmap.png` - Coverage by project x year
6. `fig06_code_quality.png` - Files and commits analysis
7. `fig07_drift_timeline.png` - Drift events timeline
