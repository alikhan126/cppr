# Kubernetes Viability Assessment

**Generated**: 2026-01-01 20:05:57
**Story**: CPPR-8B Deep Dive EDA

## Summary

**Finding: Kubernetes is NOT in the SEOSS dataset.**

SEOSS contains 33 Java/JVM projects from the Apache and JBoss ecosystems.
Kubernetes (a Go project) is not included.

## Original Proposal

The thesis proposal targeted:
- 100K+ Kubernetes issues
- SIG-based team labels
- 7.7K issues from initial scraping attempt

## SEOSS Alternative

SEOSS provides a viable alternative:
- 278,563 total issues
- 112,408 issues in high-coverage subset
- 33 Java projects (12 selected for high coverage)
- Pre-extracted issue-to-commit trace links

## Comparison

| Factor | Kubernetes (Proposed) | SEOSS 12-Project |
|--------|----------------------|------------------|
| Issues | 100K+ (planned) | 112,408 |
| Coverage | Unknown | 55.9% |
| Labels | SIG/* | Project (100%) |
| Language | Go | Java |
| Trace Links | Needed extraction | Pre-extracted ✓ |

## Recommendation

**Pivot to SEOSS multi-project benchmark.**

Advantages:
1. Pre-extracted trace links save weeks of engineering
2. Higher coverage than initial K8s scraping (7.1K issues, many without links)
3. Multi-project enables generalization testing
4. Established research dataset (used in prior work)

## Required Updates

1. Update thesis title/scope to reflect Java OSS focus
2. Change "Kubernetes-specific" claims to "multi-project OSS"
3. Add SEOSS citation and data description
4. Acknowledge Java-specific findings may not generalize to Go/other languages
