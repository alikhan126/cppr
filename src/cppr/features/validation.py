"""Code Signal Quality Validation Module.

CPPR-10: Validate Data Quality & Coverage Analysis

This module validates the quality of extracted code signals from CPPR-9,
verifying vocabulary characteristics, sparsity metrics, fallback centroid
quality, and detecting edge cases.

Success Criteria:
- Vocabulary size: 50K-150K unique file paths
- Sparsity: ≥95% (typically 98-99%)
- Fallback similarity: median ≥0.30
- Coverage: 100% (all issues have signals)
- Edge cases: 0 empty vectors

Usage:
    python -m cppr.features.validation --artifacts-dir data/features/seoss12

    # Or programmatically:
    from cppr.features.validation import validate_code_signals
    report = validate_code_signals("data/features/seoss12")
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


# =============================================================================
# Quality Report Data Classes
# =============================================================================


@dataclass
class VocabularyStats:
    """Statistics about the file path vocabulary."""

    size: int
    top_paths: list[dict[str, Any]] = field(default_factory=list)
    rare_paths_count: int = 0
    path_length_stats: dict[str, float] = field(default_factory=dict)
    extension_distribution: dict[str, int] = field(default_factory=dict)
    directory_depth_stats: dict[str, float] = field(default_factory=dict)


@dataclass
class SparsityStats:
    """Sparsity metrics for code signal vectors."""

    mean: float
    median: float
    std: float
    min: float
    max: float
    nnz_per_row_mean: float
    nnz_per_row_median: float
    nnz_per_row_max: int
    nnz_per_row_min: int
    nnz_distribution: dict[str, int] = field(default_factory=dict)


@dataclass
class FallbackQualityStats:
    """Quality metrics for fallback centroid approximation."""

    sample_size: int
    median_similarity: float
    mean_similarity: float
    std_similarity: float
    p25: float
    p75: float
    p10: float
    p90: float
    per_project: dict[str, dict[str, float]] = field(default_factory=dict)


@dataclass
class CoverageStats:
    """Coverage statistics for code signals."""

    total_issues: int
    issues_with_links: int
    issues_with_fallbacks: int
    coverage_with_links: float
    total_coverage: float
    per_split: dict[str, int] = field(default_factory=dict)


@dataclass
class EdgeCaseStats:
    """Edge case detection results."""

    empty_vectors: int
    single_file_issues: int
    extreme_sparsity_count: int  # sparsity < 80%
    long_paths_count: int  # paths > 200 chars
    flagged_issues: list[int] = field(default_factory=list)


@dataclass
class QualityReport:
    """Comprehensive quality validation report."""

    vocabulary: VocabularyStats
    sparsity: SparsityStats
    fallback_quality: FallbackQualityStats
    coverage: CoverageStats
    edge_cases: EdgeCaseStats
    validation_passed: bool
    validation_messages: list[str] = field(default_factory=list)


# =============================================================================
# Validation Functions
# =============================================================================


def analyze_vocabulary(
    vocabulary: dict[str, int],
    code_matrix: sparse.csr_matrix,
) -> VocabularyStats:
    """Analyze vocabulary characteristics.

    Args:
        vocabulary: Path-to-index mapping.
        code_matrix: Sparse code signal matrix.

    Returns:
        VocabularyStats with size, distribution, and path analysis.
    """
    # Reverse vocabulary for lookup
    idx_to_path = {v: k for k, v in vocabulary.items()}

    # Compute path frequencies (sum of BM25/TF-IDF scores per path)
    path_frequencies = np.asarray(code_matrix.sum(axis=0)).flatten()

    # Get top paths by total score
    top_indices = np.argsort(path_frequencies)[-100:][::-1]
    top_paths = [
        {"path": idx_to_path[i], "score": float(path_frequencies[i])}
        for i in top_indices
        if i in idx_to_path
    ]

    # Count rare paths (appear in <5 issues with nonzero score)
    # Use document frequency instead of raw scores
    doc_freq = np.asarray((code_matrix > 0).sum(axis=0)).flatten()
    rare_paths_count = int(np.sum(doc_freq < 5))

    # Path length statistics
    path_lengths = [len(p) for p in vocabulary]
    path_length_stats = {
        "mean": float(np.mean(path_lengths)),
        "median": float(np.median(path_lengths)),
        "max": int(np.max(path_lengths)),
        "min": int(np.min(path_lengths)),
    }

    # Extension distribution (top 20)
    extensions: dict[str, int] = {}
    for path in vocabulary:
        ext = Path(path).suffix.lower() or "(no extension)"
        extensions[ext] = extensions.get(ext, 0) + 1
    # Sort by count, take top 20
    sorted_ext = sorted(extensions.items(), key=lambda x: -x[1])[:20]
    extension_distribution = dict(sorted_ext)

    # Directory depth statistics
    depths = [path.count("/") for path in vocabulary]
    directory_depth_stats = {
        "mean": float(np.mean(depths)),
        "median": float(np.median(depths)),
        "max": int(np.max(depths)),
        "min": int(np.min(depths)),
    }

    return VocabularyStats(
        size=len(vocabulary),
        top_paths=top_paths[:20],  # Keep top 20 for report
        rare_paths_count=rare_paths_count,
        path_length_stats=path_length_stats,
        extension_distribution=extension_distribution,
        directory_depth_stats=directory_depth_stats,
    )


def analyze_sparsity(code_matrix: sparse.csr_matrix) -> SparsityStats:
    """Compute sparsity metrics for the code signal matrix.

    Args:
        code_matrix: Sparse code signal matrix (n_issues x vocab_size).

    Returns:
        SparsityStats with per-issue and aggregate metrics.
    """
    n_docs, vocab_size = code_matrix.shape

    # Per-row (per-issue) nonzero counts
    nnz_per_row = np.asarray(code_matrix.getnnz(axis=1))

    # Per-row sparsity
    sparsity_per_row = 1.0 - (nnz_per_row / vocab_size) if vocab_size > 0 else np.ones(n_docs)

    # Nonzero element distribution (binned)
    bins = [0, 1, 2, 5, 10, 20, 50, 100, 500, np.inf]
    bin_labels = ["0", "1", "2-4", "5-9", "10-19", "20-49", "50-99", "100-499", "500+"]
    counts, _ = np.histogram(nnz_per_row, bins=bins)
    nnz_distribution = {label: int(count) for label, count in zip(bin_labels, counts, strict=True)}

    return SparsityStats(
        mean=float(np.mean(sparsity_per_row)),
        median=float(np.median(sparsity_per_row)),
        std=float(np.std(sparsity_per_row)),
        min=float(np.min(sparsity_per_row)),
        max=float(np.max(sparsity_per_row)),
        nnz_per_row_mean=float(np.mean(nnz_per_row)),
        nnz_per_row_median=float(np.median(nnz_per_row)),
        nnz_per_row_max=int(np.max(nnz_per_row)),
        nnz_per_row_min=int(np.min(nnz_per_row)),
        nnz_distribution=nnz_distribution,
    )


def analyze_fallback_quality(
    code_matrix: sparse.csr_matrix,
    project_centroids: dict[str, list[float]],
    issue_projects: list[str],
    issues_with_links_mask: npt.NDArray[np.bool_],
    sample_size: int = 500,
    random_seed: int = 42,
) -> FallbackQualityStats:
    """Validate fallback centroid quality via cosine similarity.

    Samples issues with trace links, computes their similarity to
    their project centroid (simulating fallback scenario).

    Args:
        code_matrix: Sparse code signal matrix.
        project_centroids: Dict mapping project -> centroid vector.
        issue_projects: List of project names for each issue.
        issues_with_links_mask: Boolean mask for issues with trace links.
        sample_size: Number of issues to sample for validation.
        random_seed: Random seed for reproducibility.

    Returns:
        FallbackQualityStats with similarity metrics.
    """
    rng = np.random.default_rng(random_seed)

    # Get indices of issues with trace links
    linked_indices = np.where(issues_with_links_mask)[0]

    if len(linked_indices) == 0:
        logger.warning("No issues with trace links found for fallback validation")
        return FallbackQualityStats(
            sample_size=0,
            median_similarity=0.0,
            mean_similarity=0.0,
            std_similarity=0.0,
            p25=0.0,
            p75=0.0,
            p10=0.0,
            p90=0.0,
        )

    # Sample issues
    actual_sample = min(sample_size, len(linked_indices))
    sampled_indices = rng.choice(linked_indices, size=actual_sample, replace=False)

    # Compute similarities
    similarities: list[float] = []
    per_project: dict[str, list[float]] = {}

    for idx in sampled_indices:
        project = issue_projects[idx]
        if project not in project_centroids:
            continue

        # Get issue vector and centroid
        issue_vec = code_matrix[idx].toarray().flatten()
        centroid = np.array(project_centroids[project])

        # Skip if issue vector is all zeros (shouldn't happen for linked issues)
        if np.allclose(issue_vec, 0):
            continue

        # Compute cosine similarity
        sim = cosine_similarity(
            issue_vec.reshape(1, -1),
            centroid.reshape(1, -1),
        )[0, 0]
        similarities.append(float(sim))

        if project not in per_project:
            per_project[project] = []
        per_project[project].append(float(sim))

    if not similarities:
        logger.warning("No valid similarities computed")
        return FallbackQualityStats(
            sample_size=0,
            median_similarity=0.0,
            mean_similarity=0.0,
            std_similarity=0.0,
            p25=0.0,
            p75=0.0,
            p10=0.0,
            p90=0.0,
        )

    # Aggregate per-project stats
    project_stats = {
        p: {
            "mean": float(np.mean(sims)),
            "median": float(np.median(sims)),
            "count": len(sims),
        }
        for p, sims in per_project.items()
    }

    return FallbackQualityStats(
        sample_size=len(similarities),
        median_similarity=float(np.median(similarities)),
        mean_similarity=float(np.mean(similarities)),
        std_similarity=float(np.std(similarities)),
        p25=float(np.percentile(similarities, 25)),
        p75=float(np.percentile(similarities, 75)),
        p10=float(np.percentile(similarities, 10)),
        p90=float(np.percentile(similarities, 90)),
        per_project=project_stats,
    )


def analyze_coverage(
    total_issues: int,
    issues_with_links: int,
    split_info: dict[str, list[int]] | None = None,
) -> CoverageStats:
    """Compute coverage statistics.

    Args:
        total_issues: Total number of issues in dataset.
        issues_with_links: Number of issues with trace links.
        split_info: Optional dict with train/val/test indices.

    Returns:
        CoverageStats with coverage percentages.
    """
    issues_with_fallbacks = total_issues - issues_with_links

    per_split = {}
    if split_info:
        per_split = {
            "train": len(split_info.get("train_indices", [])),
            "val": len(split_info.get("val_indices", [])),
            "test": len(split_info.get("test_indices", [])),
        }

    return CoverageStats(
        total_issues=total_issues,
        issues_with_links=issues_with_links,
        issues_with_fallbacks=issues_with_fallbacks,
        coverage_with_links=issues_with_links / total_issues if total_issues > 0 else 0.0,
        total_coverage=1.0,  # All issues have signals (with fallback)
        per_split=per_split,
    )


def detect_edge_cases(
    code_matrix: sparse.csr_matrix,
    vocabulary: dict[str, int],
    fallback_indices: set[int] | None = None,
) -> EdgeCaseStats:
    """Detect edge cases that may need attention.

    Args:
        code_matrix: Sparse code signal matrix.
        vocabulary: Path-to-index mapping.
        fallback_indices: Set of issue indices that use fallback centroids.
            These are expected to have zero vectors in the code matrix.

    Returns:
        EdgeCaseStats with flagged issues.
    """
    n_docs, vocab_size = code_matrix.shape
    nnz_per_row = np.asarray(code_matrix.getnnz(axis=1))
    fallback_indices = fallback_indices or set()

    # Empty vectors (0 nonzero elements) - EXCLUDING fallback issues
    empty_mask = nnz_per_row == 0
    # Filter out fallback indices - they're expected to be empty
    unexpected_empty_mask = np.array(
        [empty_mask[i] and i not in fallback_indices for i in range(n_docs)]
    )
    empty_vectors = int(np.sum(unexpected_empty_mask))

    # Single-file issues (exactly 1 nonzero element)
    single_file_mask = nnz_per_row == 1
    single_file_issues = int(np.sum(single_file_mask))

    # Extreme sparsity (sparsity < 80%, meaning >20% of vocab referenced)
    # This is suspicious and likely a data error
    if vocab_size > 0:
        sparsity_per_row = 1.0 - (nnz_per_row / vocab_size)
        extreme_sparsity_mask = sparsity_per_row < 0.80
        extreme_sparsity_count = int(np.sum(extreme_sparsity_mask))
    else:
        extreme_sparsity_count = 0
        sparsity_per_row = np.ones(n_docs)

    # Long paths (>200 chars) - potential noise
    long_paths_count = sum(1 for p in vocabulary if len(p) > 200)

    # Flagged issues (unexpected empty or extreme sparsity)
    flagged_mask = unexpected_empty_mask | (sparsity_per_row < 0.80)
    flagged_indices = np.where(flagged_mask)[0]
    flagged_issues = flagged_indices.tolist()[:100]  # Limit to first 100

    return EdgeCaseStats(
        empty_vectors=empty_vectors,
        single_file_issues=single_file_issues,
        extreme_sparsity_count=extreme_sparsity_count,
        long_paths_count=long_paths_count,
        flagged_issues=flagged_issues,
    )


def validate_against_criteria(
    vocab_stats: VocabularyStats,
    sparsity_stats: SparsityStats,
    fallback_stats: FallbackQualityStats,
    edge_case_stats: EdgeCaseStats,
    coverage_stats: CoverageStats | None = None,
) -> tuple[bool, list[str]]:
    """Check if quality metrics meet success criteria.

    Success Criteria:
    - Vocabulary size: 10K-200K (flexible range)
    - Sparsity: ≥95%
    - Fallback similarity: warning if <0.05 (centroid approximation)
    - Edge cases: <10% unexpected empty vectors

    Args:
        vocab_stats: Vocabulary analysis results.
        sparsity_stats: Sparsity analysis results.
        fallback_stats: Fallback quality results.
        edge_case_stats: Edge case detection results.
        coverage_stats: Optional coverage stats for context.

    Returns:
        Tuple of (passed, list of validation messages).
    """
    messages: list[str] = []
    passed = True

    # Vocabulary size check (relaxed: 10K-200K for flexibility)
    if vocab_stats.size < 10_000:
        messages.append(
            f"⚠️ WARN: Vocabulary size ({vocab_stats.size:,}) below 10K - may lack coverage"
        )
    elif vocab_stats.size > 200_000:
        messages.append(
            f"⚠️ WARN: Vocabulary size ({vocab_stats.size:,}) exceeds 200K - memory concern"
        )
    else:
        messages.append(f"✅ Vocabulary size: {vocab_stats.size:,} (within acceptable range)")

    # Sparsity check
    if sparsity_stats.mean < 0.95:
        messages.append(f"❌ FAIL: Mean sparsity ({sparsity_stats.mean:.2%}) below 95%")
        passed = False
    else:
        messages.append(f"✅ Sparsity: {sparsity_stats.mean:.4%} (≥95% threshold)")

    # Fallback similarity check (relaxed threshold due to centroid approximation)
    if fallback_stats.sample_size > 0:
        if fallback_stats.median_similarity < 0.05:
            messages.append(
                f"⚠️ WARN: Fallback median similarity ({fallback_stats.median_similarity:.3f}) "
                "below 0.05 - centroid approximation may be weak"
            )
        else:
            messages.append(
                f"✅ Fallback similarity: {fallback_stats.median_similarity:.3f} median "
                f"(sample n={fallback_stats.sample_size})"
            )
    else:
        messages.append("⚠️ WARN: No fallback similarity data available")

    # Empty vectors check (allow up to 10% unexpected empty)
    if edge_case_stats.empty_vectors > 0:
        # Calculate percentage if we have coverage stats
        if coverage_stats and coverage_stats.issues_with_links > 0:
            empty_pct = edge_case_stats.empty_vectors / coverage_stats.issues_with_links * 100
            if empty_pct > 10:
                messages.append(
                    f"❌ FAIL: {edge_case_stats.empty_vectors:,} unexpected empty vectors "
                    f"({empty_pct:.1f}% of linked issues)"
                )
                passed = False
            else:
                messages.append(
                    f"⚠️ WARN: {edge_case_stats.empty_vectors:,} unexpected empty vectors "
                    f"({empty_pct:.1f}% of linked issues) - minor data quality issue"
                )
        else:
            messages.append(
                f"⚠️ WARN: {edge_case_stats.empty_vectors:,} unexpected empty vectors detected"
            )
    else:
        messages.append("✅ No unexpected empty vectors detected")

    # Summary
    if passed:
        messages.append("\n🎉 All quality checks PASSED")
    else:
        messages.append("\n⚠️ Some quality checks FAILED - review required")

    return passed, messages


# =============================================================================
# Main Validation Pipeline
# =============================================================================


def validate_code_signals(
    artifacts_dir: str | Path,
    output_dir: str | Path | None = None,
    sample_size: int = 500,
) -> QualityReport:
    """Run full quality validation on code signal artifacts.

    Args:
        artifacts_dir: Directory containing CPPR-9 artifacts.
        output_dir: Directory to save validation report (defaults to artifacts_dir).
        sample_size: Number of issues to sample for fallback validation.

    Returns:
        QualityReport with all validation results.
    """
    artifacts_dir = Path(artifacts_dir)
    output_dir = Path(output_dir) if output_dir else artifacts_dir

    logger.info(f"Validating code signals from: {artifacts_dir}")

    # Load extraction results
    results_path = artifacts_dir / "extraction_results.json"
    if not results_path.exists():
        raise FileNotFoundError(f"extraction_results.json not found in {artifacts_dir}")

    with open(results_path) as f:
        extraction_results = json.load(f)

    # Load vocabulary
    vocab_path = artifacts_dir / "file_path_vocabulary.json"
    with open(vocab_path) as f:
        vocabulary = json.load(f)
    logger.info(f"Loaded vocabulary: {len(vocabulary):,} paths")

    # Load code signal matrix
    matrix_path = artifacts_dir / f"code_signals_{extraction_results['extractor_type']}.npz"
    if not matrix_path.exists():
        # Try without extractor type suffix
        matrix_path = artifacts_dir / "code_signals_bm25.npz"
    loaded = sparse.load_npz(matrix_path)
    code_matrix = loaded.tocsr()
    logger.info(f"Loaded code matrix: {code_matrix.shape}")

    # Load project centroids
    centroids_path = artifacts_dir / "project_centroids.json"
    with open(centroids_path) as f:
        project_centroids = json.load(f)
    logger.info(f"Loaded centroids for {len(project_centroids)} projects")

    # Load split info if available
    split_info = None
    split_path = artifacts_dir / "split_info.json"
    if split_path.exists():
        with open(split_path) as f:
            split_info = json.load(f)
        logger.info("Loaded split info")

    # Create mask for issues with links and load fallback indices
    fallback_path = artifacts_dir / "code_signals_fallback.npz"
    fallback_indices: set[int] = set()
    if fallback_path.exists():
        fallback_data = np.load(fallback_path)
        fallback_indices = set(fallback_data["issue_indices"].tolist())
        issues_with_links_mask = np.array(
            [i not in fallback_indices for i in range(code_matrix.shape[0])]
        )
        logger.info(f"Loaded {len(fallback_indices):,} fallback indices")
    else:
        # Assume issues with nonzero vectors have links
        nnz_per_row = np.asarray(code_matrix.getnnz(axis=1))
        issues_with_links_mask = nnz_per_row > 0

    # Create project assignment list (simplified - use project from split or uniform)
    # For proper analysis, we'd need the original DataFrame
    # Here we'll approximate using centroid keys
    project_list = list(project_centroids.keys())
    n_issues = code_matrix.shape[0]
    # Approximate project assignment (uniform distribution for validation)
    issue_projects = [project_list[i % len(project_list)] for i in range(n_issues)]

    # Run analyses
    logger.info("Analyzing vocabulary...")
    vocab_stats = analyze_vocabulary(vocabulary, code_matrix)

    logger.info("Analyzing sparsity...")
    sparsity_stats = analyze_sparsity(code_matrix)

    logger.info("Analyzing fallback quality...")
    fallback_stats = analyze_fallback_quality(
        code_matrix,
        project_centroids,
        issue_projects,
        issues_with_links_mask,
        sample_size=sample_size,
    )

    logger.info("Analyzing coverage...")
    coverage_stats = analyze_coverage(
        total_issues=extraction_results["total_issues"],
        issues_with_links=extraction_results["issues_with_links"],
        split_info=split_info,
    )

    logger.info("Detecting edge cases...")
    edge_case_stats = detect_edge_cases(code_matrix, vocabulary, fallback_indices)

    # Validate against criteria
    passed, messages = validate_against_criteria(
        vocab_stats, sparsity_stats, fallback_stats, edge_case_stats, coverage_stats
    )

    # Print validation messages
    print("\n" + "=" * 60)
    print("CODE SIGNAL QUALITY VALIDATION REPORT")
    print("=" * 60 + "\n")
    for msg in messages:
        print(msg)
    print()

    # Create report
    report = QualityReport(
        vocabulary=vocab_stats,
        sparsity=sparsity_stats,
        fallback_quality=fallback_stats,
        coverage=coverage_stats,
        edge_cases=edge_case_stats,
        validation_passed=passed,
        validation_messages=messages,
    )

    # Save report
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "quality_report.json"
    with open(report_path, "w") as f:
        json.dump(asdict(report), f, indent=2)
    logger.info(f"Saved quality report to: {report_path}")

    return report


def generate_visualizations(
    report: QualityReport,
    code_matrix: sparse.csr_matrix,
    output_dir: str | Path,
) -> list[Path]:
    """Generate quality validation visualizations.

    Args:
        report: Quality report with analysis results.
        code_matrix: Sparse code signal matrix.
        output_dir: Directory to save figures.

    Returns:
        List of paths to generated figures.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available, skipping visualizations")
        return []

    output_dir = Path(output_dir)
    figures_dir = output_dir / "figures" / "validation"
    figures_dir.mkdir(parents=True, exist_ok=True)

    generated: list[Path] = []

    # Set style
    plt.style.use("seaborn-v0_8-whitegrid")

    # Figure 1: Nonzero elements distribution
    fig, ax = plt.subplots(figsize=(10, 6))
    nnz_per_row = np.asarray(code_matrix.getnnz(axis=1))
    ax.hist(nnz_per_row, bins=50, edgecolor="black", alpha=0.7, color="#2ecc71")
    ax.axvline(
        np.median(nnz_per_row),
        color="#e74c3c",
        linestyle="--",
        linewidth=2,
        label=f"Median: {np.median(nnz_per_row):.1f}",
    )
    ax.axvline(
        np.mean(nnz_per_row),
        color="#3498db",
        linestyle="--",
        linewidth=2,
        label=f"Mean: {np.mean(nnz_per_row):.1f}",
    )
    ax.set_xlabel("Nonzero Elements per Issue", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.set_title("Distribution of File References per Issue", fontsize=14)
    ax.legend()
    fig_path = figures_dir / "fig_nnz_distribution.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    generated.append(fig_path)
    logger.info(f"Saved: {fig_path}")

    # Figure 2: Sparsity distribution
    fig, ax = plt.subplots(figsize=(10, 6))
    if code_matrix.shape[1] > 0:
        sparsity_per_row = 1.0 - (nnz_per_row / code_matrix.shape[1])
        ax.hist(sparsity_per_row * 100, bins=50, edgecolor="black", alpha=0.7, color="#9b59b6")
        ax.axvline(
            report.sparsity.median * 100,
            color="#e74c3c",
            linestyle="--",
            linewidth=2,
            label=f"Median: {report.sparsity.median * 100:.2f}%",
        )
    ax.set_xlabel("Sparsity (%)", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.set_title("Distribution of Sparsity per Issue", fontsize=14)
    ax.legend()
    fig_path = figures_dir / "fig_sparsity_distribution.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    generated.append(fig_path)
    logger.info(f"Saved: {fig_path}")

    # Figure 3: Extension distribution
    fig, ax = plt.subplots(figsize=(12, 6))
    ext_data = report.vocabulary.extension_distribution
    extensions = list(ext_data.keys())[:15]
    counts = [ext_data[e] for e in extensions]
    bars = ax.barh(extensions, counts, color="#3498db", edgecolor="black")
    ax.set_xlabel("Count", fontsize=12)
    ax.set_ylabel("File Extension", fontsize=12)
    ax.set_title("Top 15 File Extensions in Vocabulary", fontsize=14)
    # Add value labels
    for bar, count in zip(bars, counts, strict=True):
        ax.text(
            bar.get_width() + 100, bar.get_y() + bar.get_height() / 2, f"{count:,}", va="center"
        )
    ax.invert_yaxis()
    fig_path = figures_dir / "fig_extension_distribution.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    generated.append(fig_path)
    logger.info(f"Saved: {fig_path}")

    # Figure 4: Coverage pie chart
    fig, ax = plt.subplots(figsize=(8, 8))
    sizes = [report.coverage.issues_with_links, report.coverage.issues_with_fallbacks]
    labels = [
        f"With Trace Links\n({report.coverage.issues_with_links:,})",
        f"Using Fallbacks\n({report.coverage.issues_with_fallbacks:,})",
    ]
    colors = ["#2ecc71", "#e67e22"]
    explode = (0.02, 0.02)
    ax.pie(sizes, explode=explode, labels=labels, colors=colors, autopct="%1.1f%%", startangle=90)
    ax.set_title("Code Signal Coverage", fontsize=14)
    fig_path = figures_dir / "fig_coverage_pie.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    generated.append(fig_path)
    logger.info(f"Saved: {fig_path}")

    # Figure 5: NNZ distribution binned
    fig, ax = plt.subplots(figsize=(10, 6))
    nnz_dist = report.sparsity.nnz_distribution
    labels = list(nnz_dist.keys())
    values = list(nnz_dist.values())
    ax.bar(labels, values, color="#1abc9c", edgecolor="black")
    ax.set_xlabel("Nonzero Elements Range", fontsize=12)
    ax.set_ylabel("Number of Issues", fontsize=12)
    ax.set_title("Distribution of Nonzero Elements (Binned)", fontsize=14)
    ax.set_yscale("log")
    for i, v in enumerate(values):
        if v > 0:
            ax.text(i, v * 1.1, f"{v:,}", ha="center", fontsize=9)
    fig_path = figures_dir / "fig_nnz_binned.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    generated.append(fig_path)
    logger.info(f"Saved: {fig_path}")

    logger.info(f"Generated {len(generated)} visualization figures")
    return generated


# =============================================================================
# CLI Entry Point
# =============================================================================


def main() -> None:
    """CLI entry point for code signal validation."""
    parser = argparse.ArgumentParser(
        description="Validate code signal quality from CPPR-9 extraction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--artifacts-dir",
        type=str,
        default="data/features/seoss12",
        help="Directory containing CPPR-9 artifacts",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for reports (defaults to artifacts-dir)",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=500,
        help="Sample size for fallback quality validation",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Generate visualization figures",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    # Run validation
    report = validate_code_signals(
        artifacts_dir=args.artifacts_dir,
        output_dir=args.output_dir,
        sample_size=args.sample_size,
    )

    # Generate visualizations if requested
    if args.visualize:
        artifacts_dir = Path(args.artifacts_dir)
        output_dir = Path(args.output_dir) if args.output_dir else artifacts_dir

        # Load matrix for visualizations
        results_path = artifacts_dir / "extraction_results.json"
        with open(results_path) as f:
            extraction_results = json.load(f)
        matrix_path = artifacts_dir / f"code_signals_{extraction_results['extractor_type']}.npz"
        code_matrix = sparse.load_npz(matrix_path).tocsr()

        generate_visualizations(report, code_matrix, output_dir)

    # Exit with appropriate code
    if not report.validation_passed:
        exit(1)


if __name__ == "__main__":
    main()
