"""Code signal extraction pipeline for CPPR.

This module provides the main extraction pipeline for code signals using
BM25 or TF-IDF on file path trace links from SEOSS data.

The pipeline:
1. Loads SEOSS data with trace links (file paths from commits)
2. Extracts file paths from code_signals column
3. Fits extractor on training data only (no leakage)
4. Transforms all splits (train/val/test)
5. Computes project centroids for fallback
6. Saves all artifacts

Usage (CLI):
    uv run python -m cppr.features.code_signals \\
        --data-dir data/processed/seoss33 \\
        --output-dir data/features \\
        --extractor-type bm25

Usage (Python):
    from cppr.features.code_signals import extract_seoss_code_signals

    results = extract_seoss_code_signals(
        data_dir="data/processed/seoss33",
        output_dir="data/features",
        extractor_type="bm25",
    )
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from loguru import logger
from scipy import sparse

from cppr.features.extractors import (
    compute_project_centroids,
    compute_sparsity_stats,
    create_extractor,
    verify_matrix_shape,
)

if TYPE_CHECKING:
    pass


# =============================================================================
# File Path Extraction from SEOSS Data
# =============================================================================


def extract_file_paths_from_code_signals(
    code_signals: dict[str, Any] | None,
) -> list[str]:
    """Extract file paths from SEOSS code_signals column.

    Args:
        code_signals: Dictionary from code_signals column with 'files' key.
            Example: {"commits": [...], "files": ["src/App.java", ...], ...}

    Returns:
        List of file paths (empty list if no signals).
    """
    if code_signals is None or not isinstance(code_signals, dict):
        return []

    files = code_signals.get("files", [])

    # Handle numpy arrays (parquet loads as ndarray)
    if hasattr(files, "tolist"):
        files = files.tolist()

    if not isinstance(files, list):
        return []

    return [str(f) for f in files if f]


def load_seoss_with_file_paths(
    data_dir: str | Path,
    projects: list[str] | None = None,
) -> pd.DataFrame:
    """Load SEOSS data and extract file paths.

    Args:
        data_dir: Directory with SEOSS parquet files.
        projects: Optional list of projects to load (None = all).

    Returns:
        DataFrame with columns:
            - issue_key: Issue identifier
            - project: Project name
            - created_at: Issue creation date
            - file_paths: List of file paths from trace links
            - has_trace_link: Whether issue has trace links
    """
    from cppr.data import SEOSSLoader

    data_path = Path(data_dir)
    loader = SEOSSLoader.from_parquet_dir(data_path, projects=projects)
    df = loader.load_issues()

    logger.info(f"Loaded {len(df)} issues from {data_path}")

    # Extract file paths
    df["file_paths"] = df["code_signals"].apply(extract_file_paths_from_code_signals)
    df["has_trace_link"] = df["file_paths"].apply(lambda x: len(x) > 0)

    with_links = df["has_trace_link"].sum()
    logger.info(f"Issues with trace links: {with_links:,} ({100 * with_links / len(df):.1f}%)")

    return df


# =============================================================================
# Temporal Splitting
# =============================================================================


def create_temporal_splits(
    df: pd.DataFrame,
    train_end: str = "2015-12-31",
    val_end: str = "2016-12-31",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split data temporally to avoid data leakage.

    Args:
        df: DataFrame with created_at column.
        train_end: Last date for training set.
        val_end: Last date for validation set.

    Returns:
        Tuple of (train_df, val_df, test_df).
    """
    # Handle timezone-aware datetimes (SEOSS data is UTC)
    created_at = df["created_at"]
    if hasattr(created_at.dtype, "tz") and created_at.dtype.tz is not None:
        # Data is timezone-aware, make cutoffs UTC
        train_cutoff = pd.Timestamp(train_end, tz="UTC")
        val_cutoff = pd.Timestamp(val_end, tz="UTC")
    else:
        # Data is timezone-naive
        train_cutoff = pd.Timestamp(train_end)
        val_cutoff = pd.Timestamp(val_end)

    train_df = df[created_at <= train_cutoff].copy()
    val_df = df[(created_at > train_cutoff) & (created_at <= val_cutoff)].copy()
    test_df = df[created_at > val_cutoff].copy()

    logger.info(
        f"Temporal splits: train={len(train_df):,}, val={len(val_df):,}, test={len(test_df):,}"
    )

    return train_df, val_df, test_df


# =============================================================================
# Main Extraction Pipeline
# =============================================================================


def extract_seoss_code_signals(
    data_dir: str | Path,
    output_dir: str | Path,
    extractor_type: str = "bm25",
    extractor_config: dict[str, Any] | None = None,
    projects: list[str] | None = None,
    train_end: str = "2015-12-31",
    val_end: str = "2016-12-31",
) -> dict[str, Any]:
    """Extract code signals from SEOSS data.

    Main pipeline that:
    1. Loads SEOSS data with trace links
    2. Creates temporal splits (train/val/test)
    3. Fits extractor on training data only
    4. Transforms all splits
    5. Computes project centroids for fallback
    6. Saves all artifacts

    Args:
        data_dir: Directory with SEOSS parquet files.
        output_dir: Directory to save artifacts.
        extractor_type: "bm25" or "tfidf".
        extractor_config: Optional extractor configuration.
        projects: Optional list of projects to load.
        train_end: Training cutoff date.
        val_end: Validation cutoff date.

    Returns:
        Dictionary with extraction results and statistics.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load data
    logger.info("Loading SEOSS data...")
    df = load_seoss_with_file_paths(data_dir, projects)

    # Create temporal splits
    logger.info("Creating temporal splits...")
    train_df, val_df, test_df = create_temporal_splits(df, train_end, val_end)

    # Extract file paths for each split
    train_paths = train_df["file_paths"].tolist()
    val_paths = val_df["file_paths"].tolist()
    test_paths = test_df["file_paths"].tolist()
    all_paths = df["file_paths"].tolist()

    # Create extractor
    config = extractor_config or {}
    config["type"] = extractor_type
    extractor = create_extractor(config)

    # Fit on training data only (critical for no leakage)
    logger.info(f"Fitting {extractor_type.upper()} extractor on training data...")
    # Only fit on issues WITH trace links
    train_with_links = [p for p in train_paths if len(p) > 0]
    extractor.fit(train_with_links)

    # Verify vocabulary size
    vocab_size = extractor.vocab_size
    logger.info(f"Vocabulary size: {vocab_size:,}")

    # Transform all splits
    logger.info("Transforming all splits...")
    train_signals = extractor.transform(train_paths)
    val_signals = extractor.transform(val_paths)
    test_signals = extractor.transform(test_paths)
    all_signals = extractor.transform(all_paths)

    # Verify matrix shapes (critical check!)
    verify_matrix_shape(train_signals, len(train_paths), vocab_size)
    verify_matrix_shape(val_signals, len(val_paths), vocab_size)
    verify_matrix_shape(test_signals, len(test_paths), vocab_size)
    verify_matrix_shape(all_signals, len(all_paths), vocab_size)

    # Compute sparsity stats
    all_stats = compute_sparsity_stats(all_signals)
    logger.info(f"Sparsity: {all_stats['sparsity']:.2%}")
    logger.info(f"Avg non-zeros per row: {all_stats['nnz_per_row_mean']:.2f}")

    # Compute project centroids for fallback
    logger.info("Computing project centroids...")
    project_ids = df["project"].tolist()
    centroids = compute_project_centroids(all_signals, project_ids)

    # Create fallback mapping for issues without trace links
    # Instead of storing full dense vectors (huge!), store project assignments
    # The actual centroid vectors are in project_centroids.json
    logger.info("Creating fallback project mapping...")
    fallback_indices = df[~df["has_trace_link"]].index.tolist()
    fallback_projects = [df.loc[idx, "project"] for idx in fallback_indices]

    # Create project-to-index mapping for efficient lookup
    project_to_idx = {p: i for i, p in enumerate(sorted(centroids.keys()))}
    fallback_project_indices = np.array(
        [project_to_idx.get(p, -1) for p in fallback_projects], dtype=np.int16
    )

    # Validate centroid quality
    if len(centroids) > 0:
        # Sample cosine similarities between true signals and centroids
        with_links_mask = df["has_trace_link"].values
        with_links_indices = np.where(with_links_mask)[0]

        if len(with_links_indices) > 1000:
            sample_indices = np.random.choice(with_links_indices, 1000, replace=False)
        else:
            sample_indices = with_links_indices

        similarities = []
        for idx in sample_indices:
            project = df.iloc[idx]["project"]
            if project in centroids:
                true_signal = all_signals[idx].toarray().flatten()
                centroid = centroids[project]

                # Cosine similarity (both are L2 normalized)
                sim = np.dot(true_signal, centroid)
                similarities.append(sim)

        avg_similarity = np.mean(similarities) if similarities else 0.0
        logger.info(f"Average centroid similarity: {avg_similarity:.3f}")
    else:
        avg_similarity = 0.0

    # Save artifacts
    logger.info("Saving artifacts...")

    # Sparse matrices
    sparse.save_npz(output_path / f"code_signals_{extractor_type}.npz", all_signals)
    sparse.save_npz(output_path / f"code_signals_{extractor_type}_train.npz", train_signals)
    sparse.save_npz(output_path / f"code_signals_{extractor_type}_val.npz", val_signals)
    sparse.save_npz(output_path / f"code_signals_{extractor_type}_test.npz", test_signals)

    # Fallback mapping (lightweight: just project indices, not full vectors)
    # To get actual vectors at inference: centroids[project_names[fallback_project_indices[i]]]
    project_names = sorted(centroids.keys())
    np.savez_compressed(
        output_path / "code_signals_fallback.npz",
        issue_indices=np.array(fallback_indices),
        project_indices=fallback_project_indices,
        project_names=np.array(project_names),
    )

    # Fitted extractor
    extractor.save(output_path / f"{extractor_type}_extractor.pkl")

    # Vocabulary (human-readable)
    extractor.save_vocabulary(output_path / "file_path_vocabulary.json")

    # Project centroids
    centroids_serializable = {k: v.tolist() for k, v in centroids.items()}
    with open(output_path / "project_centroids.json", "w") as f:
        json.dump(centroids_serializable, f, indent=2)

    # Issue indices for each split
    split_info = {
        "train_indices": train_df.index.tolist(),
        "val_indices": val_df.index.tolist(),
        "test_indices": test_df.index.tolist(),
        "train_issue_keys": train_df["issue_key"].tolist(),
        "val_issue_keys": val_df["issue_key"].tolist(),
        "test_issue_keys": test_df["issue_key"].tolist(),
    }
    with open(output_path / "split_info.json", "w") as f:
        json.dump(split_info, f, indent=2)

    # Compile results
    results = {
        "extractor_type": extractor_type,
        "vocab_size": vocab_size,
        "total_issues": len(df),
        "issues_with_links": int(df["has_trace_link"].sum()),
        "issues_without_links": int((~df["has_trace_link"]).sum()),
        "train_size": len(train_df),
        "val_size": len(val_df),
        "test_size": len(test_df),
        "sparsity": all_stats["sparsity"],
        "nnz_per_row_mean": all_stats["nnz_per_row_mean"],
        "nnz_per_row_max": all_stats["nnz_per_row_max"],
        "n_projects": len(centroids),
        "avg_centroid_similarity": float(avg_similarity),
        "artifacts": {
            "signals": str(output_path / f"code_signals_{extractor_type}.npz"),
            "extractor": str(output_path / f"{extractor_type}_extractor.pkl"),
            "vocabulary": str(output_path / "file_path_vocabulary.json"),
            "centroids": str(output_path / "project_centroids.json"),
            "fallback": str(output_path / "code_signals_fallback.npz"),
        },
    }

    # Save results summary
    with open(output_path / "extraction_results.json", "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Extraction complete. Artifacts saved to {output_path}")

    return results


def extract_both_extractors(
    data_dir: str | Path,
    output_dir: str | Path,
    projects: list[str] | None = None,
    train_end: str = "2015-12-31",
    val_end: str = "2016-12-31",
) -> dict[str, dict[str, Any]]:
    """Extract code signals using both BM25 and TF-IDF.

    Convenience function for ablation study that extracts signals
    with both methods for comparison.

    Args:
        data_dir: Directory with SEOSS parquet files.
        output_dir: Directory to save artifacts.
        projects: Optional list of projects to load.
        train_end: Training cutoff date.
        val_end: Validation cutoff date.

    Returns:
        Dictionary with results for each extractor type.
    """
    results = {}

    for extractor_type in ["bm25", "tfidf"]:
        logger.info(f"\n{'=' * 60}")
        logger.info(f"Extracting with {extractor_type.upper()}")
        logger.info("=" * 60)

        results[extractor_type] = extract_seoss_code_signals(
            data_dir=data_dir,
            output_dir=output_dir,
            extractor_type=extractor_type,
            projects=projects,
            train_end=train_end,
            val_end=val_end,
        )

    # Compare results
    logger.info("\n" + "=" * 60)
    logger.info("Comparison: BM25 vs TF-IDF")
    logger.info("=" * 60)

    bm25 = results["bm25"]
    tfidf = results["tfidf"]

    logger.info(f"Vocabulary size: {bm25['vocab_size']} (same for both)")
    logger.info(f"BM25 sparsity: {bm25['sparsity']:.2%}")
    logger.info(f"TF-IDF sparsity: {tfidf['sparsity']:.2%}")
    logger.info(f"BM25 avg nnz/row: {bm25['nnz_per_row_mean']:.2f}")
    logger.info(f"TF-IDF avg nnz/row: {tfidf['nnz_per_row_mean']:.2f}")

    return results


# =============================================================================
# Vocabulary Analysis Utilities
# =============================================================================


def analyze_vocabulary(
    vocabulary: dict[str, int],
    df: pd.DataFrame,
    top_n: int = 100,
) -> dict[str, Any]:
    """Analyze vocabulary distribution.

    Args:
        vocabulary: File path vocabulary mapping.
        df: DataFrame with file_paths column.
        top_n: Number of top paths to include.

    Returns:
        Dictionary with vocabulary analysis.
    """
    from collections import Counter

    # Count path frequencies
    path_counts: Counter[str] = Counter()
    for file_paths in df["file_paths"]:
        path_counts.update(file_paths)

    # Top paths
    top_paths = path_counts.most_common(top_n)

    # Per-project vocabulary
    project_vocab: dict[str, set[str]] = {}
    for _, row in df.iterrows():
        project = row["project"]
        if project not in project_vocab:
            project_vocab[project] = set()
        project_vocab[project].update(row["file_paths"])

    project_sizes = {p: len(v) for p, v in project_vocab.items()}

    # Shared vs project-specific paths
    shared_paths = set.intersection(*project_vocab.values()) if project_vocab else set()

    return {
        "total_vocab_size": len(vocabulary),
        "top_paths": [{"path": p, "count": c} for p, c in top_paths],
        "project_vocab_sizes": project_sizes,
        "n_shared_paths": len(shared_paths),
        "shared_paths_sample": list(shared_paths)[:20],
    }


# =============================================================================
# CLI Entry Point
# =============================================================================


def main() -> None:
    """Main entry point for code signal extraction CLI."""
    parser = argparse.ArgumentParser(
        description="Extract code signals from SEOSS data using BM25 or TF-IDF"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/processed/seoss33",
        help="Directory with SEOSS parquet files",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/features",
        help="Directory to save artifacts",
    )
    parser.add_argument(
        "--extractor-type",
        type=str,
        choices=["bm25", "tfidf", "both"],
        default="bm25",
        help="Extractor type (default: bm25)",
    )
    parser.add_argument(
        "--projects",
        type=str,
        nargs="*",
        help="Projects to include (default: all)",
    )
    parser.add_argument(
        "--train-end",
        type=str,
        default="2015-12-31",
        help="Training cutoff date (default: 2015-12-31)",
    )
    parser.add_argument(
        "--val-end",
        type=str,
        default="2016-12-31",
        help="Validation cutoff date (default: 2016-12-31)",
    )
    parser.add_argument(
        "--k1",
        type=float,
        default=1.5,
        help="BM25 k1 parameter (default: 1.5)",
    )
    parser.add_argument(
        "--b",
        type=float,
        default=0.75,
        help="BM25 b parameter (default: 0.75)",
    )
    args = parser.parse_args()

    # Build config
    config = {"k1": args.k1, "b": args.b}

    if args.extractor_type == "both":
        results = extract_both_extractors(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            projects=args.projects,
            train_end=args.train_end,
            val_end=args.val_end,
        )
        # Print summary
        print("\n" + "=" * 60)
        print("Extraction Complete!")
        print("=" * 60)
        for ext_type, result in results.items():
            print(f"\n{ext_type.upper()}:")
            print(f"  Vocabulary size: {result['vocab_size']:,}")
            print(f"  Sparsity: {result['sparsity']:.2%}")
            print(f"  Issues with links: {result['issues_with_links']:,}")
    else:
        results = extract_seoss_code_signals(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            extractor_type=args.extractor_type,
            extractor_config=config,
            projects=args.projects,
            train_end=args.train_end,
            val_end=args.val_end,
        )

        # Print summary
        print("\n" + "=" * 60)
        print("Extraction Complete!")
        print("=" * 60)
        print(f"Extractor: {args.extractor_type.upper()}")
        print(f"Vocabulary size: {results['vocab_size']:,}")
        print(f"Total issues: {results['total_issues']:,}")
        print(f"Issues with links: {results['issues_with_links']:,}")
        print(f"Sparsity: {results['sparsity']:.2%}")
        print(f"Avg centroid similarity: {results['avg_centroid_similarity']:.3f}")
        print(f"\nArtifacts saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
