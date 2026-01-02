"""Text Embedding Pipeline for CPPR.

CPPR-13: Implement Text Embedding Pipeline (SBERT)

Generate semantic text embeddings for SEOSS-12 issues using Sentence-BERT
(all-MiniLM-L6-v2), creating dense 384-dimensional vector representations.

Usage:
    # CLI usage
    uv run python -m cppr.features.text_embeddings \\
        --data-dir data/processed/seoss12 \\
        --output-dir data/features/seoss12 \\
        --batch-size 256

    # Programmatic usage
    from cppr.features.text_embeddings import TextEmbeddingGenerator

    generator = TextEmbeddingGenerator(model_name="all-MiniLM-L6-v2")
    embeddings, metadata = generator.generate_from_parquet(
        data_dir="data/processed/seoss12",
        output_dir="data/features/seoss12",
    )
"""

from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from loguru import logger
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from cppr.data.dataset import LABEL_VOCAB

# =============================================================================
# Constants
# =============================================================================

# Default SBERT model - compact, fast, and effective
DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Model specifications
EMBEDDING_DIM = 384
MAX_SEQ_LENGTH = 256  # Model's internal truncation limit

# Safety limits
MAX_TEXT_LENGTH = 10000  # Pre-truncate very long texts


# =============================================================================
# Utility Functions
# =============================================================================


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility.

    Args:
        seed: Random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> str:
    """Determine the best available device.

    Returns:
        Device string: 'cuda', 'mps', or 'cpu'.
    """
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def preprocess_issue_text(
    title: str | None,
    body: str | None,
    max_length: int = MAX_TEXT_LENGTH,
) -> str:
    """Combine and preprocess issue title and body.

    Missing bodies are handled by using title-only fallback.
    Very long texts are pre-truncated before SBERT tokenization.

    Args:
        title: Issue title (should always be present).
        body: Issue body (may be None or empty).
        max_length: Maximum character length before truncation.

    Returns:
        Combined text string ready for embedding.
    """
    # Handle missing/empty title (should not happen in SEOSS)
    if not title or not str(title).strip():
        title = ""

    title = str(title).strip()

    # Handle missing/empty body with title-only fallback
    if body is None or not str(body).strip() or pd.isna(body):
        text = title
    else:
        body = str(body).strip()
        # Concatenate with space separator
        text = f"{title} {body}"

    # Pre-truncate very long texts to avoid memory issues
    if len(text) > max_length:
        text = text[:max_length]
        logger.debug(f"Truncated text from {len(text)} to {max_length} chars")

    return text


def compute_cosine_similarity(
    emb1: npt.NDArray[np.floating[Any]],
    emb2: npt.NDArray[np.floating[Any]],
) -> float:
    """Compute cosine similarity between two embeddings.

    Args:
        emb1: First embedding vector.
        emb2: Second embedding vector.

    Returns:
        Cosine similarity score (-1 to 1).
    """
    # For L2-normalized vectors, cosine similarity = dot product
    return float(np.dot(emb1, emb2))


# =============================================================================
# Text Embedding Generator
# =============================================================================


class TextEmbeddingGenerator:
    """Generate text embeddings for issues using Sentence-BERT.

    This class handles:
    - Model initialization with reproducibility settings
    - Batch embedding generation with progress tracking
    - L2 normalization of all embeddings
    - Missing body fallback (title-only)
    - Comprehensive quality validation

    Attributes:
        model_name: Name of the Sentence-BERT model.
        model: Loaded SentenceTransformer model.
        device: Device used for inference.
        embedding_dim: Dimension of output embeddings.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str = "auto",
        seed: int = 42,
    ) -> None:
        """Initialize the embedding generator.

        Args:
            model_name: Sentence-BERT model name or path.
            device: Device to use ('auto', 'cuda', 'mps', 'cpu').
            seed: Random seed for reproducibility.
        """
        self.model_name = model_name
        self.seed = seed

        # Set seeds before model initialization
        set_seed(seed)

        # Determine device
        if device == "auto":
            self.device = get_device()
        else:
            self.device = device

        logger.info(f"Loading SBERT model: {model_name}")
        logger.info(f"Using device: {self.device}")

        self.model = SentenceTransformer(model_name, device=self.device)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()

        logger.info(f"Embedding dimension: {self.embedding_dim}")

    def encode_texts(
        self,
        texts: list[str],
        batch_size: int = 256,
        normalize: bool = True,
        show_progress: bool = True,
    ) -> npt.NDArray[np.float32]:
        """Encode texts to embeddings.

        Args:
            texts: List of text strings to encode.
            batch_size: Batch size for encoding.
            normalize: Whether to L2-normalize embeddings.
            show_progress: Whether to show progress bar.

        Returns:
            Embeddings array of shape (n_texts, embedding_dim).
        """
        logger.info(f"Encoding {len(texts):,} texts with batch_size={batch_size}")

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=normalize,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        )

        # Ensure float32 dtype
        embeddings = embeddings.astype(np.float32)

        logger.info(f"Generated embeddings with shape: {embeddings.shape}")

        return embeddings

    def load_issues_from_parquet(
        self,
        data_dir: str | Path,
        projects: list[str] | None = None,
    ) -> pd.DataFrame:
        """Load issues from SEOSS parquet files.

        Args:
            data_dir: Directory containing project parquet files.
            projects: Optional list of project names to load.

        Returns:
            DataFrame with all issues, sorted by project (alphabetical).
        """
        data_dir = Path(data_dir)

        if projects is None:
            projects = sorted(LABEL_VOCAB.keys())

        dfs = []
        for project in projects:
            pq_path = data_dir / f"{project}.parquet"
            if pq_path.exists():
                df = pd.read_parquet(pq_path)
                dfs.append(df)
                logger.debug(f"Loaded {len(df):,} issues from {project}")
            else:
                logger.warning(f"Parquet file not found: {pq_path}")

        if not dfs:
            raise ValueError(f"No parquet files found in {data_dir}")

        combined = pd.concat(dfs, ignore_index=True)
        logger.info(f"Loaded {len(combined):,} total issues from {len(dfs)} projects")

        return combined

    def generate_from_parquet(
        self,
        data_dir: str | Path,
        output_dir: str | Path,
        batch_size: int = 256,
        normalize: bool = True,
        save_embeddings: bool = True,
    ) -> tuple[npt.NDArray[np.float32], dict[str, Any]]:
        """Generate embeddings for all SEOSS issues.

        Args:
            data_dir: Directory with SEOSS parquet files.
            output_dir: Directory to save output files.
            batch_size: Batch size for encoding.
            normalize: Whether to L2-normalize embeddings.
            save_embeddings: Whether to save embeddings to disk.

        Returns:
            Tuple of (embeddings array, metadata dict).
        """
        data_dir = Path(data_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Load all issues
        issues_df = self.load_issues_from_parquet(data_dir)
        total_issues = len(issues_df)

        # Preprocess texts
        logger.info("Preprocessing issue texts...")
        texts = []
        missing_body_mask = []

        for _, row in tqdm(issues_df.iterrows(), total=total_issues, desc="Preprocessing"):
            title = row.get("title", "")
            body = row.get("body", None)

            text = preprocess_issue_text(title, body)
            texts.append(text)

            # Track missing bodies
            is_missing = (
                body is None or (isinstance(body, str) and not body.strip()) or pd.isna(body)
            )
            missing_body_mask.append(is_missing)

        missing_body_count = sum(missing_body_mask)
        missing_body_indices = [i for i, m in enumerate(missing_body_mask) if m]

        logger.info(
            f"Missing/empty bodies: {missing_body_count:,} ({100 * missing_body_count / total_issues:.2f}%)"
        )

        # Generate embeddings
        start_time = time.time()
        embeddings = self.encode_texts(
            texts,
            batch_size=batch_size,
            normalize=normalize,
            show_progress=True,
        )
        generation_time = time.time() - start_time

        # Build metadata
        metadata = {
            "model": {
                "name": self.model_name,
                "embedding_dim": self.embedding_dim,
                "max_seq_length": MAX_SEQ_LENGTH,
                "normalization": "L2" if normalize else "none",
            },
            "dataset": {
                "total_issues": total_issues,
                "missing_bodies": missing_body_count,
                "missing_body_percentage": round(100 * missing_body_count / total_issues, 2),
                "fallback_strategy": "title_only",
            },
            "generation": {
                "batch_size": batch_size,
                "device": self.device,
                "generation_time_seconds": round(generation_time, 2),
                "seed": self.seed,
                "date": datetime.now(timezone.utc).isoformat(),
            },
        }

        # Validate embeddings
        validation = self._validate_embeddings(
            embeddings,
            issues_df,
            missing_body_indices,
        )
        metadata["validation"] = validation

        if save_embeddings:
            # Save embeddings
            embeddings_path = output_dir / "text_embeddings.npy"
            np.save(embeddings_path, embeddings)
            logger.info(f"Saved embeddings to {embeddings_path}")

            # Save metadata
            metadata_path = output_dir / "text_embeddings_metadata.json"
            with open(metadata_path, "w") as f:
                json.dump(metadata, f, indent=2)
            logger.info(f"Saved metadata to {metadata_path}")

            # Save missing body indices for reference
            missing_path = output_dir / "missing_body_indices.npy"
            np.save(missing_path, np.array(missing_body_indices, dtype=np.int64))
            logger.info(f"Saved missing body indices to {missing_path}")

        return embeddings, metadata

    def _validate_embeddings(
        self,
        embeddings: npt.NDArray[np.float32],
        issues_df: pd.DataFrame,
        missing_body_indices: list[int],
    ) -> dict[str, Any]:
        """Validate embedding quality.

        Args:
            embeddings: Generated embeddings array.
            issues_df: DataFrame with issue data.
            missing_body_indices: Indices of issues with missing bodies.

        Returns:
            Validation results dictionary.
        """
        logger.info("Running embedding validation checks...")

        validation: dict[str, Any] = {}

        # Check 1: Shape and dtype
        validation["shape_check"] = {
            "expected_shape": [len(issues_df), self.embedding_dim],
            "actual_shape": list(embeddings.shape),
            "expected_dtype": "float32",
            "actual_dtype": str(embeddings.dtype),
            "passed": (
                embeddings.shape == (len(issues_df), self.embedding_dim)
                and embeddings.dtype == np.float32
            ),
        }

        # Check 2: L2 normalization (unit vectors)
        norms = np.linalg.norm(embeddings, axis=1)
        validation["normalization_check"] = {
            "mean_norm": float(np.mean(norms)),
            "std_norm": float(np.std(norms)),
            "min_norm": float(np.min(norms)),
            "max_norm": float(np.max(norms)),
            "passed": bool(np.allclose(norms, 1.0, atol=1e-5)),
        }

        # Check 3: No NaN/Inf values
        has_nan = bool(np.isnan(embeddings).any())
        has_inf = bool(np.isinf(embeddings).any())
        validation["validity_check"] = {
            "has_nan": has_nan,
            "has_inf": has_inf,
            "passed": not has_nan and not has_inf,
        }

        # Check 4: No all-zero vectors
        zero_vectors = (embeddings == 0).all(axis=1)
        validation["nonzero_check"] = {
            "zero_vector_count": int(zero_vectors.sum()),
            "passed": not zero_vectors.any(),
        }

        # Check 5: Missing body issues have valid embeddings
        if missing_body_indices:
            missing_embeddings = embeddings[missing_body_indices]
            missing_norms = np.linalg.norm(missing_embeddings, axis=1)
            missing_zeros = (missing_embeddings == 0).all(axis=1)

            validation["missing_body_check"] = {
                "count": len(missing_body_indices),
                "mean_norm": float(np.mean(missing_norms)),
                "zero_count": int(missing_zeros.sum()),
                "passed": not missing_zeros.any(),
            }

        # Check 6: Semantic similarity sanity check
        validation["semantic_check"] = self._semantic_similarity_check(embeddings, issues_df)

        # Overall pass/fail
        all_passed = all(
            check.get("passed", True) for check in validation.values() if isinstance(check, dict)
        )
        validation["all_checks_passed"] = all_passed

        return validation

    def _semantic_similarity_check(
        self,
        embeddings: npt.NDArray[np.float32],
        issues_df: pd.DataFrame,
    ) -> dict[str, Any]:
        """Check that same-project issues are more similar than cross-project.

        Samples random pairs and computes average similarities.

        Args:
            embeddings: Generated embeddings.
            issues_df: DataFrame with issue data.

        Returns:
            Semantic similarity check results.
        """
        n_pairs = 100
        rng = np.random.RandomState(42)

        # Get project indices
        project_col = "project"
        if project_col not in issues_df.columns:
            return {"passed": True, "note": "No project column for semantic check"}

        projects = issues_df[project_col].values

        # Sample same-project pairs
        same_project_sims = []
        for _ in range(n_pairs):
            # Pick random project
            project = rng.choice(list(LABEL_VOCAB.keys()))
            project_mask = projects == project
            project_indices = np.where(project_mask)[0]

            if len(project_indices) < 2:
                continue

            i, j = rng.choice(project_indices, size=2, replace=False)
            sim = compute_cosine_similarity(embeddings[i], embeddings[j])
            same_project_sims.append(sim)

        # Sample different-project pairs
        diff_project_sims = []
        for _ in range(n_pairs):
            # Pick two different projects
            proj1, proj2 = rng.choice(list(LABEL_VOCAB.keys()), size=2, replace=False)
            proj1_indices = np.where(projects == proj1)[0]
            proj2_indices = np.where(projects == proj2)[0]

            if len(proj1_indices) == 0 or len(proj2_indices) == 0:
                continue

            i = rng.choice(proj1_indices)
            j = rng.choice(proj2_indices)
            sim = compute_cosine_similarity(embeddings[i], embeddings[j])
            diff_project_sims.append(sim)

        same_mean = float(np.mean(same_project_sims)) if same_project_sims else 0.0
        diff_mean = float(np.mean(diff_project_sims)) if diff_project_sims else 0.0
        separation = same_mean - diff_mean

        return {
            "same_project_pairs": len(same_project_sims),
            "diff_project_pairs": len(diff_project_sims),
            "same_project_mean_similarity": round(same_mean, 4),
            "diff_project_mean_similarity": round(diff_mean, 4),
            "separation": round(separation, 4),
            "passed": separation > 0,  # Same-project should be more similar
        }

    def generate_quality_report(
        self,
        embeddings: npt.NDArray[np.float32],
        issues_df: pd.DataFrame,
        output_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Generate detailed quality report for embeddings.

        Args:
            embeddings: Generated embeddings.
            issues_df: DataFrame with issue data.
            output_path: Optional path to save report JSON.

        Returns:
            Quality report dictionary.
        """
        report: dict[str, Any] = {}

        # Shape validation
        report["shape_validation"] = {
            "expected": [len(issues_df), self.embedding_dim],
            "actual": list(embeddings.shape),
            "passed": embeddings.shape == (len(issues_df), self.embedding_dim),
        }

        # Normalization validation
        norms = np.linalg.norm(embeddings, axis=1)
        report["normalization_validation"] = {
            "mean_norm": float(np.mean(norms)),
            "std_norm": float(np.std(norms)),
            "min_norm": float(np.min(norms)),
            "max_norm": float(np.max(norms)),
            "passed": bool(np.allclose(norms, 1.0, atol=1e-5)),
        }

        # Semantic similarity
        report["semantic_similarity"] = self._semantic_similarity_check(embeddings, issues_df)

        # Missing body issues
        body_col = "body"
        if body_col in issues_df.columns:
            missing_mask = issues_df[body_col].isna() | (issues_df[body_col] == "")
            missing_indices = np.where(missing_mask)[0]
            missing_count = len(missing_indices)

            if missing_count > 0:
                missing_embeddings = embeddings[missing_indices]
                missing_norms = np.linalg.norm(missing_embeddings, axis=1)
                all_nonzero = not (missing_embeddings == 0).all(axis=1).any()

                report["missing_body_issues"] = {
                    "count": missing_count,
                    "mean_norm": float(np.mean(missing_norms)),
                    "all_nonzero": bool(all_nonzero),
                }

        if output_path:
            output_path = Path(output_path)
            with open(output_path, "w") as f:
                json.dump(report, f, indent=2)
            logger.info(f"Saved quality report to {output_path}")

        return report


# =============================================================================
# CLI Entry Point
# =============================================================================


def main() -> None:
    """CLI entry point for text embedding generation."""
    parser = argparse.ArgumentParser(
        description="Generate SBERT text embeddings for SEOSS-12 issues",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/processed/seoss12",
        help="Directory with SEOSS parquet files",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/features/seoss12",
        help="Output directory for embeddings",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help="Sentence-BERT model name",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size for encoding",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="Device for inference",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    # Configure logging
    import sys

    logger.remove()
    logger.add(
        sys.stderr,
        level="DEBUG" if args.verbose else "INFO",
        format="<green>{time:HH:mm:ss}</green> | <level>{level:8}</level> | {message}",
    )

    # Generate embeddings
    generator = TextEmbeddingGenerator(
        model_name=args.model,
        device=args.device,
        seed=args.seed,
    )

    embeddings, metadata = generator.generate_from_parquet(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
    )

    # Print summary
    print("\n" + "=" * 60)
    print("TEXT EMBEDDING GENERATION COMPLETE")
    print("=" * 60)
    print(f"Model: {metadata['model']['name']}")
    print(f"Embedding dim: {metadata['model']['embedding_dim']}")
    print(f"Total issues: {metadata['dataset']['total_issues']:,}")
    print(
        f"Missing bodies: {metadata['dataset']['missing_bodies']:,} ({metadata['dataset']['missing_body_percentage']:.1f}%)"
    )
    print(f"Generation time: {metadata['generation']['generation_time_seconds']:.1f}s")
    print(f"Device: {metadata['generation']['device']}")
    print("-" * 60)

    # Print validation results
    validation = metadata.get("validation", {})
    for check_name, check_result in validation.items():
        if isinstance(check_result, dict) and "passed" in check_result:
            status = "✅" if check_result["passed"] else "❌"
            print(f"{status} {check_name}: passed={check_result['passed']}")

    print("-" * 60)
    if validation.get("all_checks_passed"):
        print("✅ All validation checks PASSED")
    else:
        print("❌ Some validation checks FAILED")
    print("=" * 60)

    # Save quality report
    quality_report_path = Path(args.output_dir) / "text_embedding_quality_report.json"
    issues_df = generator.load_issues_from_parquet(args.data_dir)
    generator.generate_quality_report(embeddings, issues_df, quality_report_path)


if __name__ == "__main__":
    main()
