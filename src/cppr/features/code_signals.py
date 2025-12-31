"""Code signal extraction for CPPR.

This module extracts code proximity signals from GitHub issues by
analyzing linked pull requests and their file changes.

Usage (CLI):
    uv run python -m cppr.features.code_signals \\
        --issues data/processed/train.parquet \\
        --output data/features/code_signals.npz

This module is invoked as part of the DVC pipeline (see dvc.yaml).
"""

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from loguru import logger


def extract_file_paths_from_text(text: str) -> list[str]:
    """Extract potential file paths mentioned in issue text.

    Args:
        text: Issue text (title + body).

    Returns:
        List of extracted file path strings.
    """
    import re

    # Match common file path patterns
    patterns = [
        r"[a-zA-Z_][a-zA-Z0-9_/]*\.[a-z]{2,4}",  # Simple file paths
        r"`([^`]+\.[a-z]{2,4})`",  # Backtick-quoted paths
        r"(?:pkg|cmd|internal|api)/[a-zA-Z0-9_/]+\.[a-z]{2,4}",  # Go-style paths
    ]

    paths = []
    for pattern in patterns:
        matches = re.findall(pattern, text or "")
        paths.extend(matches)

    # Deduplicate while preserving order
    seen = set()
    unique_paths = []
    for p in paths:
        if p not in seen:
            seen.add(p)
            unique_paths.append(p)

    return unique_paths


def encode_file_paths(
    paths: list[str],
    max_paths: int = 50,
) -> npt.NDArray[np.floating[Any]]:
    """Encode file paths as a feature vector.

    This is a placeholder implementation. In a full implementation,
    this would use path embeddings or one-hot encoding against
    the repository file structure.

    Args:
        paths: List of file paths.
        max_paths: Maximum paths to encode.

    Returns:
        Feature vector representing the paths.
    """
    # Simple bag-of-words style encoding of path components
    # This is a placeholder - real implementation would use embeddings
    from collections import Counter

    # Tokenize paths into components
    components: list[str] = []
    for path in paths[:max_paths]:
        parts = path.replace(".", "/").split("/")
        components.extend(parts)

    # Count components
    counts = Counter(components)

    # For now, return a simple hash-based vector
    # Real implementation would use learned embeddings
    vector = np.zeros(256, dtype=np.float32)
    for component, count in counts.items():
        idx = hash(component) % 256
        vector[idx] += count

    # Normalize
    norm = np.linalg.norm(vector)
    if norm > 0:
        vector = vector / norm

    return vector


def extract_code_signals(
    df: pd.DataFrame,
    text_column: str = "text",
) -> tuple[npt.NDArray[np.floating[Any]], npt.NDArray[np.bool_]]:
    """Extract code signals from issue data.

    Args:
        df: DataFrame with issue data.
        text_column: Name of text column.

    Returns:
        Tuple of (code_signal_vectors, has_code_link_mask).
    """
    n_issues = len(df)
    signals = np.zeros((n_issues, 256), dtype=np.float32)
    has_link = np.zeros(n_issues, dtype=bool)

    for idx, row in df.iterrows():
        text = row.get(text_column, "")
        paths = extract_file_paths_from_text(text)

        if paths:
            signals[idx] = encode_file_paths(paths)
            has_link[idx] = True

    logger.info(f"Extracted code signals for {n_issues} issues")
    logger.info(f"Issues with code links: {has_link.sum()} ({100 * has_link.mean():.1f}%)")

    return signals, has_link


def main() -> None:
    """Main entry point for code signal extraction."""
    parser = argparse.ArgumentParser(description="Extract code signals")
    parser.add_argument(
        "--issues",
        type=str,
        required=True,
        help="Input parquet file with issues",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output .npz file for code signals",
    )
    parser.add_argument(
        "--text-column",
        type=str,
        default="text",
        help="Name of text column",
    )
    args = parser.parse_args()

    # Ensure output directory exists
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load data
    logger.info(f"Loading data from {args.issues}")
    df = pd.read_parquet(args.issues)

    # Construct text column if needed
    if args.text_column not in df.columns:
        if "title" in df.columns and "body" in df.columns:
            df["text"] = df.apply(
                lambda row: (
                    f"{row['title']}\n\n{row['body']}"
                    if pd.notna(row["body"]) and row["body"]
                    else row["title"]
                ),
                axis=1,
            )
        else:
            raise ValueError(f"Column '{args.text_column}' not found")

    # Extract signals
    signals, has_link = extract_code_signals(df, text_column=args.text_column)

    # Save
    np.savez_compressed(
        args.output,
        signals=signals,
        has_link=has_link,
        num_issues=len(df),
    )

    logger.info(f"Saved code signals to {args.output}")

    # Print summary
    print("\nCode Signal Summary:")
    print(f"  Issues processed: {len(df)}")
    print(f"  Signal shape: {signals.shape}")
    print(f"  Issues with code links: {has_link.sum()}")


if __name__ == "__main__":
    main()
