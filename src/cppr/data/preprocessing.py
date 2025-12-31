"""Data preprocessing module for CPPR.

This module handles cleaning, filtering, and splitting GitHub issue data
for training the CPPR model.

Usage (CLI):
    uv run python -m cppr.data.preprocessing \\
        --input data/raw/kubernetes_kubernetes_issues.parquet \\
        --output-dir data/processed \\
        --test-size 0.2 \\
        --seed 42

This module is invoked as part of the DVC pipeline (see dvc.yaml).
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
from loguru import logger
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def remove_code_blocks(text: str) -> str:
    """Remove markdown code blocks from text.

    Args:
        text: Input text potentially containing code blocks.

    Returns:
        Text with code blocks removed.
    """
    if not text:
        return ""
    # Remove fenced code blocks
    text = re.sub(r"```[\s\S]*?```", "", text)
    # Remove inline code
    text = re.sub(r"`[^`]+`", "", text)
    return text


def normalize_whitespace(text: str) -> str:
    """Normalize whitespace in text.

    Args:
        text: Input text.

    Returns:
        Text with normalized whitespace.
    """
    if not text:
        return ""
    # Replace multiple whitespace with single space
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_routing_label(labels: list[str], prefix: str = "sig/") -> str | None:
    """Extract the routing label from a list of labels.

    Args:
        labels: List of label strings.
        prefix: Prefix to match (e.g., 'sig/' for SIG labels).

    Returns:
        The first matching label, or None if no match.
    """
    for label in labels:
        if label.startswith(prefix):
            return label
    return None


def preprocess_issues(
    df: pd.DataFrame,
    min_label_count: int = 50,
    label_prefix: str = "sig/",
    max_body_length: int = 10000,
    remove_code: bool = True,
    normalize_ws: bool = True,
) -> pd.DataFrame:
    """Preprocess issue data.

    Args:
        df: Raw issue DataFrame.
        min_label_count: Minimum issues per label to keep.
        label_prefix: Prefix for routing labels.
        max_body_length: Maximum body length to keep.
        remove_code: Whether to remove code blocks.
        normalize_ws: Whether to normalize whitespace.

    Returns:
        Preprocessed DataFrame.
    """
    logger.info(f"Starting preprocessing with {len(df)} issues")

    df = df.copy()

    # Check if sig_labels already exists (from scraper JSON output)
    if "sig_labels" in df.columns:
        # Use pre-extracted SIG labels - take first one as routing label
        df["routing_label"] = df["sig_labels"].apply(
            lambda sigs: f"{label_prefix}{sigs[0]}" if sigs and len(sigs) > 0 else None
        )
    else:
        # Extract routing labels from labels column
        df["routing_label"] = df["labels"].apply(
            lambda labels: extract_routing_label(labels, label_prefix)
        )

    # Filter to only issues with routing labels
    df = df[df["routing_label"].notna()]
    logger.info(f"After filtering for {label_prefix} labels: {len(df)} issues")

    # Filter by minimum label count
    label_counts = df["routing_label"].value_counts()
    valid_labels = label_counts[label_counts >= min_label_count].index
    df = df[df["routing_label"].isin(valid_labels)]
    logger.info(f"After min_label_count={min_label_count} filter: {len(df)} issues")
    logger.info(f"Unique labels: {len(valid_labels)}")

    # Process text
    if remove_code:
        df["body"] = df["body"].apply(remove_code_blocks)
        df["title"] = df["title"].apply(remove_code_blocks)

    if normalize_ws:
        df["body"] = df["body"].apply(normalize_whitespace)
        df["title"] = df["title"].apply(normalize_whitespace)

    # Truncate long bodies
    df["body"] = df["body"].apply(lambda x: x[:max_body_length] if x else "")

    # Create combined text field
    df["text"] = df.apply(
        lambda row: f"{row['title']}\n\n{row['body']}" if row["body"] else row["title"],
        axis=1,
    )

    return df


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = 42,
    stratify: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split data into train and test sets.

    Args:
        df: Input DataFrame.
        test_size: Fraction for test set.
        seed: Random seed.
        stratify: Whether to stratify by label.

    Returns:
        Tuple of (train_df, test_df).
    """
    stratify_col = df["routing_label"] if stratify else None

    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=stratify_col,
    )

    logger.info(f"Train set: {len(train_df)} issues")
    logger.info(f"Test set: {len(test_df)} issues")

    return train_df, test_df


def create_label_encoder(df: pd.DataFrame) -> tuple[LabelEncoder, dict[str, Any]]:
    """Create and fit a label encoder.

    Args:
        df: DataFrame with 'routing_label' column.

    Returns:
        Tuple of (LabelEncoder, metadata dict).
    """
    encoder = LabelEncoder()
    encoder.fit(df["routing_label"])

    metadata = {
        "num_classes": len(encoder.classes_),
        "labels": list(encoder.classes_),
        "label_to_id": {label: int(idx) for idx, label in enumerate(encoder.classes_)},
    }

    logger.info(f"Created label encoder with {metadata['num_classes']} classes")

    return encoder, metadata


def main() -> None:
    """Main entry point for preprocessing."""
    parser = argparse.ArgumentParser(description="Preprocess issue data")
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input file path (JSON or Parquet)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/processed",
        help="Output directory",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test set fraction",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--min-label-count",
        type=int,
        default=50,
        help="Minimum issues per label",
    )
    parser.add_argument(
        "--label-prefix",
        type=str,
        default="sig/",
        help="Routing label prefix",
    )
    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data (supports both JSON and Parquet)
    input_path = Path(args.input)
    logger.info(f"Loading data from {input_path}")

    if input_path.suffix.lower() == ".json":
        df = pd.read_json(input_path)
    elif input_path.suffix.lower() in (".parquet", ".pq"):
        df = pd.read_parquet(input_path)
    else:
        raise ValueError(f"Unsupported file format: {input_path.suffix}")

    # Preprocess
    df = preprocess_issues(
        df,
        min_label_count=args.min_label_count,
        label_prefix=args.label_prefix,
    )

    # Create label encoder
    encoder, label_metadata = create_label_encoder(df)

    # Encode labels
    df["label_id"] = encoder.transform(df["routing_label"])

    # Split data
    train_df, test_df = split_data(df, test_size=args.test_size, seed=args.seed)

    # Save outputs
    train_path = output_dir / "train.parquet"
    test_path = output_dir / "test.parquet"
    encoder_path = output_dir / "label_encoder.json"

    train_df.to_parquet(train_path, index=False)
    test_df.to_parquet(test_path, index=False)

    with open(encoder_path, "w") as f:
        json.dump(label_metadata, f, indent=2)

    logger.info(f"Saved train set to {train_path}")
    logger.info(f"Saved test set to {test_path}")
    logger.info(f"Saved label encoder to {encoder_path}")

    # Print summary
    print("\nPreprocessing Summary:")
    print(f"  Total issues: {len(train_df) + len(test_df)}")
    print(f"  Train set: {len(train_df)}")
    print(f"  Test set: {len(test_df)}")
    print(f"  Unique labels: {label_metadata['num_classes']}")


if __name__ == "__main__":
    main()
