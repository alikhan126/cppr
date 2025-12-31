"""Text embedding generation for CPPR.

This module generates sentence embeddings for GitHub issues using
sentence-transformers (SBERT) models.

Usage (CLI):
    uv run python -m cppr.features.embeddings \\
        --input data/processed/train.parquet \\
        --output data/processed/embeddings.npz \\
        --model all-MiniLM-L6-v2

This module is invoked as part of the DVC pipeline (see dvc.yaml).
"""

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from loguru import logger
from sentence_transformers import SentenceTransformer


def get_device() -> str:
    """Determine the best available device.

    Returns:
        Device string: 'cuda', 'mps', or 'cpu'.
    """
    import torch

    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def generate_embeddings(
    texts: list[str],
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 64,
    normalize: bool = True,
    device: str = "auto",
    show_progress: bool = True,
) -> npt.NDArray[np.floating[Any]]:
    """Generate embeddings for a list of texts.

    Args:
        texts: List of text strings to embed.
        model_name: Name of the sentence-transformer model.
        batch_size: Batch size for encoding.
        normalize: Whether to L2-normalize embeddings.
        device: Device to use ('auto', 'cuda', 'mps', 'cpu').
        show_progress: Whether to show progress bar.

    Returns:
        NumPy array of shape (n_texts, embedding_dim).
    """
    if SentenceTransformer is None:
        raise ImportError(
            "sentence-transformers is required. Install with: uv add sentence-transformers"
        )

    # Determine device
    if device == "auto":
        device = get_device()

    logger.info(f"Loading model: {model_name}")
    logger.info(f"Using device: {device}")

    model = SentenceTransformer(model_name, device=device)

    logger.info(f"Generating embeddings for {len(texts)} texts")

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        normalize_embeddings=normalize,
        convert_to_numpy=True,
    )

    logger.info(f"Generated embeddings with shape: {embeddings.shape}")

    return embeddings


def main() -> None:
    """Main entry point for embedding generation."""
    parser = argparse.ArgumentParser(description="Generate text embeddings")
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input parquet file with 'text' column",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output .npz file for embeddings",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="all-MiniLM-L6-v2",
        help="Sentence-transformer model name",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for encoding",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "mps", "cpu"],
        help="Device to use",
    )
    parser.add_argument(
        "--text-column",
        type=str,
        default="text",
        help="Name of text column in input file",
    )
    args = parser.parse_args()

    # Ensure output directory exists
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load data
    logger.info(f"Loading data from {args.input}")
    df = pd.read_parquet(args.input)

    if args.text_column not in df.columns:
        # Try to construct text from title and body
        if "title" in df.columns and "body" in df.columns:
            df["text"] = df.apply(
                lambda row: f"{row['title']}\n\n{row['body']}"
                if pd.notna(row["body"]) and row["body"]
                else row["title"],
                axis=1,
            )
        else:
            raise ValueError(
                f"Column '{args.text_column}' not found and cannot construct from title/body"
            )

    texts = df[args.text_column].fillna("").tolist()

    # Generate embeddings
    embeddings = generate_embeddings(
        texts,
        model_name=args.model,
        batch_size=args.batch_size,
        device=args.device,
    )

    # Save embeddings with metadata
    np.savez_compressed(
        args.output,
        embeddings=embeddings,
        model_name=args.model,
        num_texts=len(texts),
    )

    logger.info(f"Saved embeddings to {args.output}")

    # Print summary
    print("\nEmbedding Summary:")
    print(f"  Texts processed: {len(texts)}")
    print(f"  Embedding shape: {embeddings.shape}")
    print(f"  Model: {args.model}")
    print(f"  Output file: {args.output}")


if __name__ == "__main__":
    main()
