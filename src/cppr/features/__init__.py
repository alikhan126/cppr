"""Feature extraction modules for CPPR.

This package contains modules for extracting features from GitHub issues:
- embeddings: Text embeddings using sentence-transformers
- code_signals: Code proximity signals from linked PRs/commits
- extractors: Strategy Pattern extractors (BM25, TF-IDF)

Code Signal Extractors:
    The extractors module provides BM25 and TF-IDF implementations for
    creating document-term matrices from file path trace links.

    Usage:
        from cppr.features import BM25Extractor, create_extractor

        # Direct instantiation
        extractor = BM25Extractor(k1=1.5, b=0.75)

        # Config-driven factory
        config = {"type": "bm25", "k1": 1.5, "b": 0.75}
        extractor = create_extractor(config)

        # Fit and transform
        corpus = [["src/App.java", "pom.xml"], ["src/Test.java"]]
        extractor.fit(corpus)
        signals = extractor.transform(corpus)
"""

from cppr.features.extractors import (
    BM25Extractor,
    CodeSignalExtractor,
    TFIDFExtractor,
    compute_project_centroids,
    compute_sparsity_stats,
    create_extractor,
    verify_matrix_shape,
)
from cppr.features.validation import (
    QualityReport,
    validate_code_signals,
)

__all__ = [
    "embeddings",
    "code_signals",
    "extractors",
    "validation",
    # Extractor classes
    "CodeSignalExtractor",
    "BM25Extractor",
    "TFIDFExtractor",
    # Factory function
    "create_extractor",
    # Utility functions
    "compute_project_centroids",
    "compute_sparsity_stats",
    "verify_matrix_shape",
    # Validation
    "validate_code_signals",
    "QualityReport",
]
