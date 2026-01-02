"""Feature extraction modules for CPPR.

This package contains modules for extracting features from GitHub issues:
- embeddings: Text embeddings using sentence-transformers (legacy)
- text_embeddings: SBERT text embedding pipeline (CPPR-13)
- text_dataset: PyTorch Dataset for text embeddings
- code_signals: Code proximity signals from linked PRs/commits
- code_dataset: PyTorch Dataset for code signals (CPPR-14)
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

Text Embeddings (CPPR-13):
    Generate SBERT embeddings for issue text.

    Usage:
        from cppr.features import TextEmbeddingGenerator, TextEmbeddingDataset

        # Generate embeddings
        generator = TextEmbeddingGenerator()
        embeddings, metadata = generator.generate_from_parquet(
            data_dir="data/processed/seoss12",
            output_dir="data/features/seoss12",
        )

        # Load as PyTorch Dataset
        train_ds, val_ds, test_ds = TextEmbeddingDataset.from_artifacts(
            embeddings_path="data/features/seoss12/text_embeddings.npy",
            splits_dir="data/splits/seoss12",
        )

Code Signals (CPPR-14):
    Load BM25 code signals as PyTorch Dataset.

    Usage:
        from cppr.features import CodeSignalDataset, MultimodalDataset

        # Load code signals only
        train_ds, val_ds, test_ds = CodeSignalDataset.from_artifacts(
            signals_path="data/features/seoss12/code_signals_bm25.npz",
            splits_dir="data/splits/seoss12",
        )

        # Load combined multimodal features (text + code)
        train_ds, val_ds, test_ds = MultimodalDataset.from_artifacts(
            text_path="data/features/seoss12/text_embeddings.npy",
            code_path="data/features/seoss12/code_signals_bm25.npz",
            splits_dir="data/splits/seoss12",
        )

Context Features (CPPR-15):
    Extract temporal and metadata context features.

    Usage:
        from cppr.features import ContextFeatureExtractor, ContextFeatureDataset

        # Extract features from SEOSS data
        extractor = ContextFeatureExtractor.from_seoss(
            data_dir="data/processed/seoss12",
            output_dir="data/features/seoss12",
        )

        # Get features for a single issue
        features = extractor.get_features("DERBY-5772")

        # Load as PyTorch Dataset
        train_ds, val_ds, test_ds = ContextFeatureDataset.from_artifacts(
            context_dir="data/features/seoss12",
            splits_dir="data/splits/seoss12",
        )

Full Multimodal Dataset (CPPR-16):
    Unified dataset combining all modalities for model training.

    Usage:
        from cppr.features import get_multimodal_dataloaders, FullMultimodalDataset

        # Full multimodal with all features
        train_loader, val_loader, test_loader = get_multimodal_dataloaders(
            feature_dir="data/features/seoss12",
            splits_dir="data/splits/seoss12",
        )

        # Text-only baseline
        train_loader, val_loader, test_loader = get_multimodal_dataloaders(
            feature_dir="data/features/seoss12",
            splits_dir="data/splits/seoss12",
            use_code=False,
            use_temporal=False,
            use_metadata=False,
        )
"""

from cppr.features.code_dataset import (
    CodeSignalDataset,
    MultimodalDataset,
    create_code_dataloaders,
    create_multimodal_dataloaders,
    validate_code_datasets,
    validate_modality_alignment,
)
from cppr.features.context_features import (
    ISSUE_TYPE_VOCAB,
    PRIORITY_MAPPING,
    ContextFeatureDataset,
    ContextFeatureExtractor,
)
from cppr.features.extractors import (
    BM25Extractor,
    CodeSignalExtractor,
    TFIDFExtractor,
    compute_project_centroids,
    compute_sparsity_stats,
    create_extractor,
    verify_matrix_shape,
)
from cppr.features.multimodal import (
    FullMultimodalDataset,
    MultimodalBatch,
    generate_multimodal_metadata,
    get_multimodal_dataloaders,
    multimodal_collate,
    multimodal_collate_dense,
    validate_multimodal_dataset,
)
from cppr.features.text_dataset import (
    TextEmbeddingDataset,
    create_text_dataloaders,
    validate_text_datasets,
)
from cppr.features.text_embeddings import (
    TextEmbeddingGenerator,
    preprocess_issue_text,
)
from cppr.features.validation import (
    QualityReport,
    validate_code_signals,
)

__all__ = [
    # Modules
    "embeddings",
    "text_embeddings",
    "text_dataset",
    "code_signals",
    "code_dataset",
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
    # Validation (code signals)
    "validate_code_signals",
    "QualityReport",
    # Text embeddings (CPPR-13)
    "TextEmbeddingGenerator",
    "preprocess_issue_text",
    "TextEmbeddingDataset",
    "create_text_dataloaders",
    "validate_text_datasets",
    # Code signals dataset (CPPR-14)
    "CodeSignalDataset",
    "create_code_dataloaders",
    "validate_code_datasets",
    # Multimodal (CPPR-16)
    "MultimodalDataset",
    "create_multimodal_dataloaders",
    "validate_modality_alignment",
    # Context features (CPPR-15)
    "context_features",
    "ContextFeatureExtractor",
    "ContextFeatureDataset",
    "ISSUE_TYPE_VOCAB",
    "PRIORITY_MAPPING",
    # Full multimodal (CPPR-16)
    "multimodal",
    "FullMultimodalDataset",
    "MultimodalBatch",
    "multimodal_collate",
    "multimodal_collate_dense",
    "get_multimodal_dataloaders",
    "generate_multimodal_metadata",
    "validate_multimodal_dataset",
]
