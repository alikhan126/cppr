"""Code Signal Extractors for CPPR.

This module implements the Strategy Pattern for code signal extraction,
supporting both BM25 and TF-IDF algorithms for creating document-term matrices
from file path trace links.

Key Design:
- Abstract base class (CodeSignalExtractor) defines the interface
- BM25Extractor: Custom implementation using correct document-term matrix math
- TFIDFExtractor: sklearn wrapper for ablation study comparison
- Factory function for config-driven instantiation

Critical Implementation Note:
    The BM25 implementation builds a proper document-term matrix where:
    - Rows = issues (documents)
    - Columns = vocabulary (unique file paths)

    This is NOT query-to-document similarity (which would produce n×n matrix).

Usage:
    from cppr.features.extractors import create_extractor, BM25Extractor

    # Create from config
    config = {"type": "bm25", "k1": 1.5, "b": 0.75}
    extractor = create_extractor(config)

    # Fit and transform
    file_paths_per_issue = [["src/App.java", "pom.xml"], ["src/Test.java"], ...]
    extractor.fit(file_paths_per_issue)
    signals = extractor.transform(file_paths_per_issue)

    # Verify shape: (n_issues, vocab_size), NOT (n_issues, n_issues)
    assert signals.shape == (len(file_paths_per_issue), len(extractor.vocabulary_))

References:
    - BM25 Wikipedia: https://en.wikipedia.org/wiki/Okapi_BM25
    - Elasticsearch BM25: https://www.elastic.co/blog/practical-bm25-part-2
"""

from __future__ import annotations

import json
import pickle
from abc import ABC, abstractmethod
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from loguru import logger
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

if TYPE_CHECKING:
    import numpy.typing as npt
    from scipy.sparse import csr_matrix


# =============================================================================
# Type Aliases
# =============================================================================

FilePathList = list[str]
FilePathCorpus = list[FilePathList]


# =============================================================================
# Abstract Base Class
# =============================================================================


class CodeSignalExtractor(ABC):
    """Abstract base class for code signal extractors.

    Implements the Strategy Pattern for swappable feature extraction.
    All extractors produce document-term matrices where:
    - Rows = documents (issues)
    - Columns = vocabulary (unique file paths)

    The output is always L2-normalized for cosine similarity compatibility.

    Attributes:
        KIND: String identifier for the extractor type.
        vocabulary_: Mapping from file path to column index (set after fit).
        inverse_vocabulary_: Mapping from column index to file path.
    """

    KIND: str = "base"

    def __init__(self, normalize_output: bool = True, max_files_per_issue: int = 100) -> None:
        """Initialize the extractor.

        Args:
            normalize_output: Whether to L2-normalize output vectors.
            max_files_per_issue: Maximum files to consider per issue (cap outliers).
        """
        self.normalize_output = normalize_output
        self.max_files_per_issue = max_files_per_issue
        self.vocabulary_: dict[str, int] = {}
        self.inverse_vocabulary_: dict[int, str] = {}
        self._is_fitted = False

    @property
    def vocab_size(self) -> int:
        """Return vocabulary size."""
        return len(self.vocabulary_)

    @abstractmethod
    def fit(self, file_paths_corpus: FilePathCorpus) -> CodeSignalExtractor:
        """Fit the extractor on a corpus of file path lists.

        Args:
            file_paths_corpus: List of file path lists, one per issue.
                Example: [["src/App.java", "pom.xml"], ["src/Test.java"], ...]

        Returns:
            Self for method chaining.
        """

    @abstractmethod
    def transform(self, file_paths_corpus: FilePathCorpus) -> csr_matrix:
        """Transform file paths to sparse signal matrix.

        Args:
            file_paths_corpus: List of file path lists, one per issue.

        Returns:
            Sparse CSR matrix of shape (n_issues, vocab_size).
            Each row is L2-normalized if normalize_output=True.
        """

    def fit_transform(self, file_paths_corpus: FilePathCorpus) -> csr_matrix:
        """Fit and transform in one step.

        Args:
            file_paths_corpus: List of file path lists, one per issue.

        Returns:
            Sparse CSR matrix of shape (n_issues, vocab_size).
        """
        self.fit(file_paths_corpus)
        return self.transform(file_paths_corpus)

    def _preprocess_paths(self, file_paths: FilePathList) -> FilePathList:
        """Preprocess a list of file paths.

        - Normalize path separators
        - Remove whitespace
        - Cap at max_files_per_issue
        - Filter empty strings

        Args:
            file_paths: Raw file path list.

        Returns:
            Cleaned file path list.
        """
        cleaned = []
        for path in file_paths[: self.max_files_per_issue]:
            # Normalize separators and whitespace
            path = path.strip().replace("\\", "/")
            if path:
                cleaned.append(path)
        return cleaned

    def _build_vocabulary(self, file_paths_corpus: FilePathCorpus) -> None:
        """Build vocabulary from corpus.

        Args:
            file_paths_corpus: List of file path lists.
        """
        all_paths: set[str] = set()
        for file_paths in file_paths_corpus:
            cleaned = self._preprocess_paths(file_paths)
            all_paths.update(cleaned)

        # Sort for deterministic ordering
        sorted_paths = sorted(all_paths)
        self.vocabulary_ = {path: idx for idx, path in enumerate(sorted_paths)}
        self.inverse_vocabulary_ = {idx: path for path, idx in self.vocabulary_.items()}

        logger.info(f"Built vocabulary with {len(self.vocabulary_)} unique file paths")

    def _normalize_matrix(self, matrix: csr_matrix) -> csr_matrix:
        """L2-normalize rows of a sparse matrix.

        Args:
            matrix: Sparse matrix to normalize.

        Returns:
            L2-normalized sparse matrix.
        """
        if self.normalize_output:
            # Handle edge case: empty matrix (0 features)
            if matrix.shape[1] == 0:
                return matrix
            return normalize(matrix, norm="l2", axis=1)
        return matrix

    def get_vocabulary_stats(self) -> dict[str, Any]:
        """Get vocabulary statistics.

        Returns:
            Dictionary with vocabulary stats.
        """
        if not self._is_fitted:
            raise RuntimeError("Extractor not fitted. Call fit() first.")

        return {
            "vocab_size": self.vocab_size,
            "sample_paths": list(self.vocabulary_.keys())[:10],
        }

    def save(self, path: str | Path) -> None:
        """Save fitted extractor to disk.

        Args:
            path: Path to save pickle file.
        """
        if not self._is_fitted:
            raise RuntimeError("Extractor not fitted. Call fit() first.")

        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info(f"Saved {self.KIND} extractor to {path}")

    @classmethod
    def load(cls, path: str | Path) -> CodeSignalExtractor:
        """Load fitted extractor from disk.

        Args:
            path: Path to pickle file.

        Returns:
            Loaded extractor instance.
        """
        with open(path, "rb") as f:
            extractor: CodeSignalExtractor = pickle.load(f)
        logger.info(f"Loaded {extractor.KIND} extractor from {path}")
        return extractor

    def save_vocabulary(self, path: str | Path) -> None:
        """Save vocabulary to JSON file.

        Args:
            path: Path to JSON file.
        """
        if not self._is_fitted:
            raise RuntimeError("Extractor not fitted. Call fit() first.")

        with open(path, "w") as f:
            json.dump(self.vocabulary_, f, indent=2)
        logger.info(f"Saved vocabulary ({self.vocab_size} paths) to {path}")


# =============================================================================
# BM25 Extractor
# =============================================================================


class BM25Extractor(CodeSignalExtractor):
    """BM25 code signal extractor.

    Implements the Okapi BM25 ranking function to create document-term matrices.
    This is a custom implementation that correctly computes the document-term
    matrix (NOT query-to-document similarity).

    BM25 Formula:
        score(d, t) = IDF(t) × (TF(t,d) × (k1 + 1)) / (TF(t,d) + k1 × (1 - b + b × (L/avgL)))

    Where:
        - IDF(t) = log((N - df(t) + 0.5) / (df(t) + 0.5) + 1)
        - TF(t,d) = frequency of term t in document d
        - L = document length (total terms in document)
        - avgL = average document length across corpus
        - k1 = term frequency saturation parameter (default: 1.5)
        - b = length normalization parameter (default: 0.75)

    Attributes:
        k1: Term frequency saturation parameter (higher = slower saturation).
        b: Length normalization parameter (0 = no normalization, 1 = full).
        idf_: IDF scores per vocabulary term (set after fit).
        avg_doc_length_: Average document length from training corpus.
        doc_freq_: Document frequency per term.

    Example:
        >>> extractor = BM25Extractor(k1=1.5, b=0.75)
        >>> corpus = [["src/App.java", "pom.xml"], ["src/Test.java"]]
        >>> extractor.fit(corpus)
        >>> signals = extractor.transform(corpus)
        >>> assert signals.shape == (2, 3)  # 2 issues, 3 unique paths
    """

    KIND = "bm25"

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        normalize_output: bool = True,
        max_files_per_issue: int = 100,
        min_df: int = 1,
    ) -> None:
        """Initialize BM25 extractor.

        Args:
            k1: Term frequency saturation parameter (standard: 1.5).
                Higher values = slower saturation of term frequency.
            b: Length normalization parameter (standard: 0.75).
                0 = no normalization, 1 = full normalization.
            normalize_output: Whether to L2-normalize output vectors.
            max_files_per_issue: Maximum files per issue (cap outliers).
            min_df: Minimum document frequency for vocabulary inclusion.
        """
        super().__init__(normalize_output, max_files_per_issue)
        self.k1 = k1
        self.b = b
        self.min_df = min_df

        # Fitted attributes
        self.idf_: npt.NDArray[np.floating[Any]] | None = None
        self.avg_doc_length_: float = 0.0
        self.doc_freq_: dict[str, int] = {}
        self.n_docs_: int = 0

    def fit(self, file_paths_corpus: FilePathCorpus) -> BM25Extractor:
        """Fit BM25 model on training corpus.

        Computes:
        1. Vocabulary from unique file paths
        2. Document frequencies per term
        3. IDF scores per term
        4. Average document length

        Args:
            file_paths_corpus: List of file path lists (training set only!).

        Returns:
            Self for method chaining.
        """
        logger.info(f"Fitting BM25 on {len(file_paths_corpus)} documents")

        # Count document frequencies
        doc_freq: Counter[str] = Counter()
        total_length = 0
        n_docs = len(file_paths_corpus)

        for file_paths in file_paths_corpus:
            cleaned = self._preprocess_paths(file_paths)
            unique_paths = set(cleaned)
            doc_freq.update(unique_paths)
            total_length += len(cleaned)

        # Filter by min_df and build vocabulary
        self.doc_freq_ = {path: count for path, count in doc_freq.items() if count >= self.min_df}

        sorted_paths = sorted(self.doc_freq_.keys())
        self.vocabulary_ = {path: idx for idx, path in enumerate(sorted_paths)}
        self.inverse_vocabulary_ = {idx: path for path, idx in self.vocabulary_.items()}

        # Compute statistics
        self.n_docs_ = n_docs
        self.avg_doc_length_ = total_length / n_docs if n_docs > 0 else 1.0

        # Compute IDF for each term in vocabulary
        # BM25 IDF formula: log((N - df + 0.5) / (df + 0.5) + 1)
        self.idf_ = np.zeros(self.vocab_size, dtype=np.float64)
        for path, idx in self.vocabulary_.items():
            df = self.doc_freq_[path]
            idf = np.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            self.idf_[idx] = idf

        self._is_fitted = True

        logger.info(
            f"BM25 fitted: vocab_size={self.vocab_size}, "
            f"avg_doc_length={self.avg_doc_length_:.2f}, "
            f"n_docs={self.n_docs_}"
        )

        return self

    def transform(self, file_paths_corpus: FilePathCorpus) -> csr_matrix:
        """Transform file paths to BM25 score matrix.

        Computes BM25 score for each (document, term) pair:
            score = IDF × (TF × (k1 + 1)) / (TF + k1 × (1 - b + b × (L / avgL)))

        Args:
            file_paths_corpus: List of file path lists.

        Returns:
            Sparse CSR matrix of shape (n_docs, vocab_size).
            Each row is L2-normalized if normalize_output=True.

        Raises:
            RuntimeError: If extractor not fitted.
        """
        if not self._is_fitted or self.idf_ is None:
            raise RuntimeError("Extractor not fitted. Call fit() first.")

        n_docs = len(file_paths_corpus)

        # Build sparse matrix using COO format (efficient for construction)
        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []

        for doc_idx, file_paths in enumerate(file_paths_corpus):
            cleaned = self._preprocess_paths(file_paths)

            # Count term frequencies in this document
            tf_counts = Counter(cleaned)
            doc_length = len(cleaned)

            # Compute BM25 score for each term
            for path, tf in tf_counts.items():
                if path not in self.vocabulary_:
                    # OOV path (not in training vocab) - skip
                    continue

                term_idx = self.vocabulary_[path]
                idf = self.idf_[term_idx]

                # BM25 formula
                # score = IDF × (TF × (k1 + 1)) / (TF + k1 × (1 - b + b × (L / avgL)))
                numerator = tf * (self.k1 + 1.0)
                denominator = tf + self.k1 * (
                    1.0 - self.b + self.b * (doc_length / self.avg_doc_length_)
                )
                score = idf * (numerator / denominator)

                rows.append(doc_idx)
                cols.append(term_idx)
                data.append(score)

        # Create sparse matrix
        matrix = sparse.coo_matrix(
            (data, (rows, cols)),
            shape=(n_docs, self.vocab_size),
            dtype=np.float64,
        ).tocsr()

        # L2 normalize
        matrix = self._normalize_matrix(matrix)

        total_elements = n_docs * self.vocab_size
        sparsity = 1 - (matrix.nnz / total_elements) if total_elements > 0 else 1.0
        logger.debug(
            f"Transformed {n_docs} docs: "
            f"shape={matrix.shape}, "
            f"nnz={matrix.nnz}, "
            f"sparsity={sparsity:.2%}"
        )

        return matrix

    def get_bm25_params(self) -> dict[str, Any]:
        """Get BM25 parameters and statistics.

        Returns:
            Dictionary with model parameters and fitted stats.
        """
        return {
            "kind": self.KIND,
            "k1": self.k1,
            "b": self.b,
            "min_df": self.min_df,
            "vocab_size": self.vocab_size,
            "n_docs_fitted": self.n_docs_,
            "avg_doc_length": self.avg_doc_length_,
            "normalize_output": self.normalize_output,
            "max_files_per_issue": self.max_files_per_issue,
        }


# =============================================================================
# TF-IDF Extractor
# =============================================================================


class TFIDFExtractor(CodeSignalExtractor):
    """TF-IDF code signal extractor.

    Wraps sklearn's TfidfVectorizer for ablation study comparison with BM25.
    Uses the same preprocessing and vocabulary as BM25Extractor.

    Parameters:
        - sublinear_tf=True: Apply log(1 + tf) to dampen high frequencies
        - norm='l2': L2-normalize output vectors

    Note:
        This extractor treats each file path as a token and joins them
        with spaces to create "documents" for sklearn's vectorizer.

    Example:
        >>> extractor = TFIDFExtractor()
        >>> corpus = [["src/App.java", "pom.xml"], ["src/Test.java"]]
        >>> extractor.fit(corpus)
        >>> signals = extractor.transform(corpus)
        >>> assert signals.shape == (2, 3)  # 2 issues, 3 unique paths
    """

    KIND = "tfidf"

    def __init__(
        self,
        sublinear_tf: bool = True,
        normalize_output: bool = True,
        max_files_per_issue: int = 100,
        min_df: int = 1,
    ) -> None:
        """Initialize TF-IDF extractor.

        Args:
            sublinear_tf: Whether to apply log(1 + tf) to term frequencies.
            normalize_output: Whether to L2-normalize output vectors.
            max_files_per_issue: Maximum files per issue (cap outliers).
            min_df: Minimum document frequency for vocabulary inclusion.
        """
        super().__init__(normalize_output, max_files_per_issue)
        self.sublinear_tf = sublinear_tf
        self.min_df = min_df

        # Internal sklearn vectorizer
        self._vectorizer: TfidfVectorizer | None = None

    def _paths_to_text(self, file_paths: FilePathList) -> str:
        """Convert file paths to space-separated text for sklearn.

        Each path is treated as a token. Paths are quoted to handle
        special characters.

        Args:
            file_paths: List of file paths.

        Returns:
            Space-separated string of paths.
        """
        cleaned = self._preprocess_paths(file_paths)
        # Use pipe separator to avoid issues with spaces in paths
        # sklearn will tokenize on whitespace
        return " ".join(f'"{p}"' for p in cleaned)

    def _tokenizer(self, text: str) -> list[str]:
        """Custom tokenizer that extracts quoted paths.

        This is a method (not a local function) so it can be pickled.

        Args:
            text: Space-separated quoted paths.

        Returns:
            List of paths that exist in vocabulary.
        """
        import re

        # Extract paths from quotes
        paths = re.findall(r'"([^"]+)"', text)
        return [p for p in paths if p in self.vocabulary_]

    def fit(self, file_paths_corpus: FilePathCorpus) -> TFIDFExtractor:
        """Fit TF-IDF model on training corpus.

        Args:
            file_paths_corpus: List of file path lists (training set only!).

        Returns:
            Self for method chaining.
        """
        logger.info(f"Fitting TF-IDF on {len(file_paths_corpus)} documents")

        # Build vocabulary manually (same as BM25)
        self._build_vocabulary(file_paths_corpus)

        # Configure sklearn vectorizer with method tokenizer (picklable)
        self._vectorizer = TfidfVectorizer(
            tokenizer=self._tokenizer,
            vocabulary=self.vocabulary_,
            sublinear_tf=self.sublinear_tf,
            norm="l2" if self.normalize_output else None,
            min_df=1,  # We already filtered vocab
        )

        # Convert corpus to text and fit
        texts = [self._paths_to_text(paths) for paths in file_paths_corpus]
        self._vectorizer.fit(texts)

        self._is_fitted = True

        logger.info(f"TF-IDF fitted: vocab_size={self.vocab_size}")

        return self

    def transform(self, file_paths_corpus: FilePathCorpus) -> csr_matrix:
        """Transform file paths to TF-IDF score matrix.

        Args:
            file_paths_corpus: List of file path lists.

        Returns:
            Sparse CSR matrix of shape (n_docs, vocab_size).

        Raises:
            RuntimeError: If extractor not fitted.
        """
        if not self._is_fitted or self._vectorizer is None:
            raise RuntimeError("Extractor not fitted. Call fit() first.")

        texts = [self._paths_to_text(paths) for paths in file_paths_corpus]
        matrix = self._vectorizer.transform(texts)

        logger.debug(
            f"Transformed {len(file_paths_corpus)} docs: shape={matrix.shape}, nnz={matrix.nnz}"
        )

        return matrix

    def get_tfidf_params(self) -> dict[str, Any]:
        """Get TF-IDF parameters.

        Returns:
            Dictionary with model parameters.
        """
        return {
            "kind": self.KIND,
            "sublinear_tf": self.sublinear_tf,
            "min_df": self.min_df,
            "vocab_size": self.vocab_size,
            "normalize_output": self.normalize_output,
            "max_files_per_issue": self.max_files_per_issue,
        }


# =============================================================================
# Factory Function
# =============================================================================


ExtractorType = Literal["bm25", "tfidf"]


def create_extractor(
    config: dict[str, Any] | None = None,
    extractor_type: ExtractorType = "bm25",
) -> CodeSignalExtractor:
    """Create a code signal extractor from configuration.

    Factory function implementing the Strategy Pattern for config-driven
    extractor instantiation.

    Args:
        config: Configuration dictionary with:
            - type: "bm25" or "tfidf" (optional, uses extractor_type if missing)
            - k1: BM25 term frequency saturation (default: 1.5)
            - b: BM25 length normalization (default: 0.75)
            - sublinear_tf: TF-IDF sublinear TF (default: True)
            - normalize: L2 normalization (default: True)
            - max_files: Max files per issue (default: 100)
            - min_df: Minimum document frequency (default: 1)
        extractor_type: Default extractor type if not in config.

    Returns:
        Configured extractor instance.

    Example:
        >>> config = {"type": "bm25", "k1": 1.5, "b": 0.75}
        >>> extractor = create_extractor(config)
        >>> assert isinstance(extractor, BM25Extractor)

        >>> config = {"type": "tfidf", "sublinear_tf": True}
        >>> extractor = create_extractor(config)
        >>> assert isinstance(extractor, TFIDFExtractor)
    """
    if config is None:
        config = {}

    # Get extractor type from config or default
    ext_type = config.get("type", extractor_type)

    # Common parameters
    normalize = config.get("normalize", config.get("normalize_output", True))
    max_files = config.get("max_files", config.get("max_files_per_issue", 100))
    min_df = config.get("min_df", 1)

    if ext_type == "bm25":
        k1 = config.get("k1", 1.5)
        b = config.get("b", 0.75)

        return BM25Extractor(
            k1=k1,
            b=b,
            normalize_output=normalize,
            max_files_per_issue=max_files,
            min_df=min_df,
        )

    elif ext_type == "tfidf":
        sublinear_tf = config.get("sublinear_tf", True)

        return TFIDFExtractor(
            sublinear_tf=sublinear_tf,
            normalize_output=normalize,
            max_files_per_issue=max_files,
            min_df=min_df,
        )

    else:
        raise ValueError(f"Unknown extractor type: {ext_type}. Must be 'bm25' or 'tfidf'.")


# =============================================================================
# Utility Functions
# =============================================================================


def compute_project_centroids(
    signals: csr_matrix,
    project_ids: list[str],
    normalize: bool = True,
) -> dict[str, npt.NDArray[np.floating[Any]]]:
    """Compute centroid vectors for each project.

    Used as fallback for issues without trace links. The centroid is the
    mean of all signal vectors for a project.

    Args:
        signals: Sparse signal matrix (n_issues, vocab_size).
        project_ids: List of project IDs per issue.
        normalize: Whether to L2-normalize centroids.

    Returns:
        Dictionary mapping project ID to centroid vector.

    Example:
        >>> signals = sparse.random(100, 500, density=0.1)
        >>> projects = ["proj_a"] * 50 + ["proj_b"] * 50
        >>> centroids = compute_project_centroids(signals, projects)
        >>> assert len(centroids) == 2
        >>> assert centroids["proj_a"].shape == (500,)
    """
    unique_projects = sorted(set(project_ids))
    centroids: dict[str, npt.NDArray[np.floating[Any]]] = {}

    for project in unique_projects:
        # Get indices for this project
        indices = [i for i, p in enumerate(project_ids) if p == project]

        if not indices:
            continue

        # Extract rows and compute mean
        project_signals = signals[indices, :]
        centroid = np.asarray(project_signals.mean(axis=0)).flatten()

        # L2 normalize
        if normalize:
            norm = np.linalg.norm(centroid)
            if norm > 0:
                centroid = centroid / norm

        centroids[project] = centroid

    logger.info(f"Computed {len(centroids)} project centroids")
    return centroids


def compute_sparsity_stats(matrix: csr_matrix) -> dict[str, Any]:
    """Compute sparsity statistics for a signal matrix.

    Args:
        matrix: Sparse signal matrix.

    Returns:
        Dictionary with sparsity metrics:
            - total_elements: Total matrix elements
            - nnz: Number of non-zero elements
            - sparsity: Fraction of zero elements
            - nnz_per_row: Statistics on non-zeros per row
    """
    n_rows, n_cols = matrix.shape
    total = n_rows * n_cols
    nnz = matrix.nnz

    # Count non-zeros per row
    nnz_per_row = np.diff(matrix.indptr)

    return {
        "total_elements": total,
        "nnz": nnz,
        "sparsity": 1 - (nnz / total) if total > 0 else 1.0,
        "nnz_per_row_mean": float(np.mean(nnz_per_row)),
        "nnz_per_row_median": float(np.median(nnz_per_row)),
        "nnz_per_row_max": int(np.max(nnz_per_row)) if len(nnz_per_row) > 0 else 0,
        "nnz_per_row_min": int(np.min(nnz_per_row)) if len(nnz_per_row) > 0 else 0,
    }


def verify_matrix_shape(
    matrix: csr_matrix,
    n_issues: int,
    vocab_size: int,
) -> None:
    """Verify matrix has correct shape (n_issues, vocab_size).

    This is a critical check to ensure we're computing document-term matrix,
    NOT query-to-document similarity (which would be n_issues x n_issues).

    Args:
        matrix: Signal matrix to verify.
        n_issues: Expected number of issues (rows).
        vocab_size: Expected vocabulary size (columns).

    Raises:
        ValueError: If shape is incorrect.
    """
    if matrix.shape != (n_issues, vocab_size):
        raise ValueError(
            f"Matrix shape mismatch! Got {matrix.shape}, "
            f"expected ({n_issues}, {vocab_size}). "
            f"If shape is ({n_issues}, {n_issues}), you may be computing "
            "query-to-document similarity instead of document-term matrix."
        )

    logger.debug(f"Matrix shape verified: {matrix.shape}")
