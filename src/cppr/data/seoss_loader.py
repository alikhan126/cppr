"""SEOSS Dataset Loader for CPPR.

This module provides a robust data loader for the SEOSS (Software Engineering
Open Source Sustainability) dataset, which contains 278K+ issues across 33
Java open-source projects with pre-extracted code signals.

The loader supports both SQLite (raw) and Parquet (processed) data sources:
- SQLite: Best for exploratory analysis and ad-hoc queries
- Parquet: Best for ML pipeline (faster loading, smaller footprint)

Usage:
    from cppr.data import SEOSSLoader

    # Load from SQLite
    with SEOSSLoader.from_sqlite("data/raw/seoss33_sqlite/kafka.sqlite3") as loader:
        issues = loader.load_issues()
        stats = loader.validate_data()

    # Load from Parquet (recommended for ML)
    loader = SEOSSLoader.from_parquet("data/processed/seoss33/kafka.parquet")
    issues = loader.load_issues()

    # Load multiple projects
    loader = SEOSSLoader.from_parquet_dir("data/processed/seoss33")
    all_issues = loader.load_issues()  # All projects combined

References:
    - SEOSS Dataset: https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/EZFMEO
    - Contains: issue metadata, commit links, file changes
"""

from __future__ import annotations

import sqlite3
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
from loguru import logger

if TYPE_CHECKING:
    pass


# =============================================================================
# Schema Constants
# =============================================================================


class SEOSSTable:
    """SEOSS SQLite table names."""

    ISSUE = "issue"
    CHANGE_SET = "change_set"
    CHANGE_SET_LINK = "change_set_link"
    CODE_CHANGE = "code_change"
    META = "meta"
    ISSUE_COMPONENT = "issue_component"
    ISSUE_COMMENT = "issue_comment"
    ISSUE_LINK = "issue_link"


# Column mappings from SQLite to normalized names
COLUMN_MAPPING = {
    "issue_id": "issue_key",
    "type": "issue_type",
    "created_date": "created_at",
    "resolved_date": "resolved_at",
    "summary": "title",
    "description": "body",
}


# =============================================================================
# Base Loader Interface
# =============================================================================


class SEOSSLoaderBase(ABC):
    """Abstract base class for SEOSS data loaders."""

    @abstractmethod
    def load_issues(self, use_cache: bool = True) -> pd.DataFrame:
        """Load all issues as a DataFrame.

        Args:
            use_cache: Whether to use cached results.

        Returns:
            DataFrame with columns:
                - issue_key: Unique issue identifier (e.g., "KAFKA-1234")
                - issue_type: Issue type (Bug, Feature, etc.)
                - created_at: Creation timestamp
                - resolved_at: Resolution timestamp (None if unresolved)
                - title: Issue title/summary
                - body: Issue description
                - priority: Priority level
                - status: Current status
                - resolution: Resolution type
                - assignee: Assigned developer
                - reporter: Issue reporter
                - code_signals: Dict with commits, files, and metrics
                - project: Project name
        """

    @abstractmethod
    def get_issue(self, issue_key: str) -> dict[str, Any]:
        """Get a single issue by its key.

        Args:
            issue_key: The issue identifier (e.g., "KAFKA-1234").

        Returns:
            Dictionary with issue data.

        Raises:
            ValueError: If issue not found.
        """

    @abstractmethod
    def get_trace_links(self, issue_key: str) -> list[dict[str, Any]]:
        """Get commit trace links for an issue.

        Args:
            issue_key: The issue identifier.

        Returns:
            List of commit dictionaries with:
                - commit_hash: SHA of the commit
                - message: Commit message
                - commit_date: Commit timestamp
                - author: Author name
                - files: List of changed files (if available)
        """

    @abstractmethod
    def get_commit_files(self, commit_hash: str) -> list[str]:
        """Get list of files changed in a commit.

        Args:
            commit_hash: The commit SHA.

        Returns:
            List of file paths.
        """

    def validate_data(self) -> dict[str, Any]:
        """Run data quality checks.

        Returns:
            Dictionary with validation metrics:
                - total_issues: Total issue count
                - issues_with_code: Issues with trace links
                - code_coverage: Fraction with trace links
                - missing_titles: Count of missing titles
                - missing_bodies: Count of missing bodies
                - date_range: (min_date, max_date) tuple
        """
        df = self.load_issues()

        # Calculate code coverage
        if "code_signals" in df.columns:
            has_code = df["code_signals"].apply(
                lambda x: x.get("commit_count", 0) > 0 if isinstance(x, dict) else False
            )
        else:
            has_code = pd.Series([False] * len(df))

        return {
            "total_issues": len(df),
            "issues_with_code": int(has_code.sum()),
            "code_coverage": float(has_code.mean()) if len(df) > 0 else 0.0,
            "missing_titles": int(df["title"].isna().sum()),
            "missing_bodies": int(df["body"].isna().sum()),
            "date_range": (
                str(df["created_at"].min()) if len(df) > 0 else None,
                str(df["created_at"].max()) if len(df) > 0 else None,
            ),
            "projects": df["project"].unique().tolist() if "project" in df.columns else [],
        }


# =============================================================================
# SQLite Loader
# =============================================================================


class SEOSSSQLiteLoader(SEOSSLoaderBase):
    """Load SEOSS data from SQLite database.

    Best for exploratory analysis with SQL query flexibility.

    Example:
        with SEOSSSQLiteLoader("data/raw/seoss33_sqlite/kafka.sqlite3") as loader:
            issues = loader.load_issues()
            print(f"Loaded {len(issues)} issues")
    """

    def __init__(self, db_path: str | Path) -> None:
        """Initialize the SQLite loader.

        Args:
            db_path: Path to the SQLite database file.

        Raises:
            FileNotFoundError: If database file doesn't exist.
        """
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database not found: {db_path}")

        self._conn: sqlite3.Connection | None = None
        self._cache: dict[str, pd.DataFrame] = {}
        self._project_name = self.db_path.stem

    def __enter__(self) -> SEOSSSQLiteLoader:
        """Open database connection."""
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        return self

    def __exit__(self, *args: object) -> None:
        """Close database connection."""
        if self._conn:
            self._conn.close()
            self._conn = None
        self._cache.clear()

    def _ensure_connection(self) -> None:
        """Ensure database connection is open."""
        if self._conn is None:
            raise RuntimeError(
                "Database connection not open. Use 'with' statement or call __enter__()."
            )

    def load_issues(self, use_cache: bool = True) -> pd.DataFrame:
        """Load all issues with code signals.

        Args:
            use_cache: Whether to use cached results.

        Returns:
            DataFrame with all issues and their code signals.
        """
        self._ensure_connection()

        cache_key = "issues"
        if use_cache and cache_key in self._cache:
            return self._cache[cache_key]

        logger.debug(f"Loading issues from {self._project_name}")

        # Load base issues
        issues_df = pd.read_sql_query(
            """
            SELECT
                issue_id,
                type as issue_type,
                created_date as created_at,
                resolved_date as resolved_at,
                summary as title,
                description as body,
                priority,
                status,
                resolution,
                assignee,
                reporter
            FROM issue
            WHERE summary IS NOT NULL
            """,
            self._conn,
        )

        # Rename to match normalized schema
        issues_df = issues_df.rename(columns={"issue_id": "issue_key"})

        # Load commit links
        commit_links = pd.read_sql_query(
            """
            SELECT
                csl.issue_id as issue_key,
                cs.commit_hash,
                cs.message as commit_message,
                cs.committed_date as commit_date,
                cs.author,
                cs.is_merge
            FROM change_set_link csl
            JOIN change_set cs ON csl.commit_hash = cs.commit_hash
            """,
            self._conn,
        )

        # Load file changes
        file_changes = pd.read_sql_query(
            """
            SELECT
                commit_hash,
                file_path,
                change_type,
                sum_added_lines,
                sum_removed_lines
            FROM code_change
            """,
            self._conn,
        )

        # Build code signals for each issue
        commits_by_issue = commit_links.groupby("issue_key")
        files_by_commit = file_changes.groupby("commit_hash")

        def build_code_signals(issue_key: str) -> dict[str, Any]:
            """Build code signals dict for one issue."""
            try:
                commits = commits_by_issue.get_group(issue_key)
            except KeyError:
                return {
                    "commits": [],
                    "files": [],
                    "commit_count": 0,
                    "file_count": 0,
                    "lines_added": 0,
                    "lines_removed": 0,
                }

            commit_hashes = commits["commit_hash"].tolist()

            # Get files for these commits
            all_files = []
            total_added = 0
            total_removed = 0

            for commit_hash in commit_hashes:
                try:
                    commit_files = files_by_commit.get_group(commit_hash)
                    all_files.extend(commit_files["file_path"].tolist())
                    total_added += commit_files["sum_added_lines"].fillna(0).sum()
                    total_removed += commit_files["sum_removed_lines"].fillna(0).sum()
                except KeyError:
                    continue

            unique_files = list(set(all_files))

            return {
                "commits": commit_hashes,
                "files": unique_files,
                "commit_count": len(commit_hashes),
                "file_count": len(unique_files),
                "lines_added": int(total_added),
                "lines_removed": int(total_removed),
            }

        issues_df["code_signals"] = issues_df["issue_key"].apply(build_code_signals)
        issues_df["project"] = self._project_name
        issues_df["source"] = "SEOSS33"

        # Convert date columns
        for col in ["created_at", "resolved_at"]:
            if col in issues_df.columns:
                issues_df[col] = pd.to_datetime(issues_df[col], errors="coerce")

        if use_cache:
            self._cache[cache_key] = issues_df

        logger.info(f"Loaded {len(issues_df)} issues from {self._project_name}")
        return issues_df

    def get_issue(self, issue_key: str) -> dict[str, Any]:
        """Get a single issue by key.

        Args:
            issue_key: The issue identifier.

        Returns:
            Dictionary with issue data.

        Raises:
            ValueError: If issue not found.
        """
        df = self.load_issues()
        issue = df[df["issue_key"] == issue_key]

        if issue.empty:
            raise ValueError(f"Issue not found: {issue_key}")

        result: dict[str, Any] = issue.iloc[0].to_dict()
        return result

    def get_trace_links(self, issue_key: str) -> list[dict[str, Any]]:
        """Get commit trace links for an issue.

        Args:
            issue_key: The issue identifier.

        Returns:
            List of commit dictionaries.
        """
        self._ensure_connection()

        query = """
        SELECT
            cs.commit_hash,
            cs.message,
            cs.committed_date as commit_date,
            cs.author,
            cs.author_email,
            cs.is_merge
        FROM change_set_link csl
        JOIN change_set cs ON csl.commit_hash = cs.commit_hash
        WHERE csl.issue_id = ?
        ORDER BY cs.committed_date
        """

        df = pd.read_sql_query(query, self._conn, params=(issue_key,))

        # Add files for each commit
        commits: list[dict[str, Any]] = df.to_dict("records")
        for commit in commits:
            commit["files"] = self.get_commit_files(commit["commit_hash"])

        return commits

    def get_commit_files(self, commit_hash: str) -> list[str]:
        """Get files changed in a commit.

        Args:
            commit_hash: The commit SHA.

        Returns:
            List of file paths.
        """
        self._ensure_connection()

        query = """
        SELECT file_path
        FROM code_change
        WHERE commit_hash = ?
        """

        df = pd.read_sql_query(query, self._conn, params=(commit_hash,))
        files: list[str] = df["file_path"].tolist()
        return files

    def get_schema(self) -> dict[str, list[str]]:
        """Get database schema information.

        Returns:
            Dictionary mapping table names to column names.
        """
        self._ensure_connection()
        assert self._conn is not None  # For type checker

        cursor = self._conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = [row[0] for row in cursor.fetchall()]

        schema = {}
        for table in tables:
            cursor.execute(f"PRAGMA table_info({table})")  # noqa: S608
            columns = [row[1] for row in cursor.fetchall()]
            schema[table] = columns

        return schema


# =============================================================================
# Parquet Loader
# =============================================================================


class SEOSSParquetLoader(SEOSSLoaderBase):
    """Load SEOSS data from Parquet files.

    Best for ML pipelines with faster loading and smaller footprint.

    Example:
        # Single project
        loader = SEOSSParquetLoader("data/processed/seoss33/kafka.parquet")
        issues = loader.load_issues()

        # Multiple projects
        loader = SEOSSParquetLoader("data/processed/seoss33", multi_project=True)
        all_issues = loader.load_issues()
    """

    def __init__(
        self,
        path: str | Path,
        multi_project: bool = False,
        projects: list[str] | None = None,
    ) -> None:
        """Initialize the Parquet loader.

        Args:
            path: Path to Parquet file or directory.
            multi_project: If True, load all projects from directory.
            projects: Optional list of project names to load (when multi_project=True).

        Raises:
            FileNotFoundError: If path doesn't exist.
        """
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Path not found: {path}")

        self.multi_project = multi_project or self.path.is_dir()
        self.projects = projects
        self._cache: pd.DataFrame | None = None

    def _list_parquet_files(self) -> list[Path]:
        """List all Parquet files to load."""
        if self.path.is_file():
            return [self.path]

        files = sorted(self.path.glob("*.parquet"))
        # Exclude summary file
        files = [f for f in files if not f.name.startswith("_")]

        if self.projects:
            files = [f for f in files if f.stem in self.projects]

        return files

    def load_issues(self, use_cache: bool = True) -> pd.DataFrame:
        """Load issues from Parquet file(s).

        Args:
            use_cache: Whether to use cached results.

        Returns:
            DataFrame with all issues.
        """
        if use_cache and self._cache is not None:
            return self._cache

        files = self._list_parquet_files()
        if not files:
            raise ValueError(f"No Parquet files found in {self.path}")

        dfs = []
        for file_path in files:
            df = pd.read_parquet(file_path)
            dfs.append(df)
            logger.debug(f"Loaded {len(df)} issues from {file_path.name}")

        result = pd.concat(dfs, ignore_index=True)

        if use_cache:
            self._cache = result

        logger.info(f"Loaded {len(result)} total issues from {len(files)} file(s)")
        return result

    def get_issue(self, issue_key: str) -> dict[str, Any]:
        """Get a single issue by key.

        Args:
            issue_key: The issue identifier.

        Returns:
            Dictionary with issue data.

        Raises:
            ValueError: If issue not found.
        """
        df = self.load_issues()
        issue = df[df["issue_key"] == issue_key]

        if issue.empty:
            raise ValueError(f"Issue not found: {issue_key}")

        result: dict[str, Any] = issue.iloc[0].to_dict()
        return result

    def get_trace_links(self, issue_key: str) -> list[dict[str, Any]]:
        """Get commit trace links for an issue.

        Args:
            issue_key: The issue identifier.

        Returns:
            List of commit dictionaries (extracted from code_signals).
        """
        issue = self.get_issue(issue_key)
        code_signals = issue.get("code_signals", {})

        if not isinstance(code_signals, dict):
            return []

        commits = code_signals.get("commits", [])
        files = code_signals.get("files", [])

        # Return simplified trace links (no detailed commit info in Parquet)
        return [{"commit_hash": commit_hash, "files": files} for commit_hash in commits]

    def get_commit_files(self, commit_hash: str) -> list[str]:  # noqa: ARG002
        """Get files changed in a commit.

        Note: In Parquet mode, files are aggregated per issue, not per commit.

        Args:
            commit_hash: The commit SHA.

        Returns:
            List of file paths (empty for Parquet loader).
        """
        # In Parquet format, we don't have per-commit file info
        # The commit_hash param is required by the interface but not used here
        logger.warning(
            "get_commit_files() not supported for Parquet loader. "
            "Use SQLite loader for per-commit file information."
        )
        return []

    def list_projects(self) -> list[str]:
        """List available projects.

        Returns:
            List of project names.
        """
        files = self._list_parquet_files()
        return [f.stem for f in files]


# =============================================================================
# Factory Function
# =============================================================================


class SEOSSLoader:
    """Factory class for creating SEOSS data loaders.

    This class provides convenient factory methods to create the appropriate
    loader based on data source (SQLite or Parquet).

    Examples:
        # Load from SQLite (with context manager)
        with SEOSSLoader.from_sqlite("data/raw/seoss33_sqlite/kafka.sqlite3") as loader:
            issues = loader.load_issues()

        # Load from Parquet (no context manager needed)
        loader = SEOSSLoader.from_parquet("data/processed/seoss33/kafka.parquet")
        issues = loader.load_issues()

        # Load all projects from Parquet directory
        loader = SEOSSLoader.from_parquet_dir("data/processed/seoss33")
        all_issues = loader.load_issues()
    """

    @staticmethod
    def from_sqlite(db_path: str | Path) -> SEOSSSQLiteLoader:
        """Create a SQLite-based loader.

        Args:
            db_path: Path to the SQLite database file.

        Returns:
            SEOSSSQLiteLoader instance (use with 'with' statement).
        """
        return SEOSSSQLiteLoader(db_path)

    @staticmethod
    def from_parquet(
        path: str | Path,
        projects: list[str] | None = None,
    ) -> SEOSSParquetLoader:
        """Create a Parquet-based loader.

        Args:
            path: Path to Parquet file or directory.
            projects: Optional list of project names to load.

        Returns:
            SEOSSParquetLoader instance.
        """
        return SEOSSParquetLoader(path, projects=projects)

    @staticmethod
    def from_parquet_dir(
        directory: str | Path,
        projects: list[str] | None = None,
    ) -> SEOSSParquetLoader:
        """Create a loader for multiple projects from a directory.

        Args:
            directory: Directory containing Parquet files.
            projects: Optional list of project names to load.

        Returns:
            SEOSSParquetLoader instance configured for multi-project loading.
        """
        return SEOSSParquetLoader(directory, multi_project=True, projects=projects)


# =============================================================================
# Utility Functions
# =============================================================================


def get_available_projects(
    sqlite_dir: str | Path = "data/raw/seoss33_sqlite",
    parquet_dir: str | Path = "data/processed/seoss33",
) -> dict[str, list[str]]:
    """Get list of available projects from both sources.

    Args:
        sqlite_dir: Directory with SQLite files.
        parquet_dir: Directory with Parquet files.

    Returns:
        Dictionary with 'sqlite' and 'parquet' project lists.
    """
    sqlite_path = Path(sqlite_dir)
    parquet_path = Path(parquet_dir)

    return {
        "sqlite": [f.stem for f in sorted(sqlite_path.glob("*.sqlite3"))]
        if sqlite_path.exists()
        else [],
        "parquet": [
            f.stem for f in sorted(parquet_path.glob("*.parquet")) if not f.name.startswith("_")
        ]
        if parquet_path.exists()
        else [],
    }


def load_project_summary(
    parquet_dir: str | Path = "data/processed/seoss33",
) -> pd.DataFrame:
    """Load the project summary from extraction.

    Args:
        parquet_dir: Directory with Parquet files.

    Returns:
        DataFrame with project statistics.
    """
    summary_path = Path(parquet_dir) / "_summary.parquet"
    if not summary_path.exists():
        raise FileNotFoundError(f"Summary file not found: {summary_path}")

    return pd.read_parquet(summary_path)
