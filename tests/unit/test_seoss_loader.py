"""Tests for SEOSS data loader.

Tests cover both SQLite and Parquet loading functionality.

Usage:
    uv run pytest tests/unit/test_seoss_loader.py -v
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from cppr.data import (
    SEOSSLoader,
    SEOSSParquetLoader,
    SEOSSSQLiteLoader,
    get_available_projects,
)

# =============================================================================
# Test Fixtures
# =============================================================================

SEOSS_SQLITE_DIR = Path("data/raw/seoss33_sqlite")
SEOSS_PARQUET_DIR = Path("data/processed/seoss33")


@pytest.fixture
def temp_sqlite_db(tmp_path: Path) -> Path:
    """Create a temporary SQLite database with test data."""
    db_path = tmp_path / "test_project.sqlite3"
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Create schema matching SEOSS structure
    cursor.execute("""
        CREATE TABLE meta (key text NOT NULL, value text NOT NULL)
    """)

    cursor.execute("""
        CREATE TABLE issue (
            issue_id text NOT NULL UNIQUE,
            type text,
            created_date text,
            created_date_zoned text,
            updated_date text,
            updated_date_zoned text,
            resolved_date text,
            resolved_date_zoned text,
            summary text,
            description text,
            priority text,
            status text,
            resolution text,
            assignee text,
            assignee_username text,
            reporter text,
            reporter_username text
        )
    """)

    cursor.execute("""
        CREATE TABLE change_set (
            commit_hash text NOT NULL UNIQUE,
            committed_date text,
            committed_date_zoned text,
            message text,
            author text,
            author_email text,
            is_merge integer
        )
    """)

    cursor.execute("""
        CREATE TABLE change_set_link (
            commit_hash text NOT NULL,
            issue_id text NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE code_change (
            commit_hash text NOT NULL,
            file_path text,
            old_file_path text,
            change_type text,
            is_deleted integer,
            sum_added_lines integer,
            sum_removed_lines integer
        )
    """)

    # Insert test data
    cursor.execute("""
        INSERT INTO meta VALUES ('project', 'test_project')
    """)

    # Insert issues
    issues_data = [
        (
            "TEST-1",
            "Bug",
            "2024-01-01",
            None,
            "2024-01-05",
            None,
            "2024-01-05",
            None,
            "Fix null pointer exception",
            "This bug causes a crash when X is null.",
            "High",
            "Closed",
            "Fixed",
            "dev1",
            "dev1",
            "user1",
            "user1",
        ),
        (
            "TEST-2",
            "Feature",
            "2024-01-02",
            None,
            "2024-01-10",
            None,
            None,
            None,
            "Add new API endpoint",
            "We need a new /health endpoint.",
            "Medium",
            "Open",
            None,
            "dev2",
            "dev2",
            "user2",
            "user2",
        ),
        (
            "TEST-3",
            "Task",
            "2024-01-03",
            None,
            "2024-01-08",
            None,
            "2024-01-08",
            None,
            "Update documentation",
            "Docs need updating for v2.0 release.",
            "Low",
            "Closed",
            "Done",
            None,
            None,
            "user3",
            "user3",
        ),
    ]

    cursor.executemany(
        """
        INSERT INTO issue VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """,
        issues_data,
    )

    # Insert commits
    commits_data = [
        ("abc123", "2024-01-04", None, "Fix NPE in handler", "Dev One", "dev1@test.com", 0),
        ("def456", "2024-01-05", None, "Add null check", "Dev One", "dev1@test.com", 0),
        ("ghi789", "2024-01-08", None, "Merge PR #42", "Dev Two", "dev2@test.com", 1),
    ]

    cursor.executemany(
        """
        INSERT INTO change_set VALUES (?, ?, ?, ?, ?, ?, ?)
    """,
        commits_data,
    )

    # Link issues to commits
    links_data = [
        ("abc123", "TEST-1"),
        ("def456", "TEST-1"),
        ("ghi789", "TEST-3"),
    ]

    cursor.executemany(
        """
        INSERT INTO change_set_link VALUES (?, ?)
    """,
        links_data,
    )

    # Insert file changes
    files_data = [
        ("abc123", "src/main/Handler.java", None, "MODIFY", 0, 10, 5),
        ("abc123", "src/test/HandlerTest.java", None, "ADD", 0, 50, 0),
        ("def456", "src/main/Handler.java", None, "MODIFY", 0, 3, 1),
        ("ghi789", "docs/README.md", None, "MODIFY", 0, 20, 10),
    ]

    cursor.executemany(
        """
        INSERT INTO code_change VALUES (?, ?, ?, ?, ?, ?, ?)
    """,
        files_data,
    )

    conn.commit()
    conn.close()

    return db_path


@pytest.fixture
def temp_parquet_file(tmp_path: Path) -> Path:
    """Create a temporary Parquet file with test data."""
    parquet_path = tmp_path / "test_project.parquet"

    data = {
        "issue_key": ["TEST-1", "TEST-2", "TEST-3"],
        "issue_type": ["Bug", "Feature", "Task"],
        "created_at": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
        "resolved_at": pd.to_datetime(["2024-01-05", pd.NaT, "2024-01-08"]),
        "title": [
            "Fix null pointer exception",
            "Add new API endpoint",
            "Update documentation",
        ],
        "body": [
            "This bug causes a crash when X is null.",
            "We need a new /health endpoint.",
            "Docs need updating for v2.0 release.",
        ],
        "priority": ["High", "Medium", "Low"],
        "status": ["Closed", "Open", "Closed"],
        "resolution": ["Fixed", None, "Done"],
        "assignee": ["dev1", "dev2", None],
        "reporter": ["user1", "user2", "user3"],
        "code_signals": [
            {
                "commits": ["abc123", "def456"],
                "files": ["src/main/Handler.java", "src/test/HandlerTest.java"],
                "commit_count": 2,
                "file_count": 2,
                "lines_added": 63,
                "lines_removed": 6,
            },
            {
                "commits": [],
                "files": [],
                "commit_count": 0,
                "file_count": 0,
                "lines_added": 0,
                "lines_removed": 0,
            },
            {
                "commits": ["ghi789"],
                "files": ["docs/README.md"],
                "commit_count": 1,
                "file_count": 1,
                "lines_added": 20,
                "lines_removed": 10,
            },
        ],
        "project": ["test_project"] * 3,
        "source": ["SEOSS33"] * 3,
    }

    df = pd.DataFrame(data)
    df.to_parquet(parquet_path, engine="pyarrow", compression="snappy")

    return parquet_path


@pytest.fixture
def temp_parquet_dir(tmp_path: Path, temp_parquet_file: Path) -> Path:
    """Create a directory with multiple Parquet files."""
    parquet_dir = tmp_path / "multi_project"
    parquet_dir.mkdir()

    # Copy the test file as two different projects
    import shutil

    shutil.copy(temp_parquet_file, parquet_dir / "project_a.parquet")
    shutil.copy(temp_parquet_file, parquet_dir / "project_b.parquet")

    # Update project names in files
    df_a = pd.read_parquet(parquet_dir / "project_a.parquet")
    df_a["project"] = "project_a"
    df_a.to_parquet(parquet_dir / "project_a.parquet")

    df_b = pd.read_parquet(parquet_dir / "project_b.parquet")
    df_b["project"] = "project_b"
    df_b.to_parquet(parquet_dir / "project_b.parquet")

    return parquet_dir


# =============================================================================
# SQLite Loader Tests
# =============================================================================


class TestSEOSSSQLiteLoader:
    """Tests for SQLite loader functionality."""

    def test_loader_init_file_not_found(self, tmp_path: Path) -> None:
        """Should raise error if database doesn't exist."""
        with pytest.raises(FileNotFoundError, match="Database not found"):
            SEOSSSQLiteLoader(tmp_path / "nonexistent.sqlite3")

    def test_loader_init_success(self, temp_sqlite_db: Path) -> None:
        """Should initialize successfully with valid database."""
        loader = SEOSSSQLiteLoader(temp_sqlite_db)
        assert loader.db_path == temp_sqlite_db

    def test_context_manager(self, temp_sqlite_db: Path) -> None:
        """Should work as context manager."""
        with SEOSSSQLiteLoader(temp_sqlite_db) as loader:
            assert loader._conn is not None

        # Connection should be closed after exiting context
        assert loader._conn is None

    def test_load_issues(self, temp_sqlite_db: Path) -> None:
        """Should load all issues with proper columns."""
        with SEOSSSQLiteLoader(temp_sqlite_db) as loader:
            df = loader.load_issues()

            assert len(df) == 3
            assert "issue_key" in df.columns
            assert "title" in df.columns
            assert "code_signals" in df.columns
            assert "project" in df.columns

    def test_load_issues_with_code_signals(self, temp_sqlite_db: Path) -> None:
        """Should build code_signals correctly."""
        with SEOSSSQLiteLoader(temp_sqlite_db) as loader:
            df = loader.load_issues()

            # TEST-1 has 2 commits
            test1 = df[df["issue_key"] == "TEST-1"].iloc[0]
            assert test1["code_signals"]["commit_count"] == 2
            assert "abc123" in test1["code_signals"]["commits"]
            assert "def456" in test1["code_signals"]["commits"]

            # TEST-2 has no commits
            test2 = df[df["issue_key"] == "TEST-2"].iloc[0]
            assert test2["code_signals"]["commit_count"] == 0
            assert test2["code_signals"]["commits"] == []

    def test_load_issues_caching(self, temp_sqlite_db: Path) -> None:
        """Should cache issues DataFrame."""
        with SEOSSSQLiteLoader(temp_sqlite_db) as loader:
            df1 = loader.load_issues()
            df2 = loader.load_issues()

            # Same object reference means caching is working
            assert df1 is df2

    def test_load_issues_no_cache(self, temp_sqlite_db: Path) -> None:
        """Should reload when caching disabled."""
        with SEOSSSQLiteLoader(temp_sqlite_db) as loader:
            df1 = loader.load_issues(use_cache=True)
            df2 = loader.load_issues(use_cache=False)

            # Different object but same content
            assert df1 is not df2
            assert len(df1) == len(df2)

    def test_get_issue(self, temp_sqlite_db: Path) -> None:
        """Should retrieve single issue by key."""
        with SEOSSSQLiteLoader(temp_sqlite_db) as loader:
            issue = loader.get_issue("TEST-1")

            assert issue["issue_key"] == "TEST-1"
            assert issue["title"] == "Fix null pointer exception"
            assert isinstance(issue["code_signals"], dict)

    def test_get_issue_not_found(self, temp_sqlite_db: Path) -> None:
        """Should raise error for non-existent issue."""
        with (
            SEOSSSQLiteLoader(temp_sqlite_db) as loader,
            pytest.raises(ValueError, match="Issue not found"),
        ):
            loader.get_issue("NONEXISTENT-999")

    def test_get_trace_links(self, temp_sqlite_db: Path) -> None:
        """Should retrieve commit trace links for issue."""
        with SEOSSSQLiteLoader(temp_sqlite_db) as loader:
            links = loader.get_trace_links("TEST-1")

            assert len(links) == 2
            assert links[0]["commit_hash"] in ["abc123", "def456"]
            assert "files" in links[0]

    def test_get_trace_links_empty(self, temp_sqlite_db: Path) -> None:
        """Should return empty list for issue without commits."""
        with SEOSSSQLiteLoader(temp_sqlite_db) as loader:
            links = loader.get_trace_links("TEST-2")
            assert links == []

    def test_get_commit_files(self, temp_sqlite_db: Path) -> None:
        """Should retrieve files changed in a commit."""
        with SEOSSSQLiteLoader(temp_sqlite_db) as loader:
            files = loader.get_commit_files("abc123")

            assert len(files) == 2
            assert "src/main/Handler.java" in files
            assert "src/test/HandlerTest.java" in files

    def test_get_schema(self, temp_sqlite_db: Path) -> None:
        """Should return database schema."""
        with SEOSSSQLiteLoader(temp_sqlite_db) as loader:
            schema = loader.get_schema()

            assert "issue" in schema
            assert "change_set" in schema
            assert "code_change" in schema
            assert "issue_id" in schema["issue"]

    def test_validate_data(self, temp_sqlite_db: Path) -> None:
        """Should return validation statistics."""
        with SEOSSSQLiteLoader(temp_sqlite_db) as loader:
            stats = loader.validate_data()

            assert stats["total_issues"] == 3
            assert stats["issues_with_code"] == 2  # TEST-1 and TEST-3
            assert stats["code_coverage"] == pytest.approx(2 / 3)
            assert stats["missing_titles"] == 0

    def test_requires_connection(self, temp_sqlite_db: Path) -> None:
        """Should error if connection not open."""
        loader = SEOSSSQLiteLoader(temp_sqlite_db)

        with pytest.raises(RuntimeError, match="Database connection not open"):
            loader.load_issues()


# =============================================================================
# Parquet Loader Tests
# =============================================================================


class TestSEOSSParquetLoader:
    """Tests for Parquet loader functionality."""

    def test_loader_init_file_not_found(self, tmp_path: Path) -> None:
        """Should raise error if path doesn't exist."""
        with pytest.raises(FileNotFoundError, match="Path not found"):
            SEOSSParquetLoader(tmp_path / "nonexistent.parquet")

    def test_loader_init_success(self, temp_parquet_file: Path) -> None:
        """Should initialize successfully with valid file."""
        loader = SEOSSParquetLoader(temp_parquet_file)
        assert loader.path == temp_parquet_file

    def test_load_issues_single_file(self, temp_parquet_file: Path) -> None:
        """Should load issues from single Parquet file."""
        loader = SEOSSParquetLoader(temp_parquet_file)
        df = loader.load_issues()

        assert len(df) == 3
        assert "issue_key" in df.columns
        assert "code_signals" in df.columns

    def test_load_issues_multi_project(self, temp_parquet_dir: Path) -> None:
        """Should load issues from multiple Parquet files."""
        loader = SEOSSParquetLoader(temp_parquet_dir, multi_project=True)
        df = loader.load_issues()

        assert len(df) == 6  # 3 issues * 2 projects
        assert set(df["project"].unique()) == {"project_a", "project_b"}

    def test_load_issues_with_project_filter(self, temp_parquet_dir: Path) -> None:
        """Should filter by project name."""
        loader = SEOSSParquetLoader(temp_parquet_dir, projects=["project_a"])
        df = loader.load_issues()

        assert len(df) == 3
        assert df["project"].unique() == ["project_a"]

    def test_load_issues_caching(self, temp_parquet_file: Path) -> None:
        """Should cache loaded DataFrame."""
        loader = SEOSSParquetLoader(temp_parquet_file)
        df1 = loader.load_issues()
        df2 = loader.load_issues()

        assert df1 is df2

    def test_get_issue(self, temp_parquet_file: Path) -> None:
        """Should retrieve single issue by key."""
        loader = SEOSSParquetLoader(temp_parquet_file)
        issue = loader.get_issue("TEST-1")

        assert issue["issue_key"] == "TEST-1"
        assert issue["title"] == "Fix null pointer exception"

    def test_get_issue_not_found(self, temp_parquet_file: Path) -> None:
        """Should raise error for non-existent issue."""
        loader = SEOSSParquetLoader(temp_parquet_file)

        with pytest.raises(ValueError, match="Issue not found"):
            loader.get_issue("NONEXISTENT-999")

    def test_get_trace_links(self, temp_parquet_file: Path) -> None:
        """Should extract trace links from code_signals."""
        loader = SEOSSParquetLoader(temp_parquet_file)
        links = loader.get_trace_links("TEST-1")

        assert len(links) == 2
        assert links[0]["commit_hash"] in ["abc123", "def456"]

    def test_get_commit_files_returns_empty(self, temp_parquet_file: Path) -> None:
        """Should return empty list (per-commit files not available in Parquet)."""
        loader = SEOSSParquetLoader(temp_parquet_file)

        # Parquet format doesn't have per-commit file info
        files = loader.get_commit_files("abc123")

        assert files == []

    def test_list_projects(self, temp_parquet_dir: Path) -> None:
        """Should list available projects."""
        loader = SEOSSParquetLoader(temp_parquet_dir, multi_project=True)
        projects = loader.list_projects()

        assert "project_a" in projects
        assert "project_b" in projects

    def test_validate_data(self, temp_parquet_file: Path) -> None:
        """Should return validation statistics."""
        loader = SEOSSParquetLoader(temp_parquet_file)
        stats = loader.validate_data()

        assert stats["total_issues"] == 3
        assert stats["issues_with_code"] == 2
        assert stats["code_coverage"] == pytest.approx(2 / 3)


# =============================================================================
# Factory Tests
# =============================================================================


class TestSEOSSLoaderFactory:
    """Tests for SEOSSLoader factory class."""

    def test_from_sqlite(self, temp_sqlite_db: Path) -> None:
        """Should create SQLite loader."""
        loader = SEOSSLoader.from_sqlite(temp_sqlite_db)

        assert isinstance(loader, SEOSSSQLiteLoader)
        assert loader.db_path == temp_sqlite_db

    def test_from_parquet(self, temp_parquet_file: Path) -> None:
        """Should create Parquet loader for single file."""
        loader = SEOSSLoader.from_parquet(temp_parquet_file)

        assert isinstance(loader, SEOSSParquetLoader)
        assert loader.path == temp_parquet_file

    def test_from_parquet_dir(self, temp_parquet_dir: Path) -> None:
        """Should create multi-project Parquet loader."""
        loader = SEOSSLoader.from_parquet_dir(temp_parquet_dir)

        assert isinstance(loader, SEOSSParquetLoader)
        assert loader.multi_project is True


# =============================================================================
# Utility Function Tests
# =============================================================================


class TestUtilityFunctions:
    """Tests for utility functions."""

    def test_get_available_projects_empty(self, tmp_path: Path) -> None:
        """Should return empty lists for non-existent directories."""
        projects = get_available_projects(
            sqlite_dir=tmp_path / "sqlite",
            parquet_dir=tmp_path / "parquet",
        )

        assert projects["sqlite"] == []
        assert projects["parquet"] == []

    def test_get_available_projects(
        self,
        temp_sqlite_db: Path,
        temp_parquet_dir: Path,
    ) -> None:
        """Should list available projects."""
        projects = get_available_projects(
            sqlite_dir=temp_sqlite_db.parent,
            parquet_dir=temp_parquet_dir,
        )

        assert "test_project" in projects["sqlite"]
        assert "project_a" in projects["parquet"]


# =============================================================================
# Integration Tests with Real Data
# =============================================================================


@pytest.mark.skipif(
    not SEOSS_SQLITE_DIR.exists(),
    reason="SEOSS SQLite data not available",
)
class TestSEOSSRealSQLite:
    """Integration tests with real SEOSS SQLite data."""

    def test_load_kafka_sqlite(self) -> None:
        """Should load Kafka issues from SQLite."""
        db_path = SEOSS_SQLITE_DIR / "kafka.sqlite3"
        if not db_path.exists():
            pytest.skip("kafka.sqlite3 not available")

        with SEOSSLoader.from_sqlite(db_path) as loader:
            df = loader.load_issues()

            assert len(df) >= 5000  # Kafka has ~6K issues
            assert "issue_key" in df.columns
            assert df["project"].iloc[0] == "kafka"

    def test_kafka_code_coverage(self) -> None:
        """Should have reasonable code coverage for Kafka."""
        db_path = SEOSS_SQLITE_DIR / "kafka.sqlite3"
        if not db_path.exists():
            pytest.skip("kafka.sqlite3 not available")

        with SEOSSLoader.from_sqlite(db_path) as loader:
            stats = loader.validate_data()

            # Kafka should have decent code coverage
            assert stats["code_coverage"] >= 0.30


@pytest.mark.skipif(
    not SEOSS_PARQUET_DIR.exists(),
    reason="SEOSS Parquet data not available",
)
class TestSEOSSRealParquet:
    """Integration tests with real SEOSS Parquet data."""

    def test_load_all_projects(self) -> None:
        """Should load all projects from Parquet."""
        loader = SEOSSLoader.from_parquet_dir(SEOSS_PARQUET_DIR)
        projects = loader.list_projects()

        assert len(projects) >= 30  # SEOSS33 has 33 projects

    def test_load_kafka_parquet(self) -> None:
        """Should load Kafka issues from Parquet."""
        parquet_path = SEOSS_PARQUET_DIR / "kafka.parquet"
        if not parquet_path.exists():
            pytest.skip("kafka.parquet not available")

        loader = SEOSSLoader.from_parquet(parquet_path)
        df = loader.load_issues()

        assert len(df) >= 5000
        assert df["source"].iloc[0] == "SEOSS33"

    def test_multi_project_loading(self) -> None:
        """Should load multiple projects efficiently."""
        loader = SEOSSLoader.from_parquet_dir(
            SEOSS_PARQUET_DIR,
            projects=["kafka", "hadoop", "spark"],
        )
        df = loader.load_issues()

        projects_loaded = set(df["project"].unique())
        expected = {"kafka", "hadoop", "spark"}

        # Only check projects that actually exist
        assert projects_loaded.issubset(expected) or expected.issubset(projects_loaded)
