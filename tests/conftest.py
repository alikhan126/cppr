"""Pytest configuration and fixtures for CPPR tests."""

from collections.abc import Generator
from datetime import datetime

import pytest

from cppr.config.settings import Settings
from cppr.data.schemas import CodeSignal, Issue, LabeledIssue


@pytest.fixture
def sample_issue() -> Issue:
    """Create a sample Issue for testing."""
    return Issue(
        number=1234,
        title="API server crashes on startup",
        body="When starting the API server with flag --enable-feature=x, it crashes.\n\n"
        "```\npanic: runtime error\n```\n\nExpected: Server starts normally.",
        created_at=datetime(2024, 1, 15, 10, 30, 0),
        closed_at=datetime(2024, 1, 20, 14, 45, 0),
        state="closed",
        html_url="https://github.com/kubernetes/kubernetes/issues/1234",
        user_login="testuser",
    )


@pytest.fixture
def sample_labeled_issue() -> LabeledIssue:
    """Create a sample LabeledIssue for testing."""
    return LabeledIssue(
        number=1234,
        title="API server crashes on startup",
        body="When starting the API server with flag --enable-feature=x, it crashes.",
        created_at=datetime(2024, 1, 15, 10, 30, 0),
        closed_at=datetime(2024, 1, 20, 14, 45, 0),
        state="closed",
        labels=["sig/api-machinery", "kind/bug", "priority/critical-urgent"],
        routing_label="sig/api-machinery",
        pr_numbers=[5678, 5679],
    )


@pytest.fixture
def sample_code_signal() -> CodeSignal:
    """Create a sample CodeSignal for testing."""
    return CodeSignal(
        issue_number=1234,
        pr_number=5678,
        files_changed=[
            "pkg/apiserver/server.go",
            "pkg/apiserver/config.go",
            "staging/src/k8s.io/apiserver/pkg/server/options.go",
        ],
    )


@pytest.fixture
def test_settings() -> Settings:
    """Create test settings with defaults."""
    return Settings(
        seed=42,
        deterministic=True,
    )


@pytest.fixture(autouse=True)
def reset_settings_cache() -> Generator[None, None, None]:
    """Reset the settings cache before each test."""
    from cppr.config.settings import get_settings

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
