"""Data schemas for CPPR.

Pydantic models defining the core data structures used throughout the project.
"""

from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, Field


class Issue(BaseModel):
    """GitHub issue representation.

    Attributes:
        number: Issue number within the repository.
        title: Issue title.
        body: Issue body/description (may be None).
        created_at: When the issue was created.
        closed_at: When the issue was closed (None if still open).
        state: Current state ('open' or 'closed').
        html_url: URL to the issue on GitHub.
        user_login: Username of the issue author.
    """

    number: int
    title: str
    body: str | None = None
    created_at: datetime
    closed_at: datetime | None = None
    state: str = "open"
    html_url: str | None = None
    user_login: str | None = None

    @property
    def text(self) -> str:
        """Concatenated title and body for text processing."""
        if self.body:
            return f"{self.title}\n\n{self.body}"
        return self.title


class LabeledIssue(Issue):
    """Issue with routing labels.

    Extends Issue with label information for supervised learning.

    Attributes:
        labels: List of all labels on the issue.
        routing_label: The primary routing label (e.g., sig/api-machinery).
        pr_numbers: List of linked PR numbers (for code signal extraction).
    """

    labels: list[str] = Field(default_factory=list)
    routing_label: str | None = None
    pr_numbers: list[int] = Field(default_factory=list)


class CodeSignal(BaseModel):
    """Code proximity signal for an issue.

    Represents the connection between an issue and code changes.

    Attributes:
        issue_number: The issue this signal belongs to.
        pr_number: The PR that links to this issue.
        files_changed: List of file paths modified in the PR.
        file_embeddings: Pre-computed embeddings for changed files.
        centroid: Aggregated embedding for all file changes.
    """

    issue_number: int
    pr_number: int | None = None
    files_changed: list[str] = Field(default_factory=list)
    file_embeddings: list[list[float]] | None = None
    centroid: list[float] | None = None

    @property
    def has_code_link(self) -> bool:
        """Check if this signal has actual code linkage."""
        return self.pr_number is not None and len(self.files_changed) > 0


class RepoState(BaseModel):
    """Repository state at a point in time.

    Used for tracking temporal evolution and drift detection.

    Attributes:
        timestamp: When this state was captured.
        label_distribution: Mapping of labels to issue counts.
        active_labels: Labels with at least one issue.
        total_issues: Total number of issues at this time.
    """

    timestamp: datetime
    label_distribution: dict[str, int] = Field(default_factory=dict)
    active_labels: list[str] = Field(default_factory=list)
    total_issues: int = 0


class TrainingExample(BaseModel):
    """A single training example for the model.

    Combines issue text with label and optional code signal.

    Attributes:
        issue: The source issue.
        label_id: Numeric ID of the routing label.
        label_name: String name of the routing label.
        code_signal: Optional code proximity signal.
        temporal_weight: Weight based on recency (for CPPR).
    """

    issue: LabeledIssue
    label_id: int
    label_name: str
    code_signal: CodeSignal | None = None
    temporal_weight: Annotated[float, Field(ge=0.0, le=1.0)] = 1.0
