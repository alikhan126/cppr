"""Tests for CPPR data schemas."""

from datetime import datetime

import pytest

from cppr.data.schemas import CodeSignal, Issue, LabeledIssue, RepoState, TrainingExample


class TestIssue:
    """Tests for the Issue model."""

    def test_issue_creation(self, sample_issue: Issue) -> None:
        """Test basic issue creation."""
        assert sample_issue.number == 1234
        assert sample_issue.title == "API server crashes on startup"
        assert sample_issue.state == "closed"

    def test_issue_text_property(self, sample_issue: Issue) -> None:
        """Test the text property combines title and body."""
        text = sample_issue.text
        assert sample_issue.title in text
        assert sample_issue.body is not None
        assert sample_issue.body in text

    def test_issue_text_without_body(self) -> None:
        """Test text property with no body."""
        issue = Issue(
            number=1,
            title="Title only",
            body=None,
            created_at=datetime.now(),
        )
        assert issue.text == "Title only"

    def test_issue_optional_fields(self) -> None:
        """Test issue with minimal required fields."""
        issue = Issue(
            number=1,
            title="Minimal issue",
            created_at=datetime.now(),
        )
        assert issue.body is None
        assert issue.closed_at is None
        assert issue.state == "open"


class TestLabeledIssue:
    """Tests for the LabeledIssue model."""

    def test_labeled_issue_creation(self, sample_labeled_issue: LabeledIssue) -> None:
        """Test labeled issue creation with routing label."""
        assert sample_labeled_issue.routing_label == "sig/api-machinery"
        assert "sig/api-machinery" in sample_labeled_issue.labels
        assert len(sample_labeled_issue.pr_numbers) == 2

    def test_labeled_issue_inherits_text(self, sample_labeled_issue: LabeledIssue) -> None:
        """Test that LabeledIssue inherits text property."""
        assert sample_labeled_issue.title in sample_labeled_issue.text


class TestCodeSignal:
    """Tests for the CodeSignal model."""

    def test_code_signal_creation(self, sample_code_signal: CodeSignal) -> None:
        """Test code signal creation."""
        assert sample_code_signal.issue_number == 1234
        assert sample_code_signal.pr_number == 5678
        assert len(sample_code_signal.files_changed) == 3

    def test_has_code_link_true(self, sample_code_signal: CodeSignal) -> None:
        """Test has_code_link returns True with PR and files."""
        assert sample_code_signal.has_code_link is True

    def test_has_code_link_false_no_pr(self) -> None:
        """Test has_code_link returns False without PR."""
        signal = CodeSignal(
            issue_number=1,
            pr_number=None,
            files_changed=["file.go"],
        )
        assert signal.has_code_link is False

    def test_has_code_link_false_no_files(self) -> None:
        """Test has_code_link returns False without files."""
        signal = CodeSignal(
            issue_number=1,
            pr_number=123,
            files_changed=[],
        )
        assert signal.has_code_link is False


class TestRepoState:
    """Tests for the RepoState model."""

    def test_repo_state_creation(self) -> None:
        """Test repo state creation."""
        state = RepoState(
            timestamp=datetime.now(),
            label_distribution={"sig/api-machinery": 100, "sig/apps": 50},
            active_labels=["sig/api-machinery", "sig/apps"],
            total_issues=150,
        )
        assert state.total_issues == 150
        assert len(state.active_labels) == 2


class TestTrainingExample:
    """Tests for the TrainingExample model."""

    def test_training_example_creation(self, sample_labeled_issue: LabeledIssue) -> None:
        """Test training example creation."""
        example = TrainingExample(
            issue=sample_labeled_issue,
            label_id=0,
            label_name="sig/api-machinery",
        )
        assert example.label_id == 0
        assert example.temporal_weight == 1.0

    def test_training_example_with_code_signal(
        self, sample_labeled_issue: LabeledIssue, sample_code_signal: CodeSignal
    ) -> None:
        """Test training example with code signal."""
        example = TrainingExample(
            issue=sample_labeled_issue,
            label_id=0,
            label_name="sig/api-machinery",
            code_signal=sample_code_signal,
            temporal_weight=0.8,
        )
        assert example.code_signal is not None
        assert example.temporal_weight == 0.8

    def test_temporal_weight_bounds(self, sample_labeled_issue: LabeledIssue) -> None:
        """Test temporal weight must be between 0 and 1."""
        with pytest.raises(ValueError):
            TrainingExample(
                issue=sample_labeled_issue,
                label_id=0,
                label_name="test",
                temporal_weight=1.5,
            )
