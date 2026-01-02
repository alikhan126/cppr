"""Unit tests for CPPR ExperimentTracker."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import mlflow
import pytest

from cppr.experiment.tracker import ExperimentTracker

if TYPE_CHECKING:
    from collections.abc import Generator


@pytest.fixture
def temp_tracking_uri() -> Generator[str, None, None]:
    """Create a temporary directory for MLflow tracking."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield str(tmpdir)


@pytest.fixture(autouse=True)
def _mock_git() -> Generator[MagicMock, None, None]:
    """Mock git commands to avoid dependency on git."""
    with patch("subprocess.run") as mock_run:
        # Mock successful git rev-parse HEAD
        mock_run.return_value = MagicMock(
            stdout="abc123def456\n",
            returncode=0,
        )
        yield mock_run


class TestExperimentTrackerInit:
    """Tests for ExperimentTracker initialization."""

    def test_tracker_creates_run(
        self,
        temp_tracking_uri: str,
    ) -> None:
        """Test that tracker creates an MLflow run successfully."""
        tracker = ExperimentTracker(
            experiment_name="test-experiment",
            run_name="test-run",
            tracking_uri=temp_tracking_uri,
            log_git_info=False,
        )

        assert tracker.run_id is not None
        assert tracker.experiment_name == "test-experiment"
        assert tracker.run_name == "test-run"

        tracker.end_run()

    def test_tracker_with_tags(
        self,
        temp_tracking_uri: str,
    ) -> None:
        """Test that initial tags are set correctly."""
        tags = {"model": "cppr", "phase": "test"}

        tracker = ExperimentTracker(
            experiment_name="test-experiment",
            run_name="tagged-run",
            tracking_uri=temp_tracking_uri,
            tags=tags,
            log_git_info=False,
        )

        client = mlflow.tracking.MlflowClient(tracking_uri=temp_tracking_uri)
        run = client.get_run(tracker.run_id)

        assert run.data.tags.get("model") == "cppr"
        assert run.data.tags.get("phase") == "test"

        tracker.end_run()

    def test_tracker_logs_system_info(
        self,
        temp_tracking_uri: str,
    ) -> None:
        """Test that system info is logged automatically."""
        tracker = ExperimentTracker(
            experiment_name="test-experiment",
            tracking_uri=temp_tracking_uri,
            log_system_info=True,
            log_git_info=False,
        )

        client = mlflow.tracking.MlflowClient(tracking_uri=temp_tracking_uri)
        run = client.get_run(tracker.run_id)

        # Check that system params are logged
        assert any(k.startswith("system/") for k in run.data.params)

        tracker.end_run()

    def test_tracker_context_manager(
        self,
        temp_tracking_uri: str,
    ) -> None:
        """Test that tracker works as context manager."""
        with ExperimentTracker(
            experiment_name="test-experiment",
            run_name="context-run",
            tracking_uri=temp_tracking_uri,
            log_git_info=False,
        ) as tracker:
            run_id = tracker.run_id

        # Run should be ended after exiting context
        client = mlflow.tracking.MlflowClient(tracking_uri=temp_tracking_uri)
        run = client.get_run(run_id)
        assert run.info.status == "FINISHED"


class TestLogParams:
    """Tests for parameter logging."""

    def test_log_simple_params(
        self,
        temp_tracking_uri: str,
    ) -> None:
        """Test logging simple parameters."""
        with ExperimentTracker(
            experiment_name="test-experiment",
            tracking_uri=temp_tracking_uri,
            log_git_info=False,
        ) as tracker:
            tracker.log_params(
                {
                    "learning_rate": 0.001,
                    "batch_size": 32,
                    "buffer_size": 10000,
                }
            )

            client = mlflow.tracking.MlflowClient(tracking_uri=temp_tracking_uri)
            run = client.get_run(tracker.run_id)

            assert run.data.params.get("learning_rate") == "0.001"
            assert run.data.params.get("batch_size") == "32"
            assert run.data.params.get("buffer_size") == "10000"

    def test_log_nested_params(
        self,
        temp_tracking_uri: str,
    ) -> None:
        """Test logging nested parameter dictionaries."""
        with ExperimentTracker(
            experiment_name="test-experiment",
            tracking_uri=temp_tracking_uri,
            log_git_info=False,
        ) as tracker:
            tracker.log_params(
                {
                    "model": {
                        "hidden_size": 768,
                        "num_layers": 12,
                    },
                }
            )

            client = mlflow.tracking.MlflowClient(tracking_uri=temp_tracking_uri)
            run = client.get_run(tracker.run_id)

            assert run.data.params.get("model/hidden_size") == "768"
            assert run.data.params.get("model/num_layers") == "12"


class TestLogMetrics:
    """Tests for metric logging."""

    def test_log_metrics_without_step(
        self,
        temp_tracking_uri: str,
    ) -> None:
        """Test logging metrics without step."""
        with ExperimentTracker(
            experiment_name="test-experiment",
            tracking_uri=temp_tracking_uri,
            log_git_info=False,
        ) as tracker:
            tracker.log_metrics(
                {
                    "train/loss": 0.5,
                    "train/accuracy": 0.85,
                }
            )

            client = mlflow.tracking.MlflowClient(tracking_uri=temp_tracking_uri)
            run = client.get_run(tracker.run_id)

            assert run.data.metrics.get("train/loss") == 0.5
            assert run.data.metrics.get("train/accuracy") == 0.85

    def test_log_metrics_with_step(
        self,
        temp_tracking_uri: str,
    ) -> None:
        """Test logging metrics with step values."""
        with ExperimentTracker(
            experiment_name="test-experiment",
            tracking_uri=temp_tracking_uri,
            log_git_info=False,
        ) as tracker:
            for step in range(5):
                tracker.log_metrics(
                    {"loss": 1.0 / (step + 1)},
                    step=step,
                )

            client = mlflow.tracking.MlflowClient(tracking_uri=temp_tracking_uri)
            history = client.get_metric_history(tracker.run_id, "loss")

            assert len(history) == 5
            assert history[0].step == 0
            assert history[4].step == 4

    def test_log_continual_learning_metrics(
        self,
        temp_tracking_uri: str,
    ) -> None:
        """Test logging CL-specific metrics (ACC, BWT, FWT)."""
        with ExperimentTracker(
            experiment_name="test-experiment",
            tracking_uri=temp_tracking_uri,
            log_git_info=False,
        ) as tracker:
            tracker.log_continual_learning_metrics(
                acc=0.82,
                bwt=-0.05,
                fwt=0.12,
                step=10,
            )

            client = mlflow.tracking.MlflowClient(tracking_uri=temp_tracking_uri)
            run = client.get_run(tracker.run_id)

            assert run.data.metrics.get("eval/acc") == 0.82
            assert run.data.metrics.get("eval/bwt") == -0.05
            assert run.data.metrics.get("eval/fwt") == 0.12


class TestLogArtifacts:
    """Tests for artifact logging."""

    def test_log_artifact(
        self,
        temp_tracking_uri: str,
    ) -> None:
        """Test logging a file as artifact."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("test content")
            temp_file = f.name

        with ExperimentTracker(
            experiment_name="test-experiment",
            tracking_uri=temp_tracking_uri,
            log_git_info=False,
        ) as tracker:
            tracker.log_artifact(temp_file, "data")

            # Verify artifact exists
            client = mlflow.tracking.MlflowClient(tracking_uri=temp_tracking_uri)
            artifacts = client.list_artifacts(tracker.run_id, "data")
            assert len(artifacts) > 0

        # Clean up
        Path(temp_file).unlink()

    def test_log_dict(
        self,
        temp_tracking_uri: str,
    ) -> None:
        """Test logging a dictionary as JSON artifact."""
        with ExperimentTracker(
            experiment_name="test-experiment",
            tracking_uri=temp_tracking_uri,
            log_git_info=False,
        ) as tracker:
            tracker.log_dict(
                {"accuracy": 0.9, "loss": 0.1},
                "metrics.json",
                "results",
            )

            client = mlflow.tracking.MlflowClient(tracking_uri=temp_tracking_uri)
            artifacts = client.list_artifacts(tracker.run_id, "results")
            artifact_names = [a.path for a in artifacts]
            assert "results/metrics.json" in artifact_names


class TestLogFigure:
    """Tests for matplotlib figure logging."""

    def test_log_figure(
        self,
        temp_tracking_uri: str,
    ) -> None:
        """Test logging matplotlib figure as artifact."""
        pytest.importorskip("matplotlib")
        import matplotlib.pyplot as plt

        with ExperimentTracker(
            experiment_name="test-experiment",
            tracking_uri=temp_tracking_uri,
            log_git_info=False,
        ) as tracker:
            fig, ax = plt.subplots()
            ax.plot([1, 2, 3], [1, 4, 9])
            tracker.log_figure(fig, "test_plot.png")
            plt.close(fig)

            client = mlflow.tracking.MlflowClient(tracking_uri=temp_tracking_uri)
            artifacts = client.list_artifacts(tracker.run_id, "figures")
            # Handle both string and bytes paths (MLflow version compatibility)
            artifact_names = []
            for a in artifacts:
                path = a.path
                if isinstance(path, bytes):
                    path = path.decode("utf-8")
                elif not isinstance(path, str):
                    path = str(path)
                artifact_names.append(path)
            # Check if expected artifact is present
            expected = "figures/test_plot.png"
            assert any(expected in str(name) for name in artifact_names), (
                f"Expected '{expected}' in artifacts, got: {artifact_names}"
            )


class TestTags:
    """Tests for tag management."""

    def test_set_tags(
        self,
        temp_tracking_uri: str,
    ) -> None:
        """Test setting multiple tags."""
        with ExperimentTracker(
            experiment_name="test-experiment",
            tracking_uri=temp_tracking_uri,
            log_git_info=False,
        ) as tracker:
            tracker.set_tags(
                {
                    "model": "random_replay",
                    "phase": "baseline",
                    "dataset": "kubernetes",
                }
            )

            client = mlflow.tracking.MlflowClient(tracking_uri=temp_tracking_uri)
            run = client.get_run(tracker.run_id)

            assert run.data.tags.get("model") == "random_replay"
            assert run.data.tags.get("phase") == "baseline"
            assert run.data.tags.get("dataset") == "kubernetes"

    def test_set_single_tag(
        self,
        temp_tracking_uri: str,
    ) -> None:
        """Test setting a single tag."""
        with ExperimentTracker(
            experiment_name="test-experiment",
            tracking_uri=temp_tracking_uri,
            log_git_info=False,
        ) as tracker:
            tracker.set_tag("status", "running")

            client = mlflow.tracking.MlflowClient(tracking_uri=temp_tracking_uri)
            run = client.get_run(tracker.run_id)

            assert run.data.tags.get("status") == "running"


class TestPerSigMetrics:
    """Tests for per-SIG metric logging."""

    def test_log_per_sig_metrics(
        self,
        temp_tracking_uri: str,
    ) -> None:
        """Test logging per-SIG classification metrics."""
        with ExperimentTracker(
            experiment_name="test-experiment",
            tracking_uri=temp_tracking_uri,
            log_git_info=False,
        ) as tracker:
            tracker.log_per_sig_metrics(
                {
                    "sig/api-machinery": {"precision": 0.8, "recall": 0.75, "f1": 0.77},
                    "sig/node": {"precision": 0.9, "recall": 0.85, "f1": 0.87},
                }
            )

            client = mlflow.tracking.MlflowClient(tracking_uri=temp_tracking_uri)
            run = client.get_run(tracker.run_id)

            assert run.data.metrics.get("sig/sig-api-machinery/precision") == 0.8
            assert run.data.metrics.get("sig/sig-node/f1") == 0.87


class TestErrorHandling:
    """Tests for error handling."""

    def test_context_manager_on_exception(
        self,
        temp_tracking_uri: str,
    ) -> None:
        """Test that run is marked as FAILED on exception."""
        run_id = None

        with (
            pytest.raises(ValueError),
            ExperimentTracker(
                experiment_name="test-experiment",
                tracking_uri=temp_tracking_uri,
                log_git_info=False,
            ) as tracker,
        ):
            run_id = tracker.run_id
            raise ValueError("Test error")

        assert run_id is not None
        client = mlflow.tracking.MlflowClient(tracking_uri=temp_tracking_uri)
        run = client.get_run(run_id)
        assert run.info.status == "FAILED"
