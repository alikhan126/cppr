"""Integration tests for CPPR experiment tracking.

These tests verify end-to-end workflows including:
- Complete training run simulation
- Run comparison and analysis
- Export functionality
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import mlflow
import pytest

from cppr.experiment.tracker import ExperimentTracker
from cppr.experiment.utils import (
    compare_runs,
    export_run_data,
    get_best_run,
    get_metric_history,
    get_runs_by_tag,
)

if TYPE_CHECKING:
    from collections.abc import Generator


@pytest.fixture
def temp_tracking_uri() -> Generator[str, None, None]:
    """Create a temporary directory for MLflow tracking."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield str(tmpdir)


@pytest.fixture
def sample_experiment(temp_tracking_uri: str) -> tuple[str, list[str]]:
    """Create a sample experiment with multiple runs for testing.

    Returns:
        Tuple of (experiment_name, list of run_ids)
    """
    experiment_name = "test-integration-experiment"
    run_ids: list[str] = []

    # Create 3 runs with different configurations
    configs = [
        {"model": "random_replay", "lr": 0.001, "seed": 42},
        {"model": "ewc", "lr": 0.002, "seed": 42},
        {"model": "cppr", "lr": 0.001, "seed": 42},
    ]

    accuracies = [0.75, 0.80, 0.85]

    for config, acc in zip(configs, accuracies, strict=True):
        with ExperimentTracker(
            experiment_name=experiment_name,
            run_name=f"{config['model']}-seed{config['seed']}",
            tracking_uri=temp_tracking_uri,
            log_system_info=False,
            log_git_info=False,
        ) as tracker:
            tracker.log_params(config)
            tracker.set_tags({"model": config["model"], "phase": "baseline"})

            # Simulate training
            for epoch in range(5):
                tracker.log_metrics(
                    {
                        "train/loss": 1.0 / (epoch + 1),
                        "train/accuracy": 0.5 + 0.1 * epoch,
                    },
                    step=epoch,
                )

            # Final evaluation
            tracker.log_metrics({"eval/acc": acc, "eval/bwt": -0.02, "eval/fwt": 0.05})

            run_ids.append(tracker.run_id)

    return experiment_name, run_ids


class TestEndToEndTracking:
    """Test complete experiment tracking workflow."""

    def test_full_training_simulation(self, temp_tracking_uri: str) -> None:
        """Simulate complete training run with all tracking features."""
        with ExperimentTracker(
            experiment_name="full-simulation",
            run_name="cppr-full-test",
            tracking_uri=temp_tracking_uri,
            log_git_info=False,
        ) as tracker:
            # Log hyperparameters
            tracker.log_params(
                {
                    "model_type": "cppr",
                    "learning_rate": 0.001,
                    "batch_size": 32,
                    "buffer_size": 10000,
                    "beta": 0.5,
                    "seed": 42,
                }
            )

            # Set tags for organization
            tracker.set_tags(
                {
                    "model": "cppr",
                    "phase": "integration-test",
                    "dataset": "kubernetes",
                }
            )

            # Simulate training epochs
            for epoch in range(10):
                tracker.log_metrics(
                    {
                        "train/loss": 1.0 / (epoch + 1),
                        "train/accuracy": 0.5 + 0.05 * epoch,
                        "train/learning_rate": 0.001 * (0.9**epoch),
                    },
                    step=epoch,
                )

            # Simulate time-window evaluation (CL metrics)
            for time_window in range(5):
                tracker.log_continual_learning_metrics(
                    acc=0.7 + 0.02 * time_window,
                    bwt=-0.01 * time_window,
                    fwt=0.05 + 0.01 * time_window,
                    step=time_window,
                )

            # Log per-SIG metrics
            tracker.log_per_sig_metrics(
                {
                    "sig-api-machinery": {"precision": 0.85, "recall": 0.80, "f1": 0.82},
                    "sig-node": {"precision": 0.78, "recall": 0.82, "f1": 0.80},
                    "sig-network": {"precision": 0.90, "recall": 0.88, "f1": 0.89},
                }
            )

            # Log a dictionary artifact
            tracker.log_dict(
                {
                    "final_accuracy": 0.85,
                    "num_epochs": 10,
                    "convergence_epoch": 7,
                },
                "training_summary.json",
            )

            run_id = tracker.run_id

        # Verify run exists and has expected data
        mlflow.set_tracking_uri(temp_tracking_uri)
        client = mlflow.tracking.MlflowClient()
        run = client.get_run(run_id)

        # Check params
        assert run.data.params.get("model_type") == "cppr"
        assert run.data.params.get("seed") == "42"

        # Check metrics
        assert "train/loss" in run.data.metrics
        assert "eval/acc" in run.data.metrics
        assert "eval/bwt" in run.data.metrics

        # Check tags
        assert run.data.tags.get("model") == "cppr"
        assert run.data.tags.get("phase") == "integration-test"

        # Check status
        assert run.info.status == "FINISHED"


class TestRunComparison:
    """Test run comparison functionality."""

    def test_compare_runs(
        self,
        temp_tracking_uri: str,
        sample_experiment: tuple[str, list[str]],
    ) -> None:
        """Test comparing multiple runs."""
        mlflow.set_tracking_uri(temp_tracking_uri)
        _, run_ids = sample_experiment

        df = compare_runs(run_ids)

        assert len(df) == 3
        assert "run_id" in df.columns
        assert "param.model" in df.columns
        assert "metric.eval/acc" in df.columns

    def test_compare_runs_with_filter(
        self,
        temp_tracking_uri: str,
        sample_experiment: tuple[str, list[str]],
    ) -> None:
        """Test comparing runs with specific metrics/params."""
        mlflow.set_tracking_uri(temp_tracking_uri)
        _, run_ids = sample_experiment

        df = compare_runs(
            run_ids,
            metrics=["eval/acc"],
            params=["model", "lr"],
        )

        assert "metric.eval/acc" in df.columns
        assert "param.model" in df.columns
        assert "param.lr" in df.columns
        # Should not include other metrics
        assert "metric.eval/bwt" not in df.columns


class TestBestRunFinding:
    """Test finding best performing runs."""

    def test_get_best_run(
        self,
        temp_tracking_uri: str,
        sample_experiment: tuple[str, list[str]],
    ) -> None:
        """Test finding run with best accuracy."""
        mlflow.set_tracking_uri(temp_tracking_uri)
        experiment_name, run_ids = sample_experiment

        best_run_id = get_best_run(experiment_name, metric="eval/acc")

        assert best_run_id is not None
        # CPPR run should be best (0.85 accuracy)
        assert best_run_id == run_ids[2]

    def test_get_best_run_minimize(
        self,
        temp_tracking_uri: str,
        sample_experiment: tuple[str, list[str]],
    ) -> None:
        """Test finding run with lowest BWT (less forgetting)."""
        mlflow.set_tracking_uri(temp_tracking_uri)
        experiment_name, _ = sample_experiment

        best_run_id = get_best_run(
            experiment_name,
            metric="eval/bwt",
            minimize=True,
        )

        assert best_run_id is not None


class TestRunsByTag:
    """Test filtering runs by tags."""

    def test_get_runs_by_tag(
        self,
        temp_tracking_uri: str,
        sample_experiment: tuple[str, list[str]],
    ) -> None:
        """Test getting runs with specific tag."""
        mlflow.set_tracking_uri(temp_tracking_uri)
        experiment_name, _ = sample_experiment

        baseline_runs = get_runs_by_tag(experiment_name, "phase", "baseline")

        assert len(baseline_runs) == 3  # All runs have phase=baseline

    def test_get_runs_by_model_tag(
        self,
        temp_tracking_uri: str,
        sample_experiment: tuple[str, list[str]],
    ) -> None:
        """Test getting runs for specific model."""
        mlflow.set_tracking_uri(temp_tracking_uri)
        experiment_name, run_ids = sample_experiment

        cppr_runs = get_runs_by_tag(experiment_name, "model", "cppr")

        assert len(cppr_runs) == 1
        assert cppr_runs[0] == run_ids[2]


class TestMetricHistory:
    """Test metric history retrieval."""

    def test_get_metric_history(
        self,
        temp_tracking_uri: str,
        sample_experiment: tuple[str, list[str]],
    ) -> None:
        """Test getting full history of a metric."""
        mlflow.set_tracking_uri(temp_tracking_uri)
        _, run_ids = sample_experiment

        history = get_metric_history(run_ids[0], "train/loss")

        assert len(history) == 5  # 5 epochs
        assert "step" in history.columns
        assert "value" in history.columns
        assert history["step"].min() == 0
        assert history["step"].max() == 4


class TestDataExport:
    """Test data export functionality."""

    def test_export_run_data(
        self,
        temp_tracking_uri: str,
        sample_experiment: tuple[str, list[str]],
    ) -> None:
        """Test exporting run data to CSV."""
        mlflow.set_tracking_uri(temp_tracking_uri)
        _, run_ids = sample_experiment

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "run_data.csv"
            export_run_data(run_ids[0], str(output_path))

            assert output_path.exists()

            # Check history file was also created
            history_path = output_path.with_name("run_data_history.csv")
            assert history_path.exists()


class TestMLflowUIReadiness:
    """Test that experiments are properly organized for MLflow UI."""

    def test_experiment_organization(
        self,
        temp_tracking_uri: str,
        sample_experiment: tuple[str, list[str]],
    ) -> None:
        """Verify experiment is visible and properly organized."""
        mlflow.set_tracking_uri(temp_tracking_uri)
        experiment_name, run_ids = sample_experiment

        # Get experiment
        experiment = mlflow.get_experiment_by_name(experiment_name)
        assert experiment is not None
        assert experiment.name == experiment_name

        # Search all runs
        runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
        assert len(runs) == 3

        # Verify runs have searchable tags
        for _, row in runs.iterrows():
            assert "tags.model" in row.index
            assert "tags.phase" in row.index
