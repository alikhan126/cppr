"""Experiment tracker for CPPR thesis.

Provides a high-level interface for MLflow experiment tracking,
specifically designed for continual learning research reproducibility.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mlflow
from loguru import logger

from cppr.experiment.config import get_mlflow_config
from cppr.utils.reproducibility import get_experiment_info

if TYPE_CHECKING:
    import matplotlib.pyplot as plt
    import torch.nn as nn


class ExperimentTracker:
    """Centralized experiment tracking for CPPR thesis.

    This class provides a unified interface for logging experiments
    to MLflow, ensuring reproducibility and easy comparison of results.

    Features:
        - Automatic hyperparameter logging
        - Metric tracking with step/epoch support
        - Artifact storage (models, plots, configs)
        - Reproducibility (seeds, environment info)
        - Run comparison and analysis

    Example:
        >>> with ExperimentTracker(
        ...     experiment_name="cppr-baselines",
        ...     run_name="random-replay-seed42"
        ... ) as tracker:
        ...     tracker.log_params({"lr": 0.001, "batch_size": 32})
        ...     for epoch in range(10):
        ...         tracker.log_metrics({"train/loss": 0.1}, step=epoch)
        ...     tracker.log_model(model, "final_model")

    Attributes:
        run_id: The unique MLflow run ID for the current run.
        experiment_name: Name of the experiment.
        run_name: Name of the current run (optional).
    """

    def __init__(
        self,
        experiment_name: str,
        run_name: str | None = None,
        tracking_uri: str | None = None,
        tags: dict[str, str] | None = None,
        log_system_info: bool = True,
        log_git_info: bool = True,
    ) -> None:
        """Initialize experiment tracker.

        Args:
            experiment_name: Name of experiment (e.g., "cppr-baseline-comparison").
            run_name: Name of this run (e.g., "random-replay-seed42").
            tracking_uri: Path to MLflow tracking directory.
                If None, uses config default.
            tags: Optional tags to set on the run.
            log_system_info: Whether to log system/environment info.
            log_git_info: Whether to log git commit hash.
        """
        config = get_mlflow_config()
        self._tracking_uri = tracking_uri or config.tracking_uri
        self.experiment_name = experiment_name
        self.run_name = run_name

        # Configure MLflow
        mlflow.set_tracking_uri(self._tracking_uri)
        mlflow.set_experiment(experiment_name)

        # Start run
        self.run = mlflow.start_run(run_name=run_name)
        self.run_id: str = self.run.info.run_id

        logger.info(
            f"Started MLflow run: {self.run_id} (experiment: {experiment_name}, name: {run_name})"
        )

        # Set initial tags
        if tags:
            self.set_tags(tags)

        # Log environment info
        if log_system_info:
            self._log_system_info()

        if log_git_info:
            self._log_git_info()

    def _log_system_info(self) -> None:
        """Log Python/CUDA/package versions for reproducibility."""
        info = get_experiment_info()

        # Filter to loggable types (strings, numbers, booleans)
        params: dict[str, Any] = {}
        for key, value in info.items():
            if value is not None:
                # Truncate long strings (MLflow has 500 char limit for param values)
                str_value = str(value)
                if len(str_value) > 450:
                    str_value = str_value[:450] + "..."
                params[f"system/{key}"] = str_value

        mlflow.log_params(params)
        logger.debug(f"Logged system info: {list(params.keys())}")

    def _log_git_info(self) -> None:
        """Log git commit hash for code versioning."""
        try:
            # Get current commit hash
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
            )
            commit_hash = result.stdout.strip()

            # Check for uncommitted changes
            status_result = subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True,
                text=True,
                check=True,
            )
            has_changes = bool(status_result.stdout.strip())

            mlflow.set_tags(
                {
                    "git/commit": commit_hash,
                    "git/dirty": str(has_changes),
                }
            )
            logger.debug(f"Logged git info: commit={commit_hash[:8]}, dirty={has_changes}")

        except (subprocess.CalledProcessError, FileNotFoundError):
            logger.warning("Could not log git info (not a git repository?)")

    def log_params(self, params: dict[str, Any]) -> None:
        """Log hyperparameters.

        Args:
            params: Dictionary of parameter names to values.
                Values must be strings, numbers, or booleans.

        Example:
            >>> tracker.log_params({
            ...     "learning_rate": 0.001,
            ...     "batch_size": 32,
            ...     "buffer_size": 10000,
            ...     "beta": 0.5,
            ... })
        """
        # Handle nested dicts by flattening
        flat_params = self._flatten_dict(params)
        mlflow.log_params(flat_params)
        logger.debug(f"Logged params: {list(flat_params.keys())}")

    def log_metrics(
        self,
        metrics: dict[str, float],
        step: int | None = None,
    ) -> None:
        """Log metrics with optional step (epoch/time_window).

        Args:
            metrics: Dictionary of metric names to values.
            step: Current training step (epoch, time_window, etc.).

        Example:
            >>> tracker.log_metrics({"train/loss": 0.5, "train/acc": 0.85}, step=10)
            >>> tracker.log_metrics({
            ...     "eval/acc": 0.82,
            ...     "eval/bwt": -0.05,
            ...     "eval/fwt": 0.12,
            ... })
        """
        mlflow.log_metrics(metrics, step=step)
        logger.debug(f"Logged metrics at step {step}: {list(metrics.keys())}")

    def log_artifact(
        self,
        file_path: str | Path,
        artifact_path: str | None = None,
    ) -> None:
        """Log file as artifact (configs, plots, data files).

        Args:
            file_path: Path to the file to log.
            artifact_path: Optional subdirectory in the artifact store.

        Example:
            >>> tracker.log_artifact("config.yaml", "configs")
            >>> tracker.log_artifact("results.csv", "data")
        """
        mlflow.log_artifact(str(file_path), artifact_path)
        logger.debug(f"Logged artifact: {file_path} -> {artifact_path}")

    def log_artifacts(
        self,
        local_dir: str | Path,
        artifact_path: str | None = None,
    ) -> None:
        """Log all files in a directory as artifacts.

        Args:
            local_dir: Path to the directory to log.
            artifact_path: Optional subdirectory in the artifact store.

        Example:
            >>> tracker.log_artifacts("./outputs/figures", "figures")
        """
        mlflow.log_artifacts(str(local_dir), artifact_path)
        logger.debug(f"Logged artifacts from: {local_dir} -> {artifact_path}")

    def log_model(
        self,
        model: nn.Module,
        artifact_path: str = "model",
        registered_model_name: str | None = None,
    ) -> None:
        """Save PyTorch model checkpoint.

        Args:
            model: PyTorch model to save.
            artifact_path: Name for the model artifact directory.
            registered_model_name: Optional name to register the model.

        Example:
            >>> tracker.log_model(model, "final_model")
            >>> tracker.log_model(model, "checkpoint", registered_model_name="cppr-v1")
        """
        mlflow.pytorch.log_model(
            model,
            artifact_path,
            registered_model_name=registered_model_name,
        )
        logger.info(f"Logged model to: {artifact_path}")

    def log_figure(
        self,
        fig: plt.Figure,
        filename: str,
        artifact_path: str = "figures",
    ) -> None:
        """Save matplotlib figure as artifact.

        Args:
            fig: Matplotlib figure object.
            filename: Name for saved file (e.g., "confusion_matrix.png").
            artifact_path: Subdirectory in artifact store.

        Example:
            >>> import matplotlib.pyplot as plt
            >>> fig, ax = plt.subplots()
            >>> ax.plot([1, 2, 3], [1, 4, 9])
            >>> tracker.log_figure(fig, "training_curve.png")
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_path = Path(tmpdir) / filename
            fig.savefig(temp_path, dpi=300, bbox_inches="tight")
            self.log_artifact(temp_path, artifact_path)
        logger.debug(f"Logged figure: {filename}")

    def log_dict(
        self,
        dictionary: dict[str, Any],
        filename: str,
        artifact_path: str | None = None,
    ) -> None:
        """Log a dictionary as JSON/YAML artifact.

        Args:
            dictionary: Dictionary to log.
            filename: Name for the file (with .json or .yaml extension).
            artifact_path: Optional subdirectory.

        Example:
            >>> tracker.log_dict({"acc": 0.9, "loss": 0.1}, "final_metrics.json")
        """
        import json

        with tempfile.TemporaryDirectory() as tmpdir:
            temp_path = Path(tmpdir) / filename
            with open(temp_path, "w") as f:
                json.dump(dictionary, f, indent=2, default=str)
            self.log_artifact(temp_path, artifact_path)
        logger.debug(f"Logged dict: {filename}")

    def set_tags(self, tags: dict[str, str]) -> None:
        """Set tags for run organization (model_type, phase, etc.).

        Args:
            tags: Dictionary of tag names to values.

        Example:
            >>> tracker.set_tags({
            ...     "model": "random_replay",
            ...     "phase": "baseline",
            ...     "dataset": "kubernetes",
            ... })
        """
        mlflow.set_tags(tags)
        logger.debug(f"Set tags: {list(tags.keys())}")

    def set_tag(self, key: str, value: str) -> None:
        """Set a single tag.

        Args:
            key: Tag name.
            value: Tag value.
        """
        mlflow.set_tag(key, value)

    def log_continual_learning_metrics(
        self,
        acc: float,
        bwt: float,
        fwt: float,
        step: int | None = None,
        prefix: str = "eval",
    ) -> None:
        """Log continual learning specific metrics.

        Convenience method for logging ACC, BWT, and FWT metrics
        that are central to the CPPR thesis evaluation.

        Args:
            acc: Average Accuracy across all tasks.
            bwt: Backward Transfer (negative = forgetting).
            fwt: Forward Transfer (positive = knowledge transfer).
            step: Current time window/step.
            prefix: Metric prefix (e.g., "eval", "test").

        Example:
            >>> tracker.log_continual_learning_metrics(
            ...     acc=0.82, bwt=-0.05, fwt=0.12, step=10
            ... )
        """
        metrics = {
            f"{prefix}/acc": acc,
            f"{prefix}/bwt": bwt,
            f"{prefix}/fwt": fwt,
        }
        self.log_metrics(metrics, step=step)

    def log_per_sig_metrics(
        self,
        sig_metrics: dict[str, dict[str, float]],
        step: int | None = None,
    ) -> None:
        """Log per-SIG classification metrics.

        Args:
            sig_metrics: Nested dict of {sig_name: {precision, recall, f1}}.
            step: Current time window/step.

        Example:
            >>> tracker.log_per_sig_metrics({
            ...     "sig-api-machinery": {"precision": 0.8, "recall": 0.75, "f1": 0.77},
            ...     "sig-node": {"precision": 0.9, "recall": 0.85, "f1": 0.87},
            ... })
        """
        flat_metrics: dict[str, float] = {}
        for sig_name, metrics in sig_metrics.items():
            # Clean sig name for metric path (replace / and spaces)
            clean_name = sig_name.replace("/", "-").replace(" ", "_")
            for metric_name, value in metrics.items():
                flat_metrics[f"sig/{clean_name}/{metric_name}"] = value

        self.log_metrics(flat_metrics, step=step)

    def end_run(self, status: str = "FINISHED") -> None:
        """End current MLflow run.

        Args:
            status: Run status ("FINISHED", "FAILED", "KILLED").
        """
        mlflow.end_run(status=status)
        logger.info(f"Ended MLflow run: {self.run_id} (status: {status})")

    @staticmethod
    def _flatten_dict(
        d: dict[str, Any],
        parent_key: str = "",
        sep: str = "/",
    ) -> dict[str, Any]:
        """Flatten nested dictionary with separator.

        Args:
            d: Dictionary to flatten.
            parent_key: Prefix for keys (used in recursion).
            sep: Separator for nested keys.

        Returns:
            Flattened dictionary.
        """
        items: list[tuple[str, Any]] = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(ExperimentTracker._flatten_dict(v, new_key, sep).items())
            else:
                items.append((new_key, v))
        return dict(items)

    def __enter__(self) -> ExperimentTracker:
        """Context manager support."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        """Automatically end run when exiting context.

        Sets status to FAILED if an exception occurred.
        """
        if exc_type is not None:
            self.end_run(status="FAILED")
            logger.error(f"Run failed with exception: {exc_val}")
        else:
            self.end_run(status="FINISHED")
