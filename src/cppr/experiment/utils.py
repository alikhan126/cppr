"""Utility functions for experiment analysis and comparison.

Provides helper functions for comparing MLflow runs, exporting data,
finding best performing models, and DVC integration.
"""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

import mlflow
from loguru import logger

if TYPE_CHECKING:
    import pandas as pd


def get_dvc_info() -> dict[str, str]:
    """Get DVC version and data commit info for reproducibility logging.

    Returns:
        Dictionary with DVC-related information:
        - dvc_version: Installed DVC version
        - data_hash: Current data version hash (if available)
        - dvc_remote: Configured default remote

    Example:
        >>> info = get_dvc_info()
        >>> tracker.log_params(info)
    """
    info: dict[str, str] = {}

    # Get DVC version
    try:
        result = subprocess.run(
            ["dvc", "version", "--short"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            info["dvc_version"] = result.stdout.strip()
    except (subprocess.TimeoutExpired, FileNotFoundError):
        info["dvc_version"] = "not_installed"

    # Get default remote
    try:
        result = subprocess.run(
            ["dvc", "remote", "default"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            info["dvc_remote"] = result.stdout.strip()
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass

    # Get data status (simplified hash)
    try:
        result = subprocess.run(
            ["dvc", "status", "--json"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode == 0:
            import json

            status = json.loads(result.stdout)
            info["dvc_status"] = "clean" if not status else "modified"
    except (subprocess.TimeoutExpired, FileNotFoundError, json.JSONDecodeError):
        pass

    return info


def get_git_data_hash(data_path: str = "data/") -> str | None:
    """Get Git hash for data directory to track data version.

    Args:
        data_path: Path to data directory.

    Returns:
        Git tree hash for the data directory, or None if unavailable.

    Example:
        >>> hash = get_git_data_hash()
        >>> tracker.log_param("data_version", hash)
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", f"HEAD:{data_path}"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            return result.stdout.strip()[:12]  # Short hash
    except (subprocess.TimeoutExpired, FileNotFoundError):
        pass
    return None


def compare_runs(
    run_ids: list[str],
    metrics: list[str] | None = None,
    params: list[str] | None = None,
) -> pd.DataFrame:
    """Compare metrics and parameters across multiple runs.

    Args:
        run_ids: List of MLflow run IDs to compare.
        metrics: Optional list of specific metrics to include.
            If None, includes all metrics.
        params: Optional list of specific parameters to include.
            If None, includes all parameters.

    Returns:
        DataFrame with runs as rows, metrics/params as columns.

    Example:
        >>> df = compare_runs(
        ...     ["run1_id", "run2_id", "run3_id"],
        ...     metrics=["eval/acc", "eval/bwt"],
        ...     params=["learning_rate", "buffer_size"],
        ... )
        >>> print(df)
    """
    import pandas as pd

    client = mlflow.tracking.MlflowClient()

    data: list[dict[str, object]] = []
    for run_id in run_ids:
        try:
            run = client.get_run(run_id)

            row: dict[str, object] = {
                "run_id": run_id,
                "run_name": run.data.tags.get("mlflow.runName", ""),
                "status": run.info.status,
                "start_time": run.info.start_time,
                "end_time": run.info.end_time,
            }

            # Add parameters
            for param_name, param_value in run.data.params.items():
                if params is None or param_name in params:
                    row[f"param.{param_name}"] = param_value

            # Add metrics
            for metric_name, metric_value in run.data.metrics.items():
                if metrics is None or metric_name in metrics:
                    row[f"metric.{metric_name}"] = metric_value

            # Add tags
            for tag_name, tag_value in run.data.tags.items():
                if not tag_name.startswith("mlflow."):
                    row[f"tag.{tag_name}"] = tag_value

            data.append(row)

        except Exception as e:
            logger.warning(f"Could not fetch run {run_id}: {e}")

    return pd.DataFrame(data)


def export_run_data(
    run_id: str,
    output_path: str,
    include_metric_history: bool = True,
) -> None:
    """Export run data to CSV for external analysis.

    Args:
        run_id: MLflow run ID to export.
        output_path: Path to save the CSV file.
        include_metric_history: Whether to include full metric history
            (can result in larger files).

    Example:
        >>> export_run_data("run123", "experiment_data.csv")
    """
    import pandas as pd

    client = mlflow.tracking.MlflowClient()
    run = client.get_run(run_id)

    # Export params and final metrics
    data: dict[str, object] = {
        "run_id": run_id,
        "run_name": run.data.tags.get("mlflow.runName", ""),
        "experiment_id": run.info.experiment_id,
        **{f"param.{k}": v for k, v in run.data.params.items()},
        **{f"metric.{k}": v for k, v in run.data.metrics.items()},
    }

    df = pd.DataFrame([data])
    df.to_csv(output_path, index=False)
    logger.info(f"Exported run data to: {output_path}")

    # Export metric history if requested
    if include_metric_history:
        history_path = output_path.replace(".csv", "_history.csv")
        history_data: list[dict[str, object]] = []

        for metric_name in run.data.metrics:
            metric_history = client.get_metric_history(run_id, metric_name)
            for metric in metric_history:
                history_data.append(
                    {
                        "metric": metric_name,
                        "value": metric.value,
                        "step": metric.step,
                        "timestamp": metric.timestamp,
                    }
                )

        if history_data:
            history_df = pd.DataFrame(history_data)
            history_df.to_csv(history_path, index=False)
            logger.info(f"Exported metric history to: {history_path}")


def get_best_run(
    experiment_name: str,
    metric: str = "eval/acc",
    minimize: bool = False,
    filter_string: str | None = None,
) -> str | None:
    """Find best run in an experiment by metric.

    Args:
        experiment_name: Name of the experiment to search.
        metric: Metric to optimize (default: eval/acc).
        minimize: If True, find run with lowest metric value.
        filter_string: Optional MLflow filter string to narrow search.
            Example: "tags.model = 'cppr' and params.seed = '42'"

    Returns:
        Run ID of best performing run, or None if no runs found.

    Example:
        >>> best_run = get_best_run(
        ...     "cppr-baselines",
        ...     metric="eval/acc",
        ...     filter_string="tags.phase = 'baseline'",
        ... )
    """
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        logger.warning(f"Experiment not found: {experiment_name}")
        return None

    order_by = f"metrics.`{metric}` {'ASC' if minimize else 'DESC'}"

    runs: pd.DataFrame = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=filter_string or "",
        order_by=[order_by],
        max_results=1,
    )

    if runs.empty:
        logger.warning(f"No runs found in experiment: {experiment_name}")
        return None

    best_run_id: str = runs.iloc[0]["run_id"]
    best_metric: float = runs.iloc[0][f"metrics.{metric}"]
    logger.info(f"Best run: {best_run_id} ({metric}={best_metric})")

    return best_run_id


def get_runs_by_tag(
    experiment_name: str,
    tag_key: str,
    tag_value: str,
) -> list[str]:
    """Get all runs with a specific tag value.

    Args:
        experiment_name: Name of the experiment.
        tag_key: Tag key to filter by.
        tag_value: Tag value to match.

    Returns:
        List of run IDs matching the tag.

    Example:
        >>> cppr_runs = get_runs_by_tag("cppr-thesis", "model", "cppr")
    """
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        logger.warning(f"Experiment not found: {experiment_name}")
        return []

    runs: pd.DataFrame = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"tags.`{tag_key}` = '{tag_value}'",
    )

    run_ids: list[str] = runs["run_id"].tolist()
    logger.info(f"Found {len(run_ids)} runs with {tag_key}={tag_value}")
    return run_ids


def get_metric_history(
    run_id: str,
    metric_name: str,
) -> pd.DataFrame:
    """Get full history of a metric for a run.

    Args:
        run_id: MLflow run ID.
        metric_name: Name of the metric.

    Returns:
        DataFrame with columns [step, value, timestamp].

    Example:
        >>> history = get_metric_history("run123", "train/loss")
        >>> history.plot(x="step", y="value")
    """
    import pandas as pd

    client = mlflow.tracking.MlflowClient()
    history = client.get_metric_history(run_id, metric_name)

    return pd.DataFrame(
        [
            {
                "step": m.step,
                "value": m.value,
                "timestamp": m.timestamp,
            }
            for m in history
        ]
    )


def delete_runs(
    run_ids: list[str],
    confirm: bool = False,
) -> int:
    """Delete multiple runs.

    Args:
        run_ids: List of run IDs to delete.
        confirm: Must be True to actually delete runs.

    Returns:
        Number of runs deleted.

    Example:
        >>> # Dry run (won't actually delete)
        >>> delete_runs(["run1", "run2"])
        >>> # Actually delete
        >>> delete_runs(["run1", "run2"], confirm=True)
    """
    if not confirm:
        logger.warning(f"Would delete {len(run_ids)} runs. Pass confirm=True to actually delete.")
        return 0

    client = mlflow.tracking.MlflowClient()
    deleted = 0

    for run_id in run_ids:
        try:
            client.delete_run(run_id)
            deleted += 1
            logger.debug(f"Deleted run: {run_id}")
        except Exception as e:
            logger.warning(f"Could not delete run {run_id}: {e}")

    logger.info(f"Deleted {deleted}/{len(run_ids)} runs")
    return deleted
