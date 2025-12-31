"""MLflow configuration for CPPR experiment tracking.

Provides configuration management for MLflow tracking server
and experiment settings.
"""

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class AutologConfig(BaseModel):
    """Configuration for MLflow autologging."""

    pytorch: bool = Field(default=True, description="Enable PyTorch autologging")
    log_models: bool = Field(default=True, description="Automatically log models")
    log_every_n_epoch: int = Field(default=1, description="Log every N epochs")


class MLflowConfig(BaseModel):
    """MLflow configuration for CPPR experiment tracking.

    This configuration controls where MLflow stores tracking data
    and artifacts, along with default experiment settings.

    Example:
        >>> config = get_mlflow_config()
        >>> print(config.tracking_uri)
        ./mlruns
    """

    tracking_uri: str = Field(
        default="./mlruns",
        description="URI for MLflow tracking server (local path or remote URL)",
    )
    artifact_location: str = Field(
        default="./mlruns",
        description="Default location for storing artifacts",
    )
    default_experiment: str = Field(
        default="cppr-thesis",
        description="Default experiment name for runs",
    )
    registry_uri: str | None = Field(
        default=None,
        description="URI for model registry (None for local)",
    )
    autolog: AutologConfig = Field(
        default_factory=AutologConfig,
        description="Autologging configuration",
    )

    @classmethod
    def from_yaml(cls, yaml_path: Path | str) -> "MLflowConfig":
        """Load configuration from YAML file.

        Args:
            yaml_path: Path to the YAML configuration file.

        Returns:
            MLflowConfig instance with loaded settings.

        Raises:
            FileNotFoundError: If the YAML file doesn't exist.
        """
        path = Path(yaml_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path) as f:
            data: dict[str, Any] = yaml.safe_load(f)

        return cls.model_validate(data)


def _find_config_file() -> Path | None:
    """Find MLflow config file in standard locations.

    Searches for mlflow.yaml in:
    1. ./configs/mlflow.yaml
    2. ./mlflow.yaml
    3. ~/.cppr/mlflow.yaml

    Returns:
        Path to config file if found, None otherwise.
    """
    search_paths = [
        Path("configs/mlflow.yaml"),
        Path("mlflow.yaml"),
        Path.home() / ".cppr" / "mlflow.yaml",
    ]

    for path in search_paths:
        if path.exists():
            return path

    return None


@lru_cache
def get_mlflow_config() -> MLflowConfig:
    """Get cached MLflow configuration.

    Loads configuration from YAML file if available,
    otherwise returns default configuration.

    Returns:
        MLflowConfig: The MLflow configuration.
    """
    config_path = _find_config_file()

    if config_path is not None:
        return MLflowConfig.from_yaml(config_path)

    return MLflowConfig()
