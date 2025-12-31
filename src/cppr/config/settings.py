"""CPPR Settings Module.

Implements 12-factor app configuration using Pydantic Settings.
Configuration is loaded from environment variables with CPPR_ prefix.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class DataSettings(BaseSettings):
    """Data-related configuration."""

    model_config = SettingsConfigDict(env_prefix="CPPR_DATA_")

    raw_dir: Path = Field(default=Path("data/raw"))
    processed_dir: Path = Field(default=Path("data/processed"))
    features_dir: Path = Field(default=Path("data/features"))
    cache_dir: Path = Field(default=Path(".cache"))


class TrainingSettings(BaseSettings):
    """Training-related configuration."""

    model_config = SettingsConfigDict(env_prefix="CPPR_TRAINING_")

    batch_size: int = Field(default=32)
    learning_rate: float = Field(default=2e-5)
    epochs: int = Field(default=10)
    warmup_steps: int = Field(default=100)
    weight_decay: float = Field(default=0.01)
    max_seq_length: int = Field(default=512)


class ReplayBufferSettings(BaseSettings):
    """Replay buffer configuration for CPPR."""

    model_config = SettingsConfigDict(env_prefix="CPPR_REPLAY_")

    buffer_size: int = Field(default=10000)
    beta: float = Field(default=0.5, description="Code-proximity weight (0=random, 1=full CPPR)")
    sample_size: int = Field(default=256)
    update_frequency: int = Field(default=100)


class ExperimentSettings(BaseSettings):
    """Experiment tracking configuration."""

    model_config = SettingsConfigDict(env_prefix="CPPR_EXPERIMENT_")

    # MLflow settings (primary experiment tracker)
    mlflow_tracking_uri: str = Field(default="./mlruns")
    mlflow_experiment_name: str = Field(default="cppr-thesis")
    use_mlflow: bool = Field(default=True)

    # Legacy tracking options (can be used alongside MLflow)
    wandb_project: str = Field(default="cppr")
    wandb_entity: str | None = Field(default=None)
    use_wandb: bool = Field(default=False)
    use_tensorboard: bool = Field(default=False)
    log_dir: Path = Field(default=Path("logs"))


class Settings(BaseSettings):
    """Main CPPR configuration.

    Configuration follows 12-factor app principles:
    - All configuration via environment variables
    - Nested settings with CPPR_ prefix
    - Type validation via Pydantic

    Example:
        >>> settings = get_settings()
        >>> print(settings.seed)
        42
        >>> print(settings.data.raw_dir)
        data/raw
    """

    model_config = SettingsConfigDict(
        env_prefix="CPPR_",
        env_nested_delimiter="__",
        case_sensitive=False,
    )

    # Project paths
    project_root: Path = Field(default=Path("."))

    # Reproducibility
    seed: int = Field(default=42)
    deterministic: bool = Field(default=True)

    # Model selection
    model_name: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")
    device: Literal["auto", "cpu", "cuda", "mps"] = Field(default="auto")

    # GitHub API
    github_token: str | None = Field(default=None)

    # Nested settings
    data: DataSettings = Field(default_factory=DataSettings)
    training: TrainingSettings = Field(default_factory=TrainingSettings)
    replay: ReplayBufferSettings = Field(default_factory=ReplayBufferSettings)
    experiment: ExperimentSettings = Field(default_factory=ExperimentSettings)


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance.

    Returns:
        Settings: The application settings loaded from environment.
    """
    return Settings()
