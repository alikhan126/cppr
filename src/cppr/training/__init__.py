"""CPPR Training Infrastructure.

This module provides training utilities for the CPPR project,
including trainers with W&B integration and evaluation metrics.

Components:
    - BaseTrainer: Lightweight trainer for continual learning (CPPR-22)
    - StaticBERTTrainer: Trainer for the static BERT baseline (CPPR-18)
    - compute_metrics: Compute classification metrics (F1, confusion matrix)
    - TemporalAccuracyMatrix: Track temporal accuracy for continual learning (CPPR-19)
    - compute_backward_transfer: BWT metric for catastrophic forgetting
    - ReplayBuffer: Experience replay buffer with reservoir sampling (CPPR-20)
    - CPPRBuffer: CPPR replay buffer with code-proximity sampling (CPPR-25)
    - EWCState: Elastic Weight Consolidation state container (CPPR-21)
    - compute_fisher: Compute diagonal Fisher Information Matrix (CPPR-21)
    - ewc_penalty: Compute EWC regularization penalty (CPPR-21)
"""

from __future__ import annotations

from cppr.training.base_trainer import (
    BaseTrainer,
    TrainingConfig,
    TrainingResults,
    create_trainer,
    default_update_fn,
)
from cppr.training.code_proximity import (
    CodeFeatureManager,
    compute_batch_similarity,
    compute_sampling_weights,
    jaccard_similarity,
)
from cppr.training.continual_metrics import (
    TemporalAccuracyMatrix,
    compute_average_accuracy,
    compute_average_forgetting,
    compute_backward_transfer,
    compute_forgetting_rate,
    compute_forward_transfer,
)
from cppr.training.cppr_buffer import (
    CPPRBuffer,
    CPPRSamplingStats,
    create_cppr_mixed_batch,
)
from cppr.training.ewc import (
    EWCState,
    FisherAnalysis,
    analyze_fisher,
    compute_fisher,
    compute_fisher_batched,
    consolidate_ewc_state,
    create_ewc_state_from_model,
    ewc_penalty,
    load_ewc_state,
    save_ewc_state,
)
from cppr.training.metrics import compute_metrics, compute_per_class_f1
from cppr.training.replay_buffer import (
    BufferStatistics,
    ReplayBuffer,
    create_mixed_batch,
)
from cppr.training.trainer import StaticBERTTrainer
from cppr.training.visualization import (
    create_all_visualizations,
    plot_bwt_over_time,
    plot_forgetting_curves,
    plot_forgetting_heatmap,
    plot_per_year_forgetting,
)

__all__ = [
    # Base Trainer (CPPR-22)
    "BaseTrainer",
    "TrainingConfig",
    "TrainingResults",
    "create_trainer",
    "default_update_fn",
    # Static BERT Trainer (CPPR-18)
    "StaticBERTTrainer",
    "compute_metrics",
    "compute_per_class_f1",
    # Continual Learning Metrics (CPPR-19, CPPR-29)
    "TemporalAccuracyMatrix",
    "compute_backward_transfer",
    "compute_forward_transfer",
    "compute_forgetting_rate",
    "compute_average_forgetting",
    "compute_average_accuracy",
    # Experience Replay (CPPR-20)
    "ReplayBuffer",
    "BufferStatistics",
    "create_mixed_batch",
    # CPPR Buffer (CPPR-25)
    "CPPRBuffer",
    "CPPRSamplingStats",
    "create_cppr_mixed_batch",
    # Code Proximity (CPPR-23/24)
    "CodeFeatureManager",
    "compute_batch_similarity",
    "compute_sampling_weights",
    "jaccard_similarity",
    # Elastic Weight Consolidation (CPPR-21)
    "EWCState",
    "FisherAnalysis",
    "compute_fisher",
    "compute_fisher_batched",
    "consolidate_ewc_state",
    "create_ewc_state_from_model",
    "ewc_penalty",
    "analyze_fisher",
    "save_ewc_state",
    "load_ewc_state",
    # Visualization (CPPR-19)
    "plot_forgetting_curves",
    "plot_bwt_over_time",
    "plot_forgetting_heatmap",
    "plot_per_year_forgetting",
    "create_all_visualizations",
]
