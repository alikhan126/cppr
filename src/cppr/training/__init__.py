"""CPPR Training Infrastructure.

This module provides training utilities for the CPPR project,
including trainers with W&B integration and evaluation metrics.

Components:
    - StaticBERTTrainer: Trainer for the static BERT baseline (CPPR-18)
    - compute_metrics: Compute classification metrics (F1, confusion matrix)
"""

from __future__ import annotations

from cppr.training.metrics import compute_metrics, compute_per_class_f1
from cppr.training.trainer import StaticBERTTrainer

__all__ = ["StaticBERTTrainer", "compute_metrics", "compute_per_class_f1"]
