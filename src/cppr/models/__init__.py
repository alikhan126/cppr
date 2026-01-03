"""CPPR Model Architectures.

This module contains neural network architectures for the CPPR project,
starting with the static BERT baseline (SBERT + MLP) for CPPR-18.

Models:
    - StaticBERTClassifier: MLP classifier on frozen SBERT embeddings (CPPR-18)
"""

from __future__ import annotations

from cppr.models.static_bert import StaticBERTClassifier

__all__ = ["StaticBERTClassifier"]
