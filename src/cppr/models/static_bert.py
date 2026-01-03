"""Static BERT (SBERT + MLP) Baseline Model.

CPPR-18: Implement Static BERT (SBERT+MLP) Baseline

This module implements a simple MLP classifier on top of frozen SBERT embeddings.
The model is trained once on the full SEOSS train split (no continual learning)
and serves as a text-only baseline for 12-project classification.

Architecture:
    Input: 384-dim SBERT embeddings (frozen, from file)
    Hidden: 256-dim with ReLU activation and dropout
    Output: 12-class logits

Usage:
    from cppr.models.static_bert import StaticBERTClassifier

    model = StaticBERTClassifier(
        input_dim=384,
        hidden_dim=256,
        num_classes=12,
        dropout=0.3,
    )

    # Forward pass
    logits = model(text_embeddings)  # (B, 384) -> (B, 12)
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class StaticBERTClassifier(nn.Module):
    """MLP classifier for frozen SBERT embeddings.

    CPPR-18: Static BERT Baseline

    A simple feedforward network that takes pre-computed SBERT embeddings
    and outputs class logits for 12-project classification.

    Architecture:
        Linear(input_dim, hidden_dim) -> ReLU -> Dropout -> Linear(hidden_dim, num_classes)

    Attributes:
        input_dim: Dimension of input embeddings (default: 384 for all-MiniLM-L6-v2).
        hidden_dim: Dimension of hidden layer (default: 256).
        num_classes: Number of output classes (default: 12 for SEOSS-12).
        dropout: Dropout probability (default: 0.3).
    """

    def __init__(
        self,
        input_dim: int = 384,
        hidden_dim: int = 256,
        num_classes: int = 12,
        dropout: float = 0.3,
    ) -> None:
        """Initialize the StaticBERTClassifier.

        Args:
            input_dim: Dimension of input SBERT embeddings.
            hidden_dim: Dimension of hidden layer.
            num_classes: Number of output classes.
            dropout: Dropout probability for regularization.
        """
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.dropout_p = dropout

        # MLP layers
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

        # Initialize weights
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights using Xavier uniform initialization."""
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the MLP.

        Args:
            x: Input tensor of shape (batch_size, input_dim).
               Expected to be L2-normalized SBERT embeddings.

        Returns:
            Logits tensor of shape (batch_size, num_classes).
        """
        # Hidden layer
        h = self.fc1(x)
        h = self.relu(h)
        h = self.dropout(h)

        # Output layer
        logits: torch.Tensor = self.fc2(h)

        return logits

    def get_config(self) -> dict[str, Any]:
        """Return model configuration as a dictionary.

        Useful for logging to W&B or saving with checkpoints.

        Returns:
            Dictionary with model hyperparameters.
        """
        return {
            "model_type": "StaticBERTClassifier",
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "num_classes": self.num_classes,
            "dropout": self.dropout_p,
            "total_params": sum(p.numel() for p in self.parameters()),
            "trainable_params": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> StaticBERTClassifier:
        """Create model from configuration dictionary.

        Args:
            config: Dictionary with model hyperparameters.

        Returns:
            Initialized StaticBERTClassifier.
        """
        return cls(
            input_dim=config.get("input_dim", 384),
            hidden_dim=config.get("hidden_dim", 256),
            num_classes=config.get("num_classes", 12),
            dropout=config.get("dropout", 0.3),
        )

    def __repr__(self) -> str:
        """Return string representation of the model."""
        return (
            f"StaticBERTClassifier("
            f"input_dim={self.input_dim}, "
            f"hidden_dim={self.hidden_dim}, "
            f"num_classes={self.num_classes}, "
            f"dropout={self.dropout_p})"
        )
