# Training Infrastructure Usage

**CPPR-22: Unified Training Infrastructure**

This document describes the lightweight training infrastructure created to eliminate code duplication between continual learning baselines and accelerate CPPR-23 (code-proximity replay) implementation.

## Overview

The training infrastructure provides:

1. **`BaseTrainer`**: A minimal trainer class handling temporal evaluation and metric computation
2. **Continual metrics utilities**: Extracted BWT/FWT computation from existing baselines
3. **Strategy-agnostic design**: Custom training logic via `update_fn` callable

### Key Benefits

- **75% code reduction**: Compare `train_replay_v2.py` (~250 LOC) vs `train_random_replay.py` (~1150 LOC)
- **Reusable evaluation**: Automatic BWT/FWT/forgetting computation
- **Consistent logging**: Unified W&B integration
- **Easy extension**: Just provide a custom `update_fn`

---

## Quick Start

```python
from cppr.training import BaseTrainer, TrainingConfig, create_trainer
from cppr.data.temporal import get_temporal_tasks

# 1. Create model, optimizer, criterion
model = StaticBERTClassifier(input_dim=384, hidden_dim=256, num_classes=12)
trainer = create_trainer(model, learning_rate=0.001, device="mps")

# 2. Get temporal tasks
tasks = get_temporal_tasks(
    processed_dir="data/processed/seoss12",
    feature_dir="data/features/seoss12",
)

# 3. Train with default update (naive fine-tuning)
results = trainer.train_temporal(
    tasks=tasks,
    config=TrainingConfig(epochs_per_year=5, batch_size=32),
)

print(f"Final BWT: {results.summary['final_bwt']:.4f}")
```

---

## Custom Update Functions

The power of `BaseTrainer` comes from the `update_fn` parameter. This is a callable that implements your strategy-specific training logic.

### Update Function Signature

```python
def my_update_fn(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    year: int,           # Current training year
    task_idx: int,       # Current task index (0-based)
    grad_clip: float | None = 1.0,
    **kwargs: Any,       # Additional kwargs from train_temporal()
) -> dict[str, float]:   # Return training metrics
    ...
```

### Example: Random Replay

```python
from cppr.training import ReplayBuffer, create_mixed_batch

def create_replay_update_fn(buffer: ReplayBuffer, replay_ratio: float = 0.5):
    """Factory function to create replay update with captured buffer."""

    def replay_update_fn(
        model, batch, optimizer, criterion, device, year, task_idx,
        grad_clip=1.0, **kwargs
    ):
        model.train()
        text = batch["text"].to(device)
        labels = batch["label"].to(device)

        # Add to buffer
        for i in range(text.shape[0]):
            buffer.add(text=text[i].cpu(), label=int(labels[i].item()), timestamp=year)

        # Create mixed batch
        mixed_text, mixed_labels = create_mixed_batch(
            current_text=text,
            current_labels=labels,
            buffer=buffer,
            replay_ratio=replay_ratio,
            device=device,
        )

        # Train
        optimizer.zero_grad()
        logits = model(mixed_text)
        loss = criterion(logits, mixed_labels)
        loss.backward()

        if grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        return {"loss": loss.item(), "buffer_size": buffer.size}

    return replay_update_fn

# Usage
buffer = ReplayBuffer(capacity=5000)
update_fn = create_replay_update_fn(buffer, replay_ratio=0.5)

results = trainer.train_temporal(
    tasks=tasks,
    update_fn=update_fn,
    config=TrainingConfig(epochs_per_year=5),
)
```

### Example: EWC Regularization

```python
from cppr.training import EWCState, ewc_penalty

def create_ewc_update_fn(ewc_state_holder: dict, lambda_ewc: float = 1000.0):
    """Factory for EWC update with external state management."""

    def ewc_update_fn(
        model, batch, optimizer, criterion, device, year, task_idx,
        grad_clip=1.0, **kwargs
    ):
        model.train()
        text = batch["text"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()

        # Forward pass
        logits = model(text)
        ce_loss = criterion(logits, labels)

        # EWC penalty (0 if no prior state)
        ewc_state = ewc_state_holder.get("state")
        ewc_loss = ewc_penalty(model, ewc_state, lambda_ewc) if ewc_state else 0.0

        # Total loss
        loss = ce_loss + ewc_loss
        loss.backward()

        if grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        return {
            "loss": loss.item(),
            "ce_loss": ce_loss.item(),
            "ewc_loss": ewc_loss.item() if isinstance(ewc_loss, torch.Tensor) else ewc_loss,
        }

    return ewc_update_fn
```

### Example: CPPR (Code-Proximity Replay) - For CPPR-23

```python
def create_cppr_update_fn(
    buffer: ProximityReplayBuffer,  # Your code-proximity buffer
    beta: float = 0.3,              # Trade-off parameter
):
    """Factory for CPPR update with code-proximity weighting."""

    def cppr_update_fn(
        model, batch, optimizer, criterion, device, year, task_idx,
        grad_clip=1.0, **kwargs
    ):
        model.train()
        text = batch["text"].to(device)
        labels = batch["label"].to(device)

        # Add to buffer with code features
        for i in range(text.shape[0]):
            buffer.add(
                text=text[i].cpu(),
                label=int(labels[i].item()),
                code_features=batch.get("code_features", [None])[i],
                timestamp=year,
            )

        # Sample with code-proximity weighting
        replay_batch = buffer.sample_weighted(
            batch_size=text.shape[0] // 2,
            current_code_features=batch.get("code_features"),
            beta=beta,
        )

        # Mix and train (similar to random replay)
        ...

        return {"loss": loss.item(), "buffer_size": buffer.size}

    return cppr_update_fn
```

---

## Configuration

### TrainingConfig

```python
from cppr.training import TrainingConfig

config = TrainingConfig(
    epochs_per_year=5,      # Epochs per temporal task
    batch_size=32,          # Batch size
    grad_clip=1.0,          # Gradient clipping (None to disable)
    num_workers=0,          # DataLoader workers
    log_interval=None,      # Log every N batches (None = end of epoch)
)
```

### TrainingResults

The `train_temporal()` method returns a `TrainingResults` object:

```python
results = trainer.train_temporal(tasks, update_fn, config)

# Access results
print(results.summary)              # Summary statistics dict
print(results.fwt_history)          # FWT over training
print(results.accuracy_matrix)      # Full temporal accuracy matrix
print(results.checkpoints)          # Saved checkpoint paths
print(results.per_epoch_metrics)    # Detailed per-epoch metrics
```

---

## Callbacks

For custom behavior at year boundaries:

```python
def on_year_start(year: int, task: TemporalTask) -> None:
    """Called before training on a new year."""
    print(f"Starting year {year} with {task.n_train} samples")

def on_year_end(year: int, task: TemporalTask, results: dict) -> None:
    """Called after training on a year."""
    # Update EWC state, save buffer snapshots, etc.
    if ewc_enabled:
        ewc_state = compute_fisher(model, train_loader)
        consolidate_ewc_state(old_state, ewc_state, gamma=1.0)

results = trainer.train_temporal(
    tasks=tasks,
    update_fn=my_update_fn,
    on_year_start=on_year_start,
    on_year_end=on_year_end,
)
```

---

## Standalone Baselines

The existing baseline scripts remain unchanged for reproducibility:

| Script | Method | Status |
|--------|--------|--------|
| `scripts/train_static_bert.py` | CPPR-18: Static BERT | Keep as-is |
| `scripts/train_naive_online.py` | CPPR-19: Naive Online | Keep as-is |
| `scripts/train_ewc.py` | CPPR-21: EWC | Keep as-is |
| `scripts/train_random_replay.py` | CPPR-20: Random Replay | Keep as-is |
| `scripts/train_replay_v2.py` | CPPR-20 with BaseTrainer | **New (demo)** |

For new methods (CPPR-23), use `BaseTrainer` to reduce boilerplate.

---

## API Reference

### BaseTrainer

```python
class BaseTrainer:
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        device: str | torch.device = "cpu",
        class_names: list[str] | None = None,
    ) -> None: ...

    def train_temporal(
        self,
        tasks: list[TemporalTask],
        update_fn: Callable = default_update_fn,
        config: TrainingConfig | None = None,
        feature_dir: str | Path = "data/features/seoss12",
        text_embeddings: np.ndarray | None = None,
        labels: np.ndarray | None = None,
        checkpoint_dir: str | Path | None = None,
        checkpoint_prefix: str = "model",
        wandb_run: Any = None,
        on_year_start: Callable | None = None,
        on_year_end: Callable | None = None,
        **update_kwargs: Any,
    ) -> TrainingResults: ...
```

### Continual Metrics

```python
from cppr.training import (
    compute_backward_transfer,  # BWT computation
    compute_forward_transfer,   # FWT computation
    compute_forgetting_rate,    # Per-year forgetting
    compute_average_forgetting, # Average forgetting
    compute_average_accuracy,   # Average accuracy
    TemporalAccuracyMatrix,     # Full tracking class
)
```

---

## Design Decisions

1. **No YAML configs**: Simple argparse + kwargs for quick iteration
2. **No factory pattern**: Direct instantiation for 2-3 methods is cleaner
3. **Existing scripts unchanged**: Maintains reproducibility of published results
4. **Function-based updates**: Simpler than class-based Strategy pattern
5. **~200 LOC BaseTrainer**: Focused and maintainable

---

## References

- CPPR-19: Naive Online Fine-Tuning Baseline
- CPPR-20: Random Experience Replay Baseline
- CPPR-21: Elastic Weight Consolidation Baseline
- CPPR-22: Unified Training Infrastructure (this document)
- CPPR-23: Code-Proximity Prioritized Replay (uses this infrastructure)
