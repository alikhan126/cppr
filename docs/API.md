# CPPR API Documentation

This document provides API reference for the core CPPR components.

## Table of Contents

- [CPPRBuffer](#cpprbuffer)
- [BaseTrainer](#basetrainer)
- [Continual Metrics](#continual-metrics)
- [Similarity Functions](#similarity-functions)

---

## CPPRBuffer

The `CPPRBuffer` class implements the Code-Proximity Prioritized Replay buffer with age-weighted eviction.

### Location

```python
from cppr.training.cppr_buffer import CPPRBuffer
```

### Constructor

```python
CPPRBuffer(
    capacity: int = 5000,
    beta: float = 0.2,
    temperature: float = 1.0,
    similarity_metric: str = "jaccard",
    age_bias: float = 1.0,
    seed: int = 42,
)
```

#### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `capacity` | int | 5000 | Maximum buffer size |
| `beta` | float | 0.2 | Code-proximity weight (0=uniform, 1=similarity-only) |
| `temperature` | float | 1.0 | Softmax temperature for similarity weighting |
| `similarity_metric` | str | "jaccard" | Similarity function ("jaccard" or "cosine") |
| `age_bias` | float | 1.0 | Age weighting for eviction (0=uniform, higher=protect older) |
| `seed` | int | 42 | Random seed for reproducibility |

### Methods

#### `add(text, label, code_set=None, project=None, timestamp=None) -> bool`

Add a sample to the buffer with age-weighted reservoir eviction.

```python
# Add sample with code features
buffer.add(
    text=text_embedding,      # np.ndarray (384,)
    label=5,                   # int
    code_set={"import", "os"}, # Set[str] or None
    project="eclipse",         # str or None
    timestamp=2015             # int (year) or None
)
```

**Returns:** `True` if sample was added, `False` if rejected by reservoir sampling.

#### `sample(n, current_code_sets=None) -> Tuple[np.ndarray, np.ndarray, Dict]`

Sample `n` items from buffer with code-proximity weighting.

```python
# Sample with similarity weighting
texts, labels, stats = buffer.sample(
    n=256,
    current_code_sets=[{"import", "numpy"}, {"class", "Model"}]
)

# stats contains:
# - "avg_similarity_sampled": mean similarity of sampled items
# - "n_samples": number of samples returned
```

**Returns:** Tuple of (text_embeddings, labels, sampling_stats).

#### `state_dict() -> Dict`

Get buffer state for checkpointing.

```python
state = buffer.state_dict()
torch.save({"buffer": state}, "checkpoint.pt")
```

#### `load_state_dict(state: Dict) -> None`

Restore buffer from checkpoint.

```python
checkpoint = torch.load("checkpoint.pt")
buffer.load_state_dict(checkpoint["buffer"])
```

### Properties

| Property | Type | Description |
|----------|------|-------------|
| `size` | int | Current number of samples in buffer |
| `capacity` | int | Maximum buffer capacity |
| `total_seen` | int | Total samples seen (for reservoir sampling) |

### Example

```python
from cppr.training.cppr_buffer import CPPRBuffer

# Create buffer with optimal configuration
buffer = CPPRBuffer(
    capacity=5000,
    beta=0.2,
    age_bias=1.0,
    similarity_metric="jaccard"
)

# Add samples during training
for year in range(2001, 2018):
    for sample in get_year_data(year):
        buffer.add(
            text=sample.embedding,
            label=sample.label,
            code_set=sample.code_tokens,
            timestamp=year
        )

# Sample for replay
replay_texts, replay_labels, stats = buffer.sample(
    n=batch_size // 2,
    current_code_sets=current_batch_code_sets
)
```

---

## BaseTrainer

The `BaseTrainer` class provides a unified training and evaluation loop for all continual learning methods.

### Location

```python
from cppr.training.base_trainer import BaseTrainer
```

### Constructor

```python
BaseTrainer(
    model: nn.Module,
    device: str = "cuda",
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    class_weights: Optional[torch.Tensor] = None,
)
```

### Methods

#### `train_epoch(dataloader) -> Dict[str, float]`

Train for one epoch.

```python
metrics = trainer.train_epoch(train_loader)
# metrics = {"loss": 0.45, "accuracy": 0.82}
```

#### `evaluate(dataloader) -> Dict[str, float]`

Evaluate on a dataset.

```python
metrics = trainer.evaluate(test_loader)
# metrics = {"loss": 0.32, "accuracy": 0.85}
```

#### `train_with_replay(current_loader, replay_batch) -> Dict[str, float]`

Train with combined current + replay data.

```python
# Get replay batch from buffer
replay_texts, replay_labels, _ = buffer.sample(batch_size // 2)

metrics = trainer.train_with_replay(
    current_loader=current_year_loader,
    replay_batch=(replay_texts, replay_labels)
)
```

---

## Continual Metrics

Functions for computing standard continual learning metrics.

### Location

```python
from cppr.training.continual_metrics import (
    compute_bwt,
    compute_fwt,
    compute_forgetting,
    compute_avg_accuracy,
    TemporalMetricsTracker,
)
```

### Functions

#### `compute_bwt(accuracy_matrix: Dict[str, float], years: List[int]) -> float`

Compute Backward Transfer (BWT).

```python
# accuracy_matrix: {"train_year_test_year": accuracy}
bwt = compute_bwt(accuracy_matrix, years=[2001, 2002, ..., 2017])
# bwt in range [-1, 1], higher is better
```

**Formula:**
$$\text{BWT} = \frac{1}{N-1} \sum_{i=1}^{N-1} (\text{Acc}(i, N) - \text{Acc}(i, i))$$

#### `compute_forgetting(accuracy_matrix: Dict[str, float], years: List[int]) -> float`

Compute average forgetting.

```python
forgetting = compute_forgetting(accuracy_matrix, years)
# forgetting in range [0, 1], lower is better
```

**Formula:**
$$\text{Forgetting} = \frac{1}{N-1} \sum_{i=1}^{N-1} \max_j (\text{Acc}(i, j) - \text{Acc}(i, N))$$

#### `compute_avg_accuracy(accuracy_matrix: Dict[str, float], years: List[int]) -> float`

Compute average accuracy across all tasks at final time step.

```python
avg_acc = compute_avg_accuracy(accuracy_matrix, years)
# avg_acc in range [0, 1]
```

### TemporalMetricsTracker

Class for tracking metrics across temporal tasks.

```python
from cppr.training.continual_metrics import TemporalMetricsTracker

tracker = TemporalMetricsTracker(years=list(range(2001, 2018)))

# After each training year, log accuracies on all seen years
for train_year in range(2001, 2018):
    for test_year in range(2001, train_year + 1):
        acc = evaluate(model, get_test_data(test_year))
        tracker.log(train_year=train_year, test_year=test_year, accuracy=acc)

# Get final metrics
summary = tracker.compute_summary()
# summary = {"bwt": -0.02, "fwt": 0.0, "forgetting": 0.045, "avg_accuracy": 0.848}

# Export to JSON
tracker.to_json("cppr_temporal_metrics.json")
```

---

## Similarity Functions

Functions for computing similarity between code token sets.

### Location

```python
from cppr.training.similarity import jaccard_similarity, cosine_similarity
```

### Functions

#### `jaccard_similarity(set_a: Set[str], set_b: Set[str]) -> float`

Compute Jaccard similarity between two sets.

```python
sim = jaccard_similarity({"import", "os"}, {"import", "sys"})
# sim = 0.333 (1 intersection / 3 union)
```

#### `compute_batch_similarity(buffer_code_sets: List[Set], current_code_sets: List[Set], metric: str = "jaccard") -> np.ndarray`

Compute pairwise similarity matrix between buffer and current samples.

```python
# Returns matrix of shape (n_buffer, n_current)
similarities = compute_batch_similarity(
    buffer_code_sets=buffer.get_code_sets(),
    current_code_sets=batch_code_sets,
    metric="jaccard"
)

# Get mean similarity per buffer sample
mean_sims = similarities.mean(axis=1)  # (n_buffer,)
```

---

## Complete Training Example

```python
import torch
from cppr.training.cppr_buffer import CPPRBuffer
from cppr.training.base_trainer import BaseTrainer
from cppr.training.continual_metrics import TemporalMetricsTracker
from cppr.models.classifier import MLPClassifier

# Initialize
device = "cuda" if torch.cuda.is_available() else "cpu"
model = MLPClassifier(input_dim=384, hidden_dim=256, num_classes=12)
trainer = BaseTrainer(model, device=device, learning_rate=1e-3)
buffer = CPPRBuffer(capacity=5000, beta=0.2, age_bias=1.0)
tracker = TemporalMetricsTracker(years=list(range(2001, 2018)))

# Training loop
for year in range(2001, 2018):
    train_data = load_year_data(year)

    # Sample replay if buffer not empty
    if buffer.size > 0:
        replay_texts, replay_labels, _ = buffer.sample(
            n=len(train_data) // 2,
            current_code_sets=train_data.code_sets
        )
        combined_data = combine(train_data, replay_texts, replay_labels)
    else:
        combined_data = train_data

    # Train
    for epoch in range(5):
        trainer.train_epoch(combined_data)

    # Add current data to buffer
    for sample in train_data:
        buffer.add(
            text=sample.embedding,
            label=sample.label,
            code_set=sample.code_tokens,
            timestamp=year
        )

    # Evaluate on all seen years
    for test_year in range(2001, year + 1):
        test_data = load_year_data(test_year, split="test")
        acc = trainer.evaluate(test_data)["accuracy"]
        tracker.log(train_year=year, test_year=test_year, accuracy=acc)

# Final metrics
summary = tracker.compute_summary()
print(f"Accuracy: {summary['avg_accuracy']:.2%}")
print(f"Forgetting: {summary['forgetting']:.2%}")
print(f"BWT: {summary['bwt']:.4f}")
```

---

## Configuration Reference

### Optimal CPPR Configuration

```yaml
# CPPR optimal settings (validated via ablation studies)
buffer:
  capacity: 5000
  beta: 0.2
  temperature: 1.0
  similarity_metric: "jaccard"
  age_bias: 1.0

training:
  learning_rate: 0.001
  batch_size: 32
  epochs_per_year: 5
  weight_decay: 0.0001
  replay_ratio: 0.5

model:
  input_dim: 384
  hidden_dim: 256
  dropout: 0.3
  num_classes: 12
```

---

*API Documentation generated: January 2026*
