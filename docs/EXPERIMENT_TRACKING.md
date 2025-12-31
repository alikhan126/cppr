# Experiment Tracking Guide

This guide explains how to use MLflow for experiment tracking in the CPPR project.

## Table of Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [ExperimentTracker API](#experimenttracker-api)
- [Logging Metrics](#logging-metrics)
- [Continual Learning Metrics](#continual-learning-metrics)
- [Comparing Experiments](#comparing-experiments)
- [MLflow UI](#mlflow-ui)
- [Best Practices](#best-practices)

---

## Overview

CPPR uses **MLflow** for experiment tracking to:

1. **Log hyperparameters** - Learning rate, batch size, buffer size, β
2. **Track metrics** - Training loss, accuracy, BWT, FWT
3. **Version models** - Save and load model checkpoints
4. **Compare runs** - Analyze which configurations work best
5. **Ensure reproducibility** - Link experiments to code versions

### Why MLflow?

| Feature | MLflow | W&B | TensorBoard |
|---------|--------|-----|-------------|
| Local-first | ✅ | ❌ | ✅ |
| No account required | ✅ | ❌ | ✅ |
| Model registry | ✅ | ✅ | ❌ |
| CL metrics | Custom | Custom | ❌ |
| Free for thesis | ✅ | Limited | ✅ |

---

## Quick Start

### Basic Usage

```python
from cppr.experiment import ExperimentTracker

# Create a tracked experiment
with ExperimentTracker(
    experiment_name="cppr-baselines",
    run_name="random-replay-seed42"
) as tracker:
    # Log hyperparameters
    tracker.log_params({
        "learning_rate": 0.001,
        "batch_size": 32,
        "buffer_size": 10000,
        "beta": 0.5,
    })

    # Set tags for filtering
    tracker.set_tags({
        "model": "cppr",
        "phase": "baseline",
    })

    # Training loop
    for epoch in range(10):
        loss = train_one_epoch()
        tracker.log_metrics({"train/loss": loss}, step=epoch)

    # Log final evaluation
    tracker.log_continual_learning_metrics(
        acc=0.82,
        bwt=-0.05,
        fwt=0.12,
    )
```

### View Results

```bash
# Start MLflow UI
uv run mlflow ui --backend-store-uri ./mlruns --port 5000

# Open in browser
open http://localhost:5000
```

---

## ExperimentTracker API

### Initialization

```python
from cppr.experiment import ExperimentTracker

tracker = ExperimentTracker(
    experiment_name="my-experiment",  # Groups related runs
    run_name="descriptive-run-name",  # This specific run
    tracking_uri="./mlruns",          # Where to store data
    tags={"model": "cppr"},           # Initial tags
)
```

### Context Manager (Recommended)

```python
# Automatically handles start/end
with ExperimentTracker(...) as tracker:
    # Your experiment code
    pass
# Run automatically ended and saved
```

### Manual Control

```python
tracker = ExperimentTracker(...)
tracker.start_run()

try:
    # Your experiment code
    pass
finally:
    tracker.end_run()
```

---

## Logging Metrics

### Single Metrics

```python
# Log a single metric
tracker.log_metric("accuracy", 0.85)

# Log with step number
tracker.log_metric("train/loss", 0.234, step=100)
```

### Multiple Metrics

```python
# Log multiple metrics at once
tracker.log_metrics({
    "train/loss": 0.234,
    "train/acc": 0.91,
    "val/loss": 0.312,
    "val/acc": 0.87,
}, step=epoch)
```

### Metric Naming Convention

Use `/` to organize metrics into groups:

```python
# Training metrics
tracker.log_metrics({
    "train/loss": loss,
    "train/acc": acc,
    "train/lr": current_lr,
})

# Validation metrics
tracker.log_metrics({
    "val/loss": val_loss,
    "val/acc": val_acc,
})

# Evaluation metrics
tracker.log_metrics({
    "eval/acc": final_acc,
    "eval/f1_macro": f1,
})
```

---

## Continual Learning Metrics

CPPR tracks specialized continual learning metrics:

### ACC (Average Accuracy)

Average accuracy across all tasks after training on the final task.

### BWT (Backward Transfer)

Measures forgetting: negative = forgetting occurred.

```
BWT = (1/T-1) Σ (R_T,i - R_i,i)

Where:
- R_T,i = accuracy on task i after training on task T
- R_i,i = accuracy on task i right after training on it
```

### FWT (Forward Transfer)

Measures how much learning on past tasks helps future tasks.

### Logging CL Metrics

```python
# After completing all tasks
tracker.log_continual_learning_metrics(
    acc=0.82,    # Final average accuracy
    bwt=-0.05,   # Backward transfer (negative = forgetting)
    fwt=0.12,    # Forward transfer
)

# This logs:
# - eval/acc: 0.82
# - eval/bwt: -0.05
# - eval/fwt: 0.12
```

### Custom CL Metrics

```python
# Log per-task accuracies
for task_id, acc in enumerate(task_accuracies):
    tracker.log_metric(f"task/{task_id}/acc", acc)

# Log forgetting per task
for task_id, forgot in enumerate(forgetting):
    tracker.log_metric(f"task/{task_id}/forgetting", forgot)
```

---

## Comparing Experiments

### Using Python API

```python
from cppr.experiment import compare_runs, get_best_run

# Find best run by metric
best_run_id = get_best_run(
    experiment_name="cppr-baselines",
    metric="eval/acc",
    minimize=False,  # Higher is better
)

# Compare multiple runs
df = compare_runs(
    run_ids=["run1_id", "run2_id", "run3_id"],
    metrics=["eval/acc", "eval/bwt", "eval/fwt"],
    params=["learning_rate", "buffer_size", "beta"],
)

print(df)
```

### Using MLflow UI

1. Start UI: `uv run mlflow ui --port 5000`
2. Select experiment from sidebar
3. Check runs to compare
4. Click "Compare" button
5. View parallel coordinates plot

### Filtering Runs

```python
from cppr.experiment import get_runs_by_tag

# Get all CPPR model runs
cppr_runs = get_runs_by_tag(
    experiment_name="cppr-thesis",
    tag_key="model",
    tag_value="cppr",
)

# Get baseline runs
baseline_runs = get_runs_by_tag(
    experiment_name="cppr-thesis",
    tag_key="phase",
    tag_value="baseline",
)
```

---

## MLflow UI

### Starting the UI

```bash
# Default (uses ./mlruns)
uv run mlflow ui

# Custom port
uv run mlflow ui --port 5001

# Specify tracking URI
uv run mlflow ui --backend-store-uri ./mlruns
```

### UI Features

| Feature | Description |
|---------|-------------|
| **Experiments** | Group of related runs |
| **Runs** | Individual training sessions |
| **Metrics** | Line charts of training progress |
| **Parameters** | Hyperparameters used |
| **Artifacts** | Saved models, files |
| **Compare** | Side-by-side run comparison |

### Organizing Experiments

```
mlruns/
├── cppr-baselines/      # Baseline methods (ER, EWC, etc.)
│   ├── run_001/
│   ├── run_002/
│   └── ...
├── cppr-ablations/      # Ablation studies
│   ├── beta_0.0/
│   ├── beta_0.5/
│   └── beta_1.0/
└── cppr-final/          # Final experiments for thesis
    ├── best_cppr/
    └── best_baseline/
```

---

## Logging Parameters

### Hyperparameters

```python
tracker.log_params({
    # Model
    "model_name": "microsoft/codebert-base",
    "hidden_size": 768,

    # Training
    "learning_rate": 2e-5,
    "batch_size": 32,
    "epochs": 10,

    # CPPR specific
    "buffer_size": 10000,
    "beta": 0.5,
    "sample_size": 256,
})
```

### System Info (Automatic)

```python
# Logged automatically by ExperimentTracker
tracker.log_system_info()

# Logs:
# - system/python_version
# - system/torch_version
# - system/cuda_available
# - system/platform
# - system/cpu_count
```

### Git Info (Automatic)

```python
# Logged automatically
# - git/commit
# - git/branch
# - git/dirty (uncommitted changes)
```

### DVC Info

```python
from cppr.experiment.utils import get_dvc_info

# Log DVC version for reproducibility
dvc_info = get_dvc_info()
tracker.log_params(dvc_info)

# Logs:
# - dvc_version
# - dvc_remote
# - dvc_status
```

---

## Saving Models

### Log Model Checkpoint

```python
# Save model as MLflow artifact
tracker.log_model(model, "final_model")

# With custom path
tracker.log_artifact("checkpoints/best.pt", "models")
```

### Load Model

```python
import mlflow

# Load from run
model = mlflow.pytorch.load_model(f"runs:/{run_id}/final_model")

# Or from artifact path
model = mlflow.pytorch.load_model("mlruns/123/abc/artifacts/final_model")
```

---

## Best Practices

### 1. Use Descriptive Names

```python
# Good
ExperimentTracker(
    experiment_name="cppr-kubernetes-ablations",
    run_name="beta-0.5-buffer-10k-seed42"
)

# Bad
ExperimentTracker(
    experiment_name="exp1",
    run_name="run"
)
```

### 2. Tag Everything

```python
tracker.set_tags({
    "model": "cppr",
    "dataset": "kubernetes",
    "phase": "ablation",
    "hypothesis": "beta-sensitivity",
})
```

### 3. Log Early and Often

```python
# Log params at start
tracker.log_params(config)

# Log metrics every epoch
for epoch in range(epochs):
    tracker.log_metrics({"train/loss": loss}, step=epoch)

# Log final metrics
tracker.log_continual_learning_metrics(acc, bwt, fwt)
```

### 4. Set Seeds for Reproducibility

```python
from cppr.utils.reproducibility import set_seed

seed = 42
set_seed(seed)
tracker.log_param("seed", seed)
```

### 5. Export for Thesis

```python
from cppr.experiment import export_run_data

# Export best run for thesis tables
export_run_data(
    run_id=best_run_id,
    output_path="results/best_cppr.csv",
    include_metric_history=True,
)
```

---

## Common Patterns

### Hyperparameter Sweep

```python
betas = [0.0, 0.25, 0.5, 0.75, 1.0]

for beta in betas:
    with ExperimentTracker(
        experiment_name="cppr-beta-sweep",
        run_name=f"beta-{beta}"
    ) as tracker:
        tracker.log_param("beta", beta)

        # Train model
        results = train(beta=beta)

        tracker.log_continual_learning_metrics(**results)
```

### Cross-Validation

```python
for fold in range(5):
    with ExperimentTracker(
        experiment_name="cppr-cv",
        run_name=f"fold-{fold}"
    ) as tracker:
        tracker.log_params({"fold": fold, **config})

        results = train_fold(fold)
        tracker.log_metrics(results)
```

### Resumable Training

```python
# Check if run exists
existing_run = mlflow.search_runs(
    filter_string=f"tags.run_name = '{run_name}'"
)

if not existing_run.empty:
    run_id = existing_run.iloc[0].run_id
    # Resume existing run
else:
    # Start new run
    run_id = None
```

---

## Related Documentation

- [DVC Guide](DVC_GUIDE.md) - Data versioning
- [Data Scraping Guide](DATA_SCRAPING_GUIDE.md) - Getting the data
- [MLflow Docs](https://mlflow.org/docs/latest/) - Official documentation
