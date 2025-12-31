# CPPR: Code-Proximity Prioritized Replay

![CPPR](assests/badges/cppr.svg)
![Build](assests/badges/build.svg)
![Coverage](assests/badges/coverage.svg)
![Version](assests/badges/version.svg)
![Status](assests/badges/status.svg)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

A continual learning system for incident routing that uses code-proximity signals to prioritize replay buffer sampling.

## Overview

CPPR addresses the challenge of routing GitHub issues to the correct teams in large-scale open-source projects. Unlike traditional approaches that suffer from catastrophic forgetting when labels and codebase evolve, CPPR maintains performance by:

1. **Code-Proximity Signals**: Linking issues to the code they reference via PRs, text mentions, and label centroids
2. **Prioritized Replay**: Using code similarity to prioritize which historical examples to replay during training
3. **Temporal Awareness**: Detecting and adapting to label distribution drift over time

## Quick Start

### Prerequisites

- Python 3.10+
- [uv](https://docs.astral.sh/uv/) package manager
- GitHub Personal Access Token ([create one here](https://github.com/settings/tokens))

### Installation

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and setup
git clone https://github.com/your-org/cppr-msds-capstone-project.git
cd cppr-msds-capstone-project

# Install dependencies and setup pre-commit hooks
make dev

# Set GitHub token
export GITHUB_TOKEN=ghp_your_token_here
```

### Development Commands

```bash
make dev          # Setup development environment
make lint         # Run linting and type checks
make format       # Auto-format code
make test         # Run tests
make test-cov     # Run tests with coverage report
make notebook     # Start Jupyter Lab
make download-data # Download training data
make dvc-pull     # Pull data from DVC remote
make dvc-push     # Push data to DVC remote
make pipeline     # Run DVC data pipeline
make help         # Show all available commands
```

### Run the CLI

```bash
# Show available commands
uv run cppr --help

# Download issues from a repository
uv run cppr download kubernetes/kubernetes --limit 1000

# Train a model (coming soon)
uv run cppr train --config configs/experiments/kubernetes.yaml
```

## Project Structure

```
cppr-msds-capstone-project/
├── .github/
│   ├── workflows/ci.yml          # CI pipeline
│   └── PULL_REQUEST_TEMPLATE.md
├── configs/
│   ├── base.yaml                  # Default configuration
│   └── experiments/
│       └── kubernetes.yaml        # Kubernetes experiment config
├── .dvc/                          # DVC configuration
├── dvc.yaml                       # DVC pipeline definition
├── data/
│   ├── raw/                       # Downloaded issue data (DVC tracked)
│   ├── processed/                 # Preprocessed data (DVC tracked)
│   ├── features/                  # Extracted features (DVC tracked)
│   ├── snapshots/                 # Temporal snapshots (DVC tracked)
│   ├── feasibility/               # Feasibility study data
│   └── validation/                # Cross-repo validation data
├── docs/
│   └── DATA_VALIDATION_REPORT.md  # Data analysis report
├── notebooks/
│   ├── 00_data_feasibility.ipynb
│   ├── 01_cross_repo_validation.ipynb
│   └── 02_data_preparation.ipynb
├── src/cppr/
│   ├── __init__.py
│   ├── cli.py                     # CLI entry point
│   ├── config/
│   │   ├── __init__.py
│   │   └── settings.py            # Pydantic settings
│   ├── data/
│   │   ├── __init__.py
│   │   ├── schemas.py             # Data models
│   │   ├── scraper.py             # GitHub issues scraper
│   │   ├── preprocessing.py       # Data preprocessing
│   │   └── snapshots.py           # Temporal snapshots
│   ├── features/
│   │   ├── __init__.py
│   │   ├── embeddings.py          # Text embeddings (SBERT)
│   │   └── code_signals.py        # Code proximity signals
│   ├── experiment/
│   │   ├── __init__.py
│   │   ├── config.py              # MLflow configuration
│   │   ├── tracker.py             # Experiment tracker
│   │   └── utils.py               # Comparison/export utils
│   └── utils/
│       ├── __init__.py
│       └── reproducibility.py     # Reproducibility utilities
├── mlruns/                         # MLflow tracking data (gitignored)
├── tests/
│   ├── conftest.py                # Pytest fixtures
│   ├── experiment/
│   │   ├── test_tracker.py
│   │   └── test_integration.py
│   └── unit/
│       ├── test_data_schemas.py
│       └── test_reproducibility.py
├── .pre-commit-config.yaml
├── Makefile
├── pyproject.toml
└── README.md
```

## Documentation

| Guide | Description |
|-------|-------------|
| 📊 [Data Validation Report](docs/DATA_VALIDATION_REPORT.md) | Feasibility analysis for Kubernetes, TensorFlow, VSCode |
| 📥 [Data Scraping Guide](docs/DATA_SCRAPING_GUIDE.md) | How to scrape GitHub issues with rate limiting |
| 📦 [DVC Guide](docs/DVC_GUIDE.md) | Data versioning and pipeline management |
| 🧪 [Experiment Tracking](docs/EXPERIMENT_TRACKING.md) | MLflow setup and usage |

## Data Validation Status

**Phase**: Data Validation Complete ✓

📄 **[Full Data Validation Report](docs/DATA_VALIDATION_REPORT.md)**

| Repository | Labels | PR Coverage | Code Signals | Status |
|------------|--------|-------------|--------------|--------|
| **Kubernetes** | 77% (sig/*) | 52% | 70% | ✅ PRIMARY |
| TensorFlow | 68% (comp:*) | 13% | ~40% | ⚠️ Text-only |
| VSCode | 0% (area-*) | 6% | ~20% | ❌ Not viable |

### Key Findings

- **Kubernetes is viable** with 70% code signal coverage via 3-tier extraction
- **Distribution shift detected**: sig/api-machinery dropped 22% between H1→H2 2025
- **Class imbalance**: 45:1 ratio (handled by `ClassBalancer`)

## Configuration

CPPR uses a layered configuration system:

1. **Base config** (`configs/base.yaml`): Default settings
2. **Experiment config** (`configs/experiments/*.yaml`): Experiment-specific overrides
3. **Environment variables**: Runtime overrides with `CPPR_` prefix

Example:
```bash
# Override seed via environment
export CPPR_SEED=123

# Override training batch size
export CPPR_TRAINING__BATCH_SIZE=64
```

## Development

### Code Quality

We use automated tools to maintain code quality:

- **ruff**: Linting and formatting (replaces black, isort, flake8)
- **mypy**: Static type checking (strict mode)
- **pre-commit**: Git hooks for automated checks

```bash
# Run all checks
make lint

# Auto-fix issues
make format

# Run type checking only
make typecheck
```

### Testing

```bash
# Run all tests
make test

# Run with coverage report
make test-cov

# Run specific test file
make test-file FILE=tests/unit/test_data_schemas.py
```

## Data Version Control (DVC)

CPPR uses [DVC](https://dvc.org) to version large datasets, model checkpoints, and experiment artifacts.

### DVC Pipeline

```bash
# View the data pipeline DAG
make dvc-dag

# Run the full data pipeline
make pipeline

# Check pipeline status
make dvc-status
```

**Pipeline Stages:**
1. `download_kubernetes_issues` - Fetch issues from GitHub
2. `preprocess` - Clean, filter, and split data
3. `generate_embeddings` - Create SBERT text embeddings
4. `extract_code_signals` - Extract code proximity signals
5. `create_snapshots` - Create temporal repository snapshots

### Reproducibility

```bash
# Clone repo and get data
git clone https://github.com/your-org/cppr-msds-capstone-project.git
cd cppr-msds-capstone-project

# Install dependencies
make dev

# Pull data from remote storage
make dvc-pull

# Reproduce any experiment by checking out its commit
git checkout <experiment-commit>
dvc checkout  # Data syncs automatically to match code version
```

### Configure DVC Remote

By default, DVC uses a local temporary directory. For persistent storage:

```bash
# Use external drive (recommended for thesis work)
uv run dvc remote modify local url /Volumes/External/cppr-dvc-storage

# Or configure after cloning
uv run dvc remote add -d local /path/to/your/storage
```

## Experiment Tracking

CPPR uses MLflow for experiment tracking. All experiments are logged locally to the `mlruns/` directory.

### Basic Usage

```python
from cppr.experiment import ExperimentTracker

# Start tracking an experiment
with ExperimentTracker(
    experiment_name="cppr-baselines",
    run_name="random-replay-seed42"
) as tracker:
    # Log hyperparameters
    tracker.log_params({
        "learning_rate": 0.001,
        "batch_size": 32,
        "buffer_size": 10000,
    })

    # Set tags for organization
    tracker.set_tags({
        "model": "random_replay",
        "phase": "baseline",
        "dataset": "kubernetes",
    })

    # Log training metrics
    for epoch in range(10):
        tracker.log_metrics({"train/loss": 0.5}, step=epoch)

    # Log CL metrics
    tracker.log_continual_learning_metrics(
        acc=0.82, bwt=-0.05, fwt=0.12
    )

    # Save model checkpoint
    tracker.log_model(model, "final_model")
```

### View Experiments

```bash
# Start MLflow UI
uv run mlflow ui --backend-store-uri ./mlruns --port 5000

# Open http://localhost:5000 in browser
```

### Compare Runs

```python
from cppr.experiment import compare_runs, get_best_run

# Find best performing run
best_run = get_best_run("cppr-baselines", metric="eval/acc")

# Compare multiple runs
df = compare_runs(["run1_id", "run2_id", "run3_id"])
```

## Roadmap

- [x] Data feasibility validation
- [x] Project structure and tooling
- [x] Experiment tracking infrastructure (MLflow)
- [x] Data Version Control (DVC) pipeline
- [ ] Full Kubernetes data download (32K issues)
- [ ] Feature extraction pipeline
- [ ] CPPR algorithm implementation
- [ ] Baseline comparisons (ER, EWC, Naive Fine-tuning)
- [ ] Hyperparameter tuning (β parameter)
- [ ] Results analysis and paper

## License

MIT

## Acknowledgments

- Kubernetes project for providing well-labeled issue data
- The continual learning research community for replay buffer methods
