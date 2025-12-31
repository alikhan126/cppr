# Data Version Control (DVC) Guide

This guide explains how to use DVC for data versioning and pipeline management in the CPPR project.

## Table of Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Pipeline Stages](#pipeline-stages)
- [Common Commands](#common-commands)
- [Workflows](#workflows)
- [Troubleshooting](#troubleshooting)

---

## Overview

**DVC (Data Version Control)** is used in CPPR to:

1. **Version large files** - Track datasets, embeddings, and model checkpoints without bloating Git
2. **Define reproducible pipelines** - Ensure data processing steps are repeatable
3. **Enable collaboration** - Share data via remote storage without committing to Git
4. **Link code to data** - Each Git commit knows exactly which data version it used

### How DVC Works

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   Your Code     │     │   DVC Pointer   │     │  Remote Storage │
│  (Git tracked)  │────▶│ (.dvc files)    │────▶│  (Large files)  │
│                 │     │  (Git tracked)  │     │                 │
└─────────────────┘     └─────────────────┘     └─────────────────┘
```

- **Git tracks**: Code, configs, `.dvc` pointer files
- **DVC tracks**: Large data files, model checkpoints, embeddings

---

## Quick Start

### 1. Install Dependencies

```bash
# Already included in pyproject.toml
make dev
```

### 2. Configure Remote Storage

By default, DVC uses a local temp directory. For persistent storage:

```bash
# Option 1: External USB drive (recommended for thesis)
uv run dvc remote modify local url /Volumes/External/cppr-dvc-storage

# Option 2: Local directory
uv run dvc remote modify local url ~/cppr-data-storage

# Option 3: Create the directory first
mkdir -p /path/to/storage
uv run dvc remote modify local url /path/to/storage
```

### 3. Pull Existing Data

```bash
# Download all tracked data from remote
make dvc-pull
# or
uv run dvc pull
```

### 4. Run the Pipeline

```bash
# Execute all pipeline stages
make pipeline
# or
uv run dvc repro
```

---

## Configuration

### DVC Config File (`.dvc/config`)

```ini
[core]
    remote = local
    autostage = true  # Auto-add .dvc files to Git staging

['remote "local"']
    url = /tmp/cppr-dvc-storage
```

### Modifying Remote URL

```bash
# View current config
uv run dvc remote list

# Change remote URL
uv run dvc remote modify local url /new/path/to/storage

# Add additional remotes (for backup/sharing)
uv run dvc remote add backup /mnt/backup/cppr
```

### DVC Ignore File (`.dvcignore`)

Controls which files DVC ignores when scanning:

```
# Python cache
__pycache__/
*.pyc

# Jupyter
.ipynb_checkpoints/

# MLflow (tracked separately)
mlruns/

# IDE files
.idea/
.vscode/
```

---

## Pipeline Stages

The DVC pipeline is defined in `dvc.yaml`. View it with:

```bash
make dvc-dag
```

### Pipeline Visualization

```
                      ┌───────────────────────────┐
                      │ download_kubernetes_issues │
                      │   (scrape GitHub API)     │
                      └─────────────┬─────────────┘
                                    │
                                    ▼
                      ┌───────────────────────────┐
                      │        preprocess         │
                      │  (clean, filter, split)   │
                      └─────────────┬─────────────┘
                                    │
              ┌─────────────────────┼─────────────────────┐
              ▼                     ▼                     ▼
┌───────────────────┐  ┌───────────────────┐  ┌───────────────────┐
│ generate_embeddings│  │extract_code_signals│  │ create_snapshots  │
│    (SBERT)        │  │  (PR linkage)     │  │   (temporal)      │
└───────────────────┘  └───────────────────┘  └───────────────────┘
```

### Stage Details

| Stage | Input | Output | Duration |
|-------|-------|--------|----------|
| `download_kubernetes_issues` | GitHub API | `data/raw/kubernetes_issues.json` | 2-3 days |
| `preprocess` | Raw JSON | `data/processed/train.parquet`, `test.parquet` | ~5 min |
| `generate_embeddings` | Train data | `data/processed/embeddings.npz` | ~30 min |
| `extract_code_signals` | Train data | `data/features/code_signals.npz` | ~10 min |
| `create_snapshots` | Train data | `data/snapshots/` | ~2 min |

### Running Individual Stages

```bash
# Run a specific stage
uv run dvc repro download_kubernetes_issues

# Run from a specific stage onwards
uv run dvc repro --downstream preprocess

# Force re-run even if nothing changed
uv run dvc repro --force preprocess
```

---

## Common Commands

### Daily Workflow

```bash
# Check what's changed
make dvc-status

# Run pipeline (only changed stages)
make pipeline

# Push new data to remote
make dvc-push
```

### Makefile Targets

| Command | Description |
|---------|-------------|
| `make pipeline` | Run `dvc repro` to execute pipeline |
| `make dvc-status` | Show what's changed since last run |
| `make dvc-pull` | Download data from remote |
| `make dvc-push` | Upload data to remote |
| `make dvc-dag` | Visualize pipeline graph |

### Raw DVC Commands

```bash
# Check pipeline status
uv run dvc status

# Pull all data
uv run dvc pull

# Push all data
uv run dvc push

# View pipeline DAG
uv run dvc dag

# View pipeline DAG as Mermaid
uv run dvc dag --md

# List tracked files
uv run dvc list . --dvc-only

# Show file info
uv run dvc diff
```

---

## Workflows

### Workflow 1: Fresh Clone (New Machine)

```bash
# 1. Clone the repository
git clone https://github.com/your-org/cppr-msds-capstone-project.git
cd cppr-msds-capstone-project

# 2. Install dependencies
make dev

# 3. Configure remote (if different from default)
uv run dvc remote modify local url /your/storage/path

# 4. Pull all data
make dvc-pull

# 5. Verify data exists
ls -la data/raw/
ls -la data/processed/
```

### Workflow 2: Running Experiments

```bash
# 1. Ensure data is up-to-date
make dvc-pull

# 2. Run any pipeline stages needed
make pipeline

# 3. Run your experiment
uv run python train.py --config configs/experiments/kubernetes.yaml

# 4. If you generated new data, track it
dvc add data/new_output.npz
git add data/new_output.npz.dvc
git commit -m "Add new output data"
make dvc-push
```

### Workflow 3: Switching Between Experiments

```bash
# You're on main branch with current data
git status

# Switch to an experiment branch
git checkout experiment-new-features

# Data automatically syncs to match that branch's version
uv run dvc checkout

# Verify data matches the code version
make dvc-status
```

### Workflow 4: Reproducing Past Results

```bash
# Find the commit you want to reproduce
git log --oneline

# Checkout that commit
git checkout abc123

# Get matching data version
uv run dvc checkout

# Reproduce the pipeline (should produce identical results)
make pipeline
```

---

## Troubleshooting

### "No remote storage" Error

```bash
# Check if remote is configured
uv run dvc remote list

# If empty, add one
uv run dvc remote add -d local /path/to/storage
```

### "Modified" Status Won't Go Away

```bash
# Sometimes DVC cache gets confused
uv run dvc checkout --force

# Or re-run the stage
uv run dvc repro --force <stage-name>
```

### Rate Limit During Scraping

The scraper handles this automatically, but if you need to check:

```bash
# Check remaining rate limit
curl -H "Authorization: token $GITHUB_TOKEN" \
     https://api.github.com/rate_limit
```

### Large File Accidentally Committed to Git

```bash
# Remove from Git history (use with caution!)
git filter-branch --force --index-filter \
  'git rm --cached --ignore-unmatch path/to/large/file' HEAD

# Add to DVC instead
dvc add path/to/large/file
git add path/to/large/file.dvc
```

### Pipeline Stage Keeps Re-running

Check if a dependency is changing unexpectedly:

```bash
# See what DVC thinks changed
uv run dvc status --verbose

# Check if output files match cache
uv run dvc diff
```

---

## Best Practices

### DO ✅

- **Commit `.dvc` files** - They're small pointers that should be in Git
- **Run `dvc push` after generating new data** - Keep remote in sync
- **Use `dvc repro`** - Ensures reproducibility
- **Configure persistent storage** - Don't use `/tmp` for important data

### DON'T ❌

- **Don't commit large files to Git** - Use DVC instead
- **Don't edit `dvc.lock` manually** - It's auto-generated
- **Don't forget to push** - Others can't pull data you haven't pushed
- **Don't modify tracked files directly** - Re-run the pipeline stage instead

---

## Related Documentation

- [Data Scraping Guide](DATA_SCRAPING_GUIDE.md) - How to scrape GitHub issues
- [Experiment Tracking Guide](EXPERIMENT_TRACKING.md) - MLflow integration
- [DVC Official Docs](https://dvc.org/doc) - Complete DVC documentation
