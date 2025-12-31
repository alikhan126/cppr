# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **CPPR-1**: Project scaffolding and structure
  - PEP 621 compliant `pyproject.toml` with PyPA src-layout
  - Hatchling build backend configuration
  - Project metadata, classifiers, and entry points
  - Dependency management with uv lock file
  - MIT license and comprehensive README

- **CPPR-2**: Configuration management system
  - Pydantic Settings for 12-factor app configuration
  - Layered YAML config composition (`configs/base.yaml`)
  - Environment variable overrides with `CPPR_` prefix
  - Kubernetes experiment configuration (`configs/experiments/kubernetes.yaml`)
  - MLflow tracking configuration (`configs/mlflow.yaml`)

- **CPPR-3**: Data schemas and CLI
  - Data schemas for `Issue`, `LabeledIssue`, `CodeSignal`, and `RepoState`
  - Pydantic validation with strict typing
  - CLI entry point with Typer (`cppr download`, `cppr train`, `cppr evaluate`)
  - Data feasibility notebooks for Kubernetes, TensorFlow, and VSCode

- **CPPR-4**: CI/CD, testing, and quality tooling
  - GitHub Actions CI pipeline with matrix testing (Python 3.10-3.12)
  - Pre-commit hooks: ruff (lint/format), mypy (strict), commitizen
  - Makefile for development workflow automation
  - pytest with coverage reporting and hypothesis testing
  - Unit tests for data schemas and reproducibility utilities
  - Integration tests for experiment tracking
  - Type stubs for external dependencies (`types-PyYAML`, `types-requests`)

- **CPPR-5**: MLflow experiment tracking infrastructure
  - `ExperimentTracker` context manager for unified tracking
  - Continual learning metrics (ACC, BWT, FWT)
  - Experiment comparison and export utilities
  - Reproducibility utilities with seed management
  - Git integration for commit/branch tracking

- **CPPR-6**: Data Version Control (DVC) pipeline
  - DVC initialization with local remote storage
  - 5-stage data pipeline (`dvc.yaml`):
    - `download_kubernetes_issues`: Fetch GitHub issues via API
    - `preprocess`: Clean, filter, and temporal train/val/test split
    - `generate_embeddings`: SBERT text embeddings (sentence-transformers)
    - `extract_code_signals`: Code proximity extraction from PRs
    - `create_snapshots`: Temporal repository snapshots for CL evaluation
  - Data preprocessing module (`cppr.data.preprocessing`)
  - Text embedding generation (`cppr.features.embeddings`)
  - Code signal extraction (`cppr.features.code_signals`)
  - Temporal snapshots (`cppr.data.snapshots`)
  - DVC helper functions for MLflow integration (`get_dvc_info`, `get_git_data_hash`)
  - Makefile targets: `dvc-status`, `dvc-pull`, `dvc-push`, `dvc-dag`

- **CPPR-7**: GitHub Issues Scraper
  - `GitHubIssuesScraper` class with robust error handling
  - Automatic rate limit detection and exponential backoff
  - Checkpoint/resume capability for multi-day scraping runs
  - Progress tracking with tqdm
  - Data validation and filtering (SIG labels, word count, bots)
  - SIG label extraction (`sig/node` → `node`)
  - Configurable via `ScraperConfig` dataclass
  - CLI interface: `python -m cppr.data.scraper`
  - Integration with `cppr download` CLI command
  - Dry-run mode for testing (`--dry-run`)
  - Date range filtering (`--since`, `--until`)
  - Makefile targets: `scrape`, `scrape-dry-run`
  - Unit tests for all scraper components

### Documentation
- `docs/DVC_GUIDE.md` - Comprehensive DVC usage guide
  - Pipeline stages explanation
  - Common commands and workflows
  - Troubleshooting guide
- `docs/DATA_SCRAPING_GUIDE.md` - GitHub scraping guide
  - Setup and prerequisites
  - CLI options and examples
  - Long-running scrape management
  - Output format documentation
- `docs/EXPERIMENT_TRACKING.md` - MLflow experiment tracking guide
  - ExperimentTracker API
  - Continual learning metrics (ACC, BWT, FWT)
  - Comparing experiments
  - Best practices

### Changed
- Migrated from basic pyproject.toml to full PEP 621 specification
- Updated project name from cppr-feasibility to cppr
- Added `dvc>=3.0.0` to project dependencies
- Updated README with DVC documentation and usage instructions
- Added comprehensive mypy ignore rules for external libraries

### Removed
- `scripts/download_data.py` - Replaced by `cppr.data.scraper` module

## [0.1.0] - 2025-12-31

### Added
- Data feasibility notebooks for Kubernetes, TensorFlow, and VSCode
- Initial data validation report
- Basic uv-managed dependencies
