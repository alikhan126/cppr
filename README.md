# CPPR: Code-Proximity Prioritized Replay

![CPPR](assests/badges/cppr.svg)
![Build](assests/badges/build.svg)
![Coverage](assests/badges/coverage.svg)
![Version](assests/badges/version.svg)
![Status](assests/badges/status.svg)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

A novel continual learning method that uses code-proximity signals to prioritize replay buffer sampling, achieving **84.32% accuracy** with **48% less forgetting** compared to random replay.

## Key Results

| Method | Accuracy | Forgetting | BWT | p-value |
|--------|----------|------------|-----|---------|
| Naive Online | 65.65% | 26.35% | -0.238 | — |
| Random Replay | 80.26% ± 1.50% | 9.39% ± 1.37% | -0.062 | — |
| **CPPR (β=0.2)** | **84.32% ± 1.21%** | **4.83% ± 1.10%** | **-0.018** | **< 0.001** |

*Statistical validation: 5 seeds, paired t-tests, Cohen's d > 4.0 (very large effect)*

## Overview

CPPR addresses the challenge of continual learning on temporal software data. Unlike traditional replay methods that sample uniformly from a buffer, CPPR:

1. **Code-Proximity Signals**: Uses Jaccard similarity over code token sets to prioritize semantically related samples
2. **Age-Weighted Eviction**: Protects older samples from being evicted, preventing catastrophic forgetting
3. **Balanced Sampling**: Combines 20% similarity-based + 80% uniform sampling for optimal diversity

## Quick Start

### Prerequisites

- Python 3.10+
- [uv](https://docs.astral.sh/uv/) package manager

### Installation

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone and setup
git clone https://github.com/alikhan126/cppr-msds-capstone-project.git
cd cppr-msds-capstone-project

# Install dependencies
make dev
```

### Run CPPR Training

```bash
# Train CPPR with optimal configuration (β=0.2, K=5000)
uv run python scripts/train_cppr.py --beta 0.2 --buffer-size 5000 --age-bias 1.0

# Train Random Replay baseline
uv run python scripts/train_random_replay.py --buffer-size 5000

# Run multi-seed experiments
uv run python scripts/run_multi_seed.py --seeds 1,2,3,4,5

# Compute statistical significance
uv run python scripts/compute_significance.py
```

### Generate Thesis Figures

```bash
# Generate all publication-quality figures
uv run python scripts/generate_thesis_figures.py

# Generate ablation analysis report
uv run python scripts/consolidate_ablations.py

# Generate per-project analysis
uv run python scripts/per_project_analysis.py
```

## Final Model Configuration

| Parameter | Value | Justification |
|-----------|-------|---------------|
| **β (code weight)** | 0.2 | Best accuracy (84.85%) from beta sweep |
| **Buffer size K** | 5,000 | Optimal memory-accuracy tradeoff |
| **Similarity metric** | Jaccard | Best on discrete code token sets |
| **age_bias** | 1.0 | Protects early-year samples |
| **Replay ratio** | 0.5 | 50% current + 50% replay |

## Project Structure

```
cppr-msds-capstone-project/
├── src/cppr/                 # Core CPPR implementation
│   ├── training/
│   │   ├── cppr_buffer.py    # CPPR replay buffer with age-weighted eviction
│   │   ├── base_trainer.py   # Unified training loop
│   │   ├── continual_metrics.py  # ACC/BWT/FWT/Forgetting computation
│   │   └── similarity.py     # Jaccard/cosine similarity functions
│   ├── data/
│   │   └── dataset.py        # SEOSS-12 dataset interface
│   └── models/
│       └── classifier.py     # MLP classifier on SBERT embeddings
├── scripts/                   # Training and analysis scripts
│   ├── train_cppr.py         # CPPR training script
│   ├── train_random_replay.py # Random replay baseline
│   ├── train_naive_online.py  # Naive online baseline
│   ├── train_ewc.py          # EWC baseline
│   ├── sweep_beta.py         # β hyperparameter sweep
│   ├── sweep_buffer_size.py  # Buffer size ablation
│   ├── run_multi_seed.py     # Multi-seed experiment runner
│   ├── compute_significance.py # Statistical significance analysis
│   ├── generate_thesis_figures.py # Publication-quality figures
│   ├── consolidate_ablations.py # Ablation report generation
│   └── per_project_analysis.py # Per-project breakdown
├── data/
│   ├── features/seoss12/     # SEOSS-12 dataset features
│   ├── artifacts/            # Experiment results and metrics
│   │   ├── cppr/             # CPPR results (beta sweep, buffer ablation, multi-seed)
│   │   ├── random_replay/    # Random replay results
│   │   ├── naive_online/     # Naive online results
│   │   └── multi_seed/       # Aggregated multi-seed results
│   └── splits/               # Train/val/test temporal splits
├── docs/
│   ├── CPPR_THESIS_REPORT.md # Full thesis (Chapters 1-6)
│   ├── EPIC6_STATISTICAL_VALIDATION_REPORT.md # Statistical analysis
│   ├── thesis/cppr_thesis.tex # LaTeX version
│   └── defense/cppr_defense_slides.md # 30-slide defense presentation
├── reports/
│   ├── figures/thesis/       # Publication-quality figures (PDF + PNG)
│   ├── ablation_analysis.md  # Ablation study summary
│   └── per_project_analysis.md # Per-year performance breakdown
├── models/
│   └── final/cppr_best_model.pt # Final trained model
├── tests/                    # Unit and integration tests
└── configs/                  # Experiment configurations
```

## Dataset: SEOSS-12

| Property | Value |
|----------|-------|
| Total Issues | 112,408 |
| Projects | 12 open-source projects |
| Temporal Range | 2001-2017 (17 learning tasks) |
| Features | SBERT (384d) + code tokens (sparse) |
| Train/Val/Test | 79,001 / 22,875 / 10,532 |

*See [docs/dataset_interface.md](docs/dataset_interface.md) for details.*

## Documentation

| Document | Description |
|----------|-------------|
| [CPPR Thesis Report](docs/CPPR_THESIS_REPORT.md) | Full thesis with Chapters 1-6, figures, and appendices |
| [Statistical Validation](docs/EPIC6_STATISTICAL_VALIDATION_REPORT.md) | Multi-seed analysis, p-values, confidence intervals |
| [Ablation Analysis](reports/ablation_analysis.md) | Beta sweep, buffer size, similarity metric comparison |
| [Per-Project Analysis](reports/per_project_analysis.md) | Per-year forgetting breakdown and retention analysis |
| [Defense Slides](docs/defense/cppr_defense_slides.md) | 30-slide presentation for thesis defense |

## Figures

All figures are in `reports/figures/thesis/`:

| Figure | Description |
|--------|-------------|
| `fig1_main_comparison.pdf` | Main method comparison (Accuracy, BWT, Forgetting) |
| `fig2_temporal_progression.pdf` | Accuracy over 17 temporal tasks |
| `fig3_beta_sweep.pdf` | β hyperparameter sweep curves |
| `fig4_buffer_size.pdf` | Buffer size ablation (CPPR vs Replay) |
| `fig5_accuracy_heatmap.pdf` | Train-year × Test-year accuracy matrix |
| `fig6_confidence_intervals.pdf` | 95% CI comparison for CPPR vs Replay |

## Ablation Studies

### Beta Hyperparameter Sweep

| β | Accuracy | Forgetting | Interpretation |
|---|----------|------------|----------------|
| **0.2** | **84.85%** | 4.56% | **Optimal** |
| 0.3 | 84.71% | 4.77% | Near-optimal |
| 0.5 | 84.50% | 4.42% | Good |
| 0.7 | 84.25% | 4.85% | Over-weighted |

### Buffer Size Ablation

| Buffer K | CPPR Accuracy | Replay Accuracy | CPPR Advantage |
|----------|---------------|-----------------|----------------|
| 2,500 | 83.40% | 78.58% | +4.81% |
| **5,000** | **84.85%** | 80.24% | **+4.62%** |
| 10,000 | 85.22% | 82.43% | +2.79% |

### Similarity Metric Comparison

| Metric | Accuracy | Description |
|--------|----------|-------------|
| **Jaccard** | **84.85%** | Set intersection/union over code tokens |
| Cosine | 84.83% | Cosine similarity on code vectors |
| Temporal-only | 84.02% | β=0, age-weighted eviction only |

## Development

### Code Quality

```bash
make lint       # Run linting and type checks
make format     # Auto-format code
make test       # Run tests
make test-cov   # Tests with coverage
```

### Experiment Tracking

CPPR uses Weights & Biases for experiment tracking:

```bash
# View W&B runs
# Project: wandb.ai/ak58214n-pace-university/cppr-baselines/
```

## Citation

If you use CPPR in your research, please cite:

```bibtex
@mastersthesis{khan2026cppr,
  author  = {Ali Khan},
  title   = {Continual Learning for Temporal Project Classification: Code-Proximity Prioritized Replay},
  school  = {Pace University},
  year    = {2026},
  type    = {Master's Thesis}
}
```

## License

MIT

## Acknowledgments

- Pace University Seidenberg School of CSIS
- SEOSS dataset maintainers
- The continual learning research community
