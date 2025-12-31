.PHONY: install dev lint format test test-cov clean docs docs-serve lock add add-dev run scrape scrape-dry-run pipeline notebook dvc-status dvc-pull dvc-push dvc-dag

# Default Python version
PYTHON_VERSION ?= 3.11

# Install production dependencies
install:
	uv python install $(PYTHON_VERSION)
	uv sync --frozen

# Install all dependencies including dev
dev:
	uv python install $(PYTHON_VERSION)
	uv sync
	uv run pre-commit install

# Lint and format check
lint:
	uv run ruff check src/ tests/
	uv run ruff format --check src/ tests/
	uv run mypy src/

# Auto-format code
format:
	uv run ruff check --fix src/ tests/
	uv run ruff format src/ tests/

# Run tests
test:
	uv run pytest

# Run tests with coverage
test-cov:
	uv run pytest --cov=cppr --cov-report=html
	@echo "Coverage report: htmlcov/index.html"

# Run specific test file
test-file:
	uv run pytest $(FILE) -v

# Clean build artifacts
clean:
	rm -rf build/ dist/ *.egg-info .pytest_cache .mypy_cache .ruff_cache htmlcov/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete

# Build documentation
docs:
	uv run mkdocs build

# Serve documentation locally
docs-serve:
	uv run mkdocs serve

# Update lock file
lock:
	uv lock

# Add a dependency
add:
	uv add $(PKG)

# Add a dev dependency
add-dev:
	uv add --dev $(PKG)

# Run the CLI
run:
	uv run cppr $(ARGS)

# =============================================================================
# Data Acquisition
# =============================================================================

# Download SEOSS 33 dataset (primary dataset for CPPR)
# Source: https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/PDDZ4Q
download-seoss:
	@echo "📥 Downloading SEOSS 33 dataset..."
	@echo "Please download manually from: https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/PDDZ4Q"
	@echo "Extract to: data/raw/seoss33/"
	@echo ""
	@echo "The dataset contains:"
	@echo "  - 33 Apache projects"
	@echo "  - Issues, commits, code, and trace links"
	@echo "  - ~700K artifacts"

# GitHub scraper (kept for future experiments, not primary data source)
scrape:
	uv run python -m cppr.data.scraper --repo kubernetes/kubernetes --output data/raw/kubernetes_issues.json

scrape-dry-run:
	uv run python -m cppr.data.scraper --repo kubernetes/kubernetes --output data/test/kubernetes_sample.json --dry-run

# Run DVC pipeline
pipeline:
	uv run dvc repro

# DVC Commands
dvc-status:
	uv run dvc status

dvc-pull:
	uv run dvc pull

dvc-push:
	uv run dvc push

dvc-dag:
	uv run dvc dag

# Start Jupyter notebook
notebook:
	uv run --with jupyter jupyter lab

# Type check only
typecheck:
	uv run mypy src/

# Build package
build:
	uv build

# Show help
help:
	@echo "CPPR Development Commands"
	@echo "========================="
	@echo ""
	@echo "Setup & Development:"
	@echo "  make dev          - Setup development environment"
	@echo "  make lint         - Run linting and type checks"
	@echo "  make format       - Auto-format code"
	@echo "  make test         - Run tests"
	@echo "  make test-cov     - Run tests with coverage report"
	@echo "  make clean        - Clean build artifacts"
	@echo "  make notebook     - Start Jupyter Lab"
	@echo ""
	@echo "Data Acquisition:"
	@echo "  make download-seoss - Instructions to download SEOSS 33 dataset"
	@echo "  make scrape         - (Legacy) Scrape GitHub issues"
	@echo ""
	@echo "DVC Pipeline:"
	@echo "  make dvc-status   - Show DVC pipeline status"
	@echo "  make dvc-pull     - Pull data from DVC remote"
	@echo "  make dvc-push     - Push data to DVC remote"
	@echo "  make dvc-dag      - Show DVC pipeline DAG"
	@echo ""
	@echo "  make help         - Show this help message"
