.PHONY: install dev lint format test test-cov clean docs docs-serve lock add add-dev run download-data pipeline notebook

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
	uv run ruff check src/ tests/ scripts/
	uv run ruff format --check src/ tests/ scripts/
	uv run mypy src/

# Auto-format code
format:
	uv run ruff check --fix src/ tests/ scripts/
	uv run ruff format src/ tests/ scripts/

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

# Download data
download-data:
	uv run python scripts/download_data.py

# Run DVC pipeline
pipeline:
	uv run dvc repro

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
	@echo "make dev          - Setup development environment"
	@echo "make lint         - Run linting and type checks"
	@echo "make format       - Auto-format code"
	@echo "make test         - Run tests"
	@echo "make test-cov     - Run tests with coverage report"
	@echo "make clean        - Clean build artifacts"
	@echo "make notebook     - Start Jupyter Lab"
	@echo "make download-data - Download training data"
	@echo "make help         - Show this help message"
