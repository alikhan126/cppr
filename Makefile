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

# Scrape GitHub issues from main kubernetes repo
scrape:
	uv run python -m cppr.data.scraper --repo kubernetes/kubernetes --output data/raw/kubernetes_issues.json

# Scrape dry run (first 100 issues for testing)
scrape-dry-run:
	uv run python -m cppr.data.scraper --repo kubernetes/kubernetes --output data/test/kubernetes_sample.json --dry-run

# Scrape multiple Kubernetes ecosystem repos (for 100K+ dataset)
# Includes kubernetes/kubernetes - use scrape-other-repos if you already have k/k
scrape-ecosystem:
	@echo "Scraping Kubernetes ecosystem repos..."
	uv run python -m cppr.data.scraper --repo kubernetes/kubernetes --output data/raw/kubernetes_kubernetes.json --no-sig-filter
	$(MAKE) scrape-other-repos
	@echo "✅ All repos scraped! Merge with: make merge-issues"

# Scrape other repos (excludes kubernetes/kubernetes - run this if k/k is already scraped)
scrape-other-repos:
	@echo "Scraping additional repos (excluding k/k)..."
	uv run python -m cppr.data.scraper --repo kubernetes/website --output data/raw/kubernetes_website.json --no-sig-filter
	uv run python -m cppr.data.scraper --repo kubernetes/minikube --output data/raw/kubernetes_minikube.json --no-sig-filter
	uv run python -m cppr.data.scraper --repo kubernetes/test-infra --output data/raw/kubernetes_test-infra.json --no-sig-filter
	uv run python -m cppr.data.scraper --repo kubernetes/enhancements --output data/raw/kubernetes_enhancements.json --no-sig-filter
	uv run python -m cppr.data.scraper --repo kubernetes/kops --output data/raw/kubernetes_kops.json --no-sig-filter
	uv run python -m cppr.data.scraper --repo kubernetes/dashboard --output data/raw/kubernetes_dashboard.json --no-sig-filter
	uv run python -m cppr.data.scraper --repo kubernetes/ingress-nginx --output data/raw/kubernetes_ingress-nginx.json --no-sig-filter
	uv run python -m cppr.data.scraper --repo etcd-io/etcd --output data/raw/etcd_etcd.json --no-sig-filter
	uv run python -m cppr.data.scraper --repo helm/helm --output data/raw/helm_helm.json --no-sig-filter
	uv run python -m cppr.data.scraper --repo istio/istio --output data/raw/istio_istio.json --no-sig-filter
	uv run python -m cppr.data.scraper --repo prometheus/prometheus --output data/raw/prometheus_prometheus.json --no-sig-filter
	@echo "✅ Additional repos scraped!"

# Merge all scraped issues into one dataset
merge-issues:
	uv run python -c "\
import json; \
from pathlib import Path; \
issues = []; \
for f in Path('data/raw').glob('*.json'): \
    if not str(f).endswith('.checkpoint'): \
        with open(f) as fp: \
            data = json.load(fp); \
            for issue in data: \
                issue['source_repo'] = f.stem; \
            issues.extend(data); \
            print(f'{f.name}: {len(data):,} issues'); \
print(f'\\nTotal: {len(issues):,} issues'); \
with open('data/raw/all_issues.json', 'w') as fp: \
    json.dump(issues, fp); \
print('Saved to data/raw/all_issues.json')"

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
	@echo "make dev          - Setup development environment"
	@echo "make lint         - Run linting and type checks"
	@echo "make format       - Auto-format code"
	@echo "make test         - Run tests"
	@echo "make test-cov     - Run tests with coverage report"
	@echo "make clean        - Clean build artifacts"
	@echo "make notebook     - Start Jupyter Lab"
	@echo "make scrape       - Scrape full Kubernetes dataset"
	@echo "make scrape-dry-run - Test scraper with 100 issues"
	@echo "make dvc-status   - Show DVC pipeline status"
	@echo "make dvc-pull     - Pull data from DVC remote"
	@echo "make dvc-push     - Push data to DVC remote"
	@echo "make dvc-dag      - Show DVC pipeline DAG"
	@echo "make help         - Show this help message"
