# Data Scraping Guide

This guide explains how to scrape GitHub issues for the CPPR project using the built-in scraper.

## Table of Contents

- [Overview](#overview)
- [Prerequisites](#prerequisites)
- [Quick Start](#quick-start)
- [Scraper Options](#scraper-options)
- [Understanding the Output](#understanding-the-output)
- [Long-Running Scrapes](#long-running-scrapes)
- [Troubleshooting](#troubleshooting)

---

## Overview

The CPPR GitHub Issues Scraper downloads issues from GitHub repositories with:

- **Automatic rate limiting** - Detects API limits and waits automatically
- **Checkpoint/resume** - Can stop and restart without losing progress
- **Data validation** - Filters issues that don't meet quality criteria
- **SIG label extraction** - Parses Kubernetes SIG labels for classification

### Expected Data Volume

| Repository | Total Issues | After Filtering | Storage |
|------------|-------------|-----------------|---------|
| kubernetes/kubernetes | ~100,000 | ~80,000 | ~300MB |

### Time Estimates

| Rate | Duration for 100K issues |
|------|-------------------------|
| Authenticated (5000/hr) | ~20 hours |
| With checkpointing | 2-3 days (can pause/resume) |

---

## Prerequisites

### 1. GitHub Personal Access Token

Create a token at: https://github.com/settings/tokens

**Required scopes:**
- `public_repo` (read access to public repositories)

**Setup:**

```bash
# Option 1: Environment variable (recommended)
export GITHUB_TOKEN=ghp_your_token_here

# Option 2: Add to .env file
echo "GITHUB_TOKEN=ghp_your_token_here" >> .env
```

### 2. Verify Token Works

```bash
# Check rate limit
curl -H "Authorization: token $GITHUB_TOKEN" \
     https://api.github.com/rate_limit

# Should show: "limit": 5000
```

---

## Quick Start

### Test Run (100 issues)

```bash
# Using Makefile
make scrape-dry-run

# Using CLI directly
uv run cppr download --dry-run

# Using module directly
uv run python -m cppr.data.scraper \
    --repo kubernetes/kubernetes \
    --output data/test/sample.json \
    --dry-run
```

### Full Scrape

```bash
# Using Makefile
make scrape

# Using CLI
uv run cppr download

# With custom options
uv run cppr download \
    --output data/raw/kubernetes_issues.json \
    --state all \
    --checkpoint-every 500
```

---

## Scraper Options

### CLI Options

```bash
uv run cppr download --help
```

| Option | Default | Description |
|--------|---------|-------------|
| `REPO` | `kubernetes/kubernetes` | Repository to scrape |
| `-o, --output` | `data/raw/kubernetes_issues.json` | Output file path |
| `--state` | `all` | Filter: `open`, `closed`, or `all` |
| `-n, --limit` | None | Max issues to scrape |
| `--dry-run` | False | Test mode (100 issues only) |
| `--checkpoint-every` | 1000 | Save progress every N issues |

### Advanced Options (Module)

```bash
uv run python -m cppr.data.scraper --help
```

| Option | Description |
|--------|-------------|
| `--since YYYY-MM-DD` | Only issues after this date |
| `--until YYYY-MM-DD` | Only issues before this date |
| `--no-sig-filter` | Don't require SIG labels |
| `--min-words N` | Minimum word count (default: 10) |

### Examples

```bash
# Scrape last 2 years of issues
uv run python -m cppr.data.scraper \
    --repo kubernetes/kubernetes \
    --output data/raw/k8s_recent.json \
    --since 2023-01-01

# Scrape a different repository (without SIG filter)
uv run python -m cppr.data.scraper \
    --repo tensorflow/tensorflow \
    --output data/raw/tf_issues.json \
    --no-sig-filter

# Limited scrape for testing
uv run cppr download -n 1000 -o data/test/k8s_1k.json
```

---

## Understanding the Output

### Output File Structure

```json
[
  {
    "number": 12345,
    "title": "kubelet fails to start on CoreOS",
    "body": "When starting kubelet on CoreOS...",
    "state": "closed",
    "labels": ["sig/node", "kind/bug", "priority/p1"],
    "sig_labels": ["node"],
    "kind_labels": ["bug"],
    "priority_labels": ["p1"],
    "area_labels": [],
    "created_at": "2020-03-15T10:30:00Z",
    "updated_at": "2020-03-20T14:22:00Z",
    "closed_at": "2020-03-20T14:22:00Z",
    "comments_count": 8,
    "url": "https://github.com/kubernetes/kubernetes/issues/12345",
    "user_login": "developer123",
    "user_type": "User",
    "reactions_total": 5,
    "linked_prs": [],
    "scraped_at": "2025-01-01T12:00:00.000000"
  },
  ...
]
```

### Field Descriptions

| Field | Type | Description |
|-------|------|-------------|
| `number` | int | Issue number |
| `title` | str | Issue title |
| `body` | str | Issue description |
| `state` | str | `open` or `closed` |
| `labels` | list | All labels on the issue |
| `sig_labels` | list | Extracted SIG labels (`sig/node` → `node`) |
| `kind_labels` | list | Issue type (`bug`, `feature`, etc.) |
| `priority_labels` | list | Priority level |
| `created_at` | str | ISO timestamp |
| `closed_at` | str | ISO timestamp or null |
| `comments_count` | int | Number of comments |
| `user_login` | str | Author's GitHub username |
| `linked_prs` | list | Placeholder for PR linking (CPPR-8) |

### Validation Filters

Issues are filtered out if they:

1. **No SIG label** - Must have at least one `sig/*` label
2. **Too short** - Title + body must have ≥10 words
3. **Bot author** - Excludes `k8s-ci-robot`, `k8s-merge-robot`, etc.
4. **Excluded labels** - `lifecycle/rotten`, `triage/duplicate`

---

## Long-Running Scrapes

### Running in Background

```bash
# Using nohup (recommended)
nohup make scrape > scrape.log 2>&1 &

# Check progress
tail -f scrape.log

# Or using screen
screen -S scraper
make scrape
# Ctrl+A, D to detach
# screen -r scraper to reattach
```

### Monitoring Progress

```bash
# View log
tail -f scrape.log

# Check checkpoint file
cat data/raw/kubernetes_issues.json.checkpoint

# Example checkpoint:
{
  "repo": "kubernetes/kubernetes",
  "issues_collected": 45000,
  "last_issue_number": 98765,
  "timestamp": "2025-01-01T15:30:00"
}
```

### Resuming After Interruption

Just run the same command again:

```bash
# Scraper automatically detects checkpoint and resumes
make scrape
```

You'll see:
```
📂 Resuming from checkpoint: 45000 issues
```

### Checkpoint Files

During scraping, these files are created:

| File | Purpose |
|------|---------|
| `*.json.checkpoint` | Metadata (progress, last issue) |
| `*.json.partial` | Partial data (issues collected so far) |

These are automatically cleaned up when scraping completes.

---

## Troubleshooting

### Rate Limit Exceeded

**Symptom:** Scraper pauses with "Rate limit reached"

**This is normal!** The scraper will:
1. Save a checkpoint
2. Wait until the rate limit resets (~1 hour)
3. Resume automatically

```
⏳ Rate limit reached. Waiting 62.5 minutes...
Rate limit wait: 100%|██████████| 3750/3750 [1:02:30<00:00]
```

### Token Not Working

```bash
# Verify token is set
echo $GITHUB_TOKEN

# Test token
curl -H "Authorization: token $GITHUB_TOKEN" \
     https://api.github.com/user

# Should return your user info, not an error
```

### Network Errors

The scraper has automatic retry with exponential backoff:

```python
# Default: 3 retries with 2x backoff
# Retry 1: wait 1s
# Retry 2: wait 2s
# Retry 3: wait 4s
```

If persistent network issues:

```bash
# Check connectivity
ping api.github.com

# Retry manually after fixing network
make scrape  # Will resume from checkpoint
```

### Checkpoint Corruption

If checkpoint file is corrupted:

```bash
# Remove checkpoint files
rm data/raw/kubernetes_issues.json.checkpoint
rm data/raw/kubernetes_issues.json.partial

# Start fresh
make scrape
```

### Disk Space Issues

Check available space:

```bash
df -h .

# Expected sizes:
# Raw JSON: ~300MB
# Processed data: ~200MB
# Embeddings: ~2GB
```

---

## Integration with DVC

After scraping completes, the data is tracked by DVC:

```bash
# The DVC pipeline uses the scraper
# Stage: download_kubernetes_issues
uv run dvc repro download_kubernetes_issues

# Or run full pipeline
make pipeline

# Push to remote storage
make dvc-push
```

See [DVC Guide](DVC_GUIDE.md) for more details.

---

## Python API

For programmatic use:

```python
from cppr.data.scraper import GitHubIssuesScraper, ScraperConfig

# Custom configuration
config = ScraperConfig(
    checkpoint_interval=500,
    min_word_count=20,
    require_sig_label=True,
    exclude_bots=True,
)

# Create scraper
scraper = GitHubIssuesScraper(
    repo="kubernetes/kubernetes",
    output_path="data/raw/kubernetes_issues.json",
    config=config,
    state="all",
)

# Run scrape
issues = scraper.scrape_all_issues()

print(f"Scraped {len(issues)} issues")
```

### ScraperConfig Options

```python
@dataclass
class ScraperConfig:
    api_url: str = "https://api.github.com"
    timeout: int = 30
    retry_attempts: int = 3
    backoff_factor: float = 2.0
    rate_limit_buffer: int = 100
    checkpoint_interval: int = 1000
    min_word_count: int = 10
    require_sig_label: bool = True
    exclude_bots: bool = True
    bot_patterns: list[str] = ["k8s-ci-robot", ...]
    exclude_labels: list[str] = ["lifecycle/rotten", ...]
```

---

## Related Documentation

- [DVC Guide](DVC_GUIDE.md) - Data versioning and pipelines
- [Experiment Tracking Guide](EXPERIMENT_TRACKING.md) - MLflow integration
- [GitHub API Docs](https://docs.github.com/en/rest) - Official API reference
