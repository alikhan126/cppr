# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Initial project structure following PEP 621 and PyPA src-layout
- Configuration management with Pydantic Settings (12-factor app)
- Data schemas for Issue, LabeledIssue, CodeSignal, and RepoState
- CLI entry point with Typer
- GitHub Actions CI pipeline with uv
- Pre-commit hooks with ruff, mypy, and conventional commits
- Makefile for development workflow automation
- Download script for GitHub issue data
- Unit tests for data schemas and reproducibility utilities
- Base configuration and Kubernetes experiment config

### Changed
- Migrated from basic pyproject.toml to full PEP 621 specification
- Updated project name from cppr-feasibility to cppr

## [0.0.1] - 2024-12-31

### Added
- Data feasibility notebooks for Kubernetes, TensorFlow, and VSCode
- Initial data validation report
- Basic uv-managed dependencies
