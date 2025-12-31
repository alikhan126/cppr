"""Configuration management for CPPR.

This module provides configuration loading and validation using Pydantic Settings.
"""

from cppr.config.settings import Settings, get_settings

__all__ = ["Settings", "get_settings"]
