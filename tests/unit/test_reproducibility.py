"""Tests for CPPR reproducibility utilities."""

import random

from cppr.utils.reproducibility import get_device, get_experiment_info, set_seed


class TestSetSeed:
    """Tests for the set_seed function."""

    def test_set_seed_deterministic_random(self) -> None:
        """Test that set_seed makes random module deterministic."""
        set_seed(42)
        values1 = [random.random() for _ in range(10)]

        set_seed(42)
        values2 = [random.random() for _ in range(10)]

        assert values1 == values2

    def test_different_seeds_different_values(self) -> None:
        """Test that different seeds produce different values."""
        set_seed(42)
        values1 = [random.random() for _ in range(10)]

        set_seed(123)
        values2 = [random.random() for _ in range(10)]

        assert values1 != values2


class TestGetDevice:
    """Tests for the get_device function."""

    def test_get_device_returns_string(self) -> None:
        """Test that get_device returns a valid device string."""
        device = get_device()
        assert device in ["cpu", "cuda", "mps"]


class TestGetExperimentInfo:
    """Tests for the get_experiment_info function."""

    def test_get_experiment_info_keys(self) -> None:
        """Test that experiment info contains expected keys."""
        info = get_experiment_info()
        assert "python_version" in info
        assert "platform" in info
        assert "cpu_count" in info

    def test_get_experiment_info_types(self) -> None:
        """Test that experiment info values have correct types."""
        info = get_experiment_info()
        assert isinstance(info["python_version"], str)
        assert isinstance(info["platform"], str)
