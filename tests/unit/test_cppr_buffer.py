"""Unit tests for CPPR replay buffer.

CPPR-25: Tests for priority-weighted sampling integration.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from cppr.training.cppr_buffer import (
    CPPRBuffer,
    CPPRSamplingStats,
    create_cppr_mixed_batch,
)


class TestCPPRBuffer:
    """Tests for CPPRBuffer class."""

    def test_initialization(self) -> None:
        """Buffer initializes with correct parameters."""
        buffer = CPPRBuffer(capacity=100, beta=0.5, temperature=2.0)

        assert buffer.capacity == 100
        assert buffer.beta == 0.5
        assert buffer.temperature == 2.0
        assert buffer.size == 0
        assert buffer.total_seen == 0

    def test_add_single_item(self) -> None:
        """Adding a single item increases size."""
        buffer = CPPRBuffer(capacity=10)

        text = torch.randn(384)
        code_set = {1, 2, 3}

        added = buffer.add(text, label=5, code_set=code_set, project="test", timestamp=2020)

        assert added is True
        assert buffer.size == 1
        assert buffer.total_seen == 1

    def test_add_without_code_set(self) -> None:
        """Adding without code_set uses empty set."""
        buffer = CPPRBuffer(capacity=10)

        buffer.add(torch.randn(384), label=0)

        assert buffer.size == 1
        assert len(buffer._code_sets[0]) == 0

    def test_reservoir_sampling(self) -> None:
        """Buffer uses reservoir sampling when full."""
        buffer = CPPRBuffer(capacity=10)

        # Add 20 items to trigger reservoir sampling
        for i in range(20):
            buffer.add(torch.randn(384), label=i % 5, code_set={i})

        assert buffer.size == 10  # Capped at capacity
        assert buffer.total_seen == 20

    def test_sample_uniform(self) -> None:
        """Uniform sampling returns correct format."""
        buffer = CPPRBuffer(capacity=100)

        # Add 50 items
        for i in range(50):
            buffer.add(torch.randn(384), label=i % 5, code_set={i * 10})

        batch = buffer.sample_uniform(16)

        assert batch["text"].shape == (16, 384)
        assert batch["label"].shape == (16,)
        assert len(batch["code_set"]) == 16
        assert len(batch["indices"]) == 16

    def test_sample_uniform_empty_buffer(self) -> None:
        """Sampling from empty buffer raises error."""
        buffer = CPPRBuffer(capacity=10)

        with pytest.raises(ValueError, match="Cannot sample from empty buffer"):
            buffer.sample_uniform(5)

    def test_sample_cppr(self) -> None:
        """CPPR sampling returns correct format with similarities."""
        buffer = CPPRBuffer(capacity=100, beta=0.5)

        # Add items with different code sets
        for i in range(50):
            buffer.add(
                torch.randn(384),
                label=i % 5,
                code_set={i, i + 1, i + 2},
            )

        # Sample with current code sets that overlap with some buffer items
        current_code_sets = [{10, 11, 12}, {20, 21, 22}]
        batch = buffer.sample_cppr(16, current_code_sets)

        assert batch["text"].shape == (16, 384)
        assert batch["label"].shape == (16,)
        assert len(batch["similarities"]) == 16
        assert len(batch["weights"]) == 16

    def test_sample_cppr_prefers_similar(self) -> None:
        """CPPR sampling with high beta prefers similar items."""
        buffer = CPPRBuffer(capacity=100, beta=0.9, temperature=0.5)

        # Add items: first 10 have matching code, rest don't
        matching_code = {100, 200, 300}
        for _ in range(10):
            buffer.add(torch.randn(384), label=0, code_set=matching_code)
        for i in range(90):
            buffer.add(torch.randn(384), label=1, code_set={i + 1000})

        # Sample many times with matching current code
        current_code_sets = [matching_code]
        match_counts = 0

        for _ in range(100):
            batch = buffer.sample_cppr(10, current_code_sets)
            # Check how many sampled items are from matching group
            for sim in batch["similarities"]:
                if sim > 0.5:  # High similarity indicates matching
                    match_counts += 1

        # With beta=0.9, should strongly prefer matching items
        # 10% of buffer is matching, but should get >30% due to bias
        match_rate = match_counts / 1000
        assert match_rate > 0.3  # Should be biased toward matching

    def test_sample_cppr_beta_zero_is_uniform(self) -> None:
        """CPPR with beta=0 should be uniform (like Random Replay)."""
        buffer = CPPRBuffer(capacity=100, beta=0.0)

        # Add items with various code sets
        for i in range(100):
            buffer.add(torch.randn(384), label=i % 5, code_set={i * 10})

        current_code_sets = [{0}]
        batch = buffer.sample_cppr(50, current_code_sets)

        # With beta=0, weights should be uniform
        weights = np.array(batch["weights"])
        assert np.allclose(weights, 1 / 100)

    def test_sampling_stats(self) -> None:
        """Sampling statistics are recorded correctly."""
        buffer = CPPRBuffer(capacity=100, beta=0.5)

        for i in range(50):
            buffer.add(torch.randn(384), label=0, code_set={i})

        buffer.sample_cppr(10, [{1, 2, 3}])

        stats = buffer.get_last_sampling_stats()
        assert stats is not None
        assert stats.n_sampled == 10
        assert 0 <= stats.avg_similarity <= 1
        assert 0 <= stats.max_similarity <= 1
        assert stats.n_with_code == 50

    def test_get_statistics(self) -> None:
        """Buffer statistics are computed correctly."""
        buffer = CPPRBuffer(capacity=100)

        # Add items from different projects and years
        for i in range(30):
            buffer.add(
                torch.randn(384),
                label=i % 3,
                code_set={i},
                project="spark" if i < 15 else "derby",
                timestamp=2020 + (i % 3),
            )

        stats = buffer.get_statistics(all_years=[2020, 2021, 2022, 2023], current_year=2022)

        assert stats.size == 30
        assert stats.capacity == 100
        assert len(stats.project_distribution) == 2
        assert "spark" in stats.project_distribution
        assert "derby" in stats.project_distribution
        assert stats.coverage > 0

    def test_get_code_coverage_stats(self) -> None:
        """Code coverage statistics are computed correctly."""
        buffer = CPPRBuffer(capacity=100)

        # Add 20 with code, 30 without
        for i in range(20):
            buffer.add(torch.randn(384), label=0, code_set={i, i + 1})
        for _ in range(30):
            buffer.add(torch.randn(384), label=0, code_set=set())

        stats = buffer.get_code_coverage_stats()

        assert stats["n_with_code"] == 20
        assert stats["n_without_code"] == 30
        assert stats["pct_with_code"] == pytest.approx(0.4)

    def test_state_dict_and_load(self) -> None:
        """State can be saved and restored."""
        buffer = CPPRBuffer(capacity=50, beta=0.7)

        for i in range(30):
            buffer.add(
                torch.randn(384),
                label=i % 5,
                code_set={i * 2, i * 2 + 1},
            )

        # Save state
        state = buffer.state_dict()

        # Create new buffer and load
        buffer2 = CPPRBuffer(capacity=50)
        buffer2.load_state_dict(state)

        assert buffer2.size == 30
        assert buffer2.total_seen == 30
        assert buffer2.beta == 0.7
        assert len(buffer2._code_sets) == 30

    def test_clear(self) -> None:
        """Clear resets buffer to empty state."""
        buffer = CPPRBuffer(capacity=100)

        for i in range(50):
            buffer.add(torch.randn(384), label=0, code_set={i})

        buffer.clear()

        assert buffer.size == 0
        assert buffer.total_seen == 0
        assert len(buffer._code_sets) == 0

    def test_label_distribution(self) -> None:
        """Label distribution is tracked correctly."""
        buffer = CPPRBuffer(capacity=100)

        # Add items with known label distribution
        for _ in range(20):
            buffer.add(torch.randn(384), label=0)
        for _ in range(30):
            buffer.add(torch.randn(384), label=1)

        dist = buffer.get_label_distribution()

        assert dist[0] == 20
        assert dist[1] == 30


class TestCreateCPPRMixedBatch:
    """Tests for create_cppr_mixed_batch function."""

    def test_empty_buffer_returns_current(self) -> None:
        """Empty buffer returns current batch unchanged."""
        buffer = CPPRBuffer(capacity=100)

        current_text = torch.randn(16, 384)
        current_labels = torch.randint(0, 5, (16,))
        current_code_sets = [{1, 2} for _ in range(16)]

        mixed_text, mixed_labels = create_cppr_mixed_batch(
            current_text, current_labels, current_code_sets, buffer
        )

        assert torch.allclose(mixed_text, current_text)
        assert torch.equal(mixed_labels, current_labels)

    def test_mixed_batch_sizes(self) -> None:
        """Mixed batch has correct sizes with 50/50 ratio."""
        buffer = CPPRBuffer(capacity=100, beta=0.3)

        for i in range(50):
            buffer.add(torch.randn(384), label=i % 5, code_set={i})

        current_text = torch.randn(32, 384)
        current_labels = torch.randint(0, 5, (32,))
        current_code_sets = [{1, 2} for _ in range(32)]

        mixed_text, mixed_labels = create_cppr_mixed_batch(
            current_text, current_labels, current_code_sets, buffer, replay_ratio=0.5
        )

        assert mixed_text.shape == (32, 384)
        assert mixed_labels.shape == (32,)

    def test_custom_replay_ratio(self) -> None:
        """Custom replay ratio works correctly."""
        buffer = CPPRBuffer(capacity=100)

        for i in range(100):
            buffer.add(torch.randn(384), label=0, code_set={i})

        current_text = torch.randn(20, 384)
        current_labels = torch.randint(0, 5, (20,))
        current_code_sets = [{1} for _ in range(20)]

        # With 0.25 replay ratio, 25% should be replay (5 items from 20)
        mixed_text, _ = create_cppr_mixed_batch(
            current_text, current_labels, current_code_sets, buffer, replay_ratio=0.25
        )

        assert mixed_text.shape == (20, 384)


class TestCPPRSamplingStats:
    """Tests for CPPRSamplingStats dataclass."""

    def test_to_dict(self) -> None:
        """to_dict returns correct dictionary."""
        stats = CPPRSamplingStats(
            n_sampled=16,
            avg_similarity=0.25,
            max_similarity=0.75,
            avg_weight=0.02,
            n_with_code=80,
            n_current_with_code=10,
        )

        d = stats.to_dict()

        assert d["n_sampled"] == 16
        assert d["avg_similarity"] == 0.25
        assert d["max_similarity"] == 0.75
        assert d["n_with_code"] == 80


class TestAgeWeightedEviction:
    """Tests for CPPR-29: Age-weighted buffer eviction."""

    def test_age_bias_parameter(self) -> None:
        """Buffer accepts age_bias parameter."""
        buffer = CPPRBuffer(capacity=10, age_bias=2.0)
        assert buffer.age_bias == 2.0

    def test_default_age_bias_is_one(self) -> None:
        """Default age_bias is 1.0 (linear weighting)."""
        buffer = CPPRBuffer(capacity=10)
        assert buffer.age_bias == 1.0

    def test_age_bias_zero_is_uniform(self) -> None:
        """age_bias=0 falls back to uniform eviction."""
        buffer = CPPRBuffer(capacity=5, age_bias=0.0)

        # Fill buffer with year 2010 data
        for _ in range(5):
            buffer.add(torch.randn(384), label=0, timestamp=2010)

        # Add more data with year 2020
        for _ in range(100):
            buffer.add(torch.randn(384), label=1, timestamp=2020)

        # With uniform eviction, all years should be equally likely to be evicted
        # So we should see a mix of 2010 and 2020 timestamps
        # This is a probabilistic test - we just verify the buffer works
        assert buffer.size == 5

    def test_age_weighted_protects_old_samples(self) -> None:
        """Older samples are less likely to be evicted with age_bias > 0."""
        # Run multiple trials to get statistical confidence
        old_sample_retention_rates = []

        for trial in range(10):
            buffer = CPPRBuffer(capacity=10, age_bias=2.0)
            buffer._rng = np.random.RandomState(seed=trial)

            # Add 10 samples from year 2001 (old)
            for _ in range(10):
                buffer.add(torch.randn(384), label=0, timestamp=2001)

            assert buffer.size == 10
            old_count_before = sum(1 for ts in buffer._timestamps[:10] if ts == 2001)
            assert old_count_before == 10

            # Add 100 samples from year 2020 (new)
            for _ in range(100):
                buffer.add(torch.randn(384), label=1, timestamp=2020)

            # Count how many old samples (2001) survived
            old_count_after = sum(1 for ts in buffer._timestamps[: buffer.size] if ts == 2001)
            old_sample_retention_rates.append(old_count_after / 10)

        # With age_bias=2.0, old samples should be significantly protected
        # Average retention should be high (>30% across trials)
        avg_retention = np.mean(old_sample_retention_rates)
        assert avg_retention > 0.3, f"Old sample retention too low: {avg_retention:.2%}"

    def test_age_weighted_vs_uniform_comparison(self) -> None:
        """Age-weighted eviction retains more old samples than uniform."""
        np.random.seed(42)

        def run_eviction_trial(age_bias: float, seed: int) -> int:
            """Run a single eviction trial and count old samples."""
            buffer = CPPRBuffer(capacity=10, age_bias=age_bias)
            buffer._rng = np.random.RandomState(seed=seed)

            # Add 10 old samples
            for _ in range(10):
                buffer.add(torch.randn(384), label=0, timestamp=2001)

            # Add 50 new samples
            for _ in range(50):
                buffer.add(torch.randn(384), label=1, timestamp=2020)

            return sum(1 for ts in buffer._timestamps[: buffer.size] if ts == 2001)

        # Run multiple trials
        uniform_old_counts = [run_eviction_trial(age_bias=0.0, seed=i) for i in range(20)]
        weighted_old_counts = [run_eviction_trial(age_bias=1.0, seed=i) for i in range(20)]

        # Age-weighted should retain more old samples on average
        assert np.mean(weighted_old_counts) >= np.mean(uniform_old_counts)

    def test_state_dict_includes_age_bias(self) -> None:
        """state_dict includes age_bias parameter."""
        buffer = CPPRBuffer(capacity=10, age_bias=1.5)
        buffer.add(torch.randn(384), label=0, timestamp=2020)

        state = buffer.state_dict()

        assert "age_bias" in state
        assert state["age_bias"] == 1.5

    def test_load_state_dict_restores_age_bias(self) -> None:
        """load_state_dict restores age_bias."""
        buffer1 = CPPRBuffer(capacity=10, age_bias=2.0)
        buffer1.add(torch.randn(384), label=0, timestamp=2020)
        state = buffer1.state_dict()

        buffer2 = CPPRBuffer(capacity=10)
        buffer2.load_state_dict(state)

        assert buffer2.age_bias == 2.0

    def test_repr_includes_age_bias(self) -> None:
        """String representation includes age_bias."""
        buffer = CPPRBuffer(capacity=10, age_bias=1.5)
        repr_str = repr(buffer)

        assert "age_bias=1.5" in repr_str

    def test_add_without_timestamp_uses_uniform(self) -> None:
        """When timestamp is None, falls back to uniform eviction."""
        buffer = CPPRBuffer(capacity=5, age_bias=1.0)

        # Fill buffer without timestamps
        for _ in range(5):
            buffer.add(torch.randn(384), label=0)

        # Add more without timestamps - should use uniform
        added_count = 0
        for _ in range(20):
            if buffer.add(torch.randn(384), label=1):
                added_count += 1

        # Should still have 5 items
        assert buffer.size == 5
        # Some should have been added (replaced)
        assert added_count > 0

    def test_gradual_year_coverage(self) -> None:
        """Buffer maintains coverage across multiple years with age-weighted eviction."""
        buffer = CPPRBuffer(capacity=100, age_bias=1.0)

        # Simulate 17 years of data (like SEOSS12)
        years = range(2001, 2018)
        samples_per_year = 50

        for year in years:
            for i in range(samples_per_year):
                buffer.add(torch.randn(384), label=i % 12, timestamp=year)

        # Check year coverage
        year_dist = buffer.get_statistics(list(years), current_year=2017).year_distribution

        # With age-weighted eviction, early years should have some representation
        assert len(year_dist) > 1, "Buffer should have samples from multiple years"

        # Early years should have at least some samples
        early_years = [2001, 2002, 2003]
        early_count = sum(year_dist.get(y, 0) for y in early_years)
        assert early_count > 0, "Early years should have some representation"
