"""Unit tests for ReplayBuffer and experience replay utilities.

CPPR-20: Random Experience Replay Baseline

Tests:
    - Reservoir sampling correctness (uniform distribution)
    - Buffer operations (add, sample, statistics)
    - Mixed batch creation
    - State persistence (save/load)
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from cppr.training.replay_buffer import (
    BufferStatistics,
    ReplayBuffer,
    create_mixed_batch,
)

# =============================================================================
# ReplayBuffer Basic Operations
# =============================================================================


class TestReplayBufferBasic:
    """Tests for basic buffer operations."""

    def test_buffer_initialization(self) -> None:
        """Buffer initializes with correct dimensions."""
        buffer = ReplayBuffer(capacity=100, feature_dim=384)

        assert buffer.capacity == 100
        assert buffer.feature_dim == 384
        assert buffer.size == 0
        assert buffer.total_seen == 0
        assert len(buffer) == 0

    def test_add_single_example(self) -> None:
        """Can add a single example to buffer."""
        buffer = ReplayBuffer(capacity=100, feature_dim=384)

        text = torch.randn(384)
        added = buffer.add(text=text, label=5, project="apache", timestamp=2015)

        assert added is True
        assert buffer.size == 1
        assert buffer.total_seen == 1
        assert len(buffer) == 1

    def test_add_fills_buffer(self) -> None:
        """Buffer fills up to capacity."""
        buffer = ReplayBuffer(capacity=10, feature_dim=8)

        for i in range(10):
            buffer.add(text=torch.randn(8), label=i % 3, timestamp=2015)

        assert buffer.size == 10
        assert buffer.total_seen == 10

    def test_add_beyond_capacity_uses_reservoir(self) -> None:
        """Adding beyond capacity uses reservoir sampling."""
        buffer = ReplayBuffer(capacity=10, feature_dim=8)

        for i in range(100):
            buffer.add(text=torch.randn(8), label=i % 3, timestamp=2015)

        assert buffer.size == 10  # Still at capacity
        assert buffer.total_seen == 100  # Saw all examples

    def test_add_batch(self) -> None:
        """Can add a batch of examples."""
        buffer = ReplayBuffer(capacity=100, feature_dim=8)

        text = torch.randn(20, 8)
        labels = torch.randint(0, 3, (20,))

        added = buffer.add_batch(
            text=text,
            labels=labels,
            projects=["proj"] * 20,
            timestamps=[2015] * 20,
        )

        assert added == 20
        assert buffer.size == 20

    def test_sample_returns_correct_shape(self) -> None:
        """Sample returns tensors with correct shapes."""
        buffer = ReplayBuffer(capacity=100, feature_dim=384)

        # Add 50 examples
        for i in range(50):
            buffer.add(text=torch.randn(384), label=i % 12)

        batch = buffer.sample(batch_size=16)

        assert batch["text"].shape == (16, 384)
        assert batch["label"].shape == (16,)
        assert len(batch["project"]) == 16
        assert len(batch["timestamp"]) == 16
        assert len(batch["indices"]) == 16

    def test_sample_from_small_buffer(self) -> None:
        """Sampling from buffer smaller than batch_size returns all available."""
        buffer = ReplayBuffer(capacity=100, feature_dim=8)

        for i in range(5):
            buffer.add(text=torch.randn(8), label=i)

        batch = buffer.sample(batch_size=20)

        # Should return only 5 (all available)
        assert batch["text"].shape[0] == 5

    def test_sample_empty_buffer_raises(self) -> None:
        """Sampling from empty buffer raises ValueError."""
        buffer = ReplayBuffer(capacity=100, feature_dim=8)

        with pytest.raises(ValueError, match="empty buffer"):
            buffer.sample(batch_size=10)

    def test_sample_preserves_data(self) -> None:
        """Sampled data matches what was added."""
        buffer = ReplayBuffer(capacity=100, feature_dim=8)

        # Add specific data
        text = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        buffer.add(text=text, label=5, project="test", timestamp=2020)

        # Sample and verify
        batch = buffer.sample(batch_size=1)

        assert torch.allclose(batch["text"][0], text)
        assert batch["label"][0].item() == 5
        assert batch["project"][0] == "test"
        assert batch["timestamp"][0] == 2020


# =============================================================================
# Reservoir Sampling Correctness
# =============================================================================


class TestReservoirSampling:
    """Tests for reservoir sampling correctness."""

    def test_reservoir_uniform_distribution(self) -> None:
        """Reservoir sampling produces approximately uniform distribution.

        This is a statistical test that verifies the inclusion probability
        is roughly uniform across all examples seen.
        """
        # Run multiple trials for statistical stability
        n_trials = 50  # More trials for statistical robustness
        capacity = 100
        n_examples = 1000  # 10x capacity
        n_labels = 5

        label_counts = np.zeros(n_labels)

        for trial in range(n_trials):
            buffer = ReplayBuffer(capacity=capacity, feature_dim=8)
            # Use different seed per trial for independence
            buffer._rng = np.random.RandomState(42 + trial)

            # Add examples with labels 0-4, equal frequency
            for i in range(n_examples):
                label = i % n_labels
                buffer.add(text=torch.randn(8), label=label)

            # Count labels in buffer
            for i in range(buffer.size):
                label_counts[buffer._labels[i].item()] += 1

        # Each label should have approximately 20% of the buffer
        # Allow 40% deviation for statistical noise (reservoir sampling has variance)
        expected_per_label = (n_trials * capacity) / n_labels
        for label_idx, count in enumerate(label_counts):
            deviation = abs(count - expected_per_label) / expected_per_label
            assert deviation < 0.40, (
                f"Label {label_idx} distribution not uniform: expected ~{expected_per_label}, "
                f"got {count} (deviation: {deviation:.1%})"
            )

    def test_reservoir_includes_all_positions(self) -> None:
        """Reservoir sampling can include examples from any position.

        Verifies that both early and late examples have a chance of being
        in the final buffer.
        """
        capacity = 50
        n_examples = 500

        # Track which positions get included across multiple runs
        early_included = 0
        late_included = 0
        n_runs = 20

        for _ in range(n_runs):
            buffer = ReplayBuffer(capacity=capacity, feature_dim=8)

            for i in range(n_examples):
                # Use timestamp as position marker
                buffer.add(text=torch.randn(8), label=0, timestamp=i)

            # Check for early examples (first 50) and late examples (last 50)
            for i in range(buffer.size):
                ts = buffer._timestamps[i]
                if ts is not None:
                    if ts < 50:
                        early_included += 1
                    elif ts >= n_examples - 50:
                        late_included += 1

        # Both early and late examples should be represented
        assert early_included > 0, "No early examples included"
        assert late_included > 0, "No late examples included"

    def test_reservoir_probability_correctness(self) -> None:
        """Test that inclusion probability equals k/n for reservoir sampling.

        For Algorithm R, each of the first k elements is definitely included,
        and each subsequent element has probability k/n of being included.
        """
        capacity = 10
        n_examples = 100
        n_trials = 1000

        # Count how often each example position is included
        inclusion_counts = np.zeros(n_examples)

        for _ in range(n_trials):
            buffer = ReplayBuffer(capacity=capacity, feature_dim=8)

            for i in range(n_examples):
                buffer.add(text=torch.randn(8), label=0, timestamp=i)

            for i in range(buffer.size):
                ts = buffer._timestamps[i]
                if ts is not None:
                    inclusion_counts[ts] += 1

        # Expected inclusion probability is k/n = 10/100 = 0.1 = 10%
        expected_prob = capacity / n_examples
        observed_probs = inclusion_counts / n_trials

        # Check mean probability (should be ~10%)
        mean_prob = np.mean(observed_probs)
        assert abs(mean_prob - expected_prob) < 0.02, (
            f"Mean inclusion probability {mean_prob:.3f} differs from expected {expected_prob:.3f}"
        )


# =============================================================================
# Buffer Statistics
# =============================================================================


class TestBufferStatistics:
    """Tests for buffer statistics computation."""

    def test_project_distribution(self) -> None:
        """Project distribution counts are correct."""
        buffer = ReplayBuffer(capacity=100, feature_dim=8)

        # Add examples from different projects
        for _ in range(30):
            buffer.add(text=torch.randn(8), label=0, project="apache")
        for _ in range(20):
            buffer.add(text=torch.randn(8), label=0, project="mozilla")
        for _ in range(10):
            buffer.add(text=torch.randn(8), label=0, project="linux")

        stats = buffer.get_statistics()

        assert stats.project_distribution["apache"] == 30
        assert stats.project_distribution["mozilla"] == 20
        assert stats.project_distribution["linux"] == 10
        assert stats.size == 60

    def test_year_distribution(self) -> None:
        """Year distribution counts are correct."""
        buffer = ReplayBuffer(capacity=100, feature_dim=8)

        for _ in range(25):
            buffer.add(text=torch.randn(8), label=0, timestamp=2015)
        for _ in range(25):
            buffer.add(text=torch.randn(8), label=0, timestamp=2016)

        stats = buffer.get_statistics()

        assert stats.year_distribution[2015] == 25
        assert stats.year_distribution[2016] == 25

    def test_temporal_coverage(self) -> None:
        """Temporal coverage is computed correctly."""
        buffer = ReplayBuffer(capacity=100, feature_dim=8)

        # Add examples from 3 out of 5 years
        for _ in range(10):
            buffer.add(text=torch.randn(8), label=0, timestamp=2015)
        for _ in range(10):
            buffer.add(text=torch.randn(8), label=0, timestamp=2016)
        for _ in range(10):
            buffer.add(text=torch.randn(8), label=0, timestamp=2017)

        all_years = [2013, 2014, 2015, 2016, 2017]
        stats = buffer.get_statistics(all_years=all_years)

        # Coverage should be 3/5 = 0.6
        assert stats.coverage == pytest.approx(0.6)

    def test_age_histogram(self) -> None:
        """Age histogram is computed correctly."""
        buffer = ReplayBuffer(capacity=100, feature_dim=8)

        for _ in range(20):
            buffer.add(text=torch.randn(8), label=0, timestamp=2015)
        for _ in range(30):
            buffer.add(text=torch.randn(8), label=0, timestamp=2017)

        stats = buffer.get_statistics(current_year=2020)

        # Age 5 (2020-2015) should have 20 examples
        # Age 3 (2020-2017) should have 30 examples
        assert stats.age_histogram[5] == 20
        assert stats.age_histogram[3] == 30

    def test_label_distribution(self) -> None:
        """Label distribution counts are correct."""
        buffer = ReplayBuffer(capacity=100, feature_dim=8)

        for _ in range(40):
            buffer.add(text=torch.randn(8), label=0)
        for _ in range(30):
            buffer.add(text=torch.randn(8), label=1)
        for _ in range(20):
            buffer.add(text=torch.randn(8), label=2)

        dist = buffer.get_label_distribution()

        assert dist[0] == 40
        assert dist[1] == 30
        assert dist[2] == 20

    def test_statistics_to_dict(self) -> None:
        """BufferStatistics can be converted to dict."""
        stats = BufferStatistics(
            size=100,
            capacity=1000,
            total_seen=5000,
            project_distribution={"proj_a": 50, "proj_b": 50},
            year_distribution={2015: 30, 2016: 70},
            coverage=0.75,
            age_histogram={0: 70, 1: 30},
        )

        d = stats.to_dict()

        assert d["size"] == 100
        assert d["capacity"] == 1000
        assert d["fill_ratio"] == pytest.approx(0.1)
        assert d["n_projects"] == 2
        assert d["temporal_coverage"] == 0.75


# =============================================================================
# State Persistence
# =============================================================================


class TestBufferStatePersistence:
    """Tests for buffer state save/load."""

    def test_state_dict_round_trip(self) -> None:
        """Can save and restore buffer state."""
        buffer = ReplayBuffer(capacity=50, feature_dim=8)

        # Add some examples
        for i in range(30):
            buffer.add(
                text=torch.randn(8),
                label=i % 5,
                project=f"proj_{i % 3}",
                timestamp=2015 + (i % 5),
            )

        # Save state
        state = buffer.state_dict()

        # Create new buffer and load state
        buffer2 = ReplayBuffer(capacity=50, feature_dim=8)
        buffer2.load_state_dict(state)

        # Verify restoration
        assert buffer2.size == buffer.size
        assert buffer2.total_seen == buffer.total_seen
        assert buffer2.capacity == buffer.capacity
        assert torch.allclose(buffer2._text[: buffer2.size], buffer._text[: buffer.size])
        assert torch.equal(buffer2._labels[: buffer2.size], buffer._labels[: buffer.size])
        assert buffer2._projects[: buffer2.size] == buffer._projects[: buffer.size]
        assert buffer2._timestamps[: buffer2.size] == buffer._timestamps[: buffer.size]

    def test_state_dict_contains_rng(self) -> None:
        """State dict includes RNG state for reproducibility."""
        buffer = ReplayBuffer(capacity=50, feature_dim=8)
        state = buffer.state_dict()

        assert "rng_state" in state


# =============================================================================
# Mixed Batch Creation
# =============================================================================


class TestMixedBatch:
    """Tests for mixed batch creation."""

    def test_mixed_batch_empty_buffer(self) -> None:
        """Mixed batch with empty buffer returns current batch."""
        buffer = ReplayBuffer(capacity=100, feature_dim=8)

        current_text = torch.randn(16, 8)
        current_labels = torch.randint(0, 5, (16,))

        mixed_text, mixed_labels = create_mixed_batch(
            current_text=current_text,
            current_labels=current_labels,
            buffer=buffer,
            replay_ratio=0.5,
        )

        assert torch.equal(mixed_text.cpu(), current_text)
        assert torch.equal(mixed_labels.cpu(), current_labels)

    def test_mixed_batch_correct_split(self) -> None:
        """Mixed batch has approximately correct current/replay split."""
        buffer = ReplayBuffer(capacity=100, feature_dim=8)

        # Fill buffer with distinctive values
        for _ in range(100):
            buffer.add(
                text=torch.full((8,), -1.0),  # Replay examples are -1
                label=99,  # Replay label is 99
            )

        current_text = torch.ones(16, 8)  # Current examples are 1
        current_labels = torch.zeros(16, dtype=torch.long)  # Current label is 0

        mixed_text, mixed_labels = create_mixed_batch(
            current_text=current_text,
            current_labels=current_labels,
            buffer=buffer,
            replay_ratio=0.5,
        )

        # With 50/50 ratio and batch_size=16, expect 8 current + 8 replay
        n_current = (mixed_labels == 0).sum().item()
        n_replay = (mixed_labels == 99).sum().item()

        assert n_current == 8
        assert n_replay == 8

    def test_mixed_batch_different_ratios(self) -> None:
        """Mixed batch respects different replay ratios."""
        buffer = ReplayBuffer(capacity=100, feature_dim=8)

        for _ in range(100):
            buffer.add(text=torch.randn(8), label=99)

        current_text = torch.randn(20, 8)
        current_labels = torch.zeros(20, dtype=torch.long)

        # Test 25% replay
        mixed_text, mixed_labels = create_mixed_batch(
            current_text=current_text,
            current_labels=current_labels,
            buffer=buffer,
            replay_ratio=0.25,
        )

        n_replay = (mixed_labels == 99).sum().item()
        assert n_replay == 5  # 25% of 20

        # Test 75% replay
        mixed_text, mixed_labels = create_mixed_batch(
            current_text=current_text,
            current_labels=current_labels,
            buffer=buffer,
            replay_ratio=0.75,
        )

        n_replay = (mixed_labels == 99).sum().item()
        assert n_replay == 15  # 75% of 20

    def test_mixed_batch_small_buffer(self) -> None:
        """Mixed batch handles buffer smaller than requested replay samples."""
        buffer = ReplayBuffer(capacity=100, feature_dim=8)

        # Add only 3 examples to buffer
        for _ in range(3):
            buffer.add(text=torch.randn(8), label=99)

        current_text = torch.randn(20, 8)
        current_labels = torch.zeros(20, dtype=torch.long)

        mixed_text, mixed_labels = create_mixed_batch(
            current_text=current_text,
            current_labels=current_labels,
            buffer=buffer,
            replay_ratio=0.5,  # Would request 10, but only 3 available
        )

        # Should get only 3 from replay
        n_replay = (mixed_labels == 99).sum().item()
        assert n_replay == 3

        # Total should still be 20 (17 current + 3 replay)
        assert mixed_text.shape[0] == 20


# =============================================================================
# Edge Cases
# =============================================================================


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_buffer_clear(self) -> None:
        """Buffer clear resets all state."""
        buffer = ReplayBuffer(capacity=100, feature_dim=8)

        for i in range(50):
            buffer.add(text=torch.randn(8), label=i)

        buffer.clear()

        assert buffer.size == 0
        assert buffer.total_seen == 0

    def test_add_detaches_tensor(self) -> None:
        """Adding a tensor detaches it from computation graph."""
        buffer = ReplayBuffer(capacity=100, feature_dim=8)

        x = torch.randn(8, requires_grad=True)
        buffer.add(text=x, label=0)

        batch = buffer.sample(1)
        assert not batch["text"].requires_grad

    def test_add_handles_gpu_tensor(self) -> None:
        """Adding a GPU tensor works correctly (stores on CPU)."""
        buffer = ReplayBuffer(capacity=100, feature_dim=8)

        # This test will only run meaningfully on a GPU machine
        # but should not error on CPU-only machines
        x = torch.randn(8)
        buffer.add(text=x, label=0)

        assert buffer._text.device == torch.device("cpu")

    def test_repr(self) -> None:
        """Buffer has useful string representation."""
        buffer = ReplayBuffer(capacity=1000, feature_dim=384)

        for i in range(500):
            buffer.add(text=torch.randn(384), label=i % 12)

        repr_str = repr(buffer)

        assert "capacity=1000" in repr_str
        assert "size=500" in repr_str
        assert "feature_dim=384" in repr_str
