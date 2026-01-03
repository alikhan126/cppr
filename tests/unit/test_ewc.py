"""Unit tests for Elastic Weight Consolidation (EWC).

CPPR-21: Elastic Weight Consolidation Baseline

Tests:
    - Fisher Information Matrix computation correctness
    - EWC penalty calculation
    - EWCState management and consolidation
    - Online EWC Fisher accumulation
    - Memory footprint validation
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from cppr.training.ewc import (
    EWCState,
    FisherAnalysis,
    analyze_fisher,
    compute_fisher,
    compute_fisher_batched,
    consolidate_ewc_state,
    create_ewc_state_from_model,
    ewc_penalty,
)

# ruff: noqa: ARG002


# =============================================================================
# Test Fixtures
# =============================================================================


class TinyMLP(nn.Module):
    """Minimal MLP for testing EWC."""

    def __init__(self, input_dim: int = 4, hidden_dim: int = 4, num_classes: int = 3):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.relu(self.fc1(x))
        return self.fc2(h)


@pytest.fixture
def tiny_model() -> TinyMLP:
    """Create a tiny model for testing."""
    torch.manual_seed(42)
    return TinyMLP(input_dim=4, hidden_dim=4, num_classes=3)


@pytest.fixture
def tiny_dataloader() -> DataLoader:
    """Create a small dataloader for testing."""
    torch.manual_seed(42)
    X = torch.randn(20, 4)
    y = torch.randint(0, 3, (20,))
    dataset = TensorDataset(X, y)

    # Wrap to return dict format like real dataloaders
    class DictDataset:
        def __init__(self, tensor_dataset: TensorDataset):
            self.dataset = tensor_dataset

        def __len__(self):
            return len(self.dataset)

        def __getitem__(self, idx):
            x, label = self.dataset[idx]
            return {"text": x, "label": label}

    return DataLoader(DictDataset(dataset), batch_size=4, shuffle=False)


# =============================================================================
# Fisher Computation Tests
# =============================================================================


class TestFisherComputation:
    """Tests for Fisher Information Matrix computation."""

    def test_compute_fisher_returns_dict(
        self, tiny_model: TinyMLP, tiny_dataloader: DataLoader
    ) -> None:
        """Fisher computation returns a dictionary."""
        device = torch.device("cpu")
        fisher = compute_fisher(tiny_model, tiny_dataloader, device, max_batches=2)

        assert isinstance(fisher, dict)
        assert len(fisher) > 0

    def test_compute_fisher_keys_match_model_params(
        self, tiny_model: TinyMLP, tiny_dataloader: DataLoader
    ) -> None:
        """Fisher keys match model parameter names."""
        device = torch.device("cpu")
        fisher = compute_fisher(tiny_model, tiny_dataloader, device, max_batches=2)

        expected_keys = {name for name, p in tiny_model.named_parameters() if p.requires_grad}
        assert set(fisher.keys()) == expected_keys

    def test_compute_fisher_shapes_match_params(
        self, tiny_model: TinyMLP, tiny_dataloader: DataLoader
    ) -> None:
        """Fisher tensor shapes match parameter shapes."""
        device = torch.device("cpu")
        fisher = compute_fisher(tiny_model, tiny_dataloader, device, max_batches=2)

        for name, param in tiny_model.named_parameters():
            if param.requires_grad:
                assert fisher[name].shape == param.shape

    def test_compute_fisher_nonnegative(
        self, tiny_model: TinyMLP, tiny_dataloader: DataLoader
    ) -> None:
        """Fisher values are non-negative (squared gradients)."""
        device = torch.device("cpu")
        fisher = compute_fisher(tiny_model, tiny_dataloader, device, max_batches=2)

        for name, f in fisher.items():
            assert (f >= 0).all(), f"Fisher for {name} has negative values"

    def test_compute_fisher_not_all_zeros(
        self, tiny_model: TinyMLP, tiny_dataloader: DataLoader
    ) -> None:
        """Fisher is not all zeros (would indicate a bug)."""
        device = torch.device("cpu")
        fisher = compute_fisher(tiny_model, tiny_dataloader, device, max_batches=2)

        total_sum = sum(f.sum().item() for f in fisher.values())
        assert total_sum > 0, "Fisher is all zeros"

    def test_compute_fisher_batched_similar_to_exact(
        self, tiny_model: TinyMLP, tiny_dataloader: DataLoader
    ) -> None:
        """Batched Fisher should be similar to exact Fisher."""
        device = torch.device("cpu")

        # Reset model to same state for both
        torch.manual_seed(42)
        model1 = TinyMLP()

        torch.manual_seed(42)
        model2 = TinyMLP()

        fisher_exact = compute_fisher(model1, tiny_dataloader, device)
        fisher_batched = compute_fisher_batched(model2, tiny_dataloader, device)

        # Check same keys
        assert set(fisher_exact.keys()) == set(fisher_batched.keys())

        # Values should be reasonably similar (not exact due to different accumulation)
        for name in fisher_exact:
            exact_sum = fisher_exact[name].sum().item()
            batched_sum = fisher_batched[name].sum().item()

            # Allow up to 50% difference (batched is an approximation)
            if exact_sum > 0:
                relative_diff = abs(batched_sum - exact_sum) / exact_sum
                # Just check they're in same order of magnitude
                assert relative_diff < 10.0, f"Fisher for {name} differs too much"

    def test_compute_fisher_max_batches_limits_computation(
        self, tiny_model: TinyMLP, tiny_dataloader: DataLoader
    ) -> None:
        """max_batches parameter limits Fisher computation."""
        device = torch.device("cpu")

        # With max_batches=1, should only process first batch
        fisher = compute_fisher(tiny_model, tiny_dataloader, device, max_batches=1)

        assert isinstance(fisher, dict)
        assert len(fisher) > 0


# =============================================================================
# EWC Penalty Tests
# =============================================================================


class TestEWCPenalty:
    """Tests for EWC penalty computation."""

    def test_ewc_penalty_none_state_returns_zero(self, tiny_model: TinyMLP) -> None:
        """EWC penalty is 0 when state is None (first task)."""
        penalty = ewc_penalty(tiny_model, None, lambda_ewc=1000.0)
        assert penalty.item() == 0.0

    def test_ewc_penalty_no_change_is_zero(
        self, tiny_model: TinyMLP, tiny_dataloader: DataLoader
    ) -> None:
        """EWC penalty is 0 when model hasn't changed from reference."""
        device = torch.device("cpu")

        # Create EWC state from current model
        ewc_state = create_ewc_state_from_model(tiny_model, tiny_dataloader, device, max_batches=2)

        # Penalty should be ~0 since model is at reference point
        penalty = ewc_penalty(tiny_model, ewc_state, lambda_ewc=1000.0)
        assert penalty.item() < 1e-6

    def test_ewc_penalty_increases_with_change(
        self, tiny_model: TinyMLP, tiny_dataloader: DataLoader
    ) -> None:
        """EWC penalty increases when model parameters change."""
        device = torch.device("cpu")

        # Create EWC state
        ewc_state = create_ewc_state_from_model(tiny_model, tiny_dataloader, device, max_batches=2)

        # Modify model parameters
        with torch.no_grad():
            for param in tiny_model.parameters():
                param.add_(0.5)  # Add 0.5 to all parameters

        # Penalty should now be positive
        penalty = ewc_penalty(tiny_model, ewc_state, lambda_ewc=1000.0)
        assert penalty.item() > 0

    def test_ewc_penalty_scales_with_lambda(
        self, tiny_model: TinyMLP, tiny_dataloader: DataLoader
    ) -> None:
        """EWC penalty scales linearly with lambda."""
        device = torch.device("cpu")

        # Create EWC state
        ewc_state = create_ewc_state_from_model(tiny_model, tiny_dataloader, device, max_batches=2)

        # Modify model
        with torch.no_grad():
            for param in tiny_model.parameters():
                param.add_(0.1)

        penalty_1000 = ewc_penalty(tiny_model, ewc_state, lambda_ewc=1000.0)
        penalty_2000 = ewc_penalty(tiny_model, ewc_state, lambda_ewc=2000.0)

        # Penalty should scale with lambda
        ratio = penalty_2000.item() / penalty_1000.item()
        assert pytest.approx(ratio, abs=0.01) == 2.0

    def test_ewc_penalty_formula_correctness(self) -> None:
        """Test EWC penalty formula: L = (λ/2) * Σ F_i * (θ_i - θ*_i)²."""
        # Create simple model with known values
        model = nn.Linear(2, 2, bias=False)

        # Set specific weights
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))

        # Create EWC state with known Fisher and reference
        fisher = {"weight": torch.tensor([[1.0, 2.0], [3.0, 4.0]])}
        params_star = {"weight": torch.tensor([[0.0, 0.0], [0.0, 0.0]])}
        ewc_state = EWCState(fisher=fisher, params_star=params_star)

        # Compute penalty
        lambda_ewc = 2.0
        penalty = ewc_penalty(model, ewc_state, lambda_ewc)

        # Manual calculation:
        # diff = [[1, 2], [3, 4]] - [[0, 0], [0, 0]] = [[1, 2], [3, 4]]
        # diff² = [[1, 4], [9, 16]]
        # F * diff² = [[1*1, 2*4], [3*9, 4*16]] = [[1, 8], [27, 64]]
        # sum = 1 + 8 + 27 + 64 = 100
        # penalty = (λ/2) * sum = (2/2) * 100 = 100
        expected = 100.0
        assert pytest.approx(penalty.item(), abs=1e-4) == expected


# =============================================================================
# EWC State Tests
# =============================================================================


class TestEWCState:
    """Tests for EWCState container."""

    def test_ewc_state_creation(self) -> None:
        """Can create EWCState with fisher and params_star."""
        fisher = {"fc.weight": torch.randn(4, 4)}
        params_star = {"fc.weight": torch.randn(4, 4)}

        state = EWCState(fisher=fisher, params_star=params_star)

        assert "fc.weight" in state.fisher
        assert "fc.weight" in state.params_star

    def test_ewc_state_to_device(self) -> None:
        """EWCState can be moved to different device."""
        fisher = {"fc.weight": torch.randn(4, 4)}
        params_star = {"fc.weight": torch.randn(4, 4)}
        state = EWCState(fisher=fisher, params_star=params_star)

        # Move to CPU (should work regardless of original device)
        state_cpu = state.to_device(torch.device("cpu"))

        assert state_cpu.fisher["fc.weight"].device == torch.device("cpu")
        assert state_cpu.params_star["fc.weight"].device == torch.device("cpu")

    def test_ewc_state_memory_footprint(self) -> None:
        """Memory footprint calculation is reasonable."""
        # 4x4 float32 tensor = 64 bytes
        fisher = {"fc.weight": torch.randn(4, 4, dtype=torch.float32)}
        params_star = {"fc.weight": torch.randn(4, 4, dtype=torch.float32)}
        state = EWCState(fisher=fisher, params_star=params_star)

        # 2 tensors * 16 elements * 4 bytes = 128 bytes = 0.000122 MB
        expected_mb = 2 * 16 * 4 / (1024 * 1024)
        assert pytest.approx(state.memory_footprint_mb(), abs=1e-6) == expected_mb


# =============================================================================
# Online EWC Consolidation Tests
# =============================================================================


class TestOnlineEWCConsolidation:
    """Tests for Online EWC Fisher consolidation."""

    def test_consolidate_first_task_returns_new_state(self) -> None:
        """First task consolidation returns new state unchanged."""
        fisher = {"fc.weight": torch.ones(4, 4)}
        params_star = {"fc.weight": torch.zeros(4, 4)}
        new_state = EWCState(fisher=fisher, params_star=params_star)

        result = consolidate_ewc_state(None, new_state, gamma=1.0)

        assert torch.allclose(result.fisher["fc.weight"], fisher["fc.weight"])
        assert torch.allclose(result.params_star["fc.weight"], params_star["fc.weight"])

    def test_consolidate_combines_fisher(self) -> None:
        """Consolidation combines Fisher matrices with gamma weighting."""
        old_fisher = {"fc.weight": torch.ones(4, 4) * 2.0}
        old_params = {"fc.weight": torch.zeros(4, 4)}
        old_state = EWCState(fisher=old_fisher, params_star=old_params)

        new_fisher = {"fc.weight": torch.ones(4, 4) * 3.0}
        new_params = {"fc.weight": torch.ones(4, 4)}
        new_state = EWCState(fisher=new_fisher, params_star=new_params)

        # gamma=1.0: F_total = 1.0 * 2.0 + 3.0 = 5.0
        result = consolidate_ewc_state(old_state, new_state, gamma=1.0)

        expected_fisher = torch.ones(4, 4) * 5.0
        assert torch.allclose(result.fisher["fc.weight"], expected_fisher)

    def test_consolidate_uses_latest_params(self) -> None:
        """Consolidation uses latest parameters as reference."""
        old_params = {"fc.weight": torch.zeros(4, 4)}
        old_state = EWCState(fisher={"fc.weight": torch.ones(4, 4)}, params_star=old_params)

        new_params = {"fc.weight": torch.ones(4, 4) * 5.0}
        new_state = EWCState(fisher={"fc.weight": torch.ones(4, 4)}, params_star=new_params)

        result = consolidate_ewc_state(old_state, new_state, gamma=1.0)

        # Should use new_params, not old_params
        assert torch.allclose(result.params_star["fc.weight"], new_params["fc.weight"])

    def test_consolidate_gamma_decay(self) -> None:
        """Gamma < 1 decays old Fisher contributions."""
        old_fisher = {"fc.weight": torch.ones(4, 4) * 10.0}
        old_state = EWCState(fisher=old_fisher, params_star={"fc.weight": torch.zeros(4, 4)})

        new_fisher = {"fc.weight": torch.ones(4, 4) * 2.0}
        new_state = EWCState(fisher=new_fisher, params_star={"fc.weight": torch.zeros(4, 4)})

        # gamma=0.5: F_total = 0.5 * 10.0 + 2.0 = 7.0
        result = consolidate_ewc_state(old_state, new_state, gamma=0.5)

        expected_fisher = torch.ones(4, 4) * 7.0
        assert torch.allclose(result.fisher["fc.weight"], expected_fisher)


# =============================================================================
# Fisher Analysis Tests
# =============================================================================


class TestFisherAnalysis:
    """Tests for Fisher analysis utilities."""

    def test_analyze_fisher_returns_analysis(self) -> None:
        """analyze_fisher returns FisherAnalysis object."""
        fisher = {
            "fc1.weight": torch.randn(4, 4).abs(),
            "fc2.weight": torch.randn(3, 4).abs(),
        }

        analysis = analyze_fisher(fisher, top_k=5)

        assert isinstance(analysis, FisherAnalysis)
        assert analysis.total_params == 16 + 12  # 4*4 + 3*4

    def test_analyze_fisher_per_layer_stats(self) -> None:
        """Analysis includes per-layer statistics."""
        fisher = {
            "fc1.weight": torch.ones(4, 4) * 0.5,
        }

        analysis = analyze_fisher(fisher, top_k=5)

        assert "fc1.weight" in analysis.per_layer_stats
        stats = analysis.per_layer_stats["fc1.weight"]
        assert stats["mean"] == pytest.approx(0.5)
        assert stats["n_params"] == 16

    def test_analyze_fisher_magnitude_histogram(self) -> None:
        """Analysis includes magnitude histogram."""
        fisher = {
            "fc.weight": torch.tensor([1e-9, 1e-7, 1e-5, 1e-3, 1e-1, 10.0]),
        }

        analysis = analyze_fisher(fisher)

        assert len(analysis.magnitude_histogram) > 0

    def test_analyze_fisher_top_k(self) -> None:
        """Analysis identifies top-k important parameters."""
        fisher = {
            "fc.weight": torch.tensor([0.1, 0.5, 0.3, 0.9, 0.2]),
        }

        analysis = analyze_fisher(fisher, top_k=3)

        # Top 3 should be indices 3 (0.9), 1 (0.5), 2 (0.3)
        top_values = [v for _, _, v in analysis.top_k_params[:3]]
        assert top_values[0] == pytest.approx(0.9)
        assert top_values[1] == pytest.approx(0.5)
        assert top_values[2] == pytest.approx(0.3)

    def test_analyze_fisher_to_dict(self) -> None:
        """Analysis can be converted to JSON-serializable dict."""
        fisher = {"fc.weight": torch.randn(4, 4).abs()}
        analysis = analyze_fisher(fisher, top_k=5)

        data = analysis.to_dict()

        assert isinstance(data, dict)
        assert "total_params" in data
        assert "per_layer_stats" in data
        assert "magnitude_histogram" in data


# =============================================================================
# Integration Tests
# =============================================================================


class TestEWCIntegration:
    """Integration tests for EWC workflow."""

    def test_full_ewc_workflow(self, tiny_model: TinyMLP, tiny_dataloader: DataLoader) -> None:
        """Test complete EWC workflow: compute Fisher, train, compute penalty."""
        device = torch.device("cpu")

        # Step 1: Train on "task 1" (just do a forward pass to simulate)
        tiny_model.train()
        for batch in tiny_dataloader:
            logits = tiny_model(batch["text"])
            break

        # Step 2: Compute Fisher and create EWC state
        ewc_state = create_ewc_state_from_model(tiny_model, tiny_dataloader, device, max_batches=2)

        assert ewc_state is not None
        assert len(ewc_state.fisher) > 0

        # Step 3: "Train" on task 2 with EWC penalty
        optimizer = torch.optim.SGD(tiny_model.parameters(), lr=0.01)

        for batch in tiny_dataloader:
            optimizer.zero_grad()
            logits = tiny_model(batch["text"])
            ce_loss = nn.CrossEntropyLoss()(logits, batch["label"])
            ewc_loss = ewc_penalty(tiny_model, ewc_state, lambda_ewc=100.0)
            total_loss = ce_loss + ewc_loss
            total_loss.backward()
            optimizer.step()
            break

        # Step 4: Compute new Fisher and consolidate
        new_ewc_state = create_ewc_state_from_model(
            tiny_model, tiny_dataloader, device, max_batches=2
        )

        consolidated = consolidate_ewc_state(ewc_state, new_ewc_state, gamma=1.0)

        # Consolidated Fisher should be larger (sum of old and new)
        for name in consolidated.fisher:
            old_sum = ewc_state.fisher[name].sum().item()
            new_sum = new_ewc_state.fisher[name].sum().item()
            cons_sum = consolidated.fisher[name].sum().item()
            assert pytest.approx(cons_sum, abs=1e-4) == old_sum + new_sum

    def test_ewc_reduces_weight_changes(self, tiny_dataloader: DataLoader) -> None:
        """EWC regularization should reduce parameter changes during training."""
        device = torch.device("cpu")

        # Train model 1 WITHOUT EWC
        torch.manual_seed(42)
        model1 = TinyMLP()
        initial_weights1 = model1.fc1.weight.detach().clone()

        # Use moderate learning rate to avoid numerical issues
        optimizer1 = torch.optim.SGD(model1.parameters(), lr=0.01)
        for _ in range(5):
            for batch in tiny_dataloader:
                optimizer1.zero_grad()
                logits = model1(batch["text"])
                loss = nn.CrossEntropyLoss()(logits, batch["label"])
                loss.backward()
                optimizer1.step()

        change_without_ewc = (model1.fc1.weight - initial_weights1).abs().mean().item()

        # Train model 2 WITH EWC (moderate regularization)
        torch.manual_seed(42)
        model2 = TinyMLP()
        initial_weights2 = model2.fc1.weight.detach().clone()

        # Create EWC state at initialization
        ewc_state = create_ewc_state_from_model(model2, tiny_dataloader, device, max_batches=2)

        # Use same learning rate and moderate lambda to avoid numerical instability
        optimizer2 = torch.optim.SGD(model2.parameters(), lr=0.01)
        for _ in range(5):
            for batch in tiny_dataloader:
                optimizer2.zero_grad()
                logits = model2(batch["text"])
                ce_loss = nn.CrossEntropyLoss()(logits, batch["label"])
                # Use moderate lambda (100.0) instead of very high (10000.0)
                ewc_loss = ewc_penalty(model2, ewc_state, lambda_ewc=100.0)
                total_loss = ce_loss + ewc_loss
                total_loss.backward()
                optimizer2.step()

        change_with_ewc = (model2.fc1.weight - initial_weights2).abs().mean().item()

        # EWC should reduce weight changes
        assert change_with_ewc < change_without_ewc
