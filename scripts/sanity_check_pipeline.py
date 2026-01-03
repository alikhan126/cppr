#!/usr/bin/env python
"""End-to-end sanity check for CPPR feature pipeline.

EPIC-3 Validation: Verify all feature artifacts are accessible and correct
before starting EPIC-4 baseline models (CPPR-18 through CPPR-22).

This script:
1. Loads all feature artifacts (text, code, temporal, metadata)
2. Creates FullMultimodalDataset with all modalities enabled
3. Iterates 1 batch from train/val/test loaders
4. Applies class weights to a dummy forward pass
5. Prints shapes and confirms no NaNs

Usage:
    python scripts/sanity_check_pipeline.py
    python scripts/sanity_check_pipeline.py --feature-dir data/features/seoss12
    python scripts/sanity_check_pipeline.py --quick  # Skip detailed checks
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def print_header(title: str) -> None:
    """Print a section header."""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def print_check(passed: bool, message: str) -> None:
    """Print a check result."""
    icon = "✅" if passed else "❌"
    print(f"{icon} {message}")


def check_file_exists(path: Path, description: str) -> bool:
    """Check if a file exists and print result."""
    exists = path.exists()
    print_check(exists, f"{description}: {path.name}")
    return exists


def main(feature_dir: str, splits_dir: str, quick: bool = False) -> int:
    """Run all sanity checks.

    Args:
        feature_dir: Path to feature directory.
        splits_dir: Path to splits directory.
        quick: If True, skip detailed checks.

    Returns:
        0 if all checks pass, 1 otherwise.
    """
    feature_path = Path(feature_dir)
    splits_path = Path(splits_dir)

    all_passed = True

    # =========================================================================
    # 1. Check Feature Artifacts Exist
    # =========================================================================
    print_header("1. Checking Feature Artifacts")

    required_features = {
        "text_embeddings.npy": "Text embeddings (CPPR-13)",
        "code_signals_bm25.npz": "Code signals (CPPR-14)",
        "temporal_features.npy": "Temporal features (CPPR-15)",
        "issue_type_onehot.npy": "Issue type one-hot (CPPR-15)",
        "priority.npy": "Priority ordinal (CPPR-15)",
        "class_weights.json": "Class weights (CPPR-17)",
    }

    for filename, description in required_features.items():
        if not check_file_exists(feature_path / filename, description):
            all_passed = False

    required_splits = {
        "train_idx.npy": "Train indices",
        "val_idx.npy": "Validation indices",
        "test_idx.npy": "Test indices",
        "labels.npy": "Labels",
    }

    print()
    for filename, description in required_splits.items():
        if not check_file_exists(splits_path / filename, description):
            all_passed = False

    if not all_passed:
        print("\n❌ FAILED: Missing required files. Cannot continue.")
        return 1

    # =========================================================================
    # 2. Load and Validate Feature Shapes
    # =========================================================================
    print_header("2. Loading Feature Arrays")

    # Text embeddings
    text_embeddings = np.load(feature_path / "text_embeddings.npy")
    print_check(True, f"Text embeddings loaded: {text_embeddings.shape}")

    expected_text_shape = (112408, 384)
    if text_embeddings.shape != expected_text_shape:
        print_check(False, f"  Expected shape {expected_text_shape}")
        all_passed = False

    # Check L2 normalization
    norms = np.linalg.norm(text_embeddings, axis=1)
    norm_ok = np.allclose(norms, 1.0, atol=1e-5)
    print_check(norm_ok, f"  L2 normalized: mean_norm={norms.mean():.6f}")
    if not norm_ok:
        all_passed = False

    # Code signals (sparse)
    from scipy import sparse
    code_signals = sparse.load_npz(feature_path / "code_signals_bm25.npz")
    sparsity = 1.0 - (code_signals.nnz / (code_signals.shape[0] * code_signals.shape[1]))
    print_check(True, f"Code signals loaded: {code_signals.shape} sparse, sparsity={sparsity:.4%}")

    expected_code_shape = (112408, 78483)
    if code_signals.shape != expected_code_shape:
        print_check(False, f"  Expected shape {expected_code_shape}")
        all_passed = False

    # Temporal features
    temporal_features = np.load(feature_path / "temporal_features.npy")
    print_check(True, f"Temporal features loaded: {temporal_features.shape}")

    expected_temporal_shape = (112408, 3)
    if temporal_features.shape != expected_temporal_shape:
        print_check(False, f"  Expected shape {expected_temporal_shape}")
        all_passed = False

    # Issue type
    issue_type = np.load(feature_path / "issue_type_onehot.npy")
    print_check(True, f"Issue type one-hot loaded: {issue_type.shape}")

    expected_issue_type_shape = (112408, 27)
    if issue_type.shape != expected_issue_type_shape:
        print_check(False, f"  Expected shape {expected_issue_type_shape}")
        all_passed = False

    # Priority
    priority = np.load(feature_path / "priority.npy")
    print_check(True, f"Priority loaded: {priority.shape}")

    expected_priority_shape = (112408,)
    if priority.shape != expected_priority_shape:
        print_check(False, f"  Expected shape {expected_priority_shape}")
        all_passed = False

    # Labels
    labels = np.load(splits_path / "labels.npy")
    print_check(True, f"Labels loaded: {labels.shape}, unique={np.unique(labels).tolist()}")

    # =========================================================================
    # 3. Check Split Indices
    # =========================================================================
    print_header("3. Validating Split Indices")

    train_idx = np.load(splits_path / "train_idx.npy")
    val_idx = np.load(splits_path / "val_idx.npy")
    test_idx = np.load(splits_path / "test_idx.npy")

    print_check(True, f"Train: {len(train_idx):,} indices")
    print_check(True, f"Val:   {len(val_idx):,} indices")
    print_check(True, f"Test:  {len(test_idx):,} indices")

    total = len(train_idx) + len(val_idx) + len(test_idx)
    coverage_ok = total == 112408
    print_check(coverage_ok, f"Total coverage: {total:,} / 112,408")
    if not coverage_ok:
        all_passed = False

    # Check no overlap
    train_set = set(train_idx)
    val_set = set(val_idx)
    test_set = set(test_idx)

    overlap_train_val = len(train_set & val_set)
    overlap_train_test = len(train_set & test_set)
    overlap_val_test = len(val_set & test_set)

    no_overlap = overlap_train_val == 0 and overlap_train_test == 0 and overlap_val_test == 0
    print_check(no_overlap, f"No overlapping indices between splits")
    if not no_overlap:
        print(f"  Overlaps: train-val={overlap_train_val}, train-test={overlap_train_test}, val-test={overlap_val_test}")
        all_passed = False

    # Check valid range
    all_indices = np.concatenate([train_idx, val_idx, test_idx])
    valid_range = all_indices.min() >= 0 and all_indices.max() < 112408
    print_check(valid_range, f"All indices in valid range [0, 112407]")
    if not valid_range:
        all_passed = False

    # =========================================================================
    # 4. Load Class Weights
    # =========================================================================
    print_header("4. Loading Class Weights")

    with open(feature_path / "class_weights.json") as f:
        weights_data = json.load(f)

    n_weights = len(weights_data["weights"])
    weight_values = list(weights_data["weights"].values())
    min_weight = min(weight_values)
    max_weight = max(weight_values)

    print_check(n_weights == 12, f"Class weights loaded: {n_weights} weights")
    print_check(True, f"  Weight range: [{min_weight:.3f}, {max_weight:.3f}]")
    print_check(True, f"  Strategy: {weights_data['strategy']}")
    print_check(True, f"  Imbalance ratio: {weights_data['imbalance_metrics']['imbalance_ratio']}×")

    if quick:
        print_header("Quick Mode - Skipping DataLoader Checks")
        if all_passed:
            print("\n" + "="*60)
            print("  ✅ ALL QUICK CHECKS PASSED")
            print("="*60)
            return 0
        else:
            print("\n" + "="*60)
            print("  ❌ SOME CHECKS FAILED")
            print("="*60)
            return 1

    # =========================================================================
    # 5. Test Dataset and DataLoaders
    # =========================================================================
    print_header("5. Testing FullMultimodalDataset & DataLoaders")

    try:
        from cppr.features.multimodal import get_multimodal_dataloaders

        train_loader, val_loader, test_loader = get_multimodal_dataloaders(
            feature_dir=feature_dir,
            splits_dir=splits_dir,
            batch_size=32,
            use_text=True,
            use_code=True,
            use_temporal=True,
            use_metadata=True,
        )
        print_check(True, "DataLoaders created successfully")
    except Exception as e:
        print_check(False, f"DataLoader creation failed: {e}")
        all_passed = False
        return 1

    # Test batch iteration
    for name, loader in [("Train", train_loader), ("Val", val_loader), ("Test", test_loader)]:
        try:
            batch = next(iter(loader))

            # Check batch contents (note: batch uses 'label' not 'labels')
            has_labels = "label" in batch or "labels" in batch
            has_text = "text" in batch
            has_code = "code" in batch
            has_temporal = "temporal" in batch
            has_issue_type = "issue_type" in batch
            has_priority = "priority" in batch

            print_check(True, f"{name} loader: batch fetched")

            if has_labels:
                label_key = "label" if "label" in batch else "labels"
                labels_info = batch[label_key].shape if hasattr(batch[label_key], 'shape') else f"({len(batch[label_key])},)"
                print(f"    labels: {labels_info}")
            if has_text:
                print(f"    text: {batch['text'].shape}")
            if has_code:
                # Handle sparse code - it's a list of sparse rows or a sparse matrix
                code_data = batch['code']
                if isinstance(code_data, list):
                    print(f"    code: {len(code_data)} sparse rows")
                elif hasattr(code_data, 'shape'):
                    print(f"    code: {code_data.shape} sparse")
                else:
                    print(f"    code: sparse batch")
            if has_temporal:
                print(f"    temporal: {batch['temporal'].shape}")
            if has_issue_type:
                print(f"    issue_type: {batch['issue_type'].shape}")
            if has_priority:
                print(f"    priority: {batch['priority'].shape}")

        except Exception as e:
            print_check(False, f"{name} loader batch fetch failed: {e}")
            all_passed = False

    # =========================================================================
    # 6. Test Weighted Loss Forward Pass
    # =========================================================================
    print_header("6. Testing Weighted Loss")

    try:
        import torch
        from cppr.utils import load_class_weights, get_weighted_loss

        # Determine device
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

        weights = load_class_weights(str(feature_path / "class_weights.json"))
        print_check(True, f"Weights loaded as tensor: {weights.shape}")

        criterion = get_weighted_loss(weights, device=device)
        print_check(True, f"Weighted CrossEntropyLoss created on {device}")

        # Dummy forward pass
        dummy_logits = torch.randn(32, 12).to(device)
        dummy_labels = torch.randint(0, 12, (32,)).to(device)

        loss = criterion(dummy_logits, dummy_labels)
        loss_valid = not torch.isnan(loss) and not torch.isinf(loss)

        print_check(loss_valid, f"Forward pass: loss={loss.item():.4f} (no NaN)")

        if not loss_valid:
            all_passed = False

    except Exception as e:
        print_check(False, f"Weighted loss test failed: {e}")
        all_passed = False

    # =========================================================================
    # 7. Test Ablation Configurations
    # =========================================================================
    print_header("7. Testing Ablation Configurations")

    ablations = [
        {"use_text": True, "use_code": False, "use_temporal": False, "use_metadata": False, "name": "Text-only"},
        {"use_text": False, "use_code": True, "use_temporal": False, "use_metadata": False, "name": "Code-only"},
        {"use_text": True, "use_code": False, "use_temporal": True, "use_metadata": True, "name": "Text+Context"},
        {"use_text": True, "use_code": True, "use_temporal": True, "use_metadata": True, "name": "Full Multimodal"},
    ]

    for config in ablations:
        name = config.pop("name")
        try:
            train_loader, _, _ = get_multimodal_dataloaders(
                feature_dir=feature_dir,
                splits_dir=splits_dir,
                batch_size=8,
                **config,
            )
            batch = next(iter(train_loader))
            print_check(True, f"{name}: batch keys = {list(batch.keys())}")
        except Exception as e:
            print_check(False, f"{name} failed: {e}")
            all_passed = False

    # =========================================================================
    # Summary
    # =========================================================================
    print_header("Summary")

    if all_passed:
        print("""
✅ ALL CHECKS PASSED

Your EPIC-3 feature pipeline is ready for EPIC-4 baseline models.

Next steps:
  1. Start CPPR-18: Static BERT baseline (text-only)
  2. Use get_multimodal_dataloaders() with appropriate modality flags
  3. Use get_weighted_loss() for class-balanced training

Reference:
  - docs/EPIC3_SUMMARY.md
  - docs/BASELINE_READINESS_CHECKLIST.md
""")
        return 0
    else:
        print("""
❌ SOME CHECKS FAILED

Please review the errors above and fix before proceeding to EPIC-4.

Common issues:
  - Missing .npy/.npz files: Re-run feature extraction
  - Shape mismatches: Check data pipeline
  - Import errors: Ensure cppr is installed (`pip install -e .`)
""")
        return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Sanity check CPPR feature pipeline before baseline training.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/sanity_check_pipeline.py
  python scripts/sanity_check_pipeline.py --quick
  python scripts/sanity_check_pipeline.py --feature-dir data/features/seoss33
""",
    )
    parser.add_argument(
        "--feature-dir",
        default="data/features/seoss12",
        help="Path to feature directory (default: data/features/seoss12)",
    )
    parser.add_argument(
        "--splits-dir",
        default="data/splits/seoss12",
        help="Path to splits directory (default: data/splits/seoss12)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Skip DataLoader and ablation checks for faster validation",
    )

    args = parser.parse_args()
    sys.exit(main(args.feature_dir, args.splits_dir, args.quick))
