"""Reproducibility utilities for CPPR.

Provides functions to ensure reproducible experiments following PyTorch best practices.
"""

import os
import random
from typing import Any


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Set seeds for reproducibility following PyTorch best practices.

    This function sets seeds for Python's random module, NumPy, and PyTorch
    to ensure reproducible results. When deterministic=True, it also
    configures PyTorch for deterministic operations.

    Args:
        seed: The random seed to use.
        deterministic: If True, configure PyTorch for deterministic behavior.
            This may reduce performance but ensures reproducibility.

    Example:
        >>> from cppr.utils import set_seed
        >>> set_seed(42)
        >>> # Now all random operations are reproducible
    """
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            # Only set deterministic algorithms if PyTorch version supports it
            if hasattr(torch, "use_deterministic_algorithms"):
                import contextlib

                with contextlib.suppress(RuntimeError):
                    # Some operations don't have deterministic implementations
                    torch.use_deterministic_algorithms(True)
    except ImportError:
        pass


def get_device() -> str:
    """Get the best available compute device.

    Returns:
        str: 'cuda' if NVIDIA GPU available, 'mps' if Apple Silicon, else 'cpu'.
    """
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass

    return "cpu"


def get_experiment_info() -> dict[str, Any]:
    """Collect environment information for experiment reproducibility.

    Returns:
        dict: Information about Python, packages, and hardware.
    """
    import platform
    import sys

    info: dict[str, Any] = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
    }

    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["cuda_version"] = torch.version.cuda
            info["gpu_name"] = torch.cuda.get_device_name(0)
    except ImportError:
        info["torch_version"] = None

    try:
        import transformers

        info["transformers_version"] = transformers.__version__
    except ImportError:
        info["transformers_version"] = None

    return info
