"""DySHARP-inspired logical multi-GPU MoE simulator.

The package intentionally separates functional correctness (packets, address
translation, switch operations, and readiness) from the calibrated performance
model.  Large-system outputs are simulations and are always labelled
``SIMULATED_MULTI_GPU``.
"""

from .config import HardwareConfig, ModelConfig, get_model
from .functional import FunctionalSimulator
from .performance import PerformanceSimulator

__all__ = [
    "HardwareConfig",
    "ModelConfig",
    "get_model",
    "FunctionalSimulator",
    "PerformanceSimulator",
]

__version__ = "0.1.0"
