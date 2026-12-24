"""Frontier-Flash: compiled LUT fidelity plane and native virtual-time vLLM v1 executor."""

__version__ = "0.1.0"

from frontier.flash.crn import CRNStreamManager
from frontier.flash.ghost_realizer import (
    GhostRealizer,
    MoERoutingConfig,
    MoERoutingSample,
    SemanticHint,
    SemanticOracleHook,
    SpecDecodeConfig,
    StoppingHazardConfig,
)
from frontier.flash.invariants import (
    KVAccountingInvariantChecker,
    KVAliasingError,
    KVCapacityError,
    KVInvariantViolationError,
    OutsideProfileAccumulator,
)
from frontier.flash.lut_evaluator import FrontierFlashLUT, OutOfProfileError

__all__ = [
    "__version__",
    "CRNStreamManager",
    "FrontierFlashLUT",
    "GhostRealizer",
    "KVAccountingInvariantChecker",
    "KVAliasingError",
    "KVCapacityError",
    "KVInvariantViolationError",
    "MoERoutingConfig",
    "MoERoutingSample",
    "OutOfProfileError",
    "OutsideProfileAccumulator",
    "SemanticHint",
    "SemanticOracleHook",
    "SpecDecodeConfig",
    "StoppingHazardConfig",
]
