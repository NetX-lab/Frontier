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

_LAZY_EXPORTS = {
    "CandidateResult": ("frontier.flash.rsi_runner", "CandidateResult"),
    "CandidateSpec": ("frontier.flash.rsi_runner", "CandidateSpec"),
    "FrontierFlashForkServer": ("frontier.flash.rsi_runner", "FrontierFlashForkServer"),
    "reload_vllm_core_modules": ("frontier.flash.rsi_runner", "reload_vllm_core_modules"),
    "WaveFoldConfig": ("frontier.flash.wave_folding", "WaveFoldConfig"),
    "compute_wave_horizon": ("frontier.flash.wave_folding", "compute_wave_horizon"),
    "step_fast_forward": ("frontier.flash.wave_folding", "step_fast_forward"),
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        mod_name, attr = _LAZY_EXPORTS[name]
        import importlib

        val = getattr(importlib.import_module(mod_name), attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "__version__",
    "CRNStreamManager",
    "CandidateResult",
    "CandidateSpec",
    "FrontierFlashForkServer",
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
    "WaveFoldConfig",
    "compute_wave_horizon",
    "reload_vllm_core_modules",
    "step_fast_forward",
]
