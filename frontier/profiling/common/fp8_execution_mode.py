"""Scoped FP8 GEMM execution mode tracking for profiling and memory estimation."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from enum import Enum
from typing import Iterator, Optional

MEMORY_ESTIMATION_SURROGATE_PROVIDER = "memory_estimation_surrogate"


class Fp8GemmExecutionMode(str, Enum):
    """Execution modes controlling whether FP8 linear layers run native kernels or a memory surrogate."""

    NATIVE = "native"
    MEMORY_ESTIMATION_SURROGATE = MEMORY_ESTIMATION_SURROGATE_PROVIDER

    @property
    def is_surrogate(self) -> bool:
        return self is Fp8GemmExecutionMode.MEMORY_ESTIMATION_SURROGATE

    @property
    def executed_provider(self) -> Optional[str]:
        return _EXECUTED_PROVIDER_BY_MODE[self]


_EXECUTED_PROVIDER_BY_MODE: dict[Fp8GemmExecutionMode, Optional[str]] = {
    Fp8GemmExecutionMode.NATIVE: None,
    Fp8GemmExecutionMode.MEMORY_ESTIMATION_SURROGATE: MEMORY_ESTIMATION_SURROGATE_PROVIDER,
}

_FP8_GEMM_EXECUTION_MODE: ContextVar[Fp8GemmExecutionMode] = ContextVar(
    "frontier_fp8_gemm_execution_mode",
    default=Fp8GemmExecutionMode.NATIVE,
)


def coerce_fp8_gemm_execution_mode(
    mode: Fp8GemmExecutionMode | str,
) -> Fp8GemmExecutionMode:
    """Validate and coerce a typed FP8 GEMM execution mode."""
    if isinstance(mode, Fp8GemmExecutionMode):
        return mode
    if isinstance(mode, str):
        try:
            return Fp8GemmExecutionMode(mode)
        except ValueError as exc:
            raise ValueError(
                f"Unknown FP8 GEMM execution mode {mode!r}; expected one of "
                f"{[member.value for member in Fp8GemmExecutionMode]}"
            ) from exc
    raise TypeError(
        "fp8_gemm_execution_mode requires Fp8GemmExecutionMode or str, "
        f"got {type(mode).__name__}"
    )


def get_fp8_gemm_execution_mode() -> Fp8GemmExecutionMode:
    """Return the active FP8 GEMM execution mode for the current context."""
    return _FP8_GEMM_EXECUTION_MODE.get()


def is_memory_estimation_surrogate_active() -> bool:
    """Return True only inside an explicit memory-estimation surrogate scope."""
    return get_fp8_gemm_execution_mode() is Fp8GemmExecutionMode.MEMORY_ESTIMATION_SURROGATE


def get_fp8_gemm_executed_provider(
    mode: Optional[Fp8GemmExecutionMode | str] = None,
) -> Optional[str]:
    """Map an FP8 GEMM execution mode to its non-admissible surrogate provider or None for native."""
    resolved = (
        get_fp8_gemm_execution_mode()
        if mode is None
        else coerce_fp8_gemm_execution_mode(mode)
    )
    return _EXECUTED_PROVIDER_BY_MODE[resolved]


@contextmanager
def fp8_gemm_execution_mode(
    mode: Fp8GemmExecutionMode | str,
) -> Iterator[Fp8GemmExecutionMode]:
    """Temporarily set the scoped FP8 GEMM execution mode without mutating process env."""
    coerced = coerce_fp8_gemm_execution_mode(mode)
    token = _FP8_GEMM_EXECUTION_MODE.set(coerced)
    try:
        yield coerced
    finally:
        _FP8_GEMM_EXECUTION_MODE.reset(token)


__all__ = [
    "Fp8GemmExecutionMode",
    "MEMORY_ESTIMATION_SURROGATE_PROVIDER",
    "coerce_fp8_gemm_execution_mode",
    "fp8_gemm_execution_mode",
    "get_fp8_gemm_executed_provider",
    "get_fp8_gemm_execution_mode",
    "is_memory_estimation_surrogate_active",
]
