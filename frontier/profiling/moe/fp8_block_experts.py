"""Compatibility facade re-exporting modular MoE routed-expert helpers.

Canonical implementations live in ``frontier.profiling.moe.runners._modular_oracle``
for exclusive runtime dispatch through ``v0.28.0`` and ``step-5-preview`` runners.
"""

from __future__ import annotations

from frontier.profiling.moe.runners._modular_oracle import (
    DEFAULT_TRITON_TUNING_CONFIG,
    NativeRoutedExperts,
    SUPPORTED_EXPERT_BACKENDS,
    _ROUTED_EXPERTS,
    _build_native_routed_experts,
    _require_supported_backend,
    _triton_tuning_config,
    expert_parallel_layout,
    get_native_routed_experts,
)

__all__ = [
    "DEFAULT_TRITON_TUNING_CONFIG",
    "NativeRoutedExperts",
    "SUPPORTED_EXPERT_BACKENDS",
    "expert_parallel_layout",
    "get_native_routed_experts",
]
