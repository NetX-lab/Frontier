"""Compatibility facade re-exporting MXFP4 Marlin routed-expert helpers.

Canonical implementations live in ``frontier.profiling.moe.runners._modular_oracle``
for exclusive runtime dispatch through ``v0.28.0`` and ``step-5-preview`` runners.
"""

from __future__ import annotations

from frontier.profiling.moe.runners._modular_oracle import (
    SUPPORTED_MXFP4_BACKEND,
    Mxfp4MarlinRoutedExperts,
    _MXFP4_MARLIN_EXPERTS,
    _build_mxfp4_marlin_routed_experts,
    _unit_e8m0_scale,
    get_mxfp4_marlin_routed_experts,
)

__all__ = [
    "Mxfp4MarlinRoutedExperts",
    "SUPPORTED_MXFP4_BACKEND",
    "get_mxfp4_marlin_routed_experts",
]
