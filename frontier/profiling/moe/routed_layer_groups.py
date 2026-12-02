"""Compatibility re-export shim for routed MoE layer group contracts."""

from __future__ import annotations

from frontier.measurement_contracts.routed_layer_groups import (
    SILU_ACTIVATION,
    SWIGLUSTEP_ACTIVATION,
    RoutedLayerGroup,
    RoutedLayerRouter,
    _ROUTED_LAYER_GROUP_RESOLVERS,
    _step5_routed_layer_groups,
    resolve_routed_layer_groups,
)

__all__ = [
    "RoutedLayerGroup",
    "RoutedLayerRouter",
    "SILU_ACTIVATION",
    "SWIGLUSTEP_ACTIVATION",
    "resolve_routed_layer_groups",
]
