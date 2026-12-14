"""Registry and ContextVar entrypoints for per-version vLLM operator adapters.

This package binds operator dispatch to an explicit ``vllm_version`` without
cross-version fallback probing or top-level GPU framework imports.
"""

from __future__ import annotations

from frontier.config.vllm_versions import resolve_vllm_version
from frontier.profiling.vllm_adapters.shared import (
    VLLM_ADAPTER_REGISTRY,
    VllmOpAdapter,
    bind_vllm_op_adapter,
    get_active_vllm_op_adapter,
    get_vllm_op_adapter,
    reset_active_vllm_op_adapter,
    validate_supported_vllm_version,
    vllm_op_adapter_context,
)
from frontier.profiling.vllm_adapters.step_5_preview import Step5PreviewOpAdapter
from frontier.profiling.vllm_adapters.v0_10_2 import Vllm0102OpAdapter
from frontier.profiling.vllm_adapters.v0_28_0 import Vllm0280OpAdapter

VLLM_ADAPTER_REGISTRY.clear()
VLLM_ADAPTER_REGISTRY.update(
    {
        resolve_vllm_version("v0.10.2"): Vllm0102OpAdapter(),
        resolve_vllm_version("v0.28.0"): Vllm0280OpAdapter(),
        resolve_vllm_version("step-5-preview"): Step5PreviewOpAdapter(),
    }
)

__all__ = [
    "Step5PreviewOpAdapter",
    "VLLM_ADAPTER_REGISTRY",
    "Vllm0102OpAdapter",
    "Vllm0280OpAdapter",
    "VllmOpAdapter",
    "bind_vllm_op_adapter",
    "get_active_vllm_op_adapter",
    "get_vllm_op_adapter",
    "reset_active_vllm_op_adapter",
    "validate_supported_vllm_version",
    "vllm_op_adapter_context",
]
