"""Version-isolated MoE runner specification, registry, and lazy loaders."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import importlib
from typing import Any, Optional

from frontier.config.vllm_versions import resolve_vllm_version
from frontier.profiling.vllm_adapters import (
    get_active_vllm_op_adapter,
    validate_supported_vllm_version,
)


@dataclass(frozen=True)
class MoERunnerSpec:
    """Static capability and isolation metadata for one vLLM MoE runner."""

    vllm_version: str
    runner_id: str
    module_path: str
    symbol_name: str
    supports_bf16: bool = True
    supports_block_fp8: bool = True
    supports_mxfp4: bool = False
    supports_position_cyclic: bool = False
    supports_sigmoid_bias_gating: bool = False
    supports_swiglustep: bool = False
    isolation_boundary: str = ""


class MoERunner:
    """Base interface shared by version-specific MoE profiling runners."""

    def __init__(self, *, spec: MoERunnerSpec) -> None:
        self.spec = spec

    @property
    def vllm_version(self) -> str:
        return self.spec.vllm_version


_RUNNER_SPECS: dict[str, MoERunnerSpec] = {
    "v0.10.2": MoERunnerSpec(
        vllm_version="v0.10.2",
        runner_id="v0.10.2_triton_moe",
        module_path="frontier.profiling.moe.runners.v0_10_2",
        symbol_name="Vllm0102MoERunner",
        supports_bf16=True,
        supports_block_fp8=True,
        supports_mxfp4=False,
        supports_position_cyclic=False,
        supports_sigmoid_bias_gating=False,
        supports_swiglustep=False,
        isolation_boundary=(
            "Owns v0.10.2 Triton fused_moe kernel, alignment, config lookup, and "
            "quantization helpers; forbids modular oracles, MXFP4, and non-SiLU activation."
        ),
    ),
    "v0.28.0": MoERunnerSpec(
        vllm_version="v0.28.0",
        runner_id="v0.28.0_modular_moe",
        module_path="frontier.profiling.moe.runners.v0_28_0",
        symbol_name="Vllm0280MoERunner",
        supports_bf16=True,
        supports_block_fp8=True,
        supports_mxfp4=True,
        supports_position_cyclic=False,
        supports_sigmoid_bias_gating=False,
        supports_swiglustep=False,
        isolation_boundary=(
            "Owns v0.28.0 BF16/block-FP8/MXFP4 modular routed experts and "
            "GateLinear/grouped_topk/fused_topk/moe_align_block_size."
        ),
    ),
    "step-5-preview": MoERunnerSpec(
        vllm_version="step-5-preview",
        runner_id="step-5-preview_modular_moe",
        module_path="frontier.profiling.moe.runners.step_5_preview",
        symbol_name="Step5PreviewMoERunner",
        supports_bf16=True,
        supports_block_fp8=True,
        supports_mxfp4=True,
        supports_position_cyclic=True,
        supports_sigmoid_bias_gating=True,
        supports_swiglustep=True,
        isolation_boundary=(
            "Owns step-5-preview modular routed experts, swiglustep, "
            "SigmoidBiasGatingNetwork, position_cyclic router/forward_context, "
            "and prepare_source/apply_prepared."
        ),
    ),
}

SUPPORTED_MOE_RUNNER_VERSIONS: tuple[str, ...] = tuple(_RUNNER_SPECS)


def inspect_moe_runner_spec(vllm_version: str) -> MoERunnerSpec:
    """Return the static ``MoERunnerSpec`` for a validated supported version."""

    canonical = resolve_vllm_version(
        validate_supported_vllm_version(
            vllm_version,
            SUPPORTED_MOE_RUNNER_VERSIONS,
            component="MoE profiling runner",
        )
    )
    return _RUNNER_SPECS[canonical]


def resolve_moe_runner_spec(
    vllm_version: Optional[str] = None,
) -> MoERunnerSpec:
    """Resolve the MoE runner spec explicitly or from the active vLLM adapter."""

    if vllm_version is None:
        vllm_version = get_active_vllm_op_adapter().vllm_version
    return inspect_moe_runner_spec(vllm_version)


@lru_cache(maxsize=None)
def _load_moe_runner_cached(canonical_version: str) -> MoERunner:
    spec = _RUNNER_SPECS[canonical_version]
    module = importlib.import_module(spec.module_path)
    runner_cls = getattr(module, spec.symbol_name)
    return runner_cls(spec=spec)


def load_moe_runner(vllm_version: str) -> MoERunner:
    """Import and instantiate the version-specific MoE runner."""

    spec = inspect_moe_runner_spec(vllm_version)
    return _load_moe_runner_cached(spec.vllm_version)


def get_active_moe_runner(vllm_version: Optional[str] = None) -> MoERunner:
    """Return the active MoE runner, failing closed if unbound."""

    spec = resolve_moe_runner_spec(vllm_version)
    return _load_moe_runner_cached(spec.vllm_version)


def clear_moe_runner_cache() -> None:
    """Clear cached MoE runner instances (used by isolated unit tests)."""

    _load_moe_runner_cached.cache_clear()


__all__ = [
    "MoERunner",
    "MoERunnerSpec",
    "SUPPORTED_MOE_RUNNER_VERSIONS",
    "clear_moe_runner_cache",
    "get_active_moe_runner",
    "inspect_moe_runner_spec",
    "load_moe_runner",
    "resolve_moe_runner_spec",
]
