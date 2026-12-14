"""Version-isolated MoE runner interface and lazy loaders."""

from __future__ import annotations

from functools import lru_cache
import importlib
from typing import Optional

from frontier.profiling.vllm_adapters import (
    VLLM_ADAPTER_REGISTRY,
    get_active_vllm_op_adapter,
    get_vllm_op_adapter,
)
from frontier.profiling.vllm_adapters.shared import MoERunnerSpec


class MoERunner:
    """Base interface shared by version-specific MoE profiling runners."""

    def __init__(self, *, spec: MoERunnerSpec) -> None:
        self.spec = spec

    @property
    def vllm_version(self) -> str:
        return self.spec.vllm_version


SUPPORTED_MOE_RUNNER_VERSIONS: tuple[str, ...] = tuple(VLLM_ADAPTER_REGISTRY)


def inspect_moe_runner_spec(vllm_version: str) -> MoERunnerSpec:
    """Return the static ``MoERunnerSpec`` for a validated supported version."""

    return get_vllm_op_adapter(vllm_version).moe_runner_spec


def resolve_moe_runner_spec(
    vllm_version: Optional[str] = None,
) -> MoERunnerSpec:
    """Resolve the MoE runner spec explicitly or from the active vLLM adapter."""

    return get_active_vllm_op_adapter(vllm_version).moe_runner_spec


@lru_cache(maxsize=None)
def _load_moe_runner_cached(spec: MoERunnerSpec) -> MoERunner:
    module = importlib.import_module(spec.module_path)
    runner_cls = getattr(module, spec.symbol_name)
    return runner_cls(spec=spec)


def load_moe_runner(vllm_version: str) -> MoERunner:
    """Import and instantiate the version-specific MoE runner."""

    spec = inspect_moe_runner_spec(vllm_version)
    return _load_moe_runner_cached(spec)


def get_active_moe_runner(vllm_version: Optional[str] = None) -> MoERunner:
    """Return the active MoE runner, failing closed if unbound."""

    spec = resolve_moe_runner_spec(vllm_version)
    return _load_moe_runner_cached(spec)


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
