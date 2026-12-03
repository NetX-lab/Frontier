"""Small compatibility helpers for standalone use of current vLLM custom ops."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Optional


def check_vllm_version(label: str, vllm_module=None) -> None:
    """Require the installed native runtime named by the simulator version table.

    Import lazily so CLI planning needs neither vLLM nor a GPU. Call before
    constructing an engine, wrapper or worker that can measure operators.
    """
    from frontier.config.vllm_versions import VLLM_VERSIONS

    if label not in VLLM_VERSIONS:
        raise ValueError(
            f"Unknown vLLM version label {label!r}; valid labels: "
            f"{', '.join(VLLM_VERSIONS)}"
        )
    if vllm_module is None:
        import vllm as vllm_module
    expected = VLLM_VERSIONS[label].installed_version
    installed = vllm_module.__version__
    if installed != expected:
        raise RuntimeError(
            f"vLLM version mismatch for {label}: expected {expected!r}, installed {installed!r}"
        )


def get_open_port(vllm_version: Optional[str] = None) -> int:
    """Return an open TCP port using the active/selected vLLM adapter."""
    from frontier.profiling.vllm_adapters import get_active_vllm_op_adapter

    return get_active_vllm_op_adapter(vllm_version).get_open_port()


@contextmanager
def vllm_config_context(
    *,
    model_config: Optional[Any] = None,
    vllm_version: Optional[str] = None,
):
    """Provide a standalone vLLM config only when none is active."""
    from frontier.profiling.vllm_adapters import get_active_vllm_op_adapter

    with get_active_vllm_op_adapter(vllm_version).vllm_config_context(
        model_config=model_config
    ):
        yield


def ensure_vllm_single_rank_parallel_state(
    vllm_version: Optional[str] = None,
) -> None:
    """Join vLLM's process groups as the only rank of this process."""
    from frontier.profiling.vllm_adapters import get_active_vllm_op_adapter

    get_active_vllm_op_adapter(
        vllm_version
    ).ensure_vllm_single_rank_parallel_state()


__all__ = [
    "check_vllm_version",
    "ensure_vllm_single_rank_parallel_state",
    "get_open_port",
    "vllm_config_context",
]
