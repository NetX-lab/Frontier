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


_VLLM_NETWORK_UTILS_MODULES = frozenset({"vllm", "vllm.utils", "vllm.utils.network_utils"})
_VLLM_UTILS_MODULES = frozenset({"vllm", "vllm.utils"})


def _resolve_vllm_get_open_port():
    """Resolve vLLM's ``get_open_port`` helper without masking transitive import failures."""
    try:
        # vLLM 0.11 and later moved the network helpers out of vllm.utils.
        from vllm.utils.network_utils import get_open_port as vllm_get_open_port
    except ImportError as primary_exc:
        if getattr(primary_exc, "name", None) not in _VLLM_NETWORK_UTILS_MODULES:
            raise
        try:
            # vLLM 0.10.x defines them in the package root.
            from vllm.utils import get_open_port as vllm_get_open_port
        except ImportError as fallback_exc:
            if getattr(fallback_exc, "name", None) not in _VLLM_UTILS_MODULES:
                raise
            raise ImportError(
                "vLLM get_open_port is required (checked "
                "vllm.utils.network_utils.get_open_port and vllm.utils.get_open_port)."
            ) from fallback_exc
    if not callable(vllm_get_open_port):
        raise RuntimeError(
            "Resolved vLLM get_open_port symbol is not callable."
        )
    return vllm_get_open_port


def get_open_port() -> int:
    """Return an open TCP port using vLLM's network utility."""
    return _resolve_vllm_get_open_port()()


@contextmanager
def vllm_config_context(*, model_config: Optional[Any] = None):
    """Provide a standalone vLLM config only when none is active."""

    try:
        from vllm.config import (
            VllmConfig,
            get_current_vllm_config_or_none,
            set_current_vllm_config,
        )
    except ImportError as exc:
        raise ImportError(
            "vLLM config utilities (vllm.config.VllmConfig, "
            "get_current_vllm_config_or_none, set_current_vllm_config) are "
            "required for vllm_config_context()."
        ) from exc

    if (
        VllmConfig is None
        or not callable(get_current_vllm_config_or_none)
        or not callable(set_current_vllm_config)
    ):
        raise ImportError(
            "vllm.config is missing required symbols (VllmConfig, "
            "get_current_vllm_config_or_none, set_current_vllm_config)."
        )

    if get_current_vllm_config_or_none() is not None:
        yield
        return

    standalone_config = VllmConfig()
    if model_config is not None:
        standalone_config.model_config = model_config
    with set_current_vllm_config(standalone_config):
        yield


def ensure_vllm_single_rank_parallel_state() -> None:
    """Join vLLM's process groups as the only rank of this process.

    vLLM layers and parameters read the tensor-parallel rank and size from
    vLLM's process groups when they are built, which a vLLM worker creates
    before it builds the model. A profiling process that builds vLLM layers
    outside an engine forms the same groups with one rank. The profiled
    tensor-parallel shard comes from the layer shapes, and Frontier's own
    simulated tensor-parallel state is separate from these groups.

    Call this outside any ``vllm_config_context``: the groups are laid out
    from a one-rank default config, not from the config of a profiled model.
    """

    import torch
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        ensure_model_parallel_initialized,
        init_distributed_environment,
    )
    from vllm.platforms import current_platform

    open_port = get_open_port()

    with set_current_vllm_config(VllmConfig()):
        if not torch.distributed.is_initialized():
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"tcp://127.0.0.1:{open_port}",
                local_rank=(
                    torch.cuda.current_device()
                    if current_platform.is_cuda_alike()
                    else 0
                ),
                backend=current_platform.dist_backend,
            )
        ensure_model_parallel_initialized(1, 1)


__all__ = [
    "check_vllm_version",
    "ensure_vllm_single_rank_parallel_state",
    "get_open_port",
    "vllm_config_context",
]
