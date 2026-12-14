"""Pure-CPU runner specification and isolated dispatch for attention profiling.

This package avoids importing ``torch``, ``vllm``, ``flashinfer``, or ``ray`` at
module import time so dry-runs and version/platform admission checks run in
pure-CPU environments.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
from typing import Any, Optional

from frontier.config.vllm_versions import resolve_vllm_version
from frontier.provenance.contract import (
    ProvenanceContractError,
    get_operation_contract,
)


@dataclass(frozen=True)
class AttentionRunnerSpec:
    """Resolved execution contract for dense/GQA attention profiling."""

    vllm_version: str
    attention_backend: str
    platform: str
    supported: bool
    runner_module: Optional[str] = None
    op_family: str = "attention"
    execution_mode: str = "standalone"
    executed_provider: Optional[str] = None
    blocked_reason: Optional[str] = None


_V0102_RUNNER_MODULE = "frontier.profiling.attention.runners.v0_10_2_standalone"
_SUPPORTED_RUNNER_CONFIGS: dict[tuple[str, str, str], tuple[str, str, str]] = {
    ("v0.10.2", "FLASHINFER", "cuda"): (
        _V0102_RUNNER_MODULE,
        "standalone_flashinfer",
        "standalone",
    ),
    ("v0.10.2", "VLLM_ROCM", "rocm"): (
        _V0102_RUNNER_MODULE,
        "standalone_vllm_rocm",
        "standalone",
    ),
    ("v0.28.0", "FLASH_ATTN", "cuda"): (
        "frontier.profiling.attention.runners.native",
        "vllm_native_attention",
        "native",
    ),
}


def _normalize_backend_name(attention_backend: Any) -> str:
    raw = (
        attention_backend.value
        if hasattr(attention_backend, "value")
        else str(attention_backend)
    )
    return raw.strip().upper()


def infer_attention_platform(
    attention_backend: Any,
    *,
    detected_platform: Optional[str] = None,
) -> str:
    """Resolve runtime platform for attention runner admission checks."""
    if detected_platform is not None:
        normalized = str(detected_platform).strip().lower()
        if normalized in ("cuda", "rocm"):
            return normalized
    backend_name = _normalize_backend_name(attention_backend)
    return "rocm" if backend_name == "VLLM_ROCM" else "cuda"


def inspect_attention_runner_spec(
    vllm_version: str,
    attention_backend: Any,
    *,
    platform: Optional[str] = None,
) -> AttentionRunnerSpec:
    """Inspect whether ``(vllm_version, attention_backend, platform)`` has an admissible runner."""
    normalized_version = resolve_vllm_version(vllm_version)
    backend_name = _normalize_backend_name(attention_backend)
    resolved_platform = infer_attention_platform(
        backend_name,
        detected_platform=platform,
    )

    if backend_name == "NO_OP":
        return AttentionRunnerSpec(
            vllm_version=normalized_version,
            attention_backend=backend_name,
            platform=resolved_platform,
            supported=False,
            blocked_reason=(
                "attention_backend='NO_OP' is retired and banned for "
                "standalone attention profiling; select FLASHINFER or VLLM_ROCM."
            ),
        )

    entry = _SUPPORTED_RUNNER_CONFIGS.get(
        (normalized_version, backend_name, resolved_platform)
    )
    if entry is not None:
        runner_module, executed_provider, execution_mode = entry
        return AttentionRunnerSpec(
            vllm_version=normalized_version,
            attention_backend=backend_name,
            platform=resolved_platform,
            supported=True,
            runner_module=runner_module,
            executed_provider=executed_provider,
            execution_mode=execution_mode,
        )

    contract_reason: Optional[str] = None
    try:
        contract = get_operation_contract(
            vllm_version_label=normalized_version,
            platform=resolved_platform,
            op_family="attention",
            mode="standalone",
        )
        if not contract.admissible_for_timing:
            contract_reason = contract.blocked_reason
    except ProvenanceContractError:
        contract_reason = None

    blocked_reason = contract_reason or (
        "Standalone dense/GQA attention profiling is unsupported for "
        f"vllm_version={normalized_version!r}, attention_backend={backend_name!r}, "
        f"platform={resolved_platform!r}; supported standalone runners: "
        "('v0.10.2', 'FLASHINFER', 'cuda') and ('v0.10.2', 'VLLM_ROCM', 'rocm')."
    )
    return AttentionRunnerSpec(
        vllm_version=normalized_version,
        attention_backend=backend_name,
        platform=resolved_platform,
        supported=False,
        blocked_reason=blocked_reason,
    )


def resolve_attention_runner_spec(
    vllm_version: str,
    attention_backend: Any,
    *,
    platform: Optional[str] = None,
) -> AttentionRunnerSpec:
    """Return an admissible ``AttentionRunnerSpec`` or raise ``RuntimeError``."""
    spec = inspect_attention_runner_spec(
        vllm_version,
        attention_backend,
        platform=platform,
    )
    if not spec.supported:
        raise RuntimeError(spec.blocked_reason)
    return spec


def load_attention_runner(
    vllm_version: str,
    attention_backend: Any,
    *,
    platform: Optional[str] = None,
) -> Any:
    """Resolve and lazily import the version-isolated attention runner module."""
    spec = resolve_attention_runner_spec(
        vllm_version,
        attention_backend,
        platform=platform,
    )
    if not spec.runner_module:
        raise RuntimeError(spec.blocked_reason or "Missing runner module.")
    return importlib.import_module(spec.runner_module)


__all__ = [
    "AttentionRunnerSpec",
    "infer_attention_platform",
    "inspect_attention_runner_spec",
    "load_attention_runner",
    "resolve_attention_runner_spec",
]


def default_attention_backend(vllm_version: str, platform: str = "cuda") -> str:
    """Use the registered backend for this version/platform when one exists."""
    version = resolve_vllm_version(vllm_version)
    backends = [backend for label, backend, device in _SUPPORTED_RUNNER_CONFIGS
                if label == version and device == platform]
    if len(backends) == 1:
        return backends[0]
    return "VLLM_ROCM" if platform == "rocm" else "FLASHINFER"
