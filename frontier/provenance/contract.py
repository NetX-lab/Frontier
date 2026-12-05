"""Runtime-owned provenance contracts, dependency bounds, and provider matrices.

Pure Python stdlib module: must never import ``frontier.config`` or
``frontier.profiling`` so profiling workers and CPU consumers can load it
without pulling in NumPy, pandas, scikit-learn, Torch, or packaging.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Mapping

from frontier.provenance.pep440 import (
    InvalidVersion,
    Pep440Bound,
    parse_version,
    versions_equal,
)


class ProvenanceContractError(ValueError):
    """Raised when runtime versions, providers, receipts, or instrumentation fail contract checks."""


# Must stay 100% identical to frontier.config.vllm_versions.VLLM_VERSIONS[label].installed_version.
VLLM_INSTALLED_VERSIONS: Mapping[str, str] = {
    "v0.10.2": "0.10.2",
    "v0.28.0": "0.28.0",
    "step-5-preview": "0.1.dev22912+g8224bb82f",
}
SUPPORTED_VLLM_VERSIONS: tuple[str, ...] = tuple(VLLM_INSTALLED_VERSIONS)

SUPPORTED_PLATFORMS: tuple[str, ...] = ("cuda", "rocm", "cpu")
EXECUTION_MODES: tuple[str, ...] = (
    "native",
    "standalone",
    "graph_replay",
    "offline_replay",
    "memory_estimation",
    "debug",
)
OP_FAMILIES: tuple[str, ...] = (
    "linear_op",
    "moe",
    "attention",
    "dsa_attention",
    "dsv4_attention",
    "step5_attention",
    "gdn_attention",
    "collectives",
    "nixl_kv_read",
    "kernel_gap",
    "engine_step_ops",
    "cpu_overhead",
    "pp_stage_boundary",
)

INSTRUMENTATION_KINDS: tuple[str, ...] = (
    "none",
    "module_hooks",
    "cuda_event_hooks",
    "graph_replay_hooks",
    "cpu_probe",
    "collective_observer",
    "memory_probe",
    "diagnostic_quarantine",
)
NON_ADMISSIBLE_INSTRUMENTATION_KINDS: frozenset[str] = frozenset({
    "memory_probe",
    "diagnostic_quarantine",
})

LAUNCH_TOPOLOGIES: tuple[str, ...] = (
    "single_process",
    "torchrun",
    "ray",
    "process_pool",
    "cpu_offline",
)
WORKER_KINDS: tuple[str, ...] = (
    "driver",
    "torchrun_rank",
    "ray_actor",
    "process_pool_worker",
    "cpu_offline",
)

# Legacy env-var surrogate banned across the entire stack.
BANNED_SURROGATE_PROVIDERS: frozenset[str] = frozenset({
    "FRONTIER_FP8_GEMM_SURROGATE",
})

# Providers that are never admissible as timing truth (some are valid solely for
# non-timing memory estimation or quarantined debug runs).
NON_ADMISSIBLE_TIMING_PROVIDERS: frozenset[str] = frozenset({
    "FRONTIER_FP8_GEMM_SURROGATE",
    "memory_estimation_surrogate",
    "frontier_loop",
    "NO_OP",
    "replicated_linear_torch_fallback",
    "torch_rope_fallback",
})

STANDALONE_STAMP_PREFIX = "standalone_"
_HEX40_OR_REV_RE = re.compile(r"^[A-Za-z0-9._:/-]{4,128}$")


@dataclass(frozen=True)
class ContainerProbeAssignment:
    """Explicit owner assignment for runtime library pins awaiting container probe."""

    probe_id: str
    vllm_version_label: str
    package_names: tuple[str, ...]
    container_image: str
    container_digest: str | None
    source_reference: str
    owner: str
    status: str = "pending_container_probe"
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.probe_id or not self.owner:
            raise ProvenanceContractError("ContainerProbeAssignment requires probe_id and owner")
        if self.vllm_version_label not in VLLM_INSTALLED_VERSIONS:
            raise ProvenanceContractError(
                f"Unknown vllm_version_label in probe assignment: {self.vllm_version_label!r}"
            )
        if not self.package_names:
            raise ProvenanceContractError("ContainerProbeAssignment requires package_names")


CONTAINER_PROBE_ASSIGNMENTS: Mapping[str, ContainerProbeAssignment] = {
    entry.probe_id: entry
    for entry in (
        ContainerProbeAssignment(
            probe_id="v0.10.2:triton",
            vllm_version_label="v0.10.2",
            package_names=("triton", "torch", "flashinfer-python"),
            container_image="vllm/vllm-openai:v0.10.2",
            container_digest=None,
            source_reference="docs/general/vllm-v0.10.2.md",
            owner="ticket-14-3container-smoke",
            status="pending_container_probe",
            notes=(
                "environment_profiling.yml pins triton>=3,<4; exact container pin "
                "must be attested inside vllm/vllm-openai:v0.10.2 during 3-container smoke."
            ),
        ),
        ContainerProbeAssignment(
            probe_id="step-5-preview:base@sha256:69308454cff61240995e0a17b7baf62b84d1e5ac49afd224e718715adb6a7f20",
            vllm_version_label="step-5-preview",
            package_names=("vllm", "torch", "triton", "flashinfer-python", "deep_gemm"),
            container_image="vllm/vllm-openai@sha256:69308454cff61240995e0a17b7baf62b84d1e5ac49afd224e718715adb6a7f20",
            container_digest="sha256:69308454cff61240995e0a17b7baf62b84d1e5ac49afd224e718715adb6a7f20",
            source_reference="docs/general/vllm-step-5-preview.md",
            owner="ticket-14-3container-smoke",
            status="pending_container_probe",
            notes=(
                "Official Step-5 preview base image; vllm.__version__ is verified "
                "as 0.1.dev22912+g8224bb82f while torch/triton/flashinfer pins await live probe."
            ),
        ),
        ContainerProbeAssignment(
            probe_id="step-5-preview:position_cyclic@sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee",
            vllm_version_label="step-5-preview",
            package_names=("vllm", "torch", "triton", "flashinfer-python", "deep_gemm"),
            container_image="hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee",
            container_digest="sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee",
            source_reference="tests/integration/step5_comm/step5_position_model_run.json",
            owner="ticket-11-step5-position-cyclic-worker",
            status="pending_container_probe",
            notes=(
                "Step-5 position_cyclic image pinned in step5_position_model_run.json; "
                "dependency pins await live worker attestation probe."
            ),
        ),
    )
}


def get_container_probe_assignments(
    vllm_version_label: str | None = None,
) -> tuple[ContainerProbeAssignment, ...]:
    """Return container-probe owner records, optionally filtered by ``vllm_version_label``."""
    if vllm_version_label is not None and vllm_version_label not in VLLM_INSTALLED_VERSIONS:
        raise ProvenanceContractError(
            f"Unknown vllm_version_label {vllm_version_label!r}; valid labels: "
            f"{', '.join(SUPPORTED_VLLM_VERSIONS)}"
        )
    return tuple(
        entry
        for entry in CONTAINER_PROBE_ASSIGNMENTS.values()
        if vllm_version_label is None or entry.vllm_version_label == vllm_version_label
    )


@dataclass(frozen=True)
class PackageRequirement:
    """Expected version bound and alias resolution for one runtime package."""

    package_name: str
    bound: Pep440Bound | None = None
    required: bool = True
    aliases: tuple[str, ...] = ()
    probe_id: str | None = None

    def __post_init__(self) -> None:
        if self.probe_id is not None and self.probe_id not in CONTAINER_PROBE_ASSIGNMENTS:
            raise ProvenanceContractError(f"Unknown container probe_id {self.probe_id!r}")


@dataclass(frozen=True)
class RuntimeOperationContract:
    """Authoritative contract for a ``(vllm_version, platform, op_family, mode)`` cell."""

    vllm_version_label: str
    platform: str
    op_family: str
    mode: str
    packages: tuple[PackageRequirement, ...]
    allowed_executed_providers: tuple[str, ...]
    admissible_for_timing: bool = True
    requires_declared_instrumentation: bool = False
    allowed_instrumentation_kinds: tuple[str, ...] = ("none",)
    requires_standalone_stamp: bool = False
    blocked_reason: str | None = None

    @property
    def key(self) -> tuple[str, str, str, str]:
        return (self.vllm_version_label, self.platform, self.op_family, self.mode)


@dataclass(frozen=True)
class DeclaredInstrumentation:
    """Explicitly declared hooks, probes, or instrumentation flags on a worker."""

    kind: str = "none"
    hooks: tuple[str, ...] = ()
    env_flags: tuple[tuple[str, str], ...] = ()
    probe_schema: str | None = None
    engine_fingerprint: str | None = None
    source_revision: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in INSTRUMENTATION_KINDS:
            raise ProvenanceContractError(
                f"Unsupported declared_instrumentation.kind {self.kind!r}; "
                f"allowed: {', '.join(INSTRUMENTATION_KINDS)}"
            )
        for hook in self.hooks:
            if not isinstance(hook, str) or not hook.strip():
                raise ProvenanceContractError("declared_instrumentation.hooks must contain non-empty strings")
        for key, value in self.env_flags:
            if not isinstance(key, str) or not key.strip() or not isinstance(value, str):
                raise ProvenanceContractError(
                    "declared_instrumentation.env_flags entries must be (non-empty str, str)"
                )
        if self.kind == "none":
            if self.hooks or self.env_flags or self.probe_schema is not None:
                raise ProvenanceContractError(
                    "declared_instrumentation.kind='none' cannot carry hooks, env_flags, or probe_schema"
                )
        elif self.kind == "cpu_probe":
            if not self.engine_fingerprint or not str(self.engine_fingerprint).strip():
                raise ProvenanceContractError(
                    "declared_instrumentation.kind='cpu_probe' requires engine_fingerprint"
                )
        if self.source_revision is not None and not _HEX40_OR_REV_RE.fullmatch(self.source_revision):
            raise ProvenanceContractError(
                f"Invalid declared_instrumentation.source_revision {self.source_revision!r}"
            )

    @property
    def admissible_for_timing(self) -> bool:
        return self.kind not in NON_ADMISSIBLE_INSTRUMENTATION_KINDS

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "hooks": list(self.hooks),
            "env_flags": {key: value for key, value in sorted(self.env_flags)},
            "probe_schema": self.probe_schema,
            "engine_fingerprint": self.engine_fingerprint,
            "source_revision": self.source_revision,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> DeclaredInstrumentation:
        if not isinstance(payload, Mapping):
            raise ProvenanceContractError("declared_instrumentation must be a mapping")
        raw_env = payload.get("env_flags") or {}
        if not isinstance(raw_env, Mapping):
            raise ProvenanceContractError("declared_instrumentation.env_flags must be a mapping")
        raw_hooks = payload.get("hooks") or ()
        if isinstance(raw_hooks, str) or not isinstance(raw_hooks, (list, tuple)):
            raise ProvenanceContractError("declared_instrumentation.hooks must be a list or tuple")
        return cls(
            kind=str(payload.get("kind", "")),
            hooks=tuple(raw_hooks),
            env_flags=tuple(sorted((str(k), str(v)) for k, v in raw_env.items())),
            probe_schema=payload.get("probe_schema"),
            engine_fingerprint=payload.get("engine_fingerprint"),
            source_revision=payload.get("source_revision"),
        )


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_non_negative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


@dataclass(frozen=True)
class LaunchTopology:
    """Process launch and parallel topology contract for a profiling run."""

    launcher: str
    world_size: int
    nnodes: int = 1
    nproc_per_node: int = 1
    tp_size: int = 1
    dp_size: int = 1
    ep_size: int = 1
    pp_size: int = 1
    logical_tp_emulation: bool = False
    expected_participant_ranks: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.launcher not in LAUNCH_TOPOLOGIES:
            raise ProvenanceContractError(
                f"Unsupported launcher {self.launcher!r}; allowed: {', '.join(LAUNCH_TOPOLOGIES)}"
            )
        for field_name in ("world_size", "nnodes", "nproc_per_node", "tp_size", "dp_size", "ep_size", "pp_size"):
            if not _is_positive_int(getattr(self, field_name)):
                raise ProvenanceContractError(
                    f"LaunchTopology.{field_name} must be a positive int, got {getattr(self, field_name)!r}"
                )
        if not isinstance(self.logical_tp_emulation, bool):
            raise ProvenanceContractError("LaunchTopology.logical_tp_emulation must be a bool")

        if self.launcher in ("single_process", "cpu_offline"):
            if self.world_size != 1 or self.nnodes != 1 or self.nproc_per_node != 1:
                raise ProvenanceContractError(
                    f"Launcher {self.launcher!r} requires world_size=1, nnodes=1, nproc_per_node=1"
                )
            if self.launcher == "single_process" and self.tp_size > 1 and not self.logical_tp_emulation:
                raise ProvenanceContractError(
                    "single_process with tp_size > 1 requires logical_tp_emulation=True"
                )
        elif self.launcher == "torchrun":
            if self.world_size != self.nnodes * self.nproc_per_node:
                raise ProvenanceContractError(
                    f"torchrun world_size ({self.world_size}) must equal nnodes * nproc_per_node "
                    f"({self.nnodes} * {self.nproc_per_node})"
                )

        if self.expected_participant_ranks is None:
            object.__setattr__(
                self, "expected_participant_ranks", tuple(range(self.world_size))
            )
        else:
            ranks = self.expected_participant_ranks
            if not ranks or any(not _is_non_negative_int(r) or r >= self.world_size for r in ranks):
                raise ProvenanceContractError(
                    f"expected_participant_ranks must be non-empty ints in [0, {self.world_size})"
                )
            if len(set(ranks)) != len(ranks):
                raise ProvenanceContractError("expected_participant_ranks contains duplicate ranks")

    @property
    def resolved_expected_ranks(self) -> tuple[int, ...]:
        if self.expected_participant_ranks is not None:
            return self.expected_participant_ranks
        return tuple(range(self.world_size))

    def to_dict(self) -> dict[str, Any]:
        return {
            "launcher": self.launcher,
            "world_size": self.world_size,
            "nnodes": self.nnodes,
            "nproc_per_node": self.nproc_per_node,
            "tp_size": self.tp_size,
            "dp_size": self.dp_size,
            "ep_size": self.ep_size,
            "pp_size": self.pp_size,
            "logical_tp_emulation": self.logical_tp_emulation,
            "expected_participant_ranks": list(self.resolved_expected_ranks),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> LaunchTopology:
        if not isinstance(payload, Mapping):
            raise ProvenanceContractError("launch_topology must be a mapping")
        raw_expected = payload.get("expected_participant_ranks")
        expected = tuple(raw_expected) if raw_expected is not None else None
        return cls(
            launcher=payload.get("launcher", ""),
            world_size=payload.get("world_size"),
            nnodes=payload.get("nnodes", 1),
            nproc_per_node=payload.get("nproc_per_node", 1),
            tp_size=payload.get("tp_size", 1),
            dp_size=payload.get("dp_size", 1),
            ep_size=payload.get("ep_size", 1),
            pp_size=payload.get("pp_size", 1),
            logical_tp_emulation=payload.get("logical_tp_emulation", False),
            expected_participant_ranks=expected,
        )


@dataclass(frozen=True)
class ParticipantReceipt:
    """Independent per-worker physical execution receipt collected outside timed spans."""

    global_rank: int
    local_rank: int
    node_rank: int
    node_id: str
    pid: int
    worker_kind: str
    device_name: str
    vllm_version_label: str
    installed_vllm_version: str
    runtime_versions: Mapping[str, str | None]
    executed_provider: str
    declared_instrumentation: DeclaredInstrumentation
    device_capability: str | None = None
    device_uuid: str | None = None
    instance_id: str | None = None
    standalone_stamp: str | None = None

    def __post_init__(self) -> None:
        for field_name in ("global_rank", "local_rank", "node_rank"):
            if not _is_non_negative_int(getattr(self, field_name)):
                raise ProvenanceContractError(
                    f"ParticipantReceipt.{field_name} must be a non-negative int"
                )
        if not _is_positive_int(self.pid):
            raise ProvenanceContractError("ParticipantReceipt.pid must be a positive int")
        if self.worker_kind not in WORKER_KINDS:
            raise ProvenanceContractError(
                f"Unsupported worker_kind {self.worker_kind!r}; allowed: {', '.join(WORKER_KINDS)}"
            )
        for text_field in ("node_id", "device_name", "vllm_version_label", "installed_vllm_version", "executed_provider"):
            val = getattr(self, text_field)
            if not isinstance(val, str) or not val.strip():
                raise ProvenanceContractError(f"ParticipantReceipt.{text_field} must be a non-empty string")
        if not isinstance(self.runtime_versions, Mapping):
            raise ProvenanceContractError("ParticipantReceipt.runtime_versions must be a mapping")
        if not isinstance(self.declared_instrumentation, DeclaredInstrumentation):
            raise ProvenanceContractError(
                "ParticipantReceipt.declared_instrumentation must be DeclaredInstrumentation"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "global_rank": self.global_rank,
            "local_rank": self.local_rank,
            "node_rank": self.node_rank,
            "node_id": self.node_id,
            "pid": self.pid,
            "worker_kind": self.worker_kind,
            "device_name": self.device_name,
            "device_capability": self.device_capability,
            "device_uuid": self.device_uuid,
            "instance_id": self.instance_id,
            "standalone_stamp": self.standalone_stamp,
            "vllm_version_label": self.vllm_version_label,
            "installed_vllm_version": self.installed_vllm_version,
            "runtime_versions": dict(self.runtime_versions),
            "executed_provider": self.executed_provider,
            "declared_instrumentation": self.declared_instrumentation.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ParticipantReceipt:
        if not isinstance(payload, Mapping):
            raise ProvenanceContractError("participant_receipt must be a mapping")
        return cls(
            global_rank=payload.get("global_rank"),
            local_rank=payload.get("local_rank"),
            node_rank=payload.get("node_rank", 0),
            node_id=payload.get("node_id", ""),
            pid=payload.get("pid"),
            worker_kind=payload.get("worker_kind", ""),
            device_name=payload.get("device_name", ""),
            device_capability=payload.get("device_capability"),
            device_uuid=payload.get("device_uuid"),
            instance_id=payload.get("instance_id"),
            standalone_stamp=payload.get("standalone_stamp"),
            vllm_version_label=payload.get("vllm_version_label", ""),
            installed_vllm_version=payload.get("installed_vllm_version", ""),
            runtime_versions=payload.get("runtime_versions") or {},
            executed_provider=payload.get("executed_provider", ""),
            declared_instrumentation=DeclaredInstrumentation.from_dict(
                payload.get("declared_instrumentation") or {}
            ),
        )


def validate_vllm_version(label: str, installed_version: str) -> str:
    """Validate exact installed ``vllm.__version__`` match without ``.public`` stripping."""
    if label not in VLLM_INSTALLED_VERSIONS:
        raise ProvenanceContractError(
            f"Unknown vLLM version label {label!r}; valid labels: {', '.join(SUPPORTED_VLLM_VERSIONS)}"
        )
    if not isinstance(installed_version, str) or not installed_version.strip():
        raise ProvenanceContractError(
            f"Installed vLLM version for {label!r} must be a non-empty string"
        )
    expected = VLLM_INSTALLED_VERSIONS[label]
    try:
        parse_version(installed_version)
    except InvalidVersion as exc:
        raise ProvenanceContractError(
            f"Installed vLLM version {installed_version!r} for {label!r} is not valid PEP-440"
        ) from exc
    if not versions_equal(installed_version, expected, require_verbatim=True):
        raise ProvenanceContractError(
            f"vLLM version mismatch for {label!r}: expected {expected!r}, got {installed_version!r}"
        )
    return expected


def _vllm_req(label: str) -> PackageRequirement:
    return PackageRequirement(
        package_name="vllm",
        bound=Pep440Bound(exact=VLLM_INSTALLED_VERSIONS[label]),
        required=True,
    )


def _cuda_stack_packages(
    label: str,
    *,
    require_flashinfer: bool = False,
    require_triton: bool = True,
) -> tuple[PackageRequirement, ...]:
    if label == "v0.10.2":
        return (
            _vllm_req(label),
            PackageRequirement(
                package_name="torch",
                bound=Pep440Bound(
                    min_version="2.7.0",
                    max_exclusive="2.9.0",
                    forbidden_local_prefixes=("rocm",),
                ),
                required=True,
            ),
            PackageRequirement(
                package_name="triton",
                bound=Pep440Bound(min_version="3.0.0", max_exclusive="4.0.0"),
                required=require_triton,
                probe_id="v0.10.2:triton",
            ),
            PackageRequirement(
                package_name="flashinfer-python",
                aliases=("flashinfer",),
                bound=Pep440Bound(min_version="0.3.0", max_exclusive="0.4.0"),
                required=require_flashinfer,
            ),
        )
    if label == "v0.28.0":
        return (
            _vllm_req(label),
            PackageRequirement(
                package_name="torch",
                bound=Pep440Bound(
                    min_version="2.9.0",
                    max_exclusive="2.14.0",
                    forbidden_local_prefixes=("rocm",),
                ),
                required=True,
            ),
            PackageRequirement(
                package_name="triton",
                bound=Pep440Bound(min_version="3.5.0", max_exclusive="3.8.0"),
                required=require_triton,
            ),
            PackageRequirement(
                package_name="flashinfer-python",
                aliases=("flashinfer",),
                bound=Pep440Bound(min_version="0.6.0", max_exclusive="0.7.0"),
                required=require_flashinfer,
            ),
            PackageRequirement(
                package_name="deep_gemm",
                bound=None,
                required=False,
            ),
        )
    if label == "step-5-preview":
        base_probe = "step-5-preview:base@sha256:69308454cff61240995e0a17b7baf62b84d1e5ac49afd224e718715adb6a7f20"
        return (
            _vllm_req(label),
            PackageRequirement(
                package_name="torch",
                bound=Pep440Bound(forbidden_local_prefixes=("rocm",)),
                required=True,
                probe_id=base_probe,
            ),
            PackageRequirement(
                package_name="triton",
                bound=None,
                required=require_triton,
                probe_id=base_probe,
            ),
            PackageRequirement(
                package_name="flashinfer-python",
                aliases=("flashinfer",),
                bound=None,
                required=require_flashinfer,
                probe_id=base_probe,
            ),
            PackageRequirement(
                package_name="deep_gemm",
                bound=None,
                required=False,
                probe_id=base_probe,
            ),
        )
    raise ProvenanceContractError(f"Unsupported CUDA vLLM version {label!r}")


def _rocm_stack_packages(
    label: str,
    *,
    require_aiter: bool = False,
) -> tuple[PackageRequirement, ...]:
    return (
        _vllm_req(label),
        PackageRequirement(
            package_name="torch",
            bound=Pep440Bound(min_version="2.7.0", forbidden_local_prefixes=("cu",)),
            required=True,
        ),
        PackageRequirement(
            package_name="triton",
            bound=Pep440Bound(min_version="3.0.0", max_exclusive="4.0.0"),
            required=True,
        ),
        PackageRequirement(
            package_name="amd-aiter",
            aliases=("aiter",),
            bound=None,
            required=require_aiter,
        ),
    )


def _build_operation_contracts() -> Mapping[tuple[str, str, str, str], RuntimeOperationContract]:
    entries: list[RuntimeOperationContract] = []

    # 1. Linear Op (native + memory_estimation)
    entries.extend([
        RuntimeOperationContract(
            vllm_version_label="v0.10.2",
            platform="cuda",
            op_family="linear_op",
            mode="native",
            packages=_cuda_stack_packages("v0.10.2", require_flashinfer=False),
            allowed_executed_providers=(
                "vllm_v0_10_fp8_linear",
                "vllm_cutlass_fp8",
                "vllm_deepgemm_fp8",
                "vllm_unquantized_linear",
                "vllm_linear",
            ),
            allowed_instrumentation_kinds=("none", "cuda_event_hooks"),
        ),
        RuntimeOperationContract(
            vllm_version_label="v0.10.2",
            platform="rocm",
            op_family="linear_op",
            mode="native",
            packages=_rocm_stack_packages("v0.10.2", require_aiter=False),
            allowed_executed_providers=(
                "vllm_rocm_linear",
                "vllm_aiter_linear",
                "vllm_unquantized_linear",
            ),
            allowed_instrumentation_kinds=("none", "cuda_event_hooks"),
        ),
        RuntimeOperationContract(
            vllm_version_label="v0.28.0",
            platform="cuda",
            op_family="linear_op",
            mode="native",
            packages=_cuda_stack_packages("v0.28.0", require_flashinfer=False),
            allowed_executed_providers=(
                "vllm_v0_28_fp8_linear",
                "vllm_cutlass_fp8",
                "vllm_deepgemm_fp8",
                "vllm_unquantized_linear",
                "vllm_mhc_tilelang",
            ),
            allowed_instrumentation_kinds=("none", "cuda_event_hooks"),
        ),
        RuntimeOperationContract(
            vllm_version_label="step-5-preview",
            platform="cuda",
            op_family="linear_op",
            mode="native",
            packages=_cuda_stack_packages("step-5-preview", require_flashinfer=False),
            allowed_executed_providers=(
                "vllm_step5_fp8_linear",
                "vllm_cutlass_fp8",
                "vllm_deepgemm_fp8",
                "vllm_unquantized_linear",
                "vllm_step5_add_fp32",
                "vllm_step5_swiglu",
            ),
            allowed_instrumentation_kinds=("none", "cuda_event_hooks"),
        ),
    ])

    # 2. MoE (native + memory_estimation)
    entries.extend([
        RuntimeOperationContract(
            vllm_version_label="v0.10.2",
            platform="cuda",
            op_family="moe",
            mode="native",
            packages=_cuda_stack_packages("v0.10.2", require_flashinfer=False),
            allowed_executed_providers=("vllm_fused", "vllm_marlin_mxfp4", "vllm_triton_moe"),
            allowed_instrumentation_kinds=("none", "cuda_event_hooks"),
        ),
        RuntimeOperationContract(
            vllm_version_label="v0.10.2",
            platform="rocm",
            op_family="moe",
            mode="native",
            packages=_rocm_stack_packages("v0.10.2", require_aiter=False),
            allowed_executed_providers=("vllm_fused", "vllm_aiter_mxfp4"),
            allowed_instrumentation_kinds=("none", "cuda_event_hooks"),
        ),
        RuntimeOperationContract(
            vllm_version_label="v0.28.0",
            platform="cuda",
            op_family="moe",
            mode="native",
            packages=_cuda_stack_packages("v0.28.0", require_flashinfer=True),
            allowed_executed_providers=(
                "vllm_fused",
                "vllm_modular_flashinfer_cutlass",
                "vllm_modular_deepgemm",
                "vllm_modular_triton",
                "vllm_marlin_mxfp4",
                "FLASHINFER_CUTLASS",
                "DEEPGEMM",
                "TRITON",
            ),
            allowed_instrumentation_kinds=("none", "cuda_event_hooks"),
        ),
        RuntimeOperationContract(
            vllm_version_label="step-5-preview",
            platform="cuda",
            op_family="moe",
            mode="native",
            packages=_cuda_stack_packages("step-5-preview", require_flashinfer=True),
            allowed_executed_providers=(
                "vllm_fused",
                "vllm_modular_flashinfer_cutlass",
                "vllm_modular_deepgemm",
                "vllm_modular_triton",
                "vllm_step5_native_routed_experts",
                "FLASHINFER_CUTLASS",
                "DEEPGEMM",
                "TRITON",
            ),
            allowed_instrumentation_kinds=("none", "cuda_event_hooks"),
        ),
    ])

    # Non-admissible memory-estimation surrogate contracts for linear_op & moe
    for version_label in SUPPORTED_VLLM_VERSIONS:
        for op_family in ("linear_op", "moe"):
            entries.append(
                RuntimeOperationContract(
                    vllm_version_label=version_label,
                    platform="cuda",
                    op_family=op_family,
                    mode="memory_estimation",
                    packages=_cuda_stack_packages(
                        version_label, require_flashinfer=False, require_triton=False
                    ),
                    allowed_executed_providers=("memory_estimation_surrogate",),
                    admissible_for_timing=False,
                    requires_declared_instrumentation=True,
                    allowed_instrumentation_kinds=("memory_probe",),
                    blocked_reason="memory_estimation_surrogate is reserved for non-KV memory estimation and is non-admissible for timing",
                )
            )
    for op_family in ("linear_op", "moe"):
        entries.append(
            RuntimeOperationContract(
                vllm_version_label="v0.10.2",
                platform="rocm",
                op_family=op_family,
                mode="memory_estimation",
                packages=_rocm_stack_packages("v0.10.2", require_aiter=False),
                allowed_executed_providers=("memory_estimation_surrogate",),
                admissible_for_timing=False,
                requires_declared_instrumentation=True,
                allowed_instrumentation_kinds=("memory_probe",),
                blocked_reason="memory_estimation_surrogate is reserved for non-KV memory estimation and is non-admissible for timing",
            )
        )

    for op_family in ("linear_op", "moe"):
        entries.append(
            RuntimeOperationContract(
                vllm_version_label="v0.28.0",
                platform="cpu",
                op_family=op_family,
                mode="offline_replay",
                packages=(),
                allowed_executed_providers=("profiling_table_merge",),
                allowed_instrumentation_kinds=("none", "cuda_event_hooks"),
            )
        )

    # 3. Attention (dense/GQA standalone, ROCm, MLA offline log import, fail-closed v0.28.0 CUDA)
    entries.extend([
        RuntimeOperationContract(
            vllm_version_label="v0.10.2",
            platform="cuda",
            op_family="attention",
            mode="standalone",
            packages=_cuda_stack_packages("v0.10.2", require_flashinfer=True),
            allowed_executed_providers=("standalone_flashinfer", "FLASHINFER"),
            admissible_for_timing=True,
            allowed_instrumentation_kinds=("none", "cuda_event_hooks"),
            requires_standalone_stamp=True,
        ),
        RuntimeOperationContract(
            vllm_version_label="v0.10.2",
            platform="rocm",
            op_family="attention",
            mode="standalone",
            packages=_rocm_stack_packages("v0.10.2", require_aiter=False),
            allowed_executed_providers=("standalone_vllm_rocm", "vllm_rocm", "VLLM_ROCM"),
            admissible_for_timing=True,
            allowed_instrumentation_kinds=("none", "cuda_event_hooks"),
            requires_standalone_stamp=True,
        ),
        RuntimeOperationContract(
            vllm_version_label="v0.28.0",
            platform="cuda",
            op_family="attention",
            mode="standalone",
            packages=_cuda_stack_packages("v0.28.0", require_flashinfer=True),
            allowed_executed_providers=(),
            admissible_for_timing=False,
            allowed_instrumentation_kinds=("diagnostic_quarantine",),
            requires_standalone_stamp=True,
            blocked_reason=(
                "v0.28.0 CUDA dense/GQA attention is fail-closed before Wave 3 Ticket 19; "
                "standalone envelopes cannot reopen v0.28.0 CUDA dense/GQA timing."
            ),
        ),
        RuntimeOperationContract(
            vllm_version_label="v0.28.0",
            platform="cuda",
            op_family="attention",
            mode="native",
            packages=_cuda_stack_packages("v0.28.0", require_flashinfer=True),
            allowed_executed_providers=("vllm_native_attention",),
            admissible_for_timing=False,
            allowed_instrumentation_kinds=("cuda_event_hooks", "module_hooks"),
            blocked_reason="v0.28.0 CUDA dense/GQA native attention awaits Wave 3 Ticket 19 qualification",
        ),
        RuntimeOperationContract(
            vllm_version_label="v0.10.2",
            platform="cpu",
            op_family="attention",
            mode="offline_replay",
            packages=(),
            allowed_executed_providers=("vllm_mla_cuda_op_log", "FLASHINFER_MLA"),
            admissible_for_timing=True,
            requires_declared_instrumentation=False,
            allowed_instrumentation_kinds=("none", "cuda_event_hooks"),
        ),
        RuntimeOperationContract(
            vllm_version_label="v0.28.0",
            platform="cpu",
            op_family="attention",
            mode="offline_replay",
            packages=(),
            allowed_executed_providers=("vllm_mla_cuda_op_log", "FLASHINFER_MLA", "profiling_table_merge"),
            admissible_for_timing=True,
            requires_declared_instrumentation=False,
            allowed_instrumentation_kinds=("none", "cuda_event_hooks"),
        ),
    ])

    # 4. Specialized Attention Families
    entries.extend([
        RuntimeOperationContract(
            vllm_version_label="v0.28.0",
            platform="cuda",
            op_family="dsa_attention",
            mode="native",
            packages=_cuda_stack_packages("v0.28.0", require_flashinfer=True),
            allowed_executed_providers=("vllm_dsa_native",),
            admissible_for_timing=True,
            requires_declared_instrumentation=True,
            allowed_instrumentation_kinds=("module_hooks", "cuda_event_hooks"),
        ),
        RuntimeOperationContract(
            vllm_version_label="v0.28.0",
            platform="cuda",
            op_family="dsa_attention",
            mode="standalone",
            packages=_cuda_stack_packages("v0.28.0", require_flashinfer=True),
            allowed_executed_providers=("standalone_dsa_full_dummy", "vllm_dsa_full_dummy"),
            admissible_for_timing=True,
            requires_declared_instrumentation=True,
            allowed_instrumentation_kinds=("module_hooks", "cuda_event_hooks"),
            requires_standalone_stamp=True,
        ),
        RuntimeOperationContract(
            vllm_version_label="v0.28.0",
            platform="cpu",
            op_family="dsa_attention",
            mode="offline_replay",
            packages=(),
            allowed_executed_providers=("dsa_aggregate",),
            admissible_for_timing=True,
            allowed_instrumentation_kinds=("none", "module_hooks", "cuda_event_hooks"),
        ),
        RuntimeOperationContract(
            vllm_version_label="v0.28.0",
            platform="cuda",
            op_family="dsv4_attention",
            mode="native",
            packages=_cuda_stack_packages("v0.28.0", require_flashinfer=True),
            allowed_executed_providers=("vllm_dsv4_eager",),
            admissible_for_timing=True,
            requires_declared_instrumentation=True,
            allowed_instrumentation_kinds=("module_hooks", "cuda_event_hooks"),
        ),
        RuntimeOperationContract(
            vllm_version_label="v0.28.0",
            platform="cuda",
            op_family="dsv4_attention",
            mode="graph_replay",
            packages=_cuda_stack_packages("v0.28.0", require_flashinfer=True),
            allowed_executed_providers=("vllm_dsv4_graph_replay",),
            admissible_for_timing=True,
            requires_declared_instrumentation=True,
            allowed_instrumentation_kinds=("graph_replay_hooks",),
        ),
        RuntimeOperationContract(
            vllm_version_label="v0.28.0",
            platform="cpu",
            op_family="dsv4_attention",
            mode="offline_replay",
            packages=(),
            allowed_executed_providers=("dsv4_aggregate",),
            admissible_for_timing=True,
            allowed_instrumentation_kinds=("none", "module_hooks", "cuda_event_hooks", "graph_replay_hooks"),
        ),
        RuntimeOperationContract(
            vllm_version_label="step-5-preview",
            platform="cuda",
            op_family="step5_attention",
            mode="native",
            packages=_cuda_stack_packages("step-5-preview", require_flashinfer=True),
            allowed_executed_providers=("vllm_step5_attention",),
            admissible_for_timing=True,
            requires_declared_instrumentation=True,
            allowed_instrumentation_kinds=("module_hooks", "cuda_event_hooks"),
        ),
        RuntimeOperationContract(
            vllm_version_label="v0.10.2",
            platform="rocm",
            op_family="gdn_attention",
            mode="native",
            packages=_rocm_stack_packages("v0.10.2", require_aiter=True),
            allowed_executed_providers=("vllm_rocm_aiter_triton_dispatch", "vllm_rocm_standard_dispatch"),
            admissible_for_timing=True,
            allowed_instrumentation_kinds=("none", "cuda_event_hooks"),
        ),
    ])

    # 5. Collectives & NIXL KV Read
    entries.extend([
        RuntimeOperationContract(
            vllm_version_label="v0.10.2",
            platform="cuda",
            op_family="collectives",
            mode="native",
            packages=_cuda_stack_packages("v0.10.2", require_flashinfer=False),
            allowed_executed_providers=("nccl", "torch_distributed_nccl", "custom_all_reduce"),
            allowed_instrumentation_kinds=("none", "collective_observer"),
        ),
        RuntimeOperationContract(
            vllm_version_label="v0.10.2",
            platform="rocm",
            op_family="collectives",
            mode="native",
            packages=_rocm_stack_packages("v0.10.2", require_aiter=False),
            allowed_executed_providers=("rccl", "torch_distributed_rccl"),
            allowed_instrumentation_kinds=("none", "collective_observer"),
        ),
    ])
    for label in ("v0.28.0", "step-5-preview"):
        entries.extend([
            RuntimeOperationContract(
                vllm_version_label=label,
                platform="cuda",
                op_family="collectives",
                mode="native",
                packages=_cuda_stack_packages(label, require_flashinfer=True),
                allowed_executed_providers=(
                    "vllm_group_coordinator",
                    "nccl",
                    "flashinfer_trtllm",
                    "symmetric_memory",
                    "custom_all_reduce",
                    "host_gloo",
                    "step5_decode_sequence",
                ),
                allowed_instrumentation_kinds=("none", "collective_observer"),
            ),
            RuntimeOperationContract(
                vllm_version_label=label,
                platform="cuda",
                op_family="nixl_kv_read",
                mode="native",
                packages=_cuda_stack_packages(label, require_flashinfer=True),
                allowed_executed_providers=("vllm_nixl_kv_read", "nixl_ucx"),
                allowed_instrumentation_kinds=("none",),
            ),
            RuntimeOperationContract(
                vllm_version_label=label,
                platform="cpu",
                op_family="nixl_kv_read",
                mode="offline_replay",
                packages=(),
                allowed_executed_providers=("nixl_read_profile_log_reduction",),
                allowed_instrumentation_kinds=("none", "cpu_probe"),
            ),
        ])
    for label in SUPPORTED_VLLM_VERSIONS:
        entries.append(
            RuntimeOperationContract(
                vllm_version_label=label,
                platform="cpu",
                op_family="collectives",
                mode="offline_replay",
                packages=(),
                allowed_executed_providers=("collectives_resummarize", "profiling_table_merge"),
                allowed_instrumentation_kinds=("none", "collective_observer"),
            )
        )

    # 6. Kernel Gap, Engine Step Ops, CPU Overhead, PP Stage Boundary
    for label in SUPPORTED_VLLM_VERSIONS:
        entries.extend([
            RuntimeOperationContract(
                vllm_version_label=label,
                platform="cuda",
                op_family="kernel_gap",
                mode="native",
                packages=_cuda_stack_packages(label, require_flashinfer=False),
                allowed_executed_providers=("vllm_kernel_gap_eager",),
                allowed_instrumentation_kinds=("none", "cuda_event_hooks"),
            ),
            RuntimeOperationContract(
                vllm_version_label=label,
                platform="cuda",
                op_family="kernel_gap",
                mode="graph_replay",
                packages=_cuda_stack_packages(label, require_flashinfer=False),
                allowed_executed_providers=("vllm_kernel_gap_cuda_graph",),
                allowed_instrumentation_kinds=("none", "graph_replay_hooks"),
            ),
            RuntimeOperationContract(
                vllm_version_label=label,
                platform="cpu",
                op_family="cpu_overhead",
                mode="offline_replay",
                packages=(),
                allowed_executed_providers=("vllm_cpu_probe", "vllm_cpu_replay"),
                requires_declared_instrumentation=True,
                allowed_instrumentation_kinds=("cpu_probe",),
            ),
            RuntimeOperationContract(
                vllm_version_label=label,
                platform="cpu",
                op_family="cpu_overhead",
                mode="native",
                packages=(),
                allowed_executed_providers=("sarathi",),
                allowed_instrumentation_kinds=("none",),
            ),
            RuntimeOperationContract(
                vllm_version_label=label,
                platform="cpu",
                op_family="pp_stage_boundary",
                mode="offline_replay",
                packages=(),
                allowed_executed_providers=("pp_stage_boundary_materialize",),
                allowed_instrumentation_kinds=("none", "cpu_probe"),
            ),
        ])

    entries.extend([
        RuntimeOperationContract(
            vllm_version_label="v0.28.0",
            platform="cuda",
            op_family="engine_step_ops",
            mode="native",
            packages=_cuda_stack_packages("v0.28.0", require_flashinfer=False),
            allowed_executed_providers=("vllm_dsv4_kv_cache_blocks",),
            allowed_instrumentation_kinds=("none", "cuda_event_hooks"),
        ),
        RuntimeOperationContract(
            vllm_version_label="v0.28.0",
            platform="cpu",
            op_family="engine_step_ops",
            mode="offline_replay",
            packages=(),
            allowed_executed_providers=("dsv4_tables_reduction",),
            allowed_instrumentation_kinds=("none", "cuda_event_hooks"),
        ),
        RuntimeOperationContract(
            vllm_version_label="v0.28.0",
            platform="cpu",
            op_family="kernel_gap",
            mode="offline_replay",
            packages=(),
            allowed_executed_providers=("dsv4_replay_gaps_reduction", "profiling_table_merge"),
            allowed_instrumentation_kinds=("none", "graph_replay_hooks", "cuda_event_hooks"),
        ),
    ])

    table: dict[tuple[str, str, str, str], RuntimeOperationContract] = {}
    for entry in entries:
        if entry.key in table:
            raise AssertionError(f"Duplicate RuntimeOperationContract key: {entry.key!r}")
        table[entry.key] = entry
    return table


OPERATION_CONTRACTS: Mapping[tuple[str, str, str, str], RuntimeOperationContract] = (
    _build_operation_contracts()
)


def get_operation_contract(
    vllm_version_label: str,
    platform: str,
    op_family: str,
    mode: str,
) -> RuntimeOperationContract:
    """Return the ``RuntimeOperationContract`` for ``(vllm_version, platform, op_family, mode)``."""
    key = (vllm_version_label, platform, op_family, mode)
    contract = OPERATION_CONTRACTS.get(key)
    if contract is None:
        raise ProvenanceContractError(
            f"Unsupported profiling runtime contract {key!r}"
        )
    return contract


def _lookup_package_version(
    runtime_versions: Mapping[str, str | None],
    req: PackageRequirement,
) -> str | None:
    for name in (req.package_name, *req.aliases):
        value = runtime_versions.get(name)
        if value is not None:
            return value
    return None


def validate_declared_instrumentation(
    declared: DeclaredInstrumentation | Mapping[str, Any] | None,
    *,
    allowed_kinds: tuple[str, ...] = INSTRUMENTATION_KINDS,
    requires_declared: bool = False,
    require_admissible_for_timing: bool = True,
) -> DeclaredInstrumentation:
    """Validate a ``declared_instrumentation`` slot against contract constraints."""
    if declared is None:
        if requires_declared:
            raise ProvenanceContractError("declared_instrumentation is required for this mode/provider")
        normalized = DeclaredInstrumentation(kind="none")
    elif isinstance(declared, DeclaredInstrumentation):
        normalized = declared
    else:
        normalized = DeclaredInstrumentation.from_dict(declared)

    if normalized.kind not in allowed_kinds:
        raise ProvenanceContractError(
            f"declared_instrumentation.kind={normalized.kind!r} is not allowed; "
            f"expected one of {allowed_kinds}"
        )
    if requires_declared and normalized.kind == "none":
        raise ProvenanceContractError(
            "declared_instrumentation.kind='none' cannot satisfy requires_declared_instrumentation=True"
        )
    if require_admissible_for_timing and not normalized.admissible_for_timing:
        raise ProvenanceContractError(
            f"declared_instrumentation.kind={normalized.kind!r} is non-admissible for timing"
        )
    return normalized


def validate_standalone_stamp(
    *,
    vllm_version_label: str,
    op_family: str,
    mode: str,
    executed_provider: str,
    standalone_stamp: str | None,
    require_timing_admissible: bool = True,
) -> str | None:
    """Validate ``standalone_*`` kernel provenance stamps on standalone/v0.28.0+ runs."""
    is_standalone = mode == "standalone" or executed_provider.startswith(STANDALONE_STAMP_PREFIX)
    if not is_standalone:
        if standalone_stamp is not None:
            raise ProvenanceContractError(
                f"Non-standalone run ({mode}, {executed_provider!r}) cannot carry standalone_stamp={standalone_stamp!r}"
            )
        return None

    if vllm_version_label in ("v0.28.0", "step-5-preview"):
        if not isinstance(standalone_stamp, str) or not standalone_stamp.startswith(STANDALONE_STAMP_PREFIX):
            raise ProvenanceContractError(
                f"Standalone {vllm_version_label} artifact must carry a 'standalone_*' stamp, got {standalone_stamp!r}"
            )
    elif standalone_stamp is not None and not standalone_stamp.startswith(STANDALONE_STAMP_PREFIX):
        raise ProvenanceContractError(
            f"standalone_stamp must start with 'standalone_', got {standalone_stamp!r}"
        )

    if (
        require_timing_admissible
        and vllm_version_label in ("v0.28.0", "step-5-preview")
        and op_family == "attention"
    ):
        raise ProvenanceContractError(
            f"Standalone {vllm_version_label} dense/GQA attention is non-admissible for timing"
        )
    return standalone_stamp


def validate_runtime_contract(
    *,
    vllm_version_label: str,
    platform: str,
    op_family: str,
    mode: str,
    runtime_versions: Mapping[str, str | None],
    executed_provider: str,
    declared_instrumentation: DeclaredInstrumentation | Mapping[str, Any] | None = None,
    standalone_stamp: str | None = None,
    require_timing_admissible: bool = True,
) -> RuntimeOperationContract:
    """Validate dependency bounds, ``executed_provider``, instrumentation, and stamps."""
    if not isinstance(executed_provider, str) or not executed_provider.strip():
        raise ProvenanceContractError("executed_provider must be a non-empty string")
    if executed_provider in BANNED_SURROGATE_PROVIDERS:
        raise ProvenanceContractError(
            f"executed_provider={executed_provider!r} is banned across all profiling paths"
        )
    if require_timing_admissible and executed_provider in NON_ADMISSIBLE_TIMING_PROVIDERS:
        raise ProvenanceContractError(
            f"executed_provider={executed_provider!r} is non-admissible for timing"
        )

    contract = get_operation_contract(vllm_version_label, platform, op_family, mode)
    if require_timing_admissible and not contract.admissible_for_timing:
        raise ProvenanceContractError(
            contract.blocked_reason
            or f"Contract {contract.key!r} is not admissible for timing"
        )
    if executed_provider not in contract.allowed_executed_providers:
        raise ProvenanceContractError(
            f"executed_provider={executed_provider!r} is not allowed for {contract.key!r}; "
            f"allowed: {contract.allowed_executed_providers}"
        )

    if not isinstance(runtime_versions, Mapping):
        raise ProvenanceContractError("runtime_versions must be a mapping")
    for req in contract.packages:
        installed = _lookup_package_version(runtime_versions, req)
        if installed is None:
            if req.required:
                raise ProvenanceContractError(
                    f"Missing required runtime package {req.package_name!r} for {contract.key!r}"
                )
            continue
        if req.package_name == "vllm":
            validate_vllm_version(vllm_version_label, installed)
        else:
            try:
                parse_version(installed)
            except InvalidVersion as exc:
                raise ProvenanceContractError(
                    f"Runtime package {req.package_name!r} has invalid PEP-440 version {installed!r}"
                ) from exc
            if req.bound is not None and not req.bound.matches(installed):
                raise ProvenanceContractError(
                    f"Runtime package {req.package_name}={installed!r} violates bound "
                    f"{req.bound.describe()} for {contract.key!r}"
                )

    if platform == "rocm" and op_family == "moe" and executed_provider == "vllm_aiter_mxfp4":
        if _lookup_package_version(runtime_versions, PackageRequirement("amd-aiter", aliases=("aiter",))) is None:
            raise ProvenanceContractError(
                "executed_provider='vllm_aiter_mxfp4' on ROCm requires installed 'amd-aiter'"
            )

    validate_declared_instrumentation(
        declared_instrumentation,
        allowed_kinds=contract.allowed_instrumentation_kinds,
        requires_declared=contract.requires_declared_instrumentation,
        require_admissible_for_timing=require_timing_admissible,
    )
    validate_standalone_stamp(
        vllm_version_label=vllm_version_label,
        op_family=op_family,
        mode=mode,
        executed_provider=executed_provider,
        standalone_stamp=standalone_stamp,
        require_timing_admissible=require_timing_admissible,
    )
    return contract


def validate_participant_receipts(
    receipts: tuple[ParticipantReceipt, ...] | list[ParticipantReceipt],
    topology: LaunchTopology,
    *,
    expected_vllm_version_label: str,
    expected_platform: str,
    expected_op_family: str,
    expected_mode: str,
    require_timing_admissible: bool = True,
    allow_mixed_providers: bool = False,
    allow_shared_device_uuid: bool = False,
) -> None:
    """Verify every participating physical rank independently attested the same valid runtime."""
    if not receipts:
        raise ProvenanceContractError("participant_receipts must be non-empty")

    expected_ranks = topology.resolved_expected_ranks
    seen_global_ranks: set[int] = set()
    seen_local_keys: set[tuple[str, str | None, int]] = set()
    seen_device_uuids: dict[tuple[str, str], int] = {}
    baseline_versions: dict[str, str | None] | None = None
    baseline_provider: str | None = None
    baseline_instr: dict[str, Any] | None = None

    for receipt in receipts:
        if not isinstance(receipt, ParticipantReceipt):
            raise ProvenanceContractError("Each participant receipt must be a ParticipantReceipt")
        if receipt.global_rank >= topology.world_size:
            raise ProvenanceContractError(
                f"Participant global_rank={receipt.global_rank} out of bounds for world_size={topology.world_size}"
            )
        if receipt.global_rank in seen_global_ranks:
            raise ProvenanceContractError(
                f"Duplicate participant receipt for global_rank={receipt.global_rank}"
            )
        seen_global_ranks.add(receipt.global_rank)

        local_key = (receipt.node_id, receipt.instance_id, receipt.local_rank)
        if local_key in seen_local_keys:
            raise ProvenanceContractError(
                f"Duplicate instance-local rank receipt {local_key!r}; "
                "instance-local RANK substitution is forbidden"
            )
        seen_local_keys.add(local_key)

        if (
            receipt.device_uuid is not None
            and not allow_shared_device_uuid
            and topology.world_size > 1
            and not topology.logical_tp_emulation
        ):
            dev_key = (receipt.node_id, receipt.device_uuid)
            prev_rank = seen_device_uuids.get(dev_key)
            if prev_rank is not None:
                raise ProvenanceContractError(
                    f"Participant global_rank={receipt.global_rank} shares device_uuid="
                    f"{receipt.device_uuid!r} on node {receipt.node_id!r} with rank {prev_rank}"
                )
            seen_device_uuids[dev_key] = receipt.global_rank

        if receipt.vllm_version_label != expected_vllm_version_label:
            raise ProvenanceContractError(
                f"Rank {receipt.global_rank} vllm_version_label={receipt.vllm_version_label!r} "
                f"differs from expected {expected_vllm_version_label!r}"
            )
        try:
            validate_vllm_version(expected_vllm_version_label, receipt.installed_vllm_version)
            validate_runtime_contract(
                vllm_version_label=expected_vllm_version_label,
                platform=expected_platform,
                op_family=expected_op_family,
                mode=expected_mode,
                runtime_versions=receipt.runtime_versions,
                executed_provider=receipt.executed_provider,
                declared_instrumentation=receipt.declared_instrumentation,
                standalone_stamp=(
                    receipt.standalone_stamp
                    if receipt.standalone_stamp is not None
                    else (
                        receipt.executed_provider
                        if receipt.executed_provider.startswith(STANDALONE_STAMP_PREFIX)
                        else None
                    )
                ),
                require_timing_admissible=require_timing_admissible,
            )
        except ProvenanceContractError as exc:
            raise ProvenanceContractError(
                f"Rank {receipt.global_rank} attestation failed: {exc}"
            ) from exc

        if expected_platform != "cpu":
            vllm_in_map = receipt.runtime_versions.get("vllm")
            if vllm_in_map is not None and vllm_in_map != receipt.installed_vllm_version:
                raise ProvenanceContractError(
                    f"Rank {receipt.global_rank} runtime_versions['vllm']={vllm_in_map!r} "
                    f"disagrees with installed_vllm_version={receipt.installed_vllm_version!r}"
                )

        normalized_versions = dict(receipt.runtime_versions)
        normalized_instr = receipt.declared_instrumentation.to_dict()
        if baseline_versions is None:
            baseline_versions = normalized_versions
            baseline_provider = receipt.executed_provider
            baseline_instr = normalized_instr
        else:
            if normalized_versions != baseline_versions:
                raise ProvenanceContractError(
                    f"Rank {receipt.global_rank} runtime_versions differ from rank 0"
                )
            if not allow_mixed_providers and receipt.executed_provider != baseline_provider:
                raise ProvenanceContractError(
                    f"Rank {receipt.global_rank} executed_provider={receipt.executed_provider!r} "
                    f"differs from rank 0 {baseline_provider!r}"
                )
            if normalized_instr != baseline_instr:
                raise ProvenanceContractError(
                    f"Rank {receipt.global_rank} declared_instrumentation differs from rank 0"
                )

    missing_ranks = sorted(set(expected_ranks) - seen_global_ranks)
    if missing_ranks:
        raise ProvenanceContractError(
            f"Missing participant receipts for ranks {missing_ranks}; "
            "driver-only results[0] attestation is insufficient"
        )
    unexpected_ranks = sorted(seen_global_ranks - set(expected_ranks))
    if unexpected_ranks:
        raise ProvenanceContractError(
            f"Unexpected participant receipts for ranks {unexpected_ranks}"
        )


__all__ = [
    "BANNED_SURROGATE_PROVIDERS",
    "CONTAINER_PROBE_ASSIGNMENTS",
    "ContainerProbeAssignment",
    "DeclaredInstrumentation",
    "EXECUTION_MODES",
    "INSTRUMENTATION_KINDS",
    "LAUNCH_TOPOLOGIES",
    "LaunchTopology",
    "NON_ADMISSIBLE_INSTRUMENTATION_KINDS",
    "NON_ADMISSIBLE_TIMING_PROVIDERS",
    "OPERATION_CONTRACTS",
    "OP_FAMILIES",
    "PackageRequirement",
    "ParticipantReceipt",
    "ProvenanceContractError",
    "RuntimeOperationContract",
    "STANDALONE_STAMP_PREFIX",
    "SUPPORTED_PLATFORMS",
    "SUPPORTED_VLLM_VERSIONS",
    "VLLM_INSTALLED_VERSIONS",
    "WORKER_KINDS",
    "get_container_probe_assignments",
    "get_operation_contract",
    "validate_declared_instrumentation",
    "validate_participant_receipts",
    "validate_runtime_contract",
    "validate_standalone_stamp",
    "validate_vllm_version",
]
