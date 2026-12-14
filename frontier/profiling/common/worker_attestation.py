"""Worker-process runtime attestation, receipt validation, and quarantine output helpers.

This module implements Q1=B per-worker-process runtime attestation outside timed
measurement spans, physical launcher rank capture, unconditional ``provenance.v2``
sidecar emission, and fail-closed ``--allow_unverified_runtime`` quarantine.

Keep top-level imports free of heavy GPU/simulator-only packages (``torch``,
``vllm``, ``ray``, ``pandas``, ``sklearn``, ``fasteners``) so pure-CPU planning
commands (``--dry_run``, ``plan``, ``--list-cases``) remain lightweight.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import os
from pathlib import Path
import socket
import sys
from typing import Any, Iterable, Mapping, Sequence

from frontier.config.vllm_versions import VLLM_VERSIONS
from frontier.profiling.common import runtime_identity
from frontier.profiling.common.runtime_identity import (
    PLACEHOLDER_REVISION_WORDS,
    validate_source_revision_token,
)
from frontier.provenance.contract import (
    DeclaredInstrumentation,
    LaunchTopology,
    ParticipantReceipt,
    ProvenanceContractError,
    STANDALONE_STAMP_PREFIX,
    VLLM_INSTALLED_VERSIONS,
    validate_participant_receipts,
    validate_runtime_contract,
    validate_vllm_version,
)
from frontier.provenance.envelope import (
    ArtifactDigest,
    ProvenanceEnvelopeError,
    ProvenanceEnvelopeV2,
    ReplayParentRef,
    embed_v2_in_v1_sidecar,
    file_sha256,
    validate_provenance_envelope,
)
from frontier.provenance.generation import atomic_write_json

REPO_ROOT = Path(__file__).resolve().parents[3]
OFFICIAL_PROFILING_VLLM_ROOT = (REPO_ROOT / "data" / "profiling" / "vllm").resolve()


def parse_source_revision_arg(value: str) -> str:
    """Argparse type validator rejecting placeholder tokens for ``--source_revision``."""
    import argparse

    try:
        return validate_source_revision_token(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def detect_platform(torch_module: Any = None, *, force_cpu: bool = False) -> str:
    """Return ``'cpu'``, ``'rocm'``, or ``'cuda'`` for the active worker."""
    if force_cpu:
        return "cpu"
    if torch_module is None:
        blocked, torch_module = runtime_identity._probe_optional_import("torch")
        if blocked or torch_module is None:
            return "cpu"
    version_obj = getattr(torch_module, "version", None)
    if getattr(version_obj, "hip", None):
        return "rocm"
    return "cuda"


def _parse_env_nonneg_int(env: Mapping[str, str], name: str, default: int = 0) -> int:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = int(raw)
    except ValueError as exc:
        raise ProvenanceContractError(
            f"Environment variable {name}={raw!r} must be a non-negative integer"
        ) from exc
    if parsed < 0:
        raise ProvenanceContractError(
            f"Environment variable {name}={parsed} must be non-negative"
        )
    return parsed


def capture_physical_launcher_identity(
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Capture physical launcher rank/local_rank/world_size before any env mutation."""
    source = os.environ if env is None else env
    global_rank = _parse_env_nonneg_int(source, "RANK", 0)
    local_rank = _parse_env_nonneg_int(source, "LOCAL_RANK", global_rank)
    if "NODE_RANK" in source:
        node_rank = _parse_env_nonneg_int(source, "NODE_RANK", 0)
    else:
        node_rank = _parse_env_nonneg_int(source, "GROUP_RANK", 0)
    world_size = _parse_env_nonneg_int(source, "WORLD_SIZE", 1)
    if world_size <= 0:
        raise ProvenanceContractError(
            f"Environment variable WORLD_SIZE={world_size} must be positive"
        )
    node_id = (
        source.get("NODE_NAME")
        or source.get("SLURMD_NODENAME")
        or source.get("HOSTNAME")
        or socket.gethostname()
        or "localhost"
    )
    return {
        "global_rank": global_rank,
        "local_rank": local_rank,
        "node_rank": node_rank,
        "world_size": world_size,
        "node_id": str(node_id).strip() or "localhost",
        "pid": os.getpid(),
    }


def resolve_ray_node_id() -> str | None:
    """Return initialized Ray worker node IP when running inside Ray, else ``None``."""
    ray_mod = sys.modules.get("ray")
    if ray_mod is None:
        return None
    try:
        is_initialized = getattr(ray_mod, "is_initialized", None)
        if callable(is_initialized) and not is_initialized():
            return None
        get_ip = getattr(getattr(ray_mod, "util", None), "get_node_ip_address", None)
        if callable(get_ip):
            node_ip = str(get_ip() or "").strip()
            return node_ip or None
    except Exception:
        return None
    return None


def resolve_torch_rpc_worker_ranks(
    worker: Any,
    torch_module: Any,
    *,
    worker_kind: str | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[int, int | None, int | None, str]:
    """Resolve ``(world_size, global_rank, local_rank, worker_kind)`` for ``collective_rpc`` workers.

    Propagates ``worker.local_rank`` when present. When ``worker.local_rank`` is ``None`` and
    ``LOCAL_RANK`` is unset in a multi-rank non-``torchrun`` worker (``world_size > 1`` and
    ``global_rank is not None``), falls back to ``int(global_rank)`` instead of env ``RANK=0``.
    Explicit ``LOCAL_RANK`` env values and explicit duplicate ``worker.local_rank`` are preserved
    so downstream ``validate_participant_receipts`` continues to fail closed on duplicates.
    """
    dist = getattr(torch_module, "distributed", None)
    if dist is not None and dist.is_available() and dist.is_initialized():
        world_size = int(dist.get_world_size())
        global_rank: int | None = int(dist.get_rank())
    else:
        world_size = int(
            getattr(getattr(worker, "parallel_config", None), "world_size", 1) or 1
        )
        raw_rank = getattr(worker, "rank", None)
        global_rank = None if raw_rank is None else int(raw_rank)
    resolved_worker_kind = worker_kind or ("ray_actor" if world_size > 1 else "driver")
    local_rank_raw = getattr(worker, "local_rank", None)
    if local_rank_raw is not None:
        local_rank: int | None = int(local_rank_raw)
    else:
        source = os.environ if env is None else env
        if str(source.get("LOCAL_RANK", "")).strip():
            local_rank = None
        elif world_size > 1 and global_rank is not None:
            local_rank = int(global_rank)
        else:
            local_rank = None
    return world_size, global_rank, local_rank, resolved_worker_kind


def _extract_device_identity(
    *,
    platform: str,
    torch_module: Any,
    device_name: str | None,
    device_capability: str | None,
    device_uuid: str | None,
) -> tuple[str, str | None, str | None]:
    if platform == "cpu":
        resolved_name = device_name or socket.gethostname() or "cpu"
        return resolved_name, device_capability, device_uuid
    if device_name is not None:
        resolved_uuid = (
            device_uuid
            if device_uuid is not None
            else runtime_identity.collect_device_uuid(torch_module)
        )
        return device_name, device_capability, resolved_uuid
    try:
        measured_name, measured_cap = runtime_identity.collect_device_identity()
    except Exception as exc:
        raise ProvenanceContractError(
            f"Unable to read GPU device identity on {platform!r} worker: {exc}"
        ) from exc
    resolved_cap = device_capability if device_capability is not None else measured_cap
    resolved_uuid = (
        device_uuid
        if device_uuid is not None
        else runtime_identity.collect_device_uuid(torch_module)
    )
    return measured_name, resolved_cap, resolved_uuid


def normalize_declared_instrumentation(
    declared: DeclaredInstrumentation | Mapping[str, Any] | None,
) -> DeclaredInstrumentation:
    if declared is None:
        return DeclaredInstrumentation(kind="none")
    if isinstance(declared, DeclaredInstrumentation):
        return declared
    return DeclaredInstrumentation.from_dict(declared)


def attest_worker_runtime(
    *,
    vllm_version_label: str,
    op_family: str,
    mode: str,
    executed_provider: str,
    declared_instrumentation: DeclaredInstrumentation | Mapping[str, Any] | None = None,
    standalone_stamp: str | None = None,
    worker_kind: str = "driver",
    global_rank: int | None = None,
    local_rank: int | None = None,
    node_rank: int | None = None,
    node_id: str | None = None,
    instance_id: str | None = None,
    platform: str | None = None,
    torch_module: Any = None,
    runtime_versions: Mapping[str, str | None] | None = None,
    device_name: str | None = None,
    device_capability: str | None = None,
    device_uuid: str | None = None,
    require_timing_admissible: bool = True,
) -> ParticipantReceipt:
    """Validate and emit one worker-process ``ParticipantReceipt`` outside timed spans."""
    env_identity = capture_physical_launcher_identity()
    resolved_global_rank = (
        env_identity["global_rank"] if global_rank is None else int(global_rank)
    )
    resolved_local_rank = (
        env_identity["local_rank"] if local_rank is None else int(local_rank)
    )
    resolved_node_rank = (
        env_identity["node_rank"] if node_rank is None else int(node_rank)
    )
    if node_id is not None:
        resolved_node_id = str(node_id)
    elif worker_kind == "ray_actor":
        resolved_node_id = resolve_ray_node_id() or env_identity["node_id"]
    else:
        resolved_node_id = env_identity["node_id"]

    resolved_platform = platform or detect_platform(torch_module)
    resolved_versions = (
        dict(runtime_identity.collect_runtime_versions())
        if runtime_versions is None
        else dict(runtime_versions)
    )
    installed_vllm = resolved_versions.get("vllm")
    if not isinstance(installed_vllm, str) or not installed_vllm.strip():
        if resolved_platform == "cpu":
            if vllm_version_label not in VLLM_INSTALLED_VERSIONS:
                raise ProvenanceContractError(
                    f"Unknown vLLM version label {vllm_version_label!r}; valid labels: "
                    f"{', '.join(VLLM_VERSIONS)}"
                )
            installed_vllm = VLLM_INSTALLED_VERSIONS[vllm_version_label]
        else:
            raise ProvenanceContractError(
                f"Missing installed 'vllm' version on {resolved_platform!r} worker for "
                f"requested {vllm_version_label!r}"
            )

    declared = normalize_declared_instrumentation(declared_instrumentation)
    resolved_device_name, resolved_cap, resolved_uuid = _extract_device_identity(
        platform=resolved_platform,
        torch_module=torch_module,
        device_name=device_name,
        device_capability=device_capability,
        device_uuid=device_uuid,
    )
    validate_vllm_version(vllm_version_label, installed_vllm)
    validate_runtime_contract(
        vllm_version_label=vllm_version_label,
        platform=resolved_platform,
        op_family=op_family,
        mode=mode,
        runtime_versions=resolved_versions,
        executed_provider=executed_provider,
        declared_instrumentation=declared,
        standalone_stamp=standalone_stamp,
        require_timing_admissible=require_timing_admissible,
    )
    return ParticipantReceipt(
        global_rank=resolved_global_rank,
        local_rank=resolved_local_rank,
        node_rank=resolved_node_rank,
        node_id=resolved_node_id,
        pid=env_identity["pid"],
        worker_kind=worker_kind,
        device_name=resolved_device_name,
        device_capability=resolved_cap,
        device_uuid=resolved_uuid,
        instance_id=instance_id,
        standalone_stamp=standalone_stamp,
        vllm_version_label=vllm_version_label,
        installed_vllm_version=installed_vllm,
        runtime_versions=resolved_versions,
        executed_provider=executed_provider,
        declared_instrumentation=declared,
    )


def coerce_receipt(item: ParticipantReceipt | Mapping[str, Any]) -> ParticipantReceipt:
    if isinstance(item, ParticipantReceipt):
        return item
    return ParticipantReceipt.from_dict(item)


def collect_rpc_worker_receipts(
    rpc_results: Any,
    *,
    expected_world_size: int | None = None,
    receipt_key: str = "worker_receipt",
) -> tuple[list[Any], tuple[ParticipantReceipt, ...]]:
    """Extract ``ParticipantReceipt`` objects from EVERY ``collective_rpc`` rank.

    Never collapses multi-rank responses to ``results[0]``: missing ranks or any
    entry lacking ``receipt_key`` fails closed with ``ProvenanceContractError``.
    """
    if not isinstance(rpc_results, list) or not rpc_results:
        raise ProvenanceContractError(
            "Expected a non-empty list of per-rank results from collective_rpc"
        )
    if expected_world_size is not None and len(rpc_results) != expected_world_size:
        raise ProvenanceContractError(
            f"Missing participant receipts: expected {expected_world_size} rank responses, "
            f"got {len(rpc_results)}"
        )
    receipts: list[ParticipantReceipt] = []
    for index, entry in enumerate(rpc_results):
        if not isinstance(entry, Mapping) or receipt_key not in entry or entry[receipt_key] is None:
            raise ProvenanceContractError(
                f"Rank index {index} response is missing required {receipt_key!r}"
            )
        receipts.append(coerce_receipt(entry[receipt_key]))
    return rpc_results, tuple(receipts)


def is_official_profiling_output_path(path: str | Path) -> bool:
    """Return True if ``path`` resolves inside ``data/profiling/vllm/``."""
    candidate = Path(path)
    resolved = candidate.resolve(strict=False)
    try:
        if resolved.is_relative_to(OFFICIAL_PROFILING_VLLM_ROOT):
            return True
    except ValueError:
        pass
    parts = resolved.parts
    if any(parts[i : i + 3] == ("data", "profiling", "vllm") for i in range(max(0, len(parts) - 2))):
        return True
    raw_parts = candidate.parts
    return any(
        raw_parts[i : i + 3] == ("data", "profiling", "vllm")
        for i in range(max(0, len(raw_parts) - 2))
    )


def ensure_unverified_runtime_output_allowed(
    output_targets: str | Path | Iterable[str | Path],
    *,
    allow_unverified_runtime: bool,
) -> None:
    """Fail closed when ``--allow_unverified_runtime`` targets ``data/profiling/vllm/``."""
    if not allow_unverified_runtime:
        return
    targets = (
        (output_targets,)
        if isinstance(output_targets, (str, Path))
        else tuple(output_targets)
    )
    for target in targets:
        if is_official_profiling_output_path(target):
            raise ProvenanceContractError(
                "--allow_unverified_runtime is forbidden inside data/profiling/vllm/: "
                f"{str(target)!r}"
            )


def quarantine_output_path(
    target_path: str | Path,
    *,
    default_stem: str = "unverified_run",
) -> Path:
    """Map an intended output directory or artifact file to ``*.unverified_debug.json``."""
    path = Path(target_path)
    if path.name.endswith(".unverified_debug.json"):
        return path
    if path.is_dir() or not path.suffix:
        return path / f"{default_stem}.unverified_debug.json"
    return path.with_name(f"{path.stem}.unverified_debug.json")


def write_unverified_debug_quarantine(
    *,
    target_path: str | Path,
    default_stem: str,
    vllm_version_label: str,
    producer_family: str,
    op_family: str,
    execution_mode: str,
    executed_provider: str | None,
    errors: Sequence[str],
    suppressed_production_paths: Sequence[str | Path] = (),
    runtime_versions: Mapping[str, str | None] | None = None,
    launch_topology: LaunchTopology | None = None,
    participant_receipts: Sequence[ParticipantReceipt | Mapping[str, Any]] = (),
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Write ONLY ``*.unverified_debug.json`` outside ``data/profiling/vllm/``."""
    quarantine_path = quarantine_output_path(target_path, default_stem=default_stem)
    ensure_unverified_runtime_output_allowed(
        (target_path, quarantine_path),
        allow_unverified_runtime=True,
    )
    if not errors:
        raise ProvenanceContractError(
            "Quarantine output requires at least one verification error message"
        )
    normalized_receipts = [
        r.to_dict() if isinstance(r, ParticipantReceipt) else dict(r)
        for r in participant_receipts
    ]
    payload: dict[str, Any] = {
        "quarantined": True,
        "verification_status": "unverified_debug",
        "allow_unverified_runtime": True,
        "vllm_version_label": vllm_version_label,
        "producer_family": producer_family,
        "op_family": op_family,
        "execution_mode": execution_mode,
        "executed_provider": executed_provider,
        "suppressed_production_paths": [str(p) for p in suppressed_production_paths],
        "verification_errors": [str(e) for e in errors],
        "runtime_versions": dict(runtime_versions or {}),
        "launch_topology": launch_topology.to_dict() if launch_topology is not None else None,
        "participant_receipts": normalized_receipts,
        "debug_records": [],
    }
    if extra:
        payload["extra"] = dict(extra)
    atomic_write_json(quarantine_path, payload)
    return quarantine_path


def build_single_process_topology(
    *,
    tp_size: int = 1,
    dp_size: int = 1,
    ep_size: int = 1,
    pp_size: int = 1,
    launcher: str = "single_process",
) -> LaunchTopology:
    """Build a ``LaunchTopology`` preserving explicit Step logical TP emulation."""
    return LaunchTopology(
        launcher=launcher,
        world_size=1,
        nnodes=1,
        nproc_per_node=1,
        tp_size=max(1, int(tp_size)),
        dp_size=max(1, int(dp_size)),
        ep_size=max(1, int(ep_size)),
        pp_size=max(1, int(pp_size)),
        logical_tp_emulation=(launcher == "single_process" and int(tp_size) > 1),
    )


def _artifact_digest_for_path(
    path: Path,
    *,
    base_dir: Path,
    measurement_family: str,
) -> ArtifactDigest:
    try:
        rel = str(path.resolve().relative_to(base_dir.resolve()))
    except ValueError:
        rel = path.name
    row_count: int | None = None
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if header is not None:
                row_count = sum(1 for _ in reader)
    return ArtifactDigest(
        relative_path=rel,
        sha256=file_sha256(path),
        byte_size=path.stat().st_size,
        measurement_family=measurement_family,
        row_count=row_count,
    )


def sidecar_path_for(artifact_path: str | Path) -> Path:
    """Return the canonical ``<stem>_provenance.json`` path beside ``artifact_path``."""
    path = Path(artifact_path)
    return path.with_name(f"{path.stem}_provenance.json")


def write_verified_provenance_sidecar(
    *,
    primary_artifact_path: str | Path,
    artifact_paths: Sequence[str | Path] = (),
    vllm_version_label: str,
    platform: str,
    op_family: str,
    producer_family: str,
    execution_mode: str,
    measurement_family: str,
    launch_topology: LaunchTopology,
    participant_receipts: Sequence[ParticipantReceipt | Mapping[str, Any]],
    device_sku: str,
    model_name: str | None = None,
    model_architecture_profile: str | None = None,
    model_config_sha256: str | None = None,
    quant_signature: str | None = None,
    source_revision: str | None = None,
    standalone_stamp: str | None = None,
    kernel_provenance: str | None = None,
    verification_status: str = "verified",
    is_offline_reduced: bool = False,
    replay_parents: Sequence[ReplayParentRef] = (),
    allow_mixed_providers: bool = False,
    allow_shared_device_uuid: bool = False,
    v1_sidecar: Mapping[str, Any] | None = None,
    sidecar_output_path: str | Path | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> tuple[ProvenanceEnvelopeV2, Path]:
    """Validate worker receipts + runtime contract and atomically write ``_provenance.json``."""
    receipts = tuple(coerce_receipt(r) for r in participant_receipts)
    require_admissible = verification_status == "verified"
    require_worker_contract_admissible = verification_status != "unverified_debug"
    validate_participant_receipts(
        receipts,
        launch_topology,
        expected_vllm_version_label=vllm_version_label,
        expected_platform=platform,
        expected_op_family=op_family,
        expected_mode=execution_mode,
        require_timing_admissible=require_worker_contract_admissible,
        allow_mixed_providers=allow_mixed_providers,
        allow_shared_device_uuid=allow_shared_device_uuid,
    )
    primary = Path(primary_artifact_path)
    all_paths = tuple(Path(p) for p in (artifact_paths or (primary,)))
    digests = tuple(
        _artifact_digest_for_path(
            path,
            base_dir=primary.parent,
            measurement_family=measurement_family,
        )
        for path in all_paths
    )
    primary_digest = next(
        (d.sha256 for d in digests if d.relative_path == primary.name),
        file_sha256(primary),
    )
    first = receipts[0]
    effective_standalone = standalone_stamp
    if effective_standalone is None and (
        execution_mode == "standalone"
        or first.executed_provider.startswith(STANDALONE_STAMP_PREFIX)
    ):
        effective_standalone = first.standalone_stamp
    effective_kernel_prov = kernel_provenance
    if effective_kernel_prov is None and effective_standalone is not None:
        effective_kernel_prov = effective_standalone
    if source_revision is not None:
        validate_source_revision_token(source_revision)

    device_names = tuple(dict.fromkeys(r.device_name for r in receipts))
    observed_nodes = tuple(dict.fromkeys(r.node_id for r in receipts))
    envelope = ProvenanceEnvelopeV2(
        vllm_version_label=vllm_version_label,
        installed_vllm_version=first.installed_vllm_version,
        platform=platform,
        op_family=op_family,
        producer_family=producer_family,
        execution_mode=execution_mode,
        executed_provider=first.executed_provider,
        measurement_family=measurement_family,
        verification_status=(
            "quarantined_debug" if verification_status == "unverified_debug"
            else verification_status
        ),
        runtime_versions=dict(first.runtime_versions),
        declared_instrumentation=first.declared_instrumentation,
        launch_topology=launch_topology,
        participant_receipts=receipts,
        device_sku=str(device_sku),
        device_names=device_names,
        device_capability=first.device_capability,
        model_name=model_name,
        model_architecture_profile=model_architecture_profile,
        model_config_sha256=model_config_sha256,
        quant_signature=quant_signature,
        source_revision=source_revision,
        standalone_stamp=effective_standalone,
        kernel_provenance=effective_kernel_prov,
        artifacts=digests,
        is_offline_reduced=is_offline_reduced,
        replay_parents=tuple(replay_parents),
        observed_nodes=observed_nodes,
        extra_metadata=dict(extra_metadata or {}),
    )
    validate_provenance_envelope(
        envelope,
        require_admissible_for_timing=require_admissible,
        allow_mixed_providers=allow_mixed_providers,
    )

    primary_row_count = next((d.row_count for d in digests if d.sha256 == primary_digest), None)
    base_v1: dict[str, Any] = dict(v1_sidecar) if v1_sidecar is not None else {
        "table": primary.name,
        "sha256": primary_digest,
        **({"rows": primary_row_count} if primary_row_count is not None else {}),
    }
    if "sha256" not in base_v1:
        base_v1["sha256"] = primary_digest
    if "table" not in base_v1:
        base_v1["table"] = primary.name
    if "rows" not in base_v1 and primary_row_count is not None:
        base_v1["rows"] = primary_row_count
    if verification_status == "unverified_debug":
        base_v1["verification_status"] = "unverified_debug"
    sidecar_payload = embed_v2_in_v1_sidecar(base_v1, envelope)
    target_sidecar = (
        Path(sidecar_output_path) if sidecar_output_path is not None else sidecar_path_for(primary)
    )
    atomic_write_json(target_sidecar, sidecar_payload)
    return envelope, target_sidecar


@dataclass
class QuarantineFailure(RuntimeError):
    """Raised internally when a verification error triggers quarantined debug output."""

    errors: tuple[str, ...]
    executed_provider: str | None = None
    runtime_versions: Mapping[str, str | None] | None = None
    launch_topology: LaunchTopology | None = None
    participant_receipts: tuple[ParticipantReceipt, ...] = ()

    def __str__(self) -> str:
        return "; ".join(self.errors)


def resolve_worker_instrumentation(
    profile_method: str | None = None,
    *,
    kind: str | None = None,
    hooks: tuple[str, ...] = (),
) -> DeclaredInstrumentation:
    """Build a ``DeclaredInstrumentation`` matching the active measurement hook surface."""
    if kind is not None:
        return DeclaredInstrumentation(kind=kind, hooks=hooks)
    normalized = str(profile_method or "").strip().lower()
    if normalized in ("cuda_event", "device_event"):
        return DeclaredInstrumentation(kind="cuda_event_hooks", hooks=hooks or ("CudaTimer",))
    if hooks:
        return DeclaredInstrumentation(kind="cuda_event_hooks", hooks=hooks)
    return DeclaredInstrumentation(kind="none")


def run_preflight_version_and_dependency_checks(
    *,
    allow_unverified_runtime: bool,
    target_path: str | Path,
    default_stem: str,
    vllm_version_label: str,
    producer_family: str,
    op_family: str,
    execution_mode: str,
    check_fn,
    executed_provider: str | None = None,
    suppressed_production_paths: Sequence[str | Path] = (),
) -> Path | None:
    """Run ``check_fn()`` (e.g. ``check_vllm_version`` / dependency gate) with quarantine support.

    Returns the written ``*.unverified_debug.json`` path when verification failed and
    ``allow_unverified_runtime`` is True (outside ``data/profiling/vllm/``), else ``None``.
    """
    ensure_unverified_runtime_output_allowed(
        target_path,
        allow_unverified_runtime=allow_unverified_runtime,
    )
    try:
        check_fn()
    except (RuntimeError, ImportError, ProvenanceContractError, ProvenanceEnvelopeError, ValueError) as exc:
        if not allow_unverified_runtime:
            raise
        try:
            versions = runtime_identity.collect_runtime_versions()
        except Exception:
            versions = {}
        return write_unverified_debug_quarantine(
            target_path=target_path,
            default_stem=default_stem,
            vllm_version_label=vllm_version_label,
            producer_family=producer_family,
            op_family=op_family,
            execution_mode=execution_mode,
            executed_provider=executed_provider,
            errors=(str(exc),),
            suppressed_production_paths=suppressed_production_paths,
            runtime_versions=versions,
        )
    return None


def validate_collected_receipts_or_quarantine(
    *,
    allow_unverified_runtime: bool,
    target_path: str | Path,
    default_stem: str,
    vllm_version_label: str,
    platform: str,
    producer_family: str,
    op_family: str,
    execution_mode: str,
    launch_topology: LaunchTopology,
    participant_receipts: Sequence[ParticipantReceipt | Mapping[str, Any]],
    executed_provider: str | None = None,
    suppressed_production_paths: Sequence[str | Path] = (),
    require_timing_admissible: bool = True,
    allow_mixed_providers: bool = False,
    allow_shared_device_uuid: bool = False,
) -> tuple[tuple[ParticipantReceipt, ...], Path | None]:
    """Validate all collected receipts; return ``(receipts, quarantine_path_or_None)``."""
    ensure_unverified_runtime_output_allowed(
        target_path,
        allow_unverified_runtime=allow_unverified_runtime,
    )
    normalized: list[ParticipantReceipt] = []
    conversion_errors: list[str] = []
    for raw in participant_receipts:
        try:
            normalized.append(coerce_receipt(raw))
        except (ProvenanceContractError, ValueError, TypeError) as exc:
            conversion_errors.append(str(exc))

    receipts = tuple(normalized)
    if not conversion_errors:
        try:
            validate_participant_receipts(
                receipts,
                launch_topology,
                expected_vllm_version_label=vllm_version_label,
                expected_platform=platform,
                expected_op_family=op_family,
                expected_mode=execution_mode,
                require_timing_admissible=require_timing_admissible,
                allow_mixed_providers=allow_mixed_providers,
                allow_shared_device_uuid=allow_shared_device_uuid,
            )
            return receipts, None
        except (ProvenanceContractError, ProvenanceEnvelopeError) as exc:
            conversion_errors.append(str(exc))

    if not allow_unverified_runtime:
        raise ProvenanceContractError("; ".join(conversion_errors))

    try:
        versions = (
            dict(receipts[0].runtime_versions)
            if receipts
            else runtime_identity.collect_runtime_versions()
        )
    except Exception:
        versions = {}
    quarantine_path = write_unverified_debug_quarantine(
        target_path=target_path,
        default_stem=default_stem,
        vllm_version_label=vllm_version_label,
        producer_family=producer_family,
        op_family=op_family,
        execution_mode=execution_mode,
        executed_provider=executed_provider or (receipts[0].executed_provider if receipts else None),
        errors=tuple(conversion_errors),
        suppressed_production_paths=suppressed_production_paths,
        runtime_versions=versions,
        launch_topology=launch_topology,
        participant_receipts=receipts,
    )
    return receipts, quarantine_path


def validate_worker_payloads_or_quarantine(
    payloads: Sequence[Mapping[str, Any]],
    *,
    allow_unverified_runtime: bool,
    target_path: str | Path,
    default_stem: str,
    vllm_version_label: str,
    platform: str,
    producer_family: str,
    op_family: str,
    execution_mode: str,
    launch_topology: LaunchTopology,
    executed_provider: str | None = None,
    suppressed_production_paths: Sequence[str | Path] = (),
    require_timing_admissible: bool = True,
    allow_mixed_providers: bool = False,
    allow_shared_device_uuid: bool = False,
) -> tuple[tuple[ParticipantReceipt, ...], Path | None]:
    """Extract ``worker_receipt`` payloads (or direct receipt mappings) and validate or quarantine."""
    ensure_unverified_runtime_output_allowed(
        target_path,
        allow_unverified_runtime=allow_unverified_runtime,
    )
    errors: list[str] = []
    receipts: list[Any] = []
    for index, payload in enumerate(payloads):
        if not isinstance(payload, Mapping):
            errors.append(f"Missing worker_receipt from worker index {index}")
            continue
        if "worker_receipt" in payload:
            raw_receipt = payload.get("worker_receipt")
            if raw_receipt is None:
                err = (
                    str(payload["error"])
                    if payload.get("error")
                    else f"Missing worker_receipt from worker index {index}"
                )
                errors.append(err)
            else:
                receipts.append(raw_receipt)
        elif (
            "global_rank" in payload
            and "vllm_version_label" in payload
            and "executed_provider" in payload
        ):
            receipts.append(payload)
        else:
            err = (
                str(payload["error"])
                if payload.get("error")
                else f"Missing worker_receipt from worker index {index}"
            )
            errors.append(err)

    if errors:
        if not allow_unverified_runtime:
            raise ProvenanceContractError("; ".join(errors))
        try:
            versions = (
                dict(receipts[0]["runtime_versions"])
                if receipts and isinstance(receipts[0], Mapping)
                else runtime_identity.collect_runtime_versions()
            )
        except Exception:
            versions = {}
        quarantine_path = write_unverified_debug_quarantine(
            target_path=target_path,
            default_stem=default_stem,
            vllm_version_label=vllm_version_label,
            producer_family=producer_family,
            op_family=op_family,
            execution_mode=execution_mode,
            executed_provider=executed_provider,
            errors=tuple(errors),
            suppressed_production_paths=suppressed_production_paths,
            runtime_versions=versions,
            launch_topology=launch_topology,
            participant_receipts=receipts,
        )
        return (), quarantine_path

    return validate_collected_receipts_or_quarantine(
        allow_unverified_runtime=allow_unverified_runtime,
        target_path=target_path,
        default_stem=default_stem,
        vllm_version_label=vllm_version_label,
        platform=platform,
        producer_family=producer_family,
        op_family=op_family,
        execution_mode=execution_mode,
        launch_topology=launch_topology,
        participant_receipts=receipts,
        executed_provider=executed_provider,
        suppressed_production_paths=suppressed_production_paths,
        require_timing_admissible=require_timing_admissible,
        allow_mixed_providers=allow_mixed_providers,
        allow_shared_device_uuid=allow_shared_device_uuid,
    )


__all__ = [
    "OFFICIAL_PROFILING_VLLM_ROOT",
    "PLACEHOLDER_REVISION_WORDS",
    "QuarantineFailure",
    "attest_worker_runtime",
    "build_single_process_topology",
    "capture_physical_launcher_identity",
    "coerce_receipt",
    "collect_rpc_worker_receipts",
    "detect_platform",
    "ensure_unverified_runtime_output_allowed",
    "is_official_profiling_output_path",
    "normalize_declared_instrumentation",
    "parse_source_revision_arg",
    "quarantine_output_path",
    "resolve_worker_instrumentation",
    "run_preflight_version_and_dependency_checks",
    "sidecar_path_for",
    "validate_collected_receipts_or_quarantine",
    "validate_source_revision_token",
    "validate_worker_payloads_or_quarantine",
    "write_unverified_debug_quarantine",
    "write_verified_provenance_sidecar",
]
