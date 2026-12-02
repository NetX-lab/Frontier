"""Shared pure-CPU provenance verification, lineage building, and quarantine for offline reducers."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from frontier.profiling.common.runtime_identity import validate_source_revision_token
from frontier.profiling.common.worker_attestation import (
    _artifact_digest_for_path,
    attest_worker_runtime,
    build_single_process_topology,
    coerce_receipt,
    ensure_unverified_runtime_output_allowed,
    sidecar_path_for,
    write_unverified_debug_quarantine,
)
from frontier.provenance.contract import (
    DeclaredInstrumentation,
    LaunchTopology,
    ParticipantReceipt,
    ProvenanceContractError,
    SUPPORTED_VLLM_VERSIONS,
    VLLM_INSTALLED_VERSIONS,
    get_operation_contract,
    validate_participant_receipts,
    validate_vllm_version,
)
from frontier.provenance.envelope import (
    ExtrapolationMetadata,
    PROVENANCE_V2_SCHEMA,
    ProvenanceEnvelopeV2,
    ReplayParentRef,
    embed_v2_in_v1_sidecar,
    extract_provenance_envelope,
    file_sha256,
    least_trusted_status,
    validate_provenance_envelope,
    validate_sha256_hex,
)
from frontier.provenance.generation import atomic_write_json

_ADMISSIBLE_PARENT_STATUSES = frozenset({"verified", "extrapolated"})
_METADATA_RECORD_KINDS = frozenset({"probe_metadata", "metadata", "engine_metadata"})


class OfflineProvenanceError(ProvenanceContractError):
    """Raised when an offline reducer's parent provenance, identity, or lineage fails validation."""


@dataclass(frozen=True)
class RawInputSpec:
    """One raw log, manifest, or upstream reduced artifact consumed offline."""

    role: str
    path: Path
    node_id: str | None = None
    global_rank: int | None = None
    cell_id: str | None = None
    required: bool = True
    requires_parent_binding: bool = True


@dataclass(frozen=True)
class _ParentRecord:
    source_path: Path | None
    source_role: str
    provenance_class: str  # "envelope_v2", "manifest", "worker_receipts", "probe_log", "engine_record"
    vllm_version_label: str | None
    installed_vllm_version: str | None
    verification_status: str
    runtime_versions: dict[str, str | None]
    runtime_fingerprint: str | None
    engine_fingerprint: str | None
    declared_instrumentation: DeclaredInstrumentation | None
    device_names: tuple[str, ...]
    device_capability: str | None
    driver_version: str | None
    observed_nodes: tuple[str, ...]
    observed_ranks: tuple[int, ...]
    observed_cells: tuple[str, ...]
    expected_nodes: tuple[str, ...]
    expected_cells: tuple[str, ...]
    participant_receipts: tuple[ParticipantReceipt, ...]
    launch_topology: LaunchTopology | None
    digest_bindings: dict[str, tuple[str, int | None]]
    same_family_key: tuple[str, str, str] | None = None
    same_family_fingerprint: str | None = None


@dataclass(frozen=True)
class ValidatedOfflineLineage:
    """Verified parent lineage and runtime identity for an offline reduction run."""

    vllm_version_label: str
    installed_vllm_version: str
    runtime_versions: dict[str, str | None]
    runtime_fingerprint: str | None
    verification_status: str
    declared_instrumentation: DeclaredInstrumentation
    offline_receipt: ParticipantReceipt
    launch_topology: LaunchTopology
    replay_parents: tuple[ReplayParentRef, ...]
    parent_evidence_paths: tuple[Path, ...]
    observed_nodes: tuple[str, ...]
    expected_nodes: tuple[str, ...]
    observed_cells: tuple[str, ...]
    expected_cells: tuple[str, ...]
    extrapolation: ExtrapolationMetadata
    device_sku: str
    device_names: tuple[str, ...]
    device_capability: str | None
    build_variant: str | None
    source_revision: str | None
    standalone_stamp: str | None
    raw_engine_receipts: tuple[dict[str, Any], ...] = ()
    extra_metadata: dict[str, Any] = field(default_factory=dict)


def normalize_sha256_arg(value: str, *, flag_name: str = "--parent_input_sha256") -> str:
    """Validate and lowercase a CLI SHA-256 hex digest argument."""
    digest = str(value).strip().lower()
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError(f"{flag_name} must be a 64-character hex digest")
    return digest


def add_parent_evidence_arguments(
    parser: argparse.ArgumentParser,
    *,
    include_input_sha256: bool = False,
    include_expected_nodes: bool = False,
    include_expected_cells: bool = False,
) -> None:
    """Register standard offline parent provenance CLI flags."""
    if not any("--parent_evidence" in action.option_strings for action in parser._actions):
        parser.add_argument(
            "--parent_evidence",
            "--parent-evidence",
            dest="parent_evidence",
            type=Path,
            nargs="+",
            default=None,
            help="Explicit parent provenance sidecar(s), worker receipt(s), or manifest JSON file(s).",
        )
    if include_input_sha256 and not any(
        "--parent_input_sha256" in action.option_strings for action in parser._actions
    ):
        parser.add_argument(
            "--parent_input_sha256",
            "--parent-input-sha256",
            dest="parent_input_sha256",
            type=str,
            default=None,
            help="Expected 64-hex SHA-256 digest of the primary raw input artifact.",
        )
    if include_expected_nodes and not any(
        "--expected_nodes" in action.option_strings for action in parser._actions
    ):
        parser.add_argument(
            "--expected_nodes",
            "--expected-nodes",
            dest="expected_nodes",
            type=str,
            nargs="+",
            default=None,
            help="Expected node IDs required for complete multi-node offline reduction.",
        )
    if include_expected_cells and not any(
        "--expected_cells" in action.option_strings for action in parser._actions
    ):
        parser.add_argument(
            "--expected_cells",
            "--expected-cells",
            dest="expected_cells",
            type=str,
            nargs="+",
            default=None,
            help="Expected grid/rank/engine cell IDs required for complete offline reduction.",
        )


def is_metadata_record(record: Mapping[str, Any]) -> bool:
    """Return True if a JSONL trace entry is an out-of-band provenance/metadata header."""
    return isinstance(record, Mapping) and record.get("kind") in _METADATA_RECORD_KINDS


def extract_probe_log_metadata(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read a JSONL probe log into ``(operational_records, metadata_records)``."""
    operational: list[dict[str, Any]] = []
    metadata: list[dict[str, Any]] = []
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        record = json.loads(raw_line)
        if is_metadata_record(record):
            metadata.append(dict(record, _source_path=str(path)))
        else:
            operational.append(record)
            if isinstance(record, Mapping) and any(
                key in record
                for key in (
                    "engine_fingerprint",
                    "vllm_version_label",
                    "installed_vllm_version",
                    "declared_instrumentation",
                    "runtime_versions",
                    "runtime_fingerprint",
                    "worker_receipts",
                )
            ):
                metadata.append(dict(record, _source_path=str(path)))
    return operational, metadata


def _resolve_expected_version(vllm_version_label: str) -> tuple[str, str]:
    if not isinstance(vllm_version_label, str) or not vllm_version_label.strip():
        raise OfflineProvenanceError("--vllm_version is required for offline reduction")
    canonical = vllm_version_label.strip()
    if canonical not in VLLM_INSTALLED_VERSIONS:
        raise OfflineProvenanceError(
            f"Unknown vLLM version label {canonical!r}; valid labels: {', '.join(SUPPORTED_VLLM_VERSIONS)}"
        )
    return canonical, VLLM_INSTALLED_VERSIONS[canonical]


def _parse_str_tuple(raw: Any, *, field_name: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        val = raw.strip()
        return (val,) if val else ()
    if isinstance(raw, (list, tuple)):
        out: list[str] = []
        for item in raw:
            text = str(item).strip()
            if not text:
                raise OfflineProvenanceError(f"{field_name} entries must be non-empty strings")
            out.append(text)
        return tuple(dict.fromkeys(out))
    raise OfflineProvenanceError(f"{field_name} must be a sequence of strings")


def _extract_declared_instrumentation(
    payload: Mapping[str, Any],
    *,
    require_cpu_probe: bool,
) -> tuple[DeclaredInstrumentation | None, str | None]:
    raw_decl = payload.get("declared_instrumentation")
    raw_fp = payload.get("engine_fingerprint")
    if isinstance(raw_decl, DeclaredInstrumentation):
        decl = raw_decl
    elif isinstance(raw_decl, Mapping):
        decl = DeclaredInstrumentation.from_dict(raw_decl)
    elif raw_decl is not None:
        raise OfflineProvenanceError("declared_instrumentation must be a mapping")
    elif raw_fp is not None:
        fp = str(raw_fp).strip()
        if not fp:
            raise OfflineProvenanceError("engine_fingerprint must not be empty")
        hooks = tuple(str(h) for h in (payload.get("instrumentation_hooks") or payload.get("hooks") or ()))
        raw_env = payload.get("env_flags") or {}
        if not isinstance(raw_env, Mapping):
            raise OfflineProvenanceError("env_flags must be a mapping")
        probe_schema = payload.get("probe_schema")
        source_rev = payload.get("source_revision")
        kind = "cpu_probe" if require_cpu_probe else str(payload.get("instrumentation_kind") or "cpu_probe")
        decl = DeclaredInstrumentation(
            kind=kind,
            hooks=hooks,
            env_flags=tuple(sorted((str(k), str(v)) for k, v in raw_env.items())),
            probe_schema=str(probe_schema) if probe_schema is not None else None,
            engine_fingerprint=fp,
            source_revision=str(source_rev) if source_rev is not None else None,
        )
    else:
        return None, None

    fp = decl.engine_fingerprint or (str(raw_fp).strip() if raw_fp is not None else None)
    if decl.engine_fingerprint and raw_fp is not None and str(raw_fp).strip() != decl.engine_fingerprint:
        raise OfflineProvenanceError(
            f"Conflicting engine_fingerprint {raw_fp!r} vs declared_instrumentation={decl.engine_fingerprint!r}"
        )
    return decl, fp


def _add_digest_binding(
    bindings: dict[str, tuple[str, int | None]],
    key: str,
    digest: Any,
    byte_size: int | None = None,
    *,
    context: str,
) -> None:
    if not isinstance(key, str) or not key.strip():
        raise OfflineProvenanceError(f"{context}: empty artifact key in parent digest binding")
    validated = validate_sha256_hex(str(digest).strip().lower(), field_name=f"{context}[{key!r}]")
    prev = bindings.get(key)
    if prev is not None and prev[0] != validated:
        raise OfflineProvenanceError(
            f"{context}: conflicting parent digest for {key!r}: {prev[0]} vs {validated}"
        )
    bindings[key] = (validated, byte_size if byte_size is not None else (prev[1] if prev else None))


def _collect_manifest_bindings(
    payload: Mapping[str, Any],
    *,
    source_path: Path | None,
) -> dict[str, tuple[str, int | None]]:
    bindings: dict[str, tuple[str, int | None]] = {}
    ctx = str(source_path) if source_path is not None else "inline_metadata"

    for map_key in ("source_sha256", "file_sha256s", "input_sha256s"):
        raw_map = payload.get(map_key)
        if isinstance(raw_map, Mapping):
            for k, v in raw_map.items():
                _add_digest_binding(bindings, str(k), v, context=f"{ctx}.{map_key}")

    if isinstance(payload.get("artifacts"), Sequence) and not isinstance(payload.get("artifacts"), (str, bytes)):
        for entry in payload["artifacts"]:
            if isinstance(entry, Mapping):
                rel = entry.get("relative_path") or entry.get("path")
                if rel and entry.get("sha256"):
                    _add_digest_binding(
                        bindings,
                        str(rel),
                        entry["sha256"],
                        entry.get("byte_size"),
                        context=f"{ctx}.artifacts",
                    )
    elif isinstance(payload.get("artifacts"), Mapping):
        for k, v in payload["artifacts"].items():
            if isinstance(v, Mapping) and v.get("sha256"):
                _add_digest_binding(
                    bindings,
                    str(k),
                    v["sha256"],
                    v.get("byte_size"),
                    context=f"{ctx}.artifacts",
                )
            elif isinstance(v, str):
                _add_digest_binding(bindings, str(k), v, context=f"{ctx}.artifacts")

    if isinstance(payload.get("replay_parents"), Sequence) and not isinstance(
        payload.get("replay_parents"), (str, bytes)
    ):
        for entry in payload["replay_parents"]:
            if isinstance(entry, Mapping) and entry.get("path") and entry.get("sha256"):
                _add_digest_binding(
                    bindings, str(entry["path"]), entry["sha256"], context=f"{ctx}.replay_parents"
                )

    if isinstance(payload.get("server_logs"), Sequence) and not isinstance(
        payload.get("server_logs"), (str, bytes)
    ):
        for entry in payload["server_logs"]:
            if isinstance(entry, Mapping) and entry.get("sha256"):
                node = str(entry.get("node") or "").strip()
                log_key = entry.get("path") or (f"{node}/server.log" if node else "")
                if log_key:
                    _add_digest_binding(bindings, str(log_key), entry["sha256"], context=f"{ctx}.server_logs")

    if payload.get("input_sha256") and payload.get("input_path"):
        _add_digest_binding(bindings, str(payload["input_path"]), payload["input_sha256"], context=ctx)
    if payload.get("sha256") and (payload.get("table") or payload.get("path")):
        _add_digest_binding(
            bindings,
            str(payload.get("path") or payload["table"]),
            payload["sha256"],
            context=ctx,
        )
    return bindings


def _check_not_quarantined(payload: Mapping[str, Any], *, source: str) -> str | None:
    if payload.get("quarantined") is True:
        raise OfflineProvenanceError(f"Parent evidence {source} is quarantined/unverified")
    status = payload.get("verification_status")
    if status is None:
        return None
    status_str = str(status).strip()
    if status_str not in _ADMISSIBLE_PARENT_STATUSES:
        raise OfflineProvenanceError(
            f"Parent evidence {source} has non-admissible verification_status={status_str!r}"
        )
    return status_str


def _validate_embedded_receipts(
    receipts: tuple[ParticipantReceipt, ...],
    launch_topology: LaunchTopology | None,
    payload: Mapping[str, Any],
    *,
    expected_vllm_label: str,
    default_op_family: str,
    source_label: str,
) -> None:
    """Validate raw worker/participant receipts against runtime contracts and topology."""
    if not receipts:
        return
    first = receipts[0]
    for receipt in receipts:
        if receipt.vllm_version_label != expected_vllm_label:
            raise OfflineProvenanceError(
                f"Mixed-build receipt in {source_label}: {receipt.vllm_version_label!r} != {expected_vllm_label!r}"
            )
        validate_vllm_version(expected_vllm_label, receipt.installed_vllm_version)

    if launch_topology is not None:
        exp_op = str(payload.get("op_family") or default_op_family)
        exp_platform = payload.get("platform")
        if not exp_platform:
            if first.worker_kind == "cpu_offline" or first.device_name.lower() == "cpu":
                exp_platform = "cpu"
            elif "amd" in first.device_name.lower() or "mi3" in first.device_name.lower():
                exp_platform = "rocm"
            else:
                exp_platform = "cuda"
        exp_mode = payload.get("execution_mode") or payload.get("mode")
        if not exp_mode:
            if first.standalone_stamp or first.executed_provider.startswith("standalone_"):
                exp_mode = "standalone"
            elif (
                payload.get("engine_policy") == "graph_replay"
                or first.declared_instrumentation.kind == "graph_replay_hooks"
                or "graph_replay" in first.executed_provider
            ):
                exp_mode = "graph_replay"
            else:
                exp_mode = "native"
        validate_participant_receipts(
            receipts,
            launch_topology,
            expected_vllm_version_label=expected_vllm_label,
            expected_platform=str(exp_platform),
            expected_op_family=exp_op,
            expected_mode=str(exp_mode),
            allow_shared_device_uuid=(launch_topology.world_size == 1),
        )


def _parse_parent_json(
    payload: Mapping[str, Any],
    *,
    source_path: Path,
    source_role: str,
    expected_vllm_label: str,
    expected_installed: str,
    op_family: str,
    require_cpu_probe: bool,
) -> _ParentRecord:
    if not isinstance(payload, Mapping):
        raise OfflineProvenanceError(f"Parent evidence file must contain a JSON object: {source_path}")
    explicit_status = _check_not_quarantined(payload, source=str(source_path))

    if payload.get("provenance_schema_version") == PROVENANCE_V2_SCHEMA or "provenance_v2" in payload:
        env = extract_provenance_envelope(payload)
        if env.verification_status not in _ADMISSIBLE_PARENT_STATUSES:
            raise OfflineProvenanceError(
                f"Parent sidecar {source_path} has non-admissible verification_status={env.verification_status!r}"
            )
        allow_extrap = env.verification_status == "extrapolated"
        validate_provenance_envelope(
            env,
            require_admissible_for_timing=True,
            allow_extrapolated=allow_extrap,
            allow_mixed_providers=False,
        )
        if env.vllm_version_label != expected_vllm_label or env.installed_vllm_version != expected_installed:
            raise OfflineProvenanceError(
                f"Mixed-build parent {source_path}: expected ({expected_vllm_label}, {expected_installed}), "
                f"got ({env.vllm_version_label}, {env.installed_vllm_version})"
            )
        bindings = _collect_manifest_bindings(payload, source_path=source_path)
        for art in env.artifacts:
            _add_digest_binding(
                bindings,
                art.relative_path,
                art.sha256,
                art.byte_size,
                context=f"{source_path}.provenance_v2.artifacts",
            )
        return _ParentRecord(
            source_path=source_path,
            source_role=source_role,
            provenance_class="envelope_v2",
            vllm_version_label=env.vllm_version_label,
            installed_vllm_version=env.installed_vllm_version,
            verification_status=env.verification_status,
            runtime_versions=dict(env.runtime_versions),
            runtime_fingerprint=env.runtime_fingerprint,
            engine_fingerprint=env.declared_instrumentation.engine_fingerprint,
            declared_instrumentation=env.declared_instrumentation,
            device_names=env.device_names,
            device_capability=env.device_capability,
            driver_version=None,
            observed_nodes=env.observed_nodes,
            observed_ranks=tuple(sorted(r.global_rank for r in env.participant_receipts)),
            observed_cells=env.observed_cells,
            expected_nodes=env.expected_nodes,
            expected_cells=env.expected_cells,
            participant_receipts=env.participant_receipts,
            launch_topology=env.launch_topology,
            digest_bindings=bindings,
            same_family_key=(env.op_family, env.execution_mode, env.executed_provider),
            same_family_fingerprint=env.runtime_fingerprint,
        )

    raw_label = payload.get("vllm_version_label")
    if raw_label is None and "vllm_version" in payload:
        raw_label = payload.get("vllm_version")
    raw_versions = payload.get("runtime_versions")
    if raw_versions is not None and not isinstance(raw_versions, Mapping):
        raise OfflineProvenanceError(f"{source_path}: runtime_versions must be a mapping")
    runtime_versions: dict[str, str | None] = (
        {str(k): (None if v is None else str(v)) for k, v in raw_versions.items()}
        if isinstance(raw_versions, Mapping)
        else {}
    )
    raw_installed = payload.get("installed_vllm_version")
    if raw_installed is None:
        raw_installed = runtime_versions.get("vllm")
    if "vllm_version_label" in payload and payload["vllm_version_label"] is None:
        raise OfflineProvenanceError(f"{source_path}: vllm_version_label must not be null")
    if raw_label is not None:
        normalized_label = str(raw_label).strip()
        if normalized_label not in VLLM_INSTALLED_VERSIONS:
            raise OfflineProvenanceError(
                f"Mixed-build/unknown vllm_version in {source_path}: {normalized_label!r}"
            )
        if normalized_label != expected_vllm_label:
            raise OfflineProvenanceError(
                f"Mixed-build parent {source_path}: vllm_version_label={normalized_label!r} != {expected_vllm_label!r}"
            )
    else:
        normalized_label = None
    if raw_installed is not None:
        validate_vllm_version(expected_vllm_label, str(raw_installed))
        installed_str: str | None = str(raw_installed)
    else:
        installed_str = None

    raw_receipts = payload.get("worker_receipts") or payload.get("participant_receipts") or ()
    if isinstance(raw_receipts, Mapping):
        raw_receipts = (raw_receipts,)
    receipts = tuple(coerce_receipt(item) for item in raw_receipts)
    topo_raw = payload.get("launch_topology")
    launch_topology = LaunchTopology.from_dict(topo_raw) if isinstance(topo_raw, Mapping) else None
    _validate_embedded_receipts(
        receipts,
        launch_topology,
        payload,
        expected_vllm_label=expected_vllm_label,
        default_op_family=op_family,
        source_label=str(source_path),
    )

    decl, engine_fp = _extract_declared_instrumentation(payload, require_cpu_probe=require_cpu_probe)
    bindings = _collect_manifest_bindings(payload, source_path=source_path)

    has_attested_evidence = bool(
        receipts
        or (
            bool(bindings)
            and (
                decl is not None
                or (
                    normalized_label is not None
                    and (installed_str is not None or runtime_versions)
                )
            )
        )
    )
    provenance_class = "worker_receipts" if receipts else ("manifest" if has_attested_evidence else "unattested")

    device_names_list = list(_parse_str_tuple(payload.get("device_names"), field_name="device_names"))
    if payload.get("device_name"):
        dev = str(payload["device_name"]).strip()
        if dev and dev not in device_names_list:
            device_names_list.append(dev)
    for r in receipts:
        if r.device_name not in device_names_list:
            device_names_list.append(r.device_name)

    observed_nodes = list(_parse_str_tuple(payload.get("observed_nodes"), field_name="observed_nodes"))
    if payload.get("node_id") and str(payload["node_id"]).strip():
        node = str(payload["node_id"]).strip()
        if node not in observed_nodes:
            observed_nodes.append(node)
    for r in receipts:
        if r.node_id not in observed_nodes:
            observed_nodes.append(r.node_id)

    expected_nodes = _parse_str_tuple(payload.get("expected_nodes"), field_name="expected_nodes")
    expected_cells = _parse_str_tuple(payload.get("expected_cells"), field_name="expected_cells")
    observed_cells = _parse_str_tuple(payload.get("observed_cells"), field_name="observed_cells")
    extrap_raw = payload.get("extrapolation")
    status = explicit_status or "verified"
    if isinstance(extrap_raw, Mapping) and extrap_raw.get("has_extrapolated_rows"):
        status = least_trusted_status((status, "extrapolated"))

    fp = payload.get("runtime_fingerprint")
    if fp is not None:
        fp = str(fp).strip() or None

    cap = payload.get("device_capability") or (receipts[0].device_capability if receipts else None)
    drv = payload.get("driver_version")
    if not runtime_versions and receipts:
        runtime_versions = dict(receipts[0].runtime_versions)
    if normalized_label is None and receipts:
        normalized_label = receipts[0].vllm_version_label
    if installed_str is None and receipts:
        installed_str = receipts[0].installed_vllm_version

    return _ParentRecord(
        source_path=source_path,
        source_role=source_role,
        provenance_class=provenance_class,
        vllm_version_label=normalized_label,
        installed_vllm_version=installed_str,
        verification_status=status,
        runtime_versions=runtime_versions,
        runtime_fingerprint=fp,
        engine_fingerprint=engine_fp or (decl.engine_fingerprint if decl else None),
        declared_instrumentation=decl or (receipts[0].declared_instrumentation if receipts else None),
        device_names=tuple(device_names_list),
        device_capability=str(cap) if cap is not None else None,
        driver_version=str(drv) if drv is not None else None,
        observed_nodes=tuple(observed_nodes),
        observed_ranks=tuple(sorted(r.global_rank for r in receipts)),
        observed_cells=observed_cells,
        expected_nodes=expected_nodes,
        expected_cells=expected_cells,
        participant_receipts=receipts,
        launch_topology=launch_topology,
        digest_bindings=bindings,
        same_family_fingerprint=fp,
    )


def _parse_inline_record(
    payload: Mapping[str, Any],
    *,
    expected_vllm_label: str,
    expected_installed: str,
    op_family: str,
    require_cpu_probe: bool,
) -> _ParentRecord:
    src_str = str(payload.get("_source_path") or "inline_record")
    src_path = Path(payload["_source_path"]) if payload.get("_source_path") else None
    explicit_status = _check_not_quarantined(payload, source=src_str)

    raw_label = payload.get("vllm_version_label")
    if raw_label is None and "vllm_version" in payload:
        raw_label = payload.get("vllm_version")
    if raw_label is not None:
        normalized_label = str(raw_label).strip()
        if normalized_label not in VLLM_INSTALLED_VERSIONS:
            raise OfflineProvenanceError(
                f"Mixed-build/unknown vllm_version in {src_str}: {normalized_label!r}"
            )
        if normalized_label != expected_vllm_label:
            raise OfflineProvenanceError(
                f"Mixed-build inline record in {src_str}: {normalized_label!r} != {expected_vllm_label!r}"
            )
    else:
        normalized_label = None

    raw_versions = payload.get("runtime_versions")
    if raw_versions is not None and not isinstance(raw_versions, Mapping):
        raise OfflineProvenanceError(f"{src_str}: runtime_versions must be a mapping")
    runtime_versions: dict[str, str | None] = (
        {str(k): (None if v is None else str(v)) for k, v in raw_versions.items()}
        if isinstance(raw_versions, Mapping)
        else {}
    )
    raw_installed = payload.get("installed_vllm_version") or runtime_versions.get("vllm")
    if raw_installed is not None:
        validate_vllm_version(expected_vllm_label, str(raw_installed))
        installed_str: str | None = str(raw_installed)
    else:
        installed_str = None

    raw_receipts = payload.get("worker_receipts") or payload.get("participant_receipts") or ()
    if isinstance(raw_receipts, Mapping):
        raw_receipts = (raw_receipts,)
    receipts = tuple(coerce_receipt(item) for item in raw_receipts)
    topo_raw = payload.get("launch_topology")
    launch_topology = LaunchTopology.from_dict(topo_raw) if isinstance(topo_raw, Mapping) else None
    _validate_embedded_receipts(
        receipts,
        launch_topology,
        payload,
        expected_vllm_label=expected_vllm_label,
        default_op_family=op_family,
        source_label=src_str,
    )

    decl, engine_fp = _extract_declared_instrumentation(payload, require_cpu_probe=require_cpu_probe)
    if receipts:
        prov_class = "worker_receipts"
    elif require_cpu_probe:
        if decl is not None and decl.kind == "cpu_probe" and engine_fp:
            prov_class = "probe_log"
        else:
            prov_class = "engine_record"
    elif is_metadata_record(payload) and (decl is not None or normalized_label is not None or installed_str is not None):
        prov_class = "probe_log"
    elif decl is not None and decl.kind == "cpu_probe":
        prov_class = "probe_log"
    else:
        prov_class = "engine_record"

    record_status = "unverified" if prov_class == "engine_record" else (explicit_status or "verified")

    dev_names = tuple(
        dict.fromkeys(
            ([str(payload["device_name"]).strip()] if payload.get("device_name") else [])
            + [r.device_name for r in receipts]
        )
    )
    nodes = tuple(
        dict.fromkeys(
            ([str(payload["node_id"]).strip()] if payload.get("node_id") else [])
            + [r.node_id for r in receipts]
        )
    )
    fp = payload.get("runtime_fingerprint")
    fp = str(fp).strip() or None if fp is not None else None
    return _ParentRecord(
        source_path=src_path,
        source_role="inline_record",
        provenance_class=prov_class,
        vllm_version_label=normalized_label or (receipts[0].vllm_version_label if receipts else None),
        installed_vllm_version=installed_str or (receipts[0].installed_vllm_version if receipts else None),
        verification_status=record_status,
        runtime_versions=runtime_versions or (dict(receipts[0].runtime_versions) if receipts else {}),
        runtime_fingerprint=fp,
        engine_fingerprint=engine_fp or (decl.engine_fingerprint if decl else None),
        declared_instrumentation=decl or (receipts[0].declared_instrumentation if receipts else None),
        device_names=dev_names,
        device_capability=(
            str(payload["device_capability"])
            if payload.get("device_capability") is not None
            else (receipts[0].device_capability if receipts else None)
        ),
        driver_version=str(payload["driver_version"]) if payload.get("driver_version") is not None else None,
        observed_nodes=nodes,
        observed_ranks=tuple(sorted(r.global_rank for r in receipts)),
        observed_cells=_parse_str_tuple(payload.get("observed_cells"), field_name="observed_cells"),
        expected_nodes=_parse_str_tuple(payload.get("expected_nodes"), field_name="expected_nodes"),
        expected_cells=_parse_str_tuple(payload.get("expected_cells"), field_name="expected_cells"),
        participant_receipts=receipts,
        launch_topology=launch_topology,
        digest_bindings=_collect_manifest_bindings(payload, source_path=src_path),
        same_family_fingerprint=fp,
    )


def _match_binding_to_raw(
    key: str,
    *,
    evidence_dir: Path | None,
    raw_specs: Sequence[RawInputSpec],
) -> tuple[RawInputSpec, ...]:
    norm_key = key.replace("\\", "/").strip("/")
    exact_matches = [
        spec
        for spec in raw_specs
        if str(spec.path) == key
        or str(spec.path.resolve()) == key
        or (
            evidence_dir is not None
            and (evidence_dir / key).resolve() == spec.path.resolve()
        )
    ]
    if exact_matches:
        return tuple(exact_matches)

    key_parts = tuple(p for p in Path(norm_key).parts if p and p != ".")
    if len(key_parts) >= 2:
        suffix_matches = [
            spec for spec in raw_specs if spec.path.parts[-len(key_parts) :] == key_parts
        ]
        if suffix_matches:
            return tuple(suffix_matches)

    basename = Path(norm_key).name
    name_matches = [spec for spec in raw_specs if spec.path.name == basename]
    if len(name_matches) == 1:
        return (name_matches[0],)
    return ()


def _verify_digest_bindings(
    records: Sequence[_ParentRecord],
    *,
    raw_specs: Sequence[RawInputSpec],
    raw_digests: Mapping[Path, str],
    raw_sizes: Mapping[Path, int],
    explicit_input_sha256: Mapping[Path, str] | None,
) -> dict[Path, list[_ParentRecord]]:
    bound_by_parents: dict[Path, list[_ParentRecord]] = {}
    if explicit_input_sha256:
        for target_path, expected_hex in explicit_input_sha256.items():
            resolved = Path(target_path).resolve()
            actual = raw_digests.get(resolved) or file_sha256(resolved)
            norm_expected = validate_sha256_hex(expected_hex, field_name="parent_input_sha256")
            if actual != norm_expected:
                raise OfflineProvenanceError(
                    f"{target_path} SHA-256 mismatch: expected {norm_expected}, got {actual}"
                )

    for rec in records:
        ev_dir = rec.source_path.parent if rec.source_path is not None else None
        matched_raw_paths: set[Path] = set()
        for key, (expected_hex, expected_size) in rec.digest_bindings.items():
            matches = _match_binding_to_raw(key, evidence_dir=ev_dir, raw_specs=raw_specs)
            for spec in matches:
                resolved = spec.path.resolve()
                matched_raw_paths.add(resolved)
                actual_hex = raw_digests[resolved]
                if actual_hex != expected_hex:
                    raise OfflineProvenanceError(
                        f"Parent digest mismatch for {spec.path} in {rec.source_path or 'parent'}: "
                        f"expected {expected_hex}, got {actual_hex}"
                    )
                if expected_size is not None and raw_sizes[resolved] != expected_size:
                    raise OfflineProvenanceError(
                        f"Parent byte size mismatch for {spec.path}: "
                        f"expected {expected_size}, got {raw_sizes[resolved]}"
                    )
                if rec.source_path is not None and rec.provenance_class in (
                    "envelope_v2",
                    "worker_receipts",
                    "manifest",
                ):
                    bound_by_parents.setdefault(resolved, [])
                    if rec not in bound_by_parents[resolved]:
                        bound_by_parents[resolved].append(rec)
        if (
            rec.source_path is not None
            and rec.source_role in ("parent_evidence", "parent_sidecar")
            and rec.digest_bindings
            and not matched_raw_paths
        ):
            raise OfflineProvenanceError(
                f"Parent evidence {rec.source_path} declares digest bindings for unrelated files "
                "(matches zero consumed offline inputs)"
            )
        # If this sidecar is the direct _provenance.json of a specific raw file, that raw file must be bound.
        if rec.source_path is not None and rec.provenance_class == "envelope_v2":
            for spec in raw_specs:
                if sidecar_path_for(spec.path).resolve() == rec.source_path.resolve():
                    if spec.path.resolve() not in matched_raw_paths:
                        raise OfflineProvenanceError(
                            f"Sidecar {rec.source_path} does not bind SHA-256 digest of consumed input {spec.path}"
                        )
    return bound_by_parents


def _merge_and_check_identity(
    records: Sequence[_ParentRecord],
    *,
    expected_vllm_label: str,
    expected_installed: str,
) -> tuple[dict[str, str | None], str | None, str | None, DeclaredInstrumentation | None, str | None]:
    merged_versions: dict[str, str | None] = {"vllm": expected_installed}
    agreed_device_cap: str | None = None
    agreed_driver: str | None = None
    agreed_engine_fp: str | None = None
    seen_family_fps: dict[tuple[str, str, str], str] = {}
    agreed_same_family_fp: str | None = None
    agreed_decl: DeclaredInstrumentation | None = None

    for rec in records:
        label = rec.vllm_version_label
        if label is not None and label != expected_vllm_label:
            raise OfflineProvenanceError(
                f"Mixed-build input {rec.source_path or 'inline'}: "
                f"vllm_version_label={label!r} != {expected_vllm_label!r}"
            )
        if rec.installed_vllm_version is not None and rec.installed_vllm_version != expected_installed:
            raise OfflineProvenanceError(
                f"Mixed-build input {rec.source_path or 'inline'}: "
                f"installed_vllm_version={rec.installed_vllm_version!r} != {expected_installed!r}"
            )
        for pkg, ver in rec.runtime_versions.items():
            if ver is None:
                continue
            prev = merged_versions.get(pkg)
            if prev is not None and prev != ver:
                raise OfflineProvenanceError(
                    f"Mixed-build runtime_versions conflict on {pkg!r}: {prev!r} vs {ver!r}"
                )
            merged_versions[pkg] = ver

        if rec.device_capability is not None:
            if agreed_device_cap is not None and agreed_device_cap != rec.device_capability:
                raise OfflineProvenanceError(
                    f"Conflicting device_capability across inputs: {agreed_device_cap!r} vs {rec.device_capability!r}"
                )
            agreed_device_cap = rec.device_capability

        if rec.driver_version is not None:
            if agreed_driver is not None and agreed_driver != rec.driver_version:
                raise OfflineProvenanceError(
                    f"Conflicting driver_version across inputs: {agreed_driver!r} vs {rec.driver_version!r}"
                )
            agreed_driver = rec.driver_version

        if rec.engine_fingerprint is not None:
            if agreed_engine_fp is not None and agreed_engine_fp != rec.engine_fingerprint:
                raise OfflineProvenanceError(
                    f"Mixed engine_fingerprint across inputs: {agreed_engine_fp!r} vs {rec.engine_fingerprint!r}"
                )
            agreed_engine_fp = rec.engine_fingerprint

        if rec.same_family_fingerprint is not None:
            family_key = rec.same_family_key or ("inline", rec.source_role, "")
            prev_fp = seen_family_fps.get(family_key)
            if prev_fp is not None and prev_fp != rec.same_family_fingerprint:
                raise OfflineProvenanceError(
                    f"Conflicting runtime_fingerprint across inputs for {family_key!r}: "
                    f"{prev_fp!r} vs {rec.same_family_fingerprint!r}"
                )
            seen_family_fps[family_key] = rec.same_family_fingerprint
            agreed_same_family_fp = rec.same_family_fingerprint

        if rec.declared_instrumentation is not None:
            if agreed_decl is None or (agreed_decl.kind == "none" and rec.declared_instrumentation.kind != "none"):
                agreed_decl = rec.declared_instrumentation
            elif (
                rec.declared_instrumentation.kind != "none"
                and agreed_decl.kind != "none"
                and agreed_decl.to_dict() != rec.declared_instrumentation.to_dict()
            ):
                if agreed_decl.kind != rec.declared_instrumentation.kind:
                    raise OfflineProvenanceError(
                        f"Conflicting instrumentation kinds across inputs: "
                        f"{agreed_decl.kind!r} vs {rec.declared_instrumentation.kind!r}"
                    )

    device_name_sets = [set(rec.device_names) for rec in records if rec.device_names]
    if len(device_name_sets) > 1:
        first_set = device_name_sets[0]
        for other in device_name_sets[1:]:
            if other != first_set:
                raise OfflineProvenanceError(
                    f"Conflicting device_names across inputs: {sorted(first_set)} vs {sorted(other)}"
                )

    return merged_versions, agreed_device_cap, agreed_engine_fp, agreed_decl, agreed_same_family_fp


def validate_offline_lineage(
    *,
    vllm_version_label: str,
    op_family: str,
    producer_family: str,
    executed_provider: str,
    raw_inputs: Sequence[RawInputSpec | tuple[str, Path]],
    device_sku: str | None = None,
    explicit_parent_evidence: Sequence[str | Path] | None = None,
    expected_input_sha256: Mapping[Path, str] | None = None,
    inline_engine_records: Sequence[Mapping[str, Any]] = (),
    expected_nodes: Sequence[str] = (),
    observed_nodes: Sequence[str] = (),
    expected_cells: Sequence[str] = (),
    observed_cells: Sequence[str] = (),
    expected_ranks: Sequence[int] | None = None,
    observed_ranks: Sequence[int] | None = None,
    allow_partial_engines: bool = False,
    extrapolation: ExtrapolationMetadata | None = None,
    discover_sibling_sidecars: bool = True,
    extra_sibling_sidecars: Sequence[Path] = (),
    tp_size: int = 1,
    dp_size: int = 1,
    ep_size: int = 1,
    pp_size: int = 1,
    source_revision: str | None = None,
    require_cpu_probe: bool = False,
) -> ValidatedOfflineLineage:
    """Validate original identity, parent evidence, digests, completeness, and build lineage."""
    expected_label, expected_installed = _resolve_expected_version(vllm_version_label)
    contract = get_operation_contract(expected_label, "cpu", op_family, "offline_replay")
    if executed_provider not in contract.allowed_executed_providers:
        raise OfflineProvenanceError(
            f"executed_provider={executed_provider!r} is not allowed for {contract.key!r}; "
            f"allowed: {contract.allowed_executed_providers}"
        )
    if source_revision is not None:
        validate_source_revision_token(source_revision)

    normalized_specs: list[RawInputSpec] = []
    seen_raw_paths: set[Path] = set()
    for item in raw_inputs:
        spec = item if isinstance(item, RawInputSpec) else RawInputSpec(role=item[0], path=Path(item[1]))
        resolved = spec.path.resolve()
        if resolved in seen_raw_paths:
            continue
        if not spec.path.is_file():
            if spec.required:
                raise FileNotFoundError(f"Required offline input file does not exist: {spec.path}")
            continue
        seen_raw_paths.add(resolved)
        normalized_specs.append(spec)
    if not normalized_specs:
        raise OfflineProvenanceError(f"{executed_provider}: no existing raw input files were supplied")

    raw_digests: dict[Path, str] = {}
    raw_sizes: dict[Path, int] = {}
    for spec in normalized_specs:
        resolved = spec.path.resolve()
        raw_digests[resolved] = file_sha256(spec.path)
        raw_sizes[resolved] = spec.path.stat().st_size

    parent_files: list[tuple[str, Path]] = []
    seen_parent_files: set[Path] = set()

    for explicit in explicit_parent_evidence or ():
        ev_path = Path(explicit)
        if not ev_path.is_file():
            raise FileNotFoundError(f"Parent evidence file does not exist: {ev_path}")
        resolved = ev_path.resolve()
        if resolved not in seen_parent_files:
            seen_parent_files.add(resolved)
            parent_files.append(("parent_evidence", ev_path))

    if discover_sibling_sidecars:
        for spec in normalized_specs:
            candidate = sidecar_path_for(spec.path)
            if candidate.is_file():
                resolved = candidate.resolve()
                if resolved not in seen_parent_files:
                    seen_parent_files.add(resolved)
                    parent_files.append(("parent_sidecar", candidate))
    for candidate in extra_sibling_sidecars:
        cand_path = Path(candidate)
        if cand_path.is_file():
            resolved = cand_path.resolve()
            if resolved not in seen_parent_files:
                seen_parent_files.add(resolved)
                parent_files.append(("parent_sidecar", cand_path))

    parent_records: list[_ParentRecord] = []
    for role, pfile in parent_files:
        payload = json.loads(pfile.read_text(encoding="utf-8"))
        parent_records.append(
            _parse_parent_json(
                payload,
                source_path=pfile,
                source_role=role,
                expected_vllm_label=expected_label,
                expected_installed=expected_installed,
                op_family=op_family,
                require_cpu_probe=require_cpu_probe,
            )
        )

    for rec_payload in inline_engine_records:
        parent_records.append(
            _parse_inline_record(
                rec_payload,
                expected_vllm_label=expected_label,
                expected_installed=expected_installed,
                op_family=op_family,
                require_cpu_probe=require_cpu_probe,
            )
        )

    for rec in parent_records:
        if rec.source_role in ("parent_evidence", "parent_sidecar") and rec.provenance_class == "unattested":
            raise OfflineProvenanceError(
                f"Parent evidence {rec.source_path} lacks digest bindings, worker receipts, "
                "or ProvenanceEnvelopeV2 metadata"
            )

    attested_records = [
        rec
        for rec in parent_records
        if rec.provenance_class in ("envelope_v2", "worker_receipts", "manifest", "probe_log")
    ]
    if not attested_records:
        raise OfflineProvenanceError(
            f"{executed_provider} requires verified parent provenance evidence "
            "(parent_evidence manifest, sibling *_provenance.json sidecar, worker_receipts, or probe metadata), "
            "but none was found"
        )

    bound_by_parents = _verify_digest_bindings(
        parent_records,
        raw_specs=normalized_specs,
        raw_digests=raw_digests,
        raw_sizes=raw_sizes,
        explicit_input_sha256=expected_input_sha256,
    )

    explicit_sha256_paths = {Path(p).resolve() for p in (expected_input_sha256 or ())}
    attested_parent_file_records = [
        rec
        for rec in attested_records
        if rec.source_role in ("parent_evidence", "parent_sidecar") and rec.source_path is not None
    ]
    inline_attested_by_source: dict[Path, list[_ParentRecord]] = {}
    for rec in attested_records:
        if (
            rec.source_role == "inline_record"
            and rec.provenance_class in ("worker_receipts", "probe_log")
            and rec.source_path is not None
        ):
            inline_attested_by_source.setdefault(rec.source_path.resolve(), []).append(rec)

    backing_by_raw: dict[Path, list[_ParentRecord]] = {}
    for spec in normalized_specs:
        resolved = spec.path.resolve()
        backing: list[_ParentRecord] = []
        for candidate in bound_by_parents.get(resolved, ()):
            if candidate not in backing:
                backing.append(candidate)
        if resolved in explicit_sha256_paths:
            for candidate in attested_parent_file_records:
                if candidate not in backing:
                    backing.append(candidate)
        for candidate in inline_attested_by_source.get(resolved, ()):
            if candidate not in backing:
                backing.append(candidate)
        if spec.requires_parent_binding and not backing:
            raise OfflineProvenanceError(
                f"{executed_provider}: input {spec.path} ({spec.role}) lacks verified parent provenance binding "
                "(digest binding or inline worker_receipts/probe_metadata)"
            )
        backing_by_raw[resolved] = backing

    merged_versions, agreed_cap, agreed_engine_fp, agreed_decl, agreed_same_fp = _merge_and_check_identity(
        parent_records,
        expected_vllm_label=expected_label,
        expected_installed=expected_installed,
    )

    effective_require_cpu_probe = require_cpu_probe or contract.requires_declared_instrumentation
    if effective_require_cpu_probe:
        if agreed_decl is None or agreed_decl.kind != "cpu_probe" or not agreed_engine_fp:
            raise OfflineProvenanceError(
                f"{executed_provider} requires declared_instrumentation.kind='cpu_probe' with non-empty engine_fingerprint"
            )
        final_decl = agreed_decl
    else:
        if agreed_decl is None:
            final_decl = DeclaredInstrumentation(kind="none")
        elif agreed_decl.kind in contract.allowed_instrumentation_kinds:
            final_decl = agreed_decl
        else:
            # Normalize upstream GPU hook names cleanly when the offline replay contract uses e.g. 'none'.
            final_decl = DeclaredInstrumentation(
                kind="none",
                engine_fingerprint=agreed_engine_fp,
            )

    # Check node / cell / rank completeness.
    all_expected_nodes = tuple(
        dict.fromkeys([*expected_nodes, *(n for r in parent_records for n in r.expected_nodes)])
    )
    all_observed_nodes = tuple(
        dict.fromkeys(
            [
                *observed_nodes,
                *(spec.node_id for spec in normalized_specs if spec.node_id),
                *(n for r in parent_records for n in r.observed_nodes),
            ]
        )
    )
    if all_expected_nodes and set(all_expected_nodes) != set(all_observed_nodes):
        missing = sorted(set(all_expected_nodes) - set(all_observed_nodes))
        unexpected = sorted(set(all_observed_nodes) - set(all_expected_nodes))
        raise OfflineProvenanceError(
            f"Node completeness mismatch: missing={missing}, unexpected={unexpected}"
        )

    all_expected_cells = tuple(
        dict.fromkeys([*expected_cells, *(c for r in parent_records for c in r.expected_cells)])
    )
    all_observed_cells = tuple(
        dict.fromkeys(
            [
                *observed_cells,
                *(spec.cell_id for spec in normalized_specs if spec.cell_id),
                *(c for r in parent_records for c in r.observed_cells),
            ]
        )
    )
    missing_cells = sorted(set(all_expected_cells) - set(all_observed_cells))
    unexpected_cells = sorted(set(all_observed_cells) - set(all_expected_cells))
    if all_expected_cells and not allow_partial_engines and (missing_cells or unexpected_cells):
        raise OfflineProvenanceError(
            f"Cell completeness mismatch: missing={missing_cells}, unexpected={unexpected_cells}"
        )

    expected_rank_set = set(expected_ranks) if expected_ranks is not None else None
    if expected_rank_set is None:
        topo_ranks = [
            set(r.launch_topology.resolved_expected_ranks)
            for r in parent_records
            if r.launch_topology is not None and r.launch_topology.expected_participant_ranks is not None
        ]
        if len(topo_ranks) == 1:
            expected_rank_set = topo_ranks[0]
    if expected_rank_set is not None:
        obs_ranks = set(observed_ranks) if observed_ranks is not None else {
            rk for r in parent_records for rk in r.observed_ranks
        }
        missing_ranks = sorted(expected_rank_set - obs_ranks)
        if missing_ranks:
            raise OfflineProvenanceError(f"Missing expected rank inputs: {missing_ranks}")

    extrap_meta = extrapolation or ExtrapolationMetadata()
    parent_statuses = [rec.verification_status for rec in attested_records]
    if extrap_meta.has_extrapolated_rows:
        status = least_trusted_status([*parent_statuses, "extrapolated"])
    elif allow_partial_engines and missing_cells:
        status = least_trusted_status([*parent_statuses, "partial"])
    else:
        status = least_trusted_status(parent_statuses)

    effective_device_names = tuple(
        dict.fromkeys(name for rec in parent_records for name in rec.device_names if name)
    )
    effective_sku = (device_sku or (effective_device_names[0] if effective_device_names else "cpu")).strip() or "cpu"
    if not effective_device_names:
        effective_device_names = (effective_sku,)

    offline_receipt = attest_worker_runtime(
        vllm_version_label=expected_label,
        op_family=op_family,
        mode="offline_replay",
        executed_provider=executed_provider,
        declared_instrumentation=final_decl,
        worker_kind="cpu_offline",
        global_rank=0,
        local_rank=0,
        node_rank=0,
        device_name=effective_device_names[0],
        device_capability=agreed_cap,
        platform="cpu",
        runtime_versions=merged_versions,
        require_timing_admissible=(status in _ADMISSIBLE_PARENT_STATUSES),
    )
    topology = build_single_process_topology(
        tp_size=max(1, int(tp_size)),
        dp_size=max(1, int(dp_size)),
        ep_size=max(1, int(ep_size)),
        pp_size=max(1, int(pp_size)),
        launcher="cpu_offline",
    )

    by_source_path: dict[Path, _ParentRecord] = {
        rec.source_path.resolve(): rec
        for rec in parent_records
        if rec.source_path is not None
    }
    base_parent_status = least_trusted_status(parent_statuses)
    replay_parents: list[ReplayParentRef] = []
    seen_ref_keys: set[tuple[str, str]] = set()
    for spec in normalized_specs:
        resolved = spec.path.resolve()
        spec_backing = backing_by_raw.get(resolved, ())
        if spec_backing:
            ref_status = least_trusted_status(r.verification_status for r in spec_backing)
            ref_fp = next((r.runtime_fingerprint for r in spec_backing if r.runtime_fingerprint), agreed_same_fp)
        else:
            ref_status = base_parent_status
            ref_fp = agreed_same_fp
        key = (spec.role, str(spec.path))
        if key not in seen_ref_keys:
            seen_ref_keys.add(key)
            replay_parents.append(
                ReplayParentRef(
                    role=spec.role,
                    path=str(spec.path),
                    sha256=raw_digests[resolved],
                    vllm_version_label=expected_label,
                    installed_vllm_version=expected_installed,
                    verification_status=ref_status,
                    runtime_fingerprint=ref_fp,
                    node_id=spec.node_id,
                    global_rank=spec.global_rank,
                )
            )
    for role, pfile in parent_files:
        resolved = pfile.resolve()
        if resolved in raw_digests:
            continue
        rec = by_source_path[resolved]
        key = (role, str(pfile))
        if key not in seen_ref_keys:
            seen_ref_keys.add(key)
            replay_parents.append(
                ReplayParentRef(
                    role=role,
                    path=str(pfile),
                    sha256=file_sha256(pfile),
                    vllm_version_label=expected_label,
                    installed_vllm_version=expected_installed,
                    verification_status=rec.verification_status,
                    runtime_fingerprint=rec.runtime_fingerprint,
                    node_id=rec.observed_nodes[0] if len(rec.observed_nodes) == 1 else None,
                    global_rank=rec.observed_ranks[0] if len(rec.observed_ranks) == 1 else None,
                )
            )

    raw_receipts = tuple(
        r.to_dict()
        for rec in parent_records
        for r in rec.participant_receipts
    )
    final_expected_cells = () if (allow_partial_engines and missing_cells) else all_expected_cells
    extra: dict[str, Any] = {}
    if allow_partial_engines and missing_cells:
        extra["missing_cells"] = missing_cells

    return ValidatedOfflineLineage(
        vllm_version_label=expected_label,
        installed_vllm_version=expected_installed,
        runtime_versions=merged_versions,
        runtime_fingerprint=agreed_same_fp,
        verification_status=status,
        declared_instrumentation=final_decl,
        offline_receipt=offline_receipt,
        launch_topology=topology,
        replay_parents=tuple(replay_parents),
        parent_evidence_paths=tuple(p for _, p in parent_files),
        observed_nodes=all_observed_nodes or (offline_receipt.node_id,),
        expected_nodes=all_expected_nodes,
        observed_cells=all_observed_cells,
        expected_cells=final_expected_cells,
        extrapolation=extrap_meta,
        device_sku=effective_sku,
        device_names=effective_device_names,
        device_capability=agreed_cap,
        build_variant=None,
        source_revision=source_revision,
        standalone_stamp=None,
        raw_engine_receipts=raw_receipts,
        extra_metadata=extra,
    )


def write_offline_provenance_sidecar(
    *,
    primary_artifact_path: str | Path,
    artifact_paths: Sequence[str | Path] = (),
    lineage: ValidatedOfflineLineage,
    producer_family: str,
    op_family: str,
    executed_provider: str,
    measurement_family: str,
    model_name: str | None = None,
    model_architecture_profile: str | None = None,
    model_config_sha256: str | None = None,
    quant_signature: str | None = None,
    source_revision: str | None = None,
    v1_sidecar: Mapping[str, Any] | None = None,
    sidecar_output_path: str | Path | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> tuple[ProvenanceEnvelopeV2, Path]:
    """Build, validate, and atomically write a ``ProvenanceEnvelopeV2`` offline sidecar."""
    primary = Path(primary_artifact_path)
    all_paths = tuple(Path(p) for p in (artifact_paths or (primary,)))
    digests = tuple(
        _artifact_digest_for_path(path, base_dir=primary.parent, measurement_family=measurement_family)
        for path in all_paths
    )
    primary_digest = next(
        (d.sha256 for d in digests if d.relative_path == primary.name),
        file_sha256(primary),
    )
    primary_rows = next((d.row_count for d in digests if d.sha256 == primary_digest), None)
    eff_source_rev = source_revision if source_revision is not None else lineage.source_revision
    if eff_source_rev is not None:
        validate_source_revision_token(eff_source_rev)

    merged_extra = dict(lineage.extra_metadata)
    if extra_metadata:
        merged_extra.update(extra_metadata)

    envelope = ProvenanceEnvelopeV2(
        vllm_version_label=lineage.vllm_version_label,
        installed_vllm_version=lineage.installed_vllm_version,
        platform="cpu",
        op_family=op_family,
        producer_family=producer_family,
        execution_mode="offline_replay",
        executed_provider=executed_provider,
        measurement_family=measurement_family,
        verification_status=lineage.verification_status,
        runtime_versions=dict(lineage.runtime_versions),
        declared_instrumentation=lineage.declared_instrumentation,
        launch_topology=lineage.launch_topology,
        participant_receipts=(lineage.offline_receipt,),
        device_sku=lineage.device_sku,
        device_names=lineage.device_names,
        device_capability=lineage.device_capability,
        model_name=model_name,
        model_architecture_profile=model_architecture_profile,
        model_config_sha256=model_config_sha256,
        quant_signature=quant_signature,
        build_variant=lineage.build_variant,
        source_revision=eff_source_rev,
        standalone_stamp=lineage.standalone_stamp,
        artifacts=digests,
        is_offline_reduced=True,
        replay_parents=lineage.replay_parents,
        expected_nodes=lineage.expected_nodes,
        observed_nodes=lineage.observed_nodes,
        expected_cells=lineage.expected_cells,
        observed_cells=lineage.observed_cells,
        extrapolation=lineage.extrapolation,
        extra_metadata=merged_extra,
    )
    require_admissible = lineage.verification_status in _ADMISSIBLE_PARENT_STATUSES
    validate_provenance_envelope(
        envelope,
        require_admissible_for_timing=require_admissible,
        allow_extrapolated=(lineage.verification_status == "extrapolated"),
        allow_mixed_providers=False,
    )

    base_v1: dict[str, Any] = dict(v1_sidecar) if v1_sidecar is not None else {
        "table": primary.name,
        "sha256": primary_digest,
        **({"rows": primary_rows} if primary_rows is not None else {}),
    }
    base_v1.setdefault("table", primary.name)
    base_v1.setdefault("sha256", primary_digest)
    if primary_rows is not None:
        base_v1.setdefault("rows", primary_rows)
    sidecar_payload = embed_v2_in_v1_sidecar(base_v1, envelope)
    target_sidecar = (
        Path(sidecar_output_path) if sidecar_output_path is not None else sidecar_path_for(primary)
    )
    atomic_write_json(target_sidecar, sidecar_payload)
    return envelope, target_sidecar


def quarantine_or_raise(
    *,
    allow_unverified_runtime: bool,
    error: Exception,
    target_path: str | Path,
    default_stem: str,
    vllm_version_label: str,
    producer_family: str,
    op_family: str,
    executed_provider: str | None,
    suppressed_production_paths: Sequence[str | Path] = (),
    runtime_versions: Mapping[str, str | None] | None = None,
    launch_topology: LaunchTopology | None = None,
    participant_receipts: Sequence[ParticipantReceipt | Mapping[str, Any]] = (),
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Re-raise ``error`` unless ``allow_unverified_runtime=True`` outside ``data/profiling/vllm/``."""
    ensure_unverified_runtime_output_allowed(
        (target_path, *suppressed_production_paths),
        allow_unverified_runtime=allow_unverified_runtime,
    )
    if not allow_unverified_runtime:
        raise error
    return write_unverified_debug_quarantine(
        target_path=target_path,
        default_stem=default_stem,
        vllm_version_label=vllm_version_label,
        producer_family=producer_family,
        op_family=op_family,
        execution_mode="offline_replay",
        executed_provider=executed_provider,
        errors=(str(error),),
        suppressed_production_paths=suppressed_production_paths,
        runtime_versions=runtime_versions,
        launch_topology=launch_topology,
        participant_receipts=participant_receipts,
        extra=extra,
    )


__all__ = [
    "OfflineProvenanceError",
    "RawInputSpec",
    "ValidatedOfflineLineage",
    "add_parent_evidence_arguments",
    "extract_probe_log_metadata",
    "is_metadata_record",
    "normalize_sha256_arg",
    "quarantine_or_raise",
    "sidecar_path_for",
    "validate_offline_lineage",
    "write_offline_provenance_sidecar",
]
