"""V1-safe V2 provenance envelope schema, lineage validation, and canonical digests.

Pure Python stdlib module matching ``frontier.measurement_contracts.runtime_identity.canonical_json``
without importing ``frontier.measurement_contracts`` (whose package ``__init__``
transitively loads pandas).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Iterable, Mapping

from frontier.provenance.contract import (
    DeclaredInstrumentation,
    LaunchTopology,
    ParticipantReceipt,
    ProvenanceContractError,
    STANDALONE_STAMP_PREFIX,
    validate_participant_receipts,
    validate_runtime_contract,
    validate_vllm_version,
)


class ProvenanceEnvelopeError(ValueError):
    """Raised when a provenance envelope or replay lineage fails validation."""


PROVENANCE_V1_SCHEMA = "provenance.v1"
PROVENANCE_V2_SCHEMA = "provenance.v2"

VERIFICATION_STATUSES: tuple[str, ...] = (
    "verified",
    "extrapolated",
    "development_only",
    "partial",
    "unverified_override",
    "quarantined_debug",
)
TRUST_RANK: Mapping[str, int] = {
    "verified": 5,
    "extrapolated": 4,
    "development_only": 3,
    "partial": 2,
    "unverified_override": 1,
    "quarantined_debug": 0,
}

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_FINGERPRINT_RE = re.compile(r"^[0-9a-f]{16,64}$")
_V1_LEGACY_KEYS = frozenset({"sha256", "table", "sources", "schema", "dispatch_call"})


def canonical_json(value: Any) -> str:
    """Serialize ``value`` deterministically with sorted keys and compact separators."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def canonical_sha256(value: Any) -> str:
    """Return the SHA-256 hex digest of ``canonical_json(value)``."""
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_sha256(path: str | os.PathLike[str]) -> str:
    """Return the lowercase SHA-256 hex digest of ``path`` by streaming chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_sha256_hex(value: Any, *, field_name: str = "sha256") -> str:
    """Require a lowercase 64-character SHA-256 hex digest."""
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ProvenanceEnvelopeError(
            f"{field_name} must be a 64-character lowercase hex digest, got {value!r}"
        )
    return value


def least_trusted_status(statuses: Iterable[str]) -> str:
    """Return the lowest-trust verification status across ``statuses``."""
    status_list = list(statuses)
    if not status_list:
        raise ProvenanceEnvelopeError("least_trusted_status requires at least one status")
    for status in status_list:
        if status not in TRUST_RANK:
            raise ProvenanceEnvelopeError(f"Unknown verification_status {status!r}")
    return min(status_list, key=lambda item: TRUST_RANK[item])


def _is_non_negative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _validate_relative_posix_path(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProvenanceEnvelopeError(f"{field_name} must be a non-empty relative path")
    normalized = value.replace("\\", "/")
    if normalized.startswith("/") or "\x00" in normalized:
        raise ProvenanceEnvelopeError(f"{field_name} must be relative and NUL-free: {value!r}")
    parts = [part for part in normalized.split("/") if part]
    if not parts or any(part in (".", "..") for part in parts):
        raise ProvenanceEnvelopeError(f"{field_name} cannot contain '.' or '..' segments: {value!r}")
    return "/".join(parts)


@dataclass(frozen=True)
class ArtifactDigest:
    """Measured or reduced artifact digest recorded inside a provenance envelope."""

    relative_path: str
    sha256: str
    byte_size: int
    measurement_family: str
    row_count: int | None = None

    def __post_init__(self) -> None:
        normalized = _validate_relative_posix_path(
            self.relative_path, field_name="ArtifactDigest.relative_path"
        )
        object.__setattr__(self, "relative_path", normalized)
        validate_sha256_hex(self.sha256, field_name="ArtifactDigest.sha256")
        if not _is_non_negative_int(self.byte_size):
            raise ProvenanceEnvelopeError("ArtifactDigest.byte_size must be a non-negative int")
        if not isinstance(self.measurement_family, str) or not self.measurement_family.strip():
            raise ProvenanceEnvelopeError("ArtifactDigest.measurement_family must be non-empty")
        if self.row_count is not None and not _is_non_negative_int(self.row_count):
            raise ProvenanceEnvelopeError("ArtifactDigest.row_count must be a non-negative int or None")

    def to_dict(self) -> dict[str, Any]:
        return {
            "relative_path": self.relative_path,
            "sha256": self.sha256,
            "byte_size": self.byte_size,
            "measurement_family": self.measurement_family,
            "row_count": self.row_count,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ArtifactDigest:
        if not isinstance(payload, Mapping):
            raise ProvenanceEnvelopeError("artifact entry must be a mapping")
        return cls(
            relative_path=payload.get("relative_path", ""),
            sha256=payload.get("sha256", ""),
            byte_size=payload.get("byte_size"),
            measurement_family=payload.get("measurement_family", ""),
            row_count=payload.get("row_count"),
        )


@dataclass(frozen=True)
class ReplayParentRef:
    """Parent recording or table bound to an offline-reduced / replayed artifact."""

    role: str
    path: str
    sha256: str
    vllm_version_label: str
    installed_vllm_version: str
    verification_status: str = "verified"
    runtime_fingerprint: str | None = None
    node_id: str | None = None
    global_rank: int | None = None

    def __post_init__(self) -> None:
        for field_name in ("role", "path"):
            val = getattr(self, field_name)
            if not isinstance(val, str) or not val.strip():
                raise ProvenanceEnvelopeError(f"ReplayParentRef.{field_name} must be non-empty")
        validate_sha256_hex(self.sha256, field_name="ReplayParentRef.sha256")
        try:
            validate_vllm_version(self.vllm_version_label, self.installed_vllm_version)
        except ProvenanceContractError as exc:
            raise ProvenanceEnvelopeError(str(exc)) from exc
        if self.verification_status not in TRUST_RANK:
            raise ProvenanceEnvelopeError(
                f"ReplayParentRef.verification_status {self.verification_status!r} is invalid"
            )
        if self.runtime_fingerprint is not None and (
            not isinstance(self.runtime_fingerprint, str)
            or _FINGERPRINT_RE.fullmatch(self.runtime_fingerprint) is None
        ):
            raise ProvenanceEnvelopeError(
                f"ReplayParentRef.runtime_fingerprint {self.runtime_fingerprint!r} is invalid"
            )
        if self.global_rank is not None and not _is_non_negative_int(self.global_rank):
            raise ProvenanceEnvelopeError("ReplayParentRef.global_rank must be a non-negative int")

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "path": self.path,
            "sha256": self.sha256,
            "vllm_version_label": self.vllm_version_label,
            "installed_vllm_version": self.installed_vllm_version,
            "verification_status": self.verification_status,
            "runtime_fingerprint": self.runtime_fingerprint,
            "node_id": self.node_id,
            "global_rank": self.global_rank,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ReplayParentRef:
        if not isinstance(payload, Mapping):
            raise ProvenanceEnvelopeError("replay_parent entry must be a mapping")
        return cls(
            role=payload.get("role", ""),
            path=payload.get("path", ""),
            sha256=payload.get("sha256", ""),
            vllm_version_label=payload.get("vllm_version_label", ""),
            installed_vllm_version=payload.get("installed_vllm_version", ""),
            verification_status=payload.get("verification_status", ""),
            runtime_fingerprint=payload.get("runtime_fingerprint"),
            node_id=payload.get("node_id"),
            global_rank=payload.get("global_rank"),
        )


@dataclass(frozen=True)
class ExtrapolationMetadata:
    """Explicit extrapolation flags distinguishing analytically extended rows."""

    has_extrapolated_rows: bool = False
    extrapolated_row_count: int = 0
    extrapolation_method: str | None = None
    extrapolated_keys: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.has_extrapolated_rows, bool):
            raise ProvenanceEnvelopeError("has_extrapolated_rows must be a bool")
        if not _is_non_negative_int(self.extrapolated_row_count):
            raise ProvenanceEnvelopeError("extrapolated_row_count must be a non-negative int")
        if self.has_extrapolated_rows:
            if self.extrapolated_row_count <= 0:
                raise ProvenanceEnvelopeError(
                    "has_extrapolated_rows=True requires extrapolated_row_count > 0"
                )
            if not isinstance(self.extrapolation_method, str) or not self.extrapolation_method.strip():
                raise ProvenanceEnvelopeError(
                    "has_extrapolated_rows=True requires non-empty extrapolation_method"
                )
        else:
            if self.extrapolated_row_count != 0 or self.extrapolation_method is not None or self.extrapolated_keys:
                raise ProvenanceEnvelopeError(
                    "has_extrapolated_rows=False forbids extrapolated_row_count, extrapolation_method, or extrapolated_keys"
                )
        for key in self.extrapolated_keys:
            if not isinstance(key, str) or not key.strip():
                raise ProvenanceEnvelopeError("extrapolated_keys must contain non-empty strings")

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_extrapolated_rows": self.has_extrapolated_rows,
            "extrapolated_row_count": self.extrapolated_row_count,
            "extrapolation_method": self.extrapolation_method,
            "extrapolated_keys": list(self.extrapolated_keys),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ExtrapolationMetadata:
        if not isinstance(payload, Mapping):
            raise ProvenanceEnvelopeError("extrapolation must be a mapping")
        keys = payload.get("extrapolated_keys") or ()
        if isinstance(keys, str) or not isinstance(keys, (list, tuple)):
            raise ProvenanceEnvelopeError("extrapolated_keys must be a list or tuple")
        return cls(
            has_extrapolated_rows=payload.get("has_extrapolated_rows", False),
            extrapolated_row_count=payload.get("extrapolated_row_count", 0),
            extrapolation_method=payload.get("extrapolation_method"),
            extrapolated_keys=tuple(keys),
        )


def compute_runtime_fingerprint(
    *,
    vllm_version_label: str,
    installed_vllm_version: str,
    platform: str,
    op_family: str,
    execution_mode: str,
    executed_provider: str,
    runtime_versions: Mapping[str, str | None],
    declared_instrumentation: DeclaredInstrumentation,
    device_sku: str,
    device_capability: str | None = None,
    build_variant: str | None = None,
    source_revision: str | None = None,
    standalone_stamp: str | None = None,
) -> str:
    """Compute a deterministic 16-hex fingerprint covering kernel-selecting runtime facts."""
    payload = {
        "vllm_version_label": vllm_version_label,
        "installed_vllm_version": installed_vllm_version,
        "platform": platform,
        "op_family": op_family,
        "execution_mode": execution_mode,
        "executed_provider": executed_provider,
        "runtime_versions": dict(sorted(runtime_versions.items())),
        "declared_instrumentation": declared_instrumentation.to_dict(),
        "device_sku": device_sku,
        "device_capability": device_capability,
        "build_variant": build_variant,
        "source_revision": source_revision,
        "standalone_stamp": standalone_stamp,
    }
    return canonical_sha256(payload)[:16]


@dataclass(frozen=True)
class ProvenanceEnvelopeV2:
    """Authoritative v2 provenance envelope attached to staged generations and sidecars."""

    vllm_version_label: str
    installed_vllm_version: str
    platform: str
    op_family: str
    producer_family: str
    execution_mode: str
    executed_provider: str
    measurement_family: str
    verification_status: str
    runtime_versions: Mapping[str, str | None]
    declared_instrumentation: DeclaredInstrumentation
    launch_topology: LaunchTopology
    participant_receipts: tuple[ParticipantReceipt, ...]
    device_sku: str
    device_names: tuple[str, ...]
    provenance_schema_version: str = PROVENANCE_V2_SCHEMA
    device_capability: str | None = None
    model_name: str | None = None
    model_architecture_profile: str | None = None
    model_config_sha256: str | None = None
    quant_signature: str | None = None
    build_variant: str | None = None
    source_revision: str | None = None
    standalone_stamp: str | None = None
    kernel_provenance: str | None = None
    artifacts: tuple[ArtifactDigest, ...] = ()
    replay_parents: tuple[ReplayParentRef, ...] = ()
    is_offline_reduced: bool = False
    expected_nodes: tuple[str, ...] = ()
    observed_nodes: tuple[str, ...] = ()
    expected_cells: tuple[str, ...] = ()
    observed_cells: tuple[str, ...] = ()
    extrapolation: ExtrapolationMetadata = field(default_factory=ExtrapolationMetadata)
    runtime_fingerprint: str = ""
    extra_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.provenance_schema_version != PROVENANCE_V2_SCHEMA:
            raise ProvenanceEnvelopeError(
                f"Expected provenance_schema_version={PROVENANCE_V2_SCHEMA!r}, "
                f"got {self.provenance_schema_version!r}"
            )
        for name in (
            "vllm_version_label",
            "installed_vllm_version",
            "platform",
            "op_family",
            "producer_family",
            "execution_mode",
            "executed_provider",
            "measurement_family",
            "verification_status",
            "device_sku",
        ):
            val = getattr(self, name)
            if not isinstance(val, str) or not val.strip():
                raise ProvenanceEnvelopeError(f"ProvenanceEnvelopeV2.{name} must be non-empty")
        if self.verification_status not in TRUST_RANK:
            raise ProvenanceEnvelopeError(
                f"Invalid verification_status {self.verification_status!r}; "
                f"allowed: {', '.join(VERIFICATION_STATUSES)}"
            )
        if not self.device_names or any(not isinstance(d, str) or not d.strip() for d in self.device_names):
            raise ProvenanceEnvelopeError("device_names must be a non-empty tuple of strings")
        if self.model_config_sha256 is not None:
            validate_sha256_hex(self.model_config_sha256, field_name="model_config_sha256")
        computed = compute_runtime_fingerprint(
            vllm_version_label=self.vllm_version_label,
            installed_vllm_version=self.installed_vllm_version,
            platform=self.platform,
            op_family=self.op_family,
            execution_mode=self.execution_mode,
            executed_provider=self.executed_provider,
            runtime_versions=self.runtime_versions,
            declared_instrumentation=self.declared_instrumentation,
            device_sku=self.device_sku,
            device_capability=self.device_capability,
            build_variant=self.build_variant,
            source_revision=self.source_revision,
            standalone_stamp=self.standalone_stamp,
        )
        if not self.runtime_fingerprint:
            object.__setattr__(self, "runtime_fingerprint", computed)
        elif self.runtime_fingerprint != computed:
            raise ProvenanceEnvelopeError(
                f"runtime_fingerprint mismatch: declared {self.runtime_fingerprint!r}, computed {computed!r}"
            )
        canonical_json(dict(self.extra_metadata))

    def to_dict(self) -> dict[str, Any]:
        return {
            "provenance_schema_version": self.provenance_schema_version,
            "vllm_version_label": self.vllm_version_label,
            "installed_vllm_version": self.installed_vllm_version,
            "platform": self.platform,
            "op_family": self.op_family,
            "producer_family": self.producer_family,
            "execution_mode": self.execution_mode,
            "executed_provider": self.executed_provider,
            "measurement_family": self.measurement_family,
            "verification_status": self.verification_status,
            "runtime_versions": dict(self.runtime_versions),
            "declared_instrumentation": self.declared_instrumentation.to_dict(),
            "launch_topology": self.launch_topology.to_dict(),
            "participant_receipts": [r.to_dict() for r in self.participant_receipts],
            "device_sku": self.device_sku,
            "device_names": list(self.device_names),
            "device_capability": self.device_capability,
            "model_name": self.model_name,
            "model_architecture_profile": self.model_architecture_profile,
            "model_config_sha256": self.model_config_sha256,
            "quant_signature": self.quant_signature,
            "build_variant": self.build_variant,
            "source_revision": self.source_revision,
            "standalone_stamp": self.standalone_stamp,
            "kernel_provenance": self.kernel_provenance,
            "artifacts": [a.to_dict() for a in self.artifacts],
            "replay_parents": [p.to_dict() for p in self.replay_parents],
            "is_offline_reduced": self.is_offline_reduced,
            "expected_nodes": list(self.expected_nodes),
            "observed_nodes": list(self.observed_nodes),
            "expected_cells": list(self.expected_cells),
            "observed_cells": list(self.observed_cells),
            "extrapolation": self.extrapolation.to_dict(),
            "runtime_fingerprint": self.runtime_fingerprint,
            "extra_metadata": dict(self.extra_metadata),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ProvenanceEnvelopeV2:
        if not isinstance(payload, Mapping):
            raise ProvenanceEnvelopeError("Provenance envelope payload must be a mapping")
        schema = payload.get("provenance_schema_version")
        if schema != PROVENANCE_V2_SCHEMA:
            raise ProvenanceEnvelopeError(
                f"Expected provenance_schema_version={PROVENANCE_V2_SCHEMA!r}, got {schema!r}"
            )
        raw_receipts = payload.get("participant_receipts")
        if not isinstance(raw_receipts, (list, tuple)):
            raise ProvenanceEnvelopeError("participant_receipts must be a list or tuple")
        raw_artifacts = payload.get("artifacts") or ()
        raw_parents = payload.get("replay_parents") or ()
        if not isinstance(raw_artifacts, (list, tuple)) or not isinstance(raw_parents, (list, tuple)):
            raise ProvenanceEnvelopeError("artifacts and replay_parents must be lists or tuples")
        device_names = payload.get("device_names") or ()
        if isinstance(device_names, str) or not isinstance(device_names, (list, tuple)):
            raise ProvenanceEnvelopeError("device_names must be a list or tuple")
        extra = payload.get("extra_metadata") or {}
        if not isinstance(extra, Mapping):
            raise ProvenanceEnvelopeError("extra_metadata must be a mapping")
        return cls(
            provenance_schema_version=schema,
            vllm_version_label=payload.get("vllm_version_label", ""),
            installed_vllm_version=payload.get("installed_vllm_version", ""),
            platform=payload.get("platform", ""),
            op_family=payload.get("op_family", ""),
            producer_family=payload.get("producer_family", ""),
            execution_mode=payload.get("execution_mode", ""),
            executed_provider=payload.get("executed_provider", ""),
            measurement_family=payload.get("measurement_family", ""),
            verification_status=payload.get("verification_status", ""),
            runtime_versions=payload.get("runtime_versions") or {},
            declared_instrumentation=DeclaredInstrumentation.from_dict(
                payload.get("declared_instrumentation") or {}
            ),
            launch_topology=LaunchTopology.from_dict(payload.get("launch_topology") or {}),
            participant_receipts=tuple(ParticipantReceipt.from_dict(r) for r in raw_receipts),
            device_sku=payload.get("device_sku", ""),
            device_names=tuple(device_names),
            device_capability=payload.get("device_capability"),
            model_name=payload.get("model_name"),
            model_architecture_profile=payload.get("model_architecture_profile"),
            model_config_sha256=payload.get("model_config_sha256"),
            quant_signature=payload.get("quant_signature"),
            build_variant=payload.get("build_variant"),
            source_revision=payload.get("source_revision"),
            standalone_stamp=payload.get("standalone_stamp"),
            kernel_provenance=payload.get("kernel_provenance"),
            artifacts=tuple(ArtifactDigest.from_dict(a) for a in raw_artifacts),
            replay_parents=tuple(ReplayParentRef.from_dict(p) for p in raw_parents),
            is_offline_reduced=bool(payload.get("is_offline_reduced", False)),
            expected_nodes=tuple(payload.get("expected_nodes") or ()),
            observed_nodes=tuple(payload.get("observed_nodes") or ()),
            expected_cells=tuple(payload.get("expected_cells") or ()),
            observed_cells=tuple(payload.get("observed_cells") or ()),
            extrapolation=ExtrapolationMetadata.from_dict(payload.get("extrapolation") or {}),
            runtime_fingerprint=payload.get("runtime_fingerprint", ""),
            extra_metadata=dict(extra),
        )


def _validate_replay_lineage(envelope: ProvenanceEnvelopeV2) -> None:
    is_replay = envelope.execution_mode == "offline_replay" or envelope.is_offline_reduced
    if is_replay:
        if not envelope.is_offline_reduced:
            raise ProvenanceEnvelopeError(
                "execution_mode='offline_replay' requires is_offline_reduced=True"
            )
        if not envelope.replay_parents:
            raise ProvenanceEnvelopeError(
                "Offline reduced/replayed provenance requires non-empty replay_parents"
            )
    elif envelope.replay_parents:
        raise ProvenanceEnvelopeError(
            "Non-replay provenance cannot declare replay_parents without is_offline_reduced=True"
        )

    for parent in envelope.replay_parents:
        if parent.vllm_version_label != envelope.vllm_version_label:
            raise ProvenanceEnvelopeError(
                f"Mixed-build replay parent rejected: parent {parent.path!r} has "
                f"vllm_version_label={parent.vllm_version_label!r} != {envelope.vllm_version_label!r}"
            )
        if parent.installed_vllm_version != envelope.installed_vllm_version:
            raise ProvenanceEnvelopeError(
                f"Mixed-build replay parent rejected: parent {parent.path!r} has "
                f"installed_vllm_version={parent.installed_vllm_version!r} != {envelope.installed_vllm_version!r}"
            )

    if envelope.replay_parents:
        min_parent_status = least_trusted_status(
            p.verification_status for p in envelope.replay_parents
        )
        if TRUST_RANK[envelope.verification_status] > TRUST_RANK[min_parent_status]:
            raise ProvenanceEnvelopeError(
                f"Envelope verification_status={envelope.verification_status!r} exceeds "
                f"least-trusted replay parent status {min_parent_status!r}"
            )

    if envelope.expected_nodes and set(envelope.expected_nodes) != set(envelope.observed_nodes):
        missing = sorted(set(envelope.expected_nodes) - set(envelope.observed_nodes))
        unexpected = sorted(set(envelope.observed_nodes) - set(envelope.expected_nodes))
        raise ProvenanceEnvelopeError(
            f"Node completeness mismatch: missing={missing}, unexpected={unexpected}"
        )
    if envelope.expected_cells and set(envelope.expected_cells) != set(envelope.observed_cells):
        missing = sorted(set(envelope.expected_cells) - set(envelope.observed_cells))
        unexpected = sorted(set(envelope.observed_cells) - set(envelope.expected_cells))
        raise ProvenanceEnvelopeError(
            f"Cell completeness mismatch: missing={missing}, unexpected={unexpected}"
        )


def validate_provenance_envelope(
    envelope: ProvenanceEnvelopeV2 | Mapping[str, Any],
    *,
    require_admissible_for_timing: bool = True,
    allow_extrapolated: bool = False,
    allow_mixed_providers: bool = False,
) -> ProvenanceEnvelopeV2:
    """Validate a v2 provenance envelope, its runtime contracts, receipts, and lineage."""
    env = (
        envelope
        if isinstance(envelope, ProvenanceEnvelopeV2)
        else ProvenanceEnvelopeV2.from_dict(envelope)
    )

    try:
        validate_vllm_version(env.vllm_version_label, env.installed_vllm_version)
        contract = validate_runtime_contract(
            vllm_version_label=env.vllm_version_label,
            platform=env.platform,
            op_family=env.op_family,
            mode=env.execution_mode,
            runtime_versions=env.runtime_versions,
            executed_provider=env.executed_provider,
            declared_instrumentation=env.declared_instrumentation,
            standalone_stamp=env.standalone_stamp,
            require_timing_admissible=require_admissible_for_timing,
        )
        validate_participant_receipts(
            env.participant_receipts,
            env.launch_topology,
            expected_vllm_version_label=env.vllm_version_label,
            expected_platform=env.platform,
            expected_op_family=env.op_family,
            expected_mode=env.execution_mode,
            require_timing_admissible=require_admissible_for_timing,
            allow_mixed_providers=allow_mixed_providers,
        )
    except ProvenanceContractError as exc:
        raise ProvenanceEnvelopeError(str(exc)) from exc

    if env.extrapolation.has_extrapolated_rows and env.verification_status == "verified":
        raise ProvenanceEnvelopeError(
            "Envelope with has_extrapolated_rows=True cannot claim verification_status='verified'"
        )
    if (not contract.admissible_for_timing or not env.declared_instrumentation.admissible_for_timing) and (
        env.verification_status in ("verified", "extrapolated")
    ):
        raise ProvenanceEnvelopeError(
            f"Non-admissible contract/instrumentation cannot claim verification_status={env.verification_status!r}"
        )
    if (
        env.execution_mode == "standalone"
        or env.executed_provider.startswith(STANDALONE_STAMP_PREFIX)
    ) and env.kernel_provenance is not None:
        if not env.kernel_provenance.startswith(STANDALONE_STAMP_PREFIX):
            raise ProvenanceEnvelopeError(
                f"Standalone kernel_provenance must start with 'standalone_', got {env.kernel_provenance!r}"
            )

    _validate_replay_lineage(env)

    if require_admissible_for_timing:
        allowed_statuses = ("verified", "extrapolated") if allow_extrapolated else ("verified",)
        if env.verification_status not in allowed_statuses:
            raise ProvenanceEnvelopeError(
                f"verification_status={env.verification_status!r} is not admissible "
                f"(allowed: {allowed_statuses})"
            )

    return env


def envelope_digest(envelope: ProvenanceEnvelopeV2 | Mapping[str, Any]) -> str:
    """Return the canonical SHA-256 digest of a validated v2 provenance envelope."""
    env = (
        envelope
        if isinstance(envelope, ProvenanceEnvelopeV2)
        else ProvenanceEnvelopeV2.from_dict(envelope)
    )
    return canonical_sha256(env.to_dict())


def detect_provenance_schema_version(payload: Mapping[str, Any]) -> str:
    """Classify a provenance JSON sidecar as ``provenance.v2`` or legacy ``provenance.v1``."""
    if not isinstance(payload, Mapping) or not payload:
        raise ProvenanceEnvelopeError("Provenance sidecar payload must be a non-empty mapping")
    if payload.get("provenance_schema_version") == PROVENANCE_V2_SCHEMA or "provenance_v2" in payload:
        return PROVENANCE_V2_SCHEMA
    if _V1_LEGACY_KEYS & set(payload):
        return PROVENANCE_V1_SCHEMA
    raise ProvenanceEnvelopeError("Unrecognized provenance sidecar payload format")


def embed_v2_in_v1_sidecar(
    v1_sidecar: Mapping[str, Any],
    envelope: ProvenanceEnvelopeV2,
) -> dict[str, Any]:
    """Attach a validated v2 envelope inside ``provenance_v2`` while preserving v1 keys."""
    if not isinstance(v1_sidecar, Mapping):
        raise ProvenanceEnvelopeError("v1_sidecar must be a mapping")
    top_sha = v1_sidecar.get("sha256")
    if top_sha is not None and envelope.artifacts:
        artifact_digests = {a.sha256 for a in envelope.artifacts}
        if top_sha not in artifact_digests:
            raise ProvenanceEnvelopeError(
                f"v1 sidecar sha256={top_sha!r} does not match any artifact digest in provenance_v2"
            )
    merged = dict(v1_sidecar)
    merged["provenance_v2"] = envelope.to_dict()
    return merged


def extract_provenance_envelope(
    payload: Mapping[str, Any],
) -> ProvenanceEnvelopeV2 | None:
    """Extract a v2 provenance envelope if present; return ``None`` for v1-only sidecars."""
    schema = detect_provenance_schema_version(payload)
    if schema == PROVENANCE_V1_SCHEMA:
        return None
    if payload.get("provenance_schema_version") == PROVENANCE_V2_SCHEMA:
        return ProvenanceEnvelopeV2.from_dict(payload)
    nested = payload.get("provenance_v2")
    env = ProvenanceEnvelopeV2.from_dict(nested)
    top_sha = payload.get("sha256")
    if top_sha is not None and env.artifacts:
        if top_sha not in {a.sha256 for a in env.artifacts}:
            raise ProvenanceEnvelopeError(
                f"v1 sidecar sha256={top_sha!r} disagrees with embedded provenance_v2 artifacts"
            )
    return env


__all__ = [
    "ArtifactDigest",
    "ExtrapolationMetadata",
    "PROVENANCE_V1_SCHEMA",
    "PROVENANCE_V2_SCHEMA",
    "ProvenanceEnvelopeError",
    "ProvenanceEnvelopeV2",
    "ReplayParentRef",
    "TRUST_RANK",
    "VERIFICATION_STATUSES",
    "canonical_json",
    "canonical_sha256",
    "compute_runtime_fingerprint",
    "detect_provenance_schema_version",
    "embed_v2_in_v1_sidecar",
    "envelope_digest",
    "extract_provenance_envelope",
    "file_sha256",
    "least_trusted_status",
    "validate_provenance_envelope",
    "validate_sha256_hex",
]
