"""Immutable per-family staged-generation manifests and atomic pointer resolution.

Layout under any profiling root ``<root_dir>``::

    <root_dir>/
      current.<producer_family>
      generations/
        <producer_family>/
          <gen_id>/
            manifest.json
            <staged artifacts...>

Each producer family owns its own ``generations/<producer_family>/`` namespace
and ``current.<producer_family>`` pointer so sibling families and flat Route 2
legacy files sharing the same root directory never shadow each other.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Mapping

from frontier.provenance.contract import ProvenanceContractError, validate_vllm_version
from frontier.provenance.envelope import (
    ProvenanceEnvelopeError,
    ProvenanceEnvelopeV2,
    canonical_json,
    canonical_sha256,
    file_sha256,
    validate_provenance_envelope,
    validate_sha256_hex,
)


class GenerationManifestError(ValueError):
    """Raised when a staged generation manifest or pointer fails validation."""


class GenerationImmutabilityError(GenerationManifestError):
    """Raised when attempting to mutate or overwrite an existing generation."""


GENERATION_MANIFEST_SCHEMA = "generation_manifest.v1"
CURRENT_POINTER_SCHEMA = "generation_pointer.v1"
GENERATIONS_DIR_NAME = "generations"
CURRENT_POINTER_PREFIX = "current."

COVERAGE_STATUSES: tuple[str, ...] = ("complete", "partial", "failed")
_GEN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


@dataclass(frozen=True)
class ProducerFamilySpec:
    """Closed registry entry for one admissible or development producer family."""

    family_id: str
    op_family: str
    multi_file: bool
    admitted_by_default: bool
    description: str


PRODUCER_FAMILIES: Mapping[str, ProducerFamilySpec] = {
    entry.family_id: entry
    for entry in (
        ProducerFamilySpec(
            family_id="linear_op",
            op_family="linear_op",
            multi_file=False,
            admitted_by_default=True,
            description="Linear operator timing tables (linear_op*.csv).",
        ),
        ProducerFamilySpec(
            family_id="moe",
            op_family="moe",
            multi_file=False,
            admitted_by_default=True,
            description="MoE routing/shuffling/grouped-GEMM timing tables (moe*.csv).",
        ),
        ProducerFamilySpec(
            family_id="attention",
            op_family="attention",
            multi_file=True,
            admitted_by_default=True,
            description="Dense/GQA/mixed/MLA attention bundle (up to 4 CSVs + YAML).",
        ),
        ProducerFamilySpec(
            family_id="dsa_attention",
            op_family="dsa_attention",
            multi_file=True,
            admitted_by_default=True,
            description="DSA attention tables and aggregation summary.",
        ),
        ProducerFamilySpec(
            family_id="dsv4_attention",
            op_family="dsv4_attention",
            multi_file=True,
            admitted_by_default=True,
            description="DeepSeek-V4 eager/graph-replay attention tables.",
        ),
        ProducerFamilySpec(
            family_id="step5_attention",
            op_family="step5_attention",
            multi_file=True,
            admitted_by_default=False,
            description="Incremental Step-5 attention tables (development-only, admitted=False).",
        ),
        ProducerFamilySpec(
            family_id="gdn_attention",
            op_family="gdn_attention",
            multi_file=False,
            admitted_by_default=True,
            description="ROCm Gated-Delta-Net attention timing table (gdn.csv).",
        ),
        ProducerFamilySpec(
            family_id="collectives",
            op_family="collectives",
            multi_file=True,
            admitted_by_default=True,
            description="Collective benchmark bundle (summary.csv, forward_totals.csv, all_reduce.csv).",
        ),
        ProducerFamilySpec(
            family_id="step5_decode_sequence",
            op_family="collectives",
            multi_file=True,
            admitted_by_default=True,
            description="Step-5 decode sequence bundle (sequence_summary.csv, sequence_totals.csv, sequence_checks.json).",
        ),
        ProducerFamilySpec(
            family_id="nixl_kv_read",
            op_family="nixl_kv_read",
            multi_file=False,
            admitted_by_default=True,
            description="NIXL KV read benchmark summary or reduced nixl_read_cost.v2 JSON.",
        ),
        ProducerFamilySpec(
            family_id="kernel_gap",
            op_family="kernel_gap",
            multi_file=False,
            admitted_by_default=True,
            description="Per-kernel device gap table (kernel_gap.csv).",
        ),
        ProducerFamilySpec(
            family_id="engine_step_ops",
            op_family="engine_step_ops",
            multi_file=True,
            admitted_by_default=True,
            description="Engine-step overhead tables (input_preparation/sampling/kv_cache_blocks).",
        ),
        ProducerFamilySpec(
            family_id="cpu_overhead",
            op_family="cpu_overhead",
            multi_file=True,
            admitted_by_default=True,
            description="CPU overhead eager + kernel_only tables.",
        ),
        ProducerFamilySpec(
            family_id="pp_stage_boundary",
            op_family="pp_stage_boundary",
            multi_file=True,
            admitted_by_default=True,
            description="Pipeline stage-boundary overhead tables.",
        ),
    )
}


def validate_producer_family(producer_family: str) -> ProducerFamilySpec:
    """Return the closed ``ProducerFamilySpec`` or fail closed if unknown."""
    spec = PRODUCER_FAMILIES.get(producer_family)
    if spec is None:
        raise GenerationManifestError(
            f"Unknown producer_family {producer_family!r}; allowed: {', '.join(sorted(PRODUCER_FAMILIES))}"
        )
    return spec


def validate_generation_id(generation_id: str) -> str:
    """Validate an immutable generation identifier free of traversal segments."""
    if (
        not isinstance(generation_id, str)
        or generation_id in (".", "..")
        or _GEN_ID_RE.fullmatch(generation_id) is None
    ):
        raise GenerationManifestError(
            f"Invalid generation_id {generation_id!r}; must match {_GEN_ID_RE.pattern!r}"
        )
    return generation_id


def generation_dir(
    root_dir: str | os.PathLike[str],
    producer_family: str,
    generation_id: str,
) -> Path:
    """Return ``<root_dir>/generations/<producer_family>/<generation_id>``."""
    validate_producer_family(producer_family)
    validate_generation_id(generation_id)
    return Path(root_dir) / GENERATIONS_DIR_NAME / producer_family / generation_id


def manifest_path(
    root_dir: str | os.PathLike[str],
    producer_family: str,
    generation_id: str,
) -> Path:
    """Return ``<root_dir>/generations/<producer_family>/<generation_id>/manifest.json``."""
    return generation_dir(root_dir, producer_family, generation_id) / "manifest.json"


def current_pointer_path(
    root_dir: str | os.PathLike[str],
    producer_family: str,
) -> Path:
    """Return ``<root_dir>/current.<producer_family>``."""
    validate_producer_family(producer_family)
    return Path(root_dir) / f"{CURRENT_POINTER_PREFIX}{producer_family}"


def _is_non_negative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _validate_relpath(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise GenerationManifestError(f"{field_name} must be a non-empty relative path")
    normalized = value.replace("\\", "/")
    if normalized.startswith("/") or "\x00" in normalized:
        raise GenerationManifestError(f"{field_name} must be relative and NUL-free: {value!r}")
    parts = [part for part in normalized.split("/") if part]
    if not parts or any(part in (".", "..") for part in parts):
        raise GenerationManifestError(f"{field_name} cannot contain '.' or '..' segments: {value!r}")
    return "/".join(parts)


def _resolve_confined_path(base_dir: Path, relpath: str) -> Path:
    normalized = _validate_relpath(relpath, field_name="staged_relpath")
    base_resolved = base_dir.resolve()
    current = base_dir
    for part in normalized.split("/"):
        current = current / part
        if current.is_symlink():
            raise GenerationManifestError(
                f"Symlink component forbidden inside staged generation: {current}"
            )
    resolved = current.resolve()
    if not resolved.is_relative_to(base_resolved):
        raise GenerationManifestError(
            f"Staged path {current} escapes generation root {base_dir}"
        )
    return current


@dataclass(frozen=True)
class ExpectedFileRecord:
    """Expected staged output artifact tracked inside a generation manifest."""

    logical_name: str
    staged_relpath: str
    measurement_family: str
    sha256: str | None = None
    byte_size: int | None = None
    row_count: int | None = None
    present: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "logical_name",
            _validate_relpath(self.logical_name, field_name="ExpectedFileRecord.logical_name"),
        )
        object.__setattr__(
            self,
            "staged_relpath",
            _validate_relpath(self.staged_relpath, field_name="ExpectedFileRecord.staged_relpath"),
        )
        if not isinstance(self.measurement_family, str) or not self.measurement_family.strip():
            raise GenerationManifestError("ExpectedFileRecord.measurement_family must be non-empty")
        if not isinstance(self.present, bool):
            raise GenerationManifestError("ExpectedFileRecord.present must be a bool")
        if self.present:
            try:
                validate_sha256_hex(self.sha256, field_name="ExpectedFileRecord.sha256")
            except ProvenanceEnvelopeError as exc:
                raise GenerationManifestError(str(exc)) from exc
            if not _is_non_negative_int(self.byte_size):
                raise GenerationManifestError("ExpectedFileRecord.byte_size must be a non-negative int")
        elif self.sha256 is not None:
            try:
                validate_sha256_hex(self.sha256, field_name="ExpectedFileRecord.sha256")
            except ProvenanceEnvelopeError as exc:
                raise GenerationManifestError(str(exc)) from exc
        if self.row_count is not None and not _is_non_negative_int(self.row_count):
            raise GenerationManifestError("ExpectedFileRecord.row_count must be a non-negative int or None")

    def to_dict(self) -> dict[str, Any]:
        return {
            "logical_name": self.logical_name,
            "staged_relpath": self.staged_relpath,
            "measurement_family": self.measurement_family,
            "sha256": self.sha256,
            "byte_size": self.byte_size,
            "row_count": self.row_count,
            "present": self.present,
        }

    @classmethod
    def from_dict(cls, logical_name: str, payload: Mapping[str, Any]) -> ExpectedFileRecord:
        if not isinstance(payload, Mapping):
            raise GenerationManifestError("expected_files entry must be a mapping")
        entry_name = payload.get("logical_name", logical_name)
        if entry_name != logical_name:
            raise GenerationManifestError(
                f"expected_files key {logical_name!r} disagrees with logical_name {entry_name!r}"
            )
        return cls(
            logical_name=logical_name,
            staged_relpath=payload.get("staged_relpath", ""),
            measurement_family=payload.get("measurement_family", ""),
            sha256=payload.get("sha256"),
            byte_size=payload.get("byte_size"),
            row_count=payload.get("row_count"),
            present=payload.get("present", True),
        )


@dataclass(frozen=True)
class GenerationManifest:
    """Immutable per-family staged generation manifest."""

    producer_family: str
    generation_id: str
    vllm_version_label: str
    installed_vllm_version: str
    coverage_status: str
    admitted: bool
    expected_files: Mapping[str, ExpectedFileRecord]
    expected_cases: tuple[str, ...]
    observed_cases: tuple[str, ...]
    expected_measurement_families: tuple[str, ...]
    observed_measurement_families: tuple[str, ...]
    expected_ranks: tuple[int, ...]
    contributing_ranks: tuple[int, ...]
    provenance: ProvenanceEnvelopeV2
    provenance_sha256: str = ""
    created_at_utc: str = ""
    schema_version: str = GENERATION_MANIFEST_SCHEMA

    def __post_init__(self) -> None:
        if self.schema_version != GENERATION_MANIFEST_SCHEMA:
            raise GenerationManifestError(
                f"Expected schema_version={GENERATION_MANIFEST_SCHEMA!r}, got {self.schema_version!r}"
            )
        validate_producer_family(self.producer_family)
        validate_generation_id(self.generation_id)
        try:
            validate_vllm_version(self.vllm_version_label, self.installed_vllm_version)
        except ProvenanceContractError as exc:
            raise GenerationManifestError(str(exc)) from exc
        if self.coverage_status not in COVERAGE_STATUSES:
            raise GenerationManifestError(
                f"Invalid coverage_status {self.coverage_status!r}; allowed: {', '.join(COVERAGE_STATUSES)}"
            )
        if not isinstance(self.admitted, bool):
            raise GenerationManifestError("GenerationManifest.admitted must be a bool")
        if not isinstance(self.expected_files, Mapping) or not self.expected_files:
            raise GenerationManifestError("GenerationManifest.expected_files must be a non-empty mapping")
        for key, record in self.expected_files.items():
            if not isinstance(record, ExpectedFileRecord) or record.logical_name != key:
                raise GenerationManifestError(
                    f"expected_files[{key!r}] must be an ExpectedFileRecord with matching logical_name"
                )
        if not isinstance(self.provenance, ProvenanceEnvelopeV2):
            raise GenerationManifestError("GenerationManifest.provenance must be ProvenanceEnvelopeV2")
        computed_prov_sha = canonical_sha256(self.provenance.to_dict())
        if not self.provenance_sha256:
            object.__setattr__(self, "provenance_sha256", computed_prov_sha)
        elif self.provenance_sha256 != computed_prov_sha:
            raise GenerationManifestError(
                f"provenance_sha256 mismatch: declared {self.provenance_sha256!r}, computed {computed_prov_sha!r}"
            )
        if not self.created_at_utc:
            object.__setattr__(
                self,
                "created_at_utc",
                datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "producer_family": self.producer_family,
            "generation_id": self.generation_id,
            "vllm_version_label": self.vllm_version_label,
            "installed_vllm_version": self.installed_vllm_version,
            "coverage_status": self.coverage_status,
            "admitted": self.admitted,
            "expected_files": {
                key: self.expected_files[key].to_dict()
                for key in sorted(self.expected_files)
            },
            "expected_cases": list(self.expected_cases),
            "observed_cases": list(self.observed_cases),
            "expected_measurement_families": list(self.expected_measurement_families),
            "observed_measurement_families": list(self.observed_measurement_families),
            "expected_ranks": list(self.expected_ranks),
            "contributing_ranks": list(self.contributing_ranks),
            "provenance": self.provenance.to_dict(),
            "provenance_sha256": self.provenance_sha256,
            "created_at_utc": self.created_at_utc,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> GenerationManifest:
        if not isinstance(payload, Mapping):
            raise GenerationManifestError("Generation manifest payload must be a mapping")
        raw_files = payload.get("expected_files")
        if not isinstance(raw_files, Mapping) or not raw_files:
            raise GenerationManifestError("manifest expected_files must be a non-empty mapping")
        files = {
            str(key): ExpectedFileRecord.from_dict(str(key), value)
            for key, value in raw_files.items()
        }
        return cls(
            schema_version=payload.get("schema_version", ""),
            producer_family=payload.get("producer_family", ""),
            generation_id=payload.get("generation_id", ""),
            vllm_version_label=payload.get("vllm_version_label", ""),
            installed_vllm_version=payload.get("installed_vllm_version", ""),
            coverage_status=payload.get("coverage_status", ""),
            admitted=payload.get("admitted"),
            expected_files=files,
            expected_cases=tuple(payload.get("expected_cases") or ()),
            observed_cases=tuple(payload.get("observed_cases") or ()),
            expected_measurement_families=tuple(payload.get("expected_measurement_families") or ()),
            observed_measurement_families=tuple(payload.get("observed_measurement_families") or ()),
            expected_ranks=tuple(payload.get("expected_ranks") or ()),
            contributing_ranks=tuple(payload.get("contributing_ranks") or ()),
            provenance=ProvenanceEnvelopeV2.from_dict(payload.get("provenance") or {}),
            provenance_sha256=payload.get("provenance_sha256", ""),
            created_at_utc=payload.get("created_at_utc", ""),
        )


def validate_generation_manifest(
    manifest: GenerationManifest | Mapping[str, Any],
    *,
    generation_root: Path | None = None,
    require_complete: bool = True,
    require_admitted: bool = True,
    allow_extrapolated: bool = False,
) -> GenerationManifest:
    """Validate a staged generation manifest, its completeness, and on-disk digests."""
    parsed = (
        manifest
        if isinstance(manifest, GenerationManifest)
        else GenerationManifest.from_dict(manifest)
    )
    family_spec = validate_producer_family(parsed.producer_family)

    if parsed.provenance.producer_family != parsed.producer_family:
        raise GenerationManifestError(
            f"Manifest producer_family={parsed.producer_family!r} disagrees with "
            f"provenance.producer_family={parsed.provenance.producer_family!r}"
        )
    if parsed.provenance.op_family != family_spec.op_family:
        raise GenerationManifestError(
            f"Producer family {parsed.producer_family!r} expects op_family={family_spec.op_family!r}, "
            f"got {parsed.provenance.op_family!r}"
        )
    if parsed.provenance.vllm_version_label != parsed.vllm_version_label:
        raise GenerationManifestError(
            f"Manifest vllm_version_label={parsed.vllm_version_label!r} disagrees with "
            f"provenance {parsed.provenance.vllm_version_label!r}"
        )
    if parsed.provenance.installed_vllm_version != parsed.installed_vllm_version:
        raise GenerationManifestError(
            f"Manifest installed_vllm_version={parsed.installed_vllm_version!r} disagrees with "
            f"provenance {parsed.provenance.installed_vllm_version!r}"
        )

    if not family_spec.admitted_by_default and parsed.admitted:
        raise GenerationManifestError(
            f"Producer family {parsed.producer_family!r} is development-only and must keep admitted=False"
        )
    if parsed.coverage_status != "complete" and parsed.admitted:
        raise GenerationManifestError(
            f"Incomplete generation (coverage_status={parsed.coverage_status!r}) cannot set admitted=True"
        )
    if parsed.provenance.verification_status not in ("verified", "extrapolated") and parsed.admitted:
        raise GenerationManifestError(
            f"verification_status={parsed.provenance.verification_status!r} cannot set admitted=True"
        )
    if require_admitted and not parsed.admitted:
        raise GenerationManifestError(
            f"Generation {parsed.producer_family}/{parsed.generation_id} has admitted=False"
        )

    # Validate the embedded provenance envelope.
    try:
        validate_provenance_envelope(
            parsed.provenance,
            require_admissible_for_timing=require_admitted,
            allow_extrapolated=allow_extrapolated,
        )
    except ProvenanceEnvelopeError as exc:
        raise GenerationManifestError(f"Generation provenance invalid: {exc}") from exc

    if require_complete:
        if parsed.coverage_status != "complete":
            raise GenerationManifestError(
                f"Generation {parsed.producer_family}/{parsed.generation_id} is incomplete: "
                f"coverage_status={parsed.coverage_status!r}"
            )
        if not parsed.expected_cases:
            raise GenerationManifestError("Complete generation requires non-empty expected_cases")
        if set(parsed.expected_cases) != set(parsed.observed_cases):
            missing_cases = sorted(set(parsed.expected_cases) - set(parsed.observed_cases))
            extra_cases = sorted(set(parsed.observed_cases) - set(parsed.expected_cases))
            raise GenerationManifestError(
                f"Case completeness mismatch: missing={missing_cases}, unexpected={extra_cases}"
            )
        if not parsed.expected_measurement_families:
            raise GenerationManifestError(
                "Complete generation requires non-empty expected_measurement_families"
            )
        if set(parsed.expected_measurement_families) != set(parsed.observed_measurement_families):
            missing_fam = sorted(
                set(parsed.expected_measurement_families) - set(parsed.observed_measurement_families)
            )
            extra_fam = sorted(
                set(parsed.observed_measurement_families) - set(parsed.expected_measurement_families)
            )
            raise GenerationManifestError(
                f"Measurement family mismatch: missing={missing_fam}, unexpected={extra_fam}"
            )
        if not parsed.expected_ranks:
            raise GenerationManifestError("Complete generation requires non-empty expected_ranks")
        if set(parsed.expected_ranks) != set(parsed.contributing_ranks):
            missing_ranks = sorted(set(parsed.expected_ranks) - set(parsed.contributing_ranks))
            extra_ranks = sorted(set(parsed.contributing_ranks) - set(parsed.expected_ranks))
            raise GenerationManifestError(
                f"Contributing rank mismatch: missing={missing_ranks}, unexpected={extra_ranks}"
            )
        receipt_ranks = {r.global_rank for r in parsed.provenance.participant_receipts}
        if receipt_ranks != set(parsed.contributing_ranks):
            raise GenerationManifestError(
                f"contributing_ranks {sorted(parsed.contributing_ranks)} disagrees with "
                f"participant_receipts ranks {sorted(receipt_ranks)}"
            )

        for logical_name, entry in parsed.expected_files.items():
            if not entry.present:
                raise GenerationManifestError(
                    f"Expected artifact {logical_name!r} is missing (present=False)"
                )
            if entry.measurement_family not in parsed.expected_measurement_families:
                raise GenerationManifestError(
                    f"Artifact {logical_name!r} measurement_family={entry.measurement_family!r} "
                    f"not in expected_measurement_families={parsed.expected_measurement_families}"
                )
            if generation_root is not None:
                staged_file = _resolve_confined_path(generation_root, entry.staged_relpath)
                if not staged_file.is_file():
                    raise GenerationManifestError(
                        f"Missing staged artifact on disk: {staged_file}"
                    )
                actual_size = staged_file.stat().st_size
                if actual_size != entry.byte_size:
                    raise GenerationManifestError(
                        f"Staged artifact {staged_file} byte size {actual_size} != expected {entry.byte_size}"
                    )
                actual_digest = file_sha256(staged_file)
                if actual_digest != entry.sha256:
                    raise GenerationManifestError(
                        f"Staged artifact {staged_file} sha256 {actual_digest} != expected {entry.sha256}"
                    )

    return parsed


def atomic_write_text(path: str | os.PathLike[str], content: str) -> Path:
    """Atomically write ``content`` via same-directory temp file, fsync, and ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.tmp.", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def atomic_write_json(path: str | os.PathLike[str], payload: Mapping[str, Any]) -> Path:
    """Atomically serialize ``payload`` as deterministic formatted JSON."""
    canonical_json(payload)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    return atomic_write_text(path, text)


def write_generation_manifest(
    root_dir: str | os.PathLike[str],
    manifest: GenerationManifest,
    *,
    require_complete: bool = True,
    require_admitted: bool = False,
    allow_extrapolated: bool = False,
) -> Path:
    """Persist an immutable ``manifest.json`` under ``generations/<producer_family>/<gen_id>/``."""
    gen_root = generation_dir(root_dir, manifest.producer_family, manifest.generation_id)
    target = gen_root / "manifest.json"
    if target.exists() or target.is_symlink():
        raise GenerationImmutabilityError(
            f"Generation {manifest.producer_family}/{manifest.generation_id} already exists at {target}"
        )
    validate_generation_manifest(
        manifest,
        generation_root=gen_root,
        require_complete=require_complete,
        require_admitted=require_admitted,
        allow_extrapolated=allow_extrapolated,
    )
    return atomic_write_json(target, manifest.to_dict())


def swap_current_pointer(
    root_dir: str | os.PathLike[str],
    manifest: GenerationManifest,
    *,
    allow_extrapolated: bool = False,
) -> Path:
    """Atomically swap ``current.<producer_family>`` to a validated complete generation."""
    gen_root = generation_dir(root_dir, manifest.producer_family, manifest.generation_id)
    target_manifest = gen_root / "manifest.json"
    if not target_manifest.is_file() or target_manifest.is_symlink():
        raise GenerationManifestError(
            f"Cannot swap current.{manifest.producer_family}: missing manifest {target_manifest}"
        )
    on_disk = json.loads(target_manifest.read_text(encoding="utf-8"))
    validate_generation_manifest(
        on_disk,
        generation_root=gen_root,
        require_complete=True,
        require_admitted=False,
        allow_extrapolated=allow_extrapolated,
    )
    manifest_sha = file_sha256(target_manifest)
    pointer_payload = {
        "schema_version": CURRENT_POINTER_SCHEMA,
        "producer_family": manifest.producer_family,
        "generation_id": manifest.generation_id,
        "manifest_relpath": f"{GENERATIONS_DIR_NAME}/{manifest.producer_family}/{manifest.generation_id}/manifest.json",
        "manifest_sha256": manifest_sha,
    }
    return atomic_write_json(
        current_pointer_path(root_dir, manifest.producer_family),
        pointer_payload,
    )


@dataclass(frozen=True)
class ResolvedGenerationFile:
    """Resolved Route 1 staged artifact pinned to an immutable generation."""

    manifest: GenerationManifest
    file_entry: ExpectedFileRecord
    file_path: Path
    manifest_path: Path
    manifest_sha256: str


def resolve_current_generation(
    root_dir: str | os.PathLike[str],
    producer_family: str,
    *,
    require_admitted: bool = True,
    allow_extrapolated: bool = False,
) -> tuple[GenerationManifest, Path, str] | None:
    """Resolve and validate ``current.<producer_family>`` if present under ``root_dir``."""
    validate_producer_family(producer_family)
    root = Path(root_dir)
    pointer_file = current_pointer_path(root, producer_family)
    if not pointer_file.exists() and not pointer_file.is_symlink():
        return None
    if pointer_file.is_symlink():
        raise GenerationManifestError(f"Symlink current pointer is forbidden: {pointer_file}")
    try:
        pointer = json.loads(pointer_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GenerationManifestError(f"Malformed current pointer {pointer_file}: {exc}") from exc
    if not isinstance(pointer, Mapping) or pointer.get("schema_version") != CURRENT_POINTER_SCHEMA:
        raise GenerationManifestError(
            f"Unsupported current pointer schema in {pointer_file}"
        )
    if pointer.get("producer_family") != producer_family:
        raise GenerationManifestError(
            f"Pointer {pointer_file} producer_family={pointer.get('producer_family')!r} != {producer_family!r}"
        )
    gen_id = validate_generation_id(str(pointer.get("generation_id", "")))
    expected_relpath = f"{GENERATIONS_DIR_NAME}/{producer_family}/{gen_id}/manifest.json"
    if pointer.get("manifest_relpath") != expected_relpath:
        raise GenerationManifestError(
            f"Pointer {pointer_file} manifest_relpath={pointer.get('manifest_relpath')!r} != {expected_relpath!r}"
        )
    try:
        expected_manifest_sha = validate_sha256_hex(
            pointer.get("manifest_sha256"), field_name="manifest_sha256"
        )
    except ProvenanceEnvelopeError as exc:
        raise GenerationManifestError(str(exc)) from exc

    gen_root = generation_dir(root, producer_family, gen_id)
    m_path = _resolve_confined_path(root, expected_relpath)
    if not m_path.is_file():
        raise GenerationManifestError(f"Pointer {pointer_file} targets missing manifest {m_path}")
    actual_manifest_sha = file_sha256(m_path)
    if actual_manifest_sha != expected_manifest_sha:
        raise GenerationManifestError(
            f"Manifest digest mismatch for {m_path}: actual {actual_manifest_sha} != pointer {expected_manifest_sha}"
        )
    manifest_payload = json.loads(m_path.read_text(encoding="utf-8"))
    validated = validate_generation_manifest(
        manifest_payload,
        generation_root=gen_root,
        require_complete=True,
        require_admitted=require_admitted,
        allow_extrapolated=allow_extrapolated,
    )
    if validated.generation_id != gen_id:
        raise GenerationManifestError(
            f"Manifest generation_id={validated.generation_id!r} disagrees with pointer {gen_id!r}"
        )
    return validated, m_path, actual_manifest_sha


def resolve_logical_file_in_root(
    root_dir: str | os.PathLike[str],
    logical_name: str,
    *,
    producer_family: str | None = None,
    require_admitted: bool = True,
    allow_extrapolated: bool = False,
) -> ResolvedGenerationFile | None:
    """Resolve ``logical_name`` via per-family ``current.<family>`` pointers without shadowing."""
    normalized_name = _validate_relpath(logical_name, field_name="logical_name")
    root = Path(root_dir)
    candidate_families = (
        (producer_family,) if producer_family is not None else tuple(sorted(PRODUCER_FAMILIES))
    )
    matches: list[ResolvedGenerationFile] = []
    for family in candidate_families:
        resolved = resolve_current_generation(
            root,
            family,
            require_admitted=require_admitted,
            allow_extrapolated=allow_extrapolated,
        )
        if resolved is None:
            continue
        manifest, m_path, m_sha = resolved
        entry = manifest.expected_files.get(normalized_name)
        if entry is None:
            continue
        gen_root = generation_dir(root, family, manifest.generation_id)
        file_path = _resolve_confined_path(gen_root, entry.staged_relpath)
        matches.append(
            ResolvedGenerationFile(
                manifest=manifest,
                file_entry=entry,
                file_path=file_path,
                manifest_path=m_path,
                manifest_sha256=m_sha,
            )
        )
    if not matches:
        return None
    if len(matches) > 1:
        owners = [m.manifest.producer_family for m in matches]
        raise GenerationManifestError(
            f"Ambiguous Route 1 ownership for {normalized_name!r} under {root}: families={owners}"
        )
    return matches[0]


__all__ = [
    "COVERAGE_STATUSES",
    "CURRENT_POINTER_PREFIX",
    "CURRENT_POINTER_SCHEMA",
    "ExpectedFileRecord",
    "GENERATIONS_DIR_NAME",
    "GENERATION_MANIFEST_SCHEMA",
    "GenerationImmutabilityError",
    "GenerationManifest",
    "GenerationManifestError",
    "PRODUCER_FAMILIES",
    "ProducerFamilySpec",
    "ResolvedGenerationFile",
    "atomic_write_json",
    "atomic_write_text",
    "current_pointer_path",
    "generation_dir",
    "manifest_path",
    "resolve_current_generation",
    "resolve_logical_file_in_root",
    "swap_current_pointer",
    "validate_generation_id",
    "validate_generation_manifest",
    "validate_producer_family",
    "write_generation_manifest",
]
