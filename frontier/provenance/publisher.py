"""Pure-stdlib atomic staged generation publication for Frontier profiling producers.

Every staged run writes outputs, metadata/config/summary files, and provenance
sidecars under ``<root_dir>/generations/<producer_family>/<generation_id>/``,
persists a validated ``manifest.json``, atomically swaps
``<root_dir>/current.<producer_family>``, and only AFTER the pointer swap
succeeds atomically mirrors staged files to their legacy flat paths.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import itertools
import json
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Callable, Mapping, Sequence
import uuid

from frontier.provenance.envelope import ProvenanceEnvelopeV2, file_sha256
from frontier.provenance.generation import (
    ExpectedFileRecord,
    GenerationImmutabilityError,
    GenerationManifest,
    GenerationManifestError,
    PRODUCER_FAMILIES,
    atomic_write_json,
    atomic_write_text,
    current_pointer_path,
    generation_dir,
    swap_current_pointer,
    validate_generation_id,
    validate_producer_family,
    write_generation_manifest,
)

_MONOTONIC_LOCK = threading.Lock()
_MONOTONIC_SEQ = itertools.count(1)
_COPY_CHUNK_BYTES = 1024 * 1024
_MIN_CSV_FIELD_SIZE_LIMIT = 10**9


def compute_file_sha256(path: str | os.PathLike[str]) -> str:
    """Return the lowercase SHA-256 hex digest of ``path``."""
    return file_sha256(path)


def count_csv_data_rows(path: str | os.PathLike[str]) -> int | None:
    """Return CSV data row count (excluding header) for ``*.csv``, else ``None``."""
    target = Path(path)
    if target.suffix.lower() != ".csv":
        return None
    previous_limit = csv.field_size_limit()
    if previous_limit < _MIN_CSV_FIELD_SIZE_LIMIT:
        csv.field_size_limit(_MIN_CSV_FIELD_SIZE_LIMIT)
    try:
        with target.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if header is None:
                return 0
            return sum(1 for _ in reader)
    finally:
        if previous_limit < _MIN_CSV_FIELD_SIZE_LIMIT:
            csv.field_size_limit(previous_limit)


def atomic_write_bytes(path: str | os.PathLike[str], content: bytes | bytearray | memoryview) -> Path:
    """Atomically write raw bytes via same-directory temp file, fsync, and ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.tmp.", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def atomic_copy_file(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> Path:
    """Atomically copy ``src`` to ``dst`` via temp file, fsync, and ``os.replace``."""
    source = Path(src)
    if source.is_symlink() or not source.is_file():
        raise FileNotFoundError(f"Atomic copy source must be an existing regular file: {source}")
    target = Path(dst)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.tmp.", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with source.open("rb") as src_handle, os.fdopen(fd, "wb") as dst_handle:
            while True:
                chunk = src_handle.read(_COPY_CHUNK_BYTES)
                if not chunk:
                    break
                dst_handle.write(chunk)
            dst_handle.flush()
            os.fsync(dst_handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return target


def default_generation_id(prefix: str | None = None) -> str:
    """Build a collision-free generation ID safe for concurrent/consecutive runs."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with _MONOTONIC_LOCK:
        seq = next(_MONOTONIC_SEQ)
    nonce = uuid.uuid4().hex[:8]
    core = f"{stamp}-p{os.getpid()}-s{seq}-{nonce}"
    if prefix is None:
        return validate_generation_id(core)
    cleaned = "".join(ch if (ch.isalnum() or ch in "._-") else "-" for ch in str(prefix).strip())
    cleaned = cleaned.strip("._-")
    if not cleaned:
        return validate_generation_id(core)
    max_prefix = 128 - len(core) - 1
    candidate = f"{cleaned[:max_prefix]}-{core}" if max_prefix > 0 else core
    return validate_generation_id(candidate)


def _normalize_relpath(relpath: str | os.PathLike[str], *, field_name: str = "relpath") -> str:
    raw = os.fspath(relpath)
    if not isinstance(raw, str) or not raw.strip():
        raise GenerationManifestError(f"{field_name} must be a non-empty relative path")
    normalized = raw.replace("\\", "/")
    if normalized.startswith("/") or "\x00" in normalized:
        raise GenerationManifestError(f"{field_name} must be relative and NUL-free: {raw!r}")
    parts = [part for part in normalized.split("/") if part]
    if not parts or any(part in (".", "..") for part in parts):
        raise GenerationManifestError(f"{field_name} cannot contain '.' or '..' segments: {raw!r}")
    return "/".join(parts)


@dataclass(frozen=True)
class StagedArtifactSpec:
    """Registered staged artifact awaiting manifest sealing and optional flat mirror."""

    logical_name: str
    staged_relpath: str
    measurement_family: str
    flat_path: Path | None = None
    row_count: int | None = None


@dataclass(frozen=True)
class StagedMirrorSpec:
    """Non-manifest staged companion (e.g., sidecar JSON) mirrored after pointer swap."""

    staged_relpath: str
    flat_path: Path


class StagedGenerationPublisher:
    """Stage artifacts under ``generations/<producer_family>/<generation_id>/`` and commit atomically."""

    def __init__(
        self,
        root_dir: str | os.PathLike[str],
        producer_family: str,
        generation_id: str | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.family_spec = validate_producer_family(producer_family)
        self.producer_family = self.family_spec.family_id
        self.generation_id = validate_generation_id(
            default_generation_id() if generation_id is None else generation_id
        )
        self.gen_dir = generation_dir(self.root_dir, self.producer_family, self.generation_id)
        existing_manifest = self.gen_dir / "manifest.json"
        if existing_manifest.exists() or existing_manifest.is_symlink():
            raise GenerationImmutabilityError(
                f"Generation {self.producer_family}/{self.generation_id} already exists at {existing_manifest}"
            )
        self._artifacts: dict[str, StagedArtifactSpec] = {}
        self._mirrors: dict[Path, StagedMirrorSpec] = {}
        self._committed = False

    def staged_path(self, relpath: str | os.PathLike[str]) -> Path:
        """Resolve a symlink-free confined path inside ``self.gen_dir`` and ensure parent dirs exist."""
        normalized = _normalize_relpath(relpath, field_name="staged_relpath")
        if normalized == "manifest.json":
            raise GenerationManifestError("'manifest.json' is reserved for generation sealing")
        current = self.gen_dir
        if current.is_symlink():
            raise GenerationManifestError(f"Symlink generation directory is forbidden: {current}")
        for part in normalized.split("/"):
            current = current / part
            if current.is_symlink():
                raise GenerationManifestError(
                    f"Symlink component forbidden inside staged generation: {current}"
                )
        current.parent.mkdir(parents=True, exist_ok=True)
        resolved = current.resolve()
        gen_resolved = self.gen_dir.resolve()
        if not resolved.is_relative_to(gen_resolved):
            raise GenerationManifestError(
                f"Staged path {current} escapes generation root {self.gen_dir}"
            )
        return current

    def register_artifact(
        self,
        logical_name: str,
        staged_relpath: str | os.PathLike[str],
        measurement_family: str,
        *,
        flat_path: str | os.PathLike[str] | None = None,
        row_count: int | None = None,
    ) -> Path:
        """Register an expected artifact for manifest sealing and optional post-swap mirroring."""
        norm_logical = _normalize_relpath(logical_name, field_name="logical_name")
        norm_relpath = _normalize_relpath(staged_relpath, field_name="staged_relpath")
        if not isinstance(measurement_family, str) or not measurement_family.strip():
            raise GenerationManifestError("measurement_family must be a non-empty string")
        if row_count is not None and (
            isinstance(row_count, bool) or not isinstance(row_count, int) or row_count < 0
        ):
            raise GenerationManifestError("row_count must be a non-negative int or None")
        if norm_logical in self._artifacts:
            raise GenerationManifestError(
                f"Duplicate logical_name {norm_logical!r} in generation {self.producer_family}/{self.generation_id}"
            )
        resolved_flat = Path(flat_path) if flat_path is not None else None
        if resolved_flat is not None:
            self._validate_flat_destination(resolved_flat)
        staged = self.staged_path(norm_relpath)
        self._artifacts[norm_logical] = StagedArtifactSpec(
            logical_name=norm_logical,
            staged_relpath=norm_relpath,
            measurement_family=measurement_family.strip(),
            flat_path=resolved_flat,
            row_count=row_count,
        )
        return staged

    def register_mirror(
        self,
        staged_relpath: str | os.PathLike[str],
        flat_path: str | os.PathLike[str],
    ) -> Path:
        """Register a staged companion file (such as ``*_provenance.json``) to mirror after swap."""
        norm_relpath = _normalize_relpath(staged_relpath, field_name="staged_relpath")
        dst = Path(flat_path)
        self._validate_flat_destination(dst)
        staged = self.staged_path(norm_relpath)
        self._mirrors[dst] = StagedMirrorSpec(staged_relpath=norm_relpath, flat_path=dst)
        return staged

    def _validate_flat_destination(self, flat_path: Path) -> None:
        if flat_path.resolve(strict=False).is_relative_to(self.gen_dir.resolve(strict=False)):
            raise GenerationManifestError(
                f"Flat destination {flat_path} cannot lie inside staged generation {self.gen_dir}"
            )

    def _register_optional(
        self,
        relpath: str,
        *,
        logical_name: str | None,
        measurement_family: str | None,
        flat_path: str | os.PathLike[str] | None,
        row_count: int | None,
    ) -> None:
        if measurement_family is not None:
            self.register_artifact(
                logical_name or relpath,
                relpath,
                measurement_family,
                flat_path=flat_path,
                row_count=row_count,
            )
        elif flat_path is not None:
            self.register_mirror(relpath, flat_path)

    def stage_text(
        self,
        relpath: str | os.PathLike[str],
        content: str,
        *,
        logical_name: str | None = None,
        measurement_family: str | None = None,
        flat_path: str | os.PathLike[str] | None = None,
        row_count: int | None = None,
    ) -> Path:
        """Atomically write UTF-8 text inside ``gen_dir`` and optionally register it."""
        norm_relpath = _normalize_relpath(relpath, field_name="staged_relpath")
        target = self.staged_path(norm_relpath)
        atomic_write_text(target, content)
        self._register_optional(
            norm_relpath,
            logical_name=logical_name,
            measurement_family=measurement_family,
            flat_path=flat_path,
            row_count=row_count,
        )
        return target

    def stage_bytes(
        self,
        relpath: str | os.PathLike[str],
        content: bytes | bytearray | memoryview,
        *,
        logical_name: str | None = None,
        measurement_family: str | None = None,
        flat_path: str | os.PathLike[str] | None = None,
        row_count: int | None = None,
    ) -> Path:
        """Atomically write raw bytes inside ``gen_dir`` and optionally register it."""
        norm_relpath = _normalize_relpath(relpath, field_name="staged_relpath")
        target = self.staged_path(norm_relpath)
        atomic_write_bytes(target, content)
        self._register_optional(
            norm_relpath,
            logical_name=logical_name,
            measurement_family=measurement_family,
            flat_path=flat_path,
            row_count=row_count,
        )
        return target

    def stage_json(
        self,
        relpath: str | os.PathLike[str],
        payload: Any,
        *,
        indent: int = 2,
        sort_keys: bool = True,
        allow_nan: bool = False,
        default: Any = None,
        logical_name: str | None = None,
        measurement_family: str | None = None,
        flat_path: str | os.PathLike[str] | None = None,
        row_count: int | None = None,
    ) -> Path:
        """Atomically write deterministic JSON inside ``gen_dir`` and optionally register it."""
        norm_relpath = _normalize_relpath(relpath, field_name="staged_relpath")
        target = self.staged_path(norm_relpath)
        if (
            isinstance(payload, Mapping)
            and indent == 2
            and sort_keys is True
            and allow_nan is False
            and default is None
        ):
            atomic_write_json(target, payload)
        else:
            serialized = (
                json.dumps(
                    payload,
                    indent=indent,
                    sort_keys=sort_keys,
                    allow_nan=allow_nan,
                    default=default,
                )
                + "\n"
            )
            atomic_write_text(target, serialized)
        self._register_optional(
            norm_relpath,
            logical_name=logical_name,
            measurement_family=measurement_family,
            flat_path=flat_path,
            row_count=row_count,
        )
        return target

    def stage_copy(
        self,
        src: str | os.PathLike[str],
        relpath: str | os.PathLike[str],
        *,
        logical_name: str | None = None,
        measurement_family: str | None = None,
        flat_path: str | os.PathLike[str] | None = None,
        row_count: int | None = None,
    ) -> Path:
        """Atomically copy ``src`` into ``gen_dir`` and optionally register it."""
        norm_relpath = _normalize_relpath(relpath, field_name="staged_relpath")
        target = self.staged_path(norm_relpath)
        atomic_copy_file(src, target)
        self._register_optional(
            norm_relpath,
            logical_name=logical_name,
            measurement_family=measurement_family,
            flat_path=flat_path,
            row_count=row_count,
        )
        return target

    def _seal_manifest_inputs(
        self,
        *,
        provenance: ProvenanceEnvelopeV2,
        expected_cases: Sequence[str],
        observed_cases: Sequence[str] | None,
        expected_measurement_families: Sequence[str] | None,
        observed_measurement_families: Sequence[str] | None,
        expected_ranks: Sequence[int] | None,
        contributing_ranks: Sequence[int] | None,
        coverage_status: str,
        admitted: bool | None,
    ) -> tuple[GenerationManifest, list[tuple[Path, Path]]]:
        if self._committed:
            raise GenerationImmutabilityError(
                f"Generation {self.producer_family}/{self.generation_id} was already committed"
            )
        if not self._artifacts:
            raise GenerationManifestError(
                f"Cannot commit empty generation {self.producer_family}/{self.generation_id}"
            )

        expected_files: dict[str, ExpectedFileRecord] = {}
        mirror_pairs: list[tuple[Path, Path]] = []
        seen_flat: set[Path] = set()
        for logical_name, spec in sorted(self._artifacts.items()):
            staged_file = self.gen_dir / spec.staged_relpath
            if staged_file.is_symlink() or not staged_file.is_file():
                raise GenerationManifestError(
                    f"Missing staged artifact {logical_name!r} at {staged_file}"
                )
            row_count = (
                spec.row_count
                if spec.row_count is not None
                else count_csv_data_rows(staged_file)
            )
            expected_files[logical_name] = ExpectedFileRecord(
                logical_name=logical_name,
                staged_relpath=spec.staged_relpath,
                measurement_family=spec.measurement_family,
                sha256=compute_file_sha256(staged_file),
                byte_size=staged_file.stat().st_size,
                row_count=row_count,
                present=True,
            )
            if spec.flat_path is not None:
                if spec.flat_path in seen_flat:
                    raise GenerationManifestError(
                        f"Duplicate flat destination {spec.flat_path} in generation {self.generation_id}"
                    )
                seen_flat.add(spec.flat_path)
                mirror_pairs.append((staged_file, spec.flat_path))

        for mirror in self._mirrors.values():
            staged_mirror = self.gen_dir / mirror.staged_relpath
            if staged_mirror.is_symlink() or not staged_mirror.is_file():
                raise GenerationManifestError(
                    f"Missing staged mirror file {mirror.staged_relpath!r} at {staged_mirror}"
                )
            if mirror.flat_path in seen_flat:
                raise GenerationManifestError(
                    f"Conflicting flat destination {mirror.flat_path} between artifact and mirror"
                )
            seen_flat.add(mirror.flat_path)
            mirror_pairs.append((staged_mirror, mirror.flat_path))

        effective_admitted = (
            self.family_spec.admitted_by_default if admitted is None else bool(admitted)
        )
        exp_cases = tuple(expected_cases)
        obs_cases = exp_cases if observed_cases is None else tuple(observed_cases)
        artifact_families = tuple(
            dict.fromkeys(record.measurement_family for record in expected_files.values())
        )
        exp_families = (
            artifact_families
            if expected_measurement_families is None
            else tuple(expected_measurement_families)
        )
        obs_families = (
            artifact_families
            if observed_measurement_families is None
            else tuple(observed_measurement_families)
        )
        exp_ranks = (
            provenance.launch_topology.resolved_expected_ranks
            if expected_ranks is None
            else tuple(expected_ranks)
        )
        contrib_ranks = (
            tuple(dict.fromkeys(r.global_rank for r in provenance.participant_receipts))
            if contributing_ranks is None
            else tuple(contributing_ranks)
        )

        manifest = GenerationManifest(
            producer_family=self.producer_family,
            generation_id=self.generation_id,
            vllm_version_label=provenance.vllm_version_label,
            installed_vllm_version=provenance.installed_vllm_version,
            coverage_status=coverage_status,
            admitted=effective_admitted,
            expected_files=expected_files,
            expected_cases=exp_cases,
            observed_cases=obs_cases,
            expected_measurement_families=exp_families,
            observed_measurement_families=obs_families,
            expected_ranks=exp_ranks,
            contributing_ranks=contrib_ranks,
            provenance=provenance,
        )
        return manifest, mirror_pairs

    def commit(
        self,
        *,
        provenance: ProvenanceEnvelopeV2,
        expected_cases: Sequence[str],
        observed_cases: Sequence[str] | None = None,
        expected_measurement_families: Sequence[str] | None = None,
        observed_measurement_families: Sequence[str] | None = None,
        expected_ranks: Sequence[int] | None = None,
        contributing_ranks: Sequence[int] | None = None,
        coverage_status: str = "complete",
        admitted: bool | None = None,
        allow_extrapolated: bool = False,
        pre_swap_hook: Callable[[GenerationManifest, Path], Any] | None = None,
    ) -> tuple[GenerationManifest, Path]:
        """Seal manifest, run optional pre-swap hook, swap pointer, then mirror flat files."""
        manifest, mirror_pairs = self._seal_manifest_inputs(
            provenance=provenance,
            expected_cases=expected_cases,
            observed_cases=observed_cases,
            expected_measurement_families=expected_measurement_families,
            observed_measurement_families=observed_measurement_families,
            expected_ranks=expected_ranks,
            contributing_ranks=contributing_ranks,
            coverage_status=coverage_status,
            admitted=admitted,
        )
        write_generation_manifest(
            self.root_dir,
            manifest,
            require_complete=True,
            require_admitted=False,
            allow_extrapolated=allow_extrapolated,
        )
        if pre_swap_hook is not None:
            pre_swap_hook(manifest, self.gen_dir)
        pointer_path = swap_current_pointer(
            self.root_dir,
            manifest,
            allow_extrapolated=allow_extrapolated,
        )
        self._committed = True

        for staged_src, flat_dst in mirror_pairs:
            atomic_copy_file(staged_src, flat_dst)

        return manifest, pointer_path

    def commit_partial(
        self,
        *,
        provenance: ProvenanceEnvelopeV2,
        expected_cases: Sequence[str],
        observed_cases: Sequence[str],
        expected_measurement_families: Sequence[str] | None = None,
        observed_measurement_families: Sequence[str] | None = None,
        expected_ranks: Sequence[int] | None = None,
        contributing_ranks: Sequence[int] | None = None,
        allow_extrapolated: bool = False,
        mirror_flat: bool = True,
    ) -> tuple[GenerationManifest, Path]:
        """Seal an incomplete non-admitted generation without modifying ``current.<family>``."""
        manifest, mirror_pairs = self._seal_manifest_inputs(
            provenance=provenance,
            expected_cases=expected_cases,
            observed_cases=observed_cases,
            expected_measurement_families=expected_measurement_families,
            observed_measurement_families=observed_measurement_families,
            expected_ranks=expected_ranks,
            contributing_ranks=contributing_ranks,
            coverage_status="partial",
            admitted=False,
        )
        manifest_file = write_generation_manifest(
            self.root_dir,
            manifest,
            require_complete=False,
            require_admitted=False,
            allow_extrapolated=allow_extrapolated,
        )
        self._committed = True
        if mirror_flat:
            for staged_src, flat_dst in mirror_pairs:
                atomic_copy_file(staged_src, flat_dst)
        return manifest, manifest_file

    @property
    def pointer_path(self) -> Path:
        """Return ``<root_dir>/current.<producer_family>``."""
        return current_pointer_path(self.root_dir, self.producer_family)


__all__ = [
    "StagedArtifactSpec",
    "StagedGenerationPublisher",
    "StagedMirrorSpec",
    "atomic_copy_file",
    "atomic_write_bytes",
    "compute_file_sha256",
    "count_csv_data_rows",
    "default_generation_id",
]
