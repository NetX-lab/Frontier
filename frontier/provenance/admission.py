"""Strict two-route consumer admission gateway and TOCTOU-free byte readers.

Pure-stdlib implementation enforcing fail-closed Route 1 (staged per-family
``current.<producer_family>`` generation pointers) and Route 2 (closed SHA-256
``historical_allowlist.json``), plus explicitly verified external qualification
receipts where supported.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import io
import json
import os
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

from frontier.provenance.allowlist import (
    HISTORICAL_ALLOWLIST_FILENAME,
    HistoricalAllowlistError,
    load_historical_allowlist,
    verify_historical_file,
)
from frontier.provenance.contract import (
    ProvenanceContractError,
    SUPPORTED_VLLM_VERSIONS,
    VLLM_INSTALLED_VERSIONS,
    validate_participant_receipts,
    validate_runtime_contract,
    validate_vllm_version,
)
from frontier.provenance.envelope import (
    ProvenanceEnvelopeError,
    canonical_sha256,
    file_sha256,
    validate_provenance_envelope,
    validate_sha256_hex,
)
from frontier.provenance.generation import (
    CURRENT_POINTER_PREFIX,
    GENERATIONS_DIR_NAME,
    PRODUCER_FAMILIES,
    GenerationManifest,
    GenerationManifestError,
    current_pointer_path,
    generation_dir,
    resolve_current_generation,
    validate_producer_family,
)


class AdmissionError(ValueError):
    """Raised when a profiling asset fails consumer provenance admission."""


_QUARANTINED_SUFFIXES: tuple[str, ...] = (
    ".unverified_debug.json",
    ".unverified_debug",
)
_ROUTES: frozenset[str] = frozenset({
    "staged_generation",
    "historical_allowlist",
    "external_qualified_receipt",
})
_EXTERNAL_QUALIFIED_RECEIPT_V1 = "external_qualified_receipt.v1"
_DSA_FULL_DUMMY_SCHEMA = "dsa_full_dummy.v1"
_KNOWN_SKU_TOKENS: tuple[str, ...] = (
    "rtx_pro_6000",
    "mi355x",
    "h200",
    "h800",
    "h100",
    "a800",
    "a100",
    "b200",
    "cpu",
)
_SKU_TEXT_RE = re.compile(
    r"(?<![a-z0-9])(rtx[_\s]+pro[_\s]+6000|mi355x|h200|h800|h100|a800|a100|b200)(?![a-z0-9])"
)
_UNSPECIFIED = object()


def _normalize_path_key(path: str | os.PathLike[str]) -> str:
    return os.path.abspath(os.fspath(path))


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _is_quarantined_path(path: Path) -> bool:
    name = path.name
    return any(name.endswith(suffix) for suffix in _QUARANTINED_SUFFIXES) or ".unverified_debug." in name


def _ensure_no_symlink(path: Path, *, boundary: Path | None = None) -> None:
    if path.is_symlink():
        raise AdmissionError(f"Symlink profiling asset is forbidden: {path}")
    if boundary is not None:
        abs_path = Path(os.path.abspath(os.fspath(path)))
        abs_boundary = Path(os.path.abspath(os.fspath(boundary)))
        try:
            rel = abs_path.relative_to(abs_boundary)
        except ValueError:
            return
        cur = abs_boundary
        if cur.is_symlink():
            raise AdmissionError(f"Symlink boundary directory is forbidden: {cur}")
        for part in rel.parts:
            cur = cur / part
            if cur.is_symlink():
                raise AdmissionError(f"Symlink component {cur} is forbidden under {abs_boundary}")
        return
    if path.parent.is_symlink():
        raise AdmissionError(f"Symlink parent directory is forbidden: {path.parent}")


def _read_regular_bytes_no_symlink(path: Path, *, boundary: Path | None = None) -> bytes:
    _ensure_no_symlink(path, boundary=boundary)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd: int | None = None
    try:
        fd = os.open(os.fspath(path), flags)
        st = os.fstat(fd)
        if (st.st_mode & 0o170000) != 0o100000:
            raise AdmissionError(f"Admitted artifact is not a regular file: {path}")
        stream = os.fdopen(fd, "rb")
        fd = None
    except AdmissionError:
        if fd is not None:
            os.close(fd)
        raise
    except OSError as exc:
        if fd is not None:
            os.close(fd)
        raise AdmissionError(f"Unable to open admitted artifact {path}: {exc}") from exc
    with stream:
        return stream.read()


def _read_regular_bytes_verified(path: Path, *, expected_sha256: str, expected_size: int, boundary: Path | None = None) -> bytes:
    _ensure_no_symlink(path, boundary=boundary)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd: int | None = None
    try:
        fd = os.open(os.fspath(path), flags)
        st = os.fstat(fd)
        # Check S_ISREG (0o100000) via stat.S_ISREG logic without extra import overhead.
        if (st.st_mode & 0o170000) != 0o100000:
            raise AdmissionError(f"Admitted artifact is not a regular file: {path}")
        stream = os.fdopen(fd, "rb")
        fd = None
    except AdmissionError:
        if fd is not None:
            os.close(fd)
        raise
    except OSError as exc:
        if fd is not None:
            os.close(fd)
        raise AdmissionError(f"Failed to read admitted artifact {path}: {exc}") from exc
    with stream:
        raw = stream.read()
    actual_size = len(raw)
    if actual_size != expected_size:
        raise AdmissionError(
            f"Byte-size mismatch while reading admitted artifact {path}: "
            f"actual={actual_size} != expected={expected_size}"
        )
    actual_sha256 = hashlib.sha256(raw).hexdigest()
    if actual_sha256 != expected_sha256:
        raise AdmissionError(
            f"SHA-256 mismatch while reading admitted artifact {path}: "
            f"actual={actual_sha256} != expected={expected_sha256}"
        )
    return raw


def _extract_skus_from_text(text: str) -> tuple[str, ...]:
    lowered = text.strip().lower().replace("-", "_")
    if not lowered:
        return ()
    found: list[str] = []
    for match in _SKU_TEXT_RE.finditer(lowered):
        token = match.group(1)
        canonical = "rtx_pro_6000" if token.startswith("rtx") else token
        if canonical not in found:
            found.append(canonical)
    if found:
        return tuple(found)
    if lowered == "cpu":
        return ("cpu",)
    return ()


def _sku_from_device_name(name: str) -> str | None:
    skus = _extract_skus_from_text(name)
    if not skus:
        return None
    non_cpu = sorted(s for s in skus if s != "cpu")
    if non_cpu:
        return "+".join(non_cpu) if len(non_cpu) > 1 else non_cpu[0]
    return "cpu" if skus == ("cpu",) else None


def _sku_from_path(path: Path | None) -> str | None:
    if path is None:
        return None
    for part in reversed(path.parts):
        normalized = part.strip().lower().replace("-", "_")
        for prefix in ("nvidia_", "amd_"):
            if normalized.startswith(prefix):
                normalized = normalized[len(prefix) :]
        for suffix in ("_pairwise_nvlink", "_dgx", "_nvlink", "_pcie", "_sxm", "_ubb"):
            if normalized.endswith(suffix):
                normalized = normalized[: -len(suffix)]
        if normalized in _KNOWN_SKU_TOKENS:
            return normalized
    return None


def _derive_device_sku(
    device_names: Sequence[str],
    path: Path | None = None,
    *,
    fallback_platform: str | None = None,
) -> str | None:
    skus: set[str] = set()
    has_non_cpu = False
    for name in device_names:
        for sku in _extract_skus_from_text(name):
            if sku != "cpu":
                has_non_cpu = True
            skus.add(sku)
    if has_non_cpu:
        non_cpu = sorted(s for s in skus if s != "cpu")
        return "+".join(non_cpu) if len(non_cpu) > 1 else non_cpu[0]
    if skus == {"cpu"}:
        return "cpu"
    path_sku = _sku_from_path(path)
    if path_sku is not None:
        return path_sku
    if fallback_platform == "cpu":
        return "cpu"
    return None


def _normalize_runtime_versions(raw: Any) -> tuple[tuple[str, str | None], ...]:
    if raw is None:
        return ()
    items: list[tuple[str, str | None]] = []
    if isinstance(raw, Mapping):
        raw_pairs = raw.items()
    elif isinstance(raw, (list, tuple)):
        raw_pairs = raw
    else:
        return ()
    for entry in raw_pairs:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            continue
        pkg, ver = entry
        if not isinstance(pkg, str) or not pkg.strip():
            continue
        norm_pkg = pkg.strip()
        norm_ver = None if ver is None else str(ver).strip()
        items.append((norm_pkg, norm_ver))
    deduped = {pkg: ver for pkg, ver in items}
    return tuple(sorted(deduped.items(), key=lambda pair: (pair[0], pair[1] or "")))


def _extract_optional_sidecar_metadata(payload: Mapping[str, Any]) -> dict[str, Any]:
    sources: list[Mapping[str, Any]] = [payload]
    for nested_key in ("provenance", "provenance_v2"):
        nested = payload.get(nested_key)
        if isinstance(nested, Mapping):
            sources.append(nested)

    extracted: dict[str, Any] = {}
    for key in (
        "op_family",
        "execution_mode",
        "executed_provider",
        "standalone_stamp",
        "source_revision",
        "platform",
        "device_sku",
        "vllm_version_label",
    ):
        for src in sources:
            val = src.get(key)
            if isinstance(val, str) and val.strip():
                extracted[key] = val.strip()

    for src in sources:
        if "build_variant" in src and isinstance(src.get("build_variant"), str):
            extracted["build_variant"] = src["build_variant"].strip()
        if "declared_instrumentation_kind" in src and isinstance(
            src.get("declared_instrumentation_kind"), str
        ):
            extracted["declared_instrumentation_kind"] = src["declared_instrumentation_kind"].strip()
        elif isinstance(src.get("declared_instrumentation"), Mapping):
            kind = src["declared_instrumentation"].get("kind")
            if isinstance(kind, str):
                extracted["declared_instrumentation_kind"] = kind.strip()
        if "runtime_versions" in src:
            normalized_rt = _normalize_runtime_versions(src.get("runtime_versions"))
            if normalized_rt:
                extracted["runtime_versions"] = normalized_rt
        if isinstance(src.get("device_names"), (list, tuple)):
            names = tuple(
                str(item).strip()
                for item in src["device_names"]
                if isinstance(item, str) and item.strip()
            )
            if names:
                extracted["device_names"] = names
        elif isinstance(src.get("device_name"), str) and src["device_name"].strip():
            extracted["device_names"] = (src["device_name"].strip(),)

    return extracted


def _normalize_candidate_families(
    producer_family: str | Sequence[str] | None,
) -> tuple[str, ...]:
    if producer_family is None:
        return tuple(sorted(PRODUCER_FAMILIES))
    if isinstance(producer_family, str):
        try:
            validate_producer_family(producer_family)
        except GenerationManifestError as exc:
            raise AdmissionError(str(exc)) from exc
        return (producer_family,)
    if not isinstance(producer_family, Sequence):
        raise AdmissionError(
            f"producer_family must be str, Sequence[str], or None, got {type(producer_family).__name__}"
        )
    families: list[str] = []
    seen: set[str] = set()
    for item in producer_family:
        if not isinstance(item, str):
            raise AdmissionError(f"producer_family entry must be a str, got {type(item).__name__}")
        try:
            validate_producer_family(item)
        except GenerationManifestError as exc:
            raise AdmissionError(str(exc)) from exc
        if item not in seen:
            seen.add(item)
            families.append(item)
    if not families:
        raise AdmissionError("producer_family sequence cannot be empty")
    return tuple(families)


def _merge_expected_vllm_version(
    policy_version: str | None,
    call_version: str | None,
) -> str | None:
    if call_version is not None:
        if not isinstance(call_version, str) or call_version not in SUPPORTED_VLLM_VERSIONS:
            raise AdmissionError(
                f"Unsupported expected_vllm_version={call_version!r}; "
                f"allowed: {', '.join(SUPPORTED_VLLM_VERSIONS)}"
            )
    if policy_version is not None and call_version is not None and policy_version != call_version:
        raise AdmissionError(
            f"Conflicting expected_vllm_version: policy={policy_version!r} vs requested={call_version!r}"
        )
    return policy_version if policy_version is not None else call_version


@dataclass(frozen=True)
class AdmissionPolicy:
    """Consumer admission policy governing Route 1, Route 2, and qualified receipts."""

    repo_root: Path | None = None
    allowlist_path: Path | None = None
    expected_vllm_version: str | None = None
    allow_extrapolated: bool = False
    allow_historical_allowlist: bool = True
    allow_external_qualified_receipt: bool = True
    allow_development_only: bool = False

    def __post_init__(self) -> None:
        resolved_repo = (
            Path(os.path.abspath(os.fspath(self.repo_root)))
            if self.repo_root is not None
            else _default_repo_root()
        )
        resolved_allowlist = (
            Path(os.path.abspath(os.fspath(self.allowlist_path)))
            if self.allowlist_path is not None
            else resolved_repo / "data" / "profiling" / "vllm" / HISTORICAL_ALLOWLIST_FILENAME
        )
        object.__setattr__(self, "repo_root", resolved_repo)
        object.__setattr__(self, "allowlist_path", resolved_allowlist)
        if self.expected_vllm_version is not None:
            if (
                not isinstance(self.expected_vllm_version, str)
                or self.expected_vllm_version not in SUPPORTED_VLLM_VERSIONS
            ):
                raise AdmissionError(
                    f"Unsupported expected_vllm_version={self.expected_vllm_version!r}; "
                    f"allowed: {', '.join(SUPPORTED_VLLM_VERSIONS)}"
                )

    def policy_digest(self) -> str:
        """Return a deterministic canonical SHA-256 hex digest of this policy."""
        payload = {
            "expected_vllm_version": self.expected_vllm_version,
            "allow_extrapolated": bool(self.allow_extrapolated),
            "allow_historical_allowlist": bool(self.allow_historical_allowlist),
            "allow_external_qualified_receipt": bool(self.allow_external_qualified_receipt),
            "allow_development_only": bool(self.allow_development_only),
        }
        return canonical_sha256(payload)

    @classmethod
    def strict(
        cls,
        *,
        expected_vllm_version: str | None = None,
        repo_root: str | os.PathLike[str] | None = None,
        allowlist_path: str | os.PathLike[str] | None = None,
    ) -> AdmissionPolicy:
        """Construct the strict production consumer admission policy."""
        return cls(
            repo_root=Path(repo_root) if repo_root is not None else None,
            allowlist_path=Path(allowlist_path) if allowlist_path is not None else None,
            expected_vllm_version=expected_vllm_version,
            allow_extrapolated=False,
            allow_historical_allowlist=True,
            allow_external_qualified_receipt=True,
            allow_development_only=False,
        )


@dataclass(frozen=True)
class AdmittedInput:
    """Verified, pinned provenance record for a single admitted profiling artifact."""

    requested_path: Path
    resolved_path: Path
    route: str
    sha256: str
    byte_size: int
    vllm_version_label: str
    producer_family: str | None
    generation_id: str | None
    manifest_sha256: str | None
    provenance_sha256: str | None
    verification_status: str | None
    device_sku: str | None
    device_names: tuple[str, ...]
    runtime_fingerprint: str | None
    allowlist_relpath: str | None
    allowlist_sha256: str | None
    op_family: str | None = None
    execution_mode: str | None = None
    executed_provider: str | None = None
    standalone_stamp: str | None = None
    build_variant: str | None = None
    source_revision: str | None = None
    platform: str | None = None
    declared_instrumentation_kind: str | None = None
    runtime_versions: tuple[tuple[str, str | None], ...] = ()
    sidecar_path: Path | None = None
    sidecar_sha256: str | None = None

    def __post_init__(self) -> None:
        if self.route not in _ROUTES:
            raise AdmissionError(f"Invalid admission route {self.route!r}")
        if not isinstance(self.requested_path, Path):
            object.__setattr__(self, "requested_path", Path(self.requested_path))
        if not isinstance(self.resolved_path, Path):
            object.__setattr__(self, "resolved_path", Path(self.resolved_path))
        if not isinstance(self.device_names, tuple):
            object.__setattr__(self, "device_names", tuple(self.device_names))
        if self.sidecar_path is not None and not isinstance(self.sidecar_path, Path):
            object.__setattr__(self, "sidecar_path", Path(self.sidecar_path))
        if self.sidecar_sha256 is not None:
            validate_sha256_hex(
                self.sidecar_sha256, field_name="AdmittedInput.sidecar_sha256"
            )
        object.__setattr__(
            self,
            "runtime_versions",
            _normalize_runtime_versions(self.runtime_versions),
        )

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "requested_path": os.fspath(self.requested_path),
            "resolved_path": os.fspath(self.resolved_path),
            "route": self.route,
            "sha256": self.sha256,
            "byte_size": self.byte_size,
            "vllm_version_label": self.vllm_version_label,
            "producer_family": self.producer_family,
            "generation_id": self.generation_id,
            "manifest_sha256": self.manifest_sha256,
            "provenance_sha256": self.provenance_sha256,
            "verification_status": self.verification_status,
            "device_sku": self.device_sku,
            "device_names": list(self.device_names),
            "runtime_fingerprint": self.runtime_fingerprint,
            "allowlist_relpath": self.allowlist_relpath,
            "allowlist_sha256": self.allowlist_sha256,
            "op_family": self.op_family,
            "execution_mode": self.execution_mode,
            "executed_provider": self.executed_provider,
            "standalone_stamp": self.standalone_stamp,
            "build_variant": self.build_variant,
            "source_revision": self.source_revision,
            "platform": self.platform,
            "declared_instrumentation_kind": self.declared_instrumentation_kind,
            "runtime_versions": [[pkg, ver] for pkg, ver in self.runtime_versions],
            "sidecar_path": os.fspath(self.sidecar_path) if self.sidecar_path is not None else None,
            "sidecar_sha256": self.sidecar_sha256,
        }


@dataclass(frozen=True)
class RunAdmissionSnapshot:
    """Immutable preflight admission snapshot pinning every resolved input."""

    policy: AdmissionPolicy
    vllm_version_label: str
    allowlist_sha256: str
    entries: tuple[AdmittedInput, ...]
    snapshot_digest: str = ""
    _by_path: Mapping[str, AdmittedInput] = field(default_factory=lambda: MappingProxyType({}), init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        entries_tuple = tuple(self.entries)
        object.__setattr__(self, "entries", entries_tuple)
        by_path: dict[str, AdmittedInput] = {}
        for entry in entries_tuple:
            for candidate in (entry.requested_path, entry.resolved_path):
                key = _normalize_path_key(candidate)
                existing = by_path.get(key)
                if existing is not None and (
                    existing.sha256 != entry.sha256
                    or existing.resolved_path != entry.resolved_path
                    or existing.vllm_version_label != entry.vllm_version_label
                ):
                    raise AdmissionError(
                        f"Conflicting pinned entries for path {key!r} in RunAdmissionSnapshot"
                    )
                by_path[key] = entry
        object.__setattr__(self, "_by_path", MappingProxyType(by_path))
        canonical_payload = {
            "policy_digest": self.policy.policy_digest(),
            "vllm_version_label": self.vllm_version_label,
            "allowlist_sha256": self.allowlist_sha256,
            "entries": sorted(
                (entry.to_canonical_dict() for entry in entries_tuple),
                key=lambda item: (item["requested_path"], item["resolved_path"]),
            ),
        }
        computed_digest = canonical_sha256(canonical_payload)
        if not self.snapshot_digest:
            object.__setattr__(self, "snapshot_digest", computed_digest)
        elif self.snapshot_digest != computed_digest:
            raise AdmissionError(
                f"RunAdmissionSnapshot digest mismatch: declared={self.snapshot_digest!r}, "
                f"computed={computed_digest!r}"
            )

    def lookup(self, path: str | os.PathLike[str]) -> AdmittedInput | None:
        return self._by_path.get(_normalize_path_key(path))

    def resolve(
        self,
        path: str | os.PathLike[str],
        *,
        producer_family: str | Sequence[str] | None = None,
        expected_vllm_version: str | None = None,
    ) -> AdmittedInput:
        return admit_path(
            path,
            policy=self.policy,
            snapshot=self,
            producer_family=producer_family,
            expected_vllm_version=expected_vllm_version,
        )

    def __deepcopy__(self, memo: Any) -> RunAdmissionSnapshot:
        return self

    def __getstate__(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "vllm_version_label": self.vllm_version_label,
            "allowlist_sha256": self.allowlist_sha256,
            "entries": self.entries,
            "snapshot_digest": self.snapshot_digest,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        for key, value in state.items():
            object.__setattr__(self, key, value)
        self.__post_init__()


def _validate_admitted_against_request(
    admitted: AdmittedInput,
    *,
    policy: AdmissionPolicy,
    allowed_families: tuple[str, ...] | None,
    expected_vllm_version: str | None,
) -> AdmittedInput:
    if expected_vllm_version is not None and admitted.vllm_version_label != expected_vllm_version:
        raise AdmissionError(
            f"Admitted asset {admitted.requested_path} has vllm_version_label="
            f"{admitted.vllm_version_label!r}, expected {expected_vllm_version!r}"
        )
    if (
        allowed_families is not None
        and admitted.producer_family is not None
        and admitted.producer_family not in allowed_families
    ):
        raise AdmissionError(
            f"Admitted asset {admitted.requested_path} belongs to producer_family="
            f"{admitted.producer_family!r}, expected one of {allowed_families}"
        )
    if not policy.allow_extrapolated and admitted.verification_status == "extrapolated":
        raise AdmissionError(
            f"Extrapolated profiling asset {admitted.requested_path} is rejected by strict admission policy"
        )
    if not policy.allow_development_only and admitted.verification_status == "development_only":
        raise AdmissionError(
            f"Development-only profiling asset {admitted.requested_path} is rejected by strict admission policy"
        )
    return admitted


def _validate_route1_manifest_for_policy(
    manifest: GenerationManifest,
    *,
    policy: AdmissionPolicy,
    expected_version: str | None,
) -> None:
    if expected_version is not None and manifest.vllm_version_label != expected_version:
        raise AdmissionError(
            f"Staged generation {manifest.producer_family}/{manifest.generation_id} has "
            f"vllm_version_label={manifest.vllm_version_label!r}, expected {expected_version!r}"
        )
    if manifest.coverage_status != "complete":
        raise AdmissionError(
            f"Staged generation {manifest.producer_family}/{manifest.generation_id} has "
            f"coverage_status={manifest.coverage_status!r} != 'complete'"
        )
    family_spec = PRODUCER_FAMILIES[manifest.producer_family]
    status = manifest.provenance.verification_status
    if not manifest.admitted:
        if not policy.allow_development_only:
            raise AdmissionError(
                f"Staged generation {manifest.producer_family}/{manifest.generation_id} has admitted=False"
            )
        if family_spec.admitted_by_default:
            raise AdmissionError(
                f"Non-development family {manifest.producer_family!r} cannot be admitted with admitted=False"
            )
        if status != "development_only":
            raise AdmissionError(
                f"Development generation {manifest.producer_family}/{manifest.generation_id} with admitted=False "
                f"must carry verification_status='development_only', got {status!r}"
            )
        try:
            validate_vllm_version(manifest.vllm_version_label, manifest.installed_vllm_version)
            validate_runtime_contract(
                vllm_version_label=manifest.provenance.vllm_version_label,
                platform=manifest.provenance.platform,
                op_family=manifest.provenance.op_family,
                mode=manifest.provenance.execution_mode,
                runtime_versions=manifest.provenance.runtime_versions,
                executed_provider=manifest.provenance.executed_provider,
                declared_instrumentation=manifest.provenance.declared_instrumentation,
                standalone_stamp=manifest.provenance.standalone_stamp,
                require_timing_admissible=True,
            )
            validate_participant_receipts(
                manifest.provenance.participant_receipts,
                manifest.provenance.launch_topology,
                expected_vllm_version_label=manifest.provenance.vllm_version_label,
                expected_platform=manifest.provenance.platform,
                expected_op_family=manifest.provenance.op_family,
                expected_mode=manifest.provenance.execution_mode,
                require_timing_admissible=True,
            )
        except ProvenanceContractError as exc:
            raise AdmissionError(
                f"Development generation {manifest.producer_family}/{manifest.generation_id} failed runtime contract: {exc}"
            ) from exc
        return

    allowed_statuses = {"verified", "extrapolated"} if policy.allow_extrapolated else {"verified"}
    if status not in allowed_statuses:
        raise AdmissionError(
            f"Staged generation {manifest.producer_family}/{manifest.generation_id} has "
            f"verification_status={status!r}, disallowed by consumer policy"
        )
    try:
        validate_provenance_envelope(
            manifest.provenance,
            require_admissible_for_timing=True,
            allow_extrapolated=policy.allow_extrapolated,
        )
    except ProvenanceEnvelopeError as exc:
        raise AdmissionError(
            f"Staged generation {manifest.producer_family}/{manifest.generation_id} failed runtime contract: {exc}"
        ) from exc


def _build_staged_admitted_input(
    *,
    requested_path: Path,
    manifest: GenerationManifest,
    manifest_sha256: str,
    logical_name: str,
    root_dir: Path,
) -> AdmittedInput:
    entry = manifest.expected_files.get(logical_name)
    if entry is None:
        raise AdmissionError(
            f"Logical artifact {logical_name!r} is missing from generation "
            f"{manifest.producer_family}/{manifest.generation_id}"
        )
    gen_root = generation_dir(root_dir, manifest.producer_family, manifest.generation_id)
    staged_path = Path(os.path.abspath(os.fspath(gen_root / entry.staged_relpath)))
    _ensure_no_symlink(staged_path, boundary=root_dir)
    if not staged_path.is_file():
        raise AdmissionError(f"Missing staged artifact on disk: {staged_path}")
    actual_size = staged_path.stat().st_size
    if entry.byte_size is None or actual_size != entry.byte_size:
        raise AdmissionError(
            f"Staged artifact {staged_path} byte_size={actual_size} != expected {entry.byte_size}"
        )
    actual_sha = file_sha256(staged_path)
    if not entry.sha256 or actual_sha != entry.sha256:
        raise AdmissionError(
            f"Staged artifact {staged_path} sha256={actual_sha} != expected {entry.sha256}"
        )
    prov = manifest.provenance
    device_names = tuple(
        sorted({r.device_name for r in prov.participant_receipts if r.device_name})
    )
    derived_sku = _derive_device_sku(
        device_names,
        requested_path,
        fallback_platform=prov.platform,
    )
    declared_sku = prov.device_sku.strip().lower() if prov.device_sku else None
    resolved_device_sku = declared_sku or derived_sku
    if derived_sku is not None and "+" in derived_sku:
        resolved_device_sku = derived_sku

    staged_sidecar = staged_path.with_name(f"{staged_path.stem}_provenance.json")
    sidecar_path: Path | None = None
    sidecar_sha256: str | None = None
    if staged_sidecar.exists() or staged_sidecar.is_symlink():
        _ensure_no_symlink(staged_sidecar, boundary=gen_root)
        if staged_sidecar.is_file():
            sidecar_path = staged_sidecar
            sidecar_sha256 = file_sha256(staged_sidecar)

    return AdmittedInput(
        requested_path=requested_path,
        resolved_path=staged_path,
        route="staged_generation",
        sha256=actual_sha,
        byte_size=actual_size,
        vllm_version_label=manifest.vllm_version_label,
        producer_family=manifest.producer_family,
        generation_id=manifest.generation_id,
        manifest_sha256=manifest_sha256,
        provenance_sha256=manifest.provenance_sha256,
        verification_status=prov.verification_status,
        device_sku=resolved_device_sku,
        device_names=device_names,
        runtime_fingerprint=prov.runtime_fingerprint,
        allowlist_relpath=None,
        allowlist_sha256=None,
        op_family=prov.op_family,
        execution_mode=prov.execution_mode,
        executed_provider=prov.executed_provider,
        standalone_stamp=prov.standalone_stamp,
        build_variant=prov.build_variant,
        source_revision=prov.source_revision,
        platform=prov.platform,
        declared_instrumentation_kind=prov.declared_instrumentation.kind,
        runtime_versions=_normalize_runtime_versions(prov.runtime_versions),
        sidecar_path=sidecar_path,
        sidecar_sha256=sidecar_sha256,
    )


def _resolve_generation_step_b(
    abs_path: Path,
    *,
    policy: AdmissionPolicy,
    candidate_families: tuple[str, ...] | None,
    expected_version: str | None,
) -> AdmittedInput | None:
    parts = abs_path.parts
    gen_indices = [idx for idx, part in enumerate(parts) if part == GENERATIONS_DIR_NAME]
    if not gen_indices:
        return None
    idx = gen_indices[-1]
    if idx == 0 or len(parts) <= idx + 3:
        raise AdmissionError(
            f"Direct access inside {GENERATIONS_DIR_NAME}/ must reference an active generation artifact: {abs_path}"
        )
    root_dir = Path(*parts[:idx])
    gen_family = parts[idx + 1]
    gen_id = parts[idx + 2]
    staged_rel = Path(*parts[idx + 3 :]).as_posix()
    if gen_family not in PRODUCER_FAMILIES:
        raise AdmissionError(
            f"Direct {GENERATIONS_DIR_NAME}/ path has unknown producer_family={gen_family!r}: {abs_path}"
        )
    if candidate_families is not None and gen_family not in candidate_families:
        raise AdmissionError(
            f"Direct {GENERATIONS_DIR_NAME}/ path belongs to producer_family={gen_family!r}, "
            f"expected one of {candidate_families}"
        )
    try:
        resolved = resolve_current_generation(
            root_dir,
            gen_family,
            require_admitted=(not policy.allow_development_only),
            allow_extrapolated=policy.allow_extrapolated,
        )
    except GenerationManifestError as exc:
        raise AdmissionError(
            f"Corrupt or unadmitted active generation pointer current.{gen_family} in {root_dir}: {exc}"
        ) from exc
    if resolved is None:
        raise AdmissionError(
            f"Uncommitted generation access forbidden (missing current.{gen_family} in {root_dir}): {abs_path}"
        )
    manifest, _, manifest_sha = resolved
    if manifest.generation_id != gen_id:
        raise AdmissionError(
            f"Rolled-back or stale generation {gen_id!r} for {gen_family!r} is forbidden; "
            f"current.{gen_family} points to {manifest.generation_id!r}"
        )
    _validate_route1_manifest_for_policy(manifest, policy=policy, expected_version=expected_version)
    matching_logical = [
        logical_name
        for logical_name, rec in manifest.expected_files.items()
        if rec.staged_relpath == staged_rel
    ]
    if len(matching_logical) != 1:
        raise AdmissionError(
            f"Direct {GENERATIONS_DIR_NAME}/ path {abs_path} does not match exactly one expected file in "
            f"{manifest.producer_family}/{manifest.generation_id}"
        )
    return _build_staged_admitted_input(
        requested_path=abs_path,
        manifest=manifest,
        manifest_sha256=manifest_sha,
        logical_name=matching_logical[0],
        root_dir=root_dir,
    )


def _inspect_root_route1(
    root_dir: Path,
    logical_name: str,
    *,
    requested_path: Path,
    policy: AdmissionPolicy,
    candidate_families: tuple[str, ...],
    explicit_family_filter: bool,
    expected_version: str | None,
    strict_root: bool,
) -> list[AdmittedInput]:
    """Validate candidate ``current.<fam>`` pointers in ``root_dir`` and return matching owners."""
    matches: list[AdmittedInput] = []
    for family in candidate_families:
        pointer_file = current_pointer_path(root_dir, family)
        if not pointer_file.exists() and not pointer_file.is_symlink():
            continue
        # Only inspect ancestor roots outside path.parent when their pointer is relevant
        try:
            resolved = resolve_current_generation(
                root_dir,
                family,
                require_admitted=False,
                allow_extrapolated=True,
            )
        except GenerationManifestError as exc:
            raise AdmissionError(
                f"Invalid current.{family} pointer in {root_dir}: {exc}"
            ) from exc
        if resolved is None:
            continue
        manifest, _, manifest_sha = resolved
        owns_logical = logical_name in manifest.expected_files
        if owns_logical:
            if not policy.allow_development_only:
                try:
                    strict_resolved = resolve_current_generation(
                        root_dir,
                        family,
                        require_admitted=True,
                        allow_extrapolated=policy.allow_extrapolated,
                    )
                except GenerationManifestError as exc:
                    raise AdmissionError(
                        f"Active generation current.{family} in {root_dir} is not admitted for timing: {exc}"
                    ) from exc
                if strict_resolved is not None:
                    manifest, _, manifest_sha = strict_resolved
            _validate_route1_manifest_for_policy(
                manifest, policy=policy, expected_version=expected_version
            )
            matches.append(
                _build_staged_admitted_input(
                    requested_path=requested_path,
                    manifest=manifest,
                    manifest_sha256=manifest_sha,
                    logical_name=logical_name,
                    root_dir=root_dir,
                )
            )
        elif strict_root:
            spec = PRODUCER_FAMILIES[family]
            # Fail closed on non-dev unadmitted/incompatible pointers in path.parent when
            # caller specifically targeted that family, or when any non-dev pointer has admitted=False.
            if (explicit_family_filter and spec.admitted_by_default) or (
                spec.admitted_by_default and not manifest.admitted
            ):
                _validate_route1_manifest_for_policy(
                    manifest, policy=policy, expected_version=expected_version
                )
    return matches


def _resolve_route1_step_c(
    abs_path: Path,
    *,
    policy: AdmissionPolicy,
    candidate_families: tuple[str, ...],
    explicit_family_filter: bool,
    expected_version: str | None,
) -> AdmittedInput | None:
    leaf_dir = abs_path.parent
    owners = _inspect_root_route1(
        leaf_dir,
        abs_path.name,
        requested_path=abs_path,
        policy=policy,
        candidate_families=candidate_families,
        explicit_family_filter=explicit_family_filter,
        expected_version=expected_version,
        strict_root=True,
    )
    if len(owners) > 1:
        fams = [o.producer_family for o in owners]
        raise AdmissionError(
            f"Ambiguous Route 1 ownership for {abs_path.name!r} in {leaf_dir}: families={fams}"
        )
    if len(owners) == 1:
        return owners[0]

    # Check bounded ancestor directories for multi-level staged logical names (e.g. nixl_kv_read).
    for ancestor in abs_path.parents:
        if ancestor == leaf_dir:
            continue
        # Stop walking outside repo_root if inside repo_root, and limit depth to 5 levels.
        rel_parts = abs_path.relative_to(ancestor).parts
        if len(rel_parts) > 6 or ancestor == ancestor.parent:
            break
        if any(
            (current_pointer_path(ancestor, fam).exists() or current_pointer_path(ancestor, fam).is_symlink())
            for fam in candidate_families
        ):
            rel_logical = Path(*rel_parts).as_posix()
            anc_owners = _inspect_root_route1(
                ancestor,
                rel_logical,
                requested_path=abs_path,
                policy=policy,
                candidate_families=candidate_families,
                explicit_family_filter=explicit_family_filter,
                expected_version=expected_version,
                strict_root=False,
            )
            if len(anc_owners) > 1:
                fams = [o.producer_family for o in anc_owners]
                raise AdmissionError(
                    f"Ambiguous Route 1 ownership for {rel_logical!r} in {ancestor}: families={fams}"
                )
            if len(anc_owners) == 1:
                return anc_owners[0]
        if policy.repo_root is not None and ancestor == policy.repo_root:
            break
    return None


def _resolve_route2_step_d(
    abs_path: Path,
    *,
    policy: AdmissionPolicy,
    expected_version: str | None,
) -> AdmittedInput | None:
    if not policy.allow_historical_allowlist:
        return None
    assert policy.repo_root is not None
    assert policy.allowlist_path is not None
    vllm_root = Path(os.path.abspath(os.fspath(policy.repo_root / "data" / "profiling" / "vllm")))
    try:
        rel = abs_path.relative_to(vllm_root)
    except ValueError:
        return None
    _ensure_no_symlink(abs_path, boundary=vllm_root)
    relpath = rel.as_posix()
    version_dir = relpath.split("/", 1)[0] if "/" in relpath else ""
    if version_dir not in SUPPORTED_VLLM_VERSIONS:
        raise AdmissionError(
            f"Historical profiling path {relpath!r} is outside supported version directories "
            f"{SUPPORTED_VLLM_VERSIONS}"
        )
    if expected_version is not None and version_dir != expected_version:
        raise AdmissionError(
            f"Historical profiling asset {relpath!r} belongs to vLLM version {version_dir!r}, "
            f"expected {expected_version!r}"
        )
    try:
        allowlist = load_historical_allowlist(policy.allowlist_path)
        entry = verify_historical_file(relpath, abs_path, allowlist)
        allowlist_sha = file_sha256(policy.allowlist_path)
    except (HistoricalAllowlistError, ProvenanceEnvelopeError, OSError) as exc:
        raise AdmissionError(
            f"Historical allowlist verification failed for {relpath!r}: {exc}"
        ) from exc
    sidecar_candidate = abs_path.with_name(f"{abs_path.stem}_provenance.json")
    sidecar_path: Path | None = None
    sidecar_sha256: str | None = None
    sidecar_meta: dict[str, Any] = {}
    if sidecar_candidate.exists() or sidecar_candidate.is_symlink():
        _ensure_no_symlink(sidecar_candidate, boundary=vllm_root)
        sidecar_relpath = sidecar_candidate.relative_to(vllm_root).as_posix()
        if sidecar_relpath in allowlist.files:
            try:
                sidecar_entry = verify_historical_file(sidecar_relpath, sidecar_candidate, allowlist)
                sidecar_sha256 = sidecar_entry.sha256
            except (HistoricalAllowlistError, ProvenanceEnvelopeError, OSError) as exc:
                raise AdmissionError(
                    f"Historical allowlist verification failed for sidecar {sidecar_relpath!r}: {exc}"
                ) from exc
        sidecar_bytes = _read_regular_bytes_no_symlink(sidecar_candidate)
        if sidecar_sha256 is None:
            sidecar_sha256 = hashlib.sha256(sidecar_bytes).hexdigest()
        sidecar_path = sidecar_candidate
        try:
            decoded_sidecar = json.loads(sidecar_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            decoded_sidecar = None
        if isinstance(decoded_sidecar, Mapping):
            sidecar_meta = _extract_optional_sidecar_metadata(decoded_sidecar)

    sidecar_device_names: tuple[str, ...] = sidecar_meta.get("device_names", ())
    derived_sku = _derive_device_sku(sidecar_device_names, abs_path)
    resolved_sku = derived_sku or sidecar_meta.get("device_sku")

    return AdmittedInput(
        requested_path=abs_path,
        resolved_path=abs_path,
        route="historical_allowlist",
        sha256=entry.sha256,
        byte_size=entry.size_bytes,
        vllm_version_label=version_dir,
        producer_family=None,
        generation_id=None,
        manifest_sha256=None,
        provenance_sha256=None,
        verification_status="historical_allowlist",
        device_sku=resolved_sku,
        device_names=sidecar_device_names,
        runtime_fingerprint=None,
        allowlist_relpath=relpath,
        allowlist_sha256=allowlist_sha,
        op_family=sidecar_meta.get("op_family"),
        execution_mode=sidecar_meta.get("execution_mode"),
        executed_provider=sidecar_meta.get("executed_provider") or "unknown_historical",
        standalone_stamp=sidecar_meta.get("standalone_stamp"),
        build_variant=sidecar_meta.get("build_variant"),
        source_revision=sidecar_meta.get("source_revision"),
        platform=sidecar_meta.get("platform"),
        declared_instrumentation_kind=sidecar_meta.get("declared_instrumentation_kind"),
        runtime_versions=sidecar_meta.get("runtime_versions", ()),
        sidecar_path=sidecar_path,
        sidecar_sha256=sidecar_sha256,
    )


def admit_path(
    path: str | os.PathLike[str],
    *,
    policy: AdmissionPolicy | None = None,
    snapshot: RunAdmissionSnapshot | None = None,
    producer_family: str | Sequence[str] | None = None,
    expected_vllm_version: str | None = None,
    expected_artifact_kind: str | None = None,
) -> AdmittedInput:
    """Resolve and verify ``path`` via fail-closed Route 1 -> Route 2 admission."""
    base_policy = (
        policy
        if policy is not None
        else (snapshot.policy if snapshot is not None else AdmissionPolicy.strict())
    )
    effective_version = _merge_expected_vllm_version(
        base_policy.expected_vllm_version, expected_vllm_version
    )
    candidate_families = _normalize_candidate_families(producer_family)
    explicit_family_filter = producer_family is not None

    raw_str = os.fspath(path)
    if not raw_str:
        raise AdmissionError("Cannot admit empty profiling path")
    raw_path = Path(raw_str)
    abs_path = Path(os.path.abspath(raw_str))
    # Anchor repo-relative paths when running outside repo_root only if CWD misses and repo_root hits.
    if (
        not raw_path.is_absolute()
        and base_policy.repo_root is not None
        and not abs_path.exists()
        and not abs_path.is_symlink()
    ):
        repo_candidate = Path(os.path.abspath(os.fspath(base_policy.repo_root / raw_path)))
        if repo_candidate.exists() or repo_candidate.is_symlink() or _is_route1_or_allowlist_candidate(
            repo_candidate, base_policy, candidate_families
        ):
            abs_path = repo_candidate

    # Pinned snapshot check first (TOCTOU immunity against mid-run swaps).
    if snapshot is not None:
        pinned = snapshot.lookup(abs_path)
        if pinned is not None:
            return _validate_admitted_against_request(
                pinned,
                policy=base_policy,
                allowed_families=candidate_families if explicit_family_filter else None,
                expected_vllm_version=effective_version,
            )

    # Step A: Unconditional quarantine / symlink check.
    if _is_quarantined_path(abs_path):
        raise AdmissionError(
            f"Quarantined unverified debug artifact cannot be admitted: {abs_path}"
        )
    if raw_path.is_symlink() or abs_path.is_symlink():
        raise AdmissionError(f"Symlink profiling asset is forbidden: {raw_str}")

    # Step B: Direct path inside .../generations/<family>/<gen_id>/<staged_relpath>.
    direct = _resolve_generation_step_b(
        abs_path,
        policy=base_policy,
        candidate_families=candidate_families if explicit_family_filter else None,
        expected_version=effective_version,
    )
    if direct is not None:
        return direct

    # Step C: Route 1 per-family current.<producer_family> in path.parent / ancestors.
    route1 = _resolve_route1_step_c(
        abs_path,
        policy=base_policy,
        candidate_families=candidate_families,
        explicit_family_filter=explicit_family_filter,
        expected_version=effective_version,
    )
    if route1 is not None:
        return route1

    # Step D: Route 2 closed SHA-256 historical_allowlist.json.
    route2 = _resolve_route2_step_d(
        abs_path,
        policy=base_policy,
        expected_version=effective_version,
    )
    if route2 is not None:
        return route2

    # Step D2: External qualified .admission.json receipt for standalone JSON artifacts.
    if (
        not explicit_family_filter
        and abs_path.suffix == ".json"
        and base_policy.allow_external_qualified_receipt
    ):
        receipt_path = abs_path.with_suffix(".admission.json")
        if receipt_path.exists() or receipt_path.is_symlink():
            _, admitted = _verify_and_read_external_qualified_json(
                abs_path,
                receipt_path,
                effective_version=effective_version,
                expected_artifact_kind=expected_artifact_kind,
            )
            return admitted

    # Step E: Fail closed.
    raise AdmissionError(
        f"Unadmitted profiling asset {abs_path}: no valid Route 1 current.<family> generation "
        "and not present in verified Route 2 historical_allowlist.json"
    )


def _is_route1_or_allowlist_candidate(
    abs_path: Path,
    policy: AdmissionPolicy,
    candidate_families: tuple[str, ...],
) -> bool:
    leaf = abs_path.parent
    if any(
        (current_pointer_path(leaf, fam).exists() or current_pointer_path(leaf, fam).is_symlink())
        for fam in candidate_families
    ):
        return True
    if policy.repo_root is None or policy.allowlist_path is None:
        return False
    vllm_root = Path(os.path.abspath(os.fspath(policy.repo_root / "data" / "profiling" / "vllm")))
    try:
        rel = abs_path.relative_to(vllm_root).as_posix()
    except ValueError:
        return False
    if not policy.allowlist_path.is_file():
        return False
    try:
        allowlist = load_historical_allowlist(policy.allowlist_path)
    except HistoricalAllowlistError:
        return False
    return allowlist.lookup_digested(rel) is not None


def read_admitted_bytes(
    path: str | os.PathLike[str],
    *,
    policy: AdmissionPolicy | None = None,
    snapshot: RunAdmissionSnapshot | None = None,
    producer_family: str | Sequence[str] | None = None,
    expected_vllm_version: str | None = None,
    expected_artifact_kind: str | None = None,
) -> tuple[bytes, AdmittedInput]:
    """Admit ``path`` and read its exact verified bytes from ``resolved_path``."""
    admitted = admit_path(
        path,
        policy=policy,
        snapshot=snapshot,
        producer_family=producer_family,
        expected_vllm_version=expected_vllm_version,
        expected_artifact_kind=expected_artifact_kind,
    )
    boundary = (
        policy.repo_root
        if (policy is not None and admitted.route == "historical_allowlist")
        else None
    )
    raw = _read_regular_bytes_verified(
        admitted.resolved_path,
        expected_sha256=admitted.sha256,
        expected_size=admitted.byte_size,
        boundary=boundary,
    )
    return raw, admitted


def read_admitted_text(
    path: str | os.PathLike[str],
    *,
    encoding: str = "utf-8",
    policy: AdmissionPolicy | None = None,
    snapshot: RunAdmissionSnapshot | None = None,
    producer_family: str | Sequence[str] | None = None,
    expected_vllm_version: str | None = None,
    expected_artifact_kind: str | None = None,
) -> tuple[str, AdmittedInput]:
    """Admit ``path`` and return its decoded text plus pinned provenance."""
    raw, admitted = read_admitted_bytes(
        path,
        policy=policy,
        snapshot=snapshot,
        producer_family=producer_family,
        expected_vllm_version=expected_vllm_version,
        expected_artifact_kind=expected_artifact_kind,
    )
    try:
        text = raw.decode(encoding)
    except UnicodeDecodeError as exc:
        raise AdmissionError(f"Failed decoding admitted text {admitted.resolved_path}: {exc}") from exc
    return text, admitted


def read_admitted_json(
    path: str | os.PathLike[str],
    *,
    encoding: str = "utf-8",
    policy: AdmissionPolicy | None = None,
    snapshot: RunAdmissionSnapshot | None = None,
    producer_family: str | Sequence[str] | None = None,
    expected_vllm_version: str | None = None,
    expected_artifact_kind: str | None = None,
) -> tuple[Any, AdmittedInput]:
    """Admit ``path`` and parse JSON over its verified bytes."""
    text, admitted = read_admitted_text(
        path,
        encoding=encoding,
        policy=policy,
        snapshot=snapshot,
        producer_family=producer_family,
        expected_vllm_version=expected_vllm_version,
        expected_artifact_kind=expected_artifact_kind,
    )
    try:
        return json.loads(text), admitted
    except json.JSONDecodeError as exc:
        raise AdmissionError(f"Malformed JSON in admitted asset {admitted.resolved_path}: {exc}") from exc


def open_admitted_text(
    path: str | os.PathLike[str],
    *,
    encoding: str = "utf-8",
    newline: str | None = "",
    policy: AdmissionPolicy | None = None,
    snapshot: RunAdmissionSnapshot | None = None,
    producer_family: str | Sequence[str] | None = None,
    expected_vllm_version: str | None = None,
) -> io.StringIO:
    """Return an in-memory ``io.StringIO`` over verified admitted bytes."""
    text, _ = read_admitted_text(
        path,
        encoding=encoding,
        policy=policy,
        snapshot=snapshot,
        producer_family=producer_family,
        expected_vllm_version=expected_vllm_version,
    )
    return io.StringIO(text, newline=newline)


def open_admitted_binary(
    path: str | os.PathLike[str],
    *,
    policy: AdmissionPolicy | None = None,
    snapshot: RunAdmissionSnapshot | None = None,
    producer_family: str | Sequence[str] | None = None,
    expected_vllm_version: str | None = None,
) -> io.BytesIO:
    """Return an in-memory ``io.BytesIO`` over verified admitted bytes."""
    raw, _ = read_admitted_bytes(
        path,
        policy=policy,
        snapshot=snapshot,
        producer_family=producer_family,
        expected_vllm_version=expected_vllm_version,
    )
    return io.BytesIO(raw)


def admitted_dataset_fingerprint(
    path: str | os.PathLike[str],
    *,
    policy: AdmissionPolicy | None = None,
    snapshot: RunAdmissionSnapshot | None = None,
    producer_family: str | Sequence[str] | None = None,
    expected_vllm_version: str | None = None,
) -> str:
    """Return the SHA-256 hex digest over verified admitted bytes of ``path``."""
    _, admitted = read_admitted_bytes(
        path,
        policy=policy,
        snapshot=snapshot,
        producer_family=producer_family,
        expected_vllm_version=expected_vllm_version,
    )
    return admitted.sha256


def read_verified_digest_bytes(
    path: str | os.PathLike[str],
    *,
    expected_sha256: str,
    boundary_root: str | os.PathLike[str] | None = None,
) -> bytes:
    """Read a non-symlink file and verify exact SHA-256 match (for receipt companions)."""
    raw_str = os.fspath(path)
    if not raw_str:
        raise AdmissionError("Cannot read empty companion artifact path")
    target = Path(os.path.abspath(raw_str))
    if _is_quarantined_path(target):
        raise AdmissionError(f"Quarantined companion artifact forbidden: {target}")
    if Path(raw_str).is_symlink() or target.is_symlink():
        raise AdmissionError(f"Symlink companion artifact forbidden: {target}")
    boundary = Path(os.path.abspath(os.fspath(boundary_root))) if boundary_root is not None else None
    if boundary is not None:
        try:
            target.relative_to(boundary)
        except ValueError as exc:
            raise AdmissionError(
                f"Companion artifact {target} escapes boundary {boundary}"
            ) from exc
    raw = _read_regular_bytes_no_symlink(target, boundary=boundary)
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != expected_sha256:
        raise AdmissionError(
            f"SHA-256 mismatch on companion artifact {target}: "
            f"actual={actual_sha} != expected={expected_sha256}"
        )
    return raw


def _verify_receipt_reference(
    directory: Path,
    reference: Any,
    *,
    field_name: str,
    allow_empty: bool = False,
) -> bytes:
    """Validate and read a single confined ``{path, sha256}`` receipt evidence reference."""
    if not isinstance(reference, Mapping):
        raise AdmissionError(f"External receipt {field_name} entry must be a mapping")
    rel = reference.get("path")
    if (
        not isinstance(rel, str)
        or not rel
        or rel != rel.strip()
        or "\x00" in rel
        or "\\" in rel
        or rel.startswith("/")
    ):
        raise AdmissionError(f"Invalid external receipt {field_name}.path: {rel!r}")
    parts = rel.split("/")
    if any(not part or part in (".", "..") for part in parts):
        raise AdmissionError(f"Unconfined external receipt {field_name}.path: {rel!r}")
    try:
        expected_sha = validate_sha256_hex(
            reference.get("sha256"), field_name=f"{field_name}.sha256"
        )
    except ProvenanceEnvelopeError as exc:
        raise AdmissionError(str(exc)) from exc
    target = Path(os.path.abspath(os.fspath(directory / rel)))
    abs_dir = Path(os.path.abspath(os.fspath(directory)))
    try:
        target.relative_to(abs_dir)
    except ValueError as exc:
        raise AdmissionError(f"Receipt reference {rel!r} escapes {abs_dir}") from exc
    raw = read_verified_digest_bytes(target, expected_sha256=expected_sha, boundary_root=abs_dir)
    if not allow_empty and not raw:
        raise AdmissionError(f"External receipt {field_name} file {target} cannot be empty")
    return raw


def _verify_and_read_external_qualified_json(
    abs_table: Path,
    receipt_path: Path,
    *,
    effective_version: str | None,
    expected_artifact_kind: str | None = None,
) -> tuple[Any, AdmittedInput]:
    """Verify sibling ``.admission.json`` receipt + confined evidence and parse table JSON."""
    if _is_quarantined_path(abs_table) or _is_quarantined_path(receipt_path):
        raise AdmissionError(
            f"Quarantined unverified debug artifact cannot be admitted: ({abs_table}, {receipt_path})"
        )
    if abs_table.is_symlink() or receipt_path.is_symlink():
        raise AdmissionError(
            f"Symlink artifact or receipt is forbidden: ({abs_table}, {receipt_path})"
        )
    if not abs_table.is_file():
        raise AdmissionError(f"Missing externally qualified JSON table: {abs_table}")
    if not receipt_path.is_file():
        raise AdmissionError(f"Missing external qualification receipt: {receipt_path}")

    table_bytes = _read_regular_bytes_no_symlink(abs_table)
    receipt_bytes = _read_regular_bytes_no_symlink(receipt_path)
    table_sha = hashlib.sha256(table_bytes).hexdigest()
    receipt_sha = hashlib.sha256(receipt_bytes).hexdigest()

    try:
        table_payload = json.loads(table_bytes.decode("utf-8"))
        receipt_payload = json.loads(receipt_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AdmissionError(
            f"Malformed JSON in external qualified pair ({abs_table}, {receipt_path}): {exc}"
        ) from exc

    if not isinstance(receipt_payload, Mapping):
        raise AdmissionError(f"Admission receipt {receipt_path} must be a JSON object")

    schema_ver = receipt_payload.get("schema_version")
    receipt_vllm_version = receipt_payload.get("vllm_version_label")

    if schema_ver == _EXTERNAL_QUALIFIED_RECEIPT_V1:
        artifact_kind = receipt_payload.get("artifact_kind")
        if not isinstance(artifact_kind, str) or not artifact_kind.strip():
            raise AdmissionError(
                f"External receipt {receipt_path} missing non-empty artifact_kind"
            )
        if expected_artifact_kind is not None and artifact_kind != expected_artifact_kind:
            raise AdmissionError(
                f"External receipt {receipt_path} artifact_kind={artifact_kind!r}, "
                f"expected {expected_artifact_kind!r}"
            )
        if receipt_payload.get("verdict") != "PASS":
            raise AdmissionError(
                f"External receipt {receipt_path} has verdict={receipt_payload.get('verdict')!r}, expected 'PASS'"
            )
        try:
            declared_sha = validate_sha256_hex(
                receipt_payload.get("artifact_sha256"), field_name="artifact_sha256"
            )
        except ProvenanceEnvelopeError as exc:
            raise AdmissionError(f"Invalid external receipt {receipt_path}: {exc}") from exc
        if declared_sha != table_sha:
            raise AdmissionError(
                f"External receipt {receipt_path} artifact_sha256 mismatch against {abs_table}"
            )
        declared_size = receipt_payload.get("byte_size")
        if (
            not isinstance(declared_size, int)
            or isinstance(declared_size, bool)
            or declared_size != len(table_bytes)
        ):
            raise AdmissionError(
                f"External receipt {receipt_path} byte_size={declared_size!r} != {len(table_bytes)}"
            )
        if not isinstance(receipt_vllm_version, str) or not receipt_vllm_version:
            raise AdmissionError(
                f"External receipt {receipt_path} missing vllm_version_label"
            )
        installed_version = receipt_payload.get("installed_vllm_version")
        if installed_version is None:
            if receipt_vllm_version not in VLLM_INSTALLED_VERSIONS:
                raise AdmissionError(
                    f"External receipt {receipt_path} unknown vllm_version_label={receipt_vllm_version!r}"
                )
            installed_to_check = VLLM_INSTALLED_VERSIONS[receipt_vllm_version]
        else:
            installed_to_check = installed_version
        try:
            validate_vllm_version(receipt_vllm_version, installed_to_check)
        except ProvenanceContractError as exc:
            raise AdmissionError(f"External receipt {receipt_path} invalid vLLM version: {exc}") from exc
        if effective_version is not None and receipt_vllm_version != effective_version:
            raise AdmissionError(
                f"External receipt {receipt_path} vllm_version_label={receipt_vllm_version!r} "
                f"!= expected {effective_version!r}"
            )
        device_sku_val = receipt_payload.get("device_sku")
        if not isinstance(device_sku_val, str) or not device_sku_val.strip():
            raise AdmissionError(
                f"External receipt {receipt_path} missing non-empty device_sku"
            )
        evidence_list = receipt_payload.get("evidence")
        if not isinstance(evidence_list, list) or not evidence_list:
            raise AdmissionError(
                f"External receipt {receipt_path} requires non-empty evidence list"
            )
        for idx, ref in enumerate(evidence_list):
            _verify_receipt_reference(
                abs_table.parent, ref, field_name=f"evidence[{idx}]", allow_empty=False
            )
        resolved_label = receipt_vllm_version
        device_names: tuple[str, ...] = (
            (str(receipt_payload["device_name"]),)
            if isinstance(receipt_payload.get("device_name"), str)
            and receipt_payload["device_name"]
            else ()
        )
        device_sku: str | None = device_sku_val.strip().lower()
    elif schema_ver == _DSA_FULL_DUMMY_SCHEMA:
        if expected_artifact_kind is not None and expected_artifact_kind != "dsa_full_dummy":
            raise AdmissionError(
                f"External receipt {receipt_path} has schema {schema_ver!r}, "
                f"expected artifact_kind={expected_artifact_kind!r}"
            )
        if receipt_payload.get("verdict") != "PASS":
            raise AdmissionError(
                f"External DSA receipt {receipt_path} has verdict={receipt_payload.get('verdict')!r}, expected 'PASS'"
            )
        if receipt_payload.get("sidecar_sha256") != table_sha:
            raise AdmissionError(
                f"External DSA receipt {receipt_path} sidecar_sha256 mismatch against {abs_table}"
            )
        if (
            receipt_vllm_version is not None
            and effective_version is not None
            and receipt_vllm_version != effective_version
        ):
            raise AdmissionError(
                f"External DSA receipt {receipt_path} vllm_version_label={receipt_vllm_version!r} "
                f"!= expected {effective_version!r}"
            )
        _verify_receipt_reference(
            abs_table.parent,
            receipt_payload.get("native_config"),
            field_name="native_config",
            allow_empty=False,
        )
        evidence_list = receipt_payload.get("evidence")
        if not isinstance(evidence_list, list) or not evidence_list:
            raise AdmissionError(
                f"External DSA receipt {receipt_path} requires non-empty qualification evidence"
            )
        for idx, ref in enumerate(evidence_list):
            _verify_receipt_reference(
                abs_table.parent, ref, field_name=f"evidence[{idx}]", allow_empty=False
            )
        resolved_label = (
            str(receipt_vllm_version)
            if receipt_vllm_version is not None
            else (effective_version or "v0.28.0")
        )
        identity = table_payload.get("identity") if isinstance(table_payload, Mapping) else None
        dev_name = identity.get("device_name") if isinstance(identity, Mapping) else None
        device_names = (str(dev_name),) if isinstance(dev_name, str) and dev_name else ()
        device_sku = _derive_device_sku(device_names, abs_table)
    else:
        raise AdmissionError(
            f"Unsupported external qualification receipt schema_version={schema_ver!r} in {receipt_path}"
        )

    receipt_meta = _extract_optional_sidecar_metadata(receipt_payload)
    admitted = AdmittedInput(
        requested_path=abs_table,
        resolved_path=abs_table,
        route="external_qualified_receipt",
        sha256=table_sha,
        byte_size=len(table_bytes),
        vllm_version_label=resolved_label,
        producer_family=None,
        generation_id=None,
        manifest_sha256=None,
        provenance_sha256=receipt_sha,
        verification_status="external_qualified",
        device_sku=device_sku,
        device_names=device_names,
        runtime_fingerprint=None,
        allowlist_relpath=None,
        allowlist_sha256=None,
        op_family=receipt_meta.get("op_family"),
        execution_mode=receipt_meta.get("execution_mode"),
        executed_provider=receipt_meta.get("executed_provider"),
        standalone_stamp=receipt_meta.get("standalone_stamp"),
        build_variant=receipt_meta.get("build_variant"),
        source_revision=receipt_meta.get("source_revision"),
        platform=receipt_meta.get("platform"),
        declared_instrumentation_kind=receipt_meta.get("declared_instrumentation_kind"),
        runtime_versions=receipt_meta.get("runtime_versions", ()),
        sidecar_path=receipt_path,
        sidecar_sha256=receipt_sha,
    )
    return table_payload, admitted


def read_admitted_external_qualified_json(
    table_path: str | os.PathLike[str],
    admission_path: str | os.PathLike[str] | None = None,
    *,
    policy: AdmissionPolicy | None = None,
    snapshot: RunAdmissionSnapshot | None = None,
    producer_family: str | Sequence[str] | None = None,
    expected_vllm_version: str | None = None,
    expected_artifact_kind: str | None = None,
) -> tuple[Any, AdmittedInput]:
    """Read a JSON table via Route 1/2 first, else verified external ``.admission.json``."""
    base_policy = (
        policy
        if policy is not None
        else (snapshot.policy if snapshot is not None else AdmissionPolicy.strict())
    )
    effective_version = _merge_expected_vllm_version(
        base_policy.expected_vllm_version, expected_vllm_version
    )
    table_str = os.fspath(table_path)
    if not table_str:
        raise AdmissionError("Cannot admit empty table_path")
    abs_table = Path(os.path.abspath(table_str))
    if _is_quarantined_path(abs_table):
        raise AdmissionError(f"Quarantined table path cannot be admitted: {abs_table}")
    if Path(table_str).is_symlink() or abs_table.is_symlink():
        raise AdmissionError(f"Symlink table path is forbidden: {abs_table}")

    receipt_path = (
        Path(os.path.abspath(os.fspath(admission_path)))
        if admission_path is not None
        else abs_table.with_suffix(".admission.json")
    )
    if _is_quarantined_path(receipt_path):
        raise AdmissionError(f"Quarantined admission receipt forbidden: {receipt_path}")
    if (admission_path is not None and Path(os.fspath(admission_path)).is_symlink()) or receipt_path.is_symlink():
        raise AdmissionError(f"Symlink admission receipt is forbidden: {receipt_path}")

    # Pinned snapshot check
    if snapshot is not None and snapshot.lookup(abs_table) is not None:
        return read_admitted_json(
            abs_table,
            policy=base_policy,
            snapshot=snapshot,
            producer_family=producer_family,
            expected_vllm_version=effective_version,
            expected_artifact_kind=expected_artifact_kind,
        )

    candidate_families = _normalize_candidate_families(producer_family)
    explicit_family_filter = producer_family is not None

    # Enforce Step B / Route 1 / Route 2 first without allowing corrupt pointers to fall back.
    direct = _resolve_generation_step_b(
        abs_table,
        policy=base_policy,
        candidate_families=candidate_families if explicit_family_filter else None,
        expected_version=effective_version,
    )
    if direct is not None:
        raw = _read_regular_bytes_verified(
            direct.resolved_path,
            expected_sha256=direct.sha256,
            expected_size=direct.byte_size,
        )
        return json.loads(raw.decode("utf-8")), direct

    route1 = _resolve_route1_step_c(
        abs_table,
        policy=base_policy,
        candidate_families=candidate_families,
        explicit_family_filter=explicit_family_filter,
        expected_version=effective_version,
    )
    if route1 is not None:
        raw = _read_regular_bytes_verified(
            route1.resolved_path,
            expected_sha256=route1.sha256,
            expected_size=route1.byte_size,
        )
        return json.loads(raw.decode("utf-8")), route1

    route2 = _resolve_route2_step_d(
        abs_table,
        policy=base_policy,
        expected_version=effective_version,
    )
    if route2 is not None:
        raw = _read_regular_bytes_verified(
            route2.resolved_path,
            expected_sha256=route2.sha256,
            expected_size=route2.byte_size,
            boundary=base_policy.repo_root,
        )
        return json.loads(raw.decode("utf-8")), route2

    if not base_policy.allow_external_qualified_receipt:
        raise AdmissionError(f"External qualified receipt disabled for {abs_table}")

    return _verify_and_read_external_qualified_json(
        abs_table,
        receipt_path,
        effective_version=effective_version,
        expected_artifact_kind=expected_artifact_kind,
    )


def has_admitted_or_present_input(
    path: str | os.PathLike[str],
    *,
    policy: AdmissionPolicy | None = None,
    snapshot: RunAdmissionSnapshot | None = None,
    producer_family: str | Sequence[str] | None = None,
    expected_vllm_version: str | None = None,
    expected_artifact_kind: str | None = None,
) -> tuple[bool, AdmittedInput | None]:
    """Check whether ``path`` is admitted (Route 1 or Route 2) vs genuinely absent.

    Returns ``(True, AdmittedInput)`` when admitted (including Route 1 staged
    files without a flat mirror). Returns ``(False, None)`` ONLY when the file
    is absent from disk, not listed in ``historical_allowlist.json``, and not
    owned by any Route 1 pointer. Any quarantined path, symlink, corrupt pointer,
    or unadmitted on-disk file fails closed by raising ``AdmissionError``.
    """
    base_policy = (
        policy
        if policy is not None
        else (snapshot.policy if snapshot is not None else AdmissionPolicy.strict())
    )
    effective_version = _merge_expected_vllm_version(
        base_policy.expected_vllm_version, expected_vllm_version
    )
    raw_str = os.fspath(path)
    if not raw_str:
        return False, None

    raw_path = Path(raw_str)
    abs_path = Path(os.path.abspath(raw_str))
    candidate_families = _normalize_candidate_families(producer_family)
    if (
        not raw_path.is_absolute()
        and base_policy.repo_root is not None
        and not abs_path.exists()
        and not abs_path.is_symlink()
    ):
        repo_candidate = Path(os.path.abspath(os.fspath(base_policy.repo_root / raw_path)))
        if repo_candidate.exists() or repo_candidate.is_symlink() or _is_route1_or_allowlist_candidate(
            repo_candidate, base_policy, candidate_families
        ):
            abs_path = repo_candidate

    if _is_quarantined_path(abs_path):
        raise AdmissionError(f"Quarantined unverified debug artifact is forbidden: {abs_path}")
    if raw_path.is_symlink() or abs_path.is_symlink():
        raise AdmissionError(f"Symlink profiling asset is forbidden: {raw_str}")

    if snapshot is not None and snapshot.lookup(abs_path) is not None:
        return True, admit_path(
            abs_path,
            policy=base_policy,
            snapshot=snapshot,
            producer_family=producer_family,
            expected_vllm_version=effective_version,
        )

    # Direct generations/... path always passes through strict fail-closed admission.
    if GENERATIONS_DIR_NAME in abs_path.parts:
        return True, admit_path(
            abs_path,
            policy=base_policy,
            snapshot=snapshot,
            producer_family=producer_family,
            expected_vllm_version=effective_version,
        )

    route1 = _resolve_route1_step_c(
        abs_path,
        policy=base_policy,
        candidate_families=candidate_families,
        explicit_family_filter=producer_family is not None,
        expected_version=effective_version,
    )
    if route1 is not None:
        return True, route1

    # Check if allowlist explicitly tracks this path under data/profiling/vllm/ (fail if missing on disk!).
    if base_policy.allow_historical_allowlist and base_policy.repo_root is not None and base_policy.allowlist_path is not None:
        vllm_root = Path(os.path.abspath(os.fspath(base_policy.repo_root / "data" / "profiling" / "vllm")))
        try:
            rel = abs_path.relative_to(vllm_root).as_posix()
        except ValueError:
            rel = None
        if rel is not None and base_policy.allowlist_path.is_file():
            try:
                allowlist = load_historical_allowlist(base_policy.allowlist_path)
            except HistoricalAllowlistError as exc:
                raise AdmissionError(f"Invalid historical allowlist: {exc}") from exc
            if allowlist.lookup_digested(rel) is not None:
                return True, admit_path(
                    abs_path,
                    policy=base_policy,
                    snapshot=snapshot,
                    producer_family=producer_family,
                    expected_vllm_version=effective_version,
                )

    if abs_path.exists() or abs_path.is_symlink() or (
        abs_path.suffix == ".json" and (abs_path.with_suffix(".admission.json").exists() or abs_path.with_suffix(".admission.json").is_symlink())
    ):
        return True, admit_path(
            abs_path,
            policy=base_policy,
            snapshot=snapshot,
            producer_family=producer_family,
            expected_vllm_version=effective_version,
            expected_artifact_kind=expected_artifact_kind,
        )

    return False, None


def _normalize_input_spec(
    item: (
        str
        | os.PathLike[str]
        | tuple[str | os.PathLike[str], str | Sequence[str] | None]
        | tuple[str | os.PathLike[str], str | Sequence[str] | None, str | None]
    ),
) -> tuple[str | os.PathLike[str], str | Sequence[str] | None, str | None]:
    if isinstance(item, tuple):
        if len(item) == 2:
            return item[0], item[1], None
        if len(item) == 3:
            return item[0], item[1], item[2]
        raise AdmissionError(f"Expected (path, producer_family[, artifact_kind]) tuple, got {item!r}")
    return item, None, None


def build_run_admission_snapshot(
    inputs: Iterable[Any] = (),
    *,
    policy: AdmissionPolicy | None = None,
    vllm_version_label: str | None = None,
    optional_inputs: Iterable[Any] = (),
) -> RunAdmissionSnapshot:
    """Preflight-admit and cryptographically pin all active inputs into a ``RunAdmissionSnapshot``."""
    base_policy = policy if policy is not None else AdmissionPolicy.strict(expected_vllm_version=vllm_version_label)
    effective_version = _merge_expected_vllm_version(
        base_policy.expected_vllm_version, vllm_version_label
    )
    pinned: list[AdmittedInput] = []
    seen_keys: dict[str, AdmittedInput] = {}

    for item in inputs:
        raw_path, fam, artifact_kind = _normalize_input_spec(item)
        if not os.fspath(raw_path):
            continue
        admitted = admit_path(
            raw_path,
            policy=base_policy,
            producer_family=fam,
            expected_vllm_version=effective_version,
            expected_artifact_kind=artifact_kind,
        )
        key = _normalize_path_key(admitted.requested_path)
        if key in seen_keys:
            if seen_keys[key].sha256 != admitted.sha256:
                raise AdmissionError(f"Conflicting admitted digests for {key!r}")
            continue
        seen_keys[key] = admitted
        pinned.append(admitted)

    for item in optional_inputs:
        raw_path, fam, artifact_kind = _normalize_input_spec(item)
        if not os.fspath(raw_path):
            continue
        present, admitted = has_admitted_or_present_input(
            raw_path,
            policy=base_policy,
            producer_family=fam,
            expected_vllm_version=effective_version,
            expected_artifact_kind=artifact_kind,
        )
        if not present or admitted is None:
            continue
        key = _normalize_path_key(admitted.requested_path)
        if key in seen_keys:
            if seen_keys[key].sha256 != admitted.sha256:
                raise AdmissionError(f"Conflicting admitted digests for {key!r}")
            continue
        seen_keys[key] = admitted
        pinned.append(admitted)

    resolved_version = effective_version or (
        pinned[0].vllm_version_label if pinned and len({e.vllm_version_label for e in pinned}) == 1 else ""
    )
    allowlist_sha = ""
    if (
        base_policy.allow_historical_allowlist
        and base_policy.allowlist_path is not None
        and base_policy.allowlist_path.is_file()
    ):
        allowlist_sha = file_sha256(base_policy.allowlist_path)

    return RunAdmissionSnapshot(
        policy=base_policy,
        vllm_version_label=resolved_version,
        allowlist_sha256=allowlist_sha,
        entries=tuple(pinned),
    )


__all__ = [
    "AdmissionError",
    "AdmissionPolicy",
    "AdmittedInput",
    "RunAdmissionSnapshot",
    "admit_path",
    "admitted_dataset_fingerprint",
    "build_run_admission_snapshot",
    "has_admitted_or_present_input",
    "open_admitted_binary",
    "open_admitted_text",
    "read_admitted_bytes",
    "read_admitted_external_qualified_json",
    "read_admitted_json",
    "read_admitted_text",
    "read_verified_digest_bytes",
]
