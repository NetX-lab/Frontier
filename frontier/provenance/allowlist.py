"""Closed historical inventory allowlist for Route 2 profiling assets.

Pure Python stdlib module: never imports ``frontier.config``,
``frontier.profiling``, or third-party scientific packages.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping

from frontier.provenance.envelope import (
    ProvenanceEnvelopeError,
    file_sha256,
    validate_sha256_hex,
)
from frontier.provenance.generation import atomic_write_json


ALLOWLIST_SCHEMA_VERSION = 1
HISTORICAL_ALLOWLIST_FILENAME = "historical_allowlist.json"

HISTORICAL_FILE_KINDS: tuple[str, ...] = (
    "csv",
    "json_table",
    "provenance_sidecar",
)
YAML_CONFIG_KIND = "yaml_config"

BASELINE_COUNT_KEYS: tuple[str, ...] = (
    "csv",
    "json_table",
    "provenance_sidecar",
    "digested_files",
    "yaml_configs",
    "tracked_files",
)


class HistoricalAllowlistError(ValueError):
    """Raised when the closed historical allowlist or an asset verification fails."""


def _validate_non_empty_str(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise HistoricalAllowlistError(f"{field_name} must be a non-empty string")
    return value.strip()


def _validate_non_negative_int(value: Any, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise HistoricalAllowlistError(f"{field_name} must be a non-negative integer")
    return value


def _validate_sha256(value: Any, *, field_name: str) -> str:
    try:
        return validate_sha256_hex(value, field_name=field_name)
    except ProvenanceEnvelopeError as exc:
        raise HistoricalAllowlistError(str(exc)) from exc


def _validate_relative_path(
    value: Any,
    *,
    field_name: str,
    allow_self: bool = False,
) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise HistoricalAllowlistError(
            f"{field_name} must be a canonical non-empty relative path without outer whitespace: {value!r}"
        )
    if "\x00" in value or "\\" in value or value.startswith("/") or value.endswith("/"):
        raise HistoricalAllowlistError(
            f"{field_name} must be a relative POSIX path without leading/trailing slashes: {value!r}"
        )
    parts = value.split("/")
    if any(not part or part in (".", "..") for part in parts):
        raise HistoricalAllowlistError(
            f"{field_name} contains empty, '.', or '..' path segments: {value!r}"
        )
    if not allow_self and (
        value == HISTORICAL_ALLOWLIST_FILENAME or parts[-1] == HISTORICAL_ALLOWLIST_FILENAME
    ):
        raise HistoricalAllowlistError(
            f"{field_name} cannot include self-manifest {HISTORICAL_ALLOWLIST_FILENAME!r}: {value!r}"
        )
    return value


def _classify_digested_kind(
    relative_path: str,
    *,
    declared_kind: Any = None,
) -> str:
    if relative_path.endswith(".csv"):
        expected = "csv"
    elif relative_path.endswith("_provenance.json"):
        expected = "provenance_sidecar"
    elif relative_path.endswith(".json"):
        expected = "json_table"
    else:
        raise HistoricalAllowlistError(
            f"Unsupported historical digested file extension for {relative_path!r}; "
            "expected .csv or .json"
        )
    if declared_kind is not None:
        if not isinstance(declared_kind, str) or declared_kind not in HISTORICAL_FILE_KINDS:
            raise HistoricalAllowlistError(
                f"Unsupported historical file kind {declared_kind!r} for {relative_path!r}; "
                f"allowed: {', '.join(HISTORICAL_FILE_KINDS)}"
            )
        if declared_kind != expected:
            raise HistoricalAllowlistError(
                f"Historical file kind {declared_kind!r} disagrees with path {relative_path!r} "
                f"(expected {expected!r})"
            )
    return expected


def classify_historical_file(relative_path: str) -> str:
    """Classify a canonical relative path under ``data/profiling/vllm/``."""
    normalized = _validate_relative_path(relative_path, field_name="relative_path")
    if normalized.endswith(".yaml"):
        return YAML_CONFIG_KIND
    return _classify_digested_kind(normalized)


def _compute_baseline_counts(
    files: Mapping[str, HistoricalFileEntry],
    yaml_configs: Iterable[str],
) -> dict[str, int]:
    csv_count = sum(1 for entry in files.values() if entry.kind == "csv")
    json_table_count = sum(1 for entry in files.values() if entry.kind == "json_table")
    sidecar_count = sum(
        1 for entry in files.values() if entry.kind == "provenance_sidecar"
    )
    digested_count = len(files)
    yaml_count = len(tuple(yaml_configs))
    return {
        "csv": csv_count,
        "json_table": json_table_count,
        "provenance_sidecar": sidecar_count,
        "digested_files": digested_count,
        "yaml_configs": yaml_count,
        "tracked_files": digested_count + yaml_count,
    }


@dataclass(frozen=True)
class HistoricalFileEntry:
    """Frozen baseline Route 2 file entry tracked by SHA-256 and byte size."""

    relative_path: str
    sha256: str
    size_bytes: int
    kind: str

    def __post_init__(self) -> None:
        normalized = _validate_relative_path(
            self.relative_path, field_name="HistoricalFileEntry.relative_path"
        )
        object.__setattr__(self, "relative_path", normalized)
        _validate_sha256(self.sha256, field_name="HistoricalFileEntry.sha256")
        _validate_non_negative_int(
            self.size_bytes, field_name="HistoricalFileEntry.size_bytes"
        )
        kind = _classify_digested_kind(normalized, declared_kind=self.kind)
        object.__setattr__(self, "kind", kind)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
        }

    @classmethod
    def from_dict(
        cls,
        relative_path: str,
        payload: Mapping[str, Any],
    ) -> HistoricalFileEntry:
        if not isinstance(payload, Mapping):
            raise HistoricalAllowlistError(
                f"Historical file entry for {relative_path!r} must be a mapping"
            )
        allowed_keys = {"kind", "sha256", "size_bytes", "relative_path"}
        unexpected = set(payload) - allowed_keys
        if unexpected:
            raise HistoricalAllowlistError(
                f"Unexpected keys in historical file entry {relative_path!r}: {sorted(unexpected)}"
            )
        if "relative_path" in payload and payload["relative_path"] != relative_path:
            raise HistoricalAllowlistError(
                f"File key {relative_path!r} disagrees with relative_path {payload['relative_path']!r}"
            )
        for req_key in ("kind", "sha256", "size_bytes"):
            if req_key not in payload:
                raise HistoricalAllowlistError(
                    f"Missing required key {req_key!r} in historical file entry {relative_path!r}"
                )
        return cls(
            relative_path=relative_path,
            sha256=payload["sha256"],
            size_bytes=payload["size_bytes"],
            kind=payload["kind"],
        )


@dataclass(frozen=True)
class HistoricalAmendment:
    """Explicitly audited post-freeze addition to the closed historical inventory."""

    amendment_id: str
    relative_path: str
    sha256: str
    size_bytes: int
    ticket: str
    reason: str
    approved_by: str
    kind: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "amendment_id",
            _validate_non_empty_str(
                self.amendment_id, field_name="HistoricalAmendment.amendment_id"
            ),
        )
        normalized = _validate_relative_path(
            self.relative_path, field_name="HistoricalAmendment.relative_path"
        )
        object.__setattr__(self, "relative_path", normalized)
        _validate_sha256(self.sha256, field_name="HistoricalAmendment.sha256")
        _validate_non_negative_int(
            self.size_bytes, field_name="HistoricalAmendment.size_bytes"
        )
        for field_name in ("ticket", "reason", "approved_by"):
            cleaned = _validate_non_empty_str(
                getattr(self, field_name),
                field_name=f"HistoricalAmendment.{field_name}",
            )
            object.__setattr__(self, field_name, cleaned)
        resolved_kind = _classify_digested_kind(normalized, declared_kind=self.kind)
        object.__setattr__(self, "kind", resolved_kind)

    def to_dict(self) -> dict[str, Any]:
        return {
            "amendment_id": self.amendment_id,
            "approved_by": self.approved_by,
            "kind": self.kind,
            "reason": self.reason,
            "relative_path": self.relative_path,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "ticket": self.ticket,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> HistoricalAmendment:
        if not isinstance(payload, Mapping):
            raise HistoricalAllowlistError("Historical amendment entry must be a mapping")
        required_keys = (
            "amendment_id",
            "relative_path",
            "sha256",
            "size_bytes",
            "ticket",
            "reason",
            "approved_by",
        )
        allowed_keys = set(required_keys) | {"kind"}
        unexpected = set(payload) - allowed_keys
        if unexpected:
            raise HistoricalAllowlistError(
                f"Unexpected keys in historical amendment entry: {sorted(unexpected)}"
            )
        for req_key in required_keys:
            if req_key not in payload:
                raise HistoricalAllowlistError(
                    f"Historical amendment entry missing required key {req_key!r}"
                )
        return cls(
            amendment_id=payload["amendment_id"],
            relative_path=payload["relative_path"],
            sha256=payload["sha256"],
            size_bytes=payload["size_bytes"],
            ticket=payload["ticket"],
            reason=payload["reason"],
            approved_by=payload["approved_by"],
            kind=payload.get("kind"),
        )


@dataclass(frozen=True)
class HistoricalAllowlist:
    """Closed SHA-256 and byte-size allowlist for shipped Route 2 profiling files."""

    baseline_counts: Mapping[str, int]
    yaml_configs: tuple[str, ...]
    amendments: tuple[HistoricalAmendment, ...]
    files: Mapping[str, HistoricalFileEntry]
    schema_version: int = ALLOWLIST_SCHEMA_VERSION
    excluded_self: str = HISTORICAL_ALLOWLIST_FILENAME

    def __post_init__(self) -> None:
        if (
            isinstance(self.schema_version, bool)
            or self.schema_version != ALLOWLIST_SCHEMA_VERSION
        ):
            raise HistoricalAllowlistError(
                f"Expected schema_version={ALLOWLIST_SCHEMA_VERSION!r}, got {self.schema_version!r}"
            )
        if self.excluded_self != HISTORICAL_ALLOWLIST_FILENAME:
            raise HistoricalAllowlistError(
                f"Expected excluded_self={HISTORICAL_ALLOWLIST_FILENAME!r}, got {self.excluded_self!r}"
            )

        if isinstance(self.yaml_configs, (str, bytes)) or not isinstance(
            self.yaml_configs, (tuple, list)
        ):
            raise HistoricalAllowlistError("yaml_configs must be a sequence of relative paths")
        seen_yaml: set[str] = set()
        normalized_yaml: list[str] = []
        for raw_yaml in self.yaml_configs:
            rel_yaml = _validate_relative_path(raw_yaml, field_name="yaml_configs[]")
            if not rel_yaml.endswith(".yaml"):
                raise HistoricalAllowlistError(
                    f"yaml_configs[] entry must end with '.yaml': {rel_yaml!r}"
                )
            if rel_yaml in seen_yaml:
                raise HistoricalAllowlistError(
                    f"Duplicate path in yaml_configs[]: {rel_yaml!r}"
                )
            seen_yaml.add(rel_yaml)
            normalized_yaml.append(rel_yaml)
        sorted_yaml = tuple(sorted(normalized_yaml))

        if not isinstance(self.files, Mapping) or not self.files:
            raise HistoricalAllowlistError("files must be a non-empty mapping")
        normalized_files: dict[str, HistoricalFileEntry] = {}
        for raw_key in sorted(self.files):
            rel_key = _validate_relative_path(raw_key, field_name="files key")
            entry = self.files[raw_key]
            if not isinstance(entry, HistoricalFileEntry) or entry.relative_path != rel_key:
                raise HistoricalAllowlistError(
                    f"files[{raw_key!r}] must be a HistoricalFileEntry with matching relative_path"
                )
            if rel_key in normalized_files:
                raise HistoricalAllowlistError(f"Duplicate path in files: {rel_key!r}")
            normalized_files[rel_key] = entry

        if isinstance(self.amendments, (str, bytes)) or not isinstance(
            self.amendments, (tuple, list)
        ):
            raise HistoricalAllowlistError("amendments must be a sequence")
        seen_ids: set[str] = set()
        seen_amendment_paths: set[str] = set()
        validated_amendments: list[HistoricalAmendment] = []
        for item in self.amendments:
            if not isinstance(item, HistoricalAmendment):
                raise HistoricalAllowlistError(
                    "amendments[] entries must be HistoricalAmendment instances"
                )
            if item.amendment_id in seen_ids:
                raise HistoricalAllowlistError(
                    f"Duplicate amendment_id in amendments[]: {item.amendment_id!r}"
                )
            if item.relative_path in seen_amendment_paths:
                raise HistoricalAllowlistError(
                    f"Duplicate path in amendments[]: {item.relative_path!r}"
                )
            seen_ids.add(item.amendment_id)
            seen_amendment_paths.add(item.relative_path)
            validated_amendments.append(item)

        files_yaml_overlap = set(normalized_files) & seen_yaml
        if files_yaml_overlap:
            raise HistoricalAllowlistError(
                f"Duplicate paths across files and yaml_configs: {sorted(files_yaml_overlap)}"
            )
        files_amendment_overlap = set(normalized_files) & seen_amendment_paths
        if files_amendment_overlap:
            raise HistoricalAllowlistError(
                f"Duplicate paths across files and amendments: {sorted(files_amendment_overlap)}"
            )
        yaml_amendment_overlap = seen_yaml & seen_amendment_paths
        if yaml_amendment_overlap:
            raise HistoricalAllowlistError(
                f"Duplicate paths across yaml_configs and amendments: {sorted(yaml_amendment_overlap)}"
            )

        if not isinstance(self.baseline_counts, Mapping):
            raise HistoricalAllowlistError("baseline_counts must be a mapping")
        if set(self.baseline_counts) != set(BASELINE_COUNT_KEYS):
            missing_keys = sorted(set(BASELINE_COUNT_KEYS) - set(self.baseline_counts))
            extra_keys = sorted(set(self.baseline_counts) - set(BASELINE_COUNT_KEYS))
            raise HistoricalAllowlistError(
                f"baseline_counts keys mismatch: missing={missing_keys}, unexpected={extra_keys}"
            )
        validated_counts = {
            key: _validate_non_negative_int(
                self.baseline_counts[key], field_name=f"baseline_counts[{key!r}]"
            )
            for key in BASELINE_COUNT_KEYS
        }
        expected_counts = _compute_baseline_counts(normalized_files, sorted_yaml)
        if validated_counts != expected_counts:
            raise HistoricalAllowlistError(
                f"baseline_counts {validated_counts} disagrees with manifest entries {expected_counts}"
            )

        object.__setattr__(self, "baseline_counts", MappingProxyType(validated_counts))
        object.__setattr__(self, "yaml_configs", sorted_yaml)
        object.__setattr__(self, "amendments", tuple(validated_amendments))
        object.__setattr__(self, "files", MappingProxyType(normalized_files))

    @property
    def amendments_by_path(self) -> Mapping[str, HistoricalAmendment]:
        """Return a read-only mapping from amended relative path to amendment record."""
        return MappingProxyType({item.relative_path: item for item in self.amendments})

    def lookup_digested(
        self,
        relative_path: str,
    ) -> HistoricalFileEntry | HistoricalAmendment | None:
        """Look up a digested file in frozen baseline ``files`` or audited ``amendments``."""
        normalized = _validate_relative_path(relative_path, field_name="relative_path")
        entry = self.files.get(normalized)
        if entry is not None:
            return entry
        for amendment in self.amendments:
            if amendment.relative_path == normalized:
                return amendment
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "excluded_self": self.excluded_self,
            "baseline_counts": dict(self.baseline_counts),
            "yaml_configs": list(self.yaml_configs),
            "amendments": [item.to_dict() for item in self.amendments],
            "files": {
                relpath: self.files[relpath].to_dict()
                for relpath in sorted(self.files)
            },
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> HistoricalAllowlist:
        if not isinstance(payload, Mapping):
            raise HistoricalAllowlistError("Historical allowlist payload must be a mapping")
        required_keys = (
            "schema_version",
            "excluded_self",
            "baseline_counts",
            "yaml_configs",
            "amendments",
            "files",
        )
        unexpected = set(payload) - set(required_keys)
        if unexpected:
            raise HistoricalAllowlistError(
                f"Unexpected top-level keys in historical allowlist: {sorted(unexpected)}"
            )
        for req_key in required_keys:
            if req_key not in payload:
                raise HistoricalAllowlistError(
                    f"Historical allowlist missing required top-level key {req_key!r}"
                )

        raw_yaml = payload["yaml_configs"]
        if isinstance(raw_yaml, (str, bytes)) or not isinstance(raw_yaml, list):
            raise HistoricalAllowlistError("yaml_configs must be a JSON list")

        raw_amendments = payload["amendments"]
        if isinstance(raw_amendments, (str, bytes)) or not isinstance(raw_amendments, list):
            raise HistoricalAllowlistError("amendments must be a JSON list")

        raw_files = payload["files"]
        if not isinstance(raw_files, Mapping) or not raw_files:
            raise HistoricalAllowlistError("files must be a non-empty JSON object")

        files = {
            str(relpath): HistoricalFileEntry.from_dict(str(relpath), entry_payload)
            for relpath, entry_payload in raw_files.items()
        }
        amendments = tuple(HistoricalAmendment.from_dict(item) for item in raw_amendments)
        return cls(
            schema_version=payload["schema_version"],
            excluded_self=payload["excluded_self"],
            baseline_counts=payload["baseline_counts"],
            yaml_configs=tuple(raw_yaml),
            amendments=amendments,
            files=files,
        )


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise HistoricalAllowlistError(
                f"Duplicate JSON key {key!r} in {HISTORICAL_ALLOWLIST_FILENAME}"
            )
        result[key] = value
    return result


def _reject_non_finite_json(token: str) -> Any:
    raise HistoricalAllowlistError(
        f"Non-finite JSON constant {token!r} forbidden in {HISTORICAL_ALLOWLIST_FILENAME}"
    )


@lru_cache(maxsize=1)
def _parse_historical_allowlist_text(raw_text: str) -> HistoricalAllowlist:
    """Parse and validate allowlist JSON text into an immutable ``HistoricalAllowlist``."""
    payload = json.loads(
        raw_text,
        object_pairs_hook=_reject_duplicate_json_keys,
        parse_constant=_reject_non_finite_json,
    )
    return HistoricalAllowlist.from_dict(payload)


def load_historical_allowlist(path: str | os.PathLike[str]) -> HistoricalAllowlist:
    """Load and strictly validate ``historical_allowlist.json``."""
    allowlist_path = Path(path)
    if allowlist_path.is_symlink():
        raise HistoricalAllowlistError(
            f"Symlink forbidden for historical allowlist: {allowlist_path}"
        )
    if not allowlist_path.is_file():
        raise HistoricalAllowlistError(
            f"Missing historical allowlist file: {allowlist_path}"
        )
    try:
        raw_text = allowlist_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise HistoricalAllowlistError(
            f"Unable to read historical allowlist {allowlist_path}: {exc}"
        ) from exc
    try:
        return _parse_historical_allowlist_text(raw_text)
    except json.JSONDecodeError as exc:
        raise HistoricalAllowlistError(
            f"Malformed JSON in historical allowlist {allowlist_path}: {exc}"
        ) from exc


def verify_historical_file(
    relative_path: str | os.PathLike[str],
    file_path: str | os.PathLike[str],
    allowlist: HistoricalAllowlist,
) -> HistoricalFileEntry | HistoricalAmendment:
    """Verify one Route 2 file against frozen baseline ``files`` or audited ``amendments``."""
    if not isinstance(allowlist, HistoricalAllowlist):
        raise HistoricalAllowlistError(
            "allowlist must be a validated HistoricalAllowlist instance"
        )
    rel = _validate_relative_path(
        os.fspath(relative_path), field_name="relative_path"
    )
    if rel in allowlist.yaml_configs:
        raise HistoricalAllowlistError(
            f"{rel!r} is a yaml_config template, not a SHA-256 digested historical table"
        )
    expected = allowlist.lookup_digested(rel)
    if expected is None:
        raise HistoricalAllowlistError(
            f"Unlisted or relocated historical file {rel!r} is not admitted by "
            f"{allowlist.excluded_self} or any audited amendment"
        )
    target = Path(file_path)
    if target.is_symlink():
        raise HistoricalAllowlistError(
            f"Symlink file forbidden for historical asset {rel!r}: {target}"
        )
    if not target.is_file():
        raise HistoricalAllowlistError(
            f"Missing historical asset {rel!r} at {target}"
        )
    actual_size = target.stat().st_size
    if actual_size != expected.size_bytes:
        raise HistoricalAllowlistError(
            f"Byte-size mismatch for historical asset {rel!r}: "
            f"actual={actual_size} != expected={expected.size_bytes}"
        )
    actual_sha = file_sha256(target)
    if actual_sha != expected.sha256:
        raise HistoricalAllowlistError(
            f"SHA-256 mismatch for historical asset {rel!r}: "
            f"actual={actual_sha} != expected={expected.sha256}"
        )
    return expected


def _scan_inventory_disk_files(
    root: Path,
    *,
    expected_all: set[str],
    excluded_self: str,
    ignore_relpath: Callable[[str], bool] | None,
) -> dict[str, Path]:
    if root.is_symlink():
        raise HistoricalAllowlistError(
            f"Symlink root forbidden for historical inventory: {root}"
        )
    if not root.is_dir():
        raise HistoricalAllowlistError(
            f"Historical inventory root is not a directory: {root}"
        )

    disk_files: dict[str, Path] = {}
    stack: list[Path] = [root]
    while stack:
        current = stack.pop()
        for child in sorted(current.iterdir(), key=lambda item: item.name):
            rel = child.relative_to(root).as_posix()
            if child.is_symlink():
                if rel not in expected_all and ignore_relpath is not None and ignore_relpath(rel):
                    continue
                raise HistoricalAllowlistError(
                    f"Symlink entry forbidden inside historical inventory: {rel!r}"
                )
            if child.is_dir():
                stack.append(child)
                continue
            if not child.is_file():
                raise HistoricalAllowlistError(
                    f"Unsupported non-regular file inside historical inventory: {rel!r}"
                )
            if rel == excluded_self:
                continue
            if rel not in expected_all and ignore_relpath is not None and ignore_relpath(rel):
                continue
            disk_files[rel] = child
    return disk_files


def verify_historical_inventory(
    vllm_data_root: str | os.PathLike[str],
    allowlist: HistoricalAllowlist | str | os.PathLike[str] | None = None,
    *,
    ignore_relpath: Callable[[str], bool] | None = None,
) -> HistoricalAllowlist:
    """Verify 100% of a ``data/profiling/vllm/`` directory against ``allowlist``."""
    root = Path(vllm_data_root)
    if allowlist is None:
        parsed_allowlist = load_historical_allowlist(root / HISTORICAL_ALLOWLIST_FILENAME)
    elif isinstance(allowlist, HistoricalAllowlist):
        parsed_allowlist = allowlist
    else:
        parsed_allowlist = load_historical_allowlist(allowlist)

    expected_digested: set[str] = set(parsed_allowlist.files) | set(
        parsed_allowlist.amendments_by_path
    )
    expected_yaml = set(parsed_allowlist.yaml_configs)
    expected_all = expected_digested | expected_yaml

    disk_files = _scan_inventory_disk_files(
        root,
        expected_all=expected_all,
        excluded_self=parsed_allowlist.excluded_self,
        ignore_relpath=ignore_relpath,
    )

    missing = sorted(expected_all - set(disk_files))
    if missing:
        raise HistoricalAllowlistError(
            f"Missing historical inventory files ({len(missing)}): {missing[:10]}"
        )
    extra = sorted(set(disk_files) - expected_all)
    if extra:
        raise HistoricalAllowlistError(
            f"Unlisted historical inventory files ({len(extra)}): {extra[:10]}"
        )

    for rel_yaml in parsed_allowlist.yaml_configs:
        yaml_path = disk_files[rel_yaml]
        if yaml_path.is_symlink() or not yaml_path.is_file():
            raise HistoricalAllowlistError(
                f"Invalid yaml_config entry on disk: {rel_yaml!r}"
            )

    for relpath in sorted(expected_digested):
        verify_historical_file(relpath, disk_files[relpath], parsed_allowlist)

    actual_counts = _compute_baseline_counts(
        parsed_allowlist.files, parsed_allowlist.yaml_configs
    )
    if dict(parsed_allowlist.baseline_counts) != actual_counts:
        raise HistoricalAllowlistError(
            f"baseline_counts {dict(parsed_allowlist.baseline_counts)} disagrees with {actual_counts}"
        )

    return parsed_allowlist


def build_historical_allowlist(
    vllm_data_root: str | os.PathLike[str],
    *,
    amendments: Iterable[HistoricalAmendment] = (),
) -> HistoricalAllowlist:
    """Deterministically build a ``HistoricalAllowlist`` from a clean directory tree."""
    root = Path(vllm_data_root)
    amendment_tuple = tuple(amendments)
    amendment_paths = {item.relative_path for item in amendment_tuple}
    disk_files = _scan_inventory_disk_files(
        root,
        expected_all=set(),
        excluded_self=HISTORICAL_ALLOWLIST_FILENAME,
        ignore_relpath=None,
    )

    yaml_configs: list[str] = []
    files: dict[str, HistoricalFileEntry] = {}
    for relpath in sorted(disk_files):
        if relpath in amendment_paths:
            continue
        kind = classify_historical_file(relpath)
        disk_path = disk_files[relpath]
        if kind == YAML_CONFIG_KIND:
            yaml_configs.append(relpath)
        else:
            files[relpath] = HistoricalFileEntry(
                relative_path=relpath,
                sha256=file_sha256(disk_path),
                size_bytes=disk_path.stat().st_size,
                kind=kind,
            )

    baseline_counts = _compute_baseline_counts(files, yaml_configs)
    return HistoricalAllowlist(
        schema_version=ALLOWLIST_SCHEMA_VERSION,
        excluded_self=HISTORICAL_ALLOWLIST_FILENAME,
        baseline_counts=baseline_counts,
        yaml_configs=tuple(yaml_configs),
        amendments=amendment_tuple,
        files=files,
    )


def write_historical_allowlist(
    path: str | os.PathLike[str],
    allowlist: HistoricalAllowlist,
) -> Path:
    """Atomically write ``allowlist`` as deterministic formatted JSON."""
    if not isinstance(allowlist, HistoricalAllowlist):
        raise HistoricalAllowlistError(
            "allowlist must be a HistoricalAllowlist instance"
        )
    return atomic_write_json(path, allowlist.to_dict())


__all__ = [
    "ALLOWLIST_SCHEMA_VERSION",
    "BASELINE_COUNT_KEYS",
    "HISTORICAL_ALLOWLIST_FILENAME",
    "HISTORICAL_FILE_KINDS",
    "HistoricalAllowlist",
    "HistoricalAllowlistError",
    "HistoricalAmendment",
    "HistoricalFileEntry",
    "YAML_CONFIG_KIND",
    "build_historical_allowlist",
    "classify_historical_file",
    "load_historical_allowlist",
    "verify_historical_file",
    "verify_historical_inventory",
    "write_historical_allowlist",
]
