"""Artifact comparison for the refactor fidelity matrix.

The gate is exact equality.  A behavior-preserving refactor has no reason to
change a simulated number, so this module does not implement tolerances.  Two
things are normalized before comparison: run-specific absolute paths, which
differ between the two checkouts by construction and are not simulator output,
and the wall-clock record fields named below.

Observed on ``1f694f7``: ``system_metrics.json``, ``request_metrics.csv``,
``op_precision_metadata.csv`` and ``frontier_stage_batch_ledger.jsonl`` carry no
timestamps, wall-clock durations, hostnames or paths, and ``config.json``
carries exactly one absolute path (the metrics output directory).  The vLLM
version reference cases add ``op_traces.jsonl``, which opens with a header
record holding the moment the run started.  Both tables below are therefore
small on purpose; anything they fail to cover shows up as a difference rather
than being silently accepted.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from tests.e2e.refactor_fidelity import step5_precision
from tests.e2e.refactor_fidelity.config_schema_maps import ConfigSchemaMap, SchemaMapMismatch


MAX_REPORTED_DIFFERENCES_PER_ARTIFACT = 5
MAX_REPORTED_CACHE_FINDINGS_PER_KIND = 20
CONFIG_ARTIFACT = "config.json"

#: Record fields that hold the wall clock of the run instead of simulator
#: output, per JSONL artifact.  They are removed from both sides before the
#: records are compared.
VOLATILE_RECORD_FIELDS: dict[str, tuple[tuple[str, ...], ...]] = {
    "op_traces.jsonl": (("meta", "timestamp"),),
}


@dataclass(frozen=True)
class PathSubstitution:
    """One literal replaced by a stable token before comparison."""

    literal: str
    token: str


@dataclass(frozen=True)
class ArtifactDifference:
    artifact: str
    kind: str
    detail: str

    def as_record(self) -> dict:
        return {"artifact": self.artifact, "kind": self.kind, "detail": self.detail}


def substitutions_for(repo_root: Path, output_root: Path, label: str) -> list[PathSubstitution]:
    """Build the substitution list for one side of the comparison.

    Longer literals come first so that a nested path is replaced before its
    parent directory.
    """

    pairs = [
        (str(Path(output_root).resolve() / label), "<FIDELITY_LABEL_ROOT>"),
        (str(Path(output_root).resolve()), "<FIDELITY_OUTPUT_ROOT>"),
        (str(Path(repo_root).resolve()), "<REPO_ROOT>"),
    ]
    pairs.sort(key=lambda pair: len(pair[0]), reverse=True)
    return [PathSubstitution(literal, token) for literal, token in pairs]


def apply_substitutions(text: str, substitutions: Sequence[PathSubstitution]) -> str:
    for substitution in substitutions:
        text = text.replace(substitution.literal, substitution.token)
    return text


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def list_artifacts(directory: Path) -> list[str]:
    """Return the sorted relative paths of every file under ``directory``."""

    if not directory.is_dir():
        return []
    return sorted(
        str(path.relative_to(directory))
        for path in directory.rglob("*")
        if path.is_file()
    )


def _read_text(path: Path, substitutions: Sequence[PathSubstitution]) -> str:
    return apply_substitutions(path.read_text(encoding="utf-8"), substitutions)


def _json_leaf_differences(
    baseline: Any, candidate: Any, path: str = ""
) -> list[str]:
    """Return human-readable descriptions of the first differing leaves."""

    differences: list[str] = []
    if type(baseline) is not type(candidate) and not (
        isinstance(baseline, (int, float)) and isinstance(candidate, (int, float))
    ):
        return [f"{path or '/'}: type {type(baseline).__name__} != {type(candidate).__name__}"]

    if isinstance(baseline, dict):
        baseline_keys = set(baseline)
        candidate_keys = set(candidate)
        for key in sorted(baseline_keys - candidate_keys):
            differences.append(f"{path}/{key}: missing in candidate")
        for key in sorted(candidate_keys - baseline_keys):
            differences.append(f"{path}/{key}: missing in baseline")
        for key in sorted(baseline_keys & candidate_keys):
            if len(differences) >= MAX_REPORTED_DIFFERENCES_PER_ARTIFACT:
                break
            differences.extend(
                _json_leaf_differences(baseline[key], candidate[key], f"{path}/{key}")
            )
        return differences[:MAX_REPORTED_DIFFERENCES_PER_ARTIFACT]

    if isinstance(baseline, list):
        if len(baseline) != len(candidate):
            return [f"{path or '/'}: list length {len(baseline)} != {len(candidate)}"]
        for index, (left, right) in enumerate(zip(baseline, candidate)):
            if len(differences) >= MAX_REPORTED_DIFFERENCES_PER_ARTIFACT:
                break
            differences.extend(_json_leaf_differences(left, right, f"{path}[{index}]"))
        return differences[:MAX_REPORTED_DIFFERENCES_PER_ARTIFACT]

    if baseline != candidate:
        return [f"{path or '/'}: {baseline!r} != {candidate!r}"]
    return []


def _compare_json(
    name: str,
    baseline: Path,
    candidate: Path,
    substitutions_pair: tuple[Sequence[PathSubstitution], Sequence[PathSubstitution]],
    migrate_baseline: Callable[[Any], Any] | None = None,
    *, step5_metrics: bool = False,
) -> list[ArtifactDifference]:
    baseline_subs, candidate_subs = substitutions_pair
    baseline_value = json.loads(_read_text(baseline, baseline_subs))
    if migrate_baseline is not None:
        baseline_value = migrate_baseline(baseline_value)
    candidate_value = json.loads(_read_text(candidate, candidate_subs))
    if step5_metrics:
        step5_precision.update_baseline_metrics(baseline_value)
        # Ordinary JSON comparison accepts numerically equal values (including True).
        quant = candidate_value.get("quantization_config") if isinstance(candidate_value, dict) else None
        if not isinstance(quant, dict) or type(quant.get("custom_operation_count")) is not int:
            raise step5_precision.PrecisionMismatch("expected integer candidate custom_operation_count")
    differences = _json_leaf_differences(baseline_value, candidate_value)
    return [ArtifactDifference(name, "content", detail) for detail in differences]


def _drop_record_field(record: Any, path: Sequence[str]) -> bool:
    """Remove the key ``path`` names from one record, reporting whether it was there."""

    node = record
    for key in path[:-1]:
        if not isinstance(node, dict):
            return False
        node = node.get(key)
    if not isinstance(node, dict) or path[-1] not in node:
        return False
    del node[path[-1]]
    return True


def _compare_jsonl(
    name: str,
    baseline: Path,
    candidate: Path,
    substitutions_pair: tuple[Sequence[PathSubstitution], Sequence[PathSubstitution]],
    added_record_keys: Sequence[Sequence[str]] = (),
) -> list[ArtifactDifference]:
    baseline_subs, candidate_subs = substitutions_pair
    baseline_lines = _read_text(baseline, baseline_subs).splitlines()
    candidate_lines = _read_text(candidate, candidate_subs).splitlines()
    if len(baseline_lines) != len(candidate_lines):
        return [ArtifactDifference(
            name, "content",
            f"record count {len(baseline_lines)} != {len(candidate_lines)}",
        )]

    volatile_fields = VOLATILE_RECORD_FIELDS.get(name, ())
    differences: list[ArtifactDifference] = []
    for index, (left, right) in enumerate(zip(baseline_lines, candidate_lines)):
        # Two equal records stay equal under both removals below, so an equal
        # line can be skipped without parsing it.
        if left == right:
            continue
        baseline_record = json.loads(left)
        candidate_record = json.loads(right)
        for path in volatile_fields:
            _drop_record_field(baseline_record, path)
            _drop_record_field(candidate_record, path)
        for path in added_record_keys:
            if _drop_record_field(baseline_record, path):
                raise SchemaMapMismatch(
                    f"{name}: record {index} of the reference already has "
                    f"the added key {'/'.join(path)}"
                )
            _drop_record_field(candidate_record, path)
        leaf_differences = _json_leaf_differences(baseline_record, candidate_record)
        for detail in leaf_differences:
            differences.append(ArtifactDifference(name, "content", f"record {index}: {detail}"))
        if len(differences) >= MAX_REPORTED_DIFFERENCES_PER_ARTIFACT:
            break
    return differences[:MAX_REPORTED_DIFFERENCES_PER_ARTIFACT]


def _without_added_columns(
    name: str, baseline_rows: list[list[str]], candidate_rows: list[list[str]], columns: Sequence[str]
) -> list[list[str]]:
    """Return the candidate rows without the columns the new schema adds."""

    candidate_header = candidate_rows[0] if candidate_rows else []
    baseline_header = baseline_rows[0] if baseline_rows else []
    for column in columns:
        if column not in candidate_header:
            raise SchemaMapMismatch(f"{name}: the candidate has no {column} column")
        if column in baseline_header:
            raise SchemaMapMismatch(f"{name}: the reference already has a {column} column")
    dropped = {candidate_header.index(column) for column in columns}
    return [
        [cell for index, cell in enumerate(row) if index not in dropped]
        for row in candidate_rows
    ]


def _compare_csv(
    name: str,
    baseline: Path,
    candidate: Path,
    substitutions_pair: tuple[Sequence[PathSubstitution], Sequence[PathSubstitution]],
    added_columns: Sequence[str] = (),
    *, step5_metadata: bool = False,
) -> list[ArtifactDifference]:
    baseline_subs, candidate_subs = substitutions_pair
    baseline_rows = list(csv.reader(io.StringIO(_read_text(baseline, baseline_subs))))
    candidate_rows = list(csv.reader(io.StringIO(_read_text(candidate, candidate_subs))))
    if step5_metadata:
        step5_precision.update_baseline_rows(baseline_rows)
    if added_columns:
        candidate_rows = _without_added_columns(name, baseline_rows, candidate_rows, added_columns)
    if len(baseline_rows) != len(candidate_rows):
        return [ArtifactDifference(
            name, "content",
            f"row count {len(baseline_rows)} != {len(candidate_rows)}",
        )]

    differences: list[ArtifactDifference] = []
    header = baseline_rows[0] if baseline_rows else []
    for row_index, (left_row, right_row) in enumerate(zip(baseline_rows, candidate_rows)):
        if left_row == right_row:
            continue
        if len(left_row) != len(right_row):
            differences.append(ArtifactDifference(
                name, "content",
                f"row {row_index}: column count {len(left_row)} != {len(right_row)}",
            ))
        else:
            for column_index, (left, right) in enumerate(zip(left_row, right_row)):
                if left == right:
                    continue
                column = (
                    header[column_index]
                    if row_index > 0 and column_index < len(header)
                    else f"column {column_index}"
                )
                differences.append(ArtifactDifference(
                    name, "content",
                    f"row {row_index} [{column}]: {left!r} != {right!r}",
                ))
                if len(differences) >= MAX_REPORTED_DIFFERENCES_PER_ARTIFACT:
                    break
        if len(differences) >= MAX_REPORTED_DIFFERENCES_PER_ARTIFACT:
            break
    return differences[:MAX_REPORTED_DIFFERENCES_PER_ARTIFACT]


def _compare_bytes(name: str, baseline: Path, candidate: Path) -> list[ArtifactDifference]:
    if baseline.read_bytes() == candidate.read_bytes():
        return []
    return [ArtifactDifference(
        name, "content",
        f"binary contents differ (sha256 {file_digest(baseline)[:16]} != {file_digest(candidate)[:16]})",
    )]


def compare_artifact_directories(
    baseline_dir: Path,
    candidate_dir: Path,
    baseline_substitutions: Sequence[PathSubstitution],
    candidate_substitutions: Sequence[PathSubstitution],
    ignored_artifacts: Iterable[str] = (),
    config_schema_map: ConfigSchemaMap | None = None,
    command_args: Iterable[str] = (),
    *, apply_step5_precision: bool = False,
) -> list[ArtifactDifference]:
    """Compare every artifact under the two directories.

    A file present on one side only is a difference; so is any content
    difference that survives path substitution.  With ``config_schema_map``,
    the baseline ``config.json`` is first migrated into the candidate's config
    schema, the columns the map declares added are dropped from the candidate's
    CSV rows, and the record keys it declares added are dropped from the
    candidate's JSONL records; a baseline that does not have the mapped schema
    is a difference.

    An absent directory is reported rather than treated as an empty one.
    ``list_artifacts`` returns an empty list for a path that does not exist, so
    without this check two deleted artifact directories would produce two equal
    empty inventories and the case would be recorded as identical.  A
    comparison with nothing to compare is missing evidence, not agreement.
    """

    differences: list[ArtifactDifference] = []
    for side, directory in (("baseline", baseline_dir), ("candidate", candidate_dir)):
        if not directory.is_dir():
            differences.append(ArtifactDifference(
                directory.name,
                "missing_directory",
                f"the {side} artifact directory does not exist: {directory}",
            ))
    if differences:
        return differences

    ignored = set(ignored_artifacts)
    baseline_names = [name for name in list_artifacts(baseline_dir) if name not in ignored]
    candidate_names = [name for name in list_artifacts(candidate_dir) if name not in ignored]

    for name in sorted(set(baseline_names) - set(candidate_names)):
        differences.append(ArtifactDifference(name, "missing_in_candidate", "produced only by the baseline"))
    for name in sorted(set(candidate_names) - set(baseline_names)):
        differences.append(ArtifactDifference(name, "missing_in_baseline", "produced only by the candidate"))

    if apply_step5_precision:
        for name in sorted({"op_precision_metadata.csv", "system_metrics.json"} - set(baseline_names) - set(candidate_names)):
            differences.append(ArtifactDifference(name, "missing", "I-01 requires this artifact on both sides"))

    added_columns: dict[str, tuple[str, ...]] = {}
    if config_schema_map is not None and config_schema_map.added_columns:
        candidate_config = json.loads((candidate_dir / CONFIG_ARTIFACT).read_text(encoding="utf-8"))
        added_columns = config_schema_map.added_columns_for(candidate_config)
    added_record_keys = (
        config_schema_map.added_record_keys_by_artifact()
        if config_schema_map is not None
        else {}
    )

    substitutions_pair = (baseline_substitutions, candidate_substitutions)
    for name in sorted(set(baseline_names) & set(candidate_names)):
        baseline_path = baseline_dir / name
        candidate_path = candidate_dir / name
        suffix = Path(name).suffix.lower()
        try:
            if suffix == ".json":
                migrate_baseline = (
                    (lambda config: config_schema_map.migrate(config, command_args=command_args))
                    if config_schema_map is not None and name == CONFIG_ARTIFACT
                    else None
                )
                differences.extend(_compare_json(
                    name, baseline_path, candidate_path, substitutions_pair, migrate_baseline,
                    step5_metrics=apply_step5_precision and name == "system_metrics.json",
                ))
            elif suffix == ".jsonl":
                differences.extend(_compare_jsonl(
                    name, baseline_path, candidate_path, substitutions_pair,
                    added_record_keys.get(name, ()),
                ))
            elif suffix == ".csv":
                differences.extend(_compare_csv(
                    name, baseline_path, candidate_path, substitutions_pair,
                    added_columns.get(name, ()),
                    step5_metadata=apply_step5_precision and name == "op_precision_metadata.csv",
                ))
            else:
                differences.extend(_compare_bytes(name, baseline_path, candidate_path))
        except (UnicodeDecodeError, json.JSONDecodeError, csv.Error) as error:
            differences.append(ArtifactDifference(
                name, "unreadable", f"{type(error).__name__}: {error}",
            ))
        except step5_precision.PrecisionMismatch as error:
            differences.append(ArtifactDifference(name, "step5_precision", str(error)))
        except SchemaMapMismatch as error:
            differences.append(ArtifactDifference(name, "schema_map", str(error)))
    return differences


CACHE_NAME_PATTERN = re.compile(
    r"^(?P<stem>.*?)_?(?P<digest>[0-9a-f]{8,})(?P<suffix>[^/]*)$"
)


@dataclass(frozen=True)
class CacheNameFinding:
    """One classified difference between two sides' predictor cache files."""

    kind: str
    stem: str
    detail: str

    def as_record(self) -> dict:
        return {"kind": self.kind, "stem": self.stem, "detail": self.detail}


def split_cache_name(name: str) -> tuple[str, str, str]:
    """Split a cache file name into (stem, digest, suffix).

    Model artifacts are named ``{model_name}_{hash}{suffix}`` and lock files
    ``{hash}_{kind}_lock.file``, so a name without a stem is a lock file.
    """

    match = CACHE_NAME_PATTERN.match(name)
    if not match:
        return name, "", ""
    return match.group("stem"), match.group("digest"), match.group("suffix")


def classify_cache_differences(
    baseline_names: Sequence[str], candidate_names: Sequence[str]
) -> list[CacheNameFinding]:
    """Explain why two sides' predictor cache file names differ.

    The distinction that matters is between a *re-keyed* artifact, where the
    same model name appears on both sides under a different hash, and an
    artifact that exists on one side only.  The first means a training
    identity or cache key changed, which a refactor must not do; the second
    means a model started or stopped being trained.
    """

    only_baseline = sorted(set(baseline_names) - set(candidate_names))
    only_candidate = sorted(set(candidate_names) - set(baseline_names))
    if not only_baseline and not only_candidate:
        return []

    def by_stem(names: Sequence[str]) -> dict[str, list[str]]:
        grouped: dict[str, list[str]] = {}
        for name in names:
            stem, digest, suffix = split_cache_name(name)
            key = f"{stem}{suffix}" if stem else f"<lock>{suffix}"
            grouped.setdefault(key, []).append(digest)
        return grouped

    baseline_by_stem = by_stem(only_baseline)
    candidate_by_stem = by_stem(only_candidate)

    findings: list[CacheNameFinding] = []
    for stem in sorted(set(baseline_by_stem) & set(candidate_by_stem)):
        findings.append(CacheNameFinding(
            "rekeyed", stem,
            f"baseline {', '.join(sorted(baseline_by_stem[stem]))} -> "
            f"candidate {', '.join(sorted(candidate_by_stem[stem]))}",
        ))
    for stem in sorted(set(baseline_by_stem) - set(candidate_by_stem)):
        findings.append(CacheNameFinding(
            "only_in_baseline", stem,
            f"hashes {', '.join(sorted(baseline_by_stem[stem]))}",
        ))
    for stem in sorted(set(candidate_by_stem) - set(baseline_by_stem)):
        findings.append(CacheNameFinding(
            "only_in_candidate", stem,
            f"hashes {', '.join(sorted(candidate_by_stem[stem]))}",
        ))
    return findings
