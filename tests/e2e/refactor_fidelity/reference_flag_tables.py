#!/usr/bin/env python3
"""Generate and validate flag classification tables for vLLM reference cases.

For each selected fixture case, this script parses the merged-tree command
through ``SimulationConfig.create_from_cli_args()`` and writes two tables:

1. ``merged_command_flags``: one row per flag of the merged-tree command
   (``case_id``, ``flag``, ``value``, ``class``, ``resolved_value``).
   Classes follow ``frontier/config/vllm_versions.py`` and ``design.md`` 2.1:
   - ``--vllm_version``
   - ``class 2``: settings in ``VLLM_VERSIONS[version].settings``; each flag's
     ``resolved_value`` is determined by parsing the command without that flag
     via ``SimulationConfig.create_from_cli_args()``.
   - ``class 3``: every other ``SimulationConfig`` CLI flag.
2. ``dropped_branch_flags``: one row per ``branch_args`` flag dropped by the
   merged-tree command, with what the merged tree resolves in its place:
   - a flag of ``VARIANT_REMOVED_KEYS``: the version variant from
     ``global_vars.get_vllm_variant(...)``;
   - a flag of a key that the schema map of the case's source revision
     replaces: the replacing field and its value in the merged config;
   - a class 2 flag that only the branch passes: the setting the version
     table gives the merged config.

The script fails with a clear message on a missing row, a duplicate row, an
unclassified flag, a class 2 flag whose value equals its resolved value, or a
dropped flag whose branch value does not stand for the merged value.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import sys
import tempfile
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, get_args

from frontier.config import global_vars
from frontier.config.config import SimulationConfig
from frontier.config.flat_dataclass import create_flat_dataclass
from frontier.config.utils import is_bool, is_list, is_primitive_type
from frontier.config.vllm_versions import VLLM_VERSIONS
from tests.e2e.refactor_fidelity.config_schema_maps import (
    CONFIG_SCHEMA_MAPS,
    VARIANT_REMOVED_KEYS,
    RemovedKey,
)
from tests.e2e.refactor_fidelity.reference_cases import (
    FIXTURE_NAME,
    FIXTURE_ROOT,
    ReferenceCase,
    available_versions,
    build_cases,
)


REPO_ROOT = Path(__file__).resolve().parents[3]

CLASS_3 = "class 3"
CLASS_2 = "class 2"
CLASS_VLLM_VERSION = "--vllm_version"
VALID_FLAG_CLASSES = frozenset({CLASS_3, CLASS_2, CLASS_VLLM_VERSION})

CLASS2_SETTING_READERS: Mapping[str, Callable[[SimulationConfig], Any]] = {
    "decode_cuda_graph_mode": lambda cfg: cfg.decode_cuda_graph_mode,
    "kv_connector": lambda cfg: cfg.kv_cache_transfer_config.kv_connector,
    "moe_all2all_backend": lambda cfg: cfg.cluster_config.replica_config.moe_all2all_backend,
}

MERGED_TABLE_COLUMNS = ("case_id", "flag", "value", "class", "resolved_value")
DROPPED_TABLE_COLUMNS = (
    "case_id",
    "branch_flag",
    "branch_value",
    "replaced_by_variant",
    "resolved_value",
)


class FlagTableValidationError(ValueError):
    """Raised when flag extraction, classification, or table validation fails."""


@dataclass(frozen=True)
class FlatCliSchema:
    """CLI option map derived directly from ``create_flat_dataclass(SimulationConfig)``."""

    all_fields: frozenset[str]
    option_to_field: Mapping[str, str]
    bool_fields: frozenset[str]
    list_fields: frozenset[str]


@dataclass(frozen=True)
class FlagSpan:
    """One flag occurrence and its slice in the flattened CLI argv."""

    flag: str
    flat_field: str
    start: int
    end: int


@dataclass(frozen=True)
class MergedFlagRow:
    """One row of the merged-tree command flag table."""

    case_id: str
    flag: str
    value: Any
    flag_class: str | None
    resolved_value: Any = None


@dataclass(frozen=True)
class DroppedBranchFlagRow:
    """One row of the dropped ``branch_args`` flag table."""

    case_id: str
    branch_flag: str
    branch_value: str
    variant_component: str
    resolved_value: Any


@dataclass(frozen=True)
class FlagTableReport:
    """Generated and validated flag tables for one fixture version."""

    version: str
    cases: tuple[ReferenceCase, ...]
    merged_rows: tuple[MergedFlagRow, ...]
    dropped_rows: tuple[DroppedBranchFlagRow, ...]

    def row_counts_by_case(self) -> dict[str, dict[str, int]]:
        """Return per-case row counts broken down by table and class."""
        counts: dict[str, dict[str, int]] = {
            case.case_id: {
                "merged_total": 0,
                CLASS_3: 0,
                CLASS_VLLM_VERSION: 0,
                CLASS_2: 0,
                "dropped_branch_total": 0,
            }
            for case in self.cases
        }
        for row in self.merged_rows:
            bucket = counts[row.case_id]
            bucket["merged_total"] += 1
            if row.flag_class in bucket:
                bucket[row.flag_class] += 1
        for row in self.dropped_rows:
            counts[row.case_id]["dropped_branch_total"] += 1
        return counts


def _build_flat_cli_schema() -> FlatCliSchema:
    """Build the option-to-field map from ``SimulationConfig``'s flat dataclass."""
    flat_cls = create_flat_dataclass(SimulationConfig)
    all_fields: set[str] = set()
    option_to_field: dict[str, str] = {}
    bool_fields: set[str] = set()
    list_fields: set[str] = set()

    for field_info in fields(flat_cls):
        name = field_info.name
        all_fields.add(name)
        option_to_field[f"--{name}"] = name
        if is_bool(field_info.type):
            bool_fields.add(name)
            option_to_field[f"--no-{name}"] = name
        elif is_list(field_info.type) and is_primitive_type(get_args(field_info.type)[0]):
            list_fields.add(name)

    return FlatCliSchema(
        all_fields=frozenset(all_fields),
        option_to_field=option_to_field,
        bool_fields=frozenset(bool_fields),
        list_fields=frozenset(list_fields),
    )


def _token_option_key(token: str) -> str:
    if token.startswith("--") and "=" in token:
        return token.split("=", 1)[0]
    return token


def _scan_flag_spans(
    argv: Sequence[str], schema: FlatCliSchema, case_id: str,
) -> list[FlagSpan]:
    """Segment ``argv`` into ordered flag spans using ``SimulationConfig``'s schema."""
    spans: list[FlagSpan] = []
    seen_fields: dict[str, str] = {}
    idx = 0

    while idx < len(argv):
        token = argv[idx]
        option_key = _token_option_key(token)
        flat_field = schema.option_to_field.get(option_key)
        if flat_field is None:
            raise FlagTableValidationError(
                f"{case_id}: unclassified or unrecognized CLI flag token {token!r}"
            )
        if flat_field in seen_fields:
            raise FlagTableValidationError(
                f"{case_id}: duplicate row/flag for {flat_field!r}: "
                f"{seen_fields[flat_field]} and {option_key}"
            )
        seen_fields[flat_field] = option_key

        has_inline_value = token.startswith("--") and "=" in token
        if has_inline_value or flat_field in schema.bool_fields:
            end = idx + 1
        elif flat_field in schema.list_fields:
            end = idx + 1
            while (
                end < len(argv)
                and _token_option_key(argv[end]) not in schema.option_to_field
            ):
                end += 1
            if end == idx + 1:
                raise FlagTableValidationError(
                    f"{case_id}: flag {option_key} requires at least one value"
                )
        else:
            end = idx + 2
            if end > len(argv):
                raise FlagTableValidationError(
                    f"{case_id}: flag {option_key} requires a value"
                )

        spans.append(FlagSpan(flag=option_key, flat_field=flat_field, start=idx, end=end))
        idx = end

    return spans


def _class2_field_to_setting(version: str, schema: FlatCliSchema) -> dict[str, str]:
    """Map class 2 flat fields to their setting name in ``VLLM_VERSIONS[version]``."""
    if version not in VLLM_VERSIONS:
        raise FlagTableValidationError(
            f"unknown vLLM version {version!r}; known: {', '.join(VLLM_VERSIONS)}"
        )
    version_settings = VLLM_VERSIONS[version].settings
    missing_readers = set(version_settings) - set(CLASS2_SETTING_READERS)
    if missing_readers:
        raise FlagTableValidationError(
            f"class 2 setting reader missing for {', '.join(sorted(missing_readers))}"
        )

    mapping: dict[str, str] = {}
    matched_settings: set[str] = set()
    for flat_field in sorted(schema.all_fields):
        for setting_name in version_settings:
            if flat_field == setting_name or flat_field.endswith(f"_{setting_name}"):
                mapping[flat_field] = setting_name
                matched_settings.add(setting_name)
                break

    unmatched = set(version_settings) - matched_settings
    if unmatched:
        raise FlagTableValidationError(
            f"class 2 setting(s) not present in SimulationConfig CLI schema: "
            f"{', '.join(sorted(unmatched))}"
        )
    return mapping


def classify_merged_flag(
    flat_field: str,
    class2_field_to_setting: Mapping[str, str],
    schema: FlatCliSchema,
) -> str | None:
    """Classify one merged-tree flag according to ``VLLM_VERSIONS`` and ``design.md``."""
    if flat_field == "vllm_version":
        return CLASS_VLLM_VERSION
    if flat_field in class2_field_to_setting:
        return CLASS_2
    if flat_field in schema.all_fields:
        return CLASS_3
    return None


def _parse_simulation_config(
    argv: Sequence[str],
    output_dir: Path,
    case_id: str,
    variant_names: Sequence[str] = (),
) -> tuple[SimulationConfig, dict[str, str]]:
    """Run ``SimulationConfig.create_from_cli_args()`` on ``argv`` without repo writes."""
    parse_argv = [
        "frontier.main",
        *argv,
        "--metrics_config_output_dir",
        str(output_dir),
    ]
    old_argv = sys.argv
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    try:
        global_vars.reset_global_vars()
        sys.argv = parse_argv
        with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
            config = SimulationConfig.create_from_cli_args()
        resolved_variants = {
            name: global_vars.get_vllm_variant(name) for name in variant_names
        }
        return config, resolved_variants
    except SystemExit as exc:
        detail = stderr_buf.getvalue().strip() or f"exit code {exc.code}"
        raise FlagTableValidationError(
            f"{case_id}: simulator CLI parser failed: {detail}"
        ) from exc
    except Exception as exc:
        raise FlagTableValidationError(
            f"{case_id}: simulator config resolution failed: {exc}"
        ) from exc
    finally:
        sys.argv = old_argv
        global_vars.reset_global_vars()


def _normalize_template_value(value: Any, repo_root: Path, inputs_dir: Path) -> Any:
    if isinstance(value, str):
        inputs_str = str(inputs_dir)
        repo_str = str(repo_root)
        if inputs_str in value:
            value = value.replace(inputs_str, "{inputs}")
        if repo_str in value:
            value = value.replace(repo_str, "{repo}")
    elif isinstance(value, list):
        return [_normalize_template_value(item, repo_root, inputs_dir) for item in value]
    return value


def _is_removed_key_active(entry: RemovedKey, config: SimulationConfig) -> bool:
    if entry.active_when is None:
        return True
    key_name, expected_val = entry.active_when
    if key_name == "kv_connector":
        return config.kv_cache_transfer_config.kv_connector == expected_val
    raise FlagTableValidationError(
        f"unsupported active_when condition {entry.active_when!r} for {entry.flat_field}"
    )


def _extract_dropped_branch_rows(
    case: ReferenceCase,
    config: SimulationConfig,
    variant_values: Mapping[str, str],
    merged_flags: set[str],
    class2_field_to_setting: Mapping[str, str],
) -> list[DroppedBranchFlagRow]:
    """Extract and resolve the ``branch_args`` flags dropped by the merged command."""
    removed_by_flag = {f"--{entry.flat_field}": entry for entry in VARIANT_REMOVED_KEYS}
    replaced_by_flag = {
        f"--{entry.flat_field}": entry
        for entry in CONFIG_SCHEMA_MAPS[case.source_revision].replaced
    }
    rows: list[DroppedBranchFlagRow] = []
    seen_flags: set[str] = set()
    idx = 0
    branch_args = case.branch_args

    while idx < len(branch_args):
        token = branch_args[idx]
        if "=" in token and token.startswith("--"):
            flag, branch_val = token.split("=", 1)
            idx += 1
        else:
            flag = token
            if idx + 1 >= len(branch_args):
                raise FlagTableValidationError(
                    f"{case.case_id}: branch_args flag {flag!r} requires a value"
                )
            branch_val = branch_args[idx + 1]
            idx += 2

        entry = removed_by_flag.get(flag)
        replaced = replaced_by_flag.get(flag)
        setting = class2_field_to_setting.get(flag[2:])
        if entry is None and replaced is None and setting is None:
            raise FlagTableValidationError(
                f"{case.case_id}: unclassified dropped branch_args flag {flag!r}"
            )
        if flag in seen_flags:
            raise FlagTableValidationError(
                f"{case.case_id}: duplicate branch_args flag {flag!r}"
            )
        seen_flags.add(flag)
        if flag in merged_flags:
            raise FlagTableValidationError(
                f"{case.case_id}: branch_args flag {flag!r} is also in the merged command"
            )

        if entry is not None:
            component = entry.variant or entry.flat_field
            if _is_removed_key_active(entry, config) and entry.variant is not None:
                resolved = variant_values[entry.variant]
            else:
                resolved = entry.inactive_value
        else:
            if replaced is not None:
                component = replaced.new_flat_field
                resolved = getattr(config.__flat_config__, component)
                stands_for_resolved = any(
                    str(old) == branch_val and new == resolved for old, new in replaced.values
                )
            else:
                component = setting
                resolved = CLASS2_SETTING_READERS[setting](config)
                stands_for_resolved = branch_val == str(resolved)
            if not stands_for_resolved:
                raise FlagTableValidationError(
                    f"{case.case_id}: branch_args flag {flag!r} with value {branch_val!r} "
                    f"does not stand for the merged value {resolved!r} of {component}"
                )
        rows.append(
            DroppedBranchFlagRow(
                case_id=case.case_id,
                branch_flag=flag,
                branch_value=branch_val,
                variant_component=component,
                resolved_value=resolved,
            )
        )

    return rows


def _extract_case_rows(
    case: ReferenceCase,
    inputs_dir: Path,
    schema: FlatCliSchema,
    class2_field_to_setting: Mapping[str, str],
    parse_output_dir: Path,
) -> tuple[list[MergedFlagRow], list[DroppedBranchFlagRow]]:
    """Parse one case through ``SimulationConfig`` and build its table rows."""
    merged_argv = case.arguments("merged", REPO_ROOT, inputs_dir)
    variant_names = sorted(
        {
            entry.variant
            for entry in VARIANT_REMOVED_KEYS
            if entry.variant is not None and entry.variant in VLLM_VERSIONS[case.vllm_version].variants
        }
    )
    full_config, resolved_variants = _parse_simulation_config(
        merged_argv, parse_output_dir / case.case_id / "full", case.case_id, variant_names,
    )
    spans = _scan_flag_spans(merged_argv, schema, case.case_id)
    flat_config = full_config.__flat_config__

    merged_rows: list[MergedFlagRow] = []
    for span in spans:
        flag_class = classify_merged_flag(span.flat_field, class2_field_to_setting, schema)
        raw_value = getattr(flat_config, span.flat_field)
        value = _normalize_template_value(raw_value, REPO_ROOT, inputs_dir)
        resolved_value: Any = None

        if flag_class == CLASS_2:
            setting_name = class2_field_to_setting[span.flat_field]
            reader = CLASS2_SETTING_READERS[setting_name]
            without_argv = [*merged_argv[:span.start], *merged_argv[span.end:]]
            without_config, _ = _parse_simulation_config(
                without_argv,
                parse_output_dir / case.case_id / f"without_{span.flat_field}",
                case.case_id,
            )
            resolved_value = reader(without_config)
            effective_value = reader(full_config)
            if effective_value == resolved_value:
                raise FlagTableValidationError(
                    f"{case.case_id}: class 2 flag {span.flag} has value "
                    f"{effective_value!r} equal to its resolved value {resolved_value!r}"
                )

        merged_rows.append(
            MergedFlagRow(
                case_id=case.case_id,
                flag=span.flag,
                value=value,
                flag_class=flag_class,
                resolved_value=resolved_value,
            )
        )

    dropped_rows = _extract_dropped_branch_rows(
        case, full_config, resolved_variants, {span.flag for span in spans}, class2_field_to_setting,
    )
    return merged_rows, dropped_rows


def validate_flag_tables(
    cases: Sequence[ReferenceCase],
    merged_rows: Sequence[MergedFlagRow],
    dropped_rows: Sequence[DroppedBranchFlagRow],
    *,
    schema: FlatCliSchema | None = None,
) -> None:
    """Validate table completeness, uniqueness, classification, and class 2 contract."""
    cli_schema = schema or _build_flat_cli_schema()
    cases_by_id = {case.case_id: case for case in cases}

    merged_by_case: dict[str, dict[str, MergedFlagRow]] = {cid: {} for cid in cases_by_id}
    for row in merged_rows:
        if row.case_id not in cases_by_id:
            raise FlagTableValidationError(f"unexpected case_id {row.case_id!r} in merged table")
        if not row.flag_class or row.flag_class not in VALID_FLAG_CLASSES:
            raise FlagTableValidationError(
                f"{row.case_id}: flag {row.flag!r} has no valid class ({row.flag_class!r})"
            )
        if row.flag_class == CLASS_2 and row.value == row.resolved_value:
            raise FlagTableValidationError(
                f"{row.case_id}: class 2 flag {row.flag} has value "
                f"{row.value!r} equal to its resolved value {row.resolved_value!r}"
            )
        option_key = _token_option_key(row.flag)
        flat_field = cli_schema.option_to_field.get(option_key)
        if flat_field is None:
            raise FlagTableValidationError(
                f"{row.case_id}: unclassified flag {row.flag!r}"
            )
        case_bucket = merged_by_case[row.case_id]
        if flat_field in case_bucket:
            raise FlagTableValidationError(
                f"{row.case_id}: duplicate merged flag row for {row.flag!r} ({flat_field})"
            )
        case_bucket[flat_field] = row

    dropped_by_case: dict[str, dict[str, DroppedBranchFlagRow]] = {cid: {} for cid in cases_by_id}
    for row in dropped_rows:
        if row.case_id not in cases_by_id:
            raise FlagTableValidationError(f"unexpected case_id {row.case_id!r} in dropped table")
        if not row.variant_component:
            raise FlagTableValidationError(
                f"{row.case_id}: dropped branch flag {row.branch_flag!r} has no variant component"
            )
        case_dropped = dropped_by_case[row.case_id]
        if row.branch_flag in case_dropped:
            raise FlagTableValidationError(
                f"{row.case_id}: duplicate dropped branch flag row for {row.branch_flag!r}"
            )
        case_dropped[row.branch_flag] = row

    for case in cases:
        expected_spans = _scan_flag_spans(
            [*case.args, *case.merged_args], cli_schema, case.case_id,
        )
        expected_fields = {span.flat_field: span.flag for span in expected_spans}
        actual_fields = merged_by_case[case.case_id]

        missing_fields = [flag for ff, flag in expected_fields.items() if ff not in actual_fields]
        if missing_fields:
            raise FlagTableValidationError(
                f"{case.case_id}: missing merged flag row(s): {', '.join(missing_fields)}"
            )
        extra_fields = [actual_fields[ff].flag for ff in actual_fields if ff not in expected_fields]
        if extra_fields:
            raise FlagTableValidationError(
                f"{case.case_id}: unexpected merged flag row(s): {', '.join(extra_fields)}"
            )

        expected_branch_flags = _branch_flag_names(case.branch_args)
        actual_branch_flags = set(dropped_by_case[case.case_id])
        missing_branch = [flag for flag in expected_branch_flags if flag not in actual_branch_flags]
        if missing_branch:
            raise FlagTableValidationError(
                f"{case.case_id}: missing dropped branch flag row(s): {', '.join(missing_branch)}"
            )
        extra_branch = sorted(actual_branch_flags - set(expected_branch_flags))
        if extra_branch:
            raise FlagTableValidationError(
                f"{case.case_id}: unexpected dropped branch flag row(s): {', '.join(extra_branch)}"
            )


def _branch_flag_names(branch_args: Sequence[str]) -> list[str]:
    names: list[str] = []
    idx = 0
    while idx < len(branch_args):
        token = branch_args[idx]
        if "=" in token and token.startswith("--"):
            names.append(token.split("=", 1)[0])
            idx += 1
        else:
            names.append(token)
            idx += 2
    return names


def _load_cases(
    version: str | None,
    fixture_path: Path | None,
    case_filter: str | None,
) -> tuple[str, list[ReferenceCase], dict[str, Path]]:
    if fixture_path is None:
        if not version:
            raise FlagTableValidationError("either --version or --fixture is required")
        all_cases = build_cases(version)
        inputs_by_case = {case.case_id: case.fixture_input_dir for case in all_cases}
        resolved_version = version
    else:
        if not fixture_path.is_file():
            raise FileNotFoundError(f"fixture file not found: {fixture_path}")
        document = json.loads(fixture_path.read_text(encoding="utf-8"))
        doc_version = document["vllm_version"]
        if version is not None and version != doc_version:
            raise FlagTableValidationError(
                f"{fixture_path} describes {doc_version!r}, not {version!r}"
            )
        resolved_version = doc_version
        all_cases = []
        inputs_by_case = {}
        seen_ids: set[str] = set()
        for entry in document["cases"]:
            case_id = entry["case_id"]
            if case_id in seen_ids:
                raise FlagTableValidationError(f"{fixture_path} repeats case id {case_id!r}")
            seen_ids.add(case_id)
            case = ReferenceCase(
                case_id=case_id,
                vllm_version=resolved_version,
                source_revision=document["source_revision"],
                source_branch=document["source_branch"],
                runner=entry["runner"],
                purpose=entry["purpose"],
                args=tuple(entry["args"]),
                branch_args=tuple(entry["branch_args"]),
                merged_args=tuple(entry["merged_args"]),
                inputs=tuple(entry["inputs"]),
            )
            input_dir = fixture_path.parent / "inputs" / case.case_id
            for name in case.inputs:
                if not (input_dir / name).is_file():
                    raise FileNotFoundError(
                        f"{case.case_id} declares a missing input: {input_dir / name}"
                    )
            all_cases.append(case)
            inputs_by_case[case.case_id] = input_dir

    selected = [
        case for case in all_cases
        if not case_filter or case_filter in case.case_id
    ]
    if not selected:
        raise FlagTableValidationError("no cases selected")
    return resolved_version, selected, inputs_by_case


def generate_flag_tables(
    *,
    version: str | None = None,
    fixture_path: Path | None = None,
    case_filter: str | None = None,
) -> FlagTableReport:
    """Load fixture cases, parse via ``SimulationConfig``, classify, and validate."""
    resolved_version, cases, inputs_by_case = _load_cases(
        version, fixture_path, case_filter,
    )
    schema = _build_flat_cli_schema()
    class2_field_to_setting = _class2_field_to_setting(resolved_version, schema)

    merged_rows: list[MergedFlagRow] = []
    dropped_rows: list[DroppedBranchFlagRow] = []
    with tempfile.TemporaryDirectory(prefix="frontier_flag_tables_") as tmp_root:
        parse_root = Path(tmp_root)
        for case in cases:
            case_merged, case_dropped = _extract_case_rows(
                case,
                inputs_by_case[case.case_id],
                schema,
                class2_field_to_setting,
                parse_root,
            )
            merged_rows.extend(case_merged)
            dropped_rows.extend(case_dropped)

    validate_flag_tables(cases, merged_rows, dropped_rows, schema=schema)
    return FlagTableReport(
        version=resolved_version,
        cases=tuple(cases),
        merged_rows=tuple(merged_rows),
        dropped_rows=tuple(dropped_rows),
    )


def _format_cell(value: Any, *, present: bool = True) -> str:
    if not present:
        return ""
    if value is None:
        return "None"
    if isinstance(value, (list, dict)):
        return json.dumps(value)
    return str(value)


def _escape_md(text: str) -> str:
    return text.replace("|", "\\|")


def _write_markdown_table(
    path: Path,
    title: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    summary_lines: Sequence[str] = (),
) -> None:
    lines = [f"# {title}", ""]
    if summary_lines:
        lines.extend(summary_lines)
        lines.append("")
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        lines.append("| " + " | ".join(_escape_md(cell) for cell in row) + " |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_flag_tables(report: FlagTableReport, output_dir: Path) -> dict[str, Path]:
    """Write both Markdown and CSV forms of the two flag tables to ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = report.row_counts_by_case()
    summary_lines = [
        f"vLLM version: `{report.version}` | cases: {len(report.cases)} | "
        f"merged rows: {len(report.merged_rows)} | dropped branch rows: {len(report.dropped_rows)}",
        "",
        "| case_id | merged_rows | class 3 | --vllm_version | class 2 | dropped_branch_rows |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        *(
            f"| `{case_id}` | {bucket['merged_total']} | {bucket[CLASS_3]} | "
            f"{bucket[CLASS_VLLM_VERSION]} | {bucket[CLASS_2]} | {bucket['dropped_branch_total']} |"
            for case_id, bucket in counts.items()
        ),
    ]

    merged_table_rows = [
        (
            row.case_id,
            row.flag,
            _format_cell(row.value),
            row.flag_class or "",
            _format_cell(row.resolved_value, present=(row.flag_class == CLASS_2)),
        )
        for row in report.merged_rows
    ]
    dropped_table_rows = [
        (
            row.case_id,
            row.branch_flag,
            row.branch_value,
            row.variant_component,
            _format_cell(row.resolved_value),
        )
        for row in report.dropped_rows
    ]

    merged_md = output_dir / "merged_command_flags.md"
    dropped_md = output_dir / "dropped_branch_flags.md"
    merged_csv = output_dir / "merged_command_flags.csv"
    dropped_csv = output_dir / "dropped_branch_flags.csv"

    _write_markdown_table(
        merged_md,
        f"Merged-tree command flags ({report.version})",
        MERGED_TABLE_COLUMNS,
        merged_table_rows,
        summary_lines=summary_lines,
    )
    _write_markdown_table(
        dropped_md,
        f"Dropped branch_args flags ({report.version})",
        DROPPED_TABLE_COLUMNS,
        dropped_table_rows,
    )

    for csv_path, headers, rows in (
        (merged_csv, MERGED_TABLE_COLUMNS, merged_table_rows),
        (dropped_csv, DROPPED_TABLE_COLUMNS, dropped_table_rows),
    ):
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(headers)
            writer.writerows(rows)

    return {
        "merged_md": merged_md,
        "dropped_md": dropped_md,
        "merged_csv": merged_csv,
        "dropped_csv": dropped_csv,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version",
        default=None,
        choices=list(VLLM_VERSIONS),
        help="vLLM version label of the fixture (required unless --fixture is set)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="directory where merged_command_flags and dropped_branch_flags tables are written",
    )
    parser.add_argument(
        "--fixture",
        type=Path,
        default=None,
        help=f"explicit {FIXTURE_NAME} path (defaults to {FIXTURE_ROOT}/<version>/{FIXTURE_NAME})",
    )
    parser.add_argument(
        "--case-filter",
        default=None,
        help="substring of case_id",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = generate_flag_tables(
            version=args.version,
            fixture_path=args.fixture,
            case_filter=args.case_filter,
        )
    except (FlagTableValidationError, FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.output_dir is not None:
        paths = write_flag_tables(report, args.output_dir)
        print(f"wrote tables to {args.output_dir}: {', '.join(p.name for p in paths.values())}")

    counts = report.row_counts_by_case()
    print(
        f"version={report.version} cases={len(report.cases)} "
        f"merged_rows={len(report.merged_rows)} dropped_rows={len(report.dropped_rows)}"
    )
    for case_id, bucket in counts.items():
        print(
            f"  {case_id}: merged={bucket['merged_total']} "
            f"(class3={bucket[CLASS_3]}, vllm_version={bucket[CLASS_VLLM_VERSION]}, "
            f"class2={bucket[CLASS_2]}), dropped_branch={bucket['dropped_branch_total']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
