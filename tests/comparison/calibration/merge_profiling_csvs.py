"""Merge the CSVs of one published profiling run into the tables the predictor reads.

A profiler invocation writes its own files, so one table can be spread over
several of them: the attention profiler writes standard and true-mixed rows to
separate files, and each MoE gating context is a separate invocation. The
predictor reads one file per table (`linear_op.csv`, `attention.csv`,
`moe.csv`). This tool writes each table from the files named for it.

The run directory is one that `run_profiling_plan.py` published. Its `COMPLETE`
marker must read `status=0`, and every named source must match the SHA-256 that
the run's `manifest.json` recorded for it.

Merge rules, per table:

- Columns are the union of the sources' columns in first-seen order; a cell a
  source does not have is left empty.
- Rows are every source row, in the order the sources are named, so an output
  row's provenance is its position (the receipt records each source's range).
- A row's identity is every column except the `time_stats.` measurements and
  native collective timing statistics (`*_us`, `queue_held_fraction`). Two
  rows with the same identity are rejected, and so is a row without any
  measurement.

With `--base-dir`, the output extends an earlier supplement that this tool
wrote. Each base table must match the SHA-256 its receipt recorded; it keeps
every row, first and in order, and a base table the run does not name is
carried over unchanged. A run row whose identity equals a base row is not
added: the base keeps its measurement, and the receipt lists the run row's
location and measurements under `repeated_base_rows`.

Without `--publish`, the output directory must not exist. It is assembled
beside its target and renamed into place, with `merge_receipt.json` and then
`COMPLETE` written last.

With `--publish`, `--run-dir` may repeat. Qualify a source as
`@INDEX::PATH` to select the run at that zero-based position in the repeated
`--run-dir` arguments. An unqualified path must be recorded by exactly one
supplied run. Every source and base must pass strict provenance admission.
Kernel-gap publication requires --model: each input must attest that model and
its checked-in config hash. Its consumer key is (execution_mode, TP size),
independent of chain labels, sample counts or measurements.
Tables publish as Route 1 staged generations, one generation per producer
family, using the parents' attested offline lineage. The merge receipt stays
inside the generation. Only named base tables are extended; their bytes are
preserved as an exact prefix. The output must be new or already have a
`current.<family>` pointer for every published family.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

from frontier.profiling.common.offline_provenance import (
    RawInputSpec,
    validate_offline_lineage,
    write_offline_provenance_sidecar,
)
from frontier.profiling.common.worker_attestation import sidecar_path_for
from frontier.profiling.common.runtime_identity import model_config_json_path
from frontier.profiling.other_overhead.kernel_gap.schema import (
    EXECUTION_MODE_COLUMN, TENSOR_PARALLEL_COLUMN, KERNEL_GAP_US_COLUMN,
)
from frontier.provenance import (
    StagedGenerationPublisher,
    extract_provenance_envelope,
    resolve_current_generation,
)
from frontier.provenance.admission import (
    AdmittedInput,
    AdmissionPolicy,
    admit_path,
    read_verified_digest_bytes,
)

MEASUREMENT_PREFIX = "time_stats."
# Native collective summaries use microsecond statistics, not time_stats names.
COLLECTIVE_MEASUREMENTS = frozenset({
    "median_us", "mean_us", "std_us", "min_us", "max_us", "p10_us", "p90_us",
    "launch_median_us", "queue_held_fraction", "last_entry_median_us",
})
COLLECTIVE_BACKEND_COLUMNS = frozenset({
    "concurrent_dp_rails", "timing_domain", "useful_tokens_per_dp_rank",
    "padded_tokens_per_dp_rank", "group_ranks", "participating_ranks", "group_rows",
})
COLLECTIVE_INFORMATIONAL_COLUMNS = frozenset({"dtypes", "columns", "communicator"})
COLLECTIVE_PROJECTION_COLUMNS = COLLECTIVE_BACKEND_COLUMNS | COLLECTIVE_INFORMATIONAL_COLUMNS


def is_measurement(column: str) -> bool:
    return column.startswith(MEASUREMENT_PREFIX) or column in COLLECTIVE_MEASUREMENTS or column == KERNEL_GAP_US_COLUMN


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", help="intended checked-in model; required for kernel-gap publication")
    parser.add_argument("--publish", action="store_true", help="publish admitted Route 1 generations")
    parser.add_argument(
        "--base-dir", type=Path,
        help="earlier supplement written by this tool; with --publish, a Route 1 root "
        "or a directory holding an allowlisted table",
    )
    parser.add_argument(
        "--table", nargs="+", action="append", required=True, metavar=("NAME", "SOURCE"),
        help="output file name, then sources relative to --run-dir; with --publish, "
        "qualify a source as @INDEX::PATH to select that zero-based position in "
        "the repeated --run-dir arguments; "
        "unqualified paths must be recorded by exactly one supplied run",
    )
    args = parser.parse_args(argv)
    if not args.publish and len(args.run_dir) != 1:
        parser.error("repeated --run-dir requires --publish")
    names = set()
    for table in args.table:
        if len(table) < 2:
            parser.error(f"--table {table[0]} names no source")
        if table[0] in names:
            parser.error(f"--table {table[0]} is given more than once")
        names.add(table[0])
    return args


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def published_csvs(run_dir: Path) -> dict[str, str]:
    marker = (run_dir / "COMPLETE").read_text().strip()
    if marker != "status=0":
        raise ValueError(f"{run_dir} is not a passing run: COMPLETE reads {marker!r}")
    manifest = json.loads((run_dir / "manifest.json").read_text())
    return {
        entry["path"]: entry["sha256"]
        for invocation in manifest["invocations"]
        for entry in invocation["csvs"]
    }


def supplement_tables(base_dir: Path) -> dict[str, str]:
    marker = (base_dir / "COMPLETE").read_text().strip()
    if marker != "status=0":
        raise ValueError(f"{base_dir} is not a complete supplement: COMPLETE reads {marker!r}")
    receipt = json.loads((base_dir / "merge_receipt.json").read_text())
    return {name: table["sha256"] for name, table in receipt["tables"].items()}


def identity(row: dict, *, kernel_gap: bool = False) -> tuple:
    if kernel_gap:
        return (row[EXECUTION_MODE_COLUMN], int(row[TENSOR_PARALLEL_COLUMN]))
    return tuple(sorted(
        (key, value) for key, value in row.items()
        if value and not is_measurement(key)
    ))


def measurements(row: dict) -> dict:
    return {key: value for key, value in row.items() if is_measurement(key) and value}


def configured_gpus_per_node(source_path: Path, location: str) -> int:
    """Read the measured server width from the benchmark's own plan artifact."""
    plan_path = source_path.parent / "plan.json"
    try:
        plan = json.loads(plan_path.read_text())
        gpus_per_node = plan["config"]["gpus_per_node"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError(
            f"{location} violates group_ranks: {plan_path} has no config.gpus_per_node"
        ) from error
    if type(gpus_per_node) is not int or gpus_per_node < 1:
        raise ValueError(
            f"{location} violates group_ranks: {plan_path} config.gpus_per_node "
            "must be a positive integer"
        )
    return gpus_per_node


def collective_projection_row(row: dict, location: str, gpus_per_node: int,
                              columns: list[str]) -> dict:
    """Check backend-visible assumptions before dropping producer metadata."""
    rails = row.get("concurrent_dp_rails")
    if rails not in (None, "", 1, "1"):
        raise ValueError(f"{location} violates concurrent_dp_rails: expected one rail, got {rails!r}")

    if row.get("timing_domain") != "device" and row.get("op") != "cpu_all_reduce":
        raise ValueError(
            f"{location} violates timing_domain: expected device timing for {row.get('op')!r}"
        )

    try:
        tokens = tuple(int(value) for value in row["tokens_per_dp_rank"].split("/"))
        if not tokens or any(value < 0 for value in tokens):
            raise ValueError("tokens must be a non-empty list of non-negative integers")
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{location} has invalid tokens_per_dp_rank") from error

    for column in ("useful_tokens_per_dp_rank", "padded_tokens_per_dp_rank"):
        try:
            actual = tuple(int(value) for value in row[column].split("/"))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{location} violates {column}: expected {tokens}") from error
        if actual != tokens:
            raise ValueError(f"{location} violates {column}: expected {tokens}, got {actual}")

    try:
        group_size = int(row["group_size"])
        groups = json.loads(row["group_ranks"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{location} violates group_ranks: unreadable groups or group_size") from error
    valid_groups = (
        row.get("group") == "tp"
        and group_size > 0
        and gpus_per_node % group_size == 0
        and isinstance(groups, list)
        and bool(groups)
        and all(
            isinstance(group, list)
            and len(group) == group_size
            and all(type(rank) is int and rank >= 0 for rank in group)
            and group == list(range(group[0], group[0] + group_size))
            and len({rank // gpus_per_node for rank in group}) == 1
            for group in groups
        )
    )
    ranks = [rank for group in groups for rank in group] if isinstance(groups, list) else []
    if not valid_groups or len(set(ranks)) != len(ranks):
        raise ValueError(
            f"{location} violates group_ranks: expected disjoint contiguous TP groups "
            f"within {gpus_per_node}-device nodes, with TP size dividing the node width"
        )

    try:
        participants = [int(value) for value in row["participating_ranks"].split("/")]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{location} violates participating_ranks: unreadable rank list") from error
    if len(set(participants)) != len(participants) or set(participants) != set(ranks):
        raise ValueError(
            f"{location} violates participating_ranks: ranks do not match group_ranks"
        )

    group_rows = row.get("group_rows")
    if group_rows not in (None, ""):
        try:
            matches_tokens = int(group_rows) == max(tokens)
        except (TypeError, ValueError):
            matches_tokens = False
        if not matches_tokens:
            raise ValueError(
                f"{location} violates group_rows: expected empty or {max(tokens)}, got {group_rows!r}"
            )

    # dtypes, columns and communicator are diagnostics only; the source run
    # retains them while the network table keeps its historical schema.
    return {column: row[column] for column in columns}


def merge_table(
    sources: list[tuple[str, Path, str | None, Path]], base: Path | None,
    base_sha256: str | None, *, preserve_base: bool = False,
    project_collective_rows: bool = False, kernel_gap: bool = False,
):
    columns: list[str] = []
    rows: list[dict] = []
    provenance: dict = {"sources": []}
    base_rows: dict[tuple, int] = {}
    if base is not None:
        if sha256(base) != base_sha256:
            raise ValueError(f"{base} is not the table its supplement recorded")
        with base.open(newline="") as handle:
            reader = csv.DictReader(handle)
            columns = list(reader.fieldnames)
            rows = list(reader)
        base_rows = {identity(row, kernel_gap=kernel_gap): index for index, row in enumerate(rows)}
        if kernel_gap and len(base_rows) != len(rows):
            raise ValueError(f"{base} repeats a kernel-gap key")
        provenance["base"] = {"path": str(base), "sha256": base_sha256, "output_rows": [0, len(rows)]}
        provenance["repeated_base_rows"] = []
    first_seen: dict[tuple, str] = {}
    for source, path, recorded_sha256, source_path in sources:
        digest = sha256(path)
        if recorded_sha256 != digest:
            raise ValueError(f"{source} is not the file the run published")
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            project = (
                project_collective_rows
                and preserve_base
                and base is not None
                and set(reader.fieldnames) == (set(columns) | COLLECTIVE_PROJECTION_COLUMNS)
            )
            if (preserve_base and base is not None
                    and set(reader.fieldnames) != set(columns) and not project):
                raise ValueError(f"{source} columns differ from base header {base}")
            if not project:
                columns += [column for column in reader.fieldnames if column not in columns]
            gpus_per_node = configured_gpus_per_node(source_path, source) if project else None
            start = len(rows)
            for line, row in enumerate(reader, start=2):
                location = f"{source}:{line}"
                if project:
                    row = collective_projection_row(row, location, gpus_per_node, columns)
                if not measurements(row):
                    raise ValueError(f"{location} has no measurement")
                key = identity(row, kernel_gap=kernel_gap)
                if key in first_seen:
                    raise ValueError(f"{location} repeats the identity of {first_seen[key]}")
                first_seen[key] = location
                if key in base_rows:
                    if kernel_gap:
                        raise ValueError(f"{location} repeats kernel-gap key {key} from {base}")
                    provenance["repeated_base_rows"].append({
                        "location": location, "base_row": base_rows[key], "measurements": measurements(row),
                    })
                    continue
                rows.append(row)
        provenance["sources"].append({"path": source, "sha256": digest, "output_rows": [start, len(rows)]})
    return columns, rows, provenance


def input_metadata(admitted: AdmittedInput) -> dict:
    """Use admitted identity and attested envelopes; historical fields may be unknown."""
    metadata = {
        "vllm_version_label": admitted.vllm_version_label,
        "producer_family": admitted.producer_family,
        "op_family": admitted.op_family,
        "device_sku": admitted.device_sku,
        "device_names": tuple(sorted(admitted.device_names)) or None,
    }
    if admitted.route == "staged_generation":
        if admitted.sidecar_path is None:
            raise ValueError(f"{admitted.requested_path} has no attested parent sidecar")
        raw = read_verified_digest_bytes(
            admitted.sidecar_path, expected_sha256=admitted.sidecar_sha256,
        )
        envelope = extract_provenance_envelope(json.loads(raw))
        if envelope is None:
            raise ValueError(f"{admitted.sidecar_path} has no provenance.v2 parent envelope")
        for field in ("vllm_version_label", "producer_family", "op_family", "device_sku", "runtime_fingerprint"):
            if getattr(admitted, field) != getattr(envelope, field):
                raise ValueError(f"{admitted.requested_path} and {admitted.sidecar_path} disagree on {field}")
        if tuple(sorted(envelope.device_names)) != metadata["device_names"]:
            raise ValueError(f"{admitted.requested_path} and {admitted.sidecar_path} disagree on device_names")
        matching = [
            artifact for artifact in envelope.artifacts
            if artifact.relative_path == admitted.resolved_path.name
            and artifact.sha256 == admitted.sha256
            and artifact.byte_size == admitted.byte_size
        ]
        if len(matching) != 1:
            raise ValueError(f"{admitted.sidecar_path} does not bind {admitted.resolved_path}")
        if envelope.producer_family == "kernel_gap":
            for field in ("model_name", "model_config_sha256"):
                value = getattr(envelope, field)
                if not value:
                    raise ValueError(f"{admitted.sidecar_path} has no kernel-gap {field}")
                metadata[field] = value
        metadata["measurement_family"] = matching[0].measurement_family
        if metadata["measurement_family"] != envelope.measurement_family:
            raise ValueError(f"{admitted.sidecar_path} disagrees on measurement_family")
    return metadata


def agree_metadata(inputs: list[AdmittedInput], *, per_table: bool = True) -> dict:
    agreed: dict = {}
    owners: dict = {}
    for admitted in inputs:
        for field, value in input_metadata(admitted).items():
            if value is None or (field == "measurement_family" and not per_table):
                continue
            if field in agreed and agreed[field] != value:
                raise ValueError(
                    f"{owners[field]} and {admitted.requested_path} disagree on {field}: "
                    f"{agreed[field]!r} != {value!r}"
                )
            agreed[field] = value
            owners[field] = admitted.requested_path
    return agreed


def select_source(source: str, runs: list[tuple[Path, dict[str, str]]]) -> tuple[Path, str, str]:
    """Resolve a manifest-relative source and retain the run that owns it."""
    if source.startswith("@") and "::" in source:
        selector, run_source = source[1:].split("::", 1)
        if not selector.isascii() or not selector.isdecimal() or not run_source:
            raise ValueError(f"invalid run-qualified source {source!r}; expected @INDEX::PATH")
        index = int(selector)
        if index >= len(runs):
            raise ValueError(
                f"{source} selects run index {index}, but only {len(runs)} runs were supplied"
            )
        run, entries = runs[index]
        if run_source not in entries:
            raise ValueError(f"{run_source} is not recorded by run index {index} ({run})")
        return run, run_source, entries[run_source]

    owners = [(run, entries[source]) for run, entries in runs if source in entries]
    if len(owners) != 1:
        raise ValueError(
            f"{source} is recorded by {len(owners)} runs; "
            f"matching runs: {[str(run) for run, _ in owners]}; "
            f"supplied runs: {[str(run) for run, _ in runs]}"
        )
    run, digest = owners[0]
    return run, source, digest


def publish_tables(args: argparse.Namespace) -> int:
    runs = [(run, published_csvs(run)) for run in args.run_dir]
    policy = AdmissionPolicy.strict()
    prepared = {}
    families: dict[str, list[str]] = {}
    for name, *sources in args.table:
        if Path(name).name != name:
            raise ValueError(f"table name must be a file name: {name}")
        admitted_sources = []
        located = []
        for source in sources:
            run, run_source, digest = select_source(source, runs)
            if sha256(run / run_source) != digest:
                raise ValueError(f"{run / run_source} is not the file the run published")
            admitted = admit_path(run / run_source, policy=policy)
            if admitted.sha256 != digest:
                raise ValueError(f"{run / run_source} admission differs from the file the run published")
            admitted_sources.append(admitted)
            located.append((run, run_source, admitted.resolved_path, digest, run / run_source))
        base = None
        if args.base_dir and ((args.base_dir / name).exists() or (args.base_dir / name).is_symlink()):
            base = admit_path(args.base_dir / name, policy=policy)
        inputs = ([base] if base is not None else []) + admitted_sources
        metadata = agree_metadata(inputs)
        kernel_gap = metadata["producer_family"] == "kernel_gap"
        if kernel_gap:
            if not args.model:
                raise ValueError("Kernel-gap publication requires --model to bind the intended model")
            expected = {"model_name": args.model,
                        "model_config_sha256": sha256(model_config_json_path(args.model))}
            for admitted in inputs:
                source_metadata = input_metadata(admitted)
                for field, value in expected.items():
                    if source_metadata.get(field) != value:
                        raise ValueError(f"{admitted.requested_path} {field} does not match intended model: "
                                         f"{source_metadata.get(field)!r} != {value!r}")
        columns, rows, receipt = merge_table(
            [(source, path, digest, source_path)
             for _, source, path, digest, source_path in located],
            base.resolved_path if base is not None else None,
            base.sha256 if base is not None else None, preserve_base=True,
            project_collective_rows=(metadata["producer_family"] == "collectives" and name == "summary.csv"),
            kernel_gap=kernel_gap,
        )
        for entry, admitted, (run, _, _, _, _) in zip(receipt["sources"], admitted_sources, located):
            entry["run_dir"] = str(run)
            entry["admission"] = admitted.to_canonical_dict()
        if base is not None:
            receipt["base"]["admission"] = base.to_canonical_dict()
        prepared[name] = (columns, rows, receipt, inputs, metadata)
        families.setdefault(metadata["producer_family"], []).append(name)

    if args.output_dir.exists() and (
        not args.output_dir.is_dir()
        or any(resolve_current_generation(args.output_dir, family) is None for family in families)
    ):
        raise ValueError(f"existing output is not a Route 1 root for {list(families)}: {args.output_dir}")

    # Validate every family's lineage before creating any output generations.
    lineages = {}
    for family, names in families.items():
        inputs = [admitted for name in names for admitted in prepared[name][3]]
        metadata = agree_metadata(inputs, per_table=False)
        lineages[family] = validate_offline_lineage(
            vllm_version_label=metadata["vllm_version_label"],
            producer_family=family, op_family=metadata["op_family"],
            executed_provider="profiling_table_merge", device_sku=metadata["device_sku"],
            raw_inputs=[
                RawInputSpec(
                    role="base_table" if admitted.route == "historical_allowlist" else "source_table",
                    path=admitted.resolved_path,
                    requires_parent_binding=admitted.route != "historical_allowlist",
                ) for admitted in inputs
            ],
            explicit_parent_evidence=[
                admitted.sidecar_path for admitted in inputs if admitted.route == "staged_generation"
            ],
            discover_sibling_sidecars=False,
        )

    counts = {}
    for family, names in families.items():
        publisher = StagedGenerationPublisher(args.output_dir, family)
        receipts = {}
        envelopes = []
        cases = []
        for name in names:
            columns, rows, receipt, inputs, metadata = prepared[name]
            staged = publisher.staged_path(name)
            base = receipt.get("base")
            if base is not None:
                base_bytes = read_verified_digest_bytes(base["path"], expected_sha256=base["sha256"])
                publisher.stage_bytes(name, base_bytes)
                # The existing CSV bytes, including its line ending, are an exact prefix.
                first_line = base_bytes.split(b"\n", 1)[0]
                ending = "\r\n" if first_line.endswith(b"\r") else "\n"
                with staged.open("a", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=columns, restval="", lineterminator=ending)
                    appended = rows[base["output_rows"][1]:]
                    if appended and not base_bytes.endswith(b"\n"):
                        handle.write(ending)
                    writer.writerows(appended)
            else:
                with staged.open("w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=columns, restval="")
                    writer.writeheader()
                    writer.writerows(rows)
            publisher.register_artifact(
                name, name, metadata["measurement_family"], flat_path=args.output_dir / name,
            )
            envelope, sidecar = write_offline_provenance_sidecar(
                primary_artifact_path=staged, lineage=lineages[family],
                producer_family=family, op_family=metadata["op_family"],
                executed_provider="profiling_table_merge", measurement_family=metadata["measurement_family"],
                model_name=metadata.get("model_name"),
                model_config_sha256=metadata.get("model_config_sha256"),
            )
            publisher.register_mirror(sidecar.name, sidecar_path_for(args.output_dir / name))
            envelopes.append(envelope)
            receipts[name] = {
                "rows": len(rows), "columns": len(columns), "sha256": sha256(staged), **receipt,
            }
            cases.extend(f"{name}:{index}:{admitted.resolved_path}" for index, admitted in enumerate(inputs))
            counts[name] = len(rows)
        publisher.stage_json("merge_receipt.json", {
            "run_dirs": [str(run) for run in args.run_dir],
            **({"base_dir": str(args.base_dir)} if args.base_dir else {}),
            "tables": receipts,
        })
        provenance = replace(
            envelopes[0], artifacts=tuple(artifact for env in envelopes for artifact in env.artifacts),
        )
        publisher.commit(provenance=provenance, expected_cases=cases)
    print(json.dumps(counts))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.publish:
        return publish_tables(args)
    run_dir = args.run_dir[0]
    if args.output_dir.exists():
        print(f"output already exists: {args.output_dir}", file=sys.stderr)
        return 2
    recorded = published_csvs(run_dir)
    named = {name: sources for name, *sources in args.table}
    base = supplement_tables(args.base_dir) if args.base_dir else {}
    merged = {
        name: merge_table(
            [(source, run_dir / source, recorded.get(source), run_dir / source)
             for source in named.get(name, [])],
            args.base_dir / name if name in base else None, base.get(name),
        )
        for name in [*base, *(name for name in named if name not in base)]
    }
    staging = args.output_dir.with_name(args.output_dir.name + ".partial")
    staging.mkdir(parents=True)
    tables = {}
    for name, (columns, rows, provenance) in merged.items():
        with (staging / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, restval="")
            writer.writeheader()
            writer.writerows(rows)
        tables[name] = {
            "rows": len(rows),
            "columns": len(columns),
            "sha256": sha256(staging / name),
            **provenance,
        }
    receipt = {"run_dir": str(run_dir), "tables": tables}
    if args.base_dir:
        receipt = {"base_dir": str(args.base_dir), **receipt}
    (staging / "merge_receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
    staging.rename(args.output_dir)
    (args.output_dir / "COMPLETE").write_text("status=0\n")
    print(json.dumps({name: table["rows"] for name, table in tables.items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
