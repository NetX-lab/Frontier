"""Torch-free reduction of native engine-step scope rows into exact consumer tables.

The replay report of each raw record file is built first. The raw replay JSONL is
then streamed; only step records and scope activity counters are retained. Scope
medians remain producer values, never a whole-step residual.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

from frontier.attention.dsv4_features import PHASE_DUMMY
from frontier.profiling.other_overhead.engine_step_ops.schema import (
    ZERO_SCOPE, WRITE_SCOPE, INPUT_SCOPE, SAMPLING_SCOPE, PREPARATION_COLUMNS,
    ACTIVITY_COLUMNS, NEW_ROW_ENTRIES, SAMPLING_COLUMNS, LOGITS_PROCESSING_OFF, LOGITS_PROCESSING_ON,
    KV_CACHE_BLOCKS_TABLE, INPUT_PREPARATION_TABLE, SAMPLING_TABLE,
)
from frontier.profiling.common.offline_provenance import (
    RawInputSpec,
    add_parent_evidence_arguments,
    quarantine_or_raise,
    sidecar_path_for,
    validate_offline_lineage,
    write_offline_provenance_sidecar,
)
from frontier.profiling.common.version_args import add_vllm_version_argument
from frontier.profiling.common.worker_attestation import ensure_unverified_runtime_output_allowed
from frontier.profiling.other_overhead.engine_step_ops.dsv4_kv_cache_blocks import BlockGrid
from frontier.profiling.other_overhead.engine_step_ops.dsv4_rows import COST, write_replay_report
from frontier.provenance import StagedGenerationPublisher, atomic_write_text

SAMPLING_BRANCH_KERNEL = "_bias_kernel"

csv.field_size_limit(10**9)


def read_rows(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_table(path, rows):
    if not rows:
        raise ValueError(f"No runner rows for {path}")
    columns = list(dict.fromkeys(column for row in rows for column in row))
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(Path(path), buf.getvalue())


def _counts(counter):
    return tuple(counter[name] for name in ("kernel", "memcpy", "memset"))


def _constant_counts(coordinate, samples, seen):
    values = set(map(_counts, samples))
    if len(values) != 1:
        raise ValueError(f"Runner activity count varies at {coordinate}: {sorted(values)}")
    counts = values.pop()
    if coordinate in seen and seen[coordinate] != counts:
        raise ValueError(f"Runner activity count varies at {coordinate}: {seen[coordinate]} vs {counts}")
    seen[coordinate] = counts
    return dict(zip(ACTIVITY_COLUMNS, counts)) | {"activity_count": sum(counts)}


def reduce_block_rows(block_dir, grid_path, run_tag):
    block_dir = Path(block_dir)
    layout = json.loads((block_dir / "layout.json").read_text())
    grid = BlockGrid(json.loads(Path(grid_path).read_text()))
    entries = grid.entries(layout["block_sizes"])
    result, seen, inputs = [], {}, [block_dir / "block_operators.csv", block_dir / "layout.json", Path(grid_path)]
    for row in read_rows(inputs[0]):
        if row["profile_method"] != "record_function" or row["row_role"] != COST:
            continue
        name = row["operator"]
        coordinate = ((name, int(row["n"])) if name == ZERO_SCOPE
                      else (name, int(row["w_c"]), int(row["r"])))
        suffix = (f"n-{coordinate[1]}" if name == ZERO_SCOPE
                  else f"w_c-{coordinate[1]}_r-{coordinate[2]}")
        trace = block_dir / f"operator-{name}_{suffix}_profile_method-record_function.trace.intervals.json"
        inputs.append(trace)
        by_step = defaultdict(Counter)
        for interval in json.loads(trace.read_text()):
            if interval.get("owner") == [-1, name] and interval["activity"] != "hold":
                by_step[interval["step_index"]][interval["activity"]] += 1
        result.append(row | _constant_counts(coordinate, by_step.values(), seen) | {
            NEW_ROW_ENTRIES: json.dumps(entries, separators=(",", ":")),
            "first_chunk_tokens": grid.payload["first_chunk_tokens"],
            "source_row_id": trace.name.removesuffix(".trace.intervals.json"),
            "engine_index": "native_layout", "run_tag": run_tag,
        })
    return result, inputs


def descriptor_index(attention_path):
    descriptors = defaultdict(set)
    for row in read_rows(attention_path):
        descriptors[row["case_id"]].add(tuple(row[c] for c in PREPARATION_COLUMNS))
    for case, values in descriptors.items():
        if len(values) != 1:
            raise ValueError(f"Runner case {case} has more than one descriptor: {sorted(values)}")
    return {case: dict(zip(PREPARATION_COLUMNS, next(iter(values)))) for case, values in descriptors.items()}


def _replay_records(path):
    counts, steps, writes = defaultdict(Counter), {}, defaultdict(list)
    processing_steps = set()
    with Path(path).open() as handle:
        for line in handle:
            row = json.loads(line)
            kind = row["kind"]
            if kind == "step":
                steps[(row["case_id"], row["step_index"])] = row
            elif kind == "interval" and row.get("scope") in (INPUT_SCOPE, SAMPLING_SCOPE, WRITE_SCOPE):
                if row["activity"] != "hold":
                    counts[(row["case_id"], row["scope"], row["step_index"])][row["activity"]] += 1
                    if (row["scope"] == SAMPLING_SCOPE and row["activity"] == "kernel"
                            and SAMPLING_BRANCH_KERNEL in row["name"]):
                        processing_steps.add((row["case_id"], row["step_index"]))
                    if row["scope"] == WRITE_SCOPE:
                        writes[(row["case_id"], row["step_index"])].append(row)
    return counts, steps, writes, processing_steps


def reduce_replay_rows(raw_dir, attention_path, run_tag, needs_logits_processing, *,
                       include_preparation=True):
    """Verify the declared native sampling branch on every real step before promotion."""
    if needs_logits_processing not in (LOGITS_PROCESSING_OFF, LOGITS_PROCESSING_ON):
        raise ValueError(f"Run {run_tag}: invalid {SAMPLING_COLUMNS[0]}={needs_logits_processing}")
    descriptors = descriptor_index(attention_path)
    result, seen, comparisons, inputs = [], {}, [], [Path(attention_path)]
    for raw in sorted(Path(raw_dir).glob("dsv4_raw_e*.jsonl")):
        write_replay_report(raw)
        table = raw.with_suffix(".runner.csv")
        inputs.extend((raw, table))
        counts, steps, writes, processing_steps = _replay_records(raw)
        for (case, index), step in steps.items():
            if step["phase"] == PHASE_DUMMY:
                continue
            if (case, SAMPLING_SCOPE, index) not in counts:
                raise ValueError(f"Run {run_tag}, case {case}, step {index}: missing sampling activity")
            observed = LOGITS_PROCESSING_ON if (case, index) in processing_steps else LOGITS_PROCESSING_OFF
            if observed != needs_logits_processing:
                raise ValueError(
                    f"Run {run_tag}, case {case}, step {index}: declared "
                    f"{SAMPLING_COLUMNS[0]}={needs_logits_processing}, observed {observed} "
                    f"from {SAMPLING_BRANCH_KERNEL}"
                )
        for row in read_rows(table):
            case, name = row["case_id"], row["operator"]
            if name == WRITE_SCOPE:
                comparisons.append({"case_id": case, "engine_index": row["engine_index"],
                                    "kernel_median_ms": float(row[f"kernel_stats.{name}.median"]),
                                    "memcpy_median_ms": float(row[f"memcpy_stats.{name}.median"])})
            if row["row_role"] != COST or (name == INPUT_SCOPE and not include_preparation):
                continue
            if case not in descriptors:
                raise ValueError(f"Runner case {case} has no attention descriptor")
            descriptor = descriptors[case]
            if name == INPUT_SCOPE:
                coordinate = {c: descriptor[c] for c in PREPARATION_COLUMNS}
            elif name == SAMPLING_SCOPE:
                batch_size = int(descriptor["batch_size"])
                coordinate = dict(zip(SAMPLING_COLUMNS, (needs_logits_processing, batch_size)))
                # Native sample() uses one logits index per real request,
                # never graph request padding (model_runner.py:1122-1130,1339-1353).
                for (step_case, _), step in steps.items():
                    if step_case == case and len(step["requests"]) != batch_size:
                        raise ValueError(f"Sampling b disagrees with real requests for {case}")
            else:
                raise ValueError(f"Unexpected cost runner scope {name}")
            key = (name, *coordinate.values())
            samples = [counter for (sample_case, scope, _), counter in counts.items()
                       if sample_case == case and scope == name]
            result.append(row | coordinate | _constant_counts(key, samples, seen) | {"run_tag": run_tag})
        for key, step in steps.items():
            if key not in writes:
                comparisons.append({"case_id": key[0], "step_index": key[1], "write_activity": 0,
                                    "staging_record": {name: value for name, value in step.items()
                                                       if "stag" in name or "block_id" in name}})
    return result, inputs, comparisons


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_vllm_version_argument(parser)
    commands = parser.add_subparsers(dest="command", required=True)
    block = commands.add_parser("block", help="reduce one block-operator run into the block table")
    block.add_argument("--block_dir", type=Path, required=True)
    block.add_argument("--grid", type=Path, required=True)
    replay = commands.add_parser("replay", help="reduce graph-replay runs into the input preparation and sampling tables")
    replay.add_argument("--raw_dir", type=Path, required=True)
    replay.add_argument("--attention_table", type=Path, required=True)
    branches = (LOGITS_PROCESSING_OFF, LOGITS_PROCESSING_ON)
    replay.add_argument(f"--{SAMPLING_COLUMNS[0]}", type=int, choices=branches, required=True)
    replay.add_argument("--sampling_raw_dir", type=Path,
                        help="run of the other sampling branch; only its sampling rows enter the table")
    replay.add_argument("--sampling_run_tag")
    replay.add_argument(f"--sampling_{SAMPLING_COLUMNS[0]}", type=int, choices=branches)
    for command in (block, replay):
        add_vllm_version_argument(command, default=argparse.SUPPRESS)
        command.add_argument("--run_tag", required=True)
        command.add_argument("--output_dir", type=Path, required=True)
        add_parent_evidence_arguments(
            command,
            include_expected_nodes=True,
            include_expected_cells=True,
        )
    return parser


def _inline_replay_engines(raw_paths: list[Path]) -> list[dict]:
    engines: list[dict] = []
    for path in raw_paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("kind") == "engine":
                    engines.append(dict(rec, _source_path=str(path)))
    return engines


def _raw_specs_for_replay(raw_dir: Path, role: str) -> tuple[list[Path], list[RawInputSpec]]:
    raw_paths = sorted(Path(raw_dir).glob("dsv4_raw_e*.jsonl"))
    specs: list[RawInputSpec] = []
    for raw in raw_paths:
        specs.append(RawInputSpec(role=role, path=raw))
        runner_csv = raw.with_suffix(".runner.csv")
        specs.append(RawInputSpec(role=f"{role}_runner", path=runner_csv, required=False))
    return raw_paths, specs


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    allow_unverified = bool(getattr(args, "allow_unverified_runtime", False))
    if args.command == "block":
        out_csv = args.output_dir / KV_CACHE_BLOCKS_TABLE
        suppressed = (out_csv, sidecar_path_for(out_csv))
        ensure_unverified_runtime_output_allowed(
            (args.output_dir, *suppressed),
            allow_unverified_runtime=allow_unverified,
        )
        try:
            rows, inputs = reduce_block_rows(args.block_dir, args.grid, args.run_tag)
            grid_resolved = Path(args.grid).resolve()
            raw_specs = [
                RawInputSpec(
                    role=("block_grid" if Path(p).resolve() == grid_resolved else "block_input"),
                    path=Path(p),
                    requires_parent_binding=(Path(p).resolve() != grid_resolved),
                )
                for p in inputs
            ]
            lineage = validate_offline_lineage(
                vllm_version_label=args.vllm_version,
                op_family="engine_step_ops",
                producer_family="engine_step_ops",
                executed_provider="dsv4_tables_reduction",
                raw_inputs=raw_specs,
                explicit_parent_evidence=args.parent_evidence,
                expected_nodes=args.expected_nodes or (),
                expected_cells=args.expected_cells or (),
            )
        except (ValueError, FileNotFoundError) as exc:
            quarantine_or_raise(
                allow_unverified_runtime=allow_unverified,
                error=exc,
                target_path=out_csv,
                default_stem="kv_cache_blocks",
                vllm_version_label=args.vllm_version,
                producer_family="engine_step_ops",
                op_family="engine_step_ops",
                executed_provider="dsv4_tables_reduction",
                suppressed_production_paths=suppressed,
            )
            return 0
        publisher = StagedGenerationPublisher(args.output_dir, "engine_step_ops")
        staged_csv = publisher.register_artifact(
            out_csv.name,
            out_csv.name,
            "RECORD_FUNCTION",
            flat_path=out_csv,
        )
        write_table(staged_csv, rows)
        flat_sidecar = sidecar_path_for(out_csv)
        staged_sidecar = publisher.staged_path(flat_sidecar.name)
        provenance_env, written_sidecar = write_offline_provenance_sidecar(
            primary_artifact_path=staged_csv,
            artifact_paths=(staged_csv,),
            lineage=lineage,
            producer_family="engine_step_ops",
            op_family="engine_step_ops",
            executed_provider="dsv4_tables_reduction",
            measurement_family="RECORD_FUNCTION",
            v1_sidecar={"command": "block", "run_tag": args.run_tag, "rows": len(rows)},
            sidecar_output_path=staged_sidecar,
        )
        publisher.register_mirror(written_sidecar.name, flat_sidecar)
        publisher.commit(
            provenance=provenance_env,
            expected_cases=(f"block:{args.run_tag}",),
        )
        return 0

    branch = getattr(args, SAMPLING_COLUMNS[0])
    sampling_branch = getattr(args, f"sampling_{SAMPLING_COLUMNS[0]}")
    sampling = (args.sampling_raw_dir, args.sampling_run_tag, sampling_branch)
    if any(value is not None for value in sampling):
        if None in sampling:
            parser.error("a sampling run needs its raw directory, run tag and logits-processing branch")
        if sampling_branch == branch:
            parser.error("the replay run and the sampling run must declare different logits-processing branches")

    prep_csv = args.output_dir / INPUT_PREPARATION_TABLE
    samp_csv = args.output_dir / SAMPLING_TABLE
    suppressed = (prep_csv, sidecar_path_for(prep_csv), samp_csv, sidecar_path_for(samp_csv))
    ensure_unverified_runtime_output_allowed(
        (args.output_dir, *suppressed),
        allow_unverified_runtime=allow_unverified,
    )
    primary_raws, raw_specs = _raw_specs_for_replay(args.raw_dir, "raw_trace")
    raw_specs.append(RawInputSpec(role="attention_table", path=Path(args.attention_table)))
    sampling_raws: list[Path] = []
    if args.sampling_raw_dir is not None:
        sampling_raws, samp_specs = _raw_specs_for_replay(args.sampling_raw_dir, "sampling_raw_trace")
        raw_specs.extend(samp_specs)
    inline_engines = _inline_replay_engines([*primary_raws, *sampling_raws])
    tp_sizes = [e.get("target_tensor_parallel_size") for e in inline_engines if e.get("target_tensor_parallel_size")]
    tp_size = int(tp_sizes[0]) if tp_sizes else 1

    try:
        lineage = validate_offline_lineage(
            vllm_version_label=args.vllm_version,
            op_family="engine_step_ops",
            producer_family="engine_step_ops",
            executed_provider="dsv4_tables_reduction",
            raw_inputs=raw_specs,
            explicit_parent_evidence=args.parent_evidence,
            inline_engine_records=inline_engines,
            expected_nodes=args.expected_nodes or (),
            expected_cells=args.expected_cells or (),
            tp_size=tp_size,
        )
        rows, _, _ = reduce_replay_rows(args.raw_dir, args.attention_table, args.run_tag, branch)
        if any(value is not None for value in sampling):
            rows += reduce_replay_rows(
                args.sampling_raw_dir,
                args.attention_table,
                args.sampling_run_tag,
                sampling_branch,
                include_preparation=False,
            )[0]
    except (ValueError, FileNotFoundError) as exc:
        quarantine_or_raise(
            allow_unverified_runtime=allow_unverified,
            error=exc,
            target_path=prep_csv,
            default_stem="dsv4_tables_replay",
            vllm_version_label=args.vllm_version,
            producer_family="engine_step_ops",
            op_family="engine_step_ops",
            executed_provider="dsv4_tables_reduction",
            suppressed_production_paths=suppressed,
        )
        return 0

    publisher = StagedGenerationPublisher(args.output_dir, "engine_step_ops")
    staged_entries: list[tuple[str, Path, Path, list[dict]]] = []
    for scope, filename in ((INPUT_SCOPE, INPUT_PREPARATION_TABLE), (SAMPLING_SCOPE, SAMPLING_TABLE)):
        # Raw reports have one union header for all scopes, including diagnostic scopes.
        stage_rows = [{k: v for k, v in row.items() if not k.startswith(("time_stats.", "kernel_stats.", "memcpy_stats."))
                       or k.split(".")[1] == scope}
                      for row in rows if row["operator"] == scope]
        out_path = args.output_dir / filename
        staged_csv = publisher.register_artifact(
            out_path.name,
            out_path.name,
            "RECORD_FUNCTION",
            flat_path=out_path,
        )
        write_table(staged_csv, stage_rows)
        staged_entries.append((scope, staged_csv, out_path, stage_rows))
    all_staged = tuple(staged_csv for _, staged_csv, _, _ in staged_entries)
    commit_provenance = None
    for scope, staged_csv, flat_path, stage_rows in staged_entries:
        flat_sidecar = sidecar_path_for(flat_path)
        staged_sidecar = publisher.staged_path(flat_sidecar.name)
        provenance_env, written_sidecar = write_offline_provenance_sidecar(
            primary_artifact_path=staged_csv,
            artifact_paths=all_staged,
            lineage=lineage,
            producer_family="engine_step_ops",
            op_family="engine_step_ops",
            executed_provider="dsv4_tables_reduction",
            measurement_family="RECORD_FUNCTION",
            v1_sidecar={"command": "replay", "scope": scope, "run_tag": args.run_tag, "rows": len(stage_rows)},
            sidecar_output_path=staged_sidecar,
        )
        publisher.register_mirror(written_sidecar.name, flat_sidecar)
        if commit_provenance is None:
            commit_provenance = provenance_env
    publisher.commit(
        provenance=commit_provenance,
        expected_cases=tuple(f"replay:{scope}:{args.run_tag}" for scope, _, _, _ in staged_entries),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
