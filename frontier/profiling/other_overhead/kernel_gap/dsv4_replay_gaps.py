"""Reduce saved V4 replay intervals to four device-gap values on CPU.

The classes are cuda_graph, cuda_graph_piecewise, eager and eager_preparation.
The signed gap and the host wait of each activity come from
``attention.dsv4_attn.replay_records``; only zero-host-wait samples price a
class. Diagnostics retain excluded, negative, root and attention-owned samples.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from frontier.profiling.other_overhead.engine_step_ops.schema import attention_owned
from frontier.profiling.attention.dsa.vllm_runner import (
    ACTIVITY, CASE_ID, END_US, LAUNCH_END_US, START_US,
)
from frontier.profiling.attention.dsv4_attn.graph_replay_runner import CUDAGRAPH_DISPATCH_KEY
from frontier.profiling.attention.dsv4_attn.replay_records import (
    CG_MODE, DEVICE_NAME, DRIVER_VERSION, ENGINE_CAPTURE, ENGINE_MODE, FULL,
    HOST_BOUND, KERNEL, NONE, PIECEWISE, ReplayRecords, TARGET_TP, TORCH_CUDA,
    TORCH_VERSION, _step_key, activity_gaps, read_replay_records,
    validate_identities,
)
from frontier.profiling.common.trace.graph_replay_trace import HOLD_ACTIVITY
from frontier.profiling.other_overhead.kernel_gap.schema import (
    DSV4_EXECUTION_MODES, EXECUTION_MODE_COLUMN, KERNEL_GAP_US_COLUMN,
    TENSOR_PARALLEL_COLUMN,
)
from frontier.profiling.common.offline_provenance import (
    RawInputSpec,
    add_parent_evidence_arguments,
    quarantine_or_raise,
    validate_offline_lineage,
    write_offline_provenance_sidecar,
)
from frontier.profiling.common.output_paths import build_profiling_output_path
from frontier.profiling.common.version_args import add_vllm_version_argument
from frontier.profiling.common.worker_attestation import (
    ensure_unverified_runtime_output_allowed,
    sidecar_path_for,
)
from frontier.provenance import StagedGenerationPublisher, atomic_write_text

HOLD_DIAGNOSTICS = "hold_by_step_mode_and_case"
NUM_GAPS_COLUMN, CHAIN_COLUMN, GPU_NAME_COLUMN = "num_gaps", "chain", "gpu_name"
TORCH_VERSION_COLUMN, CUDA_VERSION_COLUMN = "torch_version", "cuda_version"
CSV_COLUMNS = (EXECUTION_MODE_COLUMN, TENSOR_PARALLEL_COLUMN, KERNEL_GAP_US_COLUMN,
               NUM_GAPS_COLUMN, CHAIN_COLUMN, GPU_NAME_COLUMN, DRIVER_VERSION,
               TORCH_VERSION_COLUMN, CUDA_VERSION_COLUMN)


_HOLD_DURATION = 'duration'
_HOLD_SLACK = 'slack'
_POST_HOLD_ATTENTION = 'attention'
_POST_HOLD_UNOWNED = 'unowned'
_HOLD_STEP_COUNT = 'step_count'
_REALIZED_HOLD_DURATION_US = 'realized_hold_duration_us'
_HOLD_SLACK_US = 'slack_us'
_ATTENTION_POST_HOLD_LAUNCH_COUNT = 'attention_owned_post_hold_launch_count'
_UNOWNED_POST_HOLD_LAUNCH_COUNT = 'unowned_post_hold_launch_count'


@dataclass(frozen=True)
class GapReduction:
    values_us: Mapping[str, float]
    identity: Mapping[str, Any]
    diagnostics: Mapping[str, Any]
    reasons: tuple[str, ...]


def gap_statistics(values: Sequence[float]) -> dict[str, Any]:
    """Linear percentiles and signed statistics; empty samples serialize as null."""
    if not values:
        return dict.fromkeys(("mean", "median", "p10", "p90", "min", "max"), None) | {"negative_count": 0}
    array = np.asarray(values, dtype=float)
    return {"mean": float(np.mean(array)), "median": float(np.median(array)),
            "p10": float(np.percentile(array, 10, method="linear")),
            "p90": float(np.percentile(array, 90, method="linear")),
            "min": float(np.min(array)), "max": float(np.max(array)),
            "negative_count": int(np.count_nonzero(array < 0))}


def _sample_summary(samples):
    ahead = [sample.gap_us for sample in samples if sample.host_ahead and sample.exclusion_reason is None]
    exclusions = Counter(sample.exclusion_reason for sample in samples if sample.exclusion_reason is not None)
    return {"sample_count": len(samples), "host_ahead_count": len(ahead),
            "host_bound_excluded_count": exclusions[HOST_BOUND],
            "exclusion_counts": dict(sorted(exclusions.items())), **gap_statistics(ahead)}


def _class_summary(samples):
    return {**_sample_summary(samples),
            "roots": _sample_summary([sample for sample in samples if sample.root]),
            "attention_owned": _sample_summary([sample for sample in samples if sample.attention_owned])}


def _hold_diagnostics(records: Sequence[ReplayRecords]) -> dict[str, Any]:
    grouped = defaultdict(list)
    for record in records:
        intervals = defaultdict(list)
        for row in record.intervals:
            intervals[_step_key(row)].append(row)
        for step in record.steps:
            rows = intervals[_step_key(step)]
            holds = [row for row in rows if row[ACTIVITY] == HOLD_ACTIVITY]
            owned = [row for row in rows if attention_owned(row)]
            end = holds[0][END_US] if holds else None
            grouped[(step[CUDAGRAPH_DISPATCH_KEY][CG_MODE], step[CASE_ID])].append({
                _HOLD_DURATION: holds[0][END_US] - holds[0][START_US] if holds else None,
                _HOLD_SLACK: end - max(row[LAUNCH_END_US] for row in owned) if holds and owned else None,
                _POST_HOLD_ATTENTION: sum(row[LAUNCH_END_US] > end for row in owned) if holds else 0,
                _POST_HOLD_UNOWNED: sum(row[LAUNCH_END_US] > end for row in rows
                               if not attention_owned(row) and row[ACTIVITY] != HOLD_ACTIVITY) if holds else 0,
            })
    result = {}
    for (mode, case), rows in sorted(grouped.items()):
        duration = gap_statistics([row[_HOLD_DURATION] for row in rows if row[_HOLD_DURATION] is not None])
        slack = gap_statistics([row[_HOLD_SLACK] for row in rows if row[_HOLD_SLACK] is not None])
        result.setdefault(mode, {})[case] = {
            _HOLD_STEP_COUNT: len(rows),
            _REALIZED_HOLD_DURATION_US: {key: duration[key] for key in ("min", "median", "max")},
            _HOLD_SLACK_US: {key: slack[key] for key in ("min", "median")},
            _ATTENTION_POST_HOLD_LAUNCH_COUNT: sum(row[_POST_HOLD_ATTENTION] for row in rows),
            _UNOWNED_POST_HOLD_LAUNCH_COUNT: sum(row[_POST_HOLD_UNOWNED] for row in rows),
        }
    return result


def reduce_dsv4_gaps(records: Sequence[ReplayRecords]) -> GapReduction:
    """Use only host-ahead class samples; expose unavailable values without substitution."""
    identity = validate_identities(records)
    samples = activity_gaps(records)
    classes, by_mode, values, reasons = {}, {}, {}, []
    for segment in DSV4_EXECUTION_MODES:
        selected = [sample for sample in samples if sample.segment == segment]
        summary = _class_summary(selected)
        classes[segment] = summary
        by_mode[segment] = {mode: _class_summary([sample for sample in selected if sample.step_mode == mode])
                            for mode in (FULL, PIECEWISE, NONE) if any(sample.step_mode == mode for sample in selected)}
        mean = summary["mean"]
        if summary["host_ahead_count"] == 0:
            reasons.append(f"{segment}: no host-ahead sample")
        elif not math.isfinite(mean) or mean < 0:
            reasons.append(f"{segment}: host-ahead mean must be finite and non-negative, got {mean}")
        else:
            values[segment] = mean
    non_kernel = defaultdict(float)
    for sample in samples:
        if sample.attention_owned and sample.interval[ACTIVITY] != KERNEL:
            non_kernel[sample.engine_mode] += sample.interval[END_US] - sample.interval[START_US]
    diagnostics = {
        HOLD_DIAGNOSTICS: _hold_diagnostics(records),
        "identity": identity, "values_us": values, "reasons": reasons,
        "classes": classes, "classes_by_step_mode": by_mode,
        "none_unowned": _class_summary([sample for sample in samples if sample.step_mode == NONE and not sample.attention_owned and sample.interval[ACTIVITY] != HOLD_ACTIVITY]),
        "owned_non_kernel_time_us_by_engine_mode": {record.engine[ENGINE_CAPTURE][ENGINE_MODE]: non_kernel[record.engine[ENGINE_CAPTURE][ENGINE_MODE]] for record in records},
    }
    return GapReduction(values, identity, diagnostics, tuple(reasons))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_vllm_version_argument(parser)
    parser.add_argument("--raw_files", type=Path, nargs="+", required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--diagnostics_path", type=Path, required=True)
    add_parent_evidence_arguments(
        parser,
        include_expected_nodes=True,
        include_expected_cells=True,
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    allow_unverified = bool(getattr(args, "allow_unverified_runtime", False))
    path = Path(
        build_profiling_output_path(
            output_root=str(args.output_dir),
            profiling_type="other_overhead",
            hardware=args.device,
            model_name=args.model,
            op_name="kernel_gap",
        )
    )
    suppressed = (path, sidecar_path_for(path), args.diagnostics_path)
    ensure_unverified_runtime_output_allowed(
        (args.output_dir, *suppressed),
        allow_unverified_runtime=allow_unverified,
    )
    try:
        replay_records = read_replay_records(args.raw_files)
        raw_specs = [
            RawInputSpec(
                role="replay_raw",
                path=Path(raw_path),
                cell_id=(
                    f"engine:{rec.engine['engine_index']}"
                    if "engine_index" in rec.engine
                    else None
                ),
            )
            for raw_path, rec in zip(args.raw_files, replay_records)
        ]
        inline_engines = [
            dict(rec.engine, _source_path=str(raw_path))
            for raw_path, rec in zip(args.raw_files, replay_records)
        ]
        tp_vals = [rec.engine.get(TARGET_TP) for rec in replay_records if rec.engine.get(TARGET_TP)]
        lineage = validate_offline_lineage(
            vllm_version_label=args.vllm_version,
            op_family="kernel_gap",
            producer_family="kernel_gap",
            executed_provider="dsv4_replay_gaps_reduction",
            raw_inputs=raw_specs,
            device_sku=args.device,
            explicit_parent_evidence=args.parent_evidence,
            inline_engine_records=inline_engines,
            expected_nodes=args.expected_nodes or (),
            expected_cells=args.expected_cells or (),
            tp_size=int(tp_vals[0]) if tp_vals else 1,
        )
    except (ValueError, FileNotFoundError) as exc:
        quarantine_or_raise(
            allow_unverified_runtime=allow_unverified,
            error=exc,
            target_path=path,
            default_stem=path.stem,
            vllm_version_label=args.vllm_version,
            producer_family="kernel_gap",
            op_family="kernel_gap",
            executed_provider="dsv4_replay_gaps_reduction",
            suppressed_production_paths=suppressed,
        )
        return 0

    try:
        reduction = reduce_dsv4_gaps(replay_records)
    except (OSError, ValueError, KeyError, TypeError) as error:
        atomic_write_text(args.diagnostics_path, json.dumps({"reasons": [str(error)]}, indent=2) + "\n")
        print(f"[dsv4_gaps] {error}")
        return 1
    diagnostics_text = json.dumps(reduction.diagnostics, indent=2, allow_nan=False) + "\n"
    if reduction.reasons:
        atomic_write_text(args.diagnostics_path, diagnostics_text)
        for reason in reduction.reasons:
            print(f"[dsv4_gaps] {reason}")
        return 1
    identity = reduction.identity
    tp = identity[TARGET_TP]
    rows = [{EXECUTION_MODE_COLUMN: segment, TENSOR_PARALLEL_COLUMN: tp,
             KERNEL_GAP_US_COLUMN: reduction.values_us[segment],
             NUM_GAPS_COLUMN: reduction.diagnostics["classes"][segment]["host_ahead_count"],
             CHAIN_COLUMN: f"dsv4_graph_replay:{args.model}:tp{tp}", GPU_NAME_COLUMN: identity[DEVICE_NAME],
             DRIVER_VERSION: identity[DRIVER_VERSION], TORCH_VERSION_COLUMN: identity[TORCH_VERSION],
             CUDA_VERSION_COLUMN: identity[TORCH_CUDA]} for segment in DSV4_EXECUTION_MODES]
    publisher = StagedGenerationPublisher(path.parent, "kernel_gap")
    staged_csv = publisher.register_artifact(
        path.name,
        path.name,
        "KERNEL_ONLY",
        flat_path=path,
    )
    pd.DataFrame(rows, columns=CSV_COLUMNS).to_csv(staged_csv, index=False)
    publisher.stage_text(
        args.diagnostics_path.name,
        diagnostics_text,
        logical_name=args.diagnostics_path.name,
        measurement_family="KERNEL_ONLY",
        flat_path=args.diagnostics_path,
    )
    flat_sidecar = sidecar_path_for(path)
    staged_sidecar = publisher.staged_path(flat_sidecar.name)
    provenance_env, written_sidecar = write_offline_provenance_sidecar(
        primary_artifact_path=staged_csv,
        artifact_paths=(staged_csv,),
        lineage=lineage,
        producer_family="kernel_gap",
        op_family="kernel_gap",
        executed_provider="dsv4_replay_gaps_reduction",
        measurement_family="KERNEL_ONLY",
        model_name=args.model,
        v1_sidecar={"model": args.model, "device": args.device, "tp_size": int(tp), "rows": len(rows)},
        sidecar_output_path=staged_sidecar,
    )
    publisher.register_mirror(written_sidecar.name, flat_sidecar)
    publisher.commit(
        provenance=provenance_env,
        expected_cases=tuple(f"{args.model}:tp{tp}:{segment}" for segment in DSV4_EXECUTION_MODES),
    )
    print(f"[dsv4_gaps] wrote {path}: {dict(reduction.values_us)}")
    return 0


__all__ = ["GapReduction", "gap_statistics", "main", "reduce_dsv4_gaps"]

if __name__ == "__main__":
    raise SystemExit(main())
