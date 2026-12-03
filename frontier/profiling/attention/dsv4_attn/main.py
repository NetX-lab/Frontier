"""Command line entry for DeepSeek-V4 attention profiling.

The subcommands match ``attention.dsa.main`` and share the plan arguments, so the plan a
GPU run measures is the plan its dry run printed:

* ``plan``: CPU-only dry run; prints the plan summary and optionally writes
  the full plan as JSON.
* ``run``: measures every case of one engine on the visible GPU and writes raw
  JSON-lines records (GPU worker with vLLM).
* ``aggregate``: CPU-only; turns the raw records of all engines into the
  canonical ``attention.csv`` (CUDA events) and ``attention_kernel_only.csv``
  (kernel-only) tables for eager-chunked plans, or
  ``attention_graph_replay_kernel_only.csv`` with per-scope signed gaps for
  graph-replay plans. All tables carry runtime identity columns.

Example dry run for DeepSeek-V4-Flash on H800. ``--max_kv_tokens_per_lane``
is the native engine's KV block count times the compressed-group block size
(58212 x 256):

    python -m frontier.profiling.attention.dsv4_attn.main --vllm_version v0.28.0 plan \\
        --model_name deepseek-ai/DeepSeek-V4-Flash \\
        --model_config_path data/config/models/deepseek-ai__DeepSeek-V4-Flash.json \\
        --target_tensor_parallel_size 8 --block_size 256 --kv_cache_dtype fp8 \\
        --max_context_len 33024 --max_kv_tokens_per_lane 14902272 \\
        --max_num_seqs 1024 --chunk_budgets 256 512 1024 2048 4096 8192
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

from frontier.profiling.common.version_args import add_vllm_version_argument
from frontier.profiling.common.vllm_compat import check_vllm_version
from frontier.profiling.vllm_adapters import validate_supported_vllm_version

SUPPORTED_VLLM_VERSIONS = ("v0.28.0",)
from frontier.profiling.attention.dsa.main import (
    _PROFILE_METHOD_BY_MEASUREMENT,
    GRAPH_MODE_EAGER,
    _add_plan_arguments,
    _engine_identity_fields,
    _validate_aggregate_lineage,
    _write_aggregate_provenance,
)
from frontier.profiling.common.offline_provenance import (
    add_parent_evidence_arguments,
    quarantine_or_raise,
)
from frontier.profiling.attention.dsa.plan import (
    ENGINE_POLICY_EAGER_CHUNKED,
    ENGINE_POLICY_GRAPH_REPLAY,
    GRAPH_REPLAY_CUDAGRAPH_MODES,
    DsaMeasurementLimits,
    load_hf_config,
)
from frontier.profiling.attention.dsa.rows import KERNEL_ONLY, read_records, write_rows_csv
from frontier.profiling.attention.dsv4_attn.plan import (
    Dsv4ProfilePlan,
    build_dsv4_profile_plan,
)
from frontier.profiling.attention.dsv4_attn.rows import (
    DSV4_ROW_SCHEMA_VERSION,
    build_dsv4_rows,
)
from frontier.profiling.attention.dsv4_attn.replay_records import read_replay_records
from frontier.profiling.attention.dsv4_attn.replay_rows import (
    DSV4_REPLAY_OP_NAME, DSV4_REPLAY_ROW_SCHEMA_VERSION, build_dsv4_replay_rows,
)
from frontier.profiling.common.runtime_identity import (
    RuntimeIdentity,
    file_sha256,
    validate_source_revision_token,
)
from frontier.profiling.common.worker_attestation import (
    ensure_unverified_runtime_output_allowed,
    parse_source_revision_arg,
    run_preflight_version_and_dependency_checks,
    sidecar_path_for,
)
from frontier.provenance import StagedGenerationPublisher, atomic_write_text

_RAW_FILE_PATTERN = "dsv4_raw_e*.jsonl"
_RUNNER_MODULES = {
    ENGINE_POLICY_EAGER_CHUNKED: "frontier.profiling.attention.dsv4_attn.runner",
    ENGINE_POLICY_GRAPH_REPLAY: "frontier.profiling.attention.dsv4_attn.graph_replay_runner",
}


def _add_dsv4_plan_arguments(parser: argparse.ArgumentParser) -> None:
    _add_plan_arguments(parser)
    parser.add_argument(
        "--engine_policy", choices=tuple(_RUNNER_MODULES), default=ENGINE_POLICY_EAGER_CHUNKED,
    )
    parser.add_argument("--pilot_cases", type=Path)
    parser.add_argument("--step_hold_us", type=float, default=0.0)
    parser.add_argument("--cudagraph_mode", choices=GRAPH_REPLAY_CUDAGRAPH_MODES)
    parser.add_argument("--cudagraph_capture_sizes", nargs="+", type=int)
    parser.add_argument(
        "--query_one_context_min", type=int, default=0,
        help="Inclusive cached-context lower bound for --query_one_context_max. "
             "A positive bound uses an unmeasured local seed, not a NIXL first-tail.",
    )
    parser.add_argument(
        "--prefill_prompt_len", type=int,
        help="Exact ordinary prefill prompt length instead of the context grid.",
    )
    parser.add_argument(
        "--kv_cache_dtype",
        required=True,
        help="KV-cache dtype of the target deployment (vLLM --kv-cache-dtype).",
    )
    # By default the reduced engine keeps the fewest leading layers that
    # preserve the native KV-cache groups and tile-schedule planner roles.
    parser.set_defaults(num_layers=None)


def build_plan(args: argparse.Namespace) -> Dsv4ProfilePlan:
    limits = DsaMeasurementLimits(
        max_context_len=args.max_context_len,
        max_kv_tokens_per_lane=args.max_kv_tokens_per_lane,
        max_num_seqs=args.max_num_seqs,
        chunk_budgets=tuple(args.chunk_budgets),
        block_size=args.block_size,
        decode_warmup_steps=args.decode_warmup_steps,
        decode_measured_steps=args.decode_measured_steps,
        prefill_warmup_repeats=args.prefill_warmup_repeats,
        prefill_measured_repeats=args.prefill_measured_repeats,
        step_hold_us=getattr(args, "step_hold_us", 0.0),
        engine_policy=getattr(args, "engine_policy", ENGINE_POLICY_EAGER_CHUNKED),
        cudagraph_mode=getattr(args, "cudagraph_mode", None),
        cudagraph_capture_sizes=tuple(getattr(args, "cudagraph_capture_sizes", None) or ()),
    )
    return build_dsv4_profile_plan(
        model_name=args.model_name,
        hf_config=load_hf_config(args.model_config_path),
        target_tensor_parallel_size=args.target_tensor_parallel_size,
        num_layers=args.num_layers,
        limits=limits,
        kv_cache_dtype=args.kv_cache_dtype,
        query_one_context_min=getattr(args, "query_one_context_min", 0),
        query_one_context_max=getattr(args, "query_one_context_max", None),
        prefill_prompt_len=getattr(args, "prefill_prompt_len", None),
        pilot_cases=(load_hf_config(args.pilot_cases) if getattr(args, "pilot_cases", None) else None),
    )


def _plan_command(args: argparse.Namespace) -> None:
    plan = build_plan(args)
    print(json.dumps(plan.summary(), indent=2))
    if args.output:
        output = Path(args.output)
        atomic_write_text(output, json.dumps(plan.to_json(), indent=2) + "\n")
        print(f"[dsv4] wrote plan {output}")


def _run_command(args: argparse.Namespace) -> None:
    validate_supported_vllm_version(
        args.vllm_version,
        SUPPORTED_VLLM_VERSIONS,
        component="attention.dsv4_attn.main",
    )
    engine_config = Path(args.model_dir) / "config.json"
    if file_sha256(engine_config) != file_sha256(args.model_config_path):
        raise ValueError(
            f"{engine_config} differs from --model_config_path {args.model_config_path}; "
            "the engine must load the configuration the plan was built from"
        )
    plan = build_plan(args)
    allow_unverified = bool(getattr(args, "allow_unverified_runtime", False))
    if not allow_unverified:
        check_vllm_version(args.vllm_version)
    raw_path = Path(args.raw_dir) / f"dsv4_raw_e{args.engine_index}.jsonl"
    capture_path = Path(args.raw_dir) / f"dsv4_capture_e{args.engine_index}.json"
    replay = plan.limits.engine_policy == ENGINE_POLICY_GRAPH_REPLAY
    execution_mode = "graph_replay" if replay else "native"
    executed_provider = "vllm_dsv4_graph_replay" if replay else "vllm_dsv4_eager"
    ensure_unverified_runtime_output_allowed(
        [raw_path, capture_path], allow_unverified_runtime=allow_unverified
    )
    quarantine_path = run_preflight_version_and_dependency_checks(
        allow_unverified_runtime=allow_unverified,
        target_path=raw_path,
        default_stem=raw_path.stem,
        vllm_version_label=args.vllm_version,
        producer_family="dsv4_attention",
        op_family="dsv4_attention",
        execution_mode=execution_mode,
        check_fn=lambda: check_vllm_version(args.vllm_version),
        executed_provider=executed_provider,
        suppressed_production_paths=(raw_path, sidecar_path_for(raw_path), capture_path),
    )
    if quarantine_path is not None:
        return
    runner = importlib.import_module(_RUNNER_MODULES[plan.limits.engine_policy])
    runner.run_engine(
        plan=plan,
        engine_index=args.engine_index,
        model_dir=args.model_dir,
        vocab_size=load_hf_config(args.model_config_path)["vocab_size"],
        seed=args.seed,
        gpu_memory_utilization=args.gpu_memory_utilization,
        expected_attention_backend=args.expected_attention_backend,
        raw_path=raw_path,
        trace_dir=Path(args.trace_dir),
        keep_traces=args.keep_traces,
        case_ids=set(args.case_ids) if args.case_ids else None,
        vllm_version=args.vllm_version,
        allow_unverified_runtime=allow_unverified,
    )


def _aggregate_command(args: argparse.Namespace) -> None:
    from frontier.profiling.common.model_config import ModelConfig
    from frontier.profiling.common.output_paths import build_profile_method_output_path

    plan = build_plan(args)
    raw_paths = sorted(Path(args.raw_dir).glob(_RAW_FILE_PATTERN))
    if not raw_paths:
        raise ValueError(f"No {_RAW_FILE_PATTERN} files under {args.raw_dir}")
    replay = plan.limits.engine_policy == ENGINE_POLICY_GRAPH_REPLAY
    summary_path = Path(args.raw_dir) / "dsv4_aggregate_summary.json"
    allow_unverified = bool(getattr(args, "allow_unverified_runtime", False))
    measurements = (KERNEL_ONLY,) if replay else tuple(_PROFILE_METHOD_BY_MEASUREMENT)
    candidate_targets = [
        build_profile_method_output_path(
            output_root=args.output_root,
            profiling_type="compute",
            hardware=args.device,
            model_name=args.model_name,
            op_name=DSV4_REPLAY_OP_NAME if replay else "attention",
            profile_method=_PROFILE_METHOD_BY_MEASUREMENT[measurement],
        )
        for measurement in measurements
    ]
    suppressed = [
        item
        for path in candidate_targets
        for item in (path, sidecar_path_for(path))
    ] + [summary_path]
    ensure_unverified_runtime_output_allowed(
        [args.output_root, *suppressed],
        allow_unverified_runtime=allow_unverified,
    )

    try:
        if replay:
            records = read_replay_records(raw_paths)
            engines = [record.engine for record in records]
            inline_engines = [{**record.engine, "_source_path": str(record.source)} for record in records]
        else:
            records = read_records(raw_paths)
            engines = [record for record in records if record["kind"] == "engine"]
            inline_engines = [
                {**record, "_source_path": str(raw_path)}
                for raw_path in raw_paths
                for record in read_records([raw_path])
                if record["kind"] == "engine"
            ]
        engine_indices = {engine["engine_index"] for engine in engines}
        missing = {engine.engine_index for engine in plan.engines} - engine_indices
        lineage = _validate_aggregate_lineage(
            args=args,
            plan=plan,
            engines=inline_engines,
            raw_paths=raw_paths,
            op_family="dsv4_attention",
            executed_provider="dsv4_aggregate",
            missing_engines=sorted(missing),
        )
        model_config = ModelConfig.from_model_name(args.model_name)
        identity = RuntimeIdentity(
            **_engine_identity_fields(engines),
            source_revision=args.source_revision,
            model_config_revision=args.model_config_revision,
            model_config_sha256=file_sha256(args.model_config_path),
            schema_version=DSV4_REPLAY_ROW_SCHEMA_VERSION if replay else DSV4_ROW_SCHEMA_VERSION,
            quant_signature=model_config.get_quant_signature(),
            parallel_groups={
                "target_tensor_parallel": plan.shape.target_tensor_parallel_size,
                "engine_tensor_parallel": 1,
            },
            graph_mode=plan.limits.cudagraph_mode if replay else GRAPH_MODE_EAGER,
        )
        rows = ({KERNEL_ONLY: build_dsv4_replay_rows(plan, records)} if replay
                else build_dsv4_rows(plan, records))
    except (ValueError, FileNotFoundError) as exc:
        quarantine_or_raise(
            allow_unverified_runtime=allow_unverified,
            error=exc,
            target_path=candidate_targets[0],
            default_stem="dsv4_attention",
            vllm_version_label=args.vllm_version,
            producer_family="dsv4_attention",
            op_family="dsv4_attention",
            executed_provider="dsv4_aggregate",
            suppressed_production_paths=suppressed,
        )
        return

    written = {}
    written_paths: list[tuple[str, Path]] = []
    for measurement, measurement_rows in rows.items():
        path = build_profile_method_output_path(
            output_root=args.output_root,
            profiling_type="compute",
            hardware=args.device,
            model_name=args.model_name,
            op_name=DSV4_REPLAY_OP_NAME if replay else "attention",
            profile_method=_PROFILE_METHOD_BY_MEASUREMENT[measurement],
        )
        written_paths.append((measurement, path))
    if not written_paths:
        raise ValueError("No DSV4 measurement rows produced for aggregation")
    publisher = StagedGenerationPublisher(written_paths[0][1].parent, "dsv4_attention")
    staged_written_paths: list[tuple[str, Path]] = []
    for measurement, path in written_paths:
        measurement_rows = rows[measurement]
        staged_csv = publisher.register_artifact(
            path.name,
            path.name,
            measurement,
            flat_path=path,
        )
        write_rows_csv(measurement_rows, identity, staged_csv)
        staged_written_paths.append((measurement, staged_csv))
        written[measurement] = {"path": str(path), "rows": len(measurement_rows)}
    emitted_sidecars = _write_aggregate_provenance(
        args=args,
        plan=plan,
        engines=engines,
        written_paths=staged_written_paths,
        identity=identity,
        op_family="dsv4_attention",
        executed_provider="dsv4_aggregate",
        model_config=model_config,
        raw_paths=raw_paths,
        lineage=lineage,
        sidecar_dir=publisher.gen_dir,
    )
    for (_, flat_path), (_, written_sidecar) in zip(written_paths, emitted_sidecars):
        publisher.register_mirror(written_sidecar.name, sidecar_path_for(flat_path))
    publisher.stage_text(
        summary_path.name,
        json.dumps(
            {
                "plan": plan.summary(),
                "identity": identity.to_json(),
                "missing_engines": sorted(missing),
                "outputs": written,
            },
            indent=2,
        )
        + "\n",
        logical_name=summary_path.name,
        measurement_family=written_paths[0][0],
        flat_path=summary_path,
    )
    if lineage.verification_status == "partial":
        publisher.commit_partial(
            provenance=emitted_sidecars[0][0],
            expected_cases=tuple(f"engine_{e.engine_index}" for e in plan.engines),
            observed_cases=tuple(f"engine_{idx}" for idx in sorted(engine_indices)),
        )
    else:
        publisher.commit(
            provenance=emitted_sidecars[0][0],
            expected_cases=tuple(f"{args.model_name}:{m}" for m, _ in written_paths),
        )
    for measurement, path in written_paths:
        print(f"[dsv4] wrote {written[measurement]['rows']} {measurement} rows to {path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_vllm_version_argument(parser, required=True)
    commands = parser.add_subparsers(dest="command", required=True)

    plan = commands.add_parser("plan", help="CPU-only dry run of the measurement plan")
    add_vllm_version_argument(plan, default=argparse.SUPPRESS)
    _add_dsv4_plan_arguments(plan)
    plan.add_argument("--output", help="Write the full plan JSON here.")
    plan.set_defaults(handler=_plan_command)

    run = commands.add_parser("run", help="Measure one engine's cases on the visible GPU")
    add_vllm_version_argument(run, default=argparse.SUPPRESS)
    _add_dsv4_plan_arguments(run)
    run.add_argument("--engine_index", type=int, required=True)
    run.add_argument("--model_dir", required=True, help="Model directory with config.json.")
    run.add_argument("--raw_dir", required=True)
    run.add_argument("--trace_dir", required=True, help="Worker-local profiler trace directory.")
    run.add_argument("--expected_attention_backend", required=True)
    run.add_argument("--gpu_memory_utilization", type=float, required=True)
    run.add_argument("--seed", type=int, required=True)
    run.add_argument("--keep_traces", action="store_true")
    run.add_argument("--case_ids", nargs="+", help="Measure only these planned cases.")
    run.set_defaults(handler=_run_command)

    aggregate = commands.add_parser("aggregate", help="Write the profiling CSVs")
    add_vllm_version_argument(aggregate, default=argparse.SUPPRESS)
    _add_dsv4_plan_arguments(aggregate)
    aggregate.add_argument("--raw_dir", required=True)
    aggregate.add_argument("--output_root", required=True, help="Usually data/profiling/vllm/<version>.")
    aggregate.add_argument("--device", required=True, help="Device directory, e.g. h800.")
    aggregate.add_argument("--source_revision", required=True, type=parse_source_revision_arg)
    aggregate.add_argument("--model_config_revision", required=True)
    aggregate.add_argument(
        "--allow_partial_engines",
        action="store_true",
        help="Aggregate a smoke run that measured only some engines.",
    )
    add_parent_evidence_arguments(
        aggregate,
        include_expected_nodes=True,
        include_expected_cells=True,
    )
    aggregate.set_defaults(handler=_aggregate_command)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.handler(args)


__all__ = ["build_parser", "build_plan", "main"]

if __name__ == "__main__":
    main(sys.argv[1:])
