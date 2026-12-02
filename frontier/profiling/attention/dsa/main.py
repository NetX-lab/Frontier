"""Command line entry for DSA attention profiling.

Three subcommands share the plan arguments, so the plan a GPU run measures is
the plan its dry run printed:

* ``plan``: CPU-only dry run; prints the plan summary and optionally writes
  the full plan as JSON.
* ``run``: measures every case of one engine on the visible GPU and writes raw
  JSON-lines records (GPU worker with vLLM).
* ``aggregate``: CPU-only; turns the raw records of all engines into the
  canonical ``attention.csv`` (CUDA events) and ``attention_kernel_only.csv``
  (kernel-only) tables with runtime identity columns.

``native_defaults`` supports planning and constructor configuration only;
native compiled/graph scope timing collection and aggregation are not qualified.

For DeepSeek-V4-Flash attention profiling, use
``frontier.profiling.attention.dsv4_attn.main``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from frontier.profiling.common.version_args import add_vllm_version_argument
from frontier.profiling.common.vllm_compat import check_vllm_version
from frontier.profiling.attention.dsa.plan import (
    ENGINE_POLICY_EAGER_CHUNKED,
    ENGINE_POLICY_NATIVE_DEFAULTS,
    DsaMeasurementLimits,
    DsaProfilePlan,
    build_dsa_profile_plan,
    load_hf_config,
    require_scope_timing,
)
from frontier.profiling.attention.dsa.rows import (
    CUDA_EVENT,
    DSA_ROW_SCHEMA_VERSION,
    KERNEL_ONLY,
    build_dsa_rows,
    read_records,
    write_rows_csv,
)
from frontier.profiling.common.runtime_identity import (
    RuntimeIdentity,
    file_sha256,
    validate_source_revision_token,
)
from frontier.profiling.common.worker_attestation import (
    attest_worker_runtime,
    build_single_process_topology,
    ensure_unverified_runtime_output_allowed,
    parse_source_revision_arg,
    run_preflight_version_and_dependency_checks,
    sidecar_path_for,
    write_verified_provenance_sidecar,
)
from frontier.provenance.contract import DeclaredInstrumentation, ParticipantReceipt, validate_participant_receipts

GRAPH_MODE_EAGER = "eager"
_PROFILE_METHOD_BY_MEASUREMENT = {CUDA_EVENT: "cuda_event", KERNEL_ONLY: "record_function"}
_RAW_FILE_PATTERN = "dsa_raw_e*.jsonl"


def _add_plan_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model_name", required=True)
    parser.add_argument(
        "--model_config_path",
        required=True,
        help="Native HF config.json of the model; the reduced engine shrinks it.",
    )
    parser.add_argument("--target_tensor_parallel_size", type=int, required=True)
    parser.add_argument("--block_size", type=int, required=True)
    parser.add_argument(
        "--max_context_len",
        type=int,
        required=True,
        help="Largest prompt plus output length of the target workloads; engine max_model_len.",
    )
    parser.add_argument(
        "--max_kv_tokens_per_lane",
        type=int,
        required=True,
        help="KV-cache token capacity of one target attention DP lane.",
    )
    parser.add_argument("--max_num_seqs", type=int, required=True)
    parser.add_argument(
        "--chunk_budgets",
        type=int,
        nargs="+",
        required=True,
        help="Prefill chunk budgets (max_num_batched_tokens); one engine each.",
    )
    parser.add_argument(
        "--num_layers",
        type=int,
        default=8,
        help="Leading decoder layers kept in the reduced engine.",
    )
    parser.add_argument("--decode_warmup_steps", type=int, default=2)
    parser.add_argument("--decode_measured_steps", type=int, default=8)
    parser.add_argument("--prefill_warmup_repeats", type=int, default=1)
    parser.add_argument("--prefill_measured_repeats", type=int, default=3)
    parser.add_argument(
        "--query_one_context_max", type=int,
        help=("Plan regular one-token serving queries through this inclusive cached "
              "context (starting at 0 unless the ordinary CLI sets a lower endpoint), "
              "on one reduced-model engine. "
              "These requests write valid KV slots; they do not measure DP dummy "
              "forwards or graph-padded capture widths."),
    )


def _add_ordinary_plan_arguments(parser: argparse.ArgumentParser) -> None:
    """Keep native planning options out of the shared FULL dummy CLI."""
    parser.add_argument(
        "--engine_policy", default=ENGINE_POLICY_EAGER_CHUNKED,
        choices=(ENGINE_POLICY_EAGER_CHUNKED, ENGINE_POLICY_NATIVE_DEFAULTS),
        help="native_defaults supports planning only; compiled scope timing is pending.",
    )
    parser.add_argument(
        "--prefill_prompt_len", type=int,
        help="Exact context-zero prefill length, independent of engine max_model_len.",
    )
    parser.add_argument(
        "--query_one_context_min", type=int, default=0,
        help=("Inclusive cached-context lower endpoint. A positive window uses an "
              "ordinary local decode seed, not the real remote-prefill tail phase."),
    )


def build_plan(args: argparse.Namespace) -> DsaProfilePlan:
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
        engine_policy=getattr(args, "engine_policy", ENGINE_POLICY_EAGER_CHUNKED),
    )
    return build_dsa_profile_plan(
        model_name=args.model_name,
        hf_config=load_hf_config(args.model_config_path),
        target_tensor_parallel_size=args.target_tensor_parallel_size,
        num_layers=args.num_layers,
        limits=limits,
        query_one_context_max=args.query_one_context_max,
        query_one_context_min=getattr(args, "query_one_context_min", 0),
        prefill_prompt_len=getattr(args, "prefill_prompt_len", None),
    )


def _plan_command(args: argparse.Namespace) -> None:
    plan = build_plan(args)
    print(json.dumps(plan.summary(), indent=2))
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(plan.to_json(), indent=2) + "\n", encoding="utf-8")
        print(f"[dsa] wrote plan {output}")


def _run_command(args: argparse.Namespace) -> None:
    plan = build_plan(args)
    require_scope_timing(plan.limits.engine_policy)
    engine_config = Path(args.model_dir) / "config.json"
    if file_sha256(engine_config) != file_sha256(args.model_config_path):
        raise ValueError(
            f"{engine_config} differs from --model_config_path {args.model_config_path}; "
            "the engine must load the configuration the plan was built from"
        )
    allow_unverified = bool(getattr(args, "allow_unverified_runtime", False))
    if not allow_unverified:
        check_vllm_version(args.vllm_version)
    raw_path = Path(args.raw_dir) / f"dsa_raw_e{args.engine_index}.jsonl"
    ensure_unverified_runtime_output_allowed(
        [raw_path], allow_unverified_runtime=allow_unverified
    )
    quarantine_path = run_preflight_version_and_dependency_checks(
        allow_unverified_runtime=allow_unverified,
        target_path=raw_path,
        default_stem=raw_path.stem,
        vllm_version_label=args.vllm_version,
        producer_family="dsa_attention",
        op_family="dsa_attention",
        execution_mode="native",
        check_fn=lambda: check_vllm_version(args.vllm_version),
        executed_provider="vllm_dsa_native",
        suppressed_production_paths=(raw_path, sidecar_path_for(raw_path)),
    )
    if quarantine_path is not None:
        return
    from frontier.profiling.attention.dsa.vllm_runner import run_engine

    run_engine(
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


def _engine_identity_fields(records: list[dict]) -> dict:
    engines = [record for record in records if record["kind"] == "engine"]
    if not engines:
        raise ValueError("Raw records contain no engine record")
    fields = {}
    for name in ("runtime_versions", "device_name", "device_capability"):
        values = {json.dumps(engine[name], sort_keys=True) for engine in engines}
        if len(values) != 1:
            raise ValueError(f"Engines disagree on {name}: {sorted(values)}")
        fields[name] = engines[0][name]
    return fields


def _write_aggregate_provenance(
    *,
    args: argparse.Namespace,
    plan: Any,
    engines: list[dict],
    written_paths: list[tuple[str, Path]],
    identity: RuntimeIdentity,
    op_family: str,
    executed_provider: str,
    model_config: Any,
    raw_paths: list[Path] | tuple[Path, ...] = (),
) -> None:
    """Validate any raw engine worker receipts and emit sidecars for aggregated CSVs."""
    from frontier.provenance.envelope import ReplayParentRef

    allow_unverified = bool(getattr(args, "allow_unverified_runtime", False))
    target_paths = [path for _, path in written_paths]
    ensure_unverified_runtime_output_allowed(
        target_paths, allow_unverified_runtime=allow_unverified
    )
    resolved_raw_paths = tuple(
        Path(p) for p in (raw_paths or sorted(Path(args.raw_dir).glob(_RAW_FILE_PATTERN)))
    )
    raw_receipts = []
    engines_with_receipts = [engine for engine in engines if "worker_receipts" in engine]
    shared_installed_vllm: str | None = None
    if engines_with_receipts:
        if len(engines_with_receipts) != len(engines):
            raise ValueError(
                "Inconsistent raw engine records: some engines lack worker_receipts"
            )
        for engine in engines_with_receipts:
            parsed = tuple(
                ParticipantReceipt.from_dict(item) for item in engine["worker_receipts"]
            )
            topo_raw = engine.get("launch_topology")
            if topo_raw:
                from frontier.provenance.contract import LaunchTopology

                topo = LaunchTopology.from_dict(topo_raw)
                validate_participant_receipts(
                    parsed,
                    topology=topo,
                    allow_shared_device_uuid=(topo.world_size == 1),
                )
            raw_receipts.append([r.to_dict() for r in parsed])
        if raw_receipts and raw_receipts[0]:
            shared_installed_vllm = raw_receipts[0][0]["installed_vllm_version"]
    offline_versions = {"vllm": shared_installed_vllm} if shared_installed_vllm else None
    offline_receipt = attest_worker_runtime(
        vllm_version_label=args.vllm_version,
        op_family=op_family,
        mode="offline_replay",
        executed_provider=executed_provider,
        declared_instrumentation=DeclaredInstrumentation(kind="none"),
        worker_kind="cpu_offline",
        global_rank=0,
        local_rank=0,
        platform="cpu",
        runtime_versions=offline_versions,
    )
    replay_parents: list[ReplayParentRef] = []
    for raw_path in resolved_raw_paths:
        raw_engines = [
            rec
            for rec in read_records([raw_path])
            if rec.get("kind") == "engine" and rec.get("worker_receipts")
        ]
        if raw_engines:
            parent_receipt = ParticipantReceipt.from_dict(raw_engines[0]["worker_receipts"][0])
            replay_parents.append(
                ReplayParentRef(
                    role="raw_trace",
                    path=str(raw_path),
                    sha256=file_sha256(raw_path),
                    vllm_version_label=parent_receipt.vllm_version_label,
                    installed_vllm_version=parent_receipt.installed_vllm_version,
                    verification_status="verified",
                    runtime_fingerprint=parent_receipt.runtime_fingerprint,
                    node_id=parent_receipt.node_id,
                    global_rank=parent_receipt.global_rank,
                )
            )
        else:
            replay_parents.append(
                ReplayParentRef(
                    role="raw_trace",
                    path=str(raw_path),
                    sha256=file_sha256(raw_path),
                    vllm_version_label=offline_receipt.vllm_version_label,
                    installed_vllm_version=offline_receipt.installed_vllm_version,
                    verification_status="verified",
                )
            )
    topology = build_single_process_topology(
        tp_size=plan.shape.target_tensor_parallel_size,
        launcher="cpu_offline",
    )
    quant_sig = model_config.get_quant_signature()
    config_sha = file_sha256(args.model_config_path)
    all_paths = tuple(path for _, path in written_paths)
    for measurement, path in written_paths:
        write_verified_provenance_sidecar(
            primary_artifact_path=path,
            artifact_paths=all_paths,
            vllm_version_label=args.vllm_version,
            platform="cpu",
            op_family=op_family,
            producer_family=op_family,
            execution_mode="offline_replay",
            measurement_family=measurement,
            launch_topology=topology,
            participant_receipts=(offline_receipt,),
            device_sku=args.device,
            model_name=args.model_name,
            quant_signature=quant_sig,
            model_config_sha256=config_sha,
            source_revision=args.source_revision,
            is_offline_reduced=True,
            replay_parents=tuple(replay_parents),
            allow_shared_device_uuid=True,
            v1_sidecar={
                "identity": identity.to_json(),
                "measurement": measurement,
                "raw_engine_worker_receipts": raw_receipts,
            },
        )


def _aggregate_command(args: argparse.Namespace) -> None:
    from frontier.profiling.common.model_config import ModelConfig
    from frontier.profiling.common.output_paths import build_profile_method_output_path

    plan = build_plan(args)
    require_scope_timing(plan.limits.engine_policy)
    raw_paths = sorted(Path(args.raw_dir).glob(_RAW_FILE_PATTERN))
    if not raw_paths:
        raise ValueError(f"No {_RAW_FILE_PATTERN} files under {args.raw_dir}")
    records = read_records(raw_paths)
    engines = [record for record in records if record["kind"] == "engine"]
    engine_indices = {r["engine_index"] for r in engines}
    missing = {engine.engine_index for engine in plan.engines} - engine_indices
    if missing and not args.allow_partial_engines:
        raise ValueError(f"Raw records lack engines {sorted(missing)}")
    model_config = ModelConfig.from_model_name(args.model_name)
    identity = RuntimeIdentity(
        **_engine_identity_fields(records),
        source_revision=args.source_revision,
        model_config_revision=args.model_config_revision,
        model_config_sha256=file_sha256(args.model_config_path),
        schema_version=DSA_ROW_SCHEMA_VERSION,
        quant_signature=model_config.get_quant_signature(),
        parallel_groups={
            "target_tensor_parallel": plan.shape.target_tensor_parallel_size,
            "engine_tensor_parallel": 1,
        },
        graph_mode=GRAPH_MODE_EAGER,
    )
    rows = build_dsa_rows(plan, records)
    written = {}
    written_paths: list[tuple[str, Path]] = []
    for measurement, measurement_rows in rows.items():
        path = build_profile_method_output_path(
            output_root=args.output_root,
            profiling_type="compute",
            hardware=args.device,
            model_name=args.model_name,
            op_name="attention",
            profile_method=_PROFILE_METHOD_BY_MEASUREMENT[measurement],
        )
        written_paths.append((measurement, path))
    allow_unverified = bool(getattr(args, "allow_unverified_runtime", False))
    ensure_unverified_runtime_output_allowed(
        [path for _, path in written_paths] + [Path(args.raw_dir) / "dsa_aggregate_summary.json"],
        allow_unverified_runtime=allow_unverified,
    )
    for measurement, path in written_paths:
        measurement_rows = rows[measurement]
        write_rows_csv(measurement_rows, identity, path)
        written[measurement] = {"path": str(path), "rows": len(measurement_rows)}
        print(f"[dsa] wrote {len(measurement_rows)} {measurement} rows to {path}")
    _write_aggregate_provenance(
        args=args,
        plan=plan,
        engines=engines,
        written_paths=written_paths,
        identity=identity,
        op_family="dsa_attention",
        executed_provider="dsa_aggregate",
        model_config=model_config,
        raw_paths=raw_paths,
    )
    summary_path = Path(args.raw_dir) / "dsa_aggregate_summary.json"
    summary_path.write_text(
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
        encoding="utf-8",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_vllm_version_argument(parser, required=True)
    commands = parser.add_subparsers(dest="command", required=True)

    plan = commands.add_parser("plan", help="CPU-only dry run of the measurement plan")
    add_vllm_version_argument(plan, default=argparse.SUPPRESS)
    _add_plan_arguments(plan)
    _add_ordinary_plan_arguments(plan)
    plan.add_argument("--output", help="Write the full plan JSON here.")
    plan.set_defaults(handler=_plan_command)

    run = commands.add_parser("run", help="Measure one engine's cases on the visible GPU")
    add_vllm_version_argument(run, default=argparse.SUPPRESS)
    _add_plan_arguments(run)
    _add_ordinary_plan_arguments(run)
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
    _add_plan_arguments(aggregate)
    _add_ordinary_plan_arguments(aggregate)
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
    aggregate.set_defaults(handler=_aggregate_command)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main(sys.argv[1:])
