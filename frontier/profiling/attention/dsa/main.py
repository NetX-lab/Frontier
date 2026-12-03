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
from frontier.profiling.vllm_adapters import validate_supported_vllm_version

SUPPORTED_VLLM_VERSIONS = ("v0.28.0",)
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
from frontier.profiling.common.offline_provenance import (
    OfflineProvenanceError,
    RawInputSpec,
    ValidatedOfflineLineage,
    add_parent_evidence_arguments,
    quarantine_or_raise,
    validate_offline_lineage,
    write_offline_provenance_sidecar,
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
        atomic_write_text(output, json.dumps(plan.to_json(), indent=2) + "\n")
        print(f"[dsa] wrote plan {output}")


def _run_command(args: argparse.Namespace) -> None:
    validate_supported_vllm_version(
        args.vllm_version,
        SUPPORTED_VLLM_VERSIONS,
        component="attention.dsa.main",
    )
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


def _validate_aggregate_lineage(
    *,
    args: argparse.Namespace,
    plan: Any,
    engines: list[dict],
    raw_paths: Sequence[Path],
    op_family: str,
    executed_provider: str,
    missing_engines: Sequence[int] = (),
) -> ValidatedOfflineLineage:
    """Validate raw trace provenance, worker receipts, completeness, and build uniformity."""
    per_file_records: list[RawInputSpec] = []
    tagged_engines: list[dict] = []
    for raw_path in raw_paths:
        file_engines = [rec for rec in read_records([raw_path]) if rec.get("kind") == "engine"]
        engine_rec = file_engines[0] if file_engines else None
        for rec in file_engines:
            tagged_engines.append(
                rec if "_source_path" in rec else {**rec, "_source_path": str(raw_path)}
            )
        node_id = None
        rank = None
        if engine_rec and engine_rec.get("worker_receipts"):
            first_receipt = engine_rec["worker_receipts"][0]
            node_id = first_receipt.get("node_id")
            rank = first_receipt.get("global_rank")
        cell_id = f"engine:{engine_rec['engine_index']}" if engine_rec and "engine_index" in engine_rec else None
        per_file_records.append(
            RawInputSpec(
                role="raw_trace",
                path=Path(raw_path),
                node_id=node_id,
                global_rank=rank,
                cell_id=cell_id,
            )
        )
    if missing_engines and not bool(getattr(args, "allow_partial_engines", False)):
        raise OfflineProvenanceError(f"Raw records lack engines {sorted(missing_engines)}")

    planned_cells = [f"engine:{engine.engine_index}" for engine in plan.engines]
    explicit_cells = list(getattr(args, "expected_cells", None) or ())
    expected_cells = tuple(dict.fromkeys([*planned_cells, *explicit_cells]))
    observed_cells = tuple(
        dict.fromkeys(
            [f"engine:{engine['engine_index']}" for engine in engines if "engine_index" in engine]
        )
    )
    inline_records = (
        engines
        if engines and all("_source_path" in engine for engine in engines)
        else (tagged_engines or engines)
    )
    return validate_offline_lineage(
        vllm_version_label=args.vllm_version,
        op_family=op_family,
        producer_family=op_family,
        executed_provider=executed_provider,
        raw_inputs=per_file_records,
        device_sku=args.device,
        explicit_parent_evidence=getattr(args, "parent_evidence", None),
        inline_engine_records=inline_records,
        expected_nodes=getattr(args, "expected_nodes", None) or (),
        expected_cells=expected_cells,
        observed_cells=observed_cells,
        allow_partial_engines=bool(getattr(args, "allow_partial_engines", False)),
        tp_size=plan.shape.target_tensor_parallel_size,
        source_revision=args.source_revision,
    )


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
    lineage: ValidatedOfflineLineage | None = None,
    sidecar_dir: Path | None = None,
) -> list[tuple[Any, Path]]:
    """Emit validated ``ProvenanceEnvelopeV2`` sidecars for aggregated CSVs."""
    resolved_raw_paths = tuple(
        Path(p) for p in (raw_paths or sorted(Path(args.raw_dir).glob(_RAW_FILE_PATTERN)))
    )
    if lineage is None:
        lineage = _validate_aggregate_lineage(
            args=args,
            plan=plan,
            engines=engines,
            raw_paths=resolved_raw_paths,
            op_family=op_family,
            executed_provider=executed_provider,
        )
    quant_sig = model_config.get_quant_signature()
    config_sha = file_sha256(args.model_config_path)
    all_paths = tuple(path for _, path in written_paths)
    emitted_sidecars: list[tuple[Any, Path]] = []
    for measurement, path in written_paths:
        sidecar_target = (
            sidecar_dir / sidecar_path_for(path).name
            if sidecar_dir is not None
            else None
        )
        provenance_env, written_sidecar = write_offline_provenance_sidecar(
            primary_artifact_path=path,
            artifact_paths=all_paths,
            lineage=lineage,
            producer_family=op_family,
            op_family=op_family,
            executed_provider=executed_provider,
            measurement_family=measurement,
            model_name=args.model_name,
            quant_signature=quant_sig,
            model_config_sha256=config_sha,
            source_revision=args.source_revision,
            v1_sidecar={
                "identity": identity.to_json(),
                "measurement": measurement,
                "raw_engine_worker_receipts": list(lineage.raw_engine_receipts),
            },
            sidecar_output_path=sidecar_target,
        )
        emitted_sidecars.append((provenance_env, written_sidecar))
    return emitted_sidecars


def _aggregate_command(args: argparse.Namespace) -> None:
    from frontier.profiling.common.model_config import ModelConfig
    from frontier.profiling.common.output_paths import build_profile_method_output_path

    plan = build_plan(args)
    require_scope_timing(plan.limits.engine_policy)
    raw_paths = sorted(Path(args.raw_dir).glob(_RAW_FILE_PATTERN))
    if not raw_paths:
        raise ValueError(f"No {_RAW_FILE_PATTERN} files under {args.raw_dir}")
    summary_path = Path(args.raw_dir) / "dsa_aggregate_summary.json"
    allow_unverified = bool(getattr(args, "allow_unverified_runtime", False))
    candidate_targets = [
        build_profile_method_output_path(
            output_root=args.output_root,
            profiling_type="compute",
            hardware=args.device,
            model_name=args.model_name,
            op_name="attention",
            profile_method=_PROFILE_METHOD_BY_MEASUREMENT[measurement],
        )
        for measurement in _PROFILE_METHOD_BY_MEASUREMENT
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
        records = read_records(raw_paths)
        engines = [record for record in records if record["kind"] == "engine"]
        engine_indices = {r["engine_index"] for r in engines}
        missing = {engine.engine_index for engine in plan.engines} - engine_indices
        lineage = _validate_aggregate_lineage(
            args=args,
            plan=plan,
            engines=engines,
            raw_paths=raw_paths,
            op_family="dsa_attention",
            executed_provider="dsa_aggregate",
            missing_engines=sorted(missing),
        )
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
    except (ValueError, FileNotFoundError) as exc:
        quarantine_or_raise(
            allow_unverified_runtime=allow_unverified,
            error=exc,
            target_path=candidate_targets[0],
            default_stem="dsa_attention",
            vllm_version_label=args.vllm_version,
            producer_family="dsa_attention",
            op_family="dsa_attention",
            executed_provider="dsa_aggregate",
            suppressed_production_paths=suppressed,
        )
        return

    written = {}
    written_paths: list[tuple[str, Path]] = []
    for measurement in rows:
        path = build_profile_method_output_path(
            output_root=args.output_root,
            profiling_type="compute",
            hardware=args.device,
            model_name=args.model_name,
            op_name="attention",
            profile_method=_PROFILE_METHOD_BY_MEASUREMENT[measurement],
        )
        written_paths.append((measurement, path))
    if not written_paths:
        raise ValueError("No DSA measurement rows produced for aggregation")
    publisher = StagedGenerationPublisher(written_paths[0][1].parent, "dsa_attention")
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
        op_family="dsa_attention",
        executed_provider="dsa_aggregate",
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
        print(f"[dsa] wrote {written[measurement]['rows']} {measurement} rows to {path}")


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


if __name__ == "__main__":
    main(sys.argv[1:])
