"""Profile complete native Step SWA and sparse-GQA attention layers."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from frontier.profiling.common.version_args import add_vllm_version_argument
from frontier.profiling.common.vllm_compat import check_vllm_version
from frontier.profiling.vllm_adapters import validate_supported_vllm_version

SUPPORTED_VLLM_VERSIONS = ("step-5-preview",)
from frontier.profiling.common.model_config import ModelConfig
from frontier.profiling.attention.step5_attn.inputs import build_profile_inputs, read_profile_inputs
from frontier.profiling.attention.step5_attn.rows import rows_to_dataframe
from frontier.profiling.common.output_paths import build_profile_method_output_path
from frontier.profiling.common.worker_attestation import (
    detect_platform,
    ensure_unverified_runtime_output_allowed,
    run_preflight_version_and_dependency_checks,
    sidecar_path_for,
    validate_worker_payloads_or_quarantine,
    write_unverified_debug_quarantine,
    write_verified_provenance_sidecar,
)
from frontier.provenance import StagedGenerationPublisher, atomic_write_text
from frontier.provenance.contract import LaunchTopology


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_vllm_version_argument(parser, required=True)
    parser.add_argument("--model", default="stepfun-ai/Step-5-Preview")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--device", default="h800")
    parser.add_argument("--tensor-parallel-size", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--max-model-len", type=int, required=True)
    parser.add_argument("--max-num-seqs", type=int,
                        help="Explicit native serving request capacity; defaults to the input grid's maximum width")
    parser.add_argument("--max-num-batched-tokens", type=int,
                        help="Explicit native serving token budget; defaults to max-model-len times request capacity")
    parser.add_argument("--role", choices=("PREFILL", "DECODE"),
                        help="Label independently collected role-specific observations")
    parser.add_argument("--prefill-tokens", nargs="+", type=int, default=[16, 64])
    parser.add_argument("--input-file", type=Path,
                        help="Explicit Step5ProfileInput shapes, instead of the Cartesian grid")
    parser.add_argument("--disable-chunked-prefill", action="store_true")
    parser.add_argument("--prefixes", nargs="+", type=int, default=[0, 512])
    parser.add_argument("--prefill-batches", nargs="+", type=int, default=[1])
    parser.add_argument("--decode-batches", nargs="+", type=int, default=[1])
    parser.add_argument("--decode-contexts", nargs="+", type=int, default=[512, 4104])
    parser.add_argument("--cudagraph-capture-sizes", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--warmup-iterations", type=int, default=3)
    parser.add_argument("--profile-iterations", type=int, default=10)
    parser.add_argument("--max-time-cv", type=float, default=0.05)
    parser.add_argument("--min-timing-window-ms", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not args.dry_run:
        validate_supported_vllm_version(
            args.vllm_version,
            SUPPORTED_VLLM_VERSIONS,
            component="attention.step5_attn.main",
        )
    config = ModelConfig.from_model_name(args.model)
    if args.warmup_iterations < 1 or args.profile_iterations < 2:
        raise ValueError("At least one warmup and two measured iterations are required")
    if not 0 < args.max_time_cv < 1:
        raise ValueError("max-time-cv must lie strictly between zero and one")
    if not math.isfinite(args.min_timing_window_ms) or args.min_timing_window_ms <= 0:
        raise ValueError("min-timing-window-ms must be positive and finite")
    cells = (read_profile_inputs(args.input_file,
                                cudagraph_capture_sizes=args.cudagraph_capture_sizes)
             if args.input_file else build_profile_inputs(
        config, prefill_tokens=args.prefill_tokens, prefixes=args.prefixes,
        prefill_batches=args.prefill_batches, decode_batches=args.decode_batches,
        decode_contexts=args.decode_contexts, cudagraph_capture_sizes=args.cudagraph_capture_sizes,
    ))
    from frontier.attention.step5 import resolve_step5_attention_geometry

    requests = max(c.physical_requests for c in cells)
    max_num_seqs = requests if args.max_num_seqs is None else args.max_num_seqs
    max_num_batched_tokens = (args.max_model_len * max_num_seqs
                             if args.max_num_batched_tokens is None else args.max_num_batched_tokens)
    if max_num_seqs < requests:
        raise ValueError("max-num-seqs must cover every prepared input width")
    if max_num_batched_tokens < max(c.physical_query_rows for c in cells):
        raise ValueError("max-num-batched-tokens must cover every prepared input")
    for cell in cells:
        cell.workload(config, block_size=args.block_size, max_model_len=args.max_model_len)
        resolve_step5_attention_geometry(config, cell.global_layer_id,
                                        tensor_parallel_size=args.tensor_parallel_size)
    if args.dry_run:
        from dataclasses import asdict

        print(json.dumps({"rows": len(cells),
                          "gpu_active_rows": sum(c.graph_mode == "none" for c in cells),
                           "cudagraph_capture_sizes": args.cudagraph_capture_sizes,
                           "enable_chunked_prefill": not args.disable_chunked_prefill,
                           "native_max_num_seqs": max_num_seqs,
                           "native_max_num_batched_tokens": max_num_batched_tokens,
                           "role": args.role,
                          "cells": [asdict(c) for c in cells]}, indent=2))
        return
    output = Path(build_profile_method_output_path(
        output_root=args.output_dir, profiling_type="compute", hardware=args.device,
        model_name=args.model, op_name="step5_attention", profile_method="cuda_event"))
    gpu_active_output = Path(build_profile_method_output_path(
        output_root=args.output_dir, profiling_type="compute", hardware=args.device,
        model_name=args.model, op_name="step5_attention", profile_method="record_function"))
    summary_path = Path(args.output_dir) / "summary.json"
    suppressed_paths = (
        output,
        sidecar_path_for(output),
        gpu_active_output,
        sidecar_path_for(gpu_active_output),
        summary_path,
    )
    allow_unverified = bool(getattr(args, "allow_unverified_runtime", False))
    ensure_unverified_runtime_output_allowed(
        suppressed_paths, allow_unverified_runtime=allow_unverified
    )
    quarantine_path = run_preflight_version_and_dependency_checks(
        allow_unverified_runtime=allow_unverified,
        target_path=output,
        default_stem=output.stem,
        vllm_version_label=args.vllm_version,
        producer_family="step5_attention",
        op_family="step5_attention",
        execution_mode="native",
        check_fn=lambda: check_vllm_version(args.vllm_version),
        executed_provider="vllm_step5_attention",
        suppressed_production_paths=suppressed_paths,
    )
    if quarantine_path is not None:
        return

    from frontier.profiling.attention.step5_attn.vllm_wrapper import VllmStep5AttentionWrapper

    rows = []
    gpu_active_rows = []
    written_rows = 0
    written_gpu_active_rows = 0
    complete = False
    quarantined = False
    published = False
    validated_receipts = ()
    publisher: StagedGenerationPublisher | None = None
    staged_output: Path | None = None
    staged_gpu_active_output: Path | None = None
    topology = LaunchTopology(
        launcher="single_process",
        world_size=1,
        nnodes=1,
        nproc_per_node=1,
        tp_size=max(1, int(args.tensor_parallel_size)),
        logical_tp_emulation=(int(args.tensor_parallel_size) > 1),
    )
    platform = "cuda"

    def _build_summary(is_complete: bool) -> dict:
        return {
            "expected_rows": len(cells),
            "actual_rows": written_rows,
            "complete": is_complete,
            "csv": str(output),
            "gpu_active_csv": str(gpu_active_output),
            "gpu_active_rows": written_gpu_active_rows,
            "expected_gpu_active_rows": sum(c.graph_mode == "none" for c in cells),
            "stable_rows": (
                sum(bool(row["stability_pass"]) for row in rows[:written_rows] if row["graph_mode"] != "none")
                + sum(bool(row["stability_pass"]) for row in gpu_active_rows[:written_gpu_active_rows])
            ),
            "admitted": False,
            "limits": "Development measurements; full-grid qualification and typed admission remain open.",
        }

    try:
        for layer_id, graph_mode in sorted({(c.global_layer_id, c.graph_mode) for c in cells}):
            with VllmStep5AttentionWrapper(
                config=config, model_path=args.model_path, device=args.device,
                tensor_parallel_size=args.tensor_parallel_size, layer_id=layer_id,
                block_size=args.block_size, max_model_len=args.max_model_len,
                max_batch_size=max_num_seqs,
                max_num_batched_tokens=max_num_batched_tokens,
                trace_dir=Path(args.output_dir) / "traces",
                seed=args.seed,
                graph_mode=graph_mode,
                cudagraph_capture_sizes=tuple(args.cudagraph_capture_sizes),
                enable_chunked_prefill=not args.disable_chunked_prefill,
            ) as wrapper:
                import sys

                platform = detect_platform(sys.modules.get("torch"))
                try:
                    receipt_payload = wrapper.attest_runtime(vllm_version=args.vllm_version)
                except Exception as exc:
                    if allow_unverified:
                        write_unverified_debug_quarantine(
                            target_path=output,
                            default_stem=output.stem,
                            vllm_version_label=args.vllm_version,
                            producer_family="step5_attention",
                            op_family="step5_attention",
                            execution_mode="native",
                            executed_provider="vllm_step5_attention",
                            errors=(str(exc),),
                            suppressed_production_paths=suppressed_paths,
                            launch_topology=topology,
                        )
                        quarantined = True
                        return
                    raise
                validated_receipts, qpath = validate_worker_payloads_or_quarantine(
                    [receipt_payload],
                    allow_unverified_runtime=allow_unverified,
                    target_path=output,
                    default_stem=output.stem,
                    vllm_version_label=args.vllm_version,
                    platform=platform,
                    producer_family="step5_attention",
                    op_family="step5_attention",
                    execution_mode="native",
                    launch_topology=topology,
                    executed_provider="vllm_step5_attention",
                    suppressed_production_paths=suppressed_paths,
                    allow_shared_device_uuid=True,
                )
                if qpath is not None:
                    quarantined = True
                    return
                if publisher is None:
                    publisher = StagedGenerationPublisher(output.parent, "step5_attention")
                    staged_output = publisher.staged_path(output.name)
                    staged_gpu_active_output = publisher.staged_path(gpu_active_output.name)
                for cell in (c for c in cells if c.global_layer_id == layer_id and c.graph_mode == graph_mode):
                    result = wrapper.profile(
                        cell, warmup_iterations=args.warmup_iterations,
                        profile_iterations=args.profile_iterations, max_time_cv=args.max_time_cv,
                        min_timing_window_ms=args.min_timing_window_ms)
                    for current in (result.event_row, result.gpu_active_row):
                        if current is not None:
                            if args.role is not None:
                                current["measurement_role"] = args.role
                            current["initial_time_cv"] = current["time_cv"]
                            current["initial_trace_path"] = current["trace_path"]
                            current["initial_time_stats"] = json.dumps(current["time_stats"])
                            current["stability_attempts"] = 1
                    rows.append(result.event_row)
                    if result.gpu_active_row is not None:
                        gpu_active_rows.append(result.gpu_active_row)
                    rows_to_dataframe(rows).to_csv(staged_output, index=False)
                    if gpu_active_rows:
                        rows_to_dataframe(gpu_active_rows, measurement_type="KERNEL_ONLY").to_csv(
                            staged_gpu_active_output, index=False)
                    written_rows = len(rows)
                    written_gpu_active_rows = len(gpu_active_rows)
                    print("STEP5_CELL_DONE", len(rows), cell, flush=True)
        complete = True
        if publisher is not None and validated_receipts:
            summary = _build_summary(True)
            emitted: list[tuple[Path, Path, str]] = []
            if staged_output is not None and staged_output.is_file():
                publisher.register_artifact(
                    output.name,
                    output.name,
                    "CUDA_EVENT",
                    flat_path=output,
                )
                emitted.append((staged_output, output, "CUDA_EVENT"))
            if staged_gpu_active_output is not None and staged_gpu_active_output.is_file():
                publisher.register_artifact(
                    gpu_active_output.name,
                    gpu_active_output.name,
                    "KERNEL_ONLY",
                    flat_path=gpu_active_output,
                )
                emitted.append((staged_gpu_active_output, gpu_active_output, "KERNEL_ONLY"))
            all_staged = tuple(staged for staged, _, _ in emitted)
            primary_family = emitted[0][2] if emitted else "CUDA_EVENT"
            publisher.stage_text(
                summary_path.name,
                json.dumps(summary, indent=2) + "\n",
                logical_name=summary_path.name,
                measurement_family=primary_family,
                flat_path=summary_path,
            )
            commit_provenance = None
            for staged_csv, flat_csv, measurement_family in emitted:
                flat_sidecar = sidecar_path_for(flat_csv)
                staged_sidecar = publisher.staged_path(flat_sidecar.name)
                provenance_env, written_sidecar = write_verified_provenance_sidecar(
                    primary_artifact_path=staged_csv,
                    artifact_paths=all_staged,
                    vllm_version_label=args.vllm_version,
                    platform=platform,
                    op_family="step5_attention",
                    producer_family="step5_attention",
                    execution_mode="native",
                    measurement_family=measurement_family,
                    launch_topology=topology,
                    participant_receipts=validated_receipts,
                    device_sku=args.device,
                    model_name=args.model,
                    verification_status="development_only",
                    allow_shared_device_uuid=True,
                    v1_sidecar={
                        "model_name": args.model,
                        "device": args.device,
                        "admitted": False,
                        "measurement_type": measurement_family,
                    },
                    sidecar_output_path=staged_sidecar,
                )
                publisher.register_mirror(written_sidecar.name, flat_sidecar)
                if commit_provenance is None:
                    commit_provenance = provenance_env
            publisher.commit(
                provenance=commit_provenance,
                expected_cases=tuple(
                    f"{args.model}:cell_{idx}:{c.global_layer_id}:{c.graph_mode}"
                    for idx, c in enumerate(cells)
                )
                or (f"{args.model}:step5_attention",),
                admitted=False,
            )
            published = True
            print("STEP5_SUMMARY", json.dumps(summary), flush=True)
    finally:
        if not quarantined and not published:
            summary = _build_summary(False)
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(summary_path, json.dumps(summary, indent=2) + "\n")
            print("STEP5_SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
