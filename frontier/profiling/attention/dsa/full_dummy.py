"""Measure DSA scope CUDA-event wall time inside native whole-model FULL replay.

This output is intentionally separate from regular serving tables. CUDA events
are captured as external graph nodes; Python module hooks do not run on replay.
Kernel-only attribution is not inferred from these event intervals.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

from frontier.profiling.common.version_args import add_vllm_version_argument
from frontier.profiling.common.vllm_compat import check_vllm_version
from frontier.profiling.vllm_adapters import validate_supported_vllm_version

SUPPORTED_VLLM_VERSIONS = ("v0.28.0",)
from frontier.profiling.attention.dsa import vllm_runner as runner
from frontier.profiling.attention.dsa.main import _add_plan_arguments, build_plan
from frontier.profiling.attention.dsa.plan import INDEXER_SCOPE, MLA_SCOPE
from frontier.profiling.common.runtime_identity import (
    RuntimeIdentity,
    collect_device_identity,
    collect_runtime_versions,
    file_sha256,
    validate_source_revision_token,
)
from frontier.profiling.common.worker_attestation import (
    attest_worker_runtime,
    collect_rpc_worker_receipts,
    detect_platform,
    ensure_unverified_runtime_output_allowed,
    parse_source_revision_arg,
    resolve_torch_rpc_worker_ranks,
    run_preflight_version_and_dependency_checks,
    sidecar_path_for,
    validate_collected_receipts_or_quarantine,
    write_unverified_debug_quarantine,
    write_verified_provenance_sidecar,
)
from frontier.provenance import StagedGenerationPublisher
from frontier.provenance.contract import DeclaredInstrumentation, LaunchTopology

SCHEMA = "dsa_full_dummy.v1"


def capture_sizes(values: list[int], max_seqs: int) -> tuple[int, ...]:
    """FULL_DECODE_ONLY only captures uniform query-one widths up to max_seqs."""
    if (not values or any(type(n) is not int or n <= 0 for n in values)
            or len(set(values)) != len(values) or max(values) > max_seqs):
        raise ValueError("Capture sizes must be unique positive ints <= max_num_seqs")
    return tuple(sorted(values))


def dummy_witness(runner_: Any, kwargs: dict, metadata: dict) -> dict:
    """Read native input buffers outside capture, after metadata construction."""
    width = kwargs["num_tokens_padded"]
    if kwargs["num_tokens"] != 1 or kwargs["num_reqs"] != width:
        raise ValueError("FULL dummy replay must have one actual query and padded requests")
    slots = {str(k): value.cpu().tolist() for k, value in kwargs["slot_mappings"].items()}
    seq_lens = runner_.optimistic_seq_lens_cpu[:width].tolist()
    query_starts = runner_.query_start_loc.np[:width + 1].tolist()
    if (not slots or any(v != [-1] * width for v in slots.values())
            or seq_lens != [1] + [0] * (width - 1)
            or query_starts != [0] + [1] * width):
        raise ValueError("Native FULL dummy slot/sequence/query padding witness disagrees")
    return {"capture_width": width, "actual_query_tokens": 1,
            "actual_requests": 1, "cached_context_tokens": 0,
            "slot_mappings": slots, "seq_lens": seq_lens,
            "query_start_loc": query_starts,
            "metadata": {name: runner._scalar_fields(value, runner._MLA_METADATA_FIELDS
                         + runner._INDEXER_METADATA_FIELDS) for name, value in metadata.items()}}


class _FullDummyState(runner._WorkerState):
    def __init__(self, torch_module: Any) -> None:
        super().__init__(0, torch_module)
        self.events: dict[int, dict[tuple[int, str], tuple[Any, Any]]] = {}
        self.hook_calls = 0

    def capture_metadata(self, key, read) -> None:
        # Metadata is recorded by the runner before entering the model graph.
        pass

    def timed_call(self, layer_id, scope, function, args, kwargs, annotate=True):
        self.hook_calls += 1
        if not self.torch.cuda.is_current_stream_capturing():
            return function(*args, **kwargs)
        from vllm.forward_context import get_forward_context

        width = get_forward_context().batch_descriptor.num_tokens
        key = layer_id, scope
        events = self.events.setdefault(width, {})
        if key in events:
            raise ValueError(f"Duplicate captured DSA scope {width}/{key}")
        start = self.torch.cuda.Event(enable_timing=True, external=True)
        end = self.torch.cuda.Event(enable_timing=True, external=True)
        start.record()
        result = function(*args, **kwargs)
        end.record()
        events[key] = start, end
        return result


def measure_worker(worker: Any, plan, sizes: tuple[int, ...], warmup: int, repeats: int,
                   expected_backend: str, vllm_version: str | None = None):
    import torch
    from vllm.compilation.cuda_graph import CUDAGraphWrapper
    from vllm.config import CUDAGraphMode

    worker_receipt = None
    if vllm_version is not None:
        _, global_rank, local_rank, resolved_worker_kind = resolve_torch_rpc_worker_ranks(
            worker, torch
        )
        worker_receipt = attest_worker_runtime(
            vllm_version_label=vllm_version,
            op_family="dsa_attention",
            mode="standalone",
            executed_provider="vllm_dsa_full_dummy",
            declared_instrumentation=DeclaredInstrumentation(
                kind="module_hooks",
                hooks=("install_dsa_hooks",),
            ),
            standalone_stamp="standalone_dsa_full_dummy",
            worker_kind=resolved_worker_kind,
            global_rank=global_rank,
            local_rank=local_rank,
            torch_module=torch,
        )

    model_runner = worker.model_runner
    if (not isinstance(model_runner.model, CUDAGraphWrapper)
            or model_runner.uniform_decode_query_len != 1):
        raise ValueError("Expected native whole-model CUDAGraphWrapper without speculation")
    variants = {layer.global_layer_id: layer.attention_variant for layer in plan.shape.layers}
    inventory = runner.install_dsa_hooks(worker, 0, variants)
    if inventory["attention_backend"] != expected_backend:
        raise ValueError("Native attention backend differs from the requested backend")
    state = _FullDummyState(torch)
    runner._STATE = state
    model_runner.model.clear_graphs()
    # Native capture owns its stream, warmups, dispatcher keys and graph pool.
    with torch.inference_mode():
        model_runner.capture_model()
    if set(state.events) != set(sizes):
        raise ValueError(f"Captured widths {sorted(state.events)} differ from requested {sizes}")
    expected = {(layer.global_layer_id, scope) for layer in plan.shape.layers
                for scope in ((INDEXER_SCOPE, MLA_SCOPE) if layer.indexer_executed else (MLA_SCOPE,))}
    if any(set(events) != expected for events in state.events.values()):
        raise ValueError("Capture did not execute exactly the planned DSA scopes")
    determine = model_runner._determine_batch_execution_and_padding
    build_metadata = model_runner._build_attention_metadata
    records = []
    with torch.inference_mode():
        for width in sizes:
            mode, descriptor = model_runner.cudagraph_dispatcher.dispatch(width, uniform_decode=True)
            if mode != CUDAGraphMode.FULL or descriptor.num_tokens != width:
                raise ValueError(f"Native dispatcher has no exact FULL capture key for {width}")
            entry = model_runner.model.concrete_cudagraph_entries[descriptor]
            if entry.cudagraph is None:
                raise ValueError(f"Native key {descriptor} has no captured graph")
            witnesses = []

            def padded(**kwargs):
                result = determine(**kwargs)
                if kwargs["num_tokens"] != 1:
                    raise ValueError("Only the native actual-query-one dummy is supported")
                # A single GPU has no peer DP maximum. Substitute only the native
                # dispatcher result; all dummy buffers/metadata remain native.
                return mode, descriptor, False, result[3], result[4]

            def metadata(*args, **kwargs):
                result = build_metadata(*args, **kwargs)
                witnesses.append(dummy_witness(model_runner, kwargs, result[0]))
                return result

            with (patch.object(model_runner, "_determine_batch_execution_and_padding", padded),
                  patch.object(model_runner, "_build_attention_metadata", metadata)):
                for repeat in range(warmup + repeats):
                    before = state.hook_calls
                    witness_count = len(witnesses)
                    graph = entry.cudagraph
                    model_runner._dummy_run(1, cudagraph_runtime_mode=CUDAGraphMode.FULL,
                                            uniform_decode=True, allow_microbatching=False,
                                            skip_eplb=True)
                    torch.cuda.synchronize()
                    if state.hook_calls != before or entry.cudagraph is not graph:
                        raise ValueError("FULL replay unexpectedly executed Python scopes or recaptured")
                    if len(witnesses) != witness_count + 1:
                        raise ValueError("FULL replay did not restage native attention metadata")
                    if repeat < warmup:
                        continue
                    for (layer_id, scope), (start, end) in sorted(state.events[width].items()):
                        elapsed = start.elapsed_time(end)
                        if not math.isfinite(elapsed) or elapsed < 0:
                            raise ValueError(f"Invalid replay CUDA-event time {elapsed}")
                        records.append({"schema_version": SCHEMA, "measurement_type": "CUDA_EVENT",
                                        "execution_kind": "full_dummy", "graph_mode": "FULL",
                                        "global_layer_id": layer_id, "attention_variant": variants[layer_id],
                                        "scope": scope, "repeat": repeat - warmup,
                                        "time_ms": elapsed,
                                        "witness": witnesses[-1]})
    result_payload = {
        "inventory": inventory,
        "records": records,
        "kv_cache_dtype": str(model_runner.vllm_config.cache_config.cache_dtype),
        "resolved_capture_sizes": sorted(state.events),
        "runtime_versions": collect_runtime_versions(),
        "device": collect_device_identity(),
    }
    if worker_receipt is not None:
        result_payload["worker_receipt"] = worker_receipt.to_dict()
    return result_payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_vllm_version_argument(parser, required=True)
    parser.add_argument("command", choices=("plan", "run"))
    _add_plan_arguments(parser)
    parser.add_argument("--capture_sizes", required=True, type=int, nargs="+")
    parser.add_argument("--output", required=True)
    parser.add_argument("--model_dir")
    parser.add_argument("--gpu_memory_utilization", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--source_revision", required=True, type=parse_source_revision_arg)
    parser.add_argument("--model_config_revision", required=True)
    parser.add_argument("--expected_attention_backend", required=True)
    args = parser.parse_args(argv)
    plan = build_plan(args)
    sizes = capture_sizes(args.capture_sizes, args.max_num_seqs)
    if args.query_one_context_max is not None:
        parser.error("Regular query-one serving plans cannot measure FULL dummy replay")
    payload = {"schema_version": SCHEMA, "native_revision": args.source_revision,
               "model_config_revision": args.model_config_revision,
               "model_config_sha256": file_sha256(args.model_config_path),
               "plan": plan.to_json(), "capture_sizes": sizes,
               "measurement_type": "CUDA_EVENT", "kernel_only_qualified": False,
               "consumer_admission": False, "gpu_execution_observed": False}
    output = Path(args.output)
    allow_unverified = bool(getattr(args, "allow_unverified_runtime", False))
    suppressed_paths = (output, sidecar_path_for(output))
    if args.command == "run":
        validate_supported_vllm_version(
            args.vllm_version,
            SUPPORTED_VLLM_VERSIONS,
            component="attention.dsa.full_dummy",
        )
        ensure_unverified_runtime_output_allowed(
            suppressed_paths, allow_unverified_runtime=allow_unverified
        )
        quarantine_path = run_preflight_version_and_dependency_checks(
            allow_unverified_runtime=allow_unverified,
            target_path=output,
            default_stem=output.stem,
            vllm_version_label=args.vllm_version,
            producer_family="dsa_attention",
            op_family="dsa_attention",
            execution_mode="standalone",
            check_fn=lambda: check_vllm_version(args.vllm_version),
            executed_provider="vllm_dsa_full_dummy",
            suppressed_production_paths=suppressed_paths,
        )
        if quarantine_path is not None:
            return
        if None in (args.model_dir, args.gpu_memory_utilization, args.seed):
            parser.error("run requires --model_dir, --gpu_memory_utilization and --seed")
        if file_sha256(Path(args.model_dir) / "config.json") != payload["model_config_sha256"]:
            raise ValueError("Engine model config differs from the planned config")
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        import torch
        from vllm import LLM
        from vllm.config import CompilationMode, CUDAGraphMode

        llm = LLM(model=args.model_dir, load_format="dummy", skip_tokenizer_init=True,
                  hf_overrides=dict(plan.hf_overrides), tensor_parallel_size=1,
                  dtype=plan.shape.dtype, enforce_eager=False,
                  enable_prefix_caching=False, enable_chunked_prefill=False,
                  async_scheduling=False, max_num_batched_tokens=args.max_context_len,
                  max_num_seqs=args.max_num_seqs, max_model_len=args.max_context_len,
                  block_size=args.block_size, gpu_memory_utilization=args.gpu_memory_utilization,
                  seed=args.seed, compilation_config={"mode": CompilationMode.NONE,
                    "cudagraph_mode": CUDAGraphMode.FULL_DECODE_ONLY,
                    "cudagraph_capture_sizes": list(sizes)})
        try:
            rpc_results = llm.collective_rpc(
                measure_worker,
                args=(
                    plan,
                    sizes,
                    args.decode_warmup_steps,
                    args.decode_measured_steps,
                    args.expected_attention_backend,
                    args.vllm_version,
                ),
            )
            cleaned_results, receipts = collect_rpc_worker_receipts(
                rpc_results, expected_world_size=len(rpc_results)
            )
            world_size = len(rpc_results)
            topology = LaunchTopology(
                launcher="ray" if world_size > 1 else "single_process",
                world_size=world_size,
                nnodes=1,
                nproc_per_node=world_size,
                tp_size=plan.shape.target_tensor_parallel_size,
                logical_tp_emulation=(
                    plan.shape.target_tensor_parallel_size > 1 and world_size == 1
                ),
            )
        except Exception as exc:
            if allow_unverified:
                write_unverified_debug_quarantine(
                    target_path=output,
                    default_stem=output.stem,
                    vllm_version_label=args.vllm_version,
                    producer_family="dsa_attention",
                    op_family="dsa_attention",
                    execution_mode="standalone",
                    executed_provider="vllm_dsa_full_dummy",
                    errors=(str(exc),),
                    suppressed_production_paths=suppressed_paths,
                )
                return
            raise
        platform = detect_platform(torch)
        validated_receipts, quarantine_path = validate_collected_receipts_or_quarantine(
            allow_unverified_runtime=allow_unverified,
            target_path=output,
            default_stem=output.stem,
            vllm_version_label=args.vllm_version,
            platform=platform,
            producer_family="dsa_attention",
            op_family="dsa_attention",
            execution_mode="standalone",
            launch_topology=topology,
            participant_receipts=receipts,
            executed_provider="vllm_dsa_full_dummy",
            suppressed_production_paths=suppressed_paths,
            allow_shared_device_uuid=(world_size == 1),
        )
        if quarantine_path is not None:
            return
        result = dict(cleaned_results[0])
        result.pop("worker_receipt", None)
        from frontier.profiling.common.model_config import ModelConfig

        device_name, device_capability = result.pop("device")
        quant_signature = ModelConfig.from_model_name(args.model_name).get_quant_signature()
        payload["identity"] = RuntimeIdentity(
            runtime_versions=result.pop("runtime_versions"), source_revision=args.source_revision,
            model_config_revision=args.model_config_revision,
            model_config_sha256=payload["model_config_sha256"], device_name=device_name,
            device_capability=device_capability, schema_version=SCHEMA,
            quant_signature=quant_signature,
            parallel_groups={"target_tensor_parallel": plan.shape.target_tensor_parallel_size,
                             "engine_tensor_parallel": 1}, graph_mode="FULL").to_json()
        payload.update(result)
        payload["gpu_execution_observed"] = True
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output already exists: {output}")
        publisher = StagedGenerationPublisher(output.parent, "dsa_attention")
        staged_output = publisher.stage_text(
            output.name,
            json.dumps(payload, indent=2) + "\n",
            logical_name=output.name,
            measurement_family="CUDA_EVENT",
            flat_path=output,
        )
        flat_sidecar = sidecar_path_for(output)
        staged_sidecar = publisher.staged_path(flat_sidecar.name)
        provenance_env, written_sidecar = write_verified_provenance_sidecar(
            primary_artifact_path=staged_output,
            artifact_paths=(staged_output,),
            vllm_version_label=args.vllm_version,
            platform=platform,
            op_family="dsa_attention",
            producer_family="dsa_attention",
            execution_mode="standalone",
            measurement_family="CUDA_EVENT",
            launch_topology=topology,
            participant_receipts=validated_receipts,
            device_sku=device_name,
            model_name=args.model_name,
            quant_signature=quant_signature,
            model_config_sha256=payload["model_config_sha256"],
            source_revision=args.source_revision,
            standalone_stamp="standalone_dsa_full_dummy",
            kernel_provenance="standalone_dsa_full_dummy",
            allow_shared_device_uuid=(world_size == 1),
            v1_sidecar=payload,
            sidecar_output_path=staged_sidecar,
        )
        publisher.register_mirror(written_sidecar.name, flat_sidecar)
        publisher.commit(
            provenance=provenance_env,
            expected_cases=(f"{args.model_name}:full_dummy",),
        )
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
