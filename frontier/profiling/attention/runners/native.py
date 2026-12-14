"""Native dense/GQA inner-attention diagnostics, with lazy GPU dependencies.

The engine owns backend selection, cache layout and metadata construction. Only
its inner Attention.forward is replayed: qkv_proj, q/k RMSNorm, rotary embedding
and o_proj remain owned by the linear-op producer. Mixed batches are measured as
one native call, never split into invented prefill/decode kernel contributions.
"""
from __future__ import annotations

import json
from itertools import accumulate
from math import ceil
from pathlib import Path

import pandas as pd

from frontier.attention.families import DENSE_ATTENTION_FAMILY
from frontier.attention.profiling_mapping import get_profiling_time_stat_columns
from frontier.profiling.attention.runners import resolve_attention_runner_spec
from frontier.profiling.attention.standalone.attention_input import AttentionInput
from frontier.profiling.attention.standalone.mixed_attention_input import MixedAttentionInput
from frontier.profiling.attention.standalone.true_mixed_batch_input import TrueMixedBatchInput
from frontier.profiling.attention.standalone.metadata_utils import add_chunked_prefill_metadata
from frontier.profiling.common.model_config import ModelConfig
from frontier.profiling.common.repeated_timing import MIN_TIMED_REPEATS
from frontier.profiling.common.timer_stats_store import TimerStatsStore
from frontier.profiling.common.worker_attestation import (
    attest_worker_runtime,
    coerce_receipt,
    resolve_torch_rpc_worker_ranks,
)
from frontier.provenance import DeclaredInstrumentation, LaunchTopology
from frontier.provenance.contract import validate_participant_receipts

EXECUTOR_IDENTITIES = {
    "uni": ("single_process", "driver"),
    "mp": ("process_pool", "process_pool_worker"),
    "ray": ("ray", "ray_actor"),
}

EXCLUDED_OPERATORS = ("qkv_proj", "q_norm", "k_norm", "rotary_emb", "o_proj")


class NativeAttentionWorkerExtension:
    """Expose attention diagnostics through vLLM's named worker RPC interface."""

    def frontier_attention_prepare(self, version, expected_backend, profile_method):
        return prepare_worker(self, version, expected_backend, profile_method)

    def frontier_attention_measure(self, queries, cached, is_prefill, profile_method, output_dir):
        return measure_worker(self, queries, cached, is_prefill, profile_method, output_dir)


def batch_geometry(item):
    """Return query lengths, cached lengths and existing row metadata."""
    if isinstance(item, AttentionInput):
        queries = [item.prefill_chunk_size if item.is_prefill else 1] * item.batch_size
        cached = [item.kv_cache_size] * item.batch_size
        row = dict(vars(item), is_mixed_batch=False, is_true_mixed_batch=False,
                   mode="even", seq_lens=queries, total_tokens=sum(queries))
    elif isinstance(item, MixedAttentionInput):
        queries, cached = list(item.seq_lens), [item.kv_cache_size] * item.batch_size
        row = dict(item.to_dict(), prefill_chunk_size=0, is_true_mixed_batch=False)
    elif isinstance(item, TrueMixedBatchInput):
        # vLLM metadata builders expect short decode requests before prefills.
        queries = [1] * item.num_decode_seqs + list(item.prefill_seq_lens)
        cached = list(item.decode_kv_cache_sizes) + list(item.prefill_kv_cache_sizes)
        row = item.to_dict()
    else:
        raise TypeError(f"Unsupported attention input: {type(item).__name__}")
    return queries, cached, row


def build_engine(args, model, tp, dtype, max_num_seqs):
    """Load the checked-in model definition with native default engine policy."""
    from vllm import LLM

    source = Path(__file__).resolve().parents[4] / "data/config/models" / (
        model.replace("/", "__") + ".json")
    model_dir = Path(args.output_dir) / "native_models" / model.replace("/", "__")
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_bytes(source.read_bytes())
    return LLM(
        model=str(model_dir), load_format="dummy", skip_tokenizer_init=True,
        tensor_parallel_size=tp, dtype=ModelConfig._parse_dtype(dtype),
        data_parallel_size=1,
        enable_expert_parallel=ModelConfig.from_model_name(model).is_moe,
        enable_prefix_caching=False,
        max_model_len=args.max_model_len, max_num_seqs=max_num_seqs,
        block_size=args.block_size,
        worker_extension_cls=f"{__name__}.NativeAttentionWorkerExtension",
    )


def prepare_worker(worker, version, expected_backend, profile_method):
    """Check every inner layer and attest the executing worker before timing."""
    import torch

    spec = resolve_attention_runner_spec(version, expected_backend, platform="cuda")
    runner = worker.model_runner
    layers = [layer for layer in runner.vllm_config.compilation_config.static_forward_context.values()
              if hasattr(layer, "attn_backend")]
    if not layers:
        raise RuntimeError("Native engine has no inner attention layers")
    selected = {layer.attn_backend.get_name() for layer in layers}
    if selected != {expected_backend}:
        raise RuntimeError(f"Native attention backend mismatch: expected {expected_backend}, selected {sorted(selected)}")
    layer = layers[0]
    cache_spec = layer.get_kv_cache_spec(runner.vllm_config)
    builder = layer.attn_backend.get_builder_cls()(
        kv_cache_spec=cache_spec, layer_names=[layer.layer_name],
        vllm_config=runner.vllm_config, device=runner.device)
    executor = runner.vllm_config.parallel_config.distributed_executor_backend
    if executor not in EXECUTOR_IDENTITIES:
        raise ValueError(f"Unsupported observed native executor: {executor!r}")
    _, kind = EXECUTOR_IDENTITIES[executor]
    world_size, rank, local_rank, kind = resolve_torch_rpc_worker_ranks(worker, torch, worker_kind=kind)
    if rank is None:
        raise ValueError("Native attention worker has no observed global rank")
    worker._frontier_attention = (layer, builder, cache_spec, rank)
    receipt = attest_worker_runtime(
        vllm_version_label=version, op_family=spec.op_family,
        mode=spec.execution_mode, executed_provider=spec.executed_provider,
        platform="cuda", torch_module=torch, worker_kind=kind,
        global_rank=rank, local_rank=local_rank,
        require_timing_admissible=False,
        declared_instrumentation=DeclaredInstrumentation(
            kind="cuda_event_hooks" if profile_method == "cuda_event" else "module_hooks",
            hooks=("Attention.forward", f"attention_backend={expected_backend}")),
    )
    return {"receipt": receipt.to_dict(), "executor_backend": executor,
            "world_size": world_size, "num_blocks": runner.kv_cache_config.num_blocks,
            "block_size": cache_spec.block_size}


def make_common_metadata(torch, queries, cached, block_size, num_blocks, device):
    """Construct native common metadata with disjoint pages for each request."""
    from vllm.v1.attention.backend import CommonAttentionMetadata

    totals = [q + c for q, c in zip(queries, cached)]
    counts = [ceil(length / block_size) for length in totals]
    if sum(counts) > num_blocks:
        raise ValueError(f"Attention batch needs {sum(counts)} KV blocks; engine allocated {num_blocks}")
    tables, slots, offset = [], [], 0
    for count, query, context in zip(counts, queries, cached):
        blocks = list(range(offset, offset + count))
        tables.append(blocks + [0] * (max(counts) - count))
        slots.extend(blocks[pos // block_size] * block_size + pos % block_size
                     for pos in range(context, context + query))
        offset += count
    starts = torch.tensor([0, *accumulate(queries)], dtype=torch.int32)
    lengths = torch.tensor(totals, dtype=torch.int32)
    return CommonAttentionMetadata(
        query_start_loc=starts.to(device), query_start_loc_cpu=starts,
        seq_lens=lengths.to(device), num_reqs=len(queries),
        num_actual_tokens=sum(queries), max_query_len=max(queries), max_seq_len=max(totals),
        block_table_tensor=torch.tensor(tables, dtype=torch.int32, device=device),
        slot_mapping=torch.tensor(slots, dtype=torch.int64, device=device),
        _seq_lens_cpu=lengths,
        _num_computed_tokens_cpu=torch.tensor(cached, dtype=torch.int32),
    )


def measure_worker(worker, queries, cached, is_prefill, profile_method, output_dir):
    """Replay only the selected native inner layer, including its KV write."""
    import torch
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from frontier.profiling.common.trace.record_function_tracer import RecordFunctionTracer
    from frontier.profiling.common.trace.device_activity import parse_device_activity

    layer, builder, cache_spec, rank = worker._frontier_attention
    runner = worker.model_runner
    config = runner.vllm_config
    name = layer.layer_name
    op = "attn_prefill" if is_prefill else "attn_decode"
    common = make_common_metadata(torch, queries, cached, cache_spec.block_size,
                                  runner.kv_cache_config.num_blocks, runner.device)
    tokens = sum(queries)
    query = torch.randn((tokens, layer.num_heads, layer.head_size), dtype=layer.dtype, device=runner.device)
    key = torch.randn((tokens, layer.num_kv_heads, layer.head_size), dtype=layer.dtype, device=runner.device)
    value = torch.randn((tokens, layer.num_kv_heads, layer.head_size_v), dtype=layer.dtype, device=runner.device)
    layer.kv_cache.zero_()

    def forward(metadata):
        with set_forward_context({name: metadata}, config, num_tokens=tokens,
                                 slot_mapping={name: common.slot_mapping}):
            return layer(query, key, value)

    def eager():
        return forward(builder.build(common_prefix_len=0, common_attn_metadata=common))

    trace_path = None
    with torch.inference_mode(), set_current_vllm_config(config):
        for _ in range(MIN_TIMED_REPEATS):
            eager()
        torch.cuda.synchronize()
        if profile_method == "cuda_event":
            events = []
            for _ in range(MIN_TIMED_REPEATS):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                eager()
                end.record()
                events.append((start, end))
            torch.cuda.synchronize()
            stats = TimerStatsStore.get_stats_from_times({op: [a.elapsed_time(b) for a, b in events]})
            form = "eager"
        else:
            replay = eager
            form = "eager"
            compilation = config.compilation_config
            capture_limit = compilation.max_cudagraph_capture_size
            if (not is_prefill and compilation.cudagraph_mode.has_full_cudagraphs()
                    and capture_limit is not None and tokens <= capture_limit):
                metadata = builder.build_for_cudagraph_capture(common)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured_output = forward(metadata)
                replay = graph.replay
                form = "cuda_graph"
            trace_dir = Path(output_dir) / f"worker_{rank}"
            (trace_dir / "profiler_traces").mkdir(parents=True, exist_ok=True)
            tracer = RecordFunctionTracer(str(trace_dir))
            with tracer:
                for repeat in range(MIN_TIMED_REPEATS):
                    with torch.profiler.record_function(f"native_attention_iteration_{repeat}"):
                        with torch.profiler.record_function(f"vidur_{op}"):
                            replay()
            trace_path = tracer.trace_path
            if form == "cuda_graph":
                activity = parse_device_activity(trace_path, (f"vidur_{op}",), "native_attention_iteration_")
                if activity["memory_copy_count"]:
                    raise RuntimeError("Native graph attention trace contains copies; kernel-only attribution required")
                stats = TimerStatsStore.get_stats_from_times({op: [r[f"vidur_{op}"] for r in activity["per_iteration"].values()]})
                counts = {r[f"vidur_{op}"] for r in activity["per_iteration_kernel_counts"].values()}
                if len(counts) != 1:
                    raise RuntimeError("Native graph attention kernel counts vary across repetitions")
                stats[op]["kernel_count"] = counts.pop()
            else:
                stats = tracer.get_operation_time_stats()
    # vLLM's safe RPC encoder rejects the NumPy scalars returned by timing stats.
    for values in stats.values():
        for name in ("min", "max", "mean", "median", "std"):
            values[name] = float(values[name])
    return {"time_stats": stats, "execution_form": form, "trace_path": trace_path, "worker_rank": rank}


def prepare_collection(args, model, tp, dtype, items, attestation_state):
    """Initialize for every enabled partition and return observed KV capacity."""
    if not args.allow_unverified_runtime:
        raise RuntimeError("Native attention requires --allow_unverified_runtime until identity qualification")
    max_num_seqs = max([args.max_batch_size, *(len(batch_geometry(item)[0]) for item in items)])
    key = (model, tp, ModelConfig._dtype_to_str(dtype), max_num_seqs)
    if attestation_state.get("native_target") == key:
        return attestation_state["native_num_blocks"]
    close(attestation_state)
    try:
        llm = build_engine(args, model, tp, dtype, max_num_seqs)
        attestation_state["native_engine"] = llm
        workers = llm.collective_rpc(
            "frontier_attention_prepare", args=(args.vllm_version, args.attention_backend, args.profile_method))
        executors = {worker["executor_backend"] for worker in workers}
        if len(executors) != 1 or {worker["world_size"] for worker in workers} != {tp}:
            raise ValueError("Native worker executor/world size disagrees with requested topology")
        executor = executors.pop()
        if {worker["block_size"] for worker in workers} != {args.block_size}:
            raise ValueError("Native worker KV block size disagrees with requested block size")
        receipts = tuple(coerce_receipt(worker["receipt"]) for worker in workers)
        config = ModelConfig.from_model_name(model)
        topology = LaunchTopology(launcher=EXECUTOR_IDENTITIES[executor][0],
                                  world_size=tp, nnodes=1, nproc_per_node=tp, tp_size=tp,
                                  ep_size=tp if config.is_moe else 1)
        validate_participant_receipts(
            receipts, topology, expected_vllm_version_label=args.vllm_version,
            expected_platform="cuda", expected_op_family="attention", expected_mode="native",
            require_timing_admissible=False)
        capacity = min(worker["num_blocks"] for worker in workers)
        attestation_state.update(
            native_target=key, native_num_blocks=capacity,
            last_receipts=receipts, last_topology=topology, last_platform="cuda",
            native_executor=executor, native_workers=workers,
            native_rank_evidence=Path(args.output_dir) / "native_diagnostics" /
                model.replace("/", "__") / "rank_measurements.jsonl",
            native_batch_index=0)
        return capacity
    except BaseException:
        close(attestation_state)
        raise


def _profile(args, model, tp, items, max_num_blocks, dtype, pbar, attestation_state):
    del max_num_blocks
    if not items:
        return pd.DataFrame()
    if "native_engine" not in attestation_state:
        prepare_collection(args, model, tp, dtype, items, attestation_state)
    spec = resolve_attention_runner_spec(args.vllm_version, args.attention_backend)
    config = ModelConfig.from_model_name(model)
    llm = attestation_state["native_engine"]
    try:
        # Listed sweeps are atomic: reject every unsupported point before timing.
        capacity = attestation_state["native_num_blocks"]
        for item in items:
            if not item.is_under_memory_limit(capacity, args.block_size):
                raise ValueError(f"Native attention batch {item} exceeds engine capacity {capacity} KV blocks")
        rows = []
        for item in items:
            queries, cached, row = batch_geometry(item)
            measured = llm.collective_rpc("frontier_attention_measure", args=(
                queries, cached, bool(row["is_prefill"]), args.profile_method, args.output_dir))
            ranks = [result["worker_rank"] for result in measured]
            if sorted(ranks) != list(range(tp)):
                raise ValueError(f"Native measurement ranks disagree with receipts: {ranks}")
            evidence = attestation_state["native_rank_evidence"]
            index = attestation_state["native_batch_index"]
            evidence.parent.mkdir(parents=True, exist_ok=True)
            with evidence.open("w" if index == 0 else "a") as stream:
                stream.write(json.dumps({"batch_index": index, "input": row, "ranks": measured}) + "\n")
            attestation_state["native_batch_index"] += 1
            # Match the existing native DSA representative-rank convention; no synthetic mean.
            result = next(result for result in measured if result["worker_rank"] == 0)
            rows.append(dict(row, **result, rank_measurements_path=str(evidence),
                             rank_measurements_index=index,
                             n_embd=config.embedding_dim, n_q_head=config.num_q_heads,
                             n_kv_head=config.num_kv_heads, block_size=args.block_size,
                             num_tensor_parallel_workers=tp, max_model_len=args.max_model_len,
                             attention_backend=spec.attention_backend,
                             execution_mode=spec.execution_mode, executed_provider=spec.executed_provider,
                             timing_scope="inner_attention_batch"))
            pbar.update(1)
        frame = pd.DataFrame(rows)
        frame = pd.json_normalize(frame["time_stats"]).add_prefix("time_stats.").join(frame.drop(columns="time_stats"))
        # Unmeasured phase columns remain null; no synthetic zero-time samples.
        for column in get_profiling_time_stat_columns(DENSE_ATTENTION_FAMILY):
            if column not in frame:
                frame[column] = float("nan")
        return add_chunked_prefill_metadata(frame)
    except BaseException:
        close(attestation_state)
        raise


def close(attestation_state):
    """Release the engine after all partitions using its receipts are written."""
    engine = attestation_state.pop("native_engine", None)
    attestation_state.pop("native_target", None)
    attestation_state.pop("native_num_blocks", None)
    if engine is not None:
        engine.llm_engine.engine_core.shutdown()


def profile_model(args, model, num_tensor_parallel_workers, input_combinations,
                  max_num_blocks, dtype, pbar, attestation_state=None):
    return _profile(args, model, num_tensor_parallel_workers, input_combinations,
                    max_num_blocks, dtype, pbar, attestation_state)


def profile_mixed_prefill(args, model, num_tensor_parallel_workers, mixed_input_combinations,
                          max_num_blocks, dtype, pbar, attestation_state=None):
    return _profile(args, model, num_tensor_parallel_workers, mixed_input_combinations,
                    max_num_blocks, dtype, pbar, attestation_state)


def profile_true_mixed_batches(args, model, num_tensor_parallel_workers, true_mixed_input_combinations,
                              max_num_blocks, dtype, pbar, attestation_state=None):
    return _profile(args, model, num_tensor_parallel_workers, true_mixed_input_combinations,
                    max_num_blocks, dtype, pbar, attestation_state)
