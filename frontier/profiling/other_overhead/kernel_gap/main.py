"""Per-kernel device gap of eager launches and CUDA-graph replays (kernel_gap.csv).

A forward step's device time is its kernels' durations plus the idle time
between consecutive kernels. The kernel-only operator tables price the first
part; this profiler measures the second, per kernel, for the two ways a
forward runs:

- eager: one forward of the linear-op profiler's model (its decoder block
  repeated, with dummy weights) for --model at each token count in
  --num_tokens, so the chain has the kernel mix of a layer's norms, GEMMs and
  rotary embedding. A spin kernel holds the stream until the host has queued
  every launch of the chain, so the idle time between two kernels is the
  device's own gap and never a wait for the host;
- cuda_graph: the decode CUDA graphs of a vLLM engine with dummy weights for
  --model and the deployment's engine arguments (--vllm_engine_args). The gap
  inside a graph replay depends on the process that replays it (on H800 the
  same chain graph idled 0.05-0.45 us per gap by how many graphs the process
  held and by model and TP), so it is measured on the engine's own graphs.
  Request i of max_num_seqs requests stops after i + 1 tokens, so the decode
  batch shrinks by one per step and every capture size's graph is replayed
  under vLLM's torch profiler; only the kernels of each cudaGraphLaunch are
  measured, on every rank. The eager chain runs first, before the engine
  starts.

The gap before a kernel is the device idle time since the kernels before it
ended (0 when it overlaps them), from the CUPTI kernel records of a
torch.profiler trace; each execution mode's row holds the mean over all its
gaps, the device idle per kernel. Each eager token count's and each rank
trace's mean, median and percentiles are printed as JSON lines.

    python -m frontier.profiling.other_overhead.kernel_gap.main --device h800 --output_dir data/profiling/vllm/v0.10.2 \
        --model Qwen3-235B-A22B --num_tensor_parallel_workers 8 --num_tokens 16 2048 \
        --vllm_engine_args engine_args.json --vllm_attention_backend FLASHINFER

engine_args.json holds vllm.LLM keyword arguments other than the model, e.g.
{"load_format": "dummy", "skip_tokenizer_init": true, "tensor_parallel_size": 8,
"compilation_config": {"level": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}, "max_num_seqs": 64}.

Output: <output_dir>/other_overhead/<device>/<model>/kernel_gap.csv, one row per execution
mode, each recording --num_tensor_parallel_workers, which must equal the engine's
tensor_parallel_size. Each invocation publishes only its measured TP size; the
profiling-table merge publishes multi-TP unions with each invocation's lineage.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from frontier.profiling.common.version_args import add_vllm_version_argument, resolve_output_root
from frontier.profiling.common.vllm_compat import check_vllm_version
from frontier.profiling.common.worker_attestation import (
    attest_worker_runtime,
    collect_rpc_worker_receipts,
    detect_platform,
    ensure_unverified_runtime_output_allowed,
    resolve_torch_rpc_worker_ranks,
    run_preflight_version_and_dependency_checks,
    sidecar_path_for,
    validate_collected_receipts_or_quarantine,
    write_unverified_debug_quarantine,
    write_verified_provenance_sidecar,
)
from frontier.provenance import StagedGenerationPublisher
from frontier.provenance.contract import DeclaredInstrumentation, LaunchTopology
from frontier.profiling.other_overhead.kernel_gap.schema import (EXECUTION_MODE_COLUMN, EXECUTION_MODES, KERNEL_GAP_US_COLUMN,
                                                TENSOR_PARALLEL_COLUMN)
from frontier.profiling.common.runtime_identity import collect_driver_version, file_sha256, model_config_json_path
from frontier.profiling.common.output_paths import build_profiling_output_path

# torch.cuda._sleep launches this kernel; it holds the stream and is not part of a chain.
SPIN_KERNEL_NAME = "spin_kernel"
LAUNCH_API_NAMES = ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernelEx")
GRAPH_LAUNCH_API_NAMES = ("cudaGraphLaunch", "cuGraphLaunch")

# vLLM v0.28.0 replaced the VLLM_TORCH_PROFILER_DIR variable with the profiler_config engine argument.
_PROFILER_HOOK_BY_VLLM_VERSION = {
    "v0.10.2": "environment_variable",
    "v0.28.0": "engine_argument",
}
_PROFILER_CONFIG_NAME = "profiler_config"
_PROFILER_TRACE_DIRECTORY_NAME = "torch_profiler_dir"
_PROFILER_TYPE_NAME = "profiler"
_TORCH_PROFILER_NAME = "torch"
_TORCH_PROFILER_DIRECTORY_ENV = "VLLM_TORCH_PROFILER_DIR"
_EXECUTOR_IDENTITIES = {
    "mp": ("process_pool", "process_pool_worker"),
    "ray": ("ray", "ray_actor"),
    "uni": ("single_process", "driver"),
}


def _profiler_hook_for_version(vllm_version: str) -> str:
    try:
        return _PROFILER_HOOK_BY_VLLM_VERSION[vllm_version]
    except KeyError as exc:
        supported = ", ".join(sorted(_PROFILER_HOOK_BY_VLLM_VERSION))
        raise ValueError(
            f"Kernel-gap profiling does not define a native profiler hook for {vllm_version!r}; "
            f"supported versions: {supported}"
        ) from exc


def configure_vllm_profiler(
    engine_args: dict,
    vllm_version: str,
    trace_dir: Path,
) -> dict:
    """Configure the selected vLLM version's torch-profiler trace destination."""

    configured_args = dict(engine_args)
    hook = _profiler_hook_for_version(vllm_version)
    if hook == "environment_variable":
        os.environ[_TORCH_PROFILER_DIRECTORY_ENV] = str(trace_dir)
        return configured_args

    configured_args[_PROFILER_CONFIG_NAME] = {
        **configured_args.get(_PROFILER_CONFIG_NAME, {}),
        _PROFILER_TYPE_NAME: _TORCH_PROFILER_NAME,
        _PROFILER_TRACE_DIRECTORY_NAME: str(trace_dir),
    }
    return configured_args


def chain_kernels(trace_events: Sequence[dict]) -> list[dict]:
    """Kernel records of the measured eager chains in device order (spin kernels removed)."""

    kernels = [event for event in trace_events
               if event.get("cat") == "kernel" and SPIN_KERNEL_NAME not in event["name"]]
    return sorted(kernels, key=lambda event: event["ts"])


def split_chains(kernels: Sequence[dict], repeats: int) -> list[Sequence[dict]]:
    """The kernels of each repeat of the chain; every repeat launches the same kernel sequence."""

    if len(kernels) % repeats:
        raise ValueError(f"{len(kernels)} chain kernels in the trace do not split into {repeats} repeats")
    per_chain = len(kernels) // repeats
    chains = [kernels[start:start + per_chain] for start in range(0, len(kernels), per_chain)]
    sequences = {tuple(kernel["name"] for kernel in chain) for chain in chains}
    if len(sequences) != 1:
        raise ValueError(f"the {repeats} repeats of the chain launched {len(sequences)} different kernel sequences")
    return chains


def graph_launch_chains(trace_events: Sequence[dict]) -> list[list[dict]]:
    """Kernel records of each CUDA-graph launch in a trace, joined to its cudaGraphLaunch call by correlation id."""

    kernels_by_correlation: dict[int, list[dict]] = defaultdict(list)
    for event in trace_events:
        if event.get("cat") == "kernel":
            kernels_by_correlation[event["args"]["correlation"]].append(event)
    chains = [sorted(kernels_by_correlation[event["args"]["correlation"]], key=lambda kernel: kernel["ts"])
              for event in trace_events
              if event.get("cat") in ("cuda_runtime", "cuda_driver")
              and event["name"].startswith(GRAPH_LAUNCH_API_NAMES)]
    if not chains:
        raise ValueError("the trace holds no CUDA-graph launch")
    return chains


def chain_gaps_us(chains: Sequence[Sequence[dict]]) -> list[float]:
    """Device idle time before each kernel but the first of each chain, in us (0 when it overlaps earlier kernels)."""

    gaps = []
    for chain in chains:
        covered_end = chain[0]["ts"] + chain[0]["dur"]
        for kernel in chain[1:]:
            gaps.append(max(0.0, kernel["ts"] - covered_end))
            covered_end = max(covered_end, kernel["ts"] + kernel["dur"])
    return gaps


def require_host_ahead(trace_events: Sequence[dict], chains: Sequence[Sequence[dict]]) -> None:
    """Fail unless every launch of a chain returned before its first kernel started."""

    launch_end = {event["args"]["correlation"]: event["ts"] + event["dur"] for event in trace_events
                  if event.get("cat") in ("cuda_runtime", "cuda_driver") and event["name"] in LAUNCH_API_NAMES}
    for chain in chains:
        last_launch_end = max(launch_end[kernel["args"]["correlation"]] for kernel in chain)
        if last_launch_end > chain[0]["ts"]:
            raise RuntimeError(
                "the host was not ahead of the device: the chain's last launch returned "
                f"{last_launch_end - chain[0]['ts']:.1f} us after its first kernel started; "
                "raise --host_ahead_ms"
            )


def profiled_trace(run: Callable[[], None], trace_dir: Path) -> list[dict]:
    import torch

    trace_path = trace_dir / "kernel_gap_trace.json"
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as profiler:
        # CUPTI can drop the first kernel record of a fresh session; these
        # spin kernels absorb that and are excluded from every chain.
        for _ in range(4):
            torch.cuda._sleep(1000)
        torch.cuda.synchronize()
        run()
        torch.cuda.synchronize()
    profiler.export_chrome_trace(str(trace_path))
    return json.loads(trace_path.read_text())["traceEvents"]


def spin_cycles_per_ms() -> float:
    import torch

    cycles = 10_000_000
    torch.cuda._sleep(cycles)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    torch.cuda._sleep(cycles)
    end.record()
    end.synchronize()
    return cycles / start.elapsed_time(end)


def eager_chains(launch_chain: Callable[[], None], repeats: int, host_ahead_ms: float,
                 trace_dir: Path) -> list[Sequence[dict]]:
    """Kernel records of each of `repeats` eager chains, each queued behind a spin kernel."""

    import torch

    launch_chain()
    torch.cuda.synchronize()
    spin_cycles = int(host_ahead_ms * spin_cycles_per_ms())

    def run() -> None:
        for _ in range(repeats):
            torch.cuda._sleep(spin_cycles)
            launch_chain()
            torch.cuda.synchronize()

    events = profiled_trace(run, trace_dir)
    chains = split_chains(chain_kernels(events), repeats)
    require_host_ahead(events, chains)
    return chains


class _KernelGapQuarantined(Exception):
    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(str(path))


def _attest_kernel_gap_vllm_worker(worker, vllm_version: str) -> dict:
    """Run Q1=B runtime attestation once inside a spawned kernel-gap vLLM worker."""
    import torch

    executor = worker.parallel_config.distributed_executor_backend
    if executor not in _EXECUTOR_IDENTITIES:
        raise ValueError(f"Unsupported observed vLLM executor: {executor!r}")
    _, worker_kind = _EXECUTOR_IDENTITIES[executor]
    _, global_rank, local_rank, resolved_worker_kind = resolve_torch_rpc_worker_ranks(
        worker, torch, worker_kind=worker_kind
    )
    receipt = attest_worker_runtime(
        vllm_version_label=vllm_version,
        op_family="kernel_gap",
        mode="graph_replay",
        executed_provider="vllm_kernel_gap_cuda_graph",
        declared_instrumentation=DeclaredInstrumentation(
            kind="graph_replay_hooks",
            hooks=("start_profile",),
        ),
        worker_kind=resolved_worker_kind,
        global_rank=global_rank,
        local_rank=local_rank,
        torch_module=torch,
    )
    return {"worker_receipt": receipt.to_dict(), "executor_backend": executor}


class KernelGapWorkerExtension:
    """Expose runtime attestation through vLLM's native string-method RPC."""

    def attest_kernel_gap_runtime(self, vllm_version: str) -> dict:
        return _attest_kernel_gap_vllm_worker(self, vllm_version)


def vllm_decode_graph_gaps(model: str, engine_args: dict, attention_backend: str | None, prompt_tokens: int,
                           work_dir: Path, *, vllm_version: str,
                           attestation_ctx: dict | None = None) -> dict[str, list[float]]:
    """Per rank trace: the gaps inside every decode CUDA-graph launch of a vLLM engine with dummy weights."""

    trace_dir = work_dir / "vllm_traces"
    engine_args = configure_vllm_profiler(engine_args, vllm_version, trace_dir)
    attestation_method: str | Callable = _attest_kernel_gap_vllm_worker
    # v0.28 serializes this RPC through EngineCore and rejects Python functions.
    if attestation_ctx is not None and vllm_version == "v0.28.0":
        extension = (
            "frontier.profiling.other_overhead.kernel_gap.main.KernelGapWorkerExtension"
        )
        supplied_extension = engine_args.get("worker_extension_cls")
        if supplied_extension and supplied_extension != extension:
            raise ValueError(
                f"Kernel-gap attestation requires worker_extension_cls={extension!r}; "
                f"conflicting caller-supplied extension: {supplied_extension!r}"
            )
        engine_args["worker_extension_cls"] = extension
        attestation_method = "attest_kernel_gap_runtime"
    # vLLM records Python stacks unless told otherwise, at a host cost per operator.
    os.environ["VLLM_TORCH_PROFILER_WITH_STACK"] = "0"
    if attention_backend is not None:
        os.environ["VLLM_ATTENTION_BACKEND"] = attention_backend
    import torch
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    model_dir = work_dir / "model"
    model_dir.mkdir()
    shutil.copyfile(Path("data/config/models") / f"{model.replace('/', '__')}.json", model_dir / "config.json")
    llm = LLM(model=str(model_dir), **engine_args)
    if attestation_ctx is not None:
        allow_unverified = attestation_ctx["allow_unverified_runtime"]
        output_path = attestation_ctx["output_path"]
        suppressed = attestation_ctx["suppressed_paths"]
        tp_size = max(1, int(attestation_ctx["tp_size"]))
        platform = detect_platform(torch)
        try:
            rpc_results = llm.collective_rpc(attestation_method, args=(vllm_version,))
            _, receipts = collect_rpc_worker_receipts(
                rpc_results, expected_world_size=tp_size
            )
            executors = {result["executor_backend"] for result in rpc_results}
            if len(executors) != 1:
                raise ValueError(f"Kernel-gap workers disagree on observed executor: {executors}")
            executor = executors.pop()
            world_size = len(rpc_results)
            topology = LaunchTopology(
                launcher=_EXECUTOR_IDENTITIES[executor][0],
                world_size=world_size,
                nnodes=1,
                nproc_per_node=world_size,
                tp_size=tp_size,
            )
        except Exception as exc:
            if allow_unverified:
                qpath = write_unverified_debug_quarantine(
                    target_path=output_path,
                    default_stem="kernel_gap",
                    vllm_version_label=vllm_version,
                    producer_family="kernel_gap",
                    op_family="kernel_gap",
                    execution_mode="graph_replay",
                    executed_provider="vllm_kernel_gap_cuda_graph",
                    errors=(str(exc),),
                    suppressed_production_paths=suppressed,
                )
                raise _KernelGapQuarantined(qpath) from exc
            raise
        validated, qpath = validate_collected_receipts_or_quarantine(
            allow_unverified_runtime=allow_unverified,
            target_path=output_path,
            default_stem="kernel_gap",
            vllm_version_label=vllm_version,
            platform=platform,
            producer_family="kernel_gap",
            op_family="kernel_gap",
            execution_mode="graph_replay",
            launch_topology=topology,
            participant_receipts=receipts,
            executed_provider="vllm_kernel_gap_cuda_graph",
            suppressed_production_paths=suppressed,
            allow_shared_device_uuid=(world_size == 1),
        )
        if qpath is not None:
            raise _KernelGapQuarantined(qpath)
        attestation_ctx["executor_backend"] = executor
        attestation_ctx["cuda_graph_receipts"] = validated
        attestation_ctx["cuda_graph_topology"] = topology
        attestation_ctx["platform"] = platform
    num_requests = llm.llm_engine.vllm_config.scheduler_config.max_num_seqs
    prompts = [TokensPrompt(prompt_token_ids=[index + 1] * prompt_tokens) for index in range(num_requests)]
    params = [SamplingParams(max_tokens=index + 1, ignore_eos=True, detokenize=False) for index in range(num_requests)]
    llm.generate(prompts, params, use_tqdm=False)
    llm.start_profile()
    llm.generate(prompts, params, use_tqdm=False)
    llm.stop_profile()

    gaps = {}
    for trace_path in sorted(trace_dir.glob("*.pt.trace.json.gz")):
        with gzip.open(trace_path, "rt") as handle:
            gaps[trace_path.name] = chain_gaps_us(graph_launch_chains(json.load(handle)["traceEvents"]))
    if not gaps:
        raise RuntimeError(f"vLLM wrote no profiler trace to {trace_dir}")
    return gaps


def decoder_layer_chain(
    model: str,
    num_tensor_parallel_workers: int,
    trace_dir: Path,
    *,
    vllm_version: str | None = None,
) -> Callable[[int], Callable[[], None]]:
    """A function from a token count to the launch of one chain forward of that many tokens."""

    import torch

    from frontier.profiling.common.model_config import ModelConfig
    from frontier.profiling.linear_op.linear_op_wrapper import LinearOpWrapper
    from frontier.profiling.common.token_grids import build_profile_position_indices

    model_config = ModelConfig.from_model_name(model)
    # The record_function method keeps the block's operator timers on the host,
    # so they add no device work and the block can be captured in a graph.
    wrapper = LinearOpWrapper(
        model_config,
        num_tensor_parallel_workers,
        "record_function",
        rank=0,
        output_dir=str(trace_dir),
        vllm_version=vllm_version,
    )

    def chain_launch(tokens: int) -> Callable[[], None]:
        input_ids = torch.randint(0, wrapper.padded_vocab_size // num_tensor_parallel_workers, (tokens,),
                                  device="cuda", dtype=torch.long)
        positions = torch.tensor(build_profile_position_indices(tokens, model_config.max_position_embeddings),
                                 device="cuda", dtype=torch.long)

        def launch_chain() -> None:
            with torch.inference_mode():
                wrapper.model(input_ids, positions)

        return launch_chain

    return chain_launch


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_vllm_version_argument(parser)
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Root output directory (default: selected vLLM profiling directory)")
    parser.add_argument("--device", type=str, required=True,
                        help="Hardware SKU for the output path (e.g. h800)")
    parser.add_argument("--model", type=str, required=True, help="Model name of data/config/models")
    parser.add_argument("--num_tensor_parallel_workers", type=int, default=1, help="Attention TP shard")
    parser.add_argument("--num_tokens", type=int, nargs="+", default=[16, 2048],
                        help="Token counts of the eager forward")
    parser.add_argument("--repeats", type=int, default=20, help="Eager chains per token count")
    parser.add_argument("--host_ahead_ms", type=float, default=50.0,
                        help="Spin time before each eager chain, so the host queues every launch first")
    parser.add_argument("--vllm_engine_args", type=str, required=True,
                        help="JSON file of the deployment's vllm.LLM keyword arguments, without the model")
    parser.add_argument("--vllm_attention_backend", type=str, default=None,
                        help="VLLM_ATTENTION_BACKEND of the deployment (default: vLLM's own selection)")
    parser.add_argument("--vllm_prompt_tokens", type=int, default=16,
                        help="Prompt length of each request of the profiled vLLM decode run")
    args = parser.parse_args()
    resolve_output_root(args)
    return args


def main() -> None:
    args = parse_args()
    model_hash = file_sha256(model_config_json_path(args.model))
    engine_args = json.loads(Path(args.vllm_engine_args).read_text())
    # Both rows of the table record one TP size.
    engine_tensor_parallel_size = engine_args.get("tensor_parallel_size", 1)
    if engine_tensor_parallel_size != args.num_tensor_parallel_workers:
        raise ValueError(f"--vllm_engine_args sets tensor_parallel_size={engine_tensor_parallel_size}, but "
                         f"--num_tensor_parallel_workers is {args.num_tensor_parallel_workers}")
    output_path = build_profiling_output_path(
        output_root=args.output_dir,
        profiling_type="other_overhead",
        hardware=args.device,
        model_name=args.model,
        op_name="kernel_gap",
    )
    suppressed_paths = (output_path, sidecar_path_for(output_path))
    allow_unverified = bool(getattr(args, "allow_unverified_runtime", False))
    ensure_unverified_runtime_output_allowed(
        suppressed_paths, allow_unverified_runtime=allow_unverified
    )
    quarantine_path = run_preflight_version_and_dependency_checks(
        allow_unverified_runtime=allow_unverified,
        target_path=output_path,
        default_stem=output_path.stem,
        vllm_version_label=args.vllm_version,
        producer_family="kernel_gap",
        op_family="kernel_gap",
        execution_mode="native",
        check_fn=lambda: check_vllm_version(args.vllm_version),
        executed_provider="vllm_kernel_gap_eager",
        suppressed_production_paths=suppressed_paths,
    )
    if quarantine_path is not None:
        return
    import torch

    platform = detect_platform(torch)
    eager_topology = LaunchTopology(
        launcher="single_process",
        world_size=1,
        nnodes=1,
        nproc_per_node=1,
        tp_size=max(1, int(args.num_tensor_parallel_workers)),
        logical_tp_emulation=(int(args.num_tensor_parallel_workers) > 1),
    )
    try:
        eager_receipt = attest_worker_runtime(
            vllm_version_label=args.vllm_version,
            op_family="kernel_gap",
            mode="native",
            executed_provider="vllm_kernel_gap_eager",
            declared_instrumentation=DeclaredInstrumentation(
                kind="cuda_event_hooks",
                hooks=("profiled_trace",),
            ),
            worker_kind="driver",
            global_rank=0,
            local_rank=0,
            platform=platform,
            torch_module=torch,
        )
    except Exception as exc:
        if allow_unverified:
            write_unverified_debug_quarantine(
                target_path=output_path,
                default_stem=output_path.stem,
                vllm_version_label=args.vllm_version,
                producer_family="kernel_gap",
                op_family="kernel_gap",
                execution_mode="native",
                executed_provider="vllm_kernel_gap_eager",
                errors=(str(exc),),
                suppressed_production_paths=suppressed_paths,
                launch_topology=eager_topology,
            )
            return
        raise
    validated_eager_receipts, qpath = validate_collected_receipts_or_quarantine(
        allow_unverified_runtime=allow_unverified,
        target_path=output_path,
        default_stem=output_path.stem,
        vllm_version_label=args.vllm_version,
        platform=platform,
        producer_family="kernel_gap",
        op_family="kernel_gap",
        execution_mode="native",
        launch_topology=eager_topology,
        participant_receipts=(eager_receipt,),
        executed_provider="vllm_kernel_gap_eager",
        suppressed_production_paths=suppressed_paths,
        allow_shared_device_uuid=True,
    )
    if qpath is not None:
        return

    from frontier.profiling.vllm_adapters import bind_vllm_op_adapter

    bind_vllm_op_adapter(args.vllm_version)
    gaps = {mode: [] for mode in EXECUTION_MODES}

    def record(mode: str, setting: dict, setting_gaps: list[float]) -> None:
        print(json.dumps({EXECUTION_MODE_COLUMN: mode, "model": args.model, **setting,
                          "num_gaps": len(setting_gaps),
                          "mean_us": float(np.mean(setting_gaps)),
                          "median_us": float(np.median(setting_gaps)),
                          "p10_us": float(np.percentile(setting_gaps, 10)),
                          "p90_us": float(np.percentile(setting_gaps, 90)),
                          "p99_us": float(np.percentile(setting_gaps, 99))}), flush=True)
        gaps[mode].extend(setting_gaps)

    attestation_ctx = {
        "allow_unverified_runtime": allow_unverified,
        "output_path": output_path,
        "suppressed_paths": suppressed_paths,
        "tp_size": args.num_tensor_parallel_workers,
    }
    try:
        with tempfile.TemporaryDirectory() as temporary_dir:
            work_dir = Path(temporary_dir)
            chain_launch = decoder_layer_chain(
                args.model,
                args.num_tensor_parallel_workers,
                work_dir,
                vllm_version=args.vllm_version,
            )
            for tokens in args.num_tokens:
                record("eager", {"num_tensor_parallel_workers": args.num_tensor_parallel_workers, "num_tokens": tokens},
                       chain_gaps_us(eager_chains(chain_launch(tokens), args.repeats, args.host_ahead_ms, work_dir)))
            # vLLM's workers start only when the device has the free memory the engine asks for.
            del chain_launch
            torch.cuda.empty_cache()
            for trace_name, trace_gaps in vllm_decode_graph_gaps(args.model, engine_args, args.vllm_attention_backend,
                                                                 args.vllm_prompt_tokens, work_dir,
                                                                 vllm_version=args.vllm_version,
                                                                 attestation_ctx=attestation_ctx).items():
                record("cuda_graph", {"trace": trace_name}, trace_gaps)
    except _KernelGapQuarantined:
        return
    sources = {"eager": f"decoder_layer:{args.model}:tp{args.num_tensor_parallel_workers}",
               "cuda_graph": f"vllm_decode_graphs:{args.model}"}
    rows = [{
        EXECUTION_MODE_COLUMN: mode,
        TENSOR_PARALLEL_COLUMN: args.num_tensor_parallel_workers,
        KERNEL_GAP_US_COLUMN: float(np.mean(mode_gaps)),
        "num_gaps": len(mode_gaps),
        "chain": sources[mode],
        "gpu_name": torch.cuda.get_device_name(),
        "driver_version": collect_driver_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    } for mode, mode_gaps in gaps.items()]
    measured_rows = pd.DataFrame(rows)

    publisher = StagedGenerationPublisher(output_path.parent, "kernel_gap")
    staged_csv = publisher.register_artifact(
        output_path.name,
        output_path.name,
        "CUDA_GRAPH_AND_EAGER",
        flat_path=output_path,
        row_count=len(measured_rows),
    )
    measured_rows.to_csv(staged_csv, index=False)
    cuda_graph_receipts = attestation_ctx.get("cuda_graph_receipts") or validated_eager_receipts
    cuda_graph_topology = attestation_ctx.get("cuda_graph_topology") or eager_topology
    sidecar_mode = "graph_replay" if "cuda_graph_receipts" in attestation_ctx else "native"
    flat_sidecar = sidecar_path_for(output_path)
    staged_sidecar = publisher.staged_path(flat_sidecar.name)
    provenance_env, written_sidecar = write_verified_provenance_sidecar(
        primary_artifact_path=staged_csv,
        artifact_paths=(staged_csv,),
        vllm_version_label=args.vllm_version,
        platform=attestation_ctx.get("platform", platform),
        op_family="kernel_gap",
        producer_family="kernel_gap",
        execution_mode=sidecar_mode,
        measurement_family="CUDA_GRAPH_AND_EAGER",
        launch_topology=cuda_graph_topology,
        participant_receipts=cuda_graph_receipts,
        device_sku=args.device,
        model_name=args.model,
        model_config_sha256=model_hash,
        extra_metadata={"native_executor_backend": attestation_ctx.get("executor_backend")},
        allow_shared_device_uuid=(cuda_graph_topology.world_size == 1),
        v1_sidecar={
            "model_name": args.model,
            "model_config_sha256": model_hash,
            "native_executor_backend": attestation_ctx.get("executor_backend"),
            "device": args.device,
            "eager_driver_receipt": validated_eager_receipts[0].to_dict(),
            "cuda_graph_worker_receipts": [r.to_dict() for r in cuda_graph_receipts],
            "tensor_parallel_sizes": sorted(
                int(value) for value in measured_rows[TENSOR_PARALLEL_COLUMN].unique()
            ),
        },
        sidecar_output_path=staged_sidecar,
    )
    publisher.register_mirror(written_sidecar.name, flat_sidecar)
    publisher.commit(
        provenance=provenance_env,
        expected_cases=tuple(
            f"{args.model}:tp{int(tp_size)}:{mode}"
            for tp_size, mode in measured_rows[
                [TENSOR_PARALLEL_COLUMN, EXECUTION_MODE_COLUMN]
            ].itertuples(index=False, name=None)
        ),
    )
    print(f"Wrote {len(measured_rows)} measured kernel-gap rows to {output_path}")


if __name__ == "__main__":
    main()
