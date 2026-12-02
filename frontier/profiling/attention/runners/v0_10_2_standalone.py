"""Isolated vLLM ``v0.10.2`` standalone dense/GQA attention runner.

Supports ``("v0.10.2", "FLASHINFER", "cuda")`` and
``("v0.10.2", "VLLM_ROCM", "rocm")`` across Ray, ProcessPoolExecutor, and
single-GPU execution while keeping module import pure-CPU safe.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List, Tuple

import pandas as pd

try:
    import torch
except ImportError:
    torch = None

try:
    import ray

    RAY_AVAILABLE = True
except ImportError:
    RAY_AVAILABLE = False
    ray = None

from frontier.profiling.attention.standalone.attention_input import AttentionInput
from frontier.profiling.attention.standalone.backends.factory import AttentionBackend
from frontier.profiling.attention.standalone.metadata_utils import (
    add_chunked_prefill_metadata,
)
from frontier.profiling.common.model_config import ModelConfig
from frontier.profiling.common.parallel_config import ParallelConfig
from frontier.profiling.common.worker_attestation import (
    detect_platform,
    validate_worker_payloads_or_quarantine,
    write_unverified_debug_quarantine,
)
from frontier.profiling.vllm_adapters import bind_vllm_op_adapter
from frontier.provenance.contract import LaunchTopology

_CUDA_INITIALIZED = False
_CUDA_GPU_ID = None
_WORKER_PROCESS_ATTESTATIONS: Dict[Tuple[int, int], Dict[str, Any]] = {}


class _QuarantineWritten(Exception):
    def __init__(self, path: Path) -> None:
        self.path = path
        super().__init__(str(path))


def _resolve_torch() -> Any:
    main_mod = sys.modules.get("frontier.profiling.attention.main")
    patched = getattr(main_mod, "torch", None) if main_mod is not None else None
    resolved = patched if patched is not None else torch
    if resolved is None:
        raise ImportError(
            "Attention profiling requires torch. Install the dedicated GPU profiling "
            "environment before running this entrypoint."
        )
    return resolved


def _resolve_ray() -> Any:
    main_mod = sys.modules.get("frontier.profiling.attention.main")
    patched = getattr(main_mod, "ray", None) if main_mod is not None else None
    if patched is not None:
        return patched
    if ray is not None:
        return ray
    return sys.modules.get("ray")


def _resolve_available_gpus(num_gpus: int) -> List[int]:
    main_mod = sys.modules.get("frontier.profiling.attention.main")
    if main_mod is not None and callable(getattr(main_mod, "_get_available_gpus", None)):
        return main_mod._get_available_gpus(num_gpus)
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if cuda_visible:
        available = [int(x.strip()) for x in cuda_visible.split(",") if x.strip()]
    else:
        import subprocess

        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            raise RuntimeError(
                "Unable to discover GPUs with nvidia-smi. "
                f"nvidia-smi stderr: {result.stderr.strip()}"
            )
        available = [
            int(x.strip()) for x in result.stdout.strip().split("\n") if x.strip()
        ]
    if len(available) < num_gpus:
        raise RuntimeError(
            f"Requested {num_gpus} GPUs but only found {len(available)} visible GPUs."
        )
    return available[:num_gpus]


def _resolve_attention_executed_provider(attention_backend: Any) -> Tuple[str, str]:
    backend_name = (
        attention_backend.value
        if isinstance(attention_backend, AttentionBackend)
        else str(attention_backend)
    )
    if backend_name == AttentionBackend.FLASHINFER.value:
        return "standalone_flashinfer", "standalone_flashinfer"
    if backend_name == AttentionBackend.VLLM_ROCM.value:
        return "standalone_vllm_rocm", "standalone_vllm_rocm"
    return backend_name, f"standalone_{backend_name.lower()}"


def _quarantine_attention_on_error(
    attestation_state: Dict[str, Any],
    *,
    launcher: str,
    world_size: int,
    tp_size: int,
    platform: str,
    error: Exception,
) -> None:
    topology = LaunchTopology(
        launcher=launcher,
        world_size=world_size,
        nnodes=1,
        nproc_per_node=world_size,
        tp_size=max(1, int(tp_size)),
        logical_tp_emulation=(int(tp_size) > 1 and int(world_size) == 1),
    )
    executed_provider, _ = _resolve_attention_executed_provider(
        attestation_state["attention_backend"]
    )
    quarantine_path = write_unverified_debug_quarantine(
        target_path=attestation_state["target_path"],
        default_stem="attention",
        vllm_version_label=attestation_state["vllm_version"],
        producer_family="attention",
        op_family="attention",
        execution_mode="standalone",
        executed_provider=executed_provider,
        errors=(str(error),),
        suppressed_production_paths=attestation_state["suppressed_paths"],
        launch_topology=topology,
        extra={"platform": platform},
    )
    raise _QuarantineWritten(quarantine_path) from error


def _validate_attention_worker_payloads(
    payloads: list[dict],
    *,
    attestation_state: Dict[str, Any] | None,
    launcher: str,
    world_size: int,
    tp_size: int,
    platform: str,
) -> None:
    if attestation_state is None:
        return
    topology = LaunchTopology(
        launcher=launcher,
        world_size=world_size,
        nnodes=1,
        nproc_per_node=world_size,
        tp_size=max(1, int(tp_size)),
        logical_tp_emulation=(int(tp_size) > 1 and int(world_size) == 1),
    )
    validated_receipts, quarantine_path = validate_worker_payloads_or_quarantine(
        payloads,
        allow_unverified_runtime=bool(
            attestation_state.get("allow_unverified_runtime", False)
        ),
        target_path=attestation_state["target_path"],
        default_stem="attention",
        vllm_version_label=attestation_state["vllm_version"],
        platform=platform,
        producer_family="attention",
        op_family="attention",
        execution_mode="standalone",
        launch_topology=topology,
        suppressed_production_paths=attestation_state["suppressed_paths"],
        require_timing_admissible=True,
        allow_shared_device_uuid=(int(world_size) == 1),
    )
    if quarantine_path is not None:
        raise _QuarantineWritten(quarantine_path)
    attestation_state["last_topology"] = topology
    attestation_state["last_receipts"] = validated_receipts
    attestation_state["last_platform"] = platform


def _attest_ray_attention_wrappers(
    model_wrappers: list[Any],
    *,
    args: argparse.Namespace,
    tp_size: int,
    attestation_state: Dict[str, Any] | None,
) -> None:
    if attestation_state is None:
        return
    ray_mod = _resolve_ray()
    torch_mod = _resolve_torch()
    if ray_mod is None:
        raise RuntimeError("Ray is not available.")
    try:
        receipt_payloads = ray_mod.get(
            [
                wrapper.attest_runtime.remote(
                    worker_kind="ray_actor",
                    global_rank=rank_idx,
                    local_rank=rank_idx,
                    vllm_version=args.vllm_version,
                )
                for rank_idx, wrapper in enumerate(model_wrappers)
            ]
        )
    except Exception as exc:
        if attestation_state.get("allow_unverified_runtime"):
            _quarantine_attention_on_error(
                attestation_state,
                launcher="ray",
                world_size=len(model_wrappers),
                tp_size=tp_size,
                platform=detect_platform(torch_mod),
                error=exc,
            )
        raise
    _validate_attention_worker_payloads(
        receipt_payloads,
        attestation_state=attestation_state,
        launcher="ray",
        world_size=len(model_wrappers),
        tp_size=tp_size,
        platform=detect_platform(torch_mod),
    )


def _attest_single_attention_wrapper(
    wrapper: Any,
    *,
    args: argparse.Namespace,
    tp_size: int,
    attestation_state: Dict[str, Any] | None,
) -> None:
    if attestation_state is None:
        return
    torch_mod = _resolve_torch()
    try:
        receipt_payload = wrapper.attest_runtime(
            worker_kind="driver",
            global_rank=0,
            local_rank=0,
            vllm_version=args.vllm_version,
        )
    except Exception as exc:
        if attestation_state.get("allow_unverified_runtime"):
            _quarantine_attention_on_error(
                attestation_state,
                launcher="single_process",
                world_size=1,
                tp_size=tp_size,
                platform=detect_platform(torch_mod),
                error=exc,
            )
        raise
    _validate_attention_worker_payloads(
        [receipt_payload],
        attestation_state=attestation_state,
        launcher="single_process",
        world_size=1,
        tp_size=tp_size,
        platform=detect_platform(torch_mod),
    )


def _worker_init_gpu(
    gpu_id: int,
    gpu_local_idx: int,
    vllm_version: str | None = None,
) -> None:
    """Bind worker process CUDA device and vLLM adapter once before profiling tasks."""
    global _CUDA_INITIALIZED, _CUDA_GPU_ID
    torch_module = _resolve_torch()

    if vllm_version is not None:
        bind_vllm_op_adapter(vllm_version)

    if _CUDA_INITIALIZED:
        if _CUDA_GPU_ID != gpu_id:
            raise RuntimeError(
                f"Worker already initialized with GPU {_CUDA_GPU_ID}, cannot reinitialize for GPU {gpu_id}."
            )
        return

    torch_module.cuda.set_device(gpu_local_idx)
    _CUDA_INITIALIZED = True
    _CUDA_GPU_ID = gpu_id


def _validate_worker_gpu_state(
    torch_module: Any,
    gpu_id: int,
    gpu_local_idx: int,
    task_label: str,
) -> None:
    if not _CUDA_INITIALIZED:
        raise RuntimeError(
            f"Worker received {task_label} for GPU {gpu_id} before GPU initializer ran."
        )
    if _CUDA_GPU_ID != gpu_id:
        raise RuntimeError(
            f"Worker initialized with GPU {_CUDA_GPU_ID} but received {task_label} for GPU {gpu_id}."
        )
    if torch_module.cuda.current_device() != gpu_local_idx:
        raise RuntimeError(
            f"Worker current device {torch_module.cuda.current_device()} does not match "
            f"expected local index {gpu_local_idx}."
        )


def _build_worker_attention_wrapper(
    model_config_dict: Dict[str, Any],
    wrapper_args: Dict[str, Any],
) -> Any:
    from frontier.profiling.attention.standalone.attention_wrapper import (
        AttentionWrapper,
    )

    vllm_version = wrapper_args["vllm_version"]
    bind_vllm_op_adapter(vllm_version)
    return AttentionWrapper(
        model_config=ModelConfig(**model_config_dict),
        parallel_config=ParallelConfig(
            tensor_parallel_size=wrapper_args["tensor_parallel_size"],
            pipeline_parallel_size=1,
        ),
        max_num_blocks=wrapper_args["max_num_blocks"],
        max_model_len=wrapper_args["max_model_len"],
        block_size=wrapper_args["block_size"],
        attention_backend=wrapper_args["attention_backend"],
        dtype=wrapper_args["dtype"],
        profile_method=wrapper_args.get("profile_method", "record_function"),
        output_dir=wrapper_args["output_dir"],
        vllm_version=vllm_version,
    )


def _worker_attest_attention_task(
    task_args: Tuple[int, int, Dict[str, Any], Dict[str, Any]],
) -> Dict[str, Any]:
    """Attest a ProcessPoolExecutor attention worker once per worker process."""
    torch_module = _resolve_torch()
    gpu_id, gpu_local_idx, model_config_dict, wrapper_args = task_args
    _validate_worker_gpu_state(torch_module, gpu_id, gpu_local_idx, "attestation")

    key = (os.getpid(), gpu_id)
    if key in _WORKER_PROCESS_ATTESTATIONS:
        return _WORKER_PROCESS_ATTESTATIONS[key]

    wrapper = _build_worker_attention_wrapper(model_config_dict, wrapper_args)
    receipt = wrapper.attest_runtime(
        worker_kind="process_pool_worker",
        global_rank=int(wrapper_args.get("global_rank", gpu_local_idx)),
        local_rank=gpu_local_idx,
        vllm_version=wrapper_args["vllm_version"],
    )
    _WORKER_PROCESS_ATTESTATIONS[key] = receipt
    return receipt


def _attest_process_pool_executors(
    executors: list[ProcessPoolExecutor],
    available_gpus: list[int],
    gpu_local_idx_map: dict[int, int],
    model_config_dict: dict[str, Any],
    wrapper_args: dict[str, Any],
    *,
    tp_size: int,
    attestation_state: Dict[str, Any] | None,
) -> None:
    if attestation_state is None:
        return
    torch_mod = _resolve_torch()
    attest_futures = [
        executor.submit(
            _worker_attest_attention_task,
            (
                gpu_id,
                gpu_local_idx_map[gpu_id],
                model_config_dict,
                {**wrapper_args, "global_rank": rank_idx},
            ),
        )
        for rank_idx, (executor, gpu_id) in enumerate(zip(executors, available_gpus))
    ]
    try:
        receipt_payloads = [future.result() for future in attest_futures]
    except Exception as exc:
        if attestation_state.get("allow_unverified_runtime"):
            _quarantine_attention_on_error(
                attestation_state,
                launcher="process_pool",
                world_size=len(available_gpus),
                tp_size=tp_size,
                platform=detect_platform(torch_mod),
                error=exc,
            )
        raise
    _validate_attention_worker_payloads(
        receipt_payloads,
        attestation_state=attestation_state,
        launcher="process_pool",
        world_size=len(available_gpus),
        tp_size=tp_size,
        platform=detect_platform(torch_mod),
    )


def _worker_profile_attention_task(
    task_args: Tuple[int, int, Dict[str, Any], Dict[str, Any], Dict[str, Any]],
) -> Dict[str, Any]:
    """Worker function for multiprocessing standard attention profiling."""
    torch_module = _resolve_torch()
    gpu_id, gpu_local_idx, model_config_dict, wrapper_args, input_dict = task_args
    _validate_worker_gpu_state(torch_module, gpu_id, gpu_local_idx, "task")
    wrapper = _build_worker_attention_wrapper(model_config_dict, wrapper_args)
    attention_input = AttentionInput(
        batch_size=input_dict["batch_size"],
        prefill_chunk_size=input_dict["prefill_chunk_size"],
        kv_cache_size=input_dict["kv_cache_size"],
        is_prefill=input_dict["is_prefill"],
    )
    return wrapper.profile(attention_input)


def _worker_profile_mixed_attention_task(
    task_args: Tuple[int, int, Dict[str, Any], Dict[str, Any], Dict[str, Any]],
) -> Dict[str, Any]:
    """Worker function for multiprocessing mixed-batch attention profiling."""
    from frontier.profiling.attention.standalone.mixed_attention_input import (
        MixedAttentionInput,
    )

    torch_module = _resolve_torch()
    gpu_id, gpu_local_idx, model_config_dict, wrapper_args, mixed_input_dict = task_args
    _validate_worker_gpu_state(torch_module, gpu_id, gpu_local_idx, "mixed task")
    wrapper = _build_worker_attention_wrapper(model_config_dict, wrapper_args)
    mixed_input = MixedAttentionInput(
        seq_lens=list(mixed_input_dict["seq_lens"]),
        kv_cache_size=mixed_input_dict["kv_cache_size"],
        mode=mixed_input_dict["mode"],
    )
    return wrapper.profile_mixed(mixed_input)


def _worker_profile_true_mixed_attention_task(
    task_args: Tuple[int, int, Dict[str, Any], Dict[str, Any], Dict[str, Any]],
) -> Dict[str, Any]:
    """Worker function for multiprocessing true mixed-batch attention profiling."""
    from frontier.profiling.attention.standalone.true_mixed_batch_input import (
        TrueMixedBatchInput,
    )

    torch_module = _resolve_torch()
    gpu_id, gpu_local_idx, model_config_dict, wrapper_args, true_mixed_input_dict = task_args
    _validate_worker_gpu_state(torch_module, gpu_id, gpu_local_idx, "true mixed task")
    wrapper = _build_worker_attention_wrapper(model_config_dict, wrapper_args)
    true_mixed_input = TrueMixedBatchInput(
        prefill_seq_lens=list(true_mixed_input_dict["prefill_seq_lens"]),
        prefill_kv_cache_sizes=list(true_mixed_input_dict["prefill_kv_cache_sizes"]),
        decode_kv_cache_sizes=list(true_mixed_input_dict["decode_kv_cache_sizes"]),
    )
    return wrapper.profile_true_mixed(true_mixed_input)


def _run_standalone_profiling_execution(
    *,
    args: argparse.Namespace,
    model_config: ModelConfig,
    num_tensor_parallel_workers: int,
    items: List[Any],
    max_num_blocks: int,
    dtype: Any,
    pbar: Any,
    attestation_state: Dict[str, Any] | None,
    ray_method_name: str,
    single_method_name: str,
    worker_task_fn: Callable[..., Dict[str, Any]],
    serialize_item_fn: Callable[[Any], Dict[str, Any]],
    format_error_fn: Callable[[Dict[str, Any]], str],
    interrupt_label: str,
) -> pd.DataFrame:
    from frontier.profiling.attention.standalone.attention_wrapper import (
        AttentionWrapper,
    )

    bind_vllm_op_adapter(args.vllm_version)

    parallel_config = ParallelConfig(
        tensor_parallel_size=num_tensor_parallel_workers,
        pipeline_parallel_size=1,
    )
    all_results: list[Any] = []
    available_gpus = _resolve_available_gpus(args.num_gpus)
    actual_num_gpus = len(available_gpus)

    if actual_num_gpus < args.num_gpus:
        raise RuntimeError(
            f"Requested {args.num_gpus} GPUs but only found {actual_num_gpus} visible "
            f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')}). "
            "Please adjust --num_gpus or CUDA_VISIBLE_DEVICES."
        )

    wrapper_args = {
        "tensor_parallel_size": num_tensor_parallel_workers,
        "max_num_blocks": max_num_blocks,
        "max_model_len": args.max_model_len,
        "block_size": args.block_size,
        "attention_backend": args.attention_backend,
        "dtype": dtype,
        "profile_method": args.profile_method,
        "output_dir": args.output_dir,
        "vllm_version": args.vllm_version,
    }
    model_config_dict = model_config.to_dict()

    if not args.disable_ray:
        ray_mod = _resolve_ray()
        if ray_mod is None:
            raise RuntimeError("Ray is not available. Use --disable_ray flag.")
        promises = []
        model_wrapper_actor = ray_mod.remote(
            num_cpus=1,
            num_gpus=1,
        )(
            AttentionWrapper,
        ).options(runtime_env={"env_vars": {"KINETO_LOG_LEVEL": "5"}})

        model_wrappers = [
            model_wrapper_actor.remote(
                model_config,
                parallel_config,
                max_num_blocks,
                args.max_model_len,
                args.block_size,
                args.attention_backend,
                dtype,
                args.profile_method,
                args.output_dir,
                args.vllm_version,
            )
            for _ in range(args.num_gpus)
        ]
        _attest_ray_attention_wrappers(
            model_wrappers,
            args=args,
            tp_size=num_tensor_parallel_workers,
            attestation_state=attestation_state,
        )

        for item in items:
            worker_id = len(promises) % args.num_gpus
            remote_method = getattr(model_wrappers[worker_id], ray_method_name)
            promises.append(remote_method.remote(item))
            if len(promises) >= args.num_gpus:
                all_results.extend(ray_mod.get(promises))
                promises = []
            pbar.update(1)

        if promises:
            all_results.extend(ray_mod.get(promises))

    elif actual_num_gpus > 1:
        gpu_local_idx_map = {
            gpu_id: local_idx for local_idx, gpu_id in enumerate(available_gpus)
        }
        tasks_by_gpu: dict[int, list[Any]] = {gpu_id: [] for gpu_id in available_gpus}
        for idx, item in enumerate(items):
            gpu_id = available_gpus[idx % actual_num_gpus]
            gpu_local_idx = gpu_local_idx_map[gpu_id]
            tasks_by_gpu[gpu_id].append(
                (gpu_id, gpu_local_idx, model_config_dict, wrapper_args, serialize_item_fn(item))
            )

        ctx = mp.get_context("spawn")
        executors = []
        all_futures = []
        future_to_task = {}
        try:
            for gpu_id in available_gpus:
                executor = ProcessPoolExecutor(
                    max_workers=1,
                    mp_context=ctx,
                    initializer=_worker_init_gpu,
                    initargs=(gpu_id, gpu_local_idx_map[gpu_id], args.vllm_version),
                )
                executors.append(executor)
            _attest_process_pool_executors(
                executors,
                available_gpus,
                gpu_local_idx_map,
                model_config_dict,
                wrapper_args,
                tp_size=num_tensor_parallel_workers,
                attestation_state=attestation_state,
            )
            for executor, gpu_id in zip(executors, available_gpus):
                for task in tasks_by_gpu[gpu_id]:
                    future = executor.submit(worker_task_fn, task)
                    all_futures.append(future)
                    future_to_task[future] = task

            for future in as_completed(all_futures):
                try:
                    all_results.append(future.result())
                except Exception as exc:
                    task = future_to_task[future]
                    raise RuntimeError(format_error_fn(task[4])) from exc
                pbar.update(1)
        except KeyboardInterrupt:
            print(
                f"[INFO] KeyboardInterrupt received in {interrupt_label}. "
                "Cleaning up worker processes..."
            )
            raise
        finally:
            for executor in executors:
                executor.shutdown(wait=True, cancel_futures=True)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(available_gpus[0])
        torch_module = _resolve_torch()
        torch_module.cuda.set_device(0)

        wrapper = AttentionWrapper(
            model_config=model_config,
            parallel_config=parallel_config,
            max_num_blocks=max_num_blocks,
            max_model_len=args.max_model_len,
            block_size=args.block_size,
            attention_backend=args.attention_backend,
            dtype=dtype,
            profile_method=args.profile_method,
            output_dir=args.output_dir,
            vllm_version=args.vllm_version,
        )
        _attest_single_attention_wrapper(
            wrapper,
            args=args,
            tp_size=num_tensor_parallel_workers,
            attestation_state=attestation_state,
        )
        single_method = getattr(wrapper, single_method_name)
        for item in items:
            all_results.append(single_method(item))
            pbar.update(1)

    all_results = list(filter(None, all_results))
    if not all_results:
        return pd.DataFrame()

    df = pd.DataFrame(all_results)
    df = (
        pd.json_normalize(df["time_stats"])
        .add_prefix("time_stats.")
        .join(df.drop(columns=["time_stats"]))
    )
    return add_chunked_prefill_metadata(df)


def profile_model(
    args: argparse.Namespace,
    model: str,
    num_tensor_parallel_workers: int,
    input_combinations: List[AttentionInput],
    max_num_blocks: int,
    dtype: Any,
    pbar: Any,
    attestation_state: Dict[str, Any] | None = None,
):
    """Profile standard attention operations for one model on ``v0.10.2``."""
    from frontier.profiling.attention.main import _resolve_precision_for_model

    model_config = ModelConfig.from_model_name(model)
    resolved_dtype, _ = _resolve_precision_for_model(model_config, args.precision, model)
    return _run_standalone_profiling_execution(
        args=args,
        model_config=model_config,
        num_tensor_parallel_workers=num_tensor_parallel_workers,
        items=input_combinations,
        max_num_blocks=max_num_blocks,
        dtype=resolved_dtype,
        pbar=pbar,
        attestation_state=attestation_state,
        ray_method_name="profile",
        single_method_name="profile",
        worker_task_fn=_worker_profile_attention_task,
        serialize_item_fn=lambda item: {
            "batch_size": item.batch_size,
            "prefill_chunk_size": item.prefill_chunk_size,
            "kv_cache_size": item.kv_cache_size,
            "is_prefill": item.is_prefill,
        },
        format_error_fn=lambda d: (
            "Attention profiling task failed for "
            f"prefill_chunk_size={d['prefill_chunk_size']}, "
            f"kv_cache_size={d['kv_cache_size']}, "
            f"batch_size={d['batch_size']}, is_prefill={d['is_prefill']}."
        ),
        interrupt_label="attention multi-GPU profiling",
    )


def profile_mixed_prefill(
    args: argparse.Namespace,
    model: str,
    num_tensor_parallel_workers: int,
    mixed_input_combinations: List,
    max_num_blocks: int,
    dtype: Any,
    pbar: Any,
    attestation_state: Dict[str, Any] | None = None,
):
    """Profile mixed-length batch prefill attention for one model on ``v0.10.2``."""
    from frontier.profiling.attention.main import _resolve_precision_for_model

    model_config = ModelConfig.from_model_name(model)
    resolved_dtype, _ = _resolve_precision_for_model(model_config, args.precision, model)
    return _run_standalone_profiling_execution(
        args=args,
        model_config=model_config,
        num_tensor_parallel_workers=num_tensor_parallel_workers,
        items=mixed_input_combinations,
        max_num_blocks=max_num_blocks,
        dtype=resolved_dtype,
        pbar=pbar,
        attestation_state=attestation_state,
        ray_method_name="profile_mixed",
        single_method_name="profile_mixed",
        worker_task_fn=_worker_profile_mixed_attention_task,
        serialize_item_fn=lambda item: {
            "seq_lens": list(item.seq_lens),
            "kv_cache_size": item.kv_cache_size,
            "mode": item.mode,
        },
        format_error_fn=lambda d: (
            "Mixed attention profiling task failed for "
            f"seq_lens={d['seq_lens']}, kv_cache_size={d['kv_cache_size']}, "
            f"mode={d['mode']}."
        ),
        interrupt_label="mixed attention multi-GPU profiling",
    )


def profile_true_mixed_batches(
    args: argparse.Namespace,
    model: str,
    num_tensor_parallel_workers: int,
    true_mixed_input_combinations: List,
    max_num_blocks: int,
    dtype: Any,
    pbar: Any,
    attestation_state: Dict[str, Any] | None = None,
):
    """Profile true mixed prefill+decode batches for one model on ``v0.10.2``."""
    model_config = ModelConfig.from_model_name(model)
    return _run_standalone_profiling_execution(
        args=args,
        model_config=model_config,
        num_tensor_parallel_workers=num_tensor_parallel_workers,
        items=true_mixed_input_combinations,
        max_num_blocks=max_num_blocks,
        dtype=dtype,
        pbar=pbar,
        attestation_state=attestation_state,
        ray_method_name="profile_true_mixed",
        single_method_name="profile_true_mixed",
        worker_task_fn=_worker_profile_true_mixed_attention_task,
        serialize_item_fn=lambda item: {
            "prefill_seq_lens": list(item.prefill_seq_lens),
            "prefill_kv_cache_sizes": list(item.prefill_kv_cache_sizes),
            "decode_kv_cache_sizes": list(item.decode_kv_cache_sizes),
        },
        format_error_fn=lambda d: (
            "True mixed attention profiling task failed for "
            f"prefill_seq_lens={d['prefill_seq_lens']}, "
            f"prefill_kv_cache_sizes={d['prefill_kv_cache_sizes']}, "
            f"decode_kv_cache_sizes={d['decode_kv_cache_sizes']}."
        ),
        interrupt_label="true mixed attention multi-GPU profiling",
    )


__all__ = [
    "_QuarantineWritten",
    "_attest_process_pool_executors",
    "_attest_ray_attention_wrappers",
    "_attest_single_attention_wrapper",
    "_quarantine_attention_on_error",
    "_validate_attention_worker_payloads",
    "_worker_attest_attention_task",
    "_worker_init_gpu",
    "_worker_profile_attention_task",
    "_worker_profile_mixed_attention_task",
    "_worker_profile_true_mixed_attention_task",
    "profile_mixed_prefill",
    "profile_model",
    "profile_true_mixed_batches",
]
