"""Collective profiling entrypoint for CUDA/NCCL and ROCm/RCCL systems."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import socket
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
from tqdm import tqdm

try:
    import ray

    RAY_AVAILABLE = True
except ImportError:
    ray = None
    RAY_AVAILABLE = False

from frontier.config.vllm_versions import profiling_data_dir
from frontier.profiling.common.version_args import add_vllm_version_argument
from frontier.logger import init_logger
from frontier.profiling.collectives.collectives_input import (
    CollectivesInput,
    SUPPORTED_COLLECTIVE_PRECISIONS,
    precision_to_dtype as _precision_to_dtype,
)
from frontier.profiling.common.accelerator import get_available_gpu_ids
from frontier.profiling.common.vllm_compat import check_vllm_version
from frontier.profiling.common.worker_attestation import (
    attest_worker_runtime,
    detect_platform,
    ensure_unverified_runtime_output_allowed,
    run_preflight_version_and_dependency_checks,
    sidecar_path_for,
    validate_worker_payloads_or_quarantine,
    write_unverified_debug_quarantine,
    write_verified_provenance_sidecar,
)
from frontier.profiling.collectives.collectives_input import get_collectives_inputs
from frontier.provenance import StagedGenerationPublisher, atomic_write_text
from frontier.provenance.contract import DeclaredInstrumentation, LaunchTopology

logger = init_logger(__name__)

def parse_args(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(description="GPU collective profiling")
    add_vllm_version_argument(parser)
    parser.add_argument(
        "--disable_ray",
        action="store_true",
        help="Use local multiprocessing instead of Ray (single-node only).",
    )
    parser.add_argument(
        "--num_gpus",
        type=int,
        default=8,
        help="Number of visible GPUs available to the local runner.",
    )
    parser.add_argument(
        "--num_workers_per_node_combinations",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8],
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory for profiling results",
    )
    parser.add_argument(
        "--max_collective_size",
        type=int,
        default=4096 * 8192,
        help="Maximum number of elements involved in the collective",
    )
    parser.add_argument(
        "--collective",
        default="all_reduce",
        choices=["all_reduce", "send_recv"],
        help="Collective to profile",
    )
    parser.add_argument(
        "--precision",
        type=str,
        default="FP16",
        choices=SUPPORTED_COLLECTIVE_PRECISIONS,
        help="Profiling precision type (default: %(default)s)",
    )
    parser.add_argument(
        "--dtype",
        dest="precision",
        type=str,
        choices=SUPPORTED_COLLECTIVE_PRECISIONS,
        help="Alias for --precision.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print the collective profiling plan as JSON and exit without torch, ray, or GPUs.",
    )
    args = parser.parse_args(argv)

    if args.num_gpus <= 0:
        parser.error("--num_gpus must be positive")
    if any(value <= 0 for value in args.num_workers_per_node_combinations):
        parser.error("--num_workers_per_node_combinations must be positive")

    args.default_output = args.output_dir is None
    if args.default_output:
        args.output_dir = os.path.join(profiling_data_dir(args.vllm_version), "network", datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    else:
        args.output_dir = os.path.join(
            args.output_dir,
            "collective",
            datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
        )
    return args


def _configure_collective_environment() -> None:
    # Ray can set this variable, but graph/profiler combinations in the legacy
    # runner reject it. These NCCL names are also honored by RCCL on ROCm.
    os.environ.pop("NCCL_ASYNC_ERROR_HANDLING", None)
    os.environ["NCCL_GRAPH_MIXING_SUPPORT"] = "0"
    os.environ["KINETO_LOG_LEVEL"] = "5"
    os.environ["NCCL_IGNORE_DISABLED_P2P"] = "1"


def _find_free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _local_collective_worker(
    rank: int,
    collectives_input: CollectivesInput,
    max_devices_per_node: int,
    master_port: int,
    result_queue: Any,
    vllm_version: str | None = None,
) -> None:
    import torch

    from frontier.profiling.collectives.collectives_wrapper import CollectiveWrapper

    _configure_collective_environment()
    torch.cuda.set_device(rank)
    try:
        torch.distributed.init_process_group(
            backend="nccl",
            rank=rank,
            world_size=collectives_input.num_workers,
            init_method=f"tcp://127.0.0.1:{master_port}",
        )
        worker_receipt: dict[str, Any] | None = None
        if vllm_version is not None:
            platform = detect_platform(torch)
            executed_provider = "rccl" if platform == "rocm" else "nccl"
            try:
                receipt = attest_worker_runtime(
                    vllm_version_label=vllm_version,
                    op_family="collectives",
                    mode="native",
                    executed_provider=executed_provider,
                    declared_instrumentation=DeclaredInstrumentation(
                        kind="collective_observer",
                        hooks=("CudaTimer",),
                    ),
                    worker_kind="process_pool_worker",
                    global_rank=rank,
                    local_rank=rank,
                    platform=platform,
                    torch_module=torch,
                )
                worker_receipt = receipt.to_dict()
                local_attest: tuple[dict[str, Any] | None, str | None] = (worker_receipt, None)
            except Exception as exc:
                local_attest = (None, f"rank {rank}: {exc}")
            gathered_attest: list[Any] = [None] * collectives_input.num_workers
            torch.distributed.all_gather_object(gathered_attest, local_attest)
            attest_errors = [err for _, err in gathered_attest if err is not None]
            if attest_errors:
                result_queue.put(
                    {"rank": rank, "error": "; ".join(attest_errors), "receipt": None, "result": None}
                )
                return
        wrapper = CollectiveWrapper(
            rank=rank,
            num_workers=collectives_input.num_workers,
            comm_id=master_port,
            size=collectives_input.collective_size,
            collective=collectives_input.collective,
            devices_per_node=collectives_input.num_workers_per_node,
            max_devices_per_node=max_devices_per_node,
            dtype=_precision_to_dtype(collectives_input.precision),
        )
        result = wrapper.profile()
        if rank == 0 and not result["time_stats"]:
            raise RuntimeError(
                "The GPU profiler did not capture a collective kernel. "
                "Check Kineto NCCL/RCCL tracing support in this PyTorch build."
            )
        result_queue.put(
            {
                "rank": rank,
                "error": None,
                "receipt": worker_receipt,
                "result": result if rank == 0 else None,
            }
        )
        torch.distributed.barrier()
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def _run_local_collective(
    collectives_input: CollectivesInput,
    max_devices_per_node: int,
    *,
    vllm_version: str | None = None,
    allow_unverified_runtime: bool = False,
    target_path: Path | None = None,
    suppressed_paths: tuple[Path, ...] = (),
) -> tuple[dict | None, tuple[Any, ...], LaunchTopology | None, Path | None]:
    import torch
    import torch.multiprocessing as mp

    context = mp.get_context("spawn")
    result_queue = context.SimpleQueue()
    mp.spawn(
        _local_collective_worker,
        args=(
            collectives_input,
            max_devices_per_node,
            _find_free_local_port(),
            result_queue,
            vllm_version,
        ),
        nprocs=collectives_input.num_workers,
        join=True,
    )
    rank_messages = [result_queue.get() for _ in range(collectives_input.num_workers)]
    errors = sorted({msg["error"] for msg in rank_messages if msg.get("error")})
    if errors:
        if allow_unverified_runtime and target_path is not None:
            qpath = write_unverified_debug_quarantine(
                target_path=target_path,
                default_stem=target_path.stem,
                vllm_version_label=vllm_version or "",
                producer_family="collectives",
                op_family="collectives",
                execution_mode="native",
                executed_provider="nccl",
                errors=tuple(errors),
                suppressed_production_paths=suppressed_paths,
            )
            return None, (), None, qpath
        raise RuntimeError("; ".join(errors))

    receipts = [msg["receipt"] for msg in sorted(rank_messages, key=lambda m: int(m["rank"]))]
    topology = LaunchTopology(
        launcher="process_pool",
        world_size=collectives_input.num_workers,
        nnodes=1,
        nproc_per_node=collectives_input.num_workers,
        tp_size=1,
    )
    validated_receipts = ()
    if vllm_version is not None and target_path is not None:
        if any(r is None for r in receipts):
            raise RuntimeError("Missing worker receipt from local collective worker rank")
        validated_receipts, qpath = validate_worker_payloads_or_quarantine(
            receipts,
            allow_unverified_runtime=allow_unverified_runtime,
            target_path=target_path,
            default_stem=target_path.stem,
            vllm_version_label=vllm_version,
            platform=detect_platform(torch),
            producer_family="collectives",
            op_family="collectives",
            execution_mode="native",
            launch_topology=topology,
            suppressed_production_paths=suppressed_paths,
            allow_shared_device_uuid=(collectives_input.num_workers == 1),
        )
        if qpath is not None:
            return None, (), None, qpath

    rank0_result = next(
        (msg["result"] for msg in rank_messages if int(msg["rank"]) == 0 and msg.get("result") is not None),
        None,
    )
    if rank0_result is None:
        raise RuntimeError("Rank 0 did not emit collective profiling stats")
    return rank0_result, validated_receipts, topology, None


def _create_ray_runner_pool():
    from frontier.profiling.collectives.benchmark_runner import BenchmarkRunner

    total_gpus_available = int(ray.cluster_resources()["GPU"])
    logger.info("Total GPUs available: %s", total_gpus_available)
    if total_gpus_available <= 0:
        raise RuntimeError("No GPUs are available to Ray.")

    all_node_ips = [node["NodeName"] for node in ray.nodes()]
    logger.info("All node IPs: %s", all_node_ips)
    if not all_node_ips:
        raise RuntimeError("Ray did not report any nodes.")

    num_nodes = len(all_node_ips)
    gpus_per_node = total_gpus_available // num_nodes
    runner_pool = []
    for gpu_id in range(total_gpus_available):
        node_ip = all_node_ips[gpu_id // gpus_per_node]
        runner_pool.append(
            BenchmarkRunner.options(
                resources={f"node:{node_ip}": 0.01}
            ).remote(gpu_id, gpus_per_node, all_node_ips[0])
        )
    return total_gpus_available, num_nodes, runner_pool


def _profile_with_ray(collectives_inputs, runner_pool) -> list[dict]:
    all_results = []
    for collectives_input in tqdm(collectives_inputs):
        promises = [
            runner.run_collective.remote(collectives_input)
            for runner in runner_pool
        ]
        results = ray.get(promises)
        active = [r for r in results if r is not None]
        if active:
            rank0 = next((r for r in active if r.get("rank") == 0), active[0])
            all_results.append(rank0)
    return all_results


def _profile_locally(
    collectives_inputs,
    num_gpus: int,
    *,
    vllm_version: str | None = None,
    allow_unverified_runtime: bool = False,
    target_path: Path | None = None,
    suppressed_paths: tuple[Path, ...] = (),
) -> tuple[list[dict], tuple[Any, ...], LaunchTopology | None, Path | None]:
    all_results: list[dict] = []
    best_receipts: tuple[Any, ...] = ()
    best_topology: LaunchTopology | None = None
    for collectives_input in tqdm(collectives_inputs):
        result, receipts, topology, qpath = _run_local_collective(
            collectives_input,
            num_gpus,
            vllm_version=vllm_version,
            allow_unverified_runtime=allow_unverified_runtime,
            target_path=target_path,
            suppressed_paths=suppressed_paths,
        )
        if qpath is not None:
            return [], (), None, qpath
        if result is not None:
            all_results.append(result)
        if receipts and (not best_receipts or len(receipts) >= len(best_receipts)):
            best_receipts = receipts
            best_topology = topology
    return all_results, best_receipts, best_topology, None


def _write_results(
    all_results: list[dict],
    args,
    *,
    output_dir: str | Path | None = None,
) -> str:
    if not all_results:
        raise RuntimeError("No valid collective profiling configurations were generated.")
    frame = pd.DataFrame(all_results)
    frame = (
        pd.json_normalize(frame["time_stats"])
        .add_prefix("time_stats.")
        .join(frame.drop(columns=["time_stats"]))
    )
    frame["profiling_precision"] = args.precision
    target_dir = Path(args.output_dir if output_dir is None else output_dir)
    output_path = target_dir / f"{args.collective}.csv"
    atomic_write_text(output_path, frame.to_csv(index=False))
    return str(output_path)


def _dry_run(args: argparse.Namespace) -> dict[str, Any]:
    """Plan collective profiling workloads on CPU without torch, ray, or GPUs."""
    collectives_inputs = get_collectives_inputs(
        num_nodes=1,
        num_workers_per_node_combinations=args.num_workers_per_node_combinations,
        max_collective_size=args.max_collective_size,
        collective=args.collective,
        total_gpus_available=args.num_gpus,
        precision=args.precision,
    )
    return {
        "vllm_version": args.vllm_version,
        "collective": args.collective,
        "precision": args.precision,
        "num_gpus": args.num_gpus,
        "num_workers_per_node_combinations": list(args.num_workers_per_node_combinations),
        "max_collective_size": args.max_collective_size,
        "output_dir": args.output_dir,
        "worker_counts": sorted({item.num_workers for item in collectives_inputs}),
        "num_collective_sizes": len({item.collective_size for item in collectives_inputs}),
        "profiled_steps": len(collectives_inputs),
    }


def main():
    args = parse_args()
    if args.dry_run:
        print(json.dumps(_dry_run(args), indent=2))
        return
    if args.default_output and os.path.exists(args.output_dir):
        raise FileExistsError(f"Output directory {args.output_dir} already exists")
    output_path_target = Path(args.output_dir) / f"{args.collective}.csv"
    suppressed_paths = (output_path_target, sidecar_path_for(output_path_target))
    allow_unverified = bool(getattr(args, "allow_unverified_runtime", False))
    ensure_unverified_runtime_output_allowed(
        suppressed_paths, allow_unverified_runtime=allow_unverified
    )
    quarantine_path = run_preflight_version_and_dependency_checks(
        allow_unverified_runtime=allow_unverified,
        target_path=output_path_target,
        default_stem=output_path_target.stem,
        vllm_version_label=args.vllm_version,
        producer_family="collectives",
        op_family="collectives",
        execution_mode="native",
        check_fn=lambda: check_vllm_version(args.vllm_version),
        executed_provider="nccl",
        suppressed_production_paths=suppressed_paths,
    )
    if quarantine_path is not None:
        return

    if args.disable_ray:
        available_gpus = get_available_gpu_ids(args.num_gpus)
        logger.info(
            "Local collective profiling on %s visible GPUs: %s",
            len(available_gpus),
            available_gpus,
        )
        total_gpus_available = len(available_gpus)
        num_nodes = 1
        runner_pool = None
    else:
        if not RAY_AVAILABLE:
            raise RuntimeError(
                "Ray is not installed. Use --disable_ray for native single-node "
                "multiprocessing."
            )
        ray.init()
        total_gpus_available, num_nodes, runner_pool = _create_ray_runner_pool()

    collectives_inputs = get_collectives_inputs(
        num_nodes=num_nodes,
        num_workers_per_node_combinations=args.num_workers_per_node_combinations,
        max_collective_size=args.max_collective_size,
        collective=args.collective,
        total_gpus_available=total_gpus_available,
        precision=args.precision,
    )
    validated_receipts: tuple[Any, ...] = ()
    topology: LaunchTopology | None = None
    platform = "cuda"
    if args.disable_ray:
        all_results, validated_receipts, topology, qpath = _profile_locally(
            collectives_inputs,
            total_gpus_available,
            vllm_version=args.vllm_version,
            allow_unverified_runtime=allow_unverified,
            target_path=output_path_target,
            suppressed_paths=suppressed_paths,
        )
        if qpath is not None:
            return
        if validated_receipts:
            import torch

            platform = detect_platform(torch)
    else:
        import torch

        platform = detect_platform(torch)
        nproc = max(1, total_gpus_available // max(1, num_nodes))
        topology = LaunchTopology(
            launcher="ray",
            world_size=len(runner_pool),
            nnodes=max(1, num_nodes),
            nproc_per_node=nproc,
            tp_size=1,
        )
        try:
            receipt_payloads = ray.get(
                [runner.attest_runtime.remote(vllm_version=args.vllm_version) for runner in runner_pool]
            )
        except Exception as exc:
            if allow_unverified:
                write_unverified_debug_quarantine(
                    target_path=output_path_target,
                    default_stem=output_path_target.stem,
                    vllm_version_label=args.vllm_version,
                    producer_family="collectives",
                    op_family="collectives",
                    execution_mode="native",
                    executed_provider="rccl" if platform == "rocm" else "nccl",
                    errors=(str(exc),),
                    suppressed_production_paths=suppressed_paths,
                    launch_topology=topology,
                )
                return
            raise
        validated_receipts, qpath = validate_worker_payloads_or_quarantine(
            receipt_payloads,
            allow_unverified_runtime=allow_unverified,
            target_path=output_path_target,
            default_stem=output_path_target.stem,
            vllm_version_label=args.vllm_version,
            platform=platform,
            producer_family="collectives",
            op_family="collectives",
            execution_mode="native",
            launch_topology=topology,
            suppressed_production_paths=suppressed_paths,
            allow_shared_device_uuid=(len(runner_pool) == 1),
        )
        if qpath is not None:
            return
        all_results = _profile_with_ray(collectives_inputs, runner_pool)

    if validated_receipts and topology is not None:
        out_dir = Path(args.output_dir)
        publisher = StagedGenerationPublisher(out_dir, "collectives")
        staged_csv = Path(_write_results(all_results, args, output_dir=publisher.gen_dir))
        flat_csv = out_dir / f"{args.collective}.csv"
        publisher.register_artifact(
            flat_csv.name,
            flat_csv.name,
            "KINETO",
            flat_path=flat_csv,
        )
        flat_sidecar = sidecar_path_for(flat_csv)
        staged_sidecar = publisher.staged_path(flat_sidecar.name)
        provenance_env, written_sidecar = write_verified_provenance_sidecar(
            primary_artifact_path=staged_csv,
            artifact_paths=(staged_csv,),
            vllm_version_label=args.vllm_version,
            platform=platform,
            op_family="collectives",
            producer_family="collectives",
            execution_mode="native",
            measurement_family="KINETO",
            launch_topology=topology,
            participant_receipts=validated_receipts,
            device_sku=validated_receipts[0].device_name,
            allow_shared_device_uuid=(topology.world_size == 1),
            v1_sidecar={
                "collective": args.collective,
                "precision": args.precision,
                "num_workers_per_node_combinations": list(args.num_workers_per_node_combinations),
            },
            sidecar_output_path=staged_sidecar,
        )
        publisher.register_mirror(written_sidecar.name, flat_sidecar)
        publisher.commit(
            provenance=provenance_env,
            expected_cases=(f"{args.collective}:{args.precision}",),
        )
        output_path = str(flat_csv)
    else:
        output_path = _write_results(all_results, args)
    logger.info("Wrote collective profiling results to %s", output_path)


if __name__ == "__main__":
    main()
