"""Measure the collectives of a vLLM v0.28 forward pass on serving process groups.

Run one process per GPU under ``torchrun`` with ``WORLD_SIZE`` equal to
TP x DP. Each process initializes vLLM's distributed state the way a vLLM
worker does (``init_worker_distributed_environment`` with the external-launcher
backend) and calls the vLLM ``GroupCoordinator`` APIs, so vLLM itself selects
the communicator: FlashInfer, custom all-reduce, symmetric memory, PyNccl, or grouped
broadcast/reduce for uneven ``all_gatherv``/``reduce_scatterv`` sizes.

Each repeat runs ``calls_per_repeat`` back-to-back calls between CUDA events
after a CPU barrier on the call's group; the per-call time of a repeat is the
maximum over ranks, which is the time the slowest participant spends in the
collective. The primary time queues the launches behind a GPU sleep that starts
on every rank when a one-element all-reduce on the group's device group
completes, so it measures device work from aligned device start times; a
second, launch-inclusive time is kept alongside (``CollectiveRunner.time_call``).
Kernel names are recorded in a separate pass after all timings, so the profiler
is never active before a timed repeat.

The plan runs ``passes`` times, each pass in an order shuffled with
``shuffle_seed + pass`` and identical on every rank. Rank 0 appends one JSON
line per (pass, scenario, collective) to ``<output_dir>/measurements.jsonl``,
one line of kernel names per case to ``kernels.jsonl``, and writes
``summary.csv`` with one row per pass and group payload, ``forward_totals.csv``
with one row per pass and, for TP all-reduce, ``all_reduce.csv`` in the
network-profile format read by the Vidur CC backend. ``--resummarize DIR``
rewrites those three files from the raw logs of a finished run.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import socket
import statistics
import time
from dataclasses import replace
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
from unittest.mock import patch

from frontier.profiling.common.offline_provenance import (
    RawInputSpec,
    add_parent_evidence_arguments,
    quarantine_or_raise,
    validate_offline_lineage,
    write_offline_provenance_sidecar,
)
from frontier.profiling.common.runtime_identity import collect_device_uuid
from frontier.profiling.common.version_args import add_vllm_version_argument
from frontier.profiling.common.vllm_compat import check_vllm_version
from frontier.profiling.common.worker_attestation import (
    attest_worker_runtime,
    capture_physical_launcher_identity,
    detect_platform,
    ensure_unverified_runtime_output_allowed,
    run_preflight_version_and_dependency_checks,
    validate_worker_payloads_or_quarantine,
    write_unverified_debug_quarantine,
    write_verified_provenance_sidecar,
)
from frontier.provenance import StagedGenerationPublisher, atomic_write_text
from frontier.provenance.contract import DeclaredInstrumentation, LaunchTopology
from frontier.profiling.collectives.all_to_allv import (
    all_to_allv_plan, case_manifest, fingerprint, index_cases, prepare_exchange,
    validated_measurements,
)
from frontier.profiling.collectives.vllm_dsv4_forward_collectives import (
    DeepseekV4Shape,
    dsv4_plan,
)
from frontier.profiling.collectives.vllm_forward_collectives import (
    AllToAllvCall,
    CollectiveCall,
    ModelShape,
    ServingParallelism,
    call_bytes,
    dp1_plan,
    forward_collectives,
    group_members,
    scenarios_from_grid,
)

RUN_SETTINGS = ("warmup_calls", "repeats", "calls_per_repeat", "passes", "shuffle_seed")
# An in-band NCCL log boundary, distinct from the four-byte alignment AllReduce.
TUNING_WARMUP_END_BYTES = 8
# The queued timing budgets this multiple of the measured CPU enqueue window.
# The begin-event query verifies the ordering for every measured repeat.
QUEUE_SLEEP_MARGIN = 2.0
# Length of the GPU sleep that converts microseconds to torch.cuda._sleep cycles.
SLEEP_CALIBRATION_CYCLES = 10_000_000
# Kernel namespaces from FlashInfer's trtllm_allreduce headers, torch's
# symmetric-memory kernels, vLLM custom all-reduce, and NCCL respectively.
COMMUNICATOR_KERNEL_MARKERS = {
    "flashinfer_trtllm": ("flashinfer::trtllm_allreduce",),
    "symmetric_memory": ("multimem_all_reduce_kernel", "two_shot_all_reduce_kernel"),
    "custom_all_reduce": ("vllm::cross_device_reduce_",),
    "nccl": ("nccldevkernel", "ncclkernel"),
}
VLLM_ENVIRONMENT = (
    "VLLM_ALLREDUCE_USE_FLASHINFER", "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC",
    "VLLM_ALLREDUCE_USE_SYMM_MEM", "VLLM_USE_NCCL_SYMM_MEM",
    "VLLM_FLASHINFER_ALLREDUCE_BACKEND", "VLLM_BATCH_INVARIANT", "VLLM_USE_V2_MODEL_RUNNER",
)


def actual_communicator(op: str, kernels: list[str]) -> str:
    """Classify observed kernels, never the enabled backends or payload size.

    Uneven TP lanes may use different communicators in the same case, so keep
    every observed communicator. Copy kernels do not identify a communicator.
    """
    if op == "cpu_all_reduce":
        return "host_gloo"
    names = [name.lower() for name in kernels]
    observed = [comm for comm, markers in COMMUNICATOR_KERNEL_MARKERS.items()
                if any(marker in name for marker in markers for name in names)]
    return ";".join(observed) if observed else "unknown"


def runtime_environment(vllm_envs) -> dict:
    """Record image-resolved defaults and overrides without changing any env var."""
    return {
        "vllm_environment": {
            name: {"value": getattr(vllm_envs, name),
                   "environment_override": os.environ.get(name),
                   "source": "environment" if name in os.environ else "image_default"}
            for name in VLLM_ENVIRONMENT if name in vllm_envs.environment_variables
        },
        "nccl_environment": {name: value for name, value in sorted(os.environ.items())
                             if name.startswith("NCCL_")},
        "nccl_log_destination": os.environ.get("NCCL_DEBUG_FILE", "stderr (stage wrapper log)"),
    }


def collective_runtime_policy(runtime):
    """Execution-affecting actual runtime receipts, excluding diagnostic paths."""
    policy={k:runtime[k] for k in ("torch","vllm","enabled_communicators","pynccl_versions",
        "disable_custom_all_reduce","disable_nccl_for_dp_synchronization",
        "vllm_environment","nccl_environment")}
    policy["nccl_environment"]={k:v for k,v in policy["nccl_environment"].items()
        if k not in ("NCCL_DEBUG","NCCL_DEBUG_SUBSYS","NCCL_DEBUG_FILE")}
    return policy


def native_collective_runtime(torch, vllm_config, groups):
    import vllm
    from vllm import envs
    enabled={};versions={}
    for name,group in groups.items():
        comm=group.device_communicator
        enabled[name]={attr:getattr(comm,attr,None) is not None and
            not getattr(getattr(comm,attr),"disabled",False)
            for attr in ("pynccl_comm","ca_comm","symm_mem_comm","fi_ar_comm",
                         "fi_pcie_ipc_ar_comm","qr_comm","all2all_manager")}
        custom = getattr(comm, "ca_comm", None)
        if custom is not None:
            enabled[name]["custom_collectives"] = {
                "mnnvl_multicast_ptr": bool(getattr(custom, "mnnvl_multicast_ptr", 0)),
                **{attr: getattr(custom, attr, None) for attr in (
                    "max_mnnvl_all_gather_size", "max_mnnvl_reduce_scatter_size",
                    "max_all_gather_size", "max_reduce_scatter_size", "fully_connected")},
            }
        versions[name]=comm.pynccl_comm.nccl_version if enabled[name]["pynccl_comm"] else None
    return dict(torch=torch.__version__,vllm=vllm.__version__,enabled_communicators=enabled,
        pynccl_versions=versions,disable_custom_all_reduce=vllm_config.parallel_config.disable_custom_all_reduce,
        disable_nccl_for_dp_synchronization=vllm_config.parallel_config.disable_nccl_for_dp_synchronization,
        **runtime_environment(envs))


def observe_collective_execution(group, inputs, operation, *, output=None):
    """Observe one untimed native invocation without guessing its selected branch."""
    policy=dict(branches=[],buffers={},diagnostic_errors=[])
    with ExitStack() as stack:
        try:
            from vllm.distributed.device_communicators.pynccl_allocator import is_symmetric_memory_tensor
            policy["buffers"]=dict(input_registered=[is_symmetric_memory_tensor(t) for t in inputs],
                supplied_output=output is not None,output_registered=None if output is None else is_symmetric_memory_tensor(output))
            comm=group.device_communicator
            targets=[("",comm, ("_all_gather_symm_mem","_all_gather_batched_symm_mem","_reduce_scatter_symm_mem"))]
            import torch
            targets += [("torch.distributed.",torch.distributed,("all_reduce",))]
            if hasattr(torch.ops.vllm,"all_reduce_symmetric_with_copy"):
                targets.append(("torch.ops.vllm.",torch.ops.vllm,("all_reduce_symmetric_with_copy",)))
            methods=("all_gatherv","all_gather","reduce_scatterv","reduce_scatter","all_reduce",
                "quick_all_reduce","custom_all_reduce","custom_reduce_scatter","custom_all_gather")
            for name in ("pynccl_comm","ca_comm","symm_mem_comm","fi_ar_comm","qr_comm","fi_pcie_ipc_ar_comm"):
                target=getattr(comm,name,None)
                if target is not None: targets.append((name+".",target,methods))
            for prefix,target,names in targets:
                for name in names:
                    if not hasattr(target,name): continue
                    original=getattr(target,name)
                    @wraps(original)
                    def observed(*a,_original=original,_label=prefix+name,**kw):
                        policy["branches"].append(_label)
                        return _original(*a,**kw)
                    stack.enter_context(patch.object(target,name,observed))
        except Exception as error:
            policy["diagnostic_errors"].append(repr(error))
        result=operation()
        try:
            if output is not None:
                policy["buffers"].update(input_output_alias=any(t.data_ptr()==output.data_ptr() for t in inputs),
                    return_output_alias=result.data_ptr()==output.data_ptr())
        except Exception as error:
            policy["diagnostic_errors"].append(repr(error))
    return result,policy


def active_dp_rails(parallel: ServingParallelism, call: CollectiveCall,
                    scenario=None, isolated: bool = False) -> tuple[int, ...]:
    """Active DP groups: native device rails, or the one host-sync rail."""
    if call.op == "cpu_all_reduce" or isolated:
        return (0,)
    rails = getattr(scenario, "active_dp_rails", None)
    return tuple(range(parallel.tensor_parallel_size)) if rails is None else rails


def pass_order(items: list, shuffle_seed: int, pass_index: int) -> list:
    """``items`` in the order of one pass; every rank derives the same order."""
    order = list(items)
    random.Random(shuffle_seed + pass_index).shuffle(order)
    return order


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


def critical_path(per_rank: list) -> list[float]:
    """Slowest participating rank of each repeat."""
    return [max(values) for values in zip(*(r for r in per_rank if r is not None))]


def last_entry(per_rank: list, group_ranks: list[list[int]], calls_per_repeat: int) -> list[float]:
    """The collective's own duration of each (group, repeat), pooled over groups.

    In a repeat of several back-to-back calls every rank of a group waits in the
    collective until the last one enters, so the shortest rank's time is the
    collective's own duration and the longer times of the others are entry skew.
    In a repeat of one call the ranks start together and no later call waits for
    a rank, so the collective ends with its slowest rank and the longest rank's
    time is the duration. Groups are pooled rather than reduced, so a sample
    never takes the slowest of several concurrent groups.
    """
    rank_time = max if calls_per_repeat == 1 else min
    samples = []
    for members in group_ranks:
        timings = [per_rank[rank] for rank in members]
        samples += [rank_time(values) for values in zip(*(t for t in timings if t is not None))]
    return samples


def payload_groups(record: dict) -> dict[int, list[list[int]]]:
    """Groups of one measurement keyed by the rows of their largest rank.

    A TP group lies inside one DP rank, so DP ranks with uneven tokens give TP
    groups of different payloads; a DP group spans every DP rank and gives one.
    """
    groups: dict[int, list[list[int]]] = {}
    for members in record["group_ranks"]:
        groups.setdefault(max(record["shard_rows"][rank] for rank in members), []).append(members)
    return groups


def summarize(record: dict) -> list[dict]:
    """Reduce per-rank repeat timings of one measurement to one row per group payload.

    Each row covers only the ranks of its groups; ``group_rows`` is the rows of
    their largest rank, and its byte columns are that rank's.
    ``last_entry_median_us`` is the collective's own duration and prices the
    measured CC backend; the critical-path columns keep entry skew as a diagnostic.
    """
    largest = max(record["shard_rows"])
    rows = []
    for group_rows, groups in sorted(payload_groups(record).items(), reverse=True):
        ranks = {rank for members in groups for rank in members}
        own = {column: [v if rank in ranks else None for rank, v in enumerate(record[column])]
               for column in ("per_rank_call_us", "per_rank_launch_call_us", "per_rank_queue_held")}
        critical = critical_path(own["per_rank_call_us"])
        launch = critical_path(own["per_rank_launch_call_us"])
        held = [h for rank in own["per_rank_queue_held"] if rank is not None for h in rank]
        payload_bytes = {}
        for column in ("max_input_bytes", "max_output_bytes"):
            if group_rows == largest:
                payload_bytes[column] = record[column]
                continue
            row_bytes, remainder = divmod(record[column], largest)
            if remainder:
                raise ValueError(f"{record['scenario']}/{record['call']}: {column} "
                                 f"{record[column]} is not linear in {largest} rows")
            payload_bytes[column] = row_bytes * group_rows
        rows.append({
            "pass": record["pass"],
            "scenario": record["scenario"], "call": record["call"], "op": record["op"],
            "group": record["group"], "group_size": record["group_size"],
            "cuda_graph": record["cuda_graph"], "calls_per_forward": record["calls_per_forward"],
            "tokens_per_dp_rank": "/".join(map(str, record["tokens_per_dp_rank"])),
            **payload_bytes,
            "useful_tokens_per_dp_rank": "/".join(map(str, record["useful_tokens_per_dp_rank"])),
            "padded_tokens_per_dp_rank": "/".join(map(str, record["padded_tokens_per_dp_rank"])),
            "dtypes": ";".join(record["dtypes"]),
            "columns": "/".join(map(str, record["columns"])),
            "concurrent_dp_rails": record["concurrent_dp_rails"],
            "participating_ranks": "/".join(
                map(str, (r for r in record["participating_ranks"] if r in ranks))),
            "group_ranks": json.dumps(groups),
            "timing_domain": "host" if record["op"] == "cpu_all_reduce" else "device",
            "communicator": actual_communicator(record["op"], record["kernels"]),
            "median_us": statistics.median(critical), "mean_us": statistics.fmean(critical),
            "std_us": statistics.pstdev(critical), "min_us": min(critical),
            "max_us": max(critical), "p10_us": _percentile(critical, 0.1),
            "p90_us": _percentile(critical, 0.9),
            "launch_median_us": statistics.median(launch) if launch else None,
            "queue_held_fraction": sum(held) / len(held) if held else None,
            "kernels": ";".join(record["kernels"]),
            "last_entry_median_us": statistics.median(last_entry(
                record["per_rank_call_us"], groups, record["calls_per_repeat"])),
            "group_rows": group_rows,
        })
    return rows


def forward_totals(summary_rows: list[dict]) -> list[dict]:
    """Per-pass, per-scenario communication time of one forward pass (median-based).

    A call measured at several group payloads counts its slowest one.
    """
    totals: dict[tuple, dict] = {}
    for row in summary_rows:
        total = totals.setdefault((row["pass"], row["scenario"]), {
            "pass": row["pass"], "scenario": row["scenario"], "cuda_graph": row["cuda_graph"],
            "tokens_per_dp_rank": row["tokens_per_dp_rank"],
            "forward_device_comm_us": 0.0, "forward_host_comm_us": 0.0})
        total["cuda_graph"] = total["cuda_graph"] or row["cuda_graph"]
        call_us = row["calls_per_forward"] * row["median_us"]
        counted = total.get(f"{row['call']}_us", 0.0)
        if call_us > counted:
            total[f"forward_{row['timing_domain']}_comm_us"] += call_us - counted
            total[f"{row['call']}_us"] = call_us
    return list(totals.values())


def network_all_reduce_rows(summary_rows: list[dict], gpus_per_node: int) -> list[dict]:
    """TP all-reduce rows in the ``data/profiling/vllm/<version>/network/<device>/all_reduce.csv`` schema.

    ``size`` is in bytes and times are in milliseconds, as the Vidur CC backend
    reads them. Only eager TP groups within one node qualify, because the
    backend filters ``devices_per_node == num_workers``. Every measurement is
    kept; the backend fits a regression over size. The backend reads the
    median, which is the last-entry duration; min, max, mean and std remain
    critical-path diagnostics.
    """
    rows = [{
        "time_stats.all_reduce.min": row["min_us"] / 1e3,
        "time_stats.all_reduce.max": row["max_us"] / 1e3,
        "time_stats.all_reduce.mean": row["mean_us"] / 1e3,
        "time_stats.all_reduce.median": row["last_entry_median_us"] / 1e3,
        "time_stats.all_reduce.std": row["std_us"] / 1e3,
        "rank": 0, "num_workers": row["group_size"], "size": row["max_input_bytes"],
        "collective": "all_reduce", "devices_per_node": row["group_size"],
        "max_devices_per_node": gpus_per_node,
    } for row in summary_rows
        if row["op"] == "all_reduce" and row["group"] == "tp" and not row["cuda_graph"]
        and row["group_size"] <= gpus_per_node]
    return sorted(rows, key=lambda row: row["size"])


class CollectiveRunner:
    """One rank of ``instances`` vLLM serving instances that share the torch world.

    vLLM lays the world out as ExternalDP x DP x PP x TP
    (parallel_state.py ``initialize_model_parallel``), so instance ``i`` holds
    ranks ``[i * W, (i + 1) * W)`` with ``W = TP x DP``. Calls are planned on
    instance-local ranks; each instance measures on its own ranks.
    """

    def __init__(self, parallel: ServingParallelism, settings: dict, instances: int = 1,
                 *, engine: dict | None = None, dp_rail_isolation: bool = False,
                 native_mode: bool = False):
        import torch
        from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
        from vllm.distributed import parallel_state
        from vllm.v1.worker.gpu_worker import init_worker_distributed_environment

        self.torch = torch
        self.parallel = parallel
        self.settings = settings
        self.dp_rail_isolation = dp_rail_isolation
        self.native_mode = native_mode
        self._physical_launcher = capture_physical_launcher_identity()
        self.rank = (
            int(self._physical_launcher["global_rank"])
            if self._physical_launcher["global_rank"] is not None
            else int(os.environ["RANK"])
        )
        self.local_rank = (
            int(self._physical_launcher["local_rank"])
            if self._physical_launcher["local_rank"] is not None
            else int(os.environ["LOCAL_RANK"])
        )
        self.physical_world_size = (
            int(self._physical_launcher["world_size"])
            if self._physical_launcher["world_size"] is not None
            else int(os.environ["WORLD_SIZE"])
        )
        if self.physical_world_size != instances * parallel.world_size:
            raise ValueError(f"torchrun WORLD_SIZE must equal {instances} x TP x DP")
        self.instance, self.instance_rank = divmod(self.rank, parallel.world_size)
        self.device = torch.device("cuda", self.local_rank)
        torch.cuda.set_device(self.device)
        self.device_uuid = collect_device_uuid(torch, self.local_rank)
        # Under the external launcher ParallelConfig derives the DP rank from
        # RANK (config/parallel.py ``__post_init__``), so it reads the
        # instance-local rank, as it would in an instance with its own world.
        os.environ["RANK"] = str(self.instance_rank)
        try:
            self.vllm_config = VllmConfig(parallel_config=ParallelConfig(
                tensor_parallel_size=parallel.tensor_parallel_size,
                data_parallel_size=parallel.data_parallel_size,
                pipeline_parallel_size=parallel.pipeline_parallel_size,
                enable_expert_parallel=parallel.enable_expert_parallel,
                all2all_backend=parallel.all2all_backend,
                disable_custom_all_reduce=bool((engine or {}).get("disable_custom_all_reduce", False)),
                distributed_executor_backend="external_launcher"))
        finally:
            os.environ["RANK"] = str(self.rank)
        self._config_context = set_current_vllm_config(self.vllm_config)
        self._config_context.__enter__()
        # The native worker calls set_custom_all_reduce from this ParallelConfig
        # before creating groups; do not override FlashInfer/symmetric-memory envs.
        init_worker_distributed_environment(self.vllm_config, self.rank, "env://",
                                            self.local_rank)
        self.ps = parallel_state
        self.groups = {"tp": parallel_state.get_tp_group(),
                       "ep": parallel_state.get_ep_group(),
                       "dp": parallel_state.get_dp_group()}
        # Every rank creates every instance's group, as new_group requires.
        instance_groups = [torch.distributed.new_group(
            list(range(i * parallel.world_size, (i + 1) * parallel.world_size)),
            backend="gloo") for i in range(instances)]
        self.instance_cpu = instance_groups[self.instance]
        self.world_cpu = (
            self.instance_cpu
            if instances == 1
            else torch.distributed.new_group(list(range(self.physical_world_size)), backend="gloo")
        )
        self._worker_receipt = None
        self._check_layout()
        self.hosts = [None] * parallel.world_size
        torch.distributed.all_gather_object(self.hosts, socket.gethostname(),
                                            group=self.instance_cpu)
        self._start_flag = torch.zeros(1, device=self.device)
        for group in self.groups.values():
            self._align_start(group)
        torch.cuda.synchronize()
        self.sleep_cycles_per_us = self._sleep_cycles_per_us()

    def _check_layout(self) -> None:
        """Fail when vLLM's groups differ from the plan's."""
        offset = self.instance * self.parallel.world_size
        for name, group in self.groups.items():
            expected = [offset + member for member in
                        group_members(self.parallel, name, self.instance_rank)]
            if list(group.ranks) != expected:
                raise RuntimeError(f"vLLM {name} group of rank {self.rank} is "
                                   f"{group.ranks}; the plan assumes {expected}")
        # Each planned sync op explicitly selects cpu_group or device_group.
        # Step's V2 host sync does not consult the V1 runner's NCCL-sync flag.

    def _align_start(self, group) -> None:
        """Queue a one-element all-reduce on ``group``'s device group.

        Work queued after it starts on every member when the all-reduce
        completes, instead of when each rank's CPU leaves the barrier.
        """
        self.torch.distributed.all_reduce(self._start_flag, group=group.device_group)

    def _sleep_cycles_per_us(self) -> float:
        torch = self.torch
        torch.cuda._sleep(SLEEP_CALIBRATION_CYCLES)
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record()
        torch.cuda._sleep(SLEEP_CALIBRATION_CYCLES)
        end.record()
        end.synchronize()
        return SLEEP_CALIBRATION_CYCLES / (begin.elapsed_time(end) * 1e3)

    def communicators(self) -> dict:
        """Which all-reduce communicators vLLM enabled on each group of this rank."""
        return {**native_collective_runtime(self.torch,self.vllm_config,self.groups),
                "dp_rail_isolation": self.dp_rail_isolation,
                "group_ranks": {name: list(g.ranks) for name, g in self.groups.items()},
                "hosts": self.hosts,
                "sleep_cycles_per_us": self.sleep_cycles_per_us}

    def _tensors(self, call: CollectiveCall, rows: int, device):
        torch = self.torch
        tensors = []
        for columns, dtype in zip(call.columns, call.dtypes):
            # Casting BF16 avoids requiring an FP8 fill kernel during allocation.
            allocation_dtype = torch.bfloat16 if dtype == "float8_e4m3fn" else getattr(torch, dtype)
            tensor = torch.ones((rows, columns), dtype=allocation_dtype, device=device)
            tensors.append(tensor.to(dtype=getattr(torch, dtype)))
        return tensors

    def _issue(self, call: CollectiveCall):
        """Return a zero-argument function that issues ``call`` once on this rank."""
        torch = self.torch
        group = self.groups[call.group]
        if isinstance(call, AllToAllvCall):
            return prepare_exchange(torch, group, call, self.device, self.settings["calls_per_repeat"])
        rows = call.shard_rows[self.instance_rank]
        offset = self.instance * self.parallel.world_size
        sizes = [call.shard_rows[m - offset] for m in group.ranks]
        if call.op in ("local_copy", "local_add"):
            (tensor,) = self._tensors(call, rows, self.device)
            output = torch.empty_like(tensor)
            if call.op == "local_copy":
                if tensor.dtype == torch.float8_e4m3fn:
                    tensor, output = tensor.view(torch.uint8), output.view(torch.uint8)
                return lambda: output.copy_(tensor)
            if tensor.dtype != torch.bfloat16:
                raise ValueError("The measured reduction proxy requires actual BF16 operands")
            peer = torch.empty_like(tensor)
            return lambda: torch.add(tensor, peer, out=output)
        if call.op == "cpu_all_reduce":
            (tensor,) = self._tensors(call, rows, "cpu")
            return lambda: torch.distributed.all_reduce(tensor, group=group.cpu_group)
        if call.op == "device_group_all_reduce":
            (tensor,) = self._tensors(call, rows, self.device)
            return lambda: torch.distributed.all_reduce(tensor, group=group.device_group)
        if call.op == "all_reduce":
            (tensor,) = self._tensors(call, rows, self.device)
            def issue(): return group.all_reduce(tensor)
            issue.inputs=[tensor]
            return issue
        if call.op == "sp_all_gather":
            from vllm.models.common.ops.sequence_parallel import sp_all_gather

            (tensor,) = self._tensors(call, rows, self.device)
            return lambda: sp_all_gather(tensor)
        if call.op == "sp_reduce_scatter":
            from vllm.models.common.ops.sequence_parallel import sp_reduce_scatter

            # Keep the unpadded T rows: native padding belongs in the timing.
            (tensor,) = self._tensors(call, rows, self.device)
            return lambda: sp_reduce_scatter(tensor)
        if call.op == "all_gather":
            (tensor,) = self._tensors(call, rows, self.device)
            def issue():
                return group.all_gather(tensor, dim=call.dim)
            issue.inputs = [tensor]
            return issue
        if call.op == "reduce_scatter":
            (tensor,) = self._tensors(call, rows * len(sizes), self.device)
            return lambda: group.reduce_scatter(tensor, dim=call.dim)
        if call.op == "all_gatherv":
            tensors = self._tensors(call, rows, self.device)
            def issue():
                return group.all_gatherv(tensors, dim=call.dim, sizes=sizes)
            outputs = issue()
            issue.inputs=tensors
            issue.buffer_receipt = dict(entrypoint="all_gatherv",sizes=sizes,dim=call.dim,
                inputs=[dict(shape=list(t.shape),stride=list(t.stride()),dtype=str(t.dtype),
                             element_size=t.element_size()) for t in tensors],
                outputs=[dict(shape=list(t.shape),stride=list(t.stride()),dtype=str(t.dtype),
                              element_size=t.element_size()) for t in outputs],
                lifetime="captured" if call.captured else "eager_native_allocation")
            return issue
        if call.op == "reduce_scatterv":
            (tensor,) = self._tensors(call, sum(sizes), self.device)
            return lambda: group.reduce_scatterv(tensor, dim=call.dim, sizes=sizes)
        if call.op == "reduce_scatterv_into_output":
            (tensor,) = self._tensors(call, sum(sizes), self.device)
            (output,) = self._tensors(call, rows, self.device)
            from vllm.distributed.device_communicators.pynccl_allocator import is_symmetric_memory_tensor
            from vllm import envs
            def layout(value):
                return dict(shape=list(value.shape),stride=list(value.stride()),dtype=str(value.dtype),
                            element_size=value.element_size(),registered=is_symmetric_memory_tensor(value))
            def issue():
                return group.reduce_scatterv_into_output(tensor, output, dim=call.dim, sizes=sizes)
            returned = issue()
            issue.inputs=[tensor];issue.output=output
            issue.buffer_receipt = dict(entrypoint="reduce_scatterv_into_output",sizes=sizes,dim=call.dim,
                input=layout(tensor),output=layout(output),supplied_output=True,
                input_output_alias=tensor.data_ptr() == output.data_ptr(),
                return_output_alias=returned.data_ptr() == output.data_ptr(),
                explicit_size_branch="uniform" if len(set(sizes)) == 1 else "unequal",
                lifetime="captured" if call.captured else "eager_preallocated",
                timed_allocation=False,pynccl_version=group.device_communicator.pynccl_comm.nccl_version,
                nccl_symm_enabled=envs.VLLM_USE_NCCL_SYMM_MEM,batch_invariant=envs.VLLM_BATCH_INVARIANT)
            from vllm.distributed.device_communicators.all_reduce_utils import should_nccl_symm_mem_ag_rs
            from vllm.distributed.device_communicators.cuda_communicator import NCCL_DIRECT_SYMM_RS_OUTPUT_MIN_VERSION
            receipt=issue.buffer_receipt
            receipt["native_symmetric_branch"]=(len(set(sizes)) == 1 and
                (receipt["output"]["registered"] or receipt["pynccl_version"] >= NCCL_DIRECT_SYMM_RS_OUTPUT_MIN_VERSION)
                and receipt["input"]["registered"] and should_nccl_symm_mem_ag_rs())
            receipt.update(staging_copy_count=0,staging_copy_bytes=0,timed_fill=False,
                branch="registered_no_staging" if receipt["native_symmetric_branch"] else "ordinary_into_output")
            if not issue.buffer_receipt["return_output_alias"]:
                raise ValueError("Native into-output combine did not retain the supplied output storage")
            return issue
        raise ValueError(f"Unknown op {call.op!r}")

    def tuning_marker(self, call, nbytes):
        torch = self.torch
        marker = torch.zeros(nbytes, dtype=torch.uint8, device=self.device)
        self.groups[call.group].device_communicator.pynccl_comm.all_reduce(marker, out_tensor=marker)
        torch.cuda.synchronize()

    def prepare(self, call: CollectiveCall):
        """Warm ``call`` up; return ``(issue, run)``, ``run`` issuing ``calls_per_repeat`` calls.

        Captured calls run as one CUDA-graph replay. The caller keeps ``issue``
        alive because the graph reads the tensors it owns.
        """
        torch = self.torch
        issue = self._issue(call)
        selected = (self.native_mode or call.op == "reduce_scatterv_into_output") and call.op in (
                        "all_gatherv", "reduce_scatterv_into_output", "all_reduce")
        def observed_issue():
            _,policy=observe_collective_execution(self.groups[call.group],issue.inputs,issue,
                output=getattr(issue,"output",None))
            policy["runtime"] = collective_runtime_policy(self.communicators())
            if policy["diagnostic_errors"]:
                raise RuntimeError("Collective execution-policy diagnostics failed: " +
                                   "; ".join(policy["diagnostic_errors"]))
            issue.execution_policy=policy
        if selected:
            observed_issue()
        # Reading the buffer receipt and observing the policy each issued the call
        # once; both count as warm-up calls, so every call has the same history.
        warmups = self.settings["warmup_calls"] - int(hasattr(issue, "buffer_receipt")) - int(selected)
        if warmups < 0:
            raise ValueError(f"{call.name}: warmup_calls={self.settings['warmup_calls']} is fewer than "
                             "the calls that read its buffer receipt and execution policy")
        per_repeat = self.settings["calls_per_repeat"]
        for _ in range(warmups):
            issue()
        if call.op != "cpu_all_reduce":
            torch.cuda.synchronize()
        if self.settings.get("record_tuning_spans"):
            self.tuning_marker(call, TUNING_WARMUP_END_BYTES)
        if not call.captured:
            def run():
                for _ in range(per_repeat):
                    issue()
            return issue, run
        graph = torch.cuda.CUDAGraph()
        # Only this group participates. A global context would register TP
        # buffers on inactive ranks during an isolated DP-rail capture.
        with self.groups[call.group].graph_capture() as context:
            with torch.cuda.graph(graph, stream=context.stream):
                for _ in range(per_repeat):
                    if selected: observed_issue()
                    else: issue()
        torch.cuda.synchronize()
        return issue, graph.replay

    def gpu_repeat(self, run, group, sleep_cycles: int, *, calls_per_repeat=None,
                   read_events=None) -> tuple[float, bool, float]:
        """Return device call time, whether its begin event is pending, and CPU enqueue time."""
        torch = self.torch
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        torch.distributed.barrier(group=group.cpu_group)
        if sleep_cycles:
            self._align_start(group)
            torch.cuda._sleep(sleep_cycles)
        start = time.perf_counter()
        begin.record()
        run()
        end.record()
        enqueue_us = (time.perf_counter() - start) * 1e6
        # Both events and every launch must be queued before the GPU reaches
        # begin. Alignment latency is outside this enqueue window.
        held = bool(sleep_cycles) and not begin.query()
        end.synchronize()
        if read_events is not None:
            read_events(begin, end)
        divisor = self.settings["calls_per_repeat"] if calls_per_repeat is None else calls_per_repeat
        per_call_us = begin.elapsed_time(end) * 1e3 / divisor
        return per_call_us, held, enqueue_us

    def time_call(self, call: CollectiveCall, run) -> dict:
        """Time ``run`` on the ranks of the call's group.

        GPU calls are timed twice. ``launch_call_us`` starts the CUDA events
        when the CPU starts launching, so small calls measure the launch path.
        ``call_us`` first queues a GPU sleep, of equal length on every rank and
        started by a device-side all-reduce on the group, that outlasts the
        launches, so the events time the device work alone from aligned start
        times; ``queue_held`` checks that begin was still pending after enqueue.
        """
        torch = self.torch
        group = self.groups[call.group]
        repeats, per_repeat = self.settings["repeats"], self.settings["calls_per_repeat"]
        if call.op == "cpu_all_reduce":
            timings = []
            for _ in range(repeats):
                torch.distributed.barrier(group=group.cpu_group)
                start = time.perf_counter()
                run()
                timings.append((time.perf_counter() - start) * 1e6 / per_repeat)
            return {"call_us": timings, "launch_call_us": None, "queue_held": None,
                    "launch_enqueue_us": None, "enqueue_us": None, "queue_sleep_us": None}
        launch = [self.gpu_repeat(run, group, 0) for _ in range(repeats)]
        enqueue_us = [item[2] for item in launch]
        sleep_cycles = self.queue_sleep_cycles(enqueue_us, group)
        queued = [self.gpu_repeat(run, group, sleep_cycles) for _ in range(repeats)]
        return {"call_us": [q[0] for q in queued], "launch_call_us": [item[0] for item in launch],
                "queue_held": [q[1] for q in queued], "launch_enqueue_us": enqueue_us,
                "enqueue_us": [q[2] for q in queued],
                "queue_sleep_us": sleep_cycles / self.sleep_cycles_per_us}

    def queue_sleep_cycles(self, launch_enqueue_us: list[float], group) -> int:
        """Budget the GPU sleep from the measured CPU enqueue window on every member."""
        torch = self.torch
        sleep_us = torch.tensor(
            [QUEUE_SLEEP_MARGIN * max(launch_enqueue_us)],
            dtype=torch.float64)
        torch.distributed.all_reduce(sleep_us, op=torch.distributed.ReduceOp.MAX,
                                     group=group.cpu_group)
        return int(sleep_us.item() * self.sleep_cycles_per_us)

    def participates(self, call: CollectiveCall, scenario=None) -> bool:
        """Whether this rank issues ``call``; ranks without rows, such as idle DP ranks
        for logits, skip it."""
        if isinstance(call, AllToAllvCall):
            return True
        if call.shard_rows[self.instance_rank] == 0:
            return False
        if call.group == "dp":
            rails = active_dp_rails(self.parallel, call, scenario, self.dp_rail_isolation)
            return self.instance_rank % self.parallel.tensor_parallel_size in rails
        return True

    def gather(self, local) -> list | None:
        """``local`` of every rank of this instance, on its first rank; None elsewhere."""
        gathered = [None] * self.parallel.world_size
        self.torch.distributed.all_gather_object(gathered, local, group=self.instance_cpu)
        return gathered if self.instance_rank == 0 else None

    def gather_world(self, local) -> list | None:
        """``local`` of every physical rank in the world on physical rank 0."""
        if getattr(self, "world_cpu", None) is None or self.physical_world_size == self.parallel.world_size:
            return self.gather(local)
        gathered = [None] * self.physical_world_size
        self.torch.distributed.all_gather_object(gathered, local, group=self.world_cpu)
        return gathered if self.rank == 0 else None

    def attest_runtime(
        self,
        *,
        vllm_version: str,
        executed_provider: str | None = None,
        declared_hooks: tuple[str, ...] = ("CollectiveRunner",),
    ) -> dict:
        """Run Q1=B runtime attestation using pre-mutation physical launcher identity."""
        platform = detect_platform(self.torch)
        provider = executed_provider or (
            "vllm_group_coordinator"
            if vllm_version in ("v0.28.0", "step-5-preview")
            else ("rccl" if platform == "rocm" else "nccl")
        )
        receipt = attest_worker_runtime(
            vllm_version_label=vllm_version,
            op_family="collectives",
            mode="native",
            executed_provider=provider,
            declared_instrumentation=DeclaredInstrumentation(
                kind="collective_observer",
                hooks=declared_hooks,
            ),
            worker_kind="torchrun_rank",
            global_rank=self.rank,
            local_rank=self.local_rank,
            node_rank=self._physical_launcher["node_rank"],
            node_id=self._physical_launcher["node_id"],
            instance_id=f"instance_{self.instance}",
            platform=platform,
            torch_module=self.torch,
            device_uuid=self.device_uuid,
        )
        self._worker_receipt = receipt
        return receipt.to_dict()

    def call_record(self, scenario, call: CollectiveCall, gathered: list) -> dict:
        """Identity and byte counts of ``call``, merged over the gathered ranks."""
        present = [g for g in gathered if g is not None]
        ranks = [rank for rank, value in enumerate(gathered) if value is not None]
        offset = self.instance * self.parallel.world_size
        groups = sorted({tuple(offset + m for m in group_members(self.parallel, call.group, rank))
                         for rank in ranks})
        return {
            "scenario": scenario.name, "call": call.name, "op": call.op,
            "group": call.group, "group_size": self.groups[call.group].world_size,
            "cuda_graph": call.captured,
            "calls_per_forward": call.calls_per_forward,
            "tokens_per_dp_rank": list(scenario.tokens_per_dp_rank),
            "useful_tokens_per_dp_rank": list(
                getattr(scenario, "useful_tokens_per_dp_rank", None) or scenario.tokens_per_dp_rank),
            "padded_tokens_per_dp_rank": list(scenario.tokens_per_dp_rank),
            "dtypes": list(call.dtypes), "columns": list(call.columns),
            "concurrent_dp_rails": len(groups) if call.group == "dp" else None,
            "participating_ranks": [offset + rank for rank in ranks],
            "group_ranks": [list(members) for members in groups],
            "shard_rows": list(call.shard_rows), "source": call.source,
            "max_input_bytes": max(g["bytes"][0] for g in present),
            "max_output_bytes": max(g["bytes"][1] for g in present),
        }

    def prepared_call(self, scenario, call):
        # The largest sparse exchange needs GiBs on a single rank. Release its
        # buffers between cases and warm fresh ones before the next sweep.
        if isinstance(call, AllToAllvCall):
            return self.prepare(call)
        prepared = getattr(self, "_prepared_calls", None)
        if prepared is None:
            prepared = self._prepared_calls = {}
        key = scenario.name, call.name
        if key not in prepared:
            prepared[key] = self.prepare(call)
        return prepared[key]

    def measure(self, scenario, call: CollectiveCall) -> dict | None:
        """Time one call; return the merged record on the instance's first rank."""
        self.torch.distributed.barrier(group=self.instance_cpu)
        local = None
        if self.participates(call, scenario):
            issue, run = self.prepared_call(scenario, call)
            local = {**self.time_call(call, run),
                      "bytes": call_bytes(call, self.parallel, self.instance_rank)}
            if hasattr(issue,"buffer_receipt"):
                local["buffer_receipt"] = issue.buffer_receipt
            if hasattr(issue,"execution_policy"):
                local["execution_policy"]=issue.execution_policy
            del issue, run
        gathered = self.gather(local)
        if gathered is None:
            return None
        record = {
            **self.call_record(scenario, call, gathered),
            "calls_per_repeat": self.settings["calls_per_repeat"],
            "per_rank_call_us": [g["call_us"] if g else None for g in gathered],
            "per_rank_launch_call_us": [g["launch_call_us"] if g else None for g in gathered],
            "per_rank_queue_held": [g["queue_held"] if g else None for g in gathered],
            "per_rank_launch_enqueue_us": [g["launch_enqueue_us"] if g else None for g in gathered],
            "per_rank_enqueue_us": [g["enqueue_us"] if g else None for g in gathered],
            "per_rank_queue_sleep_us": [g["queue_sleep_us"] if g else None for g in gathered],
        }
        if any(g and "buffer_receipt" in g for g in gathered):
            record["buffer_receipt"] = {str(rank):g["buffer_receipt"] for rank,g in enumerate(gathered) if g}
        if any(g and "execution_policy" in g for g in gathered):
            record["execution_policy"]={str(rank):g["execution_policy"] for rank,g in enumerate(gathered) if g}
        return record

    def kernel_names(self, call: CollectiveCall, scenario=None, trace_dir: Path | None = None,
                     *, prepared=None) -> list[str] | None:
        """CUDA kernels of one ``run`` of ``call``, merged over ranks on the first rank.

        The untimed pass also records the NCCL Reduce calls each rank completes
        and, given ``trace_dir``, exports each rank's Chrome trace there.
        """
        torch = self.torch
        torch.distributed.barrier(group=self.instance_cpu)
        local = {"rank": self.rank, "kernels": [], "graph_events": [], "timeline": [],
                 "reduce_calls": [], "trace": None}
        if self.participates(call, scenario) and call.op != "cpu_all_reduce":
            from vllm.distributed.device_communicators.pynccl_wrapper import NCCLLibrary

            original_reduce = NCCLLibrary.ncclReduce

            def reduce(library, sendbuff, recvbuff, count, datatype, op, root, comm, stream):
                with torch.profiler.record_function(f"ncclReduce_root_{root}"):
                    result = original_reduce(library, sendbuff, recvbuff, count, datatype,
                                             op, root, comm, stream)
                local["reduce_calls"].append({"root": root, "count": count,
                                              "datatype": datatype, "op": op})
                return result

            if prepared is None:
                prepared = getattr(self, "_prepared_calls", {}).get((getattr(scenario,"name",None),call.name))
            issue, run = self.prepare(call) if prepared is None else prepared
            with patch.object(NCCLLibrary, "ncclReduce", reduce), torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as profile:
                run()
                torch.cuda.synchronize()
            events = list(profile.events())
            local["kernels"] = [event.name for event in events
                                if event.device_type == torch.autograd.DeviceType.CUDA]
            local["graph_events"] = [event.name for event in events if event.name == "cudaGraphLaunch"]
            try:
                local["timeline"] = [
                    {"name": event.name,
                     "kind": "device" if event.device_type == torch.autograd.DeviceType.CUDA else "graph_launch",
                     "start_us": event.time_range.start, "end_us": event.time_range.end}
                    for event in events
                    if event.device_type == torch.autograd.DeviceType.CUDA or event.name == "cudaGraphLaunch"
                ]
            except Exception as error:
                raise RuntimeError("Collective kernel timeline extraction failed") from error
            if trace_dir is not None:
                trace_dir.mkdir(parents=True, exist_ok=True)
                trace = trace_dir / f"rank{self.rank}.json"
                profile.export_chrome_trace(str(trace))
                local["trace"] = str(trace)
            del issue, run
        evidence = self.gather(local)
        gathered = None if evidence is None else [rank["kernels"] for rank in evidence]
        if gathered is None:
            return None
        graphs = [rank["graph_events"] for rank in evidence]
        per_repeat = self.settings["calls_per_repeat"]
        self._last_kernel_evidence = {
            "per_rank": [{key: rank[key] for key in ("rank", "reduce_calls", "trace")}
                         for rank in evidence],
            "per_rank_events": gathered, "per_rank_graph_events": graphs,
            "per_rank_timeline": [rank["timeline"] for rank in evidence],
            "timeline_scope": "rank_local_profiler_clock_us; diagnostic_only",
            "profiled_calls": per_repeat,
            "per_rank_kernel_counts": [len(events)//per_repeat if events and len(events)%per_repeat == 0
                                       else None for events in gathered],
            "kernel_count_scope": "observed_device_events_per_native_call",
            "graph_launch_count_scope": "observed_cpu_cudaGraphLaunch_events_per_profiled_run"}
        self._last_kernel_evidence["per_rank_copy_events"] = [
            [name for name in events if "memcpy" in name.lower() or "copy" in name.lower()]
            for events in gathered]
        return sorted({name for rank_names in gathered for name in rank_names})

    def measure_local_work(self, definition):
        """Independent preallocated layout-specific CUDA probes, not native durations."""
        kind, dtype, columns = definition["kind"], definition["dtype"], definition["columns"]
        if kind not in ("copy", "add") or dtype not in ("bfloat16", "float8_e4m3fn", "float32", "int32"):
            raise ValueError("Unsupported reached local-work proxy")
        from frontier.profiling.collectives.vllm_forward_collectives import ForwardScenario
        rows = definition["rows"]
        scenario = ForwardScenario(definition["name"], (rows,)*self.parallel.data_parallel_size,
                                   (0,)*self.parallel.data_parallel_size, definition["cuda_graph"])
        call = CollectiveCall(definition["name"], "local_"+kind, "tp", 0, (columns,), (dtype,),
                              (rows,)*self.parallel.world_size, 1, "independent_local_proxy", scenario.cuda_graph)
        issue, run = self.prepare(call)
        local = self.time_call(call, run)
        gathered = self.gather(local)
        kernels = self.kernel_names(call, scenario, prepared=(issue,run))
        del issue, run
        if gathered is None:
            return None
        return {**definition, "scope":"independent_preallocated_operand", "row_stride":columns,
            "fp8_copy_byte_view":dtype == "float8_e4m3fn", "kernels":kernels,
            "per_rank_call_us":[r["call_us"] for r in gathered],
            "per_rank_launch_call_us":[r["launch_call_us"] for r in gathered],
            "per_rank_queue_held":[r["queue_held"] for r in gathered],
            "device":str(self.device), **self._last_kernel_evidence}


def write_csv(path: Path, rows: list[dict]) -> None:
    import csv

    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(Path(path), buf.getvalue())


def _model_shape_plan(model, parallel, grid, *, dp_rail_isolation=False):
    scenarios = scenarios_from_grid(parallel, grid)
    if dp_rail_isolation:
        scenarios = [replace(scenario, active_dp_rails=(0,)) for scenario in scenarios]
    return [(s, c) for s in scenarios for c in forward_collectives(
        model, parallel, s, native_call_names=grid.get("native_call_names"))]


ARCHITECTURE_PLANNERS = {
    "Step5ForConditionalGeneration": (ModelShape.from_hf_config, _model_shape_plan),
    "DeepseekV4ForCausalLM": (DeepseekV4Shape.from_hf_config, dsv4_plan),
    "LlamaForCausalLM": (ModelShape.from_hf_config, dp1_plan),
    "Qwen3MoeForCausalLM": (ModelShape.from_hf_config, dp1_plan),
}


def plan_from_config(model_config: dict, parallel: ServingParallelism, grid: dict, *,
                     allow_link_probe_parallelism: bool = False,
                     dp_rail_isolation: bool = False) -> list:
    """Select the shape parser and planner by the model's first architecture."""
    architecture = model_config["architectures"][0]
    if architecture not in ARCHITECTURE_PLANNERS:
        raise ValueError(f"Unsupported architecture {architecture!r}; supported: "
                         f"{', '.join(ARCHITECTURE_PLANNERS)}")
    shape_parser, plan_builder = ARCHITECTURE_PLANNERS[architecture]
    options = {}
    if allow_link_probe_parallelism:
        if architecture != "DeepseekV4ForCausalLM":
            raise ValueError("Link probe admission is supported only for V4")
        options["allow_link_probe_parallelism"] = True
    if dp_rail_isolation:
        if plan_builder is not _model_shape_plan:
            raise ValueError(f"DP rail isolation is not supported for {architecture}")
        options["dp_rail_isolation"] = True
    return plan_builder(shape_parser(model_config), parallel, grid, **options)


def summary_rows(records, kernels):
    return [row for r in records
            for row in summarize({**r, "kernels": kernels[(r["scenario"], r["call"])]})]


def write_summaries(output: Path, records, kernels: dict, gpus_per_node: int) -> None:
    """Write ``summary.csv``, ``forward_totals.csv`` and ``all_reduce.csv`` from raw records."""
    summary = summary_rows(records, kernels)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "forward_totals.csv", forward_totals(summary))
    write_csv(output / "all_reduce.csv", network_all_reduce_rows(summary, gpus_per_node))


def read_kernels(output):
    kernels = {}
    for line in (output / "kernels.jsonl").read_text().splitlines():
        entry = json.loads(line)
        key = (entry["scenario"], entry["call"])
        if key in kernels:
            raise ValueError(f"{output / 'kernels.jsonl'} repeats case {key}")
        kernels[key] = entry["kernels"]
    return kernels


def read_matrix_manifest(output, config):
    parallel = ServingParallelism.from_engine(config["engine"])
    model = json.loads(Path(config["model_config"]).read_text())
    expected = case_manifest(config, all_to_allv_plan(model, parallel, config),
                             range(parallel.world_size))
    manifest = json.loads((output / "case_manifest.json").read_text())
    def canonical(value):
        cases = index_cases(value["cases"])
        return {**value, "cases": [cases[key] for key in sorted(cases)]}

    if fingerprint(canonical(manifest)) != fingerprint(canonical(expected)):
        raise ValueError(f"{output}: case manifest does not match the expected matrices and placement")
    return manifest


def _discover_resummarize_vllm_version(
    output: Path,
    *,
    parent_evidence: tuple[Path, ...] | list[Path] | None = None,
) -> str | None:
    """Infer expected vLLM label from existing parent sidecars/evidence when omitted."""
    candidates: list[Path] = [*(Path(p) for p in (parent_evidence or ())), output / "summary_provenance.json"]
    for cand in candidates:
        if not cand.is_file():
            continue
        payload = json.loads(cand.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            v2 = payload.get("provenance_v2")
            if isinstance(v2, dict) and v2.get("vllm_version_label"):
                return str(v2["vllm_version_label"])
            label = payload.get("vllm_version_label") or payload.get("vllm_version")
            if label:
                return str(label)
    return None


def resummarize(
    output: Path,
    *,
    vllm_version: str | None = None,
    parent_evidence: tuple[Path, ...] | list[Path] | None = None,
    expected_nodes: tuple[str, ...] | list[str] = (),
    expected_cells: tuple[str, ...] | list[str] = (),
    allow_unverified_runtime: bool = False,
) -> Path | None:
    """Rewrite the summaries of a finished run from its raw logs, without GPUs."""
    output = Path(output)
    suppressed = (
        output / "summary.csv",
        output / "forward_totals.csv",
        output / "all_reduce.csv",
        output / "summary_provenance.json",
    )
    ensure_unverified_runtime_output_allowed(
        (output, *suppressed),
        allow_unverified_runtime=allow_unverified_runtime,
    )
    plan_path = output / "plan.json"
    measurements_path = output / "measurements.jsonl"
    kernels_path = output / "kernels.jsonl"
    resolved_version = vllm_version or _discover_resummarize_vllm_version(
        output, parent_evidence=parent_evidence
    )
    try:
        plan_payload = json.loads(plan_path.read_text(encoding="utf-8"))
        config = plan_payload["config"]
        with measurements_path.open(encoding="utf-8") as log:
            records = [json.loads(line) for line in log]
        if "all_to_allv" in config.get("grid", {}):
            records = list(validated_measurements(records, read_matrix_manifest(output, config), config))
        kernels = read_kernels(output)
        gpus_per_node = int(config["gpus_per_node"])
        summary = summary_rows(records, kernels)
        totals = forward_totals(summary)
        all_reduce_rows = network_all_reduce_rows(summary, gpus_per_node)

        raw_inputs = [
            RawInputSpec(role="plan", path=plan_path),
            RawInputSpec(role="measurements", path=measurements_path),
            RawInputSpec(role="kernels", path=kernels_path),
        ]

        sidecar_path = output / "summary_provenance.json"
        extra_sidecars = (sidecar_path,) if sidecar_path.is_file() else ()
        inline_meta = []
        if isinstance(config, dict) and any(
            k in config for k in ("runtime_versions", "vllm_version_label", "vllm_version", "worker_receipts")
        ):
            inline_meta.append(dict(config, _source_path=str(plan_path)))
        if isinstance(plan_payload, dict) and any(
            k in plan_payload for k in ("runtime_versions", "vllm_version_label", "vllm_version", "worker_receipts")
        ):
            inline_meta.append(dict(plan_payload, _source_path=str(plan_path)))

        parallel_cfg = config.get("engine") or {}
        tp_size = int(parallel_cfg.get("tensor_parallel_size", 1))
        dp_size = int(parallel_cfg.get("data_parallel_size", 1))
        ep_size = int(parallel_cfg.get("expert_parallel_size", 1))
        observed_cells = tuple(
            dict.fromkeys(f"{r['scenario']}:{r['call']}" for r in records if "scenario" in r and "call" in r)
        )

        lineage = validate_offline_lineage(
            vllm_version_label=resolved_version or "",
            op_family="collectives",
            producer_family="collectives",
            executed_provider="collectives_resummarize",
            raw_inputs=raw_inputs,
            explicit_parent_evidence=parent_evidence,
            inline_engine_records=inline_meta,
            expected_nodes=tuple(expected_nodes),
            expected_cells=tuple(expected_cells),
            observed_cells=observed_cells,
            discover_sibling_sidecars=True,
            extra_sibling_sidecars=extra_sidecars,
            tp_size=tp_size,
            dp_size=dp_size,
            ep_size=ep_size,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return quarantine_or_raise(
            allow_unverified_runtime=allow_unverified_runtime,
            error=exc,
            target_path=output / "summary.csv",
            default_stem="summary",
            vllm_version_label=resolved_version or "unknown",
            producer_family="collectives",
            op_family="collectives",
            executed_provider="collectives_resummarize",
            suppressed_production_paths=suppressed,
        )

    publisher = StagedGenerationPublisher(output, "collectives")
    write_csv(publisher.staged_path("summary.csv"), summary)
    write_csv(publisher.staged_path("forward_totals.csv"), totals)
    write_csv(publisher.staged_path("all_reduce.csv"), all_reduce_rows)
    staged_artifacts: list[Path] = []
    for name in ("summary.csv", "forward_totals.csv", "all_reduce.csv"):
        staged_file = publisher.gen_dir / name
        if staged_file.is_file():
            publisher.register_artifact(
                name,
                name,
                "CUDA_EVENT",
                flat_path=output / name,
            )
            staged_artifacts.append(staged_file)
    staged_sidecar = publisher.staged_path("summary_provenance.json")
    primary_staged = (
        publisher.gen_dir / "summary.csv"
        if (publisher.gen_dir / "summary.csv").is_file()
        else staged_artifacts[0]
    )
    provenance_env, written_sidecar = write_offline_provenance_sidecar(
        primary_artifact_path=primary_staged,
        artifact_paths=tuple(staged_artifacts),
        lineage=lineage,
        producer_family="collectives",
        op_family="collectives",
        executed_provider="collectives_resummarize",
        measurement_family="CUDA_EVENT",
        sidecar_output_path=staged_sidecar,
        v1_sidecar={
            "cases": len(kernels),
            "gpus_per_node": gpus_per_node,
            "evidence_kind": "offline_resummarize",
        },
    )
    publisher.register_mirror(written_sidecar.name, sidecar_path)
    expected_resum_cases = observed_cells or tuple(expected_cells) or ("collectives:resummarize",)
    publisher.commit(
        provenance=provenance_env,
        expected_cases=expected_resum_cases,
    )
    return None


@contextmanager
def tuning_log_span(path: Path | None):
    """Observed file offsets in rank zero's NCCL log, outside the timed region."""
    span = {}
    if path is not None:
        begin = path.stat().st_size if path.is_file() else None
    yield span
    if path is not None:
        end = path.stat().st_size if path.is_file() else None
        span["tuning_log_span"] = {"file": path.name, "begin": begin, "end": end}


def tuning_case_markers(case_index, sweep_index, case_count):
    """Unique AllReduce byte counts in plan order; the profiler follows the measurement passes."""
    start = TUNING_WARMUP_END_BYTES + 1 + 2 * (sweep_index * case_count + case_index)
    return start, start + 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_vllm_version_argument(parser)
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--output_dir", type=Path,
        help="Override output_dir from the benchmark config",
    )
    parser.add_argument("--resummarize", type=Path, metavar="DIR",
                        help="Rewrite the summaries of a finished run directory and exit")
    parser.add_argument("--list-cases", action="store_true",
                        help="Print the planned cases without initializing CUDA")
    parser.add_argument("--dp-rail-isolation", action="store_true",
                        help="Issue DP device calls only on the TP-index-0 group")
    add_parent_evidence_arguments(
        parser,
        include_expected_nodes=True,
        include_expected_cells=True,
    )
    args = parser.parse_args()
    if args.resummarize is not None:
        resummarize(
            args.resummarize,
            vllm_version=args.vllm_version,
            parent_evidence=args.parent_evidence,
            expected_nodes=args.expected_nodes or (),
            expected_cells=args.expected_cells or (),
            allow_unverified_runtime=bool(getattr(args, "allow_unverified_runtime", False)),
        )
        return
    if args.config is None:
        parser.error("one of --config or --resummarize is required")
    config = json.loads(args.config.read_text())
    parallel = ServingParallelism.from_engine(config["engine"])
    model_config = json.loads(Path(config["model_config"]).read_text())
    if "all_to_allv" in config["grid"]:
        plan = all_to_allv_plan(model_config, parallel, config)
    else:
        plan = plan_from_config(
            model_config, parallel, config["grid"],
            allow_link_probe_parallelism=config.get("allow_link_probe_parallelism", False),
            dp_rail_isolation=args.dp_rail_isolation)
    settings = {key: int(config[key]) for key in RUN_SETTINGS}
    settings["record_tuning_spans"] = config.get("record_tuning_spans", False)
    sequences = []
    if "decode_sequence" in config:
        # Decode sequences replay Step5 forwards, which ModelShape describes.
        from frontier.profiling.collectives.step5_decode_sequence import sequence_cases
        sequences = sequence_cases(config, ModelShape.from_hf_config(model_config), parallel,
                                   list(dict.fromkeys(scenario for scenario, _ in plan)), args.config)
    sequence_inputs = {}
    if sequences:
        from hashlib import sha256
        template_path = Path(config["decode_sequence"]["template"])
        if not template_path.is_absolute():
            template_path = args.config.parent / template_path
        sequence_inputs = dict(template_sha256=sha256(template_path.read_bytes()).hexdigest(),
            model_config_sha256=sha256(Path(config["model_config"]).read_bytes()).hexdigest(),
            cases=[case.describe() for case in sequences])
    if args.list_cases:
        if "all_to_allv" in config["grid"]:
            manifest = case_manifest(config, plan, range(parallel.world_size))
            print("price sweeps", json.dumps(manifest["prices"]), "run", manifest["run_id"])
            for case in manifest["cases"]:
                print("matrix", json.dumps({k: v for k, v in case.items()
                                            if k not in ("matrix", "participants", "native_call")}))
        for scenario, call in plan:
            print(scenario.name, call.name, call.op, call.group,
                  call_bytes(call, parallel, 0), call.calls_per_forward,
                  "dp_rails", active_dp_rails(parallel, call, scenario, args.dp_rail_isolation)
                  if call.group == "dp" else ())
        print("warmup_calls", settings["warmup_calls"], "repeats", settings["repeats"],
              "calls_per_repeat", settings["calls_per_repeat"])
        print("cases", len(plan), "passes", settings["passes"],
              "measurements", len(plan) * settings["passes"])
        for case in sequences:
            print("decode_sequence", json.dumps(case.describe(), sort_keys=True))
        return
    output = args.output_dir if args.output_dir is not None else Path(config["output_dir"])
    suppressed_paths = (
        output / "plan.json",
        output / "case_manifest.json",
        output / "measurements.jsonl",
        output / "kernels.jsonl",
        output / "local_work.jsonl",
        output / "summary.csv",
        output / "forward_totals.csv",
        output / "all_reduce.csv",
        output / "summary_provenance.json",
        output / "sequence_checks.json",
        output / "sequence_summary.csv",
        output / "sequence_totals.csv",
        output / "sequence_measurements.jsonl",
        output / "sequence_kernels.jsonl",
        output / "sequence_summary_provenance.json",
    )
    allow_unverified = bool(getattr(args, "allow_unverified_runtime", False))
    ensure_unverified_runtime_output_allowed(
        [output, *suppressed_paths], allow_unverified_runtime=allow_unverified
    )
    physical_rank_pre = int(os.environ.get("RANK", "0"))
    try:
        check_vllm_version(args.vllm_version)
    except Exception as exc:
        if allow_unverified:
            if physical_rank_pre == 0:
                write_unverified_debug_quarantine(
                    target_path=output / "summary.csv",
                    default_stem="collectives",
                    vllm_version_label=args.vllm_version,
                    producer_family="collectives",
                    op_family="collectives",
                    execution_mode="native",
                    executed_provider="vllm_group_coordinator",
                    errors=(str(exc),),
                    suppressed_production_paths=suppressed_paths,
                )
            return
        raise
    native_mode = "native_environment" in config
    if native_mode:
        configured_environment = config["native_environment"]
        if not isinstance(configured_environment, dict) or any(
                os.environ.get(name) != value for name, value in configured_environment.items()):
            raise RuntimeError("Configured native environment differs from the process environment")
    runner = CollectiveRunner(parallel, settings, engine=config["engine"],
                               dp_rail_isolation=args.dp_rail_isolation,
                               native_mode=native_mode)
    platform = detect_platform(getattr(runner, "torch", None))
    try:
        local_attest = (runner.attest_runtime(vllm_version=args.vllm_version), None)
    except Exception as exc:
        if not allow_unverified:
            raise
        local_attest = (None, f"rank {runner.rank}: {exc}")

    gathered_world = (
        runner.gather_world(local_attest)
        if hasattr(runner, "gather_world")
        else runner.gather(local_attest)
    )
    validated_receipts = ()
    topology: LaunchTopology | None = None
    quarantined = False
    if runner.rank == 0:
        world_items = gathered_world or []
        actual_world_size = len(world_items)
        cfg_gpus_per_node = max(1, int(config.get("gpus_per_node", actual_world_size or 1)))
        nnodes = (
            max(1, actual_world_size // cfg_gpus_per_node)
            if actual_world_size >= cfg_gpus_per_node and actual_world_size % cfg_gpus_per_node == 0
            else 1
        )
        nproc = max(1, actual_world_size // nnodes)
        topology = LaunchTopology(
            launcher="torchrun",
            world_size=max(1, actual_world_size),
            nnodes=nnodes,
            nproc_per_node=nproc,
            tp_size=parallel.tensor_parallel_size,
            dp_size=parallel.data_parallel_size,
        )
        attest_errors = [err for _, err in world_items if err is not None]
        if attest_errors or not world_items or any(r is None for r, _ in world_items):
            if allow_unverified:
                write_unverified_debug_quarantine(
                    target_path=output / "summary.csv",
                    default_stem="collectives",
                    vllm_version_label=args.vllm_version,
                    producer_family="collectives",
                    op_family="collectives",
                    execution_mode="native",
                    executed_provider="vllm_group_coordinator",
                    errors=tuple(attest_errors) or ("Missing worker attestation receipt",),
                    suppressed_production_paths=suppressed_paths,
                    launch_topology=topology,
                )
                quarantined = True
            else:
                raise RuntimeError(
                    f"Collective worker attestation failed: {attest_errors or 'missing receipts'}"
                )
        else:
            receipts_payload = [r for r, _ in world_items if r is not None]
            validated_receipts, qpath = validate_worker_payloads_or_quarantine(
                receipts_payload,
                allow_unverified_runtime=allow_unverified,
                target_path=output / "summary.csv",
                default_stem="collectives",
                vllm_version_label=args.vllm_version,
                platform=platform,
                producer_family="collectives",
                op_family="collectives",
                execution_mode="native",
                launch_topology=topology,
                suppressed_production_paths=suppressed_paths,
                allow_shared_device_uuid=(actual_world_size == 1),
            )
            if qpath is not None:
                quarantined = True
    if hasattr(runner, "world_cpu") and hasattr(getattr(runner.torch, "distributed", None), "broadcast_object_list"):
        flag = [quarantined]
        runner.torch.distributed.broadcast_object_list(flag, src=0, group=runner.world_cpu)
        quarantined = bool(flag[0])
    if quarantined:
        return

    actual_runtime = None
    if native_mode:
        runtime = runner.communicators()
        policy = collective_runtime_policy(runtime)
        actual_runtime = runner.gather(policy)
    if "all_to_allv" in config["grid"]:
        ep_devices = runner.gather(runner.torch.cuda.get_device_name(runner.device))
        ep_logging = runner.gather({name: os.environ.get(name) for name in ("NCCL_DEBUG", "NCCL_DEBUG_SUBSYS")})
    log = None
    if runner.rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        if actual_runtime is None: runtime=runner.communicators()
        if actual_runtime is not None: runtime["per_rank_startup_runtime"]={str(r):p for r,p in enumerate(actual_runtime)}
        if "all_to_allv" in config["grid"]:
            runtime["ep_device_names"] = ep_devices
            runtime["ep_nccl_logging"] = ep_logging
        (output / "plan.json").write_text(json.dumps(
            {"config": config, "cases": len(plan), "runtime": runtime,
              **({"evidence_kind":"native_measurement"} if native_mode else {}),
              **({"decode_sequence_inputs": sequence_inputs} if sequences else {})},
            indent=2))
        if "all_to_allv" in config["grid"]:
            manifest = case_manifest(config, plan, runner.groups["ep"].ranks)
            with (output / "case_manifest.json").open("x") as sidecar:
                sidecar.write(json.dumps(manifest) + "\n")
        log = (output / "measurements.jsonl").open("a")
    sequence_runner = None
    seq_publisher = None
    if sequences:
        from frontier.profiling.collectives.step5_decode_sequence_runner import SequenceRunner
        sequence_runner = SequenceRunner(runner, sequences, output)
        if runner.rank == 0 and validated_receipts and topology is not None:
            seq_publisher = StagedGenerationPublisher(output, "step5_decode_sequence")
            sequence_runner.staged_output = seq_publisher.gen_dir
        sequence_runner.preflight()
    tuning_log = None
    if runner.rank == 0 and settings["record_tuning_spans"]:
        # NCCL debug.cc expands %h to the short hostname and %p to the process ID.
        host = socket.gethostname().split(".", 1)[0].replace("%", "-").replace("/", "-")
        tuning_log = Path(os.environ["NCCL_DEBUG_FILE"].replace("%h", host).replace("%p", str(os.getpid())))

    @contextmanager
    def case_span(index, sweep, scenario, call):
        with tuning_log_span(tuning_log) as span:
            if settings["record_tuning_spans"] and runner.participates(call, scenario):
                start, end = tuning_case_markers(index, sweep, len(plan))
                runner.tuning_marker(call, start)
                yield span
                runner.tuning_marker(call, end)
            else:
                yield span

    indexed_plan = list(enumerate(plan))
    records = []
    for pass_index in range(settings["passes"]):
        for index, (scenario, call) in pass_order(indexed_plan, settings["shuffle_seed"], pass_index):
            with case_span(index, pass_index, scenario, call) as span:
                record = runner.measure(scenario, call)
            if record is None:
                continue
            record = {"pass": pass_index, **record, **span}
            if isinstance(call, AllToAllvCall):
                record.update(run_id=config["run_id"], matrix_sha256=fingerprint(call.matrix))
            if native_mode:
                record.update(evidence_kind="native_measurement",native_context=dict(
                    engine=config["engine"],native_environment=config["native_environment"],
                    execution_policy=record.pop("execution_policy",{})),
                    buffer_receipt=record.get("buffer_receipt",dict(scope="native_group_owned_prepared_buffers")))
            log.write(json.dumps(record) + "\n")
            log.flush()
            records.append(record)
    if sequence_runner is not None:
        sequence_runner.run()
    kernels, evidence = {}, {}
    for index, (s, c) in indexed_plan:
        with case_span(index, settings["passes"], s, c) as span:
            kernels[s.name,c.name] = runner.kernel_names(c, s, output / "traces" / s.name / c.name)
        if runner.rank == 0:
            evidence[s.name,c.name] = {**runner._last_kernel_evidence, **span}
    local_records = []
    for definition in config["grid"].get("local_work", []):
        for p in range(settings["passes"]):
            record = runner.measure_local_work(definition)
            if record is not None:
                local_records.append({"pass":p, **record})
    if runner.rank == 0:
        log.close()
        with (output / "kernels.jsonl").open("a") as kernel_log:
            for scenario, call in plan:
                names = kernels[(scenario.name, call.name)]
                kernel_log.write(json.dumps({"scenario": scenario.name, "call": call.name,
                                              "communicator": actual_communicator(call.op, names),
                                              "kernels": names, **evidence[scenario.name,call.name]}) + "\n")
        if local_records:
            atomic_write_text(output / "local_work.jsonl", "".join(json.dumps(r) + "\n" for r in local_records))
        if validated_receipts and topology is not None:
            coll_publisher = StagedGenerationPublisher(output, "collectives")
            write_summaries(coll_publisher.gen_dir, records, kernels, int(config["gpus_per_node"]))
            coll_staged_artifacts: list[Path] = []
            for name in ("summary.csv", "forward_totals.csv", "all_reduce.csv"):
                staged_file = coll_publisher.gen_dir / name
                flat_file = output / name
                if staged_file.is_file():
                    coll_publisher.register_artifact(
                        name,
                        name,
                        "CUDA_EVENT",
                        flat_path=flat_file,
                    )
                    coll_staged_artifacts.append(staged_file)
                elif flat_file.is_file():
                    coll_staged_artifacts.append(
                        coll_publisher.stage_copy(
                            flat_file,
                            name,
                            logical_name=name,
                            measurement_family="CUDA_EVENT",
                            flat_path=flat_file,
                        )
                    )
            for name in ("case_manifest.json", "plan.json", "measurements.jsonl", "kernels.jsonl"):
                flat_raw = output / name
                if flat_raw.is_file():
                    coll_staged_artifacts.append(
                        coll_publisher.stage_copy(
                            flat_raw,
                            name,
                            logical_name=name,
                            measurement_family="CUDA_EVENT",
                        )
                    )
            primary_art = (
                coll_publisher.gen_dir / "summary.csv"
                if (coll_publisher.gen_dir / "summary.csv").is_file()
                else (coll_publisher.gen_dir / "plan.json" if (coll_publisher.gen_dir / "plan.json").is_file() else coll_staged_artifacts[0])
            )
            coll_staged_sidecar = coll_publisher.staged_path("summary_provenance.json")
            coll_provenance_env, coll_written_sidecar = write_verified_provenance_sidecar(
                primary_artifact_path=primary_art,
                artifact_paths=tuple(coll_staged_artifacts),
                vllm_version_label=args.vllm_version,
                platform=platform,
                op_family="collectives",
                producer_family="collectives",
                execution_mode="native",
                measurement_family="CUDA_EVENT",
                launch_topology=topology,
                participant_receipts=validated_receipts,
                device_sku=validated_receipts[0].device_name,
                allow_shared_device_uuid=(len(validated_receipts) == 1),
                sidecar_output_path=coll_staged_sidecar,
                v1_sidecar={
                    "cases": len(plan),
                    "world_size": topology.world_size,
                    "evidence_kind": "native_measurement" if native_mode else "collective_measurement",
                },
            )
            coll_publisher.register_mirror(coll_written_sidecar.name, output / "summary_provenance.json")
            coll_cases = tuple(dict.fromkeys(f"{s.name}:{c.name}" for s, c in plan)) or ("collectives:run",)
            coll_publisher.commit(
                provenance=coll_provenance_env,
                expected_cases=coll_cases,
            )
            if seq_publisher is not None:
                seq_staged_artifacts: list[Path] = []
                for name in ("sequence_summary.csv", "sequence_totals.csv", "sequence_checks.json"):
                    staged_seq = seq_publisher.gen_dir / name
                    flat_seq = output / name
                    if staged_seq.is_file():
                        seq_publisher.register_artifact(
                            name,
                            name,
                            "CUDA_EVENT",
                            flat_path=flat_seq,
                        )
                        seq_staged_artifacts.append(staged_seq)
                    elif flat_seq.is_file():
                        seq_staged_artifacts.append(
                            seq_publisher.stage_copy(
                                flat_seq,
                                name,
                                logical_name=name,
                                measurement_family="CUDA_EVENT",
                                flat_path=flat_seq,
                            )
                        )
                if (seq_publisher.gen_dir / "sequence_checks.json").is_file():
                    seq_primary = (
                        seq_publisher.gen_dir / "sequence_summary.csv"
                        if (seq_publisher.gen_dir / "sequence_summary.csv").is_file()
                        else seq_publisher.gen_dir / "sequence_checks.json"
                    )
                    seq_staged_sidecar = seq_publisher.staged_path("sequence_summary_provenance.json")
                    seq_provenance_env, seq_written_sidecar = write_verified_provenance_sidecar(
                        primary_artifact_path=seq_primary,
                        artifact_paths=tuple(seq_staged_artifacts),
                        vllm_version_label=args.vllm_version,
                        platform=platform,
                        op_family="collectives",
                        producer_family="step5_decode_sequence",
                        execution_mode="native",
                        measurement_family="CUDA_EVENT",
                        launch_topology=topology,
                        participant_receipts=validated_receipts,
                        device_sku=validated_receipts[0].device_name,
                        allow_shared_device_uuid=(len(validated_receipts) == 1),
                        sidecar_output_path=seq_staged_sidecar,
                        v1_sidecar={"sequence_cases": len(sequences)},
                    )
                    seq_publisher.register_mirror(
                        seq_written_sidecar.name,
                        output / "sequence_summary_provenance.json",
                    )
                    seq_cases = (
                        tuple(dict.fromkeys(getattr(seq_case, "key", f"seq_{idx}") for idx, seq_case in enumerate(sequences)))
                        or ("step5_decode_sequence:run",)
                    )
                    seq_publisher.commit(
                        provenance=seq_provenance_env,
                        expected_cases=seq_cases,
                    )
        else:
            write_summaries(output, records, kernels, int(config["gpus_per_node"]))
    runner.torch.distributed.barrier(group=runner.instance_cpu)


if __name__ == "__main__":
    main()
