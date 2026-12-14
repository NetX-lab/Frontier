#!/usr/bin/env python3
"""Reduce the torch-profiler traces of a vLLM run to one record per forward.

  python forward_device_timeline.py --trace-dir <dir> --output <device_timeline.json>

The ``device_timeline`` mode of vllm_replay.py makes every process of the server
write a ``*.pt.trace.json.gz`` file to one directory; the trace header's
``distributedInfo`` names each worker's global rank (the API server's CPU-only
trace has none). The records come from global rank 0, the TP rank whose steps
the CPU probe records. Each ``Forward`` range of the model runner becomes one
record, under ``forwards`` for an eager forward and under ``graph_forwards``
for a CUDA graph replay (its thread called ``cudaGraphLaunch``, and the graph's
kernels carry that call's correlation id):

- the host range of the forward call;
- its device work: the kernels, copies and sets that the CUDA runtime and
  driver calls made on the forward's thread inside that range launched,
  joined by correlation id;
- the device span, from the first device start to the last device end; the
  busy time, the union of the device intervals; the summed device time; and
  the idle time, the span minus the busy time;
- the idle time split at each gap into the part before the call that launched
  the next device work returned (the device waited for the host) and the rest;
- device time by kernel, copy or set name;
- the duration of each TP all-reduce kernel in device order (``all_reduce_us``)
  and, per all-reduce, the shortest duration across all ranks
  (``all_reduce_min_us``). Every rank leaves an all-reduce kernel together, so
  the shortest kernel is the one that waited least for its peers, and a rank's
  excess over it is time spent waiting for slower ranks. A rank's forward is
  the one of the same kind whose device end lies nearest rank 0's, within half
  of rank 0's device span, with as many all-reduces; without one on every rank,
  ``all_reduce_min_us`` is null.

Timestamps are microseconds on the host's real-time clock: kineto writes each
``ts`` relative to the header's ``baseTimeNanoseconds``. All ranks of one run
share the host clock. Runs on the standard library only, inside the vLLM image.

Traces without ``Forward`` annotations, such as Step-5's, are reduced per
host-step probe step instead: ``step_forwards`` finds each step's forward by
its CUDA graph launch between the step's probe stamps.
"""

from __future__ import annotations

import argparse
import bisect
import gzip
import json
from pathlib import Path

DEVICE_CATEGORIES = ("kernel", "gpu_memcpy", "gpu_memset")
LAUNCH_CATEGORIES = ("cuda_runtime", "cuda_driver")
GRAPH_LAUNCHES = ("cudaGraphLaunch", "cuGraphLaunch")
# Name substrings of vLLM's TP all-reduce kernels: pynccl and the custom all-reduce
# (cuda_communicator.py all_reduce), whose kernels are named "void vllm::cross_device_reduce_1stage<...>(...)".
ALL_REDUCE_KERNELS = ("ncclDevKernel_AllReduce", "vllm::cross_device_reduce_")
# Name substrings of the NCCL kernels of vLLM's all_gatherv and reduce_scatterv: the MoE token dispatch
# and combine of the all-gather/reduce-scatter all-to-all backend.
ALL_GATHER_KERNELS = ("ncclDevKernel_AllGather",)
REDUCE_SCATTER_KERNELS = ("ncclDevKernel_ReduceScatter",)


def trace_header(path: Path) -> dict:
    """The JSON members kineto writes before ``traceEvents``."""
    lines = []
    with gzip.open(path, "rt") as trace:
        for line in trace:
            if line.lstrip().startswith('"traceEvents"'):
                break
            lines.append(line)
    return json.loads("".join(lines).rstrip().rstrip(",") + "}")


def rank_traces(trace_dir: Path) -> list[Path]:
    """The worker traces ordered by global rank, one per rank of the world."""
    infos = {path: trace_header(path).get("distributedInfo")
             for path in sorted(trace_dir.glob("*.pt.trace.json.gz"))}
    workers = {path: info for path, info in infos.items() if info is not None}
    ranks = sorted(info["rank"] for info in workers.values())
    world_sizes = {info["world_size"] for info in workers.values()}
    if len(world_sizes) != 1 or ranks != list(range(world_sizes.pop())):
        found = {path.name: info["rank"] if info else None for path, info in infos.items()}
        raise SystemExit(f"expected one trace per rank in {trace_dir}, found ranks {found}")
    return sorted(workers, key=lambda path: workers[path]["rank"])


def load_trace(path: Path) -> dict:
    with gzip.open(path, "rt") as trace_file:
        return json.load(trace_file)


def launch_index(events: list[dict]) -> tuple[dict, dict, dict]:
    """Device work by correlation id, and each thread's launch calls with their start times in order."""
    device_by_correlation: dict[int, list[dict]] = {}
    for event in events:
        if event.get("cat") in DEVICE_CATEGORIES:
            device_by_correlation.setdefault(event["args"]["correlation"], []).append(event)
    launches_by_thread: dict[tuple, list[dict]] = {}
    for event in events:
        if event.get("cat") in LAUNCH_CATEGORIES:
            launches_by_thread.setdefault((event["pid"], event["tid"]), []).append(event)
    for launches in launches_by_thread.values():
        launches.sort(key=lambda event: event["ts"])
    starts_by_thread = {thread: [event["ts"] for event in launches]
                        for thread, launches in launches_by_thread.items()}
    return device_by_correlation, launches_by_thread, starts_by_thread


def device_work(launches: list[dict], device_by_correlation: dict) -> list[tuple[dict, float]]:
    """The device activities the calls launched, in device order, each with its call's return time."""
    return sorted(((activity, launch["ts"] + launch["dur"]) for launch in launches
                   for activity in device_by_correlation.get(launch["args"]["correlation"], [])),
                  key=lambda pair: pair[0]["ts"])


def device_summary(work: list[tuple[dict, float]], base_us: float) -> dict:
    """Span, busy and idle time, time by name and TP all-reduce durations of non-empty device work."""
    first = work[0][0]
    covered_end = first["ts"] + first["dur"]
    busy, host_wait, other = first["dur"], 0.0, 0.0
    for activity, launch_end in work:
        activity_end = activity["ts"] + activity["dur"]
        if activity is first:
            continue
        if activity["ts"] > covered_end:
            gap = activity["ts"] - covered_end
            waited = min(gap, max(0.0, launch_end - covered_end))
            host_wait += waited
            other += gap - waited
            busy += activity["dur"]
        else:
            busy += max(0.0, activity_end - covered_end)
        covered_end = max(covered_end, activity_end)
    span = covered_end - first["ts"]
    return {
        "device_activities": len(work),
        "device_start_us": base_us + first["ts"],
        "device_end_us": base_us + covered_end,
        "device_span_ms": span / 1000.0,
        "device_sum_ms": sum(activity["dur"] for activity, _ in work) / 1000.0,
        "busy_ms": busy / 1000.0,
        "idle_ms": (span - busy) / 1000.0,
        "idle_host_wait_ms": host_wait / 1000.0,
        "idle_other_ms": other / 1000.0,
        "device_ms_by_name": ms_by_name(activity for activity, _ in work),
        "all_reduce_us": kernel_durations(work, ALL_REDUCE_KERNELS),
    }


def ms_by_name(activities) -> dict[str, float]:
    """Device milliseconds by activity name, longest first."""
    by_name: dict[str, float] = {}
    for activity in activities:
        by_name[activity["name"]] = by_name.get(activity["name"], 0.0) + activity["dur"]
    return {name: duration / 1000.0 for name, duration in sorted(by_name.items(), key=lambda item: -item[1])}


def kernel_durations(work: list[tuple[dict, float]], names: tuple[str, ...]) -> list[float]:
    return [activity["dur"] for activity, _ in work if any(name in activity["name"] for name in names)]


def routed_segments(work: list[tuple[dict, float]]) -> list[dict]:
    """The device work from the end of each all-gather kernel to the start of the next reduce-scatter.

    Segments are grouped by the set of kernel names they hold, so the layers of one expert
    implementation fall into one group; each group sums its segments' spans and device times.
    """
    groups: dict[tuple[str, ...], dict] = {}
    opened, inside = None, []
    for activity, _ in work:
        if any(kernel in activity["name"] for kernel in ALL_GATHER_KERNELS):
            opened, inside = activity["ts"] + activity["dur"], []
        elif any(kernel in activity["name"] for kernel in REDUCE_SCATTER_KERNELS):
            if opened is not None:
                kernels = tuple(sorted({entry["name"] for entry in inside}))
                group = groups.setdefault(kernels, {"kernels": list(kernels), "segments": 0, "span_ms": 0.0,
                                                    "device_ms_by_name": {}})
                group["segments"] += 1
                group["span_ms"] += (activity["ts"] - opened) / 1000.0
                for name, duration in ms_by_name(inside).items():
                    group["device_ms_by_name"][name] = group["device_ms_by_name"].get(name, 0.0) + duration
            opened = None
        elif opened is not None:
            inside.append(activity)
    return list(groups.values())


def step_forwards(trace: dict, steps: list[tuple[float, float, float]]) -> list[dict | None]:
    """One record per probe step of the trace's worker; None for a step that launched no CUDA graph.

    Each step is given in wall-clock microseconds: its forward launch stamp, its exit from
    ``execute_model`` and the next step's entry. The thread that launched the step's CUDA graphs
    owns the step. Its calls from the launch stamp to the exit form the forward; its calls after
    the exit and before the next entry form the tail, the work ``_dummy_run`` queues after the
    model call. Besides the ``device_timeline`` device fields, a record holds:

    - ``graph_launches``, ``launch_calls`` and ``gap_per_kernel_ms``, the forward's idle time per
      gap between consecutive device activities;
    - ``all_gather_us`` and ``reduce_scatter_us``, the MoE dispatch and combine kernel durations
      in device order;
    - ``routed_segments`` (see ``routed_segments``);
    - ``tail``: the tail's calls and device work, and ``span_with_tail_ms``, from the forward's
      first device start to the last device end of the forward or the tail, the interval the
      probe's CUDA-event span measures.
    """
    base_us = trace["baseTimeNanoseconds"] / 1000.0
    events = [event for event in trace["traceEvents"] if event.get("ph") == "X"]
    device_by_correlation, launches_by_thread, starts_by_thread = launch_index(events)
    graphs = sorted((event["ts"], (event["pid"], event["tid"])) for event in events
                    if event.get("cat") in LAUNCH_CATEGORIES and event["name"].startswith(GRAPH_LAUNCHES))
    graph_starts = [ts for ts, _ in graphs]
    records: list[dict | None] = []
    for launch_us, exit_us, next_us in steps:
        start, end, stop = launch_us - base_us, exit_us - base_us, next_us - base_us
        inside = graphs[bisect.bisect_left(graph_starts, start):bisect.bisect_right(graph_starts, end)]
        threads = {thread for _, thread in inside}
        if not threads:
            records.append(None)
            continue
        if len(threads) != 1:
            raise ValueError(f"The step launched at {launch_us} us has CUDA graph launches on threads {sorted(threads)}")
        [thread] = threads
        launches, starts = launches_by_thread[thread], starts_by_thread[thread]
        split = bisect.bisect_right(starts, end)
        forward = launches[bisect.bisect_left(starts, start):split]
        tail = launches[split:bisect.bisect_left(starts, stop)]
        work = device_work(forward, device_by_correlation)
        if not work:
            raise ValueError(f"The step launched at {launch_us} us launched CUDA graphs without device work")
        tail_work = device_work(tail, device_by_correlation)
        summary = device_summary(work, base_us)
        end_us = max([summary["device_end_us"]] + [base_us + activity["ts"] + activity["dur"]
                                                   for activity, _ in tail_work])
        records.append({
            "graph_launches": len(inside),
            "launch_calls": len(forward),
            **summary,
            "gap_per_kernel_ms": summary["idle_ms"] / (len(work) - 1) if len(work) > 1 else None,
            "all_gather_us": kernel_durations(work, ALL_GATHER_KERNELS),
            "reduce_scatter_us": kernel_durations(work, REDUCE_SCATTER_KERNELS),
            "routed_segments": routed_segments(work),
            "tail": {"launch_calls": len(tail), "device_activities": len(tail_work),
                     "device_sum_ms": sum(activity["dur"] for activity, _ in tail_work) / 1000.0,
                     "device_ms_by_name": ms_by_name(activity for activity, _ in tail_work)},
            "span_with_tail_ms": (end_us - summary["device_start_us"]) / 1000.0,
        })
    return records


def device_timeline(trace: dict) -> dict:
    base_us = trace["baseTimeNanoseconds"] / 1000.0
    events = [event for event in trace["traceEvents"] if event.get("ph") == "X"]
    forwards = sorted((event for event in events
                       if event.get("cat") == "user_annotation" and event["name"] == "Forward"),
                      key=lambda event: event["ts"])
    device_by_correlation, launches_by_thread, starts_by_thread = launch_index(events)

    records = {"forwards": [], "graph_forwards": []}
    for forward in forwards:
        thread = (forward["pid"], forward["tid"])
        launches = launches_by_thread.get(thread, [])
        starts = starts_by_thread.get(thread, [])
        end = forward["ts"] + forward["dur"]
        inside = launches[bisect.bisect_left(starts, forward["ts"]):bisect.bisect_right(starts, end)]
        graph = any(launch["name"].startswith(GRAPH_LAUNCHES) for launch in inside)
        work = device_work(inside, device_by_correlation)
        if not work:
            raise ValueError(f"Forward at ts {forward['ts']} launched no device work")
        records["graph_forwards" if graph else "forwards"].append({
            "host_start_us": base_us + forward["ts"],
            "host_end_us": base_us + end,
            "host_ms": forward["dur"] / 1000.0,
            "launch_calls": len(inside),
            **device_summary(work, base_us),
        })
    return {"base_time_ns": trace["baseTimeNanoseconds"], **records}


def matching_forward(record: dict, peer_records: list[dict], peer_ends: list[float]) -> dict | None:
    """The peer forward whose device end lies nearest the record's, if it is the same forward."""
    index = bisect.bisect_left(peer_ends, record["device_end_us"])
    candidates = peer_records[max(index - 1, 0):index + 1]
    if not candidates:
        return None
    nearest = min(candidates, key=lambda peer: abs(peer["device_end_us"] - record["device_end_us"]))
    same_forward = (abs(nearest["device_end_us"] - record["device_end_us"]) <= 0.5 * record["device_span_ms"] * 1000
                    and len(nearest["all_reduce_us"]) == len(record["all_reduce_us"]))
    return nearest if same_forward else None


def add_all_reduce_minimum(timeline: dict, peers: list[dict]) -> None:
    """Set each rank-0 record's per-all-reduce minimum over its matching forward on every rank."""
    for kind in ("forwards", "graph_forwards"):
        peer_records = [sorted(peer[kind], key=lambda record: record["device_end_us"]) for peer in peers]
        peer_ends = [[record["device_end_us"] for record in records] for records in peer_records]
        for record in timeline[kind]:
            durations = [record["all_reduce_us"]]
            for records, ends in zip(peer_records, peer_ends):
                match = matching_forward(record, records, ends)
                if match is None:
                    break
                durations.append(match["all_reduce_us"])
            record["all_reduce_min_us"] = ([min(column) for column in zip(*durations)]
                                           if len(durations) == len(peers) + 1 else None)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--trace-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    rank0, *peers = rank_traces(args.trace_dir)
    trace = load_trace(rank0)
    info = trace["distributedInfo"]
    timeline = device_timeline(trace)
    del trace
    add_all_reduce_minimum(timeline, [device_timeline(load_trace(path)) for path in peers])
    result = {"trace_file": rank0.name,
              "distributed_info": {key: info[key] for key in ("backend", "rank", "world_size")},
              **timeline}
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    print("DEVICE_TIMELINE", json.dumps({
        "trace_file": rank0.name, "eager_forwards": len(result["forwards"]),
        "graph_forwards": len(result["graph_forwards"]),
        "all_reduce_minimum_matched": sum(record["all_reduce_min_us"] is not None
                                          for kind in ("forwards", "graph_forwards") for record in result[kind])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
