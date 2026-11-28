"""Reduce the profiled dummy-wave traces of a ticket 34 `dummy_forward` run to per-role forward tables.

Usage: dummy_forward_timeline.py --stage-dir <stage> --output <timeline.json>

Run it after `dummy_forward_gates.py` on the same stage; values of a role whose trace gates are
`UNVERIFIED` stay unverified here. `host_step_probe_records` checks the probe processes and ranks.
Per role, the timeline takes the all-dummy steps of the profiled
dummy-wave phase from the second wave on (the first may hold a one-time compile), as the
profiler check does, and finds each step's forward in the worker trace of every engine and TP
rank with `forward_device_timeline.step_forwards`. The role's entry holds:

- `traces`: per worker trace, its global rank, its probe process, its steps and the steps
  without a CUDA graph launch;
- `forward`: distributions over all ranks and steps of the forward's device span, busy and idle
  time, gap per kernel, device activities, graph launches and span with the tail, next to the
  probe's CUDA-event span of the same steps;
- `device_ms_by_name`: the mean device time per forward by kernel name;
- `dp_collectives`: for the dispatch all-gather and the combine reduce-scatter kernels, the
  kernels per forward, the per-forward sum of each kernel's shortest duration across all ranks
  of the step (the rank that waited least for its peers) and the mean per-rank sum, which
  includes the waiting; steps whose ranks ran different kernel counts are left out and counted;
- `routed_groups`: per group of routed segments (`forward_device_timeline.routed_segments`),
  the forwards holding it, segments per forward, the mean segment span and the mean device
  time per forward by kernel name;
- `tail`: the distributions of the tail's launch calls and summed device time, and its mean
  device time per forward by kernel name.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics
import sys

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tests.integration.step5_pd.canonical_replay import ROLES  # noqa: E402
from tests.integration.step5_pd.dummy_forward_gates import (  # noqa: E402
    PHASES, all_dummy_steps, in_waves, phase_waves, probe_run, step_interval_us, worker_traces)
from tests.integration.step5_pd.host_step_probe_records import (  # noqa: E402
    distribution, read_processes, role_processes)
# canonical_replay put the calibration helpers on the path.
from forward_device_timeline import step_forwards  # noqa: E402

FORWARD_FIELDS = ("device_span_ms", "busy_ms", "idle_ms", "gap_per_kernel_ms", "device_activities",
                  "graph_launches", "span_with_tail_ms", "probe_span_ms")
COLLECTIVES = {"all_gather": "all_gather_us", "reduce_scatter": "reduce_scatter_us"}


def next_entries_us(process: dict) -> dict[int, float]:
    """Wall-clock microseconds of the next step's entry, by step number; infinity after the last step."""
    walls = {record["seq"]: record["wall_ns"] / 1e3 for record in process["records"] if record["kind"] == "step"}
    return {seq: walls.get(seq + 1, math.inf) for seq in walls}


def mean_by_name(maps: list[dict[str, float]], count: int) -> dict[str, float]:
    total: dict[str, float] = defaultdict(float)
    for by_name in maps:
        for name, duration in by_name.items():
            total[name] += duration
    return {name: duration / count for name, duration in sorted(total.items(), key=lambda item: -item[1])}


def collective_minimum(steps: list[dict], field: str) -> dict:
    sums, rank_means, counts, uneven = [], [], set(), 0
    for forwards in steps:
        columns = [forward[field] for forward in forwards.values()]
        if len({len(column) for column in columns}) != 1:
            uneven += 1
            continue
        counts.add(len(columns[0]))
        sums.append(sum(min(durations) for durations in zip(*columns)) / 1000.0)
        rank_means.append(statistics.fmean(sum(column) for column in columns) / 1000.0)
    return {"kernels_per_forward": sorted(counts), "minimum_ms": distribution(sums),
            "rank_mean_ms": distribution(rank_means), "steps_with_uneven_kernel_counts": uneven}


def routed_groups(forwards: list[dict]) -> list[dict]:
    groups: dict[tuple[str, ...], dict] = {}
    for forward in forwards:
        for segment in forward["routed_segments"]:
            entry = groups.setdefault(tuple(segment["kernels"]), {"forwards": 0, "segments": 0, "span_ms": 0.0,
                                                                  "maps": []})
            entry["forwards"] += 1
            entry["segments"] += segment["segments"]
            entry["span_ms"] += segment["span_ms"]
            entry["maps"].append(segment["device_ms_by_name"])
    return [{"kernels": list(kernels), "forwards": entry["forwards"],
             "segments_per_forward": entry["segments"] / entry["forwards"],
             "segment_span_ms": entry["span_ms"] / entry["segments"],
             "device_ms_by_name": mean_by_name(entry["maps"], entry["forwards"])}
            for kernels, entry in sorted(groups.items(), key=lambda item: -item[1]["segments"])]


def role_timeline(processes: dict[tuple[int, int], dict], steps: list[dict], prefix: str) -> dict:
    """Forward tables of one role's all-dummy steps from its worker traces."""
    next_entry = {key: next_entries_us(process) for key, process in processes.items()}
    by_ordinal: dict[int, dict] = defaultdict(dict)
    traces = {}
    for path, info, key, pids, trace in worker_traces(processes, prefix):
        if key is None:
            raise ValueError(f"{path.name}: launches of pids {sorted(pids)} belong to no probe process of the role")
        records = [step["records"][key] for step in steps]
        found = step_forwards(trace, [(*step_interval_us(record), next_entry[key][record["seq"]])
                                      for record in records])
        del trace
        traces[path.name] = {"rank": info["rank"], "engine_rank": key, "steps": len(steps),
                             "steps_without_graph_launch": sum(forward is None for forward in found)}
        for step, record, forward in zip(steps, records, found):
            if forward is not None:
                by_ordinal[step["ordinal"]][key] = forward | {"probe_span_ms": record.get("span_ms")}
    forwards = [forward for ranks in by_ordinal.values() for forward in ranks.values()]
    complete = [ranks for ranks in by_ordinal.values() if len(ranks) == len(processes)]
    return {
        "traces": traces,
        "all_dummy_steps": len(steps),
        "steps_on_every_rank": len(complete),
        "forward": {field: distribution([forward[field] for forward in forwards if forward[field] is not None])
                    for field in FORWARD_FIELDS},
        "device_ms_by_name": mean_by_name([forward["device_ms_by_name"] for forward in forwards], len(forwards)),
        "dp_collectives": {name: collective_minimum(complete, field) for name, field in COLLECTIVES.items()},
        "routed_groups": routed_groups(forwards),
        "tail": {"launch_calls": distribution([forward["tail"]["launch_calls"] for forward in forwards]),
                 "device_sum_ms": distribution([forward["tail"]["device_sum_ms"] for forward in forwards]),
                 "device_ms_by_name": mean_by_name([forward["tail"]["device_ms_by_name"] for forward in forwards],
                                                   len(forwards))},
    }


def timeline(stage: Path) -> dict:
    run = probe_run(stage)
    evidence = stage / "evidence/lifecycles" / run["probe"]
    summary = json.loads((evidence / "replay/canonical_summary.json").read_text())
    nodes = read_processes(evidence / "nodes")
    requests = run["wave"]["requests"]
    roles = {}
    for role in ROLES:
        processes = role_processes(nodes, role, run["dp_size"], run["tp_size"])
        steps, _ = all_dummy_steps(processes)
        waves = phase_waves(steps, summary, run["wave"])
        profiled = [step for wave_steps in in_waves(waves[PHASES[1]], requests, first=1).values()
                    for step in wave_steps]
        roles[role] = role_timeline(processes, profiled, run["prefixes"][role])
    return {"case": run["config"]["case_id"], "job_tag": run["config"]["job_tag"], "lifecycle": run["probe"],
            "roles": roles}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--stage-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = timeline(args.stage_dir)
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    print("DUMMY_FORWARD_TIMELINE", json.dumps({
        role: {"steps_on_every_rank": entry["steps_on_every_rank"],
               "device_span_ms_median": entry["forward"]["device_span_ms"].get("median"),
               "probe_span_ms_median": entry["forward"]["probe_span_ms"].get("median")}
        for role, entry in result["roles"].items()}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
