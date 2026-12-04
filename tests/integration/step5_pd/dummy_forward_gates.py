"""Soft gates of a ticket 34 `dummy_forward` run, checked on CPU after the job.

Usage: dummy_forward_gates.py --stage-dir <stage> --report <gates.json> [--min-all-dummy-steps 100]

The stage holds `config.json`, each lifecycle's replay plan under `trace/<name>/`, and the
evidence the nodes copied to `evidence/lifecycles/<name>/`. Every gate is a soft gate: it never
touches a job, an error inside a gate marks only that gate's artifacts `UNVERIFIED`, and the
script exits 0 once the report is written.

- Lifecycle completeness: every node finished without `failed.json`, with `drained.json`,
  `native_stopped.json` and a zero workload return code; the lane-0 head of each role wrote
  `server_ready.json`; the replay printed `CANONICAL_DONE`. `replay_finished.json` stays in the
  cloud output root; a node writes `drained.json` only after reading it.
- Probe files: the completeness rule of `host_step_probe_records`: one process per engine and TP
  rank, steps 1 to N, no `error` line, and no all-reduce without a participant up to the last
  step with requests. The native launcher force-kills the workers, so no file has its `end` line.
- Wave capture: at least `--min-all-dummy-steps` all-dummy steps per role in each dummy-wave
  phase. An all-dummy step is a DP all-reduce ordinal at which every engine ran a dummy step
  that is not a profile run.
- Trace files: one worker trace per global rank of each role, with the role's profile prefix.
  Each opens and holds a CUDA graph launch inside an all-dummy step of its own process, joined by
  node and pid. The step's wall stamp anchors its perf-counter stamps.
- Admission, for a run with clean lifecycles: `host_step_probe_records.perturbation`, with the
  formal repeats of every clean lifecycle as the reference.
- Profiler check: per role and phase, the mean CUDA-event span of the all-dummy steps of each
  wave except the first. The profiled phase passes when the mean of its wave means differs from
  the unprofiled one by at most the range of the unprofiled wave means.
"""

from __future__ import annotations

import argparse
import bisect
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from tests.integration.step5_pd.canonical_replay import ROLES  # noqa: E402
from tests.integration.step5_pd.host_step_probe_records import (  # noqa: E402
    join_by_ordinal, perturbation, read_processes, role_processes)
# canonical_replay put the calibration helpers on the path.
from forward_device_timeline import GRAPH_LAUNCHES, LAUNCH_CATEGORIES, load_trace  # noqa: E402

PASS, UNVERIFIED = "PASS", "UNVERIFIED"
PHASES = ("dummy_wave", "dummy_wave_profiled")
METRICS = ("ttft_ms", "tpot_ms")


def error_text(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"


def lifecycle_problems(root: Path, replica: int) -> list[str]:
    """Missing or failed markers of one lifecycle's nodes and replay."""
    nodes = sorted(path for path in (root / "nodes").glob("*") if path.is_dir())
    problems = [] if len(nodes) == replica else [f"{len(nodes)} of {replica} nodes have evidence"]
    heads, replay_done = set(), False
    for node in nodes:
        result = json.loads((node / "result.json").read_text())
        plan = result.get("plan") or {}
        problems += [f"{node.name}: no {name}" for name in ("drained.json", "native_stopped.json")
                     if not (node / name).is_file()]
        if (node / "failed.json").is_file():
            problems.append(f"{node.name}: failed.json")
        if result.get("stage") != "finished" or result.get("workload_returncode") != 0:
            problems.append(f"{node.name}: stage {result.get('stage')}, "
                            f"workload return code {result.get('workload_returncode')}")
        if plan.get("lane") == 0 and (node / "server_ready.json").is_file():
            heads.add(plan["role"])
        if plan.get("position") == 0 and (node / "replay.log").is_file():
            replay_done = any(line.startswith("CANONICAL_DONE")
                              for line in (node / "replay.log").read_text().splitlines())
    if heads != set(ROLES):
        problems.append(f"server_ready.json from the heads of {sorted(heads)} only")
    if not replay_done:
        problems.append("the replay did not print CANONICAL_DONE")
    if not (root / "replay/canonical_summary.json").is_file():
        problems.append("no replay/canonical_summary.json")
    return problems


def all_dummy_steps(processes: dict[tuple[int, int], dict]) -> tuple[list[dict], dict]:
    """The all-reduce ordinals at which every engine ran a dummy step outside a profile run."""
    by_ordinal, ordinals, partial = join_by_ordinal(processes)
    steps = []
    for ordinal in sorted(ordinals):
        records = {key: by_ordinal[key][ordinal] for key in by_ordinal}
        if all(record["dummy"] and not record["profile"] for record in records.values()):
            steps.append({"ordinal": ordinal, "wall_s": records[0, 0]["wall_ns"] / 1e9, "records": records})
    return steps, {"joined_all_reduces": len(ordinals), "trailing_partial_all_reduces": len(partial)}


def phase_waves(steps: list[dict], summary: dict, wave: dict) -> dict[str, dict[int, list[dict]]]:
    """Steps by dummy-wave phase and wave index.

    A phase lasts from its origin to the next phase's. Wave k is centred on the arrival of the
    phase's k-th request, so a small offset between the clients' and the servers' wall clocks
    cannot move a step into a neighbouring wave. Indices outside the requests mark steps away
    from every wave.
    """
    origins = [summary["dummy_waves"][phase]["origin_wall"] for phase in PHASES]
    waves = {phase: defaultdict(list) for phase in PHASES}
    for step in steps:
        index = bisect.bisect_right(origins, step["wall_s"]) - 1
        if index >= 0:
            offset = step["wall_s"] - origins[index] - wave["lead_s"]
            waves[PHASES[index]][round(offset / wave["interval_s"])].append(step)
    return waves


def in_waves(waves: dict[int, list[dict]], requests: int, first: int = 0) -> dict[int, list[dict]]:
    return {index: steps for index, steps in sorted(waves.items()) if first <= index < requests}


def wave_capture(waves: dict[int, list[dict]], requests: int, minimum: int) -> dict:
    counts = {index: len(steps) for index, steps in in_waves(waves, requests).items()}
    total = sum(counts.values())
    return {"status": PASS if total >= minimum else UNVERIFIED, "all_dummy_steps": total, "minimum": minimum,
            "per_wave": counts,
            "outside_waves": sum(len(steps) for steps in waves.values()) - total}


def wave_span_means(waves: dict[int, list[dict]], requests: int) -> list[float]:
    """Mean CUDA-event span of each wave's all-dummy steps over all processes, without the first wave."""
    means = []
    for steps in in_waves(waves, requests, first=1).values():
        spans = [record["span_ms"] for step in steps for record in step["records"].values() if "span_ms" in record]
        if spans:
            means.append(statistics.fmean(spans))
    return means


def profiler_check(waves: dict[str, dict[int, list[dict]]], requests: int) -> dict:
    plain, profiled = (wave_span_means(waves[phase], requests) for phase in PHASES)
    if len(plain) < 2 or not profiled:
        raise ValueError(f"{len(plain)} unprofiled and {len(profiled)} profiled waves with spans")
    shift = statistics.fmean(profiled) - statistics.fmean(plain)
    spread = max(plain) - min(plain)
    return {"status": PASS if abs(shift) <= spread else UNVERIFIED,
            "unprofiled_mean_ms": statistics.fmean(plain), "profiled_mean_ms": statistics.fmean(profiled),
            "shift_ms": shift, "unprofiled_wave_range_ms": spread,
            "unprofiled_wave_means_ms": plain, "profiled_wave_means_ms": profiled}


def step_interval_us(record: dict) -> tuple[float, float]:
    """Wall-clock microseconds from the forward launch stamp to the step's exit."""
    wall = record["wall_ns"] - record["enter"]
    return (wall + record["launch"]) / 1e3, (wall + record["exit"]) / 1e3


def worker_traces(processes: dict[tuple[int, int], dict], prefix: str):
    """Each worker trace with the profile prefix on the role's nodes, with the probe process that wrote it.

    Yields the path, the trace's `distributedInfo`, the (DP rank, TP rank) of the probe process on
    the same node whose pid made every launch call (None without one), the launching pids and
    the trace. The caller drops the trace before the next one loads.
    """
    owners = {(Path(process["path"]).parents[1].name, process["header"]["pid"]): key
              for key, process in processes.items()}
    nodes = sorted({Path(process["path"]).parents[1] for process in processes.values()})
    for path in [path for node in nodes for path in sorted((node / "torch_trace").glob(f"{prefix}_*.pt.trace.json.gz"))]:
        trace = load_trace(path)
        info = trace.get("distributedInfo")
        if info is None:
            continue
        pids = {event["pid"] for event in trace["traceEvents"] if event.get("ph") == "X"
                and event.get("cat") in LAUNCH_CATEGORIES}
        key = owners.get((path.parents[1].name, next(iter(pids)))) if len(pids) == 1 else None
        yield path, info, key, pids, trace
        del trace


def trace_files(processes: dict[tuple[int, int], dict], steps: list[dict], prefix: str, tp_size: int) -> dict:
    """Check the role's worker traces against its all-dummy steps of the profiled phase."""
    world = len(processes)
    intervals = defaultdict(list)
    for step in steps:
        for key, record in step["records"].items():
            if "launch" in record:
                intervals[key].append(step_interval_us(record))
    problems, files = [], {}
    for path, info, key, pids, trace in worker_traces(processes, prefix):
        base_us = trace["baseTimeNanoseconds"] / 1e3
        starts = sorted(base_us + event["ts"] for event in trace["traceEvents"] if event.get("ph") == "X"
                        and event.get("cat") in LAUNCH_CATEGORIES and event["name"].startswith(GRAPH_LAUNCHES))
        del trace
        matched = 0 if key is None else sum(
            bisect.bisect_right(starts, end) > bisect.bisect_left(starts, start) for start, end in intervals[key])
        files[path.name] = {"rank": info["rank"], "world_size": info["world_size"], "engine_rank": key,
                            "graph_launches": len(starts), "all_dummy_steps": len(intervals.get(key, [])),
                            "all_dummy_steps_with_graph_launch": matched}
        if key is None:
            problems.append(f"{path.name}: launches of pids {sorted(pids)} belong to no probe process of the role")
        elif info["rank"] != key[0] * tp_size + key[1] or info["world_size"] != world:
            problems.append(f"{path.name}: rank {info['rank']} of {info['world_size']} is not engine {key[0]} "
                            f"TP rank {key[1]} of {world}")
        elif not matched:
            problems.append(f"{path.name}: no CUDA graph launch inside an all-dummy step")
    ranks = sorted(entry["rank"] for entry in files.values())
    if ranks != list(range(world)):
        problems.append(f"worker trace ranks {ranks}, expected 0 to {world - 1} once each")
    return {"status": UNVERIFIED if problems else PASS, "problems": problems, "files": files}


def admission(probe: dict, cleans: list[dict]) -> dict:
    """The probe lifecycle against the formal repeats of all clean lifecycles together."""
    values = {metric: [row["metrics"][metric]["mean"] for clean in cleans for row in clean["repetitions"]]
              for metric in METRICS}
    reference = {"repeat_metric_means": {metric: statistics.fmean(series) for metric, series in values.items()},
                 "repeat_variation": {metric: {"min": min(series), "max": max(series)}
                                      for metric, series in values.items()}}
    return perturbation(probe, reference) | {"clean_repeats": len(values["ttft_ms"])}


def probe_run(stage: Path) -> dict:
    """The stage settings the gates and the trace reduction share."""
    config = json.loads((stage / "config.json").read_text())
    if config["canonical_replay"]["kind"] != "dummy_forward":
        raise ValueError("The stage is not a dummy_forward run")
    lifecycles = {entry["name"]: entry["settings"] for entry in config["lifecycles"]}
    [probe_name] = [name for name, settings in lifecycles.items() if settings.get("host_step_probe")]
    plan = json.loads((stage / "trace" / probe_name / "replay_plan.json").read_text())
    return {"config": config, "lifecycles": lifecycles, "probe": probe_name,
            "tp_size": config["engine"]["tensor_parallel_size"], "dp_size": config["engine"]["data_parallel_size"],
            "wave": plan["dummy_wave"],
            "prefixes": {window["role"]: window["request"]["profile_prefix"]
                         for window in plan["dummy_wave_profile_windows"]}}


def run_gates(stage: Path, minimum: int) -> dict:
    run = probe_run(stage)
    config, lifecycles, probe_name = run["config"], run["lifecycles"], run["probe"]
    tp_size, dp_size, prefixes = run["tp_size"], run["dp_size"], run["prefixes"]
    wave, requests = run["wave"], run["wave"]["requests"]
    evidence = stage / "evidence/lifecycles"
    gates = {name: {} for name in ("lifecycle_completeness", "probe_files", "wave_capture", "trace_files",
                                   "profiler_check")}
    unverified = []

    for name in lifecycles:
        try:
            problems = lifecycle_problems(evidence / name, config["replica"])
        except Exception as error:
            problems = [error_text(error)]
        gates["lifecycle_completeness"][name] = {"status": UNVERIFIED if problems else PASS, "problems": problems}
        if problems:
            unverified.append(f"lifecycle {name}")

    summaries = {}
    for name in lifecycles:
        path = evidence / name / "replay/canonical_summary.json"
        if path.is_file():
            summaries[name] = json.loads(path.read_text())

    for role in ROLES:
        try:
            processes = role_processes(read_processes(evidence / probe_name / "nodes"), role, dp_size, tp_size)
            steps, join = all_dummy_steps(processes)
            gates["probe_files"][role] = {"status": PASS, "processes": len(processes), **join}
        except Exception as error:
            gates["probe_files"][role] = {"status": UNVERIFIED, "error": error_text(error)}
            unverified.append(f"probe spans of {role}")
            for gate in ("wave_capture", "trace_files", "profiler_check"):
                gates[gate][role] = {"status": UNVERIFIED, "error": "the role's probe files are unusable"}
            unverified += [f"{phase} phase of {role}" for phase in PHASES]
            unverified += [f"trace values of {role}", f"trace spans and gaps of {role}"]
            continue
        try:
            waves = phase_waves(steps, summaries[probe_name], wave)
        except Exception as error:
            waves = None
            failure = {"status": UNVERIFIED, "error": f"phase windows: {error_text(error)}"}
        gates["wave_capture"][role] = {}
        for phase in PHASES:
            gate = failure if waves is None else wave_capture(waves[phase], requests, minimum)
            gates["wave_capture"][role][phase] = gate
            if gate["status"] != PASS:
                unverified.append(f"{phase} phase of {role}")
        checks = (("trace_files", f"trace values of {role}",
                   lambda: trace_files(processes, [step for steps_of_wave in in_waves(
                       waves[PHASES[1]], requests).values() for step in steps_of_wave],
                       prefixes[role], tp_size)),
                  ("profiler_check", f"trace spans and gaps of {role}",
                   lambda: profiler_check(waves, requests)))
        for gate, artifact, check in checks:
            try:
                if waves is None:
                    raise ValueError("no phase windows")
                gates[gate][role] = check()
            except Exception as error:
                gates[gate][role] = {"status": UNVERIFIED, "error": error_text(error)}
            if gates[gate][role]["status"] != PASS:
                unverified.append(artifact)

    cleans = [name for name, settings in lifecycles.items() if name != probe_name]
    if not cleans:
        gates["admission"] = {"status": "NOT_APPLICABLE"}
    else:
        try:
            gates["admission"] = admission(summaries[probe_name], [summaries[name] for name in cleans])
        except Exception as error:
            gates["admission"] = {"status": UNVERIFIED, "error": error_text(error)}
        if gates["admission"]["status"] != PASS:
            unverified.append(f"probe spans (admission {gates['admission']['status']}; exploratory only)")

    dummy_waves = summaries.get(probe_name, {}).get("dummy_waves", {})
    return {"case": config["case_id"], "job_tag": config["job_tag"], "lifecycles": list(lifecycles),
            "replay_status": {name: summaries.get(name, {}).get("status") for name in lifecycles},
            "client_verified": {phase: dummy_waves.get(phase, {}).get("client_verified") for phase in PHASES},
            "gates": gates, "unverified": unverified}


def status_line(report: dict) -> dict:
    """One status per gate: PASS only when every entry under it passed."""
    def worst(entry):
        if "status" in entry:
            return [entry["status"]]
        return [status for value in entry.values() for status in worst(value)]

    return {gate: (statuses[0] if len(set(statuses)) == 1 else UNVERIFIED)
            for gate, statuses in ((gate, worst(entry)) for gate, entry in report["gates"].items())}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--stage-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--min-all-dummy-steps", type=int, default=100,
                        help="Fewest all-dummy steps per role in each dummy-wave phase (run plan section 7)")
    args = parser.parse_args(argv)
    report = run_gates(args.stage_dir, args.min_all_dummy_steps)
    args.report.write_text(json.dumps(report, indent=1) + "\n")
    print("DUMMY_FORWARD_GATES", json.dumps(status_line(report)), flush=True)
    for artifact in report["unverified"]:
        print("UNVERIFIED", artifact, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
