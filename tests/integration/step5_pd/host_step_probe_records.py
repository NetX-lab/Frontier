"""Read gzipped, per-process host-step probe records from a dummy-forward lifecycle.

Check the rank population, consecutive steps and complete DP all-reduce ordinals;
report sample distributions and the client timing shift against clean repeats.
"""

from collections import defaultdict
import gzip
import json
from pathlib import Path
import statistics


def read_processes(nodes: Path) -> dict[tuple[str, int, int], list[dict]]:
    """Map (role, dp_rank, tp_rank) to the probe files of its worker processes."""
    processes = defaultdict(list)
    for path in sorted(nodes.glob("*/host_probe/*.jsonl.gz")):
        with gzip.open(path, "rt") as stream:
            header, *records = (json.loads(line) for line in stream)
        if header["kind"] != "header":
            raise ValueError(f"Probe file does not start with its header: {path}")
        processes[header["role"], header["dp_rank"], header["tp_rank"]].append(
            {"path": str(path), "header": header, "records": records})
    return processes


def role_processes(processes: dict, role: str, dp_size: int, tp_size: int) -> dict[tuple[int, int], dict]:
    """Exactly one error-free process per engine and TP rank, or the role is unusable.

    A file holds steps 1 to N in order. The native P/D launcher stops the engines with an abort
    shutdown that force-kills the workers, so `GPUModelRunner.shutdown` never runs: the probe's
    `end` line is absent and the last step or two, still waiting for their device events, stay
    unwritten. The file is line-buffered, so every earlier step is on disk; `window_tokens`
    and `engine_steps` check that no step with requests is missing.
    """
    expected = {(dp, tp) for dp in range(dp_size) for tp in range(tp_size)}
    found = {(dp, tp): files for (name, dp, tp), files in processes.items() if name == role}
    if set(found) != expected:
        raise ValueError(f"{role}: probe processes {sorted(found)} differ from DP{dp_size} x TP{tp_size}")
    restarted = sorted(key for key, files in found.items() if len(files) != 1)
    if restarted:
        raise ValueError(f"{role}: more than one process generation at (dp, tp) {restarted}")
    failed = [files[0]["path"] for files in found.values()
              if any(record["kind"] == "error" for record in files[0]["records"])]
    if failed:
        raise ValueError(f"{role}: the probe disabled itself in {failed}")
    for (dp, tp), [process] in found.items():
        header, records = process["header"], process["records"]
        if (header["dp_size"], header["tp_size"]) != (dp_size, tp_size):
            raise ValueError(f"{role}: {process['path']} reports DP{header['dp_size']} x TP{header['tp_size']}")
        steps = [record["seq"] for record in records if record["kind"] == "step"]
        if not steps or steps != list(range(1, len(steps) + 1)):
            raise ValueError(f"{role}: {process['path']} skips steps")
    for dp in range(dp_size):
        hosts = {found[dp, tp][0]["header"]["host"] for tp in range(tp_size)}
        if len(hosts) != 1:
            raise ValueError(f"{role}: the TP ranks of DP engine {dp} run on {sorted(hosts)}; "
                             "their monotonic clocks are not comparable")
    return {key: files[0] for key, files in found.items()}


def join_by_ordinal(processes: dict[tuple[int, int], dict]) -> tuple[dict, set[int], set[int]]:
    """Per process, its steps by DP all-reduce ordinal; the ordinals every process joined; and
    the trailing ordinals some process lacks."""
    by_ordinal = {key: {record["sync"]["ordinal"]: record for record in process["records"]
                        if record["kind"] == "step" and "sync" in record}
                  for key, process in processes.items()}
    ordinals = set.intersection(*(set(records) for records in by_ordinal.values()))
    partial = set.union(*(set(records) for records in by_ordinal.values())) - ordinals
    # A force-killed worker leaves only its last steps unwritten. An all-reduce whose missing
    # participant ran with requests, or was a dummy peer of one, would bias or drop samples.
    useful = max(ordinal for records in by_ordinal.values() for ordinal, record in records.items()
                 if not record["dummy"])
    lost = sorted(ordinal for ordinal in partial if ordinal <= useful)
    if lost:
        raise ValueError(f"All-reduces {lost[:5]} lack a participant at or before the last step with requests "
                         f"(all-reduce {useful}); a probe file lost steps")
    return by_ordinal, ordinals, partial


def distribution(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    quartiles = statistics.quantiles(values, n=4) if len(values) > 1 else values * 3
    return {"n": len(values), "mean": statistics.fmean(values), "p25": quartiles[0],
            "median": quartiles[1], "p75": quartiles[2], "min": min(values), "max": max(values)}


def perturbation(probe: dict, clean: dict) -> dict:
    """The probe run passes when each client mean stays within the clean run's repeat range."""
    checks = {}
    for metric in ("ttft_ms", "tpot_ms"):
        shift = probe["repeat_metric_means"][metric] - clean["repeat_metric_means"][metric]
        spread = clean["repeat_variation"][metric]["max"] - clean["repeat_variation"][metric]["min"]
        checks[metric] = {"probe_mean": probe["repeat_metric_means"][metric],
                          "clean_mean": clean["repeat_metric_means"][metric],
                          "shift": shift, "clean_repeat_range": spread, "within": abs(shift) <= spread}
    return {"status": "PASS" if all(check["within"] for check in checks.values()) else "PERTURBED",
            "metrics": checks}
