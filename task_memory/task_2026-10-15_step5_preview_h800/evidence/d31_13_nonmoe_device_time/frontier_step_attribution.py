"""Diagnostic only (D31.13 follow-up 2): Frontier DECODE step prices per operator and kernel gap.

Usage: frontier_step_attribution.py <run_dir> --sizes 9 13 --output <json>

Same join as d31_diag_scripts_20261029/analyze_window.py: a DECODE stage row covers the EP waves
of its replica that start inside [stage_start_ts, stage_end_ts); per wave and phase the slowest
EP lane supplies the duration, its operators and its kernel gap; per step the waves are summed.
Only FULL CUDA Graph rows (one token per request) are kept. Per requested size it reports the
median step time, stage time, per-phase duration and kernel gap, and the median of every stage
component and wave operator. It also splits the step into the wave spans (first lane start to
last lane end, `wave_span_ms`) and the time outside them (`outside_waves_ms`: before the first
wave, between waves and after the last). Steps whose outside time exceeds the stage time by more
than HOST_DELAY_MS carry a host delay before the forward start (the KV-block zeroing host term on
resetting steps); they are reported separately from the other steps.
"""

from __future__ import annotations

import argparse
import bisect
from collections import defaultdict
import json
from pathlib import Path
import statistics

PHASES = ("pre_dispatch", "dispatch", "routed_compute", "combine", "post_combine")
# Well below the 5.96 ms decode zeroing host price and well above wave-join rounding.
HOST_DELAY_MS = 1.0


def load_waves(path: Path) -> dict:
    waves = {}
    with path.open() as handle:
        for line in handle:
            if '"cluster": "DECODE"' not in line:
                continue
            row = json.loads(line)
            key = (row["replica_id"], row["wave_start_time_s"], row["global_layer_ids"][0])
            wave = waves.setdefault(key, {"phases": {}, "end_s": row["wave_end_time_s"]})
            wave["end_s"] = max(wave["end_s"], row["wave_end_time_s"])
            for phase, value in row["phases"].items():
                if value["duration_ms"] > wave["phases"].get(phase, {}).get("duration_ms", -1.0):
                    wave["phases"][phase] = value
    by_replica = defaultdict(list)
    for (replica, start, _), wave in waves.items():
        by_replica[replica].append((start, wave))
    for items in by_replica.values():
        items.sort(key=lambda item: item[0])
    return by_replica


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    by_replica = load_waves(args.run_dir / "frontier_ep_wave_lane_ledger.jsonl")
    starts = {replica: [start for start, _ in items] for replica, items in by_replica.items()}
    records = defaultdict(list)
    with (args.run_dir / "frontier_stage_batch_ledger.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            tokens = row.get("request_num_tokens") or []
            if row["cluster_type"] != "DECODE" or max(tokens) > 1 or len(tokens) not in args.sizes:
                continue
            items = by_replica[row["replica_id"]]
            keys = starts[row["replica_id"]]
            inside = items[bisect.bisect_left(keys, row["stage_start_ts"]):
                           bisect.bisect_left(keys, row["stage_end_ts"])]
            values = defaultdict(float)
            previous_end = row["stage_start_ts"]
            for start, wave in inside:
                # Step time outside the waves: before the first, between waves, after the last.
                values["outside_waves_ms"] += 1e3 * (start - previous_end)
                values["wave_span_ms"] += 1e3 * (wave["end_s"] - start)
                previous_end = wave["end_s"]
                for phase, value in wave["phases"].items():
                    values[f"phase:{phase}"] += value["duration_ms"]
                    values[f"gap:{phase}"] += value.get("kernel_gap_ms", 0.0)
                    for name, ms in value["operators_ms"].items():
                        values[f"{phase}:{name}"] += ms
            execution = row["execution_time"]
            for name, ms in execution["component_ledger_ms"].items():
                values[f"stage:{name}"] += ms
            for name, value in execution.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    values[f"stage_scalar:{name}"] += value
            values["outside_waves_ms"] += 1e3 * (row["stage_end_ts"] - previous_end)
            values["step_ms"] = 1e3 * (row["stage_end_ts"] - row["stage_start_ts"])
            values["waves"] = len(inside)
            values["host_delay_ms"] = values["outside_waves_ms"] - execution["total_time_ms"]
            kind = "host_delay" if values["host_delay_ms"] > HOST_DELAY_MS else "no_host_delay"
            records[(len(tokens), kind)].append(values)
    result = {"diagnostic_only": True, "run_dir": str(args.run_dir), "sizes": {}}
    for size in args.sizes:
        if not records[(size, "host_delay")] and not records[(size, "no_host_delay")]:
            raise ValueError(f"No FULL DECODE rows with {size} requests")
        for kind in ("host_delay", "no_host_delay"):
            rows = records[(size, kind)]
            if not rows:
                continue
            names = sorted({name for r in rows for name in r})
            result["sizes"][f"{size}:{kind}"] = {"steps": len(rows), "median": {
                name: statistics.median(r.get(name, 0.0) for r in rows) for name in names}}
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    for size, entry in result["sizes"].items():
        print(f"\nFULL DECODE steps, {size}: {entry['steps']}")
        for name, value in sorted(entry["median"].items(), key=lambda item: -abs(item[1])):
            if abs(value) > 0.005:
                print(f"  {name:<64} {value:9.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
