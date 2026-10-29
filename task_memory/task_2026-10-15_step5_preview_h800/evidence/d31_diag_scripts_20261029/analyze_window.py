"""Diagnostic only (D31.10): Frontier DECODE step time versus requests per engine.

Like analyze.py, but joins EP waves to steps by time: a DECODE stage row covers the EP waves of
its replica that start inside [stage_start_ts, stage_end_ts). Both DP lanes of a replica share
these waves (EP synchronization), so each wave counts once per step. Per wave and phase the
slowest EP lane is taken; per step the waves are summed over layers.

Usage: analyze_window.py <run_dir> [size ...]
"""
import bisect, collections, json, statistics, sys
from pathlib import Path

PHASES = ("pre_dispatch", "dispatch", "routed_compute", "combine", "post_combine")
run = Path(sys.argv[1])
steps = [row for row in map(json.loads, open(run / "frontier_stage_batch_ledger.jsonl"))
         if row["cluster_type"] == "DECODE"]
waves = {}
with open(run / "frontier_ep_wave_lane_ledger.jsonl") as handle:
    for line in handle:
        row = json.loads(line)
        if row["cluster"] != "DECODE":
            continue
        key = (row["replica_id"], row["wave_start_time_s"], row["global_layer_ids"][0])
        wave = waves.setdefault(key, {"phases": {}, "ops": {}})
        for phase, value in row["phases"].items():
            if value["duration_ms"] > wave["phases"].get(phase, -1.0):
                wave["phases"][phase] = value["duration_ms"]
                for name, ms in value["operators_ms"].items():
                    wave["ops"][(phase, name)] = ms
by_replica = collections.defaultdict(list)
for (replica, start, _layer), wave in waves.items():
    by_replica[replica].append((start, wave))
for items in by_replica.values():
    items.sort(key=lambda item: item[0])
starts = {replica: [start for start, _ in items] for replica, items in by_replica.items()}

groups = collections.defaultdict(list)
for row in steps:
    items = by_replica[row["replica_id"]]
    keys = starts[row["replica_id"]]
    inside = items[bisect.bisect_left(keys, row["stage_start_ts"]):bisect.bisect_left(keys, row["stage_end_ts"])]
    phases, ops = collections.defaultdict(float), collections.defaultdict(float)
    for _, wave in inside:
        for phase, ms in wave["phases"].items():
            phases[phase] += ms
        for (phase, name), ms in wave["ops"].items():
            ops[name] += ms
    for name, ms in row["execution_time"]["component_ledger_ms"].items():
        ops["stage:" + name] += ms
    tokens = row["request_num_tokens"]
    kind = "piecewise" if max(tokens) > 1 else "full"
    groups[(kind, len(tokens))].append({
        "step_ms": 1e3 * (row["stage_end_ts"] - row["stage_start_ts"]),
        "stage_ms": row["execution_time"]["total_time_ms"], "waves": len(inside),
        "phases": phases, "ops": ops})

print("kind      reqs steps waves  step_ms  stage_ms  " + "  ".join(f"{p[:9]:>9}" for p in PHASES))
for (kind, size), records in sorted(groups.items()):
    med = lambda values: statistics.median(values)
    print(f"{kind:9} {size:4d} {len(records):5d} {med([r['waves'] for r in records]):5.0f} "
          f"{med([r['step_ms'] for r in records]):8.2f} {med([r['stage_ms'] for r in records]):8.2f}  "
          + "  ".join(f"{med([r['phases'].get(p, 0.0) for r in records]):9.2f}" for p in PHASES))
for size in map(int, sys.argv[2:]):
    records = groups[("full", size)]
    names = sorted({name for r in records for name in r["ops"]})
    print(f"\nfull steps with {size} requests: {len(records)}")
    for name in sorted(names, key=lambda n: -statistics.median([r["ops"].get(n, 0.0) for r in records])):
        value = statistics.median([r["ops"].get(name, 0.0) for r in records])
        if value > 0.01:
            print(f"  {name:<52} {value:8.3f} ms")
