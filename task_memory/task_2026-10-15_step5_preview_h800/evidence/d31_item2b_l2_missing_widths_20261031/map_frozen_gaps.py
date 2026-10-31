"""Map the 28 recorded runtime range failures to frozen L2/source evidence."""
import csv
import gzip
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import platform
import subprocess
import sys

TASK = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
DIRECT = Path("/data/ycfeng/tmp/d31_direct_profiling_20261031_01")
INVENTORY = Path("/data/ycfeng/tmp/d31_inventory_20261030")
OLD = TASK / "evidence/d31_item2b_l2_trainer_consumption_20261031"
csv.field_size_limit(16 * 1024 * 1024)
inputs = {}

def load(path):
    raw = path.read_bytes()
    inputs[str(path)] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    return json.loads(raw)

def write(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")

def blob(label, value):
    digest = hashlib.sha256(value.encode()).hexdigest()
    target = OUT / f"{label}_{digest}.json"
    if not target.exists():
        target.write_text(value + "\n")
    return {"path": target.name, "original_field_sha256": digest}

queries = load(OLD / "queries.json")
observations = load(DIRECT / "l2_candidates01/observations.json")
selection = load(DIRECT / "l2_candidates01/selection.json")
demand = load(DIRECT / "l2_candidates01/observed_source_widths.json")
gaps = [q for q in queries if q["status"] == "FAIL" and q["operator"] != "emb"]
assert len(gaps) == 28
needed = Counter((q["role"], q["method"], q["num_tokens"]) for q in gaps)
methods = {"CUDA_EVENT": "cuda_event", "KERNEL_ONLY": "record_function"}
rows_by_file, collections, manifests = {}, {}, {}
for role in ("PREFILL", "DECODE"):
    collections[role] = load(DIRECT / "results" / f"item2b_l2_linear_{role.lower()}_20261030_01" / "collection.json")
    manifests[role] = load(Path(f"/data/ycfeng/tmp/d31_l2_linear_20261030_01/{role.lower()}/stage/manifest.json"))
for role, method in sorted({(q["role"], q["method"]) for q in gaps}):
    receipt = next(f for f in collections[role]["files"] if f["method"] == method)
    path = Path(receipt["path"])
    raw = path.read_bytes()
    info = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    assert info["sha256"] == receipt["sha256"] and info["bytes"] == receipt["bytes"]
    inputs[str(path)] = info
    with path.open() as handle:
        rows_by_file[(role, method)] = list(csv.DictReader(handle))

witnesses = {}
for case in ("h200_32", "h200_64"):
    directory = INVENTORY / f"{case}_source02"
    summary = load(directory / "inventory_summary.json")
    assert summary["actual_pricing_policy"] == "balanced"
    role_inputs = {role: load(directory / f"{role.lower()}_inputs.json.gz")["inputs"] for role in ("PREFILL", "DECODE")}
    source_path = directory / "source_forwards.jsonl.gz"
    compressed = source_path.read_bytes()
    inputs[str(source_path)] = {"sha256": hashlib.sha256(compressed).hexdigest(), "bytes": len(compressed)}
    with gzip.open(source_path, "rt") as handle:
        for line_index, line in enumerate(handle):
            forward = json.loads(line)
            role = forward["role"]
            source_input = role_inputs[role][forward["input_index"]]
            for lane_index, frame in enumerate(source_input["source_frames"]):
                width = frame["physical_rows"]
                graph = forward["graph_modes"][lane_index]
                # DECODE family comes from the completed admission/source-width record.
                # Preserve PIECEWISE/FULL as separate source evidence; do not infer
                # the outside-attention FFN family from the attention graph label.
                method = "KERNEL_ONLY" if role == "DECODE" or graph == "FULL" else "CUDA_EVENT"
                if (role, method, width) not in needed:
                    continue
                key = f"{case}:{role}:{method}:{width}"
                entry = witnesses.setdefault(key, {"case": case, "role": role, "method": method,
                    "num_tokens": width, "source_input_path": str(directory / f"{role.lower()}_inputs.json.gz"),
                    "source_forwards_path": str(source_path), "lane_occurrences": 0,
                    "graph_counts": {}, "first_by_live_state": {},
                    "binding": "Original balanced-schedule demand witness; linear CSV records scalar width, not this input ID."})
                entry["lane_occurrences"] += 1
                entry["graph_counts"][graph] = entry["graph_counts"].get(graph, 0) + 1
                live = sum(frame["query_lens"])
                state = "dummy" if live == 0 else "active_padded" if live < width else "active_unpadded"
                if state not in entry["first_by_live_state"]:
                    entry["first_by_live_state"][state] = {"moe_input_id": source_input["moe_input_id"],
                        "input_index": forward["input_index"], "source_lane_id": frame["source_lane_id"],
                        "source_forwards_jsonl_index": line_index, "forward_group_id": forward["forward_group_id"],
                        "source_batch_id": forward["source_batch_ids"][lane_index],
                        "request_ids": forward["request_ids"][lane_index], "graph_mode": graph,
                        "physical_rows": width, "live_rows": live, "source_frame": frame,
                        "gathered_physical_rows": source_input["gathered_physical_rows"]}
write("source_frame_witnesses.json", witnesses)

mapped = []
row_identities = {}
for query in gaps:
    matches = [(i, row) for i, row in enumerate(observations)
        if all(row[k] == query[k] for k in ("role", "method", "operator", "num_tokens"))]
    assert len(matches) == 1
    ledger_index, observation = matches[0]
    assert not observation["candidate"] and observation["reasons"] == ["cv"] and observation["samples"] == 20
    role, method, operator = (observation[k] for k in ("role", "method", "operator"))
    receipt = next(f for f in collections[role]["files"] if f["method"] == method)
    row = rows_by_file[(role, method)][observation["row_index"]]
    assert int(row["num_tokens"]) == observation["num_tokens"] and row["measurement_type"] == method
    stats = {key.removeprefix(f"time_stats.{operator}."): value for key, value in row.items()
        if key.startswith(f"time_stats.{operator}.")}
    assert float(stats["count"]) == 20 and float(stats["median"]) == observation["median_ms"]
    assert abs(float(stats["std"]) / float(stats["mean"]) - observation["cv"]) <= 1e-15
    identity_key = f"{observation['run_id']}:{method}:row={observation['row_index']}"
    if identity_key not in row_identities:
        identity = {k: v for k, v in row.items() if not k.startswith("time_stats.")}
        for field in ("native_facts", "quant_signature"):
            identity[field] = blob(field, identity[field])
        row_identities[identity_key] = identity
    witness_keys = [f"{case}:{role}:{method}:{observation['num_tokens']}" for case in ("h200_32", "h200_64")]
    assert witness_keys[0] in witnesses
    required = next(d for d in demand["rows"] if all(d[k] == query[k] for k in ("role", "method", "operator")))
    assert observation["num_tokens"] in required["source_widths_required"]
    mapped.append({"original_locator": {"run_id": observation["run_id"], "method": method,
        "csv_data_row_index_zero_based": observation["row_index"], "operator": operator},
        "frozen_ledger_index_zero_based": ledger_index, "observation": observation,
        "original_csv_receipt": receipt, "original_stats_raw_strings_ms": stats,
        "typed_operator_contract": json.loads(row["typed_operator_contracts"])[operator],
        "row_identity_key": identity_key, "prior_query": query,
        "source_frame_witness_keys": [k for k in witness_keys if k in witnesses],
        "h200_64_same_width_demand_observed": witness_keys[1] in witnesses,
        "retained_sample_evidence": {"summary_samples": 20, "original_event_sample_array_persisted": False,
            "linear_trace_to_row_index_retained": False, "raw_sample_array_recovered": False,
            "trace_directory_if_record_function": str(Path(receipt["cloud_path"]).parent / "profiler_traces") if method == "KERNEL_ONLY" else None,
            "limit": "Only original CSV summary/CV is retained in these exact collection records. No linear trace ID/hash/member mapping is supplied; unrelated MoE trace arrays are not substitutes."}})
write("gap_rows.json", mapped)
write("row_identities.json", row_identities)
fields = ["role", "method", "operator", "num_tokens", "run_id", "row_index", "ledger_index", "row_tp", "samples", "median_ms", "cv", "fitted_widths", "h200_64_same_width_demand_observed"]
with (OUT / "gap_rows.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    for item in mapped:
        obs = item["observation"]
        writer.writerow({**{k: obs[k] for k in ("role", "method", "operator", "num_tokens", "run_id", "row_index")},
            "ledger_index": item["frozen_ledger_index_zero_based"],
            "row_tp": row_identities[item["row_identity_key"]]["num_tensor_parallel_workers"],
            "samples": obs["samples"], "median_ms": obs["median_ms"], "cv": obs["cv"],
            "fitted_widths": json.dumps(item["prior_query"]["fitted_widths"]),
            "h200_64_same_width_demand_observed": item["h200_64_same_width_demand_observed"]})

packages = []
for role, method_list, widths in (("PREFILL", ["CUDA_EVENT", "KERNEL_ONLY"], [1]), ("DECODE", ["KERNEL_ONLY"], [1, 2, 4, 8, 40, 48])):
    old = manifests[role]
    run_id = f"item2b_l2_missing_{role.lower()}_20261031_01"
    cloud = f"/mnt/codesign-exp/ycfeng/frontier/step5_profiling/{run_id}"
    commands = []
    for method in method_list:
        command = next(c for c in old["producer_commands"] if c["method"] == methods[method])
        args = command["arguments"].copy()
        start, end = args.index("--num_tokens_list") + 1, args.index("--max_tokens")
        args[start:end] = list(map(str, widths))
        args[args.index("--max_tokens") + 1] = str(max(widths))
        args[args.index("--output_dir") + 1] = cloud + "/linear"
        projected = [r for r in old["linear_plan"]["planned_csv_rows"] if r["num_tokens"] in widths]
        assert len(projected) == 2 * len(widths)
        targets = [item["original_locator"] for item in mapped if item["observation"]["role"] == role and item["observation"]["method"] == method]
        commands.append({"family": "linear", "method": methods[method], "measurement_type": method,
            "arguments": args, "executed": False, "expected_csv_rows": len(projected),
            "expected_operator_observations": sum(len(r["operators"]) for r in projected),
            "projected_csv_rows_from_original_manifest": projected, "target_original_locators": targets})
    packages.append({"role": role, "generation": run_id, "linear_tokens": widths,
        "proposed_stage": f"/data/ycfeng/tmp/d31_l2_missing_widths_20261031_01/{role.lower()}/stage",
        "cloud_output": cloud, "source": old["source"], "image": old["image"],
        "model_config_sha256": old["measurement_plan"]["model_config_sha256"],
        "offline_dependency_site": "/data/ycfeng/tmp/d31_item2b_env_20261029/offline_site",
        "native_receipt_inputs": {k: old["measurement_plan"][k] for k in ("image_source_hashes", "native_source_receipt", "native_derivation_manifest")},
        "producer_commands": commands, "staged": False, "submitted": False, "admitted": False})
write("minimal_input_design.json", {"packages": packages, "producer_calls": 3,
    "expected_csv_rows": sum(c["expected_csv_rows"] for p in packages for c in p["producer_commands"]),
    "expected_operator_observations": sum(c["expected_operator_observations"] for p in packages for c in p["producer_commands"]),
    "target_gaps": 28, "status": "DESIGN_ONLY_NOT_STAGED_OR_EXECUTED"})
summary = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "python": sys.executable,
    "python_version": platform.python_version(), "head_at_mapping": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    "status": "EXACT_FROZEN_MAPPING_COMPLETE", "gap_count": len(mapped),
    "families": dict(Counter(f"{q['role']}:{q['method']}" for q in gaps)),
    "original_rows": len(row_identities), "all_excluded_only_for_cv": True, "all_samples": 20,
    "minimum_cv": min(item["observation"]["cv"] for item in mapped),
    "maximum_cv": max(item["observation"]["cv"] for item in mapped),
    "h200_64_same_width_gap_points": sum(item["h200_64_same_width_demand_observed"] for item in mapped),
    "source_frame_witness_groups": len(witnesses), "fits_queries_fidelity_stage_checks_gpu_platform_calls": 0}
write("mapping_summary.json", summary)
write("input_index.json", inputs)
print(json.dumps(summary, indent=2))
