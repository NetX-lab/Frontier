"""CPU-only compact provenance/ownership inputs; never collects or changes prices.

Read existing native/class/rail outputs and historical collective records. Preserve
CSV physical line numbers and source hashes. Run with CPython 3.12; stdlib only.
"""
from __future__ import annotations

import argparse
import csv
import difflib
import re
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
TASK = ROOT / "task_memory/task_2026-10-15_step5_preview_h800"
GE10 = ROOT.parent / "step5-d31-13-payload"
PROFILES = Path("/data/ycfeng/tmp/step5_d31_profiles_20261026/merged04")
RAW = Path("/data/ycfeng/tmp/step5_d31_comm_20261026/downloads/d31_h200_s1_20261026_01/artifacts/collectives")
NONMOE = Path("/data/ycfeng/tmp/d31_13_nonmoe")
RAILS = Path("/data/ycfeng/tmp/d31_13_dispatch")
PUBLISHED = Path("/data/ycfeng/tmp/d29_published_sources01/source")
NATIVE_STAGE = Path("/data/ycfeng/tmp/d31_item5_20261029/h200_64_devtl01/stage")


def identity(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": h.hexdigest()}


def selected_csv(path, predicate):
    selected = []
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        line = 2
        for row in reader:
            if predicate(row):
                selected.append({"csv_line": line, **row})
            line = reader.line_num + 1
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = {}
    sources = {
        "published_model": PUBLISHED / "vllm/models/step5/nvidia/model.py",
        "published_router": PUBLISHED / "vllm/model_executor/layers/fused_moe/router/routing_simulator_router.py",
        "published_attention_backend": PUBLISHED / "vllm/v1/attention/backends/flash_attn.py",
        "published_attention_interface": PUBLISHED / "vllm/vllm_flash_attn/flash_attn_interface.py",
        "native_serving_config": NATIVE_STAGE / "config.json",
        "native_serving_bindings": NATIVE_STAGE / "runtime_source_bindings.json",
        "native_decode_startup": NATIVE_STAGE / "evidence/nodes/gpu-h200-0504.lgcm.sh.istep.fun/server.log",
        "collective_source_comparison": TASK / "evidence/d31_item5_devtl_20261029/collective_source_comparison.json",
        "native_model": TASK / "native_pd_20261020/image_source/vllm/models/step5/nvidia/model.py",
        "native_attention": TASK / "native_pd_20261020/image_source/vllm/models/step5/nvidia/sparse_attention.py",
        "native_ag_rs": TASK / "step5_comm_20261020/image_source/vllm/distributed/device_communicators/all2all.py",
        "native_prepare": TASK / "step5_comm_20261020/image_source/vllm/model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py",
        "native_local_prepare": TASK / "step5_comm_20261020/image_source/vllm/model_executor/layers/fused_moe/prepare_finalize/no_dp_ep.py",
        "native_moe_layer": TASK / "step5_comm_20261020/image_source/vllm/model_executor/layers/fused_moe/layer.py",
        "native_modular": TASK / "step5_comm_20261020/image_source/vllm/model_executor/layers/fused_moe/modular_kernel.py",
        "native_logits": TASK / "step5_comm_20261020/image_source/vllm/model_executor/layers/logits_processor.py",
        "native_communicator": TASK / "step5_comm_20261020/image_source/vllm/distributed/device_communicators/cuda_communicator.py",
        "native_parallel": TASK / "step5_comm_20261020/image_source/vllm/distributed/parallel_state.py",
        "native_embedding": TASK / "step5_comm_20261020/image_source/vllm/model_executor/layers/vocab_parallel_embedding.py",
        "native_linear": TASK / "step5_comm_20261020/image_source/vllm/model_executor/layers/linear.py",
        "native_moe_runner": TASK / "step5_comm_20261020/image_source/vllm/model_executor/layers/fused_moe/runner/moe_runner.py",
        "native_model_runner": TASK / "step5_comm_20261020/image_source/vllm/v1/worker/gpu/model_runner.py",
        "native_dp_utils": TASK / "step5_comm_20261020/image_source/vllm/v1/worker/gpu/dp_utils.py",
        "benchmark": GE10 / "frontier/profiling/collectives/vllm_collective_benchmark.py",
        "backend": GE10 / "frontier/cc_backend/backends/measured_cc_backend.py",
        "ledger_rounding": GE10 / "frontier/metrics/metrics_store.py",
        "gap": GE10 / "frontier/execution_time_predictor/kernel_gap.py",
        "attention_profile": GE10 / "frontier/profiling/step5/vllm_wrapper.py",
        "moe_profile": GE10 / "frontier/profiling/moe/moe_vllm_kernel.py",
        "moe_wrapper": GE10 / "frontier/profiling/moe/moe_wrapper.py",
        "moe_routing": GE10 / "frontier/profiling/moe/moe_impl.py",
        "moe_operators": GE10 / "frontier/execution_time_predictor/moe_operator_times.py",
        "moe_features": GE10 / "frontier/execution_time_predictor/moe_routing_workload.py",
        "step5_loader": GE10 / "frontier/execution_time_predictor/step5.py",
        "moe_adapter": GE10 / "frontier/profiling/moe/fp8_block_experts.py",
        "linear_profile": GE10 / "frontier/profiling/linear_op/linear_op_impl.py",
        "linear_wrapper": GE10 / "frontier/profiling/linear_op/linear_op_wrapper.py",
        "cpu_probe": GE10 / "frontier/profiling/cpu_overhead/vllm_cpu_probe.py",
        "cpu_predictor": GE10 / "frontier/execution_time_predictor/sklearn_execution_time_predictor.py",
        "followup2_mapping": (TASK / "evidence/d31_13_post_option4_budget") / "../d31_13_nonmoe_device_time/nonmoe_reconciliation.py",
        "followup2_attribution": (TASK / "evidence/d31_13_post_option4_budget") / "../d31_13_nonmoe_device_time/frontier_step_attribution.py",
        "predictor": GE10 / "frontier/execution_time_predictor/sklearn_moe_execution_time_predictor.py",
    }
    for name, path in sources.items():
        inputs[name] = identity(path)
    for path in [RAW / "plan.json", RAW / "measurements.jsonl", RAW / "kernels.jsonl",
                 GE10 / "data/profiling/network/h200_dgx/step5_tp8_dp4/summary.csv",
                 NONMOE / "attention_compare.json", NONMOE / "frontier_steps.json",
                 TASK / "evidence/d31_h200_step5_kernel_gap_proxy.csv"]:
        inputs[str(path)] = identity(path)
    plan = json.loads((RAW / "plan.json").read_text())
    settings = {k: v for k, v in plan["config"].items() if k not in ("grid", "output_dir")}
    compact = []
    count = 0
    with (RAW / "measurements.jsonl").open() as stream:
        for line, text in enumerate(stream, 1):
            count += 1
            row = json.loads(text)
            if row["scenario"] != "graph_decode_b16" or row["op"] == "cpu_all_reduce":
                continue
            kept = {k: v for k, v in row.items() if not k.startswith("per_rank")}
            kept["jsonl_line"] = line
            # Preserve only diagnostics about the timing array, not its large data.
            kept["repeat_counts"] = sorted({len(v) for v in row["per_rank_call_us"] if v is not None})
            kept["participating_timed_ranks"] = sum(v is not None for v in row["per_rank_call_us"])
            compact.append(kept)
    kernel_records = []
    with (RAW / "kernels.jsonl").open() as stream:
        for line, text in enumerate(stream, 1):
            row = json.loads(text)
            if row["scenario"] == "graph_decode_b16":
                kernel_records.append({"jsonl_line": line, **{k: v for k, v in row.items() if not k.startswith("per_rank")}})
    windows = {}
    for tag in ("t036", "t048"):
        blocks_path = NONMOE / f"native/blocks_{tag}.json"
        tp_path = NONMOE / f"native/tp_ar_{tag}.json"
        rail_path = RAILS / f"rails_{tag}.json"
        for path in (blocks_path, tp_path, rail_path):
            inputs[str(path)] = identity(path)
        blocks = json.loads(blocks_path.read_text())
        rails = json.loads(rail_path.read_text())
        prepare = {n: v for b in ("attention_swa", "attention_dsa")
                   for n, v in blocks["summary"]["blocks"][b]["kernels_ms"].items()
                   if "prepare_varlen" in n}
        windows[tag] = {
            "native_summary": blocks["summary"],
            "record_count": len(blocks["records"]),
            "native_prepare_varlen": prepare,
            "rail_summary": rails["summary"],
            "rail_steps": len(rails["steps"]),
            "live_decode_counts": dict(Counter(tuple(s["decode_requests"]) for s in rails["steps"]))
            if rails["steps"] and "decode_requests" in rails["steps"][0] else "see retained step_context outputs",
        }
        # Counter tuple keys need stable, JSON-compatible representation.
        if isinstance(windows[tag]["live_decode_counts"], dict):
            windows[tag]["live_decode_counts"] = {str(k): v for k, v in windows[tag]["live_decode_counts"].items()}
    profile_rows = {}
    for name in ("moe_kernel_only.csv", "linear_op_kernel_only.csv", "step5_attention.csv"):
        path = PROFILES / name
        inputs[str(path)] = identity(path)
        if name.startswith("moe"):
            rows = selected_csv(path, lambda r: r.get("num_tokens") in ("16", "64") and r.get("expert_parallel_size") == "32")
        elif name.startswith("linear"):
            rows = selected_csv(path, lambda r: r.get("num_tokens") == "16" and r.get("num_tensor_parallel_workers") in ("1", "8"))
        else:
            rows = selected_csv(path, lambda r: r.get("graph_mode") == "full" and r.get("batch_size") == "16")
        profile_rows[name] = rows
    native_config = json.loads((NATIVE_STAGE / "config.json").read_text())
    source_matches = {}
    for name, entry in inputs.items():
        if name.startswith(("native_", "published_")) and "source/" in entry["path"]:
            suffix = entry["path"].split("source/")[-1]
            expected = native_config["expected_source_hashes"].get(suffix)
            if expected:
                source_matches[name] = {"expected": expected, "actual": entry["sha256"], "matches": expected == entry["sha256"]}
    startup = []
    startup_path = sources["native_decode_startup"]
    with startup_path.open() as stream:
        for line_no, line in enumerate(stream, 1):
            if "Initializing a V1 LLM engine" in line:
                fields = {}
                for key, pattern in (("tp", r"tensor_parallel_size=(\d+)"), ("dp", r"data_parallel_size=(\d+)"),
                                     ("dtype", r"dtype=([^,]+)"), ("quantization", r"quantization=([^,]+)")):
                    match = re.search(pattern, line)
                    if match: fields[key] = match.group(1)
                startup.append({"file": str(startup_path), "line": line_no, **fields})
    published_parity = {}
    for name, entry in list(inputs.items()):
        if name.startswith("native_") and "image_source/" in entry["path"]:
            published = PUBLISHED / entry["path"].split("image_source/")[-1]
            if published.exists():
                published_entry = identity(published)
                if not any(Path(v["path"]).resolve() == published.resolve() for v in inputs.values()):
                    inputs["published_counterpart_" + name] = published_entry
                published_parity[name] = {"published_path": str(published), "same_bytes": published_entry["sha256"] == entry["sha256"]}
    native_serving = {
        "engine_geometry": {k: native_config["engine"].get(k) for k in
            ("tensor_parallel_size", "data_parallel_size", "pipeline_parallel_size", "enable_expert_parallel", "dtype")},
        "compilation_config": native_config["engine"].get("compilation_config"),
        "routing_strategy": native_config["engine"].get("native_reference", {}).get("routing_strategy"),
        "startup": startup,
        "retained_vs_expected_source": source_matches,
        "published_counterpart_parity": published_parity,
        "published_model_diff_from_retained_N": list(difflib.unified_diff(
            sources["native_model"].read_text().splitlines(), sources["published_model"].read_text().splitlines(), n=3)),
        "collective_source_comparison": json.loads(sources["collective_source_comparison"].read_text()),
        "limit": "Base retained N model differs from published native only by the position-scoping import/wrapper; base model caller line numbers precede +4 lines (+9 for logits). Full inherited native environment and actual per-call tensor receipts are not recorded. C++ prepare_varlen implementation is not in these source snapshots.",
    }
    output = {
        "diagnostic_only": True, "sources": inputs,
        "retained_vllm_version": (TASK / "step5_comm_20261020/image_source/version.txt").read_text().strip(),
        "native_serving": native_serving,
        "collective_settings": settings, "collective_runtime": plan["runtime"],
        "raw_measurement_records": count, "selected_collective_records": compact,
        "selected_collective_kernel_records": kernel_records,
        "profile_rows": profile_rows,
        "attention_compare": json.loads((NONMOE / "attention_compare.json").read_text()),
        "gap_proxy": list(csv.DictReader((TASK / "evidence/d31_h200_step5_kernel_gap_proxy.csv").open())),
        "windows": windows,
    }
    args.output.write_text(json.dumps(output, indent=1) + "\n")
    print(f"PASS: compact audit inputs; {count} raw records, {len(compact)} selected, {len(inputs)} hashed inputs; {args.output.stat().st_size} bytes")


if __name__ == "__main__":
    main()
