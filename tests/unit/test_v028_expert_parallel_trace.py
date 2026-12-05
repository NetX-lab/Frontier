from __future__ import annotations

import gzip
import importlib.util
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "tests/integration/v028_h800/expert_parallel/trace.py"
FIXTURE_PATH = ROOT / "tests/fixtures/vllm_versions/v0.28.0/expert_parallel/synthetic_trace.json"


def load_module():
    spec = importlib.util.spec_from_file_location("v028_expert_trace", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic_events():
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))["traceEvents"]


def test_nccl_all_reduce_reports_group_participants_and_payload():
    module = load_module()
    result = module.analyze_events([synthetic_events()[0]], "decode")
    row = result["all_collective_kernels"][0]
    assert row["operation"] == "all_reduce"
    assert row["process_group"] == "tp"
    assert row["participants"] == 2
    assert row["payload"] == {"bytes": 8192, "source": "trace byte field"}
    assert row["provider"] == "nccl"
    assert result["tp_all_reduce_kernels"][0]["kernel"] == "ncclDevKernel_AllReduce_RING_LL"


def test_custom_all_reduce_uses_shapes_when_group_metadata_is_missing():
    module = load_module()
    result = module.analyze_events([synthetic_events()[1]], "prefill")
    row = result["all_collective_kernels"][0]
    assert row["operation"] == "all_reduce"
    assert row["provider"] == "vllm_custom_all_reduce"
    assert row["process_group"] is None
    assert row["participants"] is None
    assert row["payload"] == {"bytes": 128 * 2048 * 2, "source": "trace input shape and dtype"}
    assert result["tp_all_reduce_status"].startswith("unknown:")


def test_all_to_all_fused_collective_and_dispatch_combine_are_reported():
    module = load_module()
    events = synthetic_events()
    all_to_all = module.analyze_events([events[2]], "mixed")
    fused = module.analyze_events([events[3]], "decode")
    dispatch = module.analyze_events(events[10:], "mixed")
    assert all_to_all["all_to_all_present"] is True
    assert all_to_all["all_collective_kernels"][0]["participants"] == 4
    assert fused["all_collective_kernels"][0]["provider"] == "fused_all_reduce_rmsnorm"
    assert dispatch["dispatch_kernel_present"] is True
    assert dispatch["combine_kernel_present"] is True


def test_full_decode_and_piecewise_mixed_graph_evidence():
    module = load_module()
    events = synthetic_events()
    decode = module.analyze_events(events[4:7], "decode")
    mixed = module.analyze_events(events[7:], "mixed")
    assert decode["cuda_graph"]["form"] == "FULL"
    assert decode["cuda_graph"]["moe_layer_inside_captured_graph"] is True
    assert mixed["cuda_graph"]["form"] == "PIECEWISE"
    assert mixed["cuda_graph"]["moe_layer_inside_captured_graph"] is True


def test_graph_form_is_unknown_when_trace_has_no_graph_metadata():
    module = load_module()
    event = {
        "ph": "X", "cat": "kernel", "name": "fused_moe_kernel",
        "args": {"layer_name": "model.layers.0.mlp.experts"},
    }
    assert module.analyze_events([event], "decode")["cuda_graph"]["form"] == "unknown"


def test_gzip_trace_reader_supports_kineto_json(tmp_path):
    module = load_module()
    destination = tmp_path / "trace.json.gz"
    with gzip.open(destination, "wt", encoding="utf-8") as stream:
        json.dump({"traceEvents": synthetic_events()}, stream)
    assert len(module._load_events(destination)) == len(synthetic_events())


def test_analyze_cli_accepts_output_after_subcommand(tmp_path, monkeypatch):
    module = load_module()
    trace_root = tmp_path / "traces"
    trace_root.mkdir()
    (trace_root / "trace.json").write_text(
        json.dumps({"traceEvents": synthetic_events()[:1]}), encoding="utf-8"
    )
    engine_log = tmp_path / "engine.log"
    engine_log.write_text("", encoding="utf-8")
    phase_manifest = tmp_path / "phases.json"
    phase_manifest.write_text(
        json.dumps({"phases": {"decode": {"traces": ["trace.json"]}}}), encoding="utf-8"
    )
    output = tmp_path / "analysis.json"
    monkeypatch.setattr(sys, "argv", [
        str(MODULE_PATH), "analyze", "--trace-root", str(trace_root),
        "--engine-log", str(engine_log), "--phase-manifest", str(phase_manifest),
        "--output", str(output),
    ])
    assert module.main() == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["trace_files"][0]["sha256"]


def test_analyze_run_emits_one_report_for_all_three_layouts(tmp_path, monkeypatch):
    module = load_module()
    monkeypatch.syspath_prepend(str(MODULE_PATH.parent))
    run_root = tmp_path / "run"
    layout_names = ["tp2_ep2", "tp4_ep4", "tp8_ep8"]
    for name in layout_names:
        clean = run_root / name / "clean"
        trace_root = clean / "traces"
        trace_root.mkdir(parents=True)
        (trace_root / "decode.json").write_text(
            json.dumps({"traceEvents": synthetic_events()[:1]}), encoding="utf-8"
        )
        (clean / "engine.log").write_text("", encoding="utf-8")
        (clean / "phase_manifest.json").write_text(
            json.dumps({"phases": {"decode": {"traces": ["decode.json"]}}}),
            encoding="utf-8",
        )
        diagnostic = run_root / name / "diagnostic"
        routing = diagnostic / "routing"
        routing.mkdir(parents=True)
        (diagnostic / "phase_manifest.json").write_text(
            json.dumps({"phases": {"decode": {"start_ns": 0, "end_ns": 100}}}),
            encoding="utf-8",
        )

    experiment = tmp_path / "experiment.json"
    experiment.write_text(json.dumps({
        "layouts": [{"name": name} for name in layout_names],
        "routing_comparison": {"seed": 0, "max_total_variation_distance": 0.1},
    }), encoding="utf-8")
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"num_experts": 4, "num_experts_per_tok": 2}), encoding="utf-8")
    output = run_root / "analysis.json"
    monkeypatch.setattr(sys, "argv", [
        str(MODULE_PATH), "analyze-run", "--run-root", str(run_root),
        "--experiment-config", str(experiment), "--model-config", str(model),
        "--output", str(output),
    ])

    assert module.main() == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert list(report["layouts"]) == layout_names
    assert all(report["layouts"][name]["trace"]["trace_set_sha256"] for name in layout_names)
