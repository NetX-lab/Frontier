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


def test_partial_layer_graph_evidence_does_not_prove_whole_forward_form():
    module = load_module()
    events = synthetic_events()
    decode = module.analyze_events(events[4:7], "decode")
    mixed = module.analyze_events(events[7:], "mixed")
    assert decode["cuda_graph"]["form"] == "unknown"
    assert decode["cuda_graph"]["moe_layer_inside_captured_graph"] is True
    assert mixed["cuda_graph"]["form"] == "unknown"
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
    model.write_text(json.dumps({"num_experts": 4, "num_experts_per_tok": 2, "num_hidden_layers": 1}), encoding="utf-8")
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


def kineto_events(kernel="ncclDevKernel_AllReduce_RING_LL", cpu="record_param_comms"):
    """Kineto CPU ranges own metadata; GPU timestamps need not overlap them."""
    return [
        {"ph": "X", "cat": "python_function", "name": "model.layers.3.mlp.forward",
         "pid": 700, "tid": 701, "ts": 10, "dur": 40},
        {"ph": "X", "cat": "cpu_op", "name": cpu,
         "pid": 700, "tid": 701, "ts": 15, "dur": 20,
         "args": {"External id": 19, "Collective name": "all_reduce",
                  "Process Group Name": "0", "Process Group Description": "tp",
                  "Group size": 2, "In msg nelems": 4096, "dtype": "BFloat16"}},
        {"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel",
         "pid": 700, "tid": 701, "ts": 20, "dur": 2,
         "args": {"correlation": 42, "External id": 19}},
        {"ph": "X", "cat": "kernel", "name": kernel,
         "pid": 0, "tid": 7, "ts": 90, "dur": 8,
         "args": {"correlation": 42, "stream": 7, "graph id": 0,
                  "graph node id": 0, "grid": [1, 1, 1], "block": [256, 1, 1]}},
    ]


def test_kineto_cpu_runtime_gpu_collective_metadata():
    result = load_module().analyze_events(kineto_events(), "prefill")
    row = result["all_collective_kernels"][0]
    assert row["layer_id"] == 3
    assert row["process_group"] == "0"
    assert row["process_group_description"] == "tp"
    assert row["participants"] == 2
    assert row["payload"]["bytes"] == 8192
    assert result["tp_all_reduce_status"] == "known"
    assert result["cuda_graph"]["evidence"]["graph_kernel_count"] == 0


def test_unrelated_cpu_threads_and_ambiguous_correlations_do_not_supply_metadata():
    module = load_module()
    events = kineto_events()
    events[2]["tid"] = 999
    result = module.analyze_events(events, "decode")
    assert result["all_collective_kernels"][0]["layer_id"] is None
    assert result["all_collective_kernels"][0]["payload"]["bytes"] is None
    events = kineto_events()
    events.append({**events[2], "tid": 999})
    assert module.analyze_events(events, "decode")["all_collective_kernels"][0]["participants"] is None


def test_graph_replay_does_not_inherit_enclosing_cpu_collective_parameters():
    events = kineto_events()
    events[2]["name"] = "cudaGraphLaunch"
    events[3]["args"].update({"graph id": 7, "graph node id": 101})
    result = load_module().analyze_events(events, "decode")
    row = result["all_collective_kernels"][0]
    assert row["layer_id"] is None
    assert row["process_group"] is None
    assert row["payload"]["bytes"] is None
    assert result["cuda_graph"]["form"] == "unknown"
    assert result["cuda_graph"]["evidence"]["graph_kernel_count"] == 1


def test_known_flashinfer_fused_collective_names():
    module = load_module()
    for name in ("vllm::flashinfer_trtllm_fused_allreduce_norm", "flashinfer::allreduce_fusion", "allreduce_norm"):
        row = module.analyze_events([{"cat": "kernel", "name": name}], "decode")["all_collective_kernels"][0]
        assert row["provider"] == "fused_all_reduce_rmsnorm"
    events = kineto_events("mnnvl::reduce_kernel", "vllm::flashinfer_trtllm_fused_allreduce_norm")
    row = module.analyze_events(events, "decode")["all_collective_kernels"][0]
    assert row["provider"] == "fused_all_reduce_rmsnorm"


def test_compute_dispatch_and_combine_names_remain_only_candidates():
    events = [{"cat": "kernel", "name": name} for name in (
        "void at::native::dispatch_elementwise<cutlass::Gemm>()",
        "flashinfer::combine_partial_results", "ncclDevKernel_SendRecv")]
    result = load_module().analyze_events(events, "mixed")
    assert result["dispatch_kernel_present"] is False
    assert result["combine_kernel_present"] is False
    assert result["all_to_all_present"] is False
    assert result["dispatch_kernel_candidates"] == [events[0]["name"]]
    assert result["combine_kernel_candidates"] == [events[1]["name"]]


def test_t01_engine_log_preserves_compilation_and_graph_enums():
    module = load_module()
    text = "\n".join(json.loads(FIXTURE_PATH.with_name("t01_engine_excerpt.json").read_text())["lines"])
    result = module._parallel_config(text)
    assert result["parallel_fields"] == {
        "tensor_parallel_size": 2, "pipeline_parallel_size": 1,
        "data_parallel_size": 1, "enable_expert_parallel": True,
    }
    assert result["configured_cuda_graph_mode"] == "FULL_AND_PIECEWISE"
    assert result["compilation_mode"] == "VLLM_COMPILE"
    assert module.analyze_events([], "decode")["cuda_graph"]["form"] == "unknown"


def graph_forward_events(piecewise=False):
    events = [{"ph": "X", "cat": "python_function", "name": "nn.Module: Qwen3MoeForCausalLM_0",
               "pid": 700, "tid": 701, "ts": 0, "dur": 100}]
    for index, graph_id in enumerate((7, 0, 8) if piecewise else (7,)):
        events.extend([
            {"ph": "X", "cat": "cuda_runtime",
             "name": "cudaGraphLaunch" if graph_id else "cudaLaunchKernel",
             "pid": 700, "tid": 701, "ts": 10 + 10 * index, "dur": 2,
             "args": {"correlation": 42 + index}},
            {"ph": "X", "cat": "kernel", "name": "fused_moe_kernel",
             "pid": 0, "tid": 7, "ts": 110 + 10 * index, "dur": 8,
             "args": {"correlation": 42 + index, "graph id": graph_id, "graph node id": 101}},
        ])
    return events


def test_graph_forms_require_complete_forward_and_correlated_launches():
    module = load_module()
    full = module.analyze_events(graph_forward_events(), "decode")
    piecewise = module.analyze_events(graph_forward_events(piecewise=True), "mixed")
    assert full["cuda_graph"]["form"] == "FULL"
    assert full["representative_decoder_layer"] == "unknown"
    assert piecewise["cuda_graph"]["form"] == "PIECEWISE"
    assert piecewise["cuda_graph"]["moe_layer_inside_captured_graph"] is None
    missing_launch = graph_forward_events()
    missing_launch[1]["args"]["correlation"] = 999
    assert module.analyze_events(missing_launch, "decode")["cuda_graph"]["form"] == "unknown"


def test_zero_graph_id_and_unscoped_graph_kernels_do_not_prove_full():
    module = load_module()
    events = graph_forward_events()
    events[2]["args"]["graph id"] = 0
    result = module.analyze_events(events, "decode")["cuda_graph"]
    assert result["evidence"]["graph_kernel_count"] == 0
    assert result["form"] == "unknown"
    events = graph_forward_events()
    events[1]["name"] = "cudaLaunchKernel"
    assert module.analyze_events(events, "decode")["cuda_graph"]["form"] == "unknown"


def test_kineto_single_tensor_shapes_are_not_summed_across_arguments():
    module = load_module()
    events = kineto_events(cpu="vllm::custom_all_reduce", kernel="vllm::custom_all_reduce")
    events[1]["args"] = {"Input Dims": [[128, 2048]], "Input type": ["c10::BFloat16"]}
    assert module.analyze_events(events, "prefill")["all_collective_kernels"][0]["payload"]["bytes"] == 524288
    events[1]["args"] = {"Input Dims": [[128, 2048], [128]], "Input type": ["float16", "float16"]}
    assert module.analyze_events(events, "prefill")["all_collective_kernels"][0]["payload"]["bytes"] is None


def test_launch_aliases_keep_metadata_but_missing_or_disjoint_launches_do_not():
    module = load_module()
    events = kineto_events()
    events.append({**events[2], "cat": "cuda_driver", "name": "cuLaunchKernel", "ts": 20.5, "dur": 1})
    assert module.analyze_events(events, "prefill")["all_collective_kernels"][0]["layer_id"] == 3
    events[-1]["ts"] = 200
    assert module.analyze_events(events, "prefill")["all_collective_kernels"][0]["layer_id"] is None
    events = kineto_events()
    events[3]["args"].pop("correlation")
    assert module.analyze_events(events, "prefill")["all_collective_kernels"][0]["process_group"] is None


def test_concrete_expert_communication_names_are_recognized():
    module = load_module()
    for provider in ("deep_ep", "deepep", "mori", "nixl", "all2all"):
        for operation in ("dispatch", "combine"):
            name = f"{provider}::{operation}_kernel"
            report = module.analyze_events([{"cat": "kernel", "name": name}], "mixed")
            assert report[f"{operation}_kernel_present"] is True
            assert report[f"{operation}_kernels"] == [name]


def test_log_missing_values_stay_unknown_and_ep_false_is_preserved():
    module = load_module()
    assert all(value is None for value in module._parallel_config("")["parallel_fields"].values())
    text = ("Initializing a V1 LLM engine with config: parallel_config=ParallelConfig("
            "tensor_parallel_size=2, pipeline_parallel_size=1, data_parallel_size=1, "
            "enable_expert_parallel=False), compilation_config=CompilationConfig("
            "mode=<CompilationMode.NONE: 0>, cudagraph_mode=<CUDAGraphMode.NONE: 0>)")
    result = module._parallel_config(text)
    assert result["parallel_fields"]["enable_expert_parallel"] is False
    assert result["compilation_mode"] == "NONE"
    assert result["configured_cuda_graph_mode"] == "NONE"


def test_nccl_sendrecv_needs_correlated_collective_evidence_for_all_to_all():
    events = kineto_events("ncclDevKernel_SendRecv")
    events[1]["args"]["Collective name"] = "all_to_all"
    result = load_module().analyze_events(events, "mixed")
    assert result["all_to_all_present"] is True
    assert result["all_to_all_kernels"][0]["payload"]["bytes"] == 8192


def test_missing_graph_metadata_does_not_prove_moe_is_eager():
    report = load_module().analyze_events([{"cat": "kernel", "name": "fused_moe_kernel"}], "decode")
    assert report["cuda_graph"]["moe_layer_inside_captured_graph"] is None
