from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest

from frontier.moe_ep_workload import generate_moe_routing_ratios


ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "tests/integration/v028_h800/expert_parallel/routing.py"


@pytest.fixture(autouse=True)
def script_import_path(monkeypatch):
    monkeypatch.syspath_prepend(str(MODULE_PATH.parent))


def load_module():
    spec = importlib.util.spec_from_file_location("v028_expert_routing", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_per_rank_imbalance_for_balanced_and_random_distributions():
    module = load_module()
    balanced_rank_loads = {0: 20, 1: 20, 2: 20, 3: 20}
    assert module.per_rank_imbalance(balanced_rank_loads) == 1.0

    ratios = generate_moe_routing_ratios(
        total_expert_num=8, distribution_type="random", seed=0, layer_id=0
    )
    expert_counts = {expert_id: round(ratio * 10000) for expert_id, ratio in ratios.items()}
    rank_loads = {
        rank: sum(expert_counts[expert_id] for expert_id in range(rank * 2, rank * 2 + 2))
        for rank in range(4)
    }
    expected_imbalance = max(rank_loads.values()) / (sum(rank_loads.values()) / len(rank_loads))
    assert module.per_rank_imbalance(rank_loads) == expected_imbalance
    assert expected_imbalance > 1.0


def test_frontier_balanced_and_random_distribution_comparisons():
    module = load_module()
    balanced = {expert_id: 100 for expert_id in range(8)}
    balanced_result = module.compare_distribution(
        balanced, expert_count=8, seed=0, layer_id=0, maximum_distance=0.1
    )
    assert balanced_result["closer_distribution"] == "balanced"
    assert balanced_result["status"] == "match"

    random_ratios = generate_moe_routing_ratios(
        total_expert_num=8, distribution_type="random", seed=0, layer_id=0
    )
    random_counts = {expert_id: round(ratio * 10000) for expert_id, ratio in random_ratios.items()}
    random_result = module.compare_distribution(
        random_counts, expert_count=8, seed=0, layer_id=0, maximum_distance=0.1
    )
    assert random_result["closer_distribution"] == "random"
    assert random_result["status"] == "match"


def test_analysis_reports_per_step_rank_loads_and_missing_rank_as_unknown(tmp_path):
    module = load_module()
    records_dir = tmp_path / "routing"
    records_dir.mkdir()
    common = {
        "kind": "route", "observed_call_ordinal": 0,
        "time_ns": 15,
        "layer_name": "model.layers.0.mlp.experts",
        "layer_id": 0,
        "ep_size": 2,
        "input_tokens": 1,
        "topk_ids": [[0, 1, 2, 3]],
    }
    rows = [
        common | {"global_rank": 0, "ep_rank": 0, "local_expert_ids": [0, 1]},
        common | {"global_rank": 1, "ep_rank": 1, "local_expert_ids": [2, 3]},
    ]
    layer_rows = [
        {key: value for key, value in row.items() if key in {
            "global_rank", "layer_name", "layer_id", "ep_size", "ep_rank", "local_expert_ids"
        }} | {"kind": "layer", "time_ns": 10}
        for row in rows
    ]
    (records_dir / "routing_rank-0_pid-10.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in [layer_rows[0], rows[0]]), encoding="utf-8"
    )
    (records_dir / "routing_rank-1_pid-11.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in [layer_rows[1], rows[1]]), encoding="utf-8"
    )
    phases = {"schema_version": 1, "phases": {"prefill": {"start_ns": 10, "end_ns": 20}}}
    model = {"num_hidden_layers": 1, "num_experts": 4, "num_experts_per_tok": 4}
    experiment = {"routing_comparison": {"seed": 0, "max_total_variation_distance": 0.1}}
    phase_path = tmp_path / "phase_manifest.json"
    model_path = tmp_path / "model.json"
    experiment_path = tmp_path / "experiment.json"
    phase_path.write_text(json.dumps(phases), encoding="utf-8")
    model_path.write_text(json.dumps(model), encoding="utf-8")
    experiment_path.write_text(json.dumps(experiment), encoding="utf-8")

    report = module.analyze_routing(records_dir, phase_path, model_path, experiment_path)
    step = report["phases"]["prefill"]["steps"][0]
    assert step["per_ep_rank_loads"] == {"0": 2, "1": 2}
    assert step["per_rank_imbalance_max_over_mean"] == 1.0
    assert step["frontier_distribution_comparison"]["closer_distribution"] == "balanced"
    assert step["per_rank_imbalance_status"] == "known"
    assert step["route_matrices_equal_across_ep_ranks"] is True
    assert step["expert_counts_status"].startswith("known:")
    assert report["expert_placement"]["layers"][0]["local_expert_ids_by_ep_rank"] == {
        "0": [0, 1], "1": [2, 3]
    }


def test_zero_token_routes_report_unknown_distribution_without_typeerror(tmp_path):
    module = load_module()
    records_dir = tmp_path / "routing"
    records_dir.mkdir()
    common = {
        "kind": "route", "observed_call_ordinal": 0, "time_ns": 15,
        "layer_name": "model.layers.0.mlp.experts", "layer_id": 0,
        "ep_size": 2, "input_tokens": 0, "topk_ids": [],
    }
    rows = [
        common | {"global_rank": 0, "ep_rank": 0, "local_expert_ids": [0, 1]},
        common | {"global_rank": 1, "ep_rank": 1, "local_expert_ids": [2, 3]},
    ]
    for rank, row in enumerate(rows):
        (records_dir / f"routing_rank-{rank}_pid-{rank + 10}.jsonl").write_text(
            json.dumps(row) + "\n", encoding="utf-8"
        )
    phase_path = tmp_path / "phase_manifest.json"
    phase_path.write_text(
        json.dumps({"schema_version": 1, "phases": {
            "prefill": {"start_ns": 10, "end_ns": 20},
        }}),
        encoding="utf-8",
    )
    (tmp_path / "run.json").write_text(
        json.dumps({"status": "succeeded"}), encoding="utf-8"
    )
    model_path = tmp_path / "model.json"
    model_path.write_text(
        json.dumps({"num_hidden_layers": 1, "num_experts": 4, "num_experts_per_tok": 2}),
        encoding="utf-8",
    )
    experiment_path = tmp_path / "experiment.json"
    experiment_path.write_text(
        json.dumps({"routing_comparison": {
            "seed": 0, "max_total_variation_distance": 0.1,
        }}),
        encoding="utf-8",
    )

    report = module.analyze_routing(
        records_dir, phase_path, model_path, experiment_path,
        expected_worker_ranks=2,
    )
    comparison = report["phases"]["prefill"]["steps"][0][
        "frontier_distribution_comparison"
    ]
    assert comparison["mean_total_variation_distance"] == {
        "balanced": None, "random": None,
    }
    assert comparison["closer_distribution"] is None
    assert comparison["status"] == "unknown"


def test_unaligned_route_records_are_not_counted_as_native_steps(tmp_path):
    module = load_module()
    records_dir = tmp_path / "routing"
    records_dir.mkdir()
    rows = [
        {
            "kind": "route", "observed_call_ordinal": 0, "time_ns": 15, "layer_id": 0,
            "layer_name": "model.layers.0.mlp.experts", "ep_size": 2,
            "ep_rank": 0, "global_rank": 0, "local_expert_ids": [0, 1],
            "input_tokens": 1, "topk_ids": [[0, 2]],
        },
        {
            "kind": "route", "observed_call_ordinal": 0, "time_ns": 16, "layer_id": 0,
            "layer_name": "model.layers.0.mlp.experts", "ep_size": 2,
            "ep_rank": 1, "global_rank": None, "local_expert_ids": [2, 3],
            "input_tokens": 1, "topk_ids": [[0, 2]],
        },
    ]
    (records_dir / "routing_rank-unknown_pid-10.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    phase_path = tmp_path / "phase_manifest.json"
    model_path = tmp_path / "model.json"
    experiment_path = tmp_path / "experiment.json"
    phase_path.write_text(json.dumps({"phases": {"decode": {"start_ns": 10, "end_ns": 20}}}), encoding="utf-8")
    model_path.write_text(json.dumps({"num_hidden_layers": 1, "num_experts": 4, "num_experts_per_tok": 2}), encoding="utf-8")
    experiment_path.write_text(json.dumps({"routing_comparison": {"seed": 0, "max_total_variation_distance": 0.1}}), encoding="utf-8")

    report = module.analyze_routing(records_dir, phase_path, model_path, experiment_path)
    phase = report["phases"]["decode"]
    assert phase["unaligned_route_call_count"] == 1
    assert phase["step_count"] == 1
    assert phase["steps"][0]["per_rank_imbalance_status"].startswith("unknown:")


def test_phase_boundary_keeps_absolute_call_pairing_and_incomplete_group(tmp_path):
    module = load_module()
    records = tmp_path / "routing"
    records.mkdir()
    rows = []
    for ordinal, ids in ((40, [[1, 3]]), (41, [[0, 2]]), (42, [[1, 3]])):
        for rank in range(2):
            rows.append({"kind": "route", "observed_call_ordinal": ordinal,
                         "time_ns": (19 + rank * 2) if ordinal == 40 else ordinal,
                         "global_rank": rank, "ep_rank": rank, "ep_size": 2,
                         "layer_id": 0, "local_expert_ids": [rank * 2, rank * 2 + 1],
                         "input_tokens": 1, "topk_ids": ids})
    (records / "routing_rank-0_pid-1.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    phase = tmp_path / "phase.json"
    model = tmp_path / "model.json"
    config = tmp_path / "config.json"
    phase.write_text(json.dumps({"phases": {"decode": {"start_ns": 20, "end_ns": 50}}}))
    model.write_text(json.dumps({"num_experts": 4, "num_experts_per_tok": 2, "num_hidden_layers": 1}))
    config.write_text(json.dumps({"routing_comparison": {"seed": 0, "max_total_variation_distance": 0.1}}))
    report = module.analyze_routing(records, phase, model, config)["phases"]["decode"]
    assert report["status"] == "incomplete"
    first, second, third = report["steps"]
    assert [step["observed_call_ordinal"] for step in report["steps"]] == [40, 41, 42]
    assert first["expert_counts"] is None
    assert second["expert_counts"] == {"0": 1, "2": 1}
    assert third["expert_counts"] == {"1": 1, "3": 1}
    assert second["route_matrices_equal_across_ep_ranks"] is True
    assert "not an engine step ID" in report["step_alignment_basis"]
    # A completely missing model layer must not yield a complete observation.
    model.write_text(json.dumps({"num_experts": 4, "num_experts_per_tok": 2, "num_hidden_layers": 2}))
    incomplete = module.analyze_routing(records, phase, model, config)["phases"]["decode"]
    assert all(step["expert_counts"] is None and step["missing_layer_ids"] == [1] for step in incomplete["steps"])


def test_missing_ordinal_is_unknown_instead_of_reindexed():
    module = load_module()
    steps, unknown = module._step_rows([
        {"global_rank": 0, "layer_id": 0, "time_ns": 15},
        {"global_rank": 1, "layer_id": 0, "time_ns": 15, "observed_call_ordinal": 9},
    ])
    assert unknown == 1 and len(steps) == 1
    assert steps[0]["observed_call_ordinal"] == 9
    assert len(steps[0]["layers"][0]) == 1


def test_observer_records_ordinals_before_any_phase_selection(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace
    module = load_module()
    class IDs:
        def detach(self):
            return self
        def cpu(self):
            return self
        def tolist(self):
            return [[0, 2]]
    class Router:
        def select_experts(self, hidden_states):
            return None, IDs()
    class Runner:
        routed_experts = SimpleNamespace(layer_name="model.layers.0.mlp.experts", expert_map_manager=SimpleNamespace(
            ep_rank=0, ep_size=2, get_local_expert_ids=lambda: [0, 1]))
        def forward(self):
            return Router().select_experts(SimpleNamespace(shape=(1, 4)))
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.fused_moe.router.fused_moe_router", SimpleNamespace(FusedMoERouter=Router))
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.fused_moe.runner.moe_runner", SimpleNamespace(MoERunner=Runner))
    monkeypatch.setattr(module, "_global_rank", lambda: 0)
    module.install_vllm_observer(tmp_path)
    runner = Runner()
    runner.forward()
    runner.forward()
    records, errors = module.load_records(tmp_path)
    assert errors == []
    routes = [record for record in records if record["kind"] == "route"]
    assert [record["observed_call_ordinal"] for record in routes] == [0, 1]
    assert all(record["global_rank"] == 0 and record["layer_id"] == 0 for record in routes)


def test_sitecustomize_does_not_import_torch_or_vllm(tmp_path):
    import os
    import subprocess
    import sys
    code = """
import sys, routing
assert 'torch' not in sys.modules and 'vllm' not in sys.modules
assert any(isinstance(finder, routing._ObserverFinder) for finder in sys.meta_path)
"""
    result = subprocess.run([sys.executable, "-c", code], env=dict(
        os.environ, PYTHONPATH=str(MODULE_PATH.parent), FRONTIER_EXPERT_ROUTING_OUTPUT=str(tmp_path),
        PYTHONDONTWRITEBYTECODE="1"), capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert not list(tmp_path.iterdir())


def test_lazy_hook_runs_only_after_target_import(monkeypatch, tmp_path):
    import importlib
    import sys
    module = load_module()
    name = "t16_fake_runner"
    (tmp_path / (name + ".py")).write_text("ready = True\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(module, "_RUNNER_MODULE", name)
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    calls = []
    monkeypatch.setattr(module, "install_vllm_observer", lambda output: calls.append(sys.modules[name].ready))
    module.install_lazy_observer(tmp_path)
    assert calls == []
    try:
        importlib.import_module(name)
        assert calls == [True]
    finally:
        sys.modules.pop(name, None)


def test_lazy_install_failure_is_recorded_and_propagated(monkeypatch, tmp_path):
    from types import SimpleNamespace
    module = load_module()
    def fail(output):
        raise RuntimeError("hook installation failed")
    monkeypatch.setattr(module, "install_vllm_observer", fail)
    loader = module._ObserverLoader(SimpleNamespace(exec_module=lambda mod: None), tmp_path)
    with pytest.raises(RuntimeError, match="hook installation failed"):
        loader.exec_module(SimpleNamespace())
    _, errors = module.load_records(tmp_path)
    assert "hook installation failed" in errors[0]["error"]


def test_duplicate_call_identity_is_incomplete():
    module = load_module()
    row = {"kind": "route", "global_rank": 0, "layer_id": 0, "observed_call_ordinal": 0}
    errors = module.route_alignment_errors([row, row], 1, 1)
    assert len(errors) == 1 and "Duplicate" in errors[0]


def test_run_state_requires_a_present_successful_state(tmp_path):
    module = load_module()
    state, errors = module.read_run_state(tmp_path / "missing-run.json")
    assert state is None
    assert errors == ["run state is missing: missing-run.json"]


def test_run_state_propagates_top_level_errors_and_unclean_shutdown(tmp_path):
    module = load_module()
    run_path = tmp_path / "run.json"
    run_path.write_text(json.dumps({
        "status": "succeeded",
        "errors": ["phase archive failed"],
        "shutdown": {"shutdown_clean": False},
    }), encoding="utf-8")

    state, errors = module.read_run_state(run_path)

    assert state["status"] == "succeeded"
    assert "run errors: phase archive failed" in errors
    assert "run shutdown was not clean: {'shutdown_clean': False}" in errors


def test_legacy_manifest_without_optional_top_level_fields_remains_compatible():
    module = load_module()
    manifest = {"phases": {phase: {} for phase in ("prefill", "mixed", "decode")}}

    phases, errors = module._manifest_errors(manifest)

    assert set(phases) == {"prefill", "mixed", "decode"}
    assert errors == []


def test_manifest_propagates_present_top_level_status_and_errors():
    module = load_module()
    manifest = {
        "run_status": "failed",
        "errors": ["mixed request failed"],
        "phases": {phase: {} for phase in ("prefill", "mixed", "decode")},
    }

    _, errors = module._manifest_errors(manifest)

    assert "phase manifest run status is 'failed'" in errors
    assert "phase manifest error: mixed request failed" in errors


def test_manifest_rejects_invalid_present_top_level_errors():
    module = load_module()
    manifest = {
        "run_status": "succeeded",
        "errors": "archive failed",
        "phases": {phase: {} for phase in ("prefill", "mixed", "decode")},
    }

    _, errors = module._manifest_errors(manifest)

    assert "phase manifest errors must be a list: 'archive failed'" in errors


def _write_routing_inputs(tmp_path, *, phase_entries=None, run_state=None, observer_error=None):
    module = load_module()
    records_dir = tmp_path / "routing"
    records_dir.mkdir()
    if observer_error is not None:
        (records_dir / "routing_rank-0_pid-1.jsonl").write_text(
            json.dumps({"kind": "observer_error", "error": observer_error}) + "\n",
            encoding="utf-8",
        )
    phase_path = tmp_path / "phase_manifest.json"
    phase_path.write_text(
        json.dumps({"schema_version": 1, "phases": phase_entries or {
            "prefill": {"start_ns": 0, "end_ns": 1},
            "mixed": {"start_ns": 2, "end_ns": 3},
            "decode": {"start_ns": 4, "end_ns": 5},
        }}),
        encoding="utf-8",
    )
    if run_state is not None:
        (tmp_path / "run.json").write_text(json.dumps(run_state), encoding="utf-8")
    model_path = tmp_path / "model.json"
    model_path.write_text(
        json.dumps({"num_hidden_layers": 1, "num_experts": 4, "num_experts_per_tok": 2}),
        encoding="utf-8",
    )
    experiment_path = tmp_path / "experiment.json"
    experiment_path.write_text(
        json.dumps({"routing_comparison": {"seed": 0, "max_total_variation_distance": 0.1}}),
        encoding="utf-8",
    )
    return module, records_dir, phase_path, model_path, experiment_path


def test_routing_report_is_incomplete_when_required_phases_or_manifest_errors_exist(tmp_path):
    module, records_dir, phase_path, model_path, experiment_path = _write_routing_inputs(
        tmp_path,
        phase_entries={
            "prefill": {"start_ns": 0, "end_ns": 1},
            "decode": {"start_ns": 4, "end_ns": 5, "errors": ["profiler stop failed"]},
        },
        run_state={"status": "succeeded"},
    )
    report = module.analyze_routing(records_dir, phase_path, model_path, experiment_path)
    assert report["status"] == "incomplete"
    assert any("missing routing phases" in error for error in report["errors"])
    assert "decode phase manifest error: profiler stop failed" in report["errors"]
    assert report["phases"]["decode"]["status"] == "incomplete"


def test_routing_report_propagates_run_and_observer_failures(tmp_path):
    module, records_dir, phase_path, model_path, experiment_path = _write_routing_inputs(
        tmp_path,
        run_state={
            "status": "failed",
            "error": "decode request failed",
            "cleanup_errors": ["server shutdown failed"],
            "observer_status": "incomplete",
        },
        observer_error="hook failed",
    )
    report = module.analyze_routing(records_dir, phase_path, model_path, experiment_path)
    assert report["status"] == "incomplete"
    assert any("run status is 'failed'" in error for error in report["errors"])
    assert any("run error: decode request failed" in error for error in report["errors"])
    assert any("run cleanup_errors: server shutdown failed" in error for error in report["errors"])
    assert any("observer status is 'incomplete'" in error for error in report["errors"])
    assert any("observer error: hook failed" in error for error in report["errors"])


def test_expected_worker_ranks_require_each_phase_rank(tmp_path):
    module, records_dir, phase_path, model_path, experiment_path = _write_routing_inputs(
        tmp_path, run_state={"status": "succeeded"}
    )

    report = module.analyze_routing(
        records_dir,
        phase_path,
        model_path,
        experiment_path,
        expected_worker_ranks=2,
    )

    assert report["expected_worker_ranks"] == 2
    for phase in ("prefill", "mixed", "decode"):
        assert report["phases"][phase]["required_global_ranks"] == [0, 1]
        assert report["phases"][phase]["global_rank_coverage_status"] == "incomplete"
    assert any("expected [0, 1]" in error for error in report["errors"])


def test_cli_forwards_expected_worker_ranks_to_analysis(tmp_path, monkeypatch):
    module, records_dir, phase_path, model_path, experiment_path = _write_routing_inputs(
        tmp_path, run_state={"status": "succeeded"}
    )
    output_path = tmp_path / "routing-report.json"
    monkeypatch.setattr(sys, "argv", [
        "routing.py", "analyze",
        "--records", str(records_dir),
        "--phase-manifest", str(phase_path),
        "--model-config", str(model_path),
        "--experiment-config", str(experiment_path),
        "--expected-worker-ranks", "2",
        "--output", str(output_path),
    ])

    assert module.main() == 0
    report = json.loads(output_path.read_text(encoding="utf-8"))
    assert report["expected_worker_ranks"] == 2
    assert report["phases"]["decode"]["required_global_ranks"] == [0, 1]
