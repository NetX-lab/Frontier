from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from frontier.moe_ep_workload import generate_moe_routing_ratios


ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "tests/integration/v028_h800/expert_parallel/routing.py"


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
        "kind": "route",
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
    model = {"num_experts": 4, "num_experts_per_tok": 4}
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


def test_unaligned_route_records_are_not_counted_as_native_steps(tmp_path):
    module = load_module()
    records_dir = tmp_path / "routing"
    records_dir.mkdir()
    rows = [
        {
            "kind": "route", "time_ns": 15, "layer_id": 0,
            "layer_name": "model.layers.0.mlp.experts", "ep_size": 2,
            "ep_rank": 0, "global_rank": 0, "local_expert_ids": [0, 1],
            "input_tokens": 1, "topk_ids": [[0, 2]],
        },
        {
            "kind": "route", "time_ns": 16, "layer_id": 0,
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
    model_path.write_text(json.dumps({"num_experts": 4, "num_experts_per_tok": 2}), encoding="utf-8")
    experiment_path.write_text(json.dumps({"routing_comparison": {"seed": 0, "max_total_variation_distance": 0.1}}), encoding="utf-8")

    report = module.analyze_routing(records_dir, phase_path, model_path, experiment_path)
    phase = report["phases"]["decode"]
    assert phase["unaligned_route_call_count"] == 1
    assert phase["step_count"] == 1
    assert phase["steps"][0]["per_rank_imbalance_status"].startswith("unknown:")
