"""Declared operator-curve production and identity; CPU rows are not GPU evidence."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from frontier.config import ReplicaConfig, global_vars
from frontier.execution_time_predictor.moe_dataset_training import (
    MoeDatasetTraining, position_moe_operator_facts, select_moe_operator_features,
)
from frontier.moe_load_imbalance import moe_operator_curve_features
from frontier.moe_routing_runtime import filter_moe_operator_rows
from frontier.profiling.common.model_config import ModelConfig
from frontier.profiling.moe.inputs import (
    SCHEMA_VERSION, MoERoutingProfileInput, MoERoutingProfileCell, MoESourceFrame,
    read_routing_profile_inputs, routing_profile_cell,
)
from frontier.profiling.moe import main as moe_main
from frontier.types import ClusterType, MeasurementType
from tests.integration import step5_measured_compute_fixture as fixture
from tests.unit.test_step5_measured_ffn import _config
from tests.unit.test_step5_measured_training import _manager


def _input(dp, declaration=None):
    return MoERoutingProfileInput("source-input", tuple(
        MoESourceFrame(lane, (1,), (6144 + lane,), 8, "standalone_legacy")
        for lane in range(dp)), 8 * dp, declaration)


@pytest.mark.parametrize("declaration", [None, "physical_point", "operator_curves"])
def test_input_cell_and_file_round_trip_preserve_declared_or_absent_coverage(tmp_path, declaration):
    source = _input(2, declaration)
    cell = MoERoutingProfileCell(source, "dp_gathered", 0, 1)
    wire = cell.to_json()
    assert ("moe_prediction_coverage" in wire["routing_input"]) == (declaration is not None)
    assert routing_profile_cell(json.loads(json.dumps(wire))) == cell
    path = tmp_path / "inputs.json"
    path.write_text(json.dumps(dict(schema_version=SCHEMA_VERSION,
        routing_runtime_path="position_cyclic", inputs=[source.to_json()])))
    assert read_routing_profile_inputs(path) == (source,)


@pytest.mark.parametrize("declaration", ["exact_vector", "", True, {}])
def test_unknown_coverage_fails_before_production(declaration):
    with pytest.raises(ValueError, match="Unknown moe_prediction_coverage"):
        _input(2, declaration)


@pytest.mark.parametrize("dp,ep", [(2, 16), (4, 32)])
def test_actual_position_dry_run_uses_selected_geometry_and_coverage(tmp_path, monkeypatch, capsys, dp, ep):
    path = tmp_path / "inputs.json"
    source = _input(dp, "operator_curves")
    path.write_text(json.dumps(dict(schema_version=SCHEMA_VERSION,
        routing_runtime_path="position_cyclic", inputs=[source.to_json()])))
    monkeypatch.setattr("sys.argv", ["moe.main", "--dry_run", "--device", "h200",
        "--models", "stepfun-ai/Step-5-Preview",
        "--num_tensor_parallel_workers", "1", "--expert_parallel_sizes", str(ep),
        "--routing_runtime_path", "position_cyclic", "--routing_input_file", str(path)])
    moe_main.main()
    output = capsys.readouterr().out
    model = json.loads(output[output.index("{\n"):])["models"]["stepfun-ai/Step-5-Preview"]
    assert model["routing_inputs"] == [json.loads(json.dumps(source.to_json()))]
    assert model["profiled_steps"] == 2 * (dp + ep)
    cells = moe_main._position_profile_cases((source,), ep)
    assert len(cells) == dp + ep
    assert {c["routing_cell"]["ep_id"] for c in cells if c["routing_cell"]["ep_id"] is not None} == set(range(ep))
    for case in cells:
        cell = routing_profile_cell(case["routing_cell"])
        if cell.ep_id is not None:
            assert cell.source_lane_id == cell.ep_id // 8


def test_mixed_or_mismatched_topologies_are_rejected(tmp_path):
    path = tmp_path / "inputs.json"
    path.write_text(json.dumps(dict(schema_version=SCHEMA_VERSION,
        routing_runtime_path="position_cyclic", inputs=[_input(2, "operator_curves").to_json()])))
    args = SimpleNamespace(routing_runtime_path="position_cyclic", num_tensor_parallel_workers=[1],
                           expert_parallel_sizes=[32], routing_input_file=path)
    model = ModelConfig.from_model_name("stepfun-ai/Step-5-Preview")
    with pytest.raises(ValueError, match="4 explicit DP"):
        moe_main._routing_inputs_for_model(args, model)
    args.expert_parallel_sizes = [16, 32]
    with pytest.raises(ValueError, match="one TP8"):
        moe_main._routing_inputs_for_model(args, model)


@pytest.fixture
def curve_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(global_vars, "CUDAGRAPH_CAPTURE_SIZES", list(fixture.CAPTURE_SIZES))
    monkeypatch.setattr(global_vars, "DECODE_CUDA_GRAPH_MODE", "full_and_piecewise")
    monkeypatch.setattr(fixture, "range", lambda *a: (6144,) if a == (6143, 7167) else range(*a), raising=False)
    replica = ReplicaConfig(model_name="stepfun-ai/Step-5-Preview", device="h800",
        attn_tensor_parallel_size=8, attn_dp=2, moe_expert_parallel_size=16,
        moe_routing_distribution_type="position_cyclic")
    (tmp_path / "tables").mkdir()
    paths, _ = fixture.position_compute_tables(tmp_path / "tables", replica.model_config,
        device="h800", measurement=MeasurementType.KERNEL_ONLY)
    legacy = pd.read_csv(paths[1])
    rows = legacy.copy()
    rows["moe_prediction_coverage"] = "operator_curves"
    for index, row in rows.iterrows():
        source = json.loads(row.routing_input)
        source["moe_prediction_coverage"] = "operator_curves"
        rows.loc[index, "routing_input"] = json.dumps(source)
        rows.loc[index, "gathered_physical_rows"] = source["gathered_physical_rows"]
        if row.moe_frame_scope == "dp_gathered":
            for name, value in moe_operator_curve_features(physical_rows=int(row.num_tokens),
                    expert_token_counts=json.loads(row.expert_token_counts), hidden_dim=int(row.hidden_dim),
                    expert_hidden_dim=int(row.expert_hidden_dim), router_topk=int(row.router_topk)).items():
                rows.loc[index, name] = value
    rows.to_csv(paths[1], index=False)
    return replica, legacy, rows, paths


def test_facts_partition_both_scopes_by_width_and_preserve_legacy_identity(curve_rows):
    replica, legacy, rows, _ = curve_rows
    old = position_moe_operator_facts(legacy, replica)
    assert all(set(fact["row_metadata"]) == {"moe_layer_ids", "native_binding"}
               for group in old for fact in group.values())
    partitions = position_moe_operator_facts(rows, replica)
    assert len(partitions) > len(old)
    found = set()
    for group in partitions:
        width = group["moe_grouped_gemm"]["row_metadata"]["gathered_physical_rows"]
        found.add(width)
        for facts in group.values():
            assert facts["row_metadata"]["gathered_physical_rows"] == width
            assert facts["row_metadata"]["moe_prediction_coverage"] == "operator_curves"
            selected = filter_moe_operator_rows(rows, operator_facts=facts,
                requested_runtime_path="position_cyclic", source_name="cpu_fixture")
            _, features = select_moe_operator_features(facts["model_name"], selected, operator_facts=facts)
            assert features[0] == "num_tokens"
    assert found == set(rows.gathered_physical_rows)


@pytest.mark.parametrize("damage", ["partial", "unknown", "source", "width"])
def test_invalid_declaration_cannot_hide_in_unselected_rows(curve_rows, damage):
    replica, _, rows, _ = curve_rows
    broken = rows.copy()
    index = broken.index[-1]
    if damage == "partial":
        broken.loc[index, "moe_prediction_coverage"] = None
    elif damage == "unknown":
        broken.loc[index, "moe_prediction_coverage"] = "exact_vector"
    elif damage == "source":
        source = json.loads(broken.loc[index, "routing_input"])
        source.pop("moe_prediction_coverage")
        broken.loc[index, "routing_input"] = json.dumps(source)
    else:
        broken.loc[index, "gathered_physical_rows"] += 1
    with pytest.raises(ValueError):
        position_moe_operator_facts(broken, replica)


def test_curve_features_must_come_from_actual_counts_and_native_receipt(curve_rows):
    replica, _, rows, _ = curve_rows
    facts = position_moe_operator_facts(rows, replica)[0]["moe_grouped_gemm"]
    selected = filter_moe_operator_rows(rows, operator_facts=facts,
        requested_runtime_path="position_cyclic", source_name="cpu_fixture")
    for column in ("load_entropy", "num_tokens_post_padded"):
        broken = selected.copy()
        broken.loc[broken.index[0], column] += 1
        with pytest.raises(ValueError, match="features differ"):
            select_moe_operator_features("moe_grouped_gemm", broken, operator_facts=facts)


def test_shared_registration_keeps_complete_distinct_width_identities(curve_rows, tmp_path):
    replica, _, rows, paths = curve_rows
    facts = position_moe_operator_facts(rows, replica)
    selected = [f for f in facts if f["moe_grouped_gemm"]["row_metadata"]["moe_layer_ids"] == "3-87"][:2]
    assert len(selected) == 2
    manager = _manager(tmp_path / "cache")
    manager._cluster_configs = {ClusterType.DECODE: SimpleNamespace(replica_config=replica)}
    signatures = set()
    fitted = []
    retained = []
    for group in selected:
        models = manager._train_ffn_models_for_cluster(ClusterType.DECODE, replica, _config(),
            str(paths[0]), str(paths[1]), True, signatures, operator_facts=group)
        for name in ("moe_gating_linear", "moe_grouped_gemm"):
            model = models[name]
            binding = manager._native_measurement_binding(manager._measurement_identity(model))
            assert binding["selected_native_metadata"]["gathered_physical_rows"] == group[name]["row_metadata"]["gathered_physical_rows"]
            assert manager._get_family_model("kernel_only", name,
                precision_key=group[name]["precision"].name,
                requested_identity=model._frontier_layer_cache_identity, native_binding=binding) is model
            fitted.append(model._frontier_model_hash)
            retained.append((name, group[name]["precision"].name, binding, model))
    assert len(set(fitted)) == 4
    for name, precision, binding, model in retained:
        assert manager._get_family_model("kernel_only", name, precision_key=precision,
            requested_identity=model._frontier_layer_cache_identity, native_binding=binding) is model
    from frontier.execution_time_predictor.moe_routing_workload import MoeRoutingWorkload
    with pytest.raises(ValueError, match="cannot provide exact physical-point coverage"):
        MoeRoutingWorkload._step5_model_points(SimpleNamespace(_model_manager=manager), retained[-1][-1])


@pytest.mark.parametrize("kind", ["independent", "standalone"])
def test_new_curves_reject_unsupported_training_lifecycle_before_fit(curve_rows, kind):
    _, _, _, paths = curve_rows
    if kind == "independent":
        trainer = SimpleNamespace(_moe_input_file=str(paths[1]))
        call = lambda: MoeDatasetTraining._train_moe_models(trainer)
    else:
        from frontier.training.moe_trainer import MoETrainer
        trainer = SimpleNamespace(dataset_path=str(paths[1]))
        call = lambda: MoETrainer._load_dataset(trainer)
    with pytest.raises(ValueError, match="shared ExecutionTimePredictionModelManager"):
        call()
