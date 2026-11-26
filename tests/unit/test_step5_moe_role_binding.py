"""Shared native-position role bindings on synthetic CPU rows, never GPU evidence."""

from copy import deepcopy
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from frontier.config import ReplicaConfig, global_vars
from frontier.execution_time_predictor.moe_dataset_training import position_moe_operator_facts
from frontier.execution_time_predictor.step5_cost import step5_layer_metadata
from frontier.execution_time_predictor.step5_moe_pricing import step5_moe_role_bound
from frontier.moe_ep_workload import build_contiguous_expert_ownership, materialize_layer_ep_workload
from frontier.moe_routing_policy import SourceLaneRouting, TokenInterval, WaveRoutingSource
from frontier.types import ClusterType, MeasurementType
from tests.integration import step5_measured_compute_fixture as fixture
from tests.unit.test_step5_measured_ffn import _config
from tests.unit.test_step5_measured_ffn_replay import _MeasuredMoE
from tests.unit.test_step5_measured_training import _manager


@pytest.fixture
def role_rows(tmp_path, monkeypatch, request):
    monkeypatch.setattr(global_vars, "DECODE_CUDA_GRAPH_MODE", "none")
    monkeypatch.setattr(fixture, "range", lambda *a:
        (6144,) if a == (6143, 7167) else range(*a), raising=False)
    replica = ReplicaConfig(model_name="stepfun-ai/Step-5-Preview", device="h800",
        attn_tensor_parallel_size=8, attn_dp=2, moe_expert_parallel_size=16,
        moe_routing_distribution_type="position_cyclic")
    paths, inputs = fixture.position_compute_tables(tmp_path, replica.model_config,
        device="h800", measurement=MeasurementType.CUDA_EVENT)
    rows = pd.read_csv(paths[1])
    assert set(rows.graph_mode) == {"none"}
    declaration = request.param
    if declaration is not None:
        rows["moe_prediction_coverage"] = declaration
        for index, row in rows.iterrows():
            source = json.loads(row.routing_input)
            source["moe_prediction_coverage"] = declaration
            rows.loc[index, "routing_input"] = json.dumps(source)
    for name in ("moe_gating_linear", "moe_gating_routing_topk", "moe_input_quantize"):
        rows[f"time_stats.{name}.device_activity_median"] = .007
    rows.to_csv(paths[1], index=False)
    facts = next(group for group in position_moe_operator_facts(rows, replica)
        if group["moe_grouped_gemm"]["row_metadata"]["moe_layer_ids"] == "3-87")
    collective = fixture.position_collective_costs(tmp_path, paths[1], device="h800")
    return replica, rows, paths, facts, inputs[-1], collective


def _train_roles(manager, replica, paths, facts, order):
    manager._cluster_configs = {role: SimpleNamespace(replica_config=replica) for role in order}
    signatures = set()
    for role in order:
        models = manager._train_ffn_models_for_cluster(role, replica, _config(),
            str(paths[0]), str(paths[1]), True, signatures, operator_facts=facts)
        assert all(name in models for name in facts)
    return signatures


def _predictor(manager, replica, role, collective):
    predictor = object.__new__(_MeasuredMoE)
    predictor._model_manager, predictor._model_config = manager, replica.model_config
    predictor._replica_config, predictor._cluster_type = replica, role
    predictor._active_measurement_type = MeasurementType.CUDA_EVENT
    predictor._predictions, predictor._step5_ffn_costs = {}, {}
    predictor._moe_ep_size = replica.moe_expert_parallel_size
    predictor._step5_measured_layer_metadata = step5_layer_metadata(predictor, 3)
    predictor._cc_backend = SimpleNamespace(collective_profile_bytes=collective.read_bytes)
    return predictor


@pytest.mark.parametrize("role_rows", [None, "physical_point"], indirect=True)
@pytest.mark.parametrize("order", [
    (ClusterType.PREFILL, ClusterType.DECODE),
    (ClusterType.DECODE, ClusterType.PREFILL),
])
def test_shared_physical_point_roles_survive_both_orders_and_warm_cache(role_rows, tmp_path, monkeypatch, order):
    replica, rows, paths, facts, source_input, collective = role_rows
    cold = _manager(tmp_path / "cache", MeasurementType.CUDA_EVENT)
    signatures = _train_roles(cold, replica, paths, facts, order)
    assert len(cold._contract_model_registry("eager")) >= len(facts) * 4
    cold_hashes = {model._frontier_model_hash for model in cold._contract_model_registry("eager").values()}
    warm = _manager(tmp_path / "cache", MeasurementType.CUDA_EVENT)
    monkeypatch.setattr(warm, "_create_estimator_and_params", lambda *a, **k:
        pytest.fail("Warm role cache must not refit an estimator"))
    assert _train_roles(warm, replica, paths, facts, order) == signatures
    assert {model._frontier_model_hash for model in warm._contract_model_registry("eager").values()} == cold_hashes
    source = WaveRoutingSource("position_cyclic", tuple(SourceLaneRouting(
        frame.source_lane_id, frame.source_lane_id, -1, 0, "NONE", frame.gating_runtime_context,
        frame.physical_rows, frame.live_rows, tuple(TokenInterval(context, query)
            for context, query in zip(frame.context_lens, frame.query_lens)))
        for frame in source_input.source_frames), source_input.gathered_physical_rows)
    workload = materialize_layer_ep_workload(target_replica_id=0, global_layer_id=3,
        routing_token_count=source.gathered_physical_rows, router_topk=replica.model_config.num_experts_per_tok,
        total_expert_num=replica.model_config.num_experts, moe_expert_parallel_size=16,
        expert_to_ep=build_contiguous_expert_ownership(replica.model_config.num_experts, 16),
        policy_id="position_cyclic", routing_source=source)
    assert [(lane.physical_rows, lane.live_rows) for lane in source.source_lanes] == [(1, 1), (1, 0)]
    hashes = {}
    for manager in (cold, warm):
        for role in order:
            predictor = _predictor(manager, replica, role, collective)
            group = predictor._step5_routed_layer_group(3)
            candidates = predictor._step5_native_expert_models("eager", group)
            assert len(candidates) == 1
            assert candidates[0][1]["selected_native_metadata"]["prediction_cluster_type"] == str(role)
            context, queries, _ = predictor._step5_position_queries(workload.lane(0))
            assert {manager._native_measurement_binding(manager._measurement_identity(model))
                    ["selected_native_metadata"]["prediction_cluster_type"]
                for model in predictor._step5_physical_points} == {str(role)}
            for name, fact in facts.items():
                if not fact["spec"].ep_agnostic:
                    continue
                model, _ = predictor._step5_ffn_model(name, context=context)
                identity = manager._measurement_identity(model)
                count = model._frontier_kernel_count_model
                assert manager._native_measurement_binding(identity)["selected_native_metadata"]["prediction_cluster_type"] == str(role)
                assert model._frontier_measurement_identity == count._frontier_measurement_identity
                assert count._frontier_target_col == f"time_stats.{name}.kernel_count"
                assert set(model._frontier_exact_lookup) == set(count._frontier_exact_lookup)
                assert set(count._frontier_exact_lookup.values()) == {3.}
                expected_statistic = "source_pricing_median" if role is ClusterType.PREFILL else "median"
                assert model._frontier_target_col == f"time_stats.{name}.{expected_statistic}"
                hashes.setdefault((role, name), model._frontier_model_hash)
                assert hashes[role, name] == model._frontier_model_hash
                for live in (0, 1):
                    features = dict(num_tokens=1, live_routing_token_count=live)
                    expected = .007 if role is ClusterType.PREFILL and live == 0 else .0101
                    assert predictor._predict_step5_ffn_operator(name, features, context=context) == pytest.approx(expected)
                    assert predictor._step5_ffn_costs[name]["kernel_count"] == 3
                if name == "moe_gating_linear":
                    assert tuple(model._frontier_feature_names) == (("num_tokens", "live_routing_token_count")
                        if role is ClusterType.PREFILL else ("num_tokens",))
                    if role is ClusterType.PREFILL:
                        assert model._frontier_exact_lookup[1., 0.] == .007
                        assert model._frontier_exact_lookup[1., 1.] == .0101
            gate = "moe_gating_linear"
            with pytest.raises(ValueError, match="coverage is unavailable"):
                _predictor(manager, replica, ClusterType.MONOLITHIC, collective)._step5_ffn_model(gate, context=context)
            wrong_source = deepcopy(context)
            wrong_source["native_facts"]["shared"]["source_receipt"] = "OTHER_CPU_SOURCE"
            with pytest.raises(ValueError, match="coverage is unavailable"):
                predictor._step5_ffn_model(gate, context=wrong_source)
            wrong_layout = deepcopy(context)
            wrong_layout["source_activation_layout"]["shape"][1] -= 1
            with pytest.raises(ValueError, match="coverage is unavailable"):
                predictor._step5_ffn_model(gate, context=wrong_layout)
            with pytest.raises(ValueError, match="requires an exact measured"):
                predictor._predict_step5_ffn_operator(gate,
                    dict(num_tokens=2, live_routing_token_count=0), context=context)
    assert hashes[ClusterType.PREFILL, "moe_gating_linear"] != hashes[ClusterType.DECODE, "moe_gating_linear"]


@pytest.mark.parametrize("position,coverage,method,expected", [
    (True, None, MeasurementType.CUDA_EVENT, True),
    (True, "physical_point", MeasurementType.CUDA_EVENT, True),
    (True, None, MeasurementType.KERNEL_ONLY, False),
    (True, "physical_point", MeasurementType.KERNEL_ONLY, False),
    (False, None, MeasurementType.CUDA_EVENT, False),
    (True, "operator_curves", MeasurementType.KERNEL_ONLY, True),
])
def test_role_binding_preserves_legacy_and_kernel_only(position, coverage, method, expected):
    native = dict(model_architecture_profile="step5", routing_runtime_path="position_cyclic") if position else None
    assert step5_moe_role_bound(native, coverage, method) is expected
