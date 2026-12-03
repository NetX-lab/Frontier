"""CPU support-domain checks; constructed counts do not represent GPU measurements."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from frontier.execution_time_predictor.moe_operator_curves import (
    MoECountDomain, MoEOperatorCurveSupport, validate_moe_curve_counts,
)
from frontier.moe_load_imbalance import moe_operator_curve_features
from tests.helpers.provenance_fixtures import stage_existing_test_files


def test_joint_ordered_support_rejects_rectangle_and_feature_alias():
    support = MoECountDomain(((0, 4, 7), (4, 0, 7)))
    assert support.contains((2, 2, 7))
    assert not support.contains((3, 3, 7))
    assert not support.contains((2, 2, 8))
    ordered = MoECountDomain(((4, 0), (2, 0)))
    assert ordered.contains((2, 0))
    assert not ordered.contains((0, 2))


def test_constant_and_dependent_coordinates_need_no_full_dimensional_hull():
    support = MoECountDomain(((0, 0, 3), (4, 8, 3)))
    assert support.contains((2, 4, 3))
    assert not support.contains((2, 5, 3))
    point = MoECountDomain(((1, 2), (1, 2)))
    assert point.contains((1, 2))
    assert not point.contains((2, 2))


@pytest.mark.parametrize('point', [(1,), (-1, 1), (True, 1), (1.0, 1)])
def test_counts_are_complete_nonnegative_integer_coordinates(point):
    with pytest.raises(ValueError, match='complete ordered'):
        MoECountDomain(((0, 2), (2, 0))).contains(point)


@pytest.mark.parametrize('success,weights', [
    (False, [0.5, 0.5]), (True, [1., 0.]), (True, [-0.1, 1.1]),
    (True, [float('nan'), 0.5]), (True, [0.5]), (True, [0.4, 0.4]),
])
def test_solver_status_weights_and_full_residual_are_checked(monkeypatch, success, weights):
    monkeypatch.setattr('scipy.optimize.linprog', lambda *a, **k: SimpleNamespace(
        success=success, x=np.array(weights)))
    assert not MoECountDomain(((0, 2), (2, 0))).contains((1, 1))


def _features(counts):
    return moe_operator_curve_features(physical_rows=8, expert_token_counts=counts,
        hidden_dim=16, expert_hidden_dim=32, router_topk=1)


def _support(points=((0, 4), (4, 0)), *, all_dummy_empty=False, source_local=False):
    rows = [{**_features(point), 'expert_token_counts': json.dumps(point),
        'routing_input': json.dumps({'source_frames': [{'query_lens': []
            if not any(point) and all_dummy_empty else [1]}]}),
        'live_routing_token_count': int(any(point)),
        'time_stats.moe_grouped_gemm.median': 1.,
        'time_stats.moe_grouped_gemm.kernel_count': 3 if any(point) else 1}
        for point in points]
    frame = pd.DataFrame(rows)
    names = ('num_tokens', 'live_routing_token_count') if source_local else tuple(_features(points[0]))
    model = SimpleNamespace(_frontier_model_hash='CPU_MODEL',
        _frontier_measurement_identity='CPU_IDENTITY', _frontier_feature_names=names,
        _frontier_exact_lookup={tuple(row[name] for name in names): 1. for row in rows})
    facts = {'spec': SimpleNamespace(ep_agnostic=source_local, profiling_name=lambda: 'moe_grouped_gemm'),
        'row_metadata': {'gathered_physical_rows': 8}}
    return MoEOperatorCurveSupport(model, frame, facts), model, frame, facts


def test_unseen_inside_count_domain_can_leave_nonlinear_statistics_bounds(monkeypatch):
    support, model, _, _ = _support()
    query = _features((2, 2))
    assert query['load_entropy'] > _features((0, 4))['load_entropy']
    calls = []
    contains = support._domain.contains
    monkeypatch.setattr(support._domain, 'contains', lambda q: (calls.append(q), contains(q))[1])
    for _ in range(2):
        bounds = support.validate(model, query, gathered_width=8, ordered_counts=(2, 2), all_dummy=False)
        assert 'load_entropy' not in bounds
        assert bounds['num_tokens'] == (8, 8)
    assert calls == [(2, 2)]
    with pytest.raises(ValueError, match='model/physical partition'):
        support.validate(model, query, gathered_width=16, ordered_counts=(2, 2), all_dummy=False)
    model._frontier_measurement_identity = 'OTHER_SOURCE'
    with pytest.raises(ValueError, match='model/physical partition'):
        support.validate(model, query, gathered_width=8, ordered_counts=(2, 2), all_dummy=False)


def test_feature_exact_hit_cannot_borrow_an_ordered_count_domain():
    support, model, _, _ = _support(((2, 0), (4, 0)))
    assert tuple(_features((0, 2)).values()) in model._frontier_exact_lookup
    with pytest.raises(ValueError, match='outside the measured ordered-count domain'):
        support.validate(model, _features((0, 2)), gathered_width=8,
            ordered_counts=(0, 2), all_dummy=False)


def test_empty_local_and_all_dummy_need_their_own_measured_launch_kind():
    support, model, _, _ = _support(((0, 0), (4, 0)))
    support.validate(model, _features((0, 0)), gathered_width=8, ordered_counts=(0, 0), all_dummy=False)
    with pytest.raises(ValueError, match='exact measured launch kind'):
        support.validate(model, _features((0, 0)), gathered_width=8,
            ordered_counts=(0, 0), all_dummy=True)
    with pytest.raises(ValueError, match='cannot have active'):
        support.validate(model, _features((4, 0)), gathered_width=8,
            ordered_counts=(4, 0), all_dummy=True)


def test_source_local_requires_exact_physical_live_pair():
    support, model, _, _ = _support(source_local=True)
    support.validate(model, {'num_tokens': 8, 'live_routing_token_count': 1}, gathered_width=8)
    with pytest.raises(ValueError, match='exact physical/live'):
        support.validate(model, {'num_tokens': 8, 'live_routing_token_count': 2}, gathered_width=8)


def test_active_count_admission_keeps_empty_measurements_separate():
    _, _, frame, facts = _support(((0, 0), (4, 0), (0, 4)))
    validate_moe_curve_counts(frame, facts)
    frame.loc[2, 'time_stats.moe_grouped_gemm.kernel_count'] = 4
    with pytest.raises(ValueError, match='nonconstant'):
        validate_moe_curve_counts(frame, facts)
    frame = frame.astype({'time_stats.moe_grouped_gemm.kernel_count': float})
    frame.loc[2, 'time_stats.moe_grouped_gemm.kernel_count'] = 3.5
    with pytest.raises(ValueError, match='positive integral'):
        validate_moe_curve_counts(frame, facts)


def test_shared_fit_and_cached_queries_retain_active_empty_counts_and_role(
        curve_rows, tmp_path):
    from frontier.execution_time_predictor.moe_dataset_training import position_moe_operator_facts
    from frontier.execution_time_predictor.prediction_model_registry import PredictionModelRegistry
    from frontier.types import ClusterType
    from tests.unit.test_step5_measured_ffn import _config
    from tests.unit.test_step5_measured_ffn_replay import _predictor
    from tests.unit.test_step5_measured_training import _manager

    replica, rows, paths = curve_rows
    target = 'time_stats.moe_grouped_gemm.kernel_count'
    expert_rows = rows.moe_frame_scope.eq('dp_gathered')
    rows.loc[expert_rows, target] = np.where(rows.loc[expert_rows, 'total_routed_tokens'] > 0, 7, 1)
    rows.to_csv(paths[1], index=False)
    stage_existing_test_files(
        [paths[1]],
        producer_family="moe",
        measurement_family="KERNEL_ONLY",
        vllm_version_label="step-5-preview",
    )
    facts = next(group for group in position_moe_operator_facts(rows, replica)
        if group['moe_grouped_gemm']['row_metadata']['moe_layer_ids'] == '3-87'
        and group['moe_grouped_gemm']['row_metadata']['gathered_physical_rows'] == 2)
    cache = tmp_path / 'shared_cache'
    for generation in range(2):
        manager = _manager(cache)
        manager._cluster_configs = {role: SimpleNamespace(replica_config=replica)
            for role in (ClusterType.PREFILL, ClusterType.DECODE)}
        signatures = set()
        models = {}
        for role in manager._cluster_configs:
            fitted = manager._train_ffn_models_for_cluster(role, replica, _config(),
                str(paths[0]), str(paths[1]), True, signatures, operator_facts=facts)
            model = models[role] = fitted['moe_grouped_gemm']
            binding = manager._native_measurement_binding(manager._measurement_identity(model))
            assert binding['selected_native_metadata']['prediction_cluster_type'] == str(role)
            count_model = model._frontier_kernel_count_model
            frame = pd.DataFrame(list(model._frontier_exact_lookup), columns=model._frontier_feature_names)
            assert set(count_model.predict(frame)) == {7.}
            assert set(count_model._frontier_exact_lookup.values()) == {1., 7.}
            assert model._frontier_measurement_identity == count_model._frontier_measurement_identity
            assert len(model._frontier_moe_curve_support._domain.observations) > 1
            predictor = _predictor(replica.model_config, manager)
            predictor._replica_config = replica
            predictor._cluster_type = role
            predictor._moe_gating_routing_runtime_path = 'position_cyclic'
            predictor._moe_routing_distribution_type = 'position_cyclic'
            with predictor._step5_measured_layer(3):
                for counts in model._frontier_moe_curve_support._domain.observations:
                    features = moe_operator_curve_features(physical_rows=2,
                        expert_token_counts=counts, hidden_dim=replica.model_config.embedding_dim,
                        expert_hidden_dim=facts['moe_grouped_gemm']['layer_contract'].effective_ffn_width,
                        router_topk=replica.router_topk)
                    for _ in range(2):
                        with predictor._counting_kernels() as recorded:
                            duration = predictor._predict_step5_ffn_operator('moe_grouped_gemm', features,
                                context=binding['native_context'], native_binding=binding,
                                gathered_width=2, ordered_counts=counts, all_dummy=False)
                        assert duration > 0
                        assert recorded.operators == {'moe_grouped_gemm': 7. if any(counts) else 1.}
                        assert predictor._step5_ffn_costs['moe_grouped_gemm']['moe_prediction_coverage'] == 'operator_curves'
        assert models[ClusterType.PREFILL]._frontier_model_hash != models[ClusterType.DECODE]._frontier_model_hash
        assert len({PredictionModelRegistry._canonical_measurement_identity(
            manager._measurement_identity(model)) for model in models.values()}) == 2


# Reuse the existing source-valid producer fixture; it remains explicitly CPU-only.
from tests.unit.test_moe_prediction_coverage import curve_rows
