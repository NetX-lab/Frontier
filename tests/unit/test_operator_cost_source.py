"""Raw trained times retain their measurement family and measured-row precedence."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, sentinel

import pytest

from frontier.execution_time_predictor.operator_cost_source import TrainedOperatorCosts
from frontier.moe_ep_workload import split_global_expert_tokens_into_lanes
from frontier.moe_load_imbalance import (
    MOE_GROUPED_GEMM_PADDED_FEATURES, MOE_LOAD_IMBALANCE_FEATURES, MOE_OPERATOR_CURVE_FEATURES,
    MOE_SHUFFLING_FEATURES, MoELoadImbalanceInput,
)
from frontier.operator_work.attention import AttentionWork, BatchKVCacheSaveWork, KVCacheSaveWork
from frontier.operator_work.grouped_gemm import (
    GROUPED_GEMM_LANE_WORK_COUNTS, GROUPED_GEMM_WORK_FEATURES, RoutedExpertWork,
)
from frontier.types import MeasurementType


def test_measurement_type_selects_availability_times_and_lane_loads():
    costs = TrainedOperatorCosts(lambda *args: None)
    costs.set_family(MeasurementType.CUDA_EVENT, {}, {"linear": {(4,): 2.0}, "moe_shuffling": {}})
    costs.set_family(MeasurementType.KERNEL_ONLY, {}, {
        "linear": {(4,): 1.0}, "moe_grouped_gemm": {"_on_demand_prediction": True},
    })
    costs.use_measurement_type(MeasurementType.CUDA_EVENT)
    assert costs.time_ms("linear", 4) == 2.0
    assert costs.has_operator("moe_shuffling")
    assert not costs.reads_lane_loads("moe_shuffling")
    costs.use_measurement_type(MeasurementType.KERNEL_ONLY)
    assert costs.time_ms("linear", 4) == 1.0
    assert not costs.has_operator("moe_shuffling")
    assert not costs.reads_lane_loads("moe_shuffling")
    assert costs.reads_lane_loads("moe_grouped_gemm")
    with pytest.raises(ValueError, match="Model moe_shuffling not found"):
        costs.time_ms("moe_shuffling", 4)


def test_measured_row_precedes_materialized_time_and_estimator():
    model = SimpleNamespace(_frontier_feature_names=("num_tokens",), _frontier_exact_lookup={(4,): 3.0})
    costs = TrainedOperatorCosts(lambda *args: None)
    costs.set_family(MeasurementType.DEVICE_EVENT, {"linear": model}, {"linear": {(4,): 9.0}})
    costs.use_measurement_type(MeasurementType.DEVICE_EVENT)
    assert costs.time_ms("linear", 4) == 3.0


def measured(columns, rows, **model_fields):
    model = SimpleNamespace(_frontier_feature_names=columns, _frontier_exact_lookup=rows, **model_fields)
    return dict(_on_demand_prediction=True, _model=model, _feature_names=columns, _exact_lookup=rows)


def trained(records, *, record_kernel_count=None, **config):
    costs = TrainedOperatorCosts(record_kernel_count or Mock(), **config)
    costs.set_family(MeasurementType.CUDA_EVENT, {}, records)
    return costs


@pytest.mark.parametrize('name, columns, key', [
    ('attn_prefill', ('query_tokens', 'query_key_pairs'), (4, 24)),
    ('attn_prefill', ('prefill_requests', 'query_tokens', 'key_tokens', 'query_key_pairs'), (1, 4, 6, 24)),
    ('attn_decode', ('decode_requests', 'decode_context_tokens', 'query_tokens'), (2, 48, 4)),
    ('attn_decode', ('decode_requests', 'decode_context_tokens', 'longest_decode_context_tokens', 'query_tokens'),
     (2, 48, 32, 4)),
])
def test_attention_prices_the_counts_in_fitted_order(name, columns, key):
    costs = trained({name: measured(columns, {key: 1.25})})
    assert costs.time_ms(name, AttentionWork(1, 4, 6, 24, 18, 2, 48, 32)) == 1.25


def test_cache_save_reads_and_rounds_context_only_for_the_three_count_fit():
    name = 'attn_kv_cache_save'
    config = SimpleNamespace(kv_cache_prediction_granularity=16)
    record = measured(('total_tokens', 'kv_cache_size', 'batch_size'), {(5, 32, 2): 2.5, (5, 0, 2): 1.5})
    costs = trained({name: {(5,): 0.75}}, predictor_config=config)
    requests = [SimpleNamespace(num_processed_tokens=16, num_processed_decode_tokens=0, num_emitted_decode_tokens=-1),
                SimpleNamespace(num_processed_tokens=19, num_processed_decode_tokens=1, num_emitted_decode_tokens=2)]
    batch = SimpleNamespace(total_num_tokens=5, requests=requests, request_is_decoding=[True, True], num_decode_tokens=2)
    work = BatchKVCacheSaveWork(batch)
    assert costs.time_ms(name, work) == 0.75
    assert not hasattr(batch, '_mean_cache_write_decode_context')
    costs.set_family(MeasurementType.CUDA_EVENT, {}, {name: record})
    with pytest.raises(ValueError, match='^Decode token counters must be non-negative: processed=0, emitted=-1\\.$'):
        costs.time_ms(name, work)
    assert not hasattr(batch, '_mean_cache_write_decode_context')
    batch.num_decode_tokens = 0
    assert costs.time_ms(name, work) == 1.5
    assert not hasattr(batch, '_mean_cache_write_decode_context')
    batch.num_decode_tokens = 2
    requests[0].num_emitted_decode_tokens = 3
    assert work.mean_decode_context == 19
    assert costs.time_ms(name, work) == costs.time_ms(name, KVCacheSaveWork(5, 2, 19)) == 2.5
    assert batch._mean_cache_write_decode_context == 19
    requests[0].num_emitted_decode_tokens = -1
    assert costs.time_ms(name, work) == 2.5


def test_cache_extract_rounds_prompt_tokens_up_to_blocks():
    name = 'attn_kv_cache_extract'
    costs = trained({name: measured(('num_blocks',), {(1,): 0.5, (2,): 0.75})}, block_size=16)
    assert costs.time_ms(name, 16) == 0.5
    assert costs.time_ms(name, 17) == 0.75


def lanes(counts):
    return split_global_expert_tokens_into_lanes(dict(enumerate(counts)), total_expert_num=4,
                                                 moe_expert_parallel_size=2, router_topk=2)


@pytest.mark.parametrize('name', ['moe_shuffling', 'moe_grouped_gemm'])
def test_routed_token_table_needs_no_lane(name):
    costs = trained({name: {(8,): 0.25}})
    assert not costs.reads_lane_loads(name)
    assert costs.time_ms(name, RoutedExpertWork(8, None)) == 0.25


@pytest.mark.parametrize('name, columns', [('moe_grouped_gemm', MOE_LOAD_IMBALANCE_FEATURES),
                                           ('moe_shuffling', MOE_SHUFFLING_FEATURES)])
def test_routed_load_models_price_local_load_and_domain_rows(name, columns):
    lane, _ = lanes((8, 4, 4, 0))
    counts = MoELoadImbalanceInput(num_tokens=8, num_experts_per_device=2, hidden_dim=64, expert_hidden_dim=32,
                                   router_topk=2, expert_token_counts=[8, 4]).to_features_dict()
    counts['domain_routed_rows'] = 16
    key = tuple(counts[col] for col in columns)
    costs = trained({name: measured(columns, {key: 2.125})}, model_config=SimpleNamespace(embedding_dim=64, mlp_hidden_dim=32))
    assert costs.reads_lane_loads(name)
    assert costs.time_ms(name, RoutedExpertWork(8, lane)) == 2.125
    _, empty = lanes((8, 8, 0, 0))
    assert costs.time_ms(name, RoutedExpertWork(8, empty)) == 0.0
    message = ('an EPLaneWorkload descriptor is required for EP-lane workload consumption' if name == 'moe_shuffling' else
               'moe_grouped_gemm is in load-imbalance (on-demand) mode and requires an EPLaneWorkload descriptor')
    with pytest.raises(ValueError) as error:
        costs.time_ms(name, RoutedExpertWork(8, None))
    assert str(error.value) == message


@pytest.mark.parametrize('columns, first, second, idle_price', [
    (MOE_GROUPED_GEMM_PADDED_FEATURES, (12, 48), (12, 192), 0.0),
    (GROUPED_GEMM_WORK_FEATURES, (16, 32), (16, 128), 0.125),
    (GROUPED_GEMM_LANE_WORK_COUNTS, (16, 32, 2), (16, 128, 2), 0.125),
])
def test_grouped_gemm_padding_and_idle_lane_depend_on_fitted_counts(columns, first, second, idle_price):
    name = 'moe_grouped_gemm'
    record = measured(columns, {first: 0.5, second: 1.5, (16, *[0] * (len(columns) - 1)): 0.125},
                      _frontier_block_size_m_ranges=((1, 8, 16), (9, 16, 64)))
    costs = trained({name: record})
    lane, _ = lanes((8, 4, 4, 0))
    assert costs.time_ms(name, RoutedExpertWork(8, lane)) == 0.5
    assert costs.time_ms(name, RoutedExpertWork(9, lane)) == 1.5
    _, empty = lanes((8, 8, 0, 0))
    assert costs.time_ms(name, RoutedExpertWork(8, empty)) == idle_price
    _, idle_domain = lanes((0, 0, 0, 0))
    assert costs.time_ms(name, RoutedExpertWork(999, idle_domain)) == 0.0
    if not idle_price:
        assert costs.time_ms(name, RoutedExpertWork(999, empty)) == 0.0


def test_fused_shuffle_skips_even_an_absent_lane():
    costs = trained({'moe_shuffling': dict(_permutation_fused=True, _on_demand_prediction=True)})
    assert costs.time_ms('moe_shuffling', RoutedExpertWork(4, None)) == 0.0


def test_cpu_overhead_exact_rows_precede_lookup_and_optional_misses_stay_optional():
    columns = ('size', 'stage', 'idle_ms')
    count = Mock()
    row = dict(_on_demand_prediction=True, _feature_names=columns, _engine_idle_edges_ms=(0, 5, 10),
               _exact_lookup={(2, 1, 5): 0.625})
    costs = trained({'schedule': row, 'postprocess': {(2,): 0.125}}, record_kernel_count=count)
    batch = SimpleNamespace(size=2, engine_idle_time=0.008)

    def price(name, required):
        return costs.cpu_overhead_time(name, batch, 1, required, 'cpu.csv',
                                       lambda step: {'size': step.size}, 'stage', 'idle_ms')

    assert price('schedule', True) == 0.625
    count.assert_not_called()
    assert price('postprocess', True) == 0.125
    batch.size = 3
    assert price('schedule', False) is None
    with pytest.raises(ValueError, match='Model schedule has no trained model available'):
        price('schedule', True)
    assert price('postprocess', False) is None
    with pytest.raises(ValueError, match='has no prediction for batch size 3'):
        price('postprocess', True)
    assert price('absent', False) is None


def test_latent_attention_exact_rows_record_kernel_count_before_trained_misses():
    columns = ('rows',)
    count = Mock()
    record = measured(columns, {(4,): 2.25})
    costs = trained({'mla': record}, record_kernel_count=count)
    assert costs.mla_operator_time('mla', {'rows': 4}, columns) == 2.25
    count.assert_called_once_with('mla', record['_model'], (4.0,), list(columns))
    with pytest.raises(ValueError, match='No exact MLA profiling row'):
        costs.mla_operator_time('mla', {'rows': 5}, columns)
    record['_model']._frontier_model_hash = 'mla'
    record['_model'].predict = Mock(return_value=[1.75])
    assert costs.mla_operator_time('mla', {'rows': 5}, columns) == 1.75


def test_kernel_counts_prefer_exact_and_cache_misses_by_measurement_family():
    model = SimpleNamespace(_frontier_exact_lookup={(4,): 2}, predict=Mock(side_effect=[[3], [5]]))
    costs = trained({})
    for _ in range(2):
        assert costs.kernel_count('linear', model, (4,), ('rows',)) == 2
        assert costs.kernel_count('linear', model, (6,), ('rows',)) == 3
    assert model.predict.call_count == 1
    costs.use_measurement_type(MeasurementType.KERNEL_ONLY)
    assert costs.kernel_count('linear', model, (6,), ('rows',)) == 5
    assert list(model.predict.call_args.args[0].columns) == ['rows']


def test_sparse_attention_and_deepseek_queries_use_the_active_family():
    dsa, attention, operators, count = Mock(), Mock(), Mock(), Mock()
    costs = trained({}, model_config=sentinel.model, replica_config=sentinel.replica, record_kernel_count=count)
    costs.set_family(MeasurementType.KERNEL_ONLY, {}, {'dsa_attention': dsa, 'dsv4_attention': attention,
                                                       'dsv4_operators': operators})
    costs.use_measurement_type(MeasurementType.KERNEL_ONLY)
    assert costs.dsa_batch_times(sentinel.batch, 2) is dsa.batch_operator_times.return_value
    dsa.batch_operator_times.assert_called_once_with(sentinel.batch, 2, sentinel.model, sentinel.replica, count)
    assert costs.dsa_operator_times(sentinel.features, 'full_index', dummy_capture_width=8) is dsa.operator_times.return_value
    dsa.operator_times.assert_called_once_with(sentinel.features, 'full_index', record_kernel_count=count, dummy_capture_width=8)
    policy = dict(variant='shared_index', graph_runtime_mode='FULL', plans_tile_schedule=True, scopes=('indexer',))
    assert costs.dsv4_attention_times(sentinel.features, **policy) is attention.scope_times.return_value
    attention.scope_times.assert_called_once_with(sentinel.features, **policy)
    assert costs.dsv4_multi_stream_threshold() is attention.multi_stream_gemm_token_threshold
    for query, target, args in [
        (costs.dsv4_operator, operators.operator, ('linear', 4, 2)),
        (costs.dsv4_gate, operators.gate, ('gate', 2)),
        (costs.dsv4_grouped_gemm, operators.grouped_gemm, (sentinel.lane,)),
        (costs.dsv4_engine_step, operators.engine_step, ('sampling', 4)),
        (costs.dsv4_block_table_writes, operators.block_table_writes, (sentinel.writes,)),
    ]:
        assert query(*args) is target.return_value
        target.assert_called_once_with(*args)


def test_step5_measured_layers_ranges_identity_and_two_prices():
    from frontier.entities.time_components import OperatorCost

    names, columns = ('root', 'count'), ('layer', 'width')
    identity = {'evidence_kind': 'measured'}
    records = {name: measured(columns, {(2, 4): price}, _frontier_step5_domains={'global_layer_id': (2, 5)},
                              _frontier_step5_coverage=((2, 4), (2, 8), (5, 2)), _frontier_target_col=target,
                              _frontier_measurement_identity=identity, _frontier_model_hash=name)
               for name, target, price in [('root', 'duration', 1.25), ('count', 'launches', 3)]}
    costs = trained(records)
    assert costs.step5_attention_layers(names) == (2, 5)
    assert costs.step5_attention_range('root', (2,), columns, ('layer',)) == ((2, 4), (2, 8))
    records['root']['_model']._frontier_step5_coverage = ((2, 4), (2, 16))
    assert costs.step5_attention_range('root', (2,), columns, ('layer',)) == ((2, 4), (2, 16))
    assert costs.step5_attention_range('root', (5,), columns, ('layer',)) is None
    assert costs.step5_attention_identity(names, lambda model: model._frontier_measurement_identity) == identity
    measurement = MeasurementType.CUDA_EVENT
    args = (dict(layer=2, width=4), (2, 4), measurement, identity, OperatorCost)
    assert costs.step5_attention_cost(names, ('duration', 'launches'), *args) == OperatorCost(
        1.25, 3.0, measurement, 'root', 'count', 'measured', True)
    with pytest.raises(ValueError, match='target policy conflicts'):
        costs.step5_attention_cost(names, ('duration', 'other'), *args)
    records['count']['_model']._frontier_measurement_identity = {}
    with pytest.raises(ValueError, match='measurement identities differ'):
        costs.step5_attention_identity(names, lambda model: model._frontier_measurement_identity)
    with pytest.raises(ValueError, match='coverage is unavailable'):
        costs.step5_attention_layers(('root', 'missing'))


def test_step5_ffn_layer_prices_and_temporary_aliases_are_restored():
    columns, price = ('num_tokens',), Mock(return_value=1.5)
    duration = measured(columns, {(4,): 2.75}, _frontier_model_hash='abc')
    count = measured(columns, {(4,): 3}, _frontier_model_hash='def')
    costs = trained({'linear': {(4,): 0.5}})
    with costs.step5_layer_prices(('linear',), price):
        assert costs.time_ms('linear', 4) == 1.5
    price.assert_called_once_with('linear', {'num_tokens': 4})
    assert costs.time_ms('linear', 4) == 0.5
    args = ('expert', duration['_model'], count['_model'], columns, {}, duration['_exact_lookup'], {'num_tokens': 4}, 'idle')
    assert costs.step5_ffn_times(*args) == (2.75, 3.0)
    assert not costs.has_operator('expert:abc:idle')
    count['_exact_lookup'][(4,)] = 0
    with pytest.raises(ValueError, match='invalid measured kernel-count coverage'):
        costs.step5_ffn_times(*args)
    assert not costs.has_operator('expert:abc:idle_kernel_count')


def test_step5_native_grouped_gemm_uses_selected_layer_width_and_gathered_rows():
    profile = Mock()
    profile.resolve_layer_contract.return_value.effective_ffn_width = 96
    model = SimpleNamespace(get_model_architecture_profile=lambda: profile, embedding_dim=64)
    replica = SimpleNamespace(moe_tensor_parallel_size=2, moe_expert_parallel_size=4, router_topk=2)
    costs = trained({}, model_config=model, replica_config=replica)
    fitted = SimpleNamespace(_frontier_feature_names=MOE_OPERATOR_CURVE_FEATURES)
    lane = SimpleNamespace(local_token_counts=(8, 4), routing_source=SimpleNamespace(gathered_physical_rows=16))
    context = dict(experts_class='TritonExperts', physical_scope='native_experts_inclusive')
    features = costs.step5_grouped_gemm_features(fitted, lane, context, 7)
    profile.resolve_layer_contract.assert_called_once_with(model, layer_id=7, operator_name='moe_grouped_gemm',
                                                           moe_tp_size=2, expert_parallel_size=4)
    assert tuple(features) == MOE_OPERATOR_CURVE_FEATURES
    assert (features['num_tokens'], features['total_routed_tokens'], features['expert_hidden_dim']) == (16, 12, 96)


def test_only_the_trained_cost_source_reads_its_records_tables_and_raw_lookups():
    root = Path(__file__).resolve().parents[2] / 'frontier'
    owner = root / 'execution_time_predictor' / 'operator_cost_source.py'
    raw_methods = {'model_record', '_model_record', 'time_for_features', '_time_for_features', 'cached_answers',
                   '_cached_answers', '_get_prediction_for_features', '_get_on_demand_prediction'}
    table_names = {"_tables", "_predictions", "_family_models", "_runtime_cache",
                   "_predictions_eager", "_predictions_kernel_only", "_predictions_device_event"}
    # These two predictors maintain their own, independent transfer and collective tables.
    independent_tables = {
        root / "kv_cache_transfer/measured_kv_cache_transfer_predictor.py": "_tables",
        root / "cc_backend/backends/vidur_cc_backend.py": "_predictions",
    }
    violations = []
    for path in root.rglob('*.py'):
        if path == owner:
            continue
        text = path.read_text(encoding='utf-8')
        if not any(name in text for name in (*raw_methods, *table_names, '_operator_costs', 'TrainedOperatorCosts')):
            continue
        nodes = list(ast.walk(ast.parse(text)))
        aliases = {'TrainedOperatorCosts', '_operator_costs'}

        def is_source(node):
            if isinstance(node, ast.Call):
                return is_source(node.func)
            if isinstance(node, ast.Attribute):
                return node.attr == '_operator_costs'
            return isinstance(node, ast.Name) and node.id in aliases

        for node in nodes:
            if isinstance(node, ast.arg) and is_source(node.annotation):
                aliases.add(node.arg)
        while True:
            previous = len(aliases)
            for node in nodes:
                if isinstance(node, (ast.Assign, ast.AnnAssign)) and is_source(node.value):
                    for target in node.targets if isinstance(node, ast.Assign) else (node.target,):
                        if isinstance(target, ast.Name):
                            aliases.add(target.id)
            if len(aliases) == previous:
                break
        for node in nodes:
            if isinstance(node, ast.Attribute):
                receiver, name = node.value, node.attr
            elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                  and node.func.id in ('getattr', 'hasattr') and len(node.args) >= 2
                  and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str)):
                receiver, name = node.args[0], node.args[1].value
            else:
                continue
            independent = (isinstance(receiver, ast.Name) and receiver.id == 'self'
                           and name == independent_tables.get(path))
            if name in raw_methods or (name in table_names and not independent) or (name.startswith('_') and is_source(receiver)):
                violations.append(f'{path.relative_to(root)}:{node.lineno}: {name}')
    assert not violations, '\n'.join(violations)


def test_single_row_forest_preserves_thresholds_and_feature_order(monkeypatch):
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import RandomForestRegressor

    from frontier.execution_time_predictor.random_forest_prediction import predict_regressor

    features = pd.DataFrame({"tokens": range(16), "load_cv": [0.5] * 16})
    model = RandomForestRegressor(n_estimators=17, random_state=0).fit(
        features, np.linspace(0.1, 0.9, len(features))
    )
    threshold = np.float32(model.estimators_[0].tree_.threshold[0])
    queries = [
        pd.DataFrame([[value, 0.5]], columns=features.columns)
        for value in (np.nextafter(threshold, np.float32(0)), threshold,
                      np.nextafter(threshold, np.float32(np.inf)), 4.375)
    ]
    reference = [model.predict(row) for row in queries]
    native = Mock(wraps=model.predict)
    monkeypatch.setattr(model, "predict", native)
    for row, expected in zip(queries, reference):
        actual = predict_regressor(model, row)
        assert actual.shape == expected.shape and actual.tobytes() == expected.tobytes()
    native.assert_not_called()
    invalid = queries[0][["tokens"]]
    with pytest.raises(ValueError) as reference_error:
        RandomForestRegressor.predict(model, invalid)
    with pytest.raises(ValueError) as actual_error:
        predict_regressor(model, invalid)
    assert str(actual_error.value) == str(reference_error.value)
    predict_regressor(model, features)
    native.assert_called_once_with(features)
