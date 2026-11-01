"""Retain original heldout observations when model provenance cannot be paired."""

import csv
import json
from pathlib import Path
import pickle
import runpy
from copy import deepcopy
from types import SimpleNamespace

import pytest

from frontier.types import ClusterType, MeasurementType
from frontier.execution_time_predictor.step5_moe_pricing import step5_moe_pricing_rows
from tests.integration.step5_pd import moe_qualified_models as runner
from tests.unit.test_moe_prediction_coverage import curve_rows


QUALITY_POLICY = dict(max_cv=.05, single_kernel_median_ms=.010, single_kernel_max_std_ms=.001)


@pytest.fixture
def evaluation(tmp_path, monkeypatch):
    identity = {'gating_runtime_context': 'standalone_legacy', 'generation': 'original'}
    model = SimpleNamespace(
        _frontier_model_hash='original',
        _frontier_measurement_identity=json.dumps(identity),
        _frontier_layer_cache_identity='selected-layer',
        _frontier_cache_model_name='moe_gating_linear',
        _frontier_target_col='time_stats.moe_gating_linear.median',
        _frontier_feature_names=['num_tokens', 'live_routing_token_count'])
    model._frontier_kernel_count_model = SimpleNamespace(
        _frontier_target_col='time_stats.moe_gating_linear.kernel_count',
        _frontier_measurement_identity=model._frontier_measurement_identity,
        _frontier_feature_names=model._frontier_feature_names)
    row = dict(operator='moe_gating_linear', moe_layer_ids='3-87',
        gathered_physical_rows='16', native_binding='native', method='KERNEL_ONLY',
        moe_input_id='first', moe_frame_scope='source_local', moe_source_lane_id='0',
        moe_ep_rank='', actual_ms='0.005', actual_kernel_count='1.0',
        observation_admitted='False', observation_cv='0.06', predicted_ms='999')
    key = runner.partition_key(row)
    part = dict(operator='moe_gating_linear', model_hash='original', fitted=True,
                measurement_identity=identity, feature_columns=['num_tokens'])
    inputs = {}
    for name in ('first', 'second'):
        source = SimpleNamespace(source_lane_id=0, physical_rows=16, live_rows=15,
                                 gating_runtime_context='standalone_legacy')
        inputs[name] = SimpleNamespace(moe_input_id=name, gathered_physical_rows=16,
            source_frames=[source], to_json=lambda: {})
    case = SimpleNamespace(analysis=tmp_path, method=MeasurementType.KERNEL_ONLY, role=ClusterType.PREFILL,
        quality_policy=dict(QUALITY_POLICY),
        replica=SimpleNamespace(attn_dp=1, attn_tensor_parallel_size=8, moe_expert_parallel_size=8),
        parts={key: part}, original_models={}, partition_origins={}, pairing_errors={}, inputs=inputs,
        observations=[row, dict(row, moe_input_id='second', observation_admitted='True')])
    path = tmp_path / 'KERNEL_ONLY/cache/moe_gating_linear_original.pkl'
    path.parent.mkdir(parents=True)
    with path.open('wb') as stream:
        pickle.dump(model, stream)
    monkeypatch.setattr(runner, 'query_model', lambda *args: dict(predicted_ms=.006, predicted_kernel_count=1.0))
    candidate = deepcopy(model)
    candidate._frontier_measurement_identity = json.dumps(dict(identity, feature_columns=['num_tokens']))
    candidate._frontier_feature_names = ['num_tokens']
    candidate._frontier_kernel_count_model = SimpleNamespace(
        _frontier_target_col='time_stats.moe_gating_linear.kernel_count',
        _frontier_measurement_identity=candidate._frontier_measurement_identity,
        _frontier_feature_names=['num_tokens'])
    return case, key, candidate, path


@pytest.mark.parametrize('fault', ['old_identity', 'missing_carrier', 'gating_context',
                                   'missing_partition', 'missing_input', 'new_identity'])
def test_unpaired_rows_retain_actual_and_quality(evaluation, fault):
    case, key, model, path = evaluation
    if fault == 'old_identity':
        case.parts[key]['measurement_identity'] = {'generation': 'other'}
    elif fault == 'missing_carrier':
        path.unlink()
    elif fault == 'gating_context':
        case.inputs['first'].source_frames[0].gating_runtime_context = 'different'
    elif fault == 'missing_partition':
        case.parts.clear()
    elif fault == 'missing_input':
        del case.inputs['first']
    else:
        model._frontier_measurement_identity = json.dumps({'generation': 'other'})
    rows = runner.evaluate_heldout(case, {key: {}}, {key: model})
    assert len(rows) == len(case.observations)
    assert rows[0]['domain_membership'] == 'unpaired'
    assert 'predicted_ms' not in rows[0]
    for actual, original in zip(rows, case.observations):
        for name in ('moe_input_id', 'actual_ms', 'actual_kernel_count',
                     'observation_admitted', 'observation_cv'):
            assert actual[name] == original[name]
    if fault in {'gating_context', 'missing_input'}:
        assert rows[1]['domain_membership'] == 'inside'
        assert rows[1]['predicted_ms'] == .006
    else:
        assert rows[1]['domain_membership'] == 'unpaired'


def test_missing_training_partition_is_unavailable(evaluation):
    case, key, _, _ = evaluation
    rows = runner.evaluate_heldout(case, {key: {'error': 'No jointly qualified training partition'}}, {})
    assert [row['domain_membership'] for row in rows] == ['unavailable', 'unavailable']
    assert all('predicted_ms' not in row for row in rows)


def test_fit_missing_original_partition_writes_all_observations(evaluation, monkeypatch, tmp_path):
    case, _, _, _ = evaluation
    case.parts.clear()
    case.config = SimpleNamespace()
    case.role = ClusterType.PREFILL
    case.train_ids = {'training'}
    case.receipt = dict(target=str(tmp_path / 'qualified.csv.gz'), target_sha256='hash',
        retained_physical_cells=[['KERNEL_ONLY', 'cell']], run_id='original', case='h200_32', role='PREFILL',
        quality_policy=case.quality_policy)
    case.receipt_path = tmp_path / 'receipt.json'
    frame = runner.pd.DataFrame({'moe_input_id': ['training']})
    monkeypatch.setattr(runner.pd, 'read_csv', lambda *args, **kwargs: frame)
    monkeypatch.setattr(runner, 'cell_keys', lambda frame: [('cell',)])
    monkeypatch.setattr(runner, 'digest', lambda path: 'hash')
    facts = dict(spec=SimpleNamespace(profiling_name=lambda: 'moe_gating_linear'),
        row_metadata={name: case.observations[0][name] for name in
                      ('moe_layer_ids', 'gathered_physical_rows', 'native_binding')})
    monkeypatch.setattr(runner, 'position_moe_operator_facts', lambda *args: [{'moe_gating_linear': facts}])
    monkeypatch.setattr(runner, 'ExecutionTimePredictionModelManager', lambda *args: SimpleNamespace(
        _train_single_model=lambda *args, **kwargs: pytest.fail('Unpaired partition must not train')))
    output = tmp_path / 'output'
    runner.fit_case(case, output, 1)
    with (output / 'heldout_predictions.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(case.observations) == 2
    for row, original in zip(rows, case.observations):
        assert row['domain_membership'] == 'unpaired'
        for field in ('actual_ms', 'actual_kernel_count', 'observation_cv', 'observation_admitted'):
            assert row[field] == original[field]
    summary = json.loads((output / 'summary.json').read_text())
    assert summary['unpaired_heldout_rows'] == 2
    assert summary['partitions'][0]['fitted'] is False


def test_each_partition_uses_its_own_generation(evaluation, tmp_path):
    case, old_key, old_model, _ = evaluation
    old_origin = SimpleNamespace(**vars(case))
    new_row = dict(case.observations[0], gathered_physical_rows='32', moe_input_id='new')
    new_key = runner.partition_key(new_row)
    new_identity = {'gating_runtime_context': 'standalone_legacy', 'generation': 'new'}
    new_model = deepcopy(runner.original_model(case, old_key))
    new_model._frontier_model_hash = 'new'
    new_model._frontier_measurement_identity = json.dumps(new_identity)
    new_model._frontier_kernel_count_model._frontier_measurement_identity = new_model._frontier_measurement_identity
    new_origin = SimpleNamespace(analysis=tmp_path / 'new-generation',
        inputs={'new': SimpleNamespace(moe_input_id='new', gathered_physical_rows=32,
            source_frames=[SimpleNamespace(source_lane_id=0, physical_rows=32, live_rows=31,
                gating_runtime_context='standalone_legacy')], to_json=lambda: {})})
    cache = new_origin.analysis / 'KERNEL_ONLY/cache/moe_gating_linear_new.pkl'
    cache.parent.mkdir(parents=True)
    with cache.open('wb') as stream:
        pickle.dump(new_model, stream)
    case.parts = dict(case.parts)
    case.parts[new_key] = dict(operator='moe_gating_linear', fitted=True, model_hash='new',
                              measurement_identity=new_identity, feature_columns=['num_tokens'])
    case.partition_origins = {old_key: old_origin, new_key: new_origin}
    case.observations = [case.observations[0], new_row]
    new_model = deepcopy(new_model)
    new_model._frontier_measurement_identity = json.dumps(dict(new_identity, feature_columns=['num_tokens']))
    new_model._frontier_feature_names = ['num_tokens']
    new_model._frontier_kernel_count_model = SimpleNamespace(
        _frontier_target_col='time_stats.moe_gating_linear.kernel_count',
        _frontier_measurement_identity=new_model._frontier_measurement_identity,
        _frontier_feature_names=['num_tokens'])
    models = {old_key: old_model, new_key: new_model}
    rows = runner.evaluate_heldout(case, case.parts, models)
    assert [row['domain_membership'] for row in rows] == ['inside', 'inside']
    assert [row['moe_input_id'] for row in rows] == ['first', 'new']
    models[new_key] = old_model
    mismatched = runner.evaluate_heldout(case, case.parts, models)
    assert mismatched[0]['domain_membership'] == 'inside'
    assert mismatched[1]['domain_membership'] == 'unpaired'
    assert 'predicted_ms' not in mismatched[1]


@pytest.mark.parametrize('fault', ['none', 'missing_partition', 'identity_conflict', 'quality_policy',
                                  'receipt_policy', 'manifest_policy'])
def test_manifest_retains_selected_rows_on_pairing_failure(evaluation, monkeypatch, tmp_path, fault):
    old, old_key, _, _ = evaluation
    old.config = SimpleNamespace()
    old.collection = {'run_id': 'old'}
    old.train_ids = {'training'}
    new_row = dict(old.observations[0], gathered_physical_rows='64', moe_input_id='new', actual_ms='0.02')
    new_key = runner.partition_key(new_row)
    old.observations = [old.observations[0], dict(new_row, actual_ms='999')]
    new_identity = {'generation': 'new'}
    new = SimpleNamespace(**vars(old))
    new.analysis = tmp_path / 'new'
    new.collection = {'run_id': 'new'}
    new.parts = {new_key: dict(old.parts[old_key], measurement_identity=new_identity)}
    new.observations = [new_row]
    new.inputs = {'new': SimpleNamespace(moe_input_id='new', gathered_physical_rows=64,
        source_frames=[SimpleNamespace(source_lane_id=0)])}
    if fault == 'missing_partition':
        new.parts.clear()
    elif fault == 'identity_conflict':
        new.parts[new_key]['measurement_identity'] = {'generation': 'wrong'}
    elif fault == 'quality_policy':
        new.quality_policy = dict(QUALITY_POLICY, single_kernel_max_std_ms=.0008)
    manifest = dict(case='h200_64', role='DECODE', method='KERNEL_ONLY', target='combined.csv.gz',
                    sources=[], partitions=[])
    for label, origin, key, identity in [('old', old, old_key, old.parts[old_key]['measurement_identity']),
                                         ('new', new, new_key, new_identity)]:
        refs = {name: dict(path=str(origin.analysis / (name + '.json')), sha256='hash')
                for name in ('collection', 'summary', 'observations', 'train_inputs', 'heldout_inputs', 'heldout_predictions')}
        manifest['sources'].append(dict(name=label, generation=label, **refs))
        manifest['partitions'].append(dict(source=label, key=['KERNEL_ONLY', *key[:3]],
            native_binding=key[3], measurement_identity=identity, heldout_rows=1))
    receipt_path, manifest_path = tmp_path / 'receipt.json', tmp_path / 'manifest.json'
    receipt = {name: manifest[name] for name in ('case', 'role', 'method', 'target')}
    receipt.update(status='EXPORTED_FIELDS_VERIFIED', manifest=dict(path=str(manifest_path), sha256='hash'))
    receipt['quality_policy'] = QUALITY_POLICY
    if fault == 'receipt_policy':
        receipt['quality_policy'] = dict(QUALITY_POLICY, max_cv=.04)
    if fault == 'manifest_policy':
        manifest['quality_policy'] = dict(QUALITY_POLICY, max_cv=.04)
    records = {str(receipt_path): receipt, str(manifest_path): manifest}
    monkeypatch.setattr(runner, 'read', lambda path: records[str(path)])
    monkeypatch.setattr(runner, 'digest', lambda path: 'hash')
    origins = {old.analysis: old, new.analysis: new}
    monkeypatch.setattr(runner, 'load_generation', lambda analysis, *args: origins[analysis])
    monkeypatch.setattr(runner, 'heldout_query', lambda *args: dict(predicted_ms=.006, predicted_kernel_count=1.0))
    if fault == 'quality_policy':
        with pytest.raises(ValueError, match='Cannot merge analysis generations with different quality_policy'):
            runner.load_case(receipt_path)
        return
    if fault in ('receipt_policy', 'manifest_policy'):
        with pytest.raises(ValueError, match='Qualified input receipt quality_policy differs'):
            runner.load_case(receipt_path)
        return
    case = runner.load_case(receipt_path)
    assert case.quality_policy == QUALITY_POLICY
    rows = runner.evaluate_heldout(case, {}, {old_key: object(), new_key: object()})
    assert len(rows) == 2
    assert [row['actual_ms'] for row in rows] == ['0.005', '0.02']
    assert [row['observation_admitted'] for row in rows] == ['False', 'False']
    assert [row['observation_cv'] for row in rows] == ['0.06', '0.06']
    assert rows[0]['domain_membership'] == 'inside'
    assert rows[1]['domain_membership'] == ('inside' if fault == 'none' else 'unpaired')


def test_new_gate_schema_preserves_original_identity_actual_and_rejections(evaluation):
    case, key, model, _ = evaluation
    original_identity = deepcopy(case.parts[key]['measurement_identity'])
    rows = runner.evaluate_heldout(case, case.parts, {key: model})
    assert [row['domain_membership'] for row in rows] == ['inside', 'inside']
    assert [row['observation_admitted'] for row in rows] == ['False', 'True']
    assert [row['actual_ms'] for row in rows] == ['0.005', '0.005']
    assert case.parts[key]['measurement_identity'] == original_identity
    assert 'feature_columns' not in runner.measurement_identity(runner.original_model(case, key))


@pytest.mark.parametrize('fault', ['missing_original_field', 'unexpected_candidate_field',
                                  'original_schema_conflict', 'duration_schema',
                                  'count_schema', 'count_identity'])
def test_gate_schema_exception_retains_rows_on_identity_and_count_failures(evaluation, fault):
    case, key, model, path = evaluation
    if fault in {'missing_original_field', 'original_schema_conflict'}:
        original = pickle.loads(path.read_bytes())
        identity = dict(case.parts[key]['measurement_identity'])
        identity['additional_source_identity'] = {'revision': 'pinned'}
        if fault == 'original_schema_conflict':
            identity['feature_columns'] = ['num_tokens', 'live_routing_token_count']
        case.parts[key]['measurement_identity'] = identity
        original._frontier_measurement_identity = json.dumps(identity)
        original._frontier_kernel_count_model._frontier_measurement_identity = original._frontier_measurement_identity
        path.write_bytes(pickle.dumps(original))
    elif fault == 'unexpected_candidate_field':
        identity = runner.measurement_identity(model)
        model._frontier_measurement_identity = json.dumps(dict(identity, undocumented_change='other'))
    elif fault == 'duration_schema':
        model._frontier_feature_names = ['num_tokens', 'live_routing_token_count']
    elif fault == 'count_schema':
        model._frontier_kernel_count_model._frontier_feature_names = ['num_tokens', 'live_routing_token_count']
    else:
        model._frontier_kernel_count_model._frontier_measurement_identity = json.dumps({'generation': 'other'})
    rows = runner.evaluate_heldout(case, case.parts, {key: model})
    assert [row['domain_membership'] for row in rows] == ['unpaired', 'unpaired']
    assert all('predicted_ms' not in row for row in rows)
    for row, original in zip(rows, case.observations):
        for field in ('actual_ms', 'actual_kernel_count', 'observation_cv', 'observation_admitted'):
            assert row[field] == original[field]


@pytest.mark.parametrize('policy,std,admitted', [
    (QUALITY_POLICY, .001, True),
    (dict(QUALITY_POLICY, single_kernel_max_std_ms=.0008), .001, False),
])
@pytest.mark.parametrize('device', [False, True])
def test_fit_case_uses_receipt_policy_for_single_kernel_admission(evaluation, monkeypatch, tmp_path,
                                                               policy, std, admitted, device):
    case, key, model, _ = evaluation
    case.quality_policy = dict(policy)
    case.config = SimpleNamespace()
    case.role = ClusterType.PREFILL
    case.replica.device = 'h200'
    case.replica.model_name = 'stepfun-ai/Step-5-Preview'
    case.replica.model_config = SimpleNamespace(get_model_arch=lambda: 'step', embedding_dim=1)
    case.train_ids = {'training'}
    case.receipt = dict(target=str(tmp_path / 'qualified.csv.gz'), target_sha256='hash',
        retained_physical_cells=[['KERNEL_ONLY', 'cell']], run_id='original', case='h200_32', role='PREFILL',
        quality_policy=case.quality_policy)
    case.receipt_path = tmp_path / 'receipt.json'
    prefix = 'time_stats.moe_gating_linear.'
    frame = runner.pd.DataFrame([dict(moe_input_id='training', num_tokens=16, live_routing_token_count=15,
        **{prefix + name: value for name, value in dict(min=.008, max=.011, mean=.009,
            median=.009, std=std, count=20, kernel_count=1).items()})])
    facts = dict(spec=SimpleNamespace(profiling_name=lambda: 'moe_gating_linear', ep_agnostic=True),
        feature_columns=('num_tokens',), layer_contract='selected-layer',
        row_metadata={name: case.observations[0][name] for name in
                      ('moe_layer_ids', 'gathered_physical_rows', 'native_binding')})
    if device:
        case.method = MeasurementType.CUDA_EVENT
        frame['live_routing_token_count'] = 0
        for statistic, value in dict(min=.08, max=.12, mean=.1, median=.1, std=.06).items():
            frame[prefix + statistic] = value
        for statistic, value in dict(min=.008, max=.011, mean=.009, median=.009, std=std, count=20).items():
            frame[prefix + 'device_activity_' + statistic] = value
        _, priced_facts, declaration = step5_moe_pricing_rows(frame, facts, case.role, case.method)
        case.parts[key].update(feature_columns=list(priced_facts['feature_columns']),
            duration_target=prefix + 'source_pricing_median',
            measurement_identity={**case.parts[key]['measurement_identity'], **declaration})
        model._frontier_feature_names = list(priced_facts['feature_columns'])
        model._frontier_target_col = prefix + 'source_pricing_median'
        model._frontier_measurement_identity = json.dumps(runner.candidate_identity(case, key))
        model._frontier_kernel_count_model._frontier_feature_names = model._frontier_feature_names
        model._frontier_kernel_count_model._frontier_measurement_identity = model._frontier_measurement_identity
        original = deepcopy(model)
        cache = tmp_path / 'CUDA_EVENT/cache/moe_gating_linear_original.pkl'
        cache.parent.mkdir(parents=True)
        cache.write_bytes(pickle.dumps(original))
        for row in case.observations:
            row['method'] = case.method.value
        for item in case.inputs.values():
            item.source_frames[0].live_rows = 0
    model._frontier_kernel_count_model._frontier_model_hash = 'count'
    calls = []
    def fit(name, selected, *args, **kwargs):
        assert args[0] == model._frontier_feature_names
        assert args[1] == model._frontier_target_col
        if device:
            assert selected[prefix + 'source_pricing_median'].eq(.009).all()
            assert selected[prefix + 'median'].eq(.1).all()
            assert kwargs['training_context']['operator_facts']['feature_columns'] == ('num_tokens', 'live_routing_token_count')
        calls.append(selected)
        return model
    monkeypatch.setattr(runner.pd, 'read_csv', lambda *args, **kwargs: frame)
    monkeypatch.setattr(runner, 'cell_keys', lambda frame: [('cell',)])
    monkeypatch.setattr(runner, 'digest', lambda path: 'hash')
    monkeypatch.setattr(runner, 'position_moe_operator_facts', lambda *args: [{'moe_gating_linear': facts}])
    monkeypatch.setattr(runner, 'filter_moe_operator_rows', lambda frame, **kwargs: frame)
    monkeypatch.setattr(runner, 'select_moe_operator_features', lambda name, frame, **kwargs:
                        (frame, list(kwargs['operator_facts']['feature_columns'])))
    def bind(name, frame, context, method):
        selected, priced_facts, _ = step5_moe_pricing_rows(frame, context['operator_facts'], context['cluster_type'], method)
        return [(selected, dict(context, operator_facts=priced_facts, measurement_identity=runner.candidate_identity(case, key)))]
    monkeypatch.setattr(runner, 'step5_operator_training_rows', bind)
    monkeypatch.setattr(runner, '_serialize_selected_layer_cache_identity', lambda _: 'selected-layer')
    monkeypatch.setattr(runner, 'ExecutionTimePredictionModelManager', lambda *args: SimpleNamespace(_train_single_model=fit))
    output = tmp_path / 'output'
    if not admitted:
        with pytest.raises(AssertionError):
            runner.fit_case(case, output, 1)
        assert not calls
        return
    runner.fit_case(case, output, 1)
    assert len(calls) == 1
    assert calls[0][prefix + ('device_activity_std' if device else 'std')].iloc[0] == std
    summary = json.loads((output / 'summary.json').read_text())
    assert summary['quality_policy'] == policy
    assert summary['partitions'][0]['fitted']
    assert summary['partitions'][0]['admitted_train_rows'] == 1
    if device:
        assert summary['partitions'][0]['raw_rejected_train_rows'] == 1
        assert summary['partitions'][0]['source_duration_statistics'] == dict(idle='device_activity_median', live='median')


def test_old_analysis_without_policy_requires_regeneration(tmp_path, monkeypatch):
    command = ['--role', 'PREFILL', '--heldout-inputs', 'heldout.json', '--train-inputs', 'train.json']
    collection = dict(status='ANALYSIS_COMPLETE', analysis_command=command)
    monkeypatch.setattr(runner, 'read', lambda path: collection if path.name == 'collection.json' else {})
    monkeypatch.setattr(runner, 'read_routing_profile_inputs', lambda path: [])
    with pytest.raises(ValueError, match='Analysis summary is missing quality_policy; regenerate'):
        runner.load_generation(tmp_path / 'analysis', 'h200_32', 'PREFILL', 'KERNEL_ONLY')


@pytest.mark.parametrize('missing', [False, True])
def test_single_generation_receipt_policy_is_checked(evaluation, tmp_path, monkeypatch, missing):
    case, _, _, _ = evaluation
    case.collection = dict(run_id='original')
    receipt = dict(status='EXPORTED_FIELDS_VERIFIED', observations=str(tmp_path / 'observations.csv'),
        observation_sha256='hash', case='h200_32', role='PREFILL', method='KERNEL_ONLY', run_id='original')
    if not missing:
        receipt['quality_policy'] = dict(QUALITY_POLICY, max_cv=.04)
    monkeypatch.setattr(runner, 'read', lambda _: receipt)
    monkeypatch.setattr(runner, 'digest', lambda _: 'hash')
    monkeypatch.setattr(runner, 'load_generation', lambda *args: case)
    with pytest.raises(ValueError, match='Qualified input receipt.*quality_policy'):
        runner.load_case(tmp_path / 'receipt.json')


@pytest.mark.parametrize('damage', [None, 'candidate_target', 'count_target', 'original_target', 'idle_policy'])
def test_priced_heldout_queries_use_actual_live_rows_and_reject_stale_targets(evaluation, monkeypatch, damage):
    case, key, model, path = evaluation
    case.method = MeasurementType.CUDA_EVENT
    identity = dict(case.parts[key]['measurement_identity'], duration_statistic='source_pricing_median',
        source_duration_statistics=dict(idle='device_activity_median', live='median'),
        feature_columns=['num_tokens', 'live_routing_token_count'])
    if damage == 'idle_policy':
        identity['source_duration_statistics']['idle'] = 'median'
    case.parts[key].update(measurement_identity=identity, feature_columns=identity['feature_columns'],
        duration_target='time_stats.moe_gating_linear.source_pricing_median')
    model._frontier_measurement_identity = json.dumps(identity)
    model._frontier_feature_names = identity['feature_columns']
    model._frontier_target_col = case.parts[key]['duration_target']
    model._frontier_kernel_count_model._frontier_feature_names = identity['feature_columns']
    model._frontier_kernel_count_model._frontier_measurement_identity = model._frontier_measurement_identity
    original = deepcopy(model)
    if damage == 'original_target':
        original._frontier_target_col = 'time_stats.moe_gating_linear.median'
    event_cache = path.parent.parent.parent / 'CUDA_EVENT/cache' / path.name
    event_cache.parent.mkdir(parents=True)
    event_cache.write_bytes(pickle.dumps(original))
    if damage == 'candidate_target':
        model._frontier_target_col = 'time_stats.moe_gating_linear.median'
    if damage == 'count_target':
        model._frontier_kernel_count_model._frontier_target_col = 'time_stats.moe_gating_linear.device_activity_count'
    for live, row in enumerate(case.observations):
        row.update(method='CUDA_EVENT', raw_actual_ms='.2', raw_cv='.3', raw_admitted='False',
            duration_statistic='device_activity_median' if live == 0 else 'median')
        case.inputs[row['moe_input_id']].source_frames[0].live_rows = live
    seen = []
    def query(model, row, features):
        seen.append(features)
        return dict(predicted_ms=.006, predicted_kernel_count=1.)
    monkeypatch.setattr(runner, 'query_model', query)
    rows = runner.evaluate_heldout(case, case.parts, {key: model})
    if damage:
        assert rows[0]['domain_membership'] == 'unpaired' and 'predicted_ms' not in rows[0]
        assert rows[1]['domain_membership'] == ('inside' if damage == 'idle_policy' else 'unpaired')
    else:
        assert [row['domain_membership'] for row in rows] == ['inside', 'inside']
        assert seen == [dict(num_tokens=16., live_routing_token_count=0.),
                        dict(num_tokens=16., live_routing_token_count=1.)]
        assert all(row['absolute_error_ms'] == pytest.approx(.001) for row in rows)
    assert all(row['raw_actual_ms'] == '.2' and row['raw_admitted'] == 'False' for row in rows)
    assert all(row['actual_kernel_count'] == '1.0' for row in rows)


@pytest.mark.parametrize('with_policy', [True, False])
def test_consumer_receipt_policy_and_single_kernel_count(tmp_path, monkeypatch, with_policy):
    script = Path(__file__).resolve().parents[2] / ('task_memory/task_2026-10-15_step5_preview_h800/'
        'evidence/d31_qualified_moe_inputs_20261031/verify_consumer01.py')
    verify = runpy.run_path(str(script))['verify']
    prefix = 'time_stats.moe_gating_linear.'
    frame = runner.pd.DataFrame([dict(moe_input_id='training', moe_layer_ids='3-87',
        moe_frame_scope='source_local', moe_source_lane_id=0, moe_ep_rank=None,
        measurement_type='KERNEL_ONLY', evidence_kind='native_measurement', live_routing_token_count=1,
        **{prefix + name: value for name, value in dict(min=.008, max=.011, mean=.009,
            median=.009, std=.001, count=20, kernel_count=1).items()})])
    path = tmp_path / 'qualified.csv'
    frame.to_csv(path, index=False)
    receipt = dict(status='EXPORTED_FIELDS_VERIFIED', target=str(path), target_sha256='hash',
        retained_rows=1, retained_physical_cells=[['KERNEL_ONLY', *runner.cell_keys(frame)[0]]],
        case='h200_32', role='PREFILL', method='KERNEL_ONLY')
    if with_policy:
        receipt['quality_policy'] = QUALITY_POLICY
    path.with_suffix('.receipt.json').write_text(json.dumps(receipt))
    facts = dict(spec=SimpleNamespace(profiling_name=lambda: 'moe_gating_linear', ep_agnostic=True),
        feature_columns=('num_tokens',),
        row_metadata=dict(moe_layer_ids='3-87', gathered_physical_rows=16))
    for name, value in dict(digest=lambda _: 'hash', ReplicaConfig=lambda **kwargs: SimpleNamespace(model_config=None),
        position_moe_operator_facts=lambda *args: [{'moe_gating_linear': facts}],
        filter_moe_operator_rows=lambda frame, **kwargs: frame,
        select_moe_operator_features=lambda name, rows, **kwargs: (rows, ['num_tokens']),
        step5_operator_training_rows=lambda *args: [(args[1], dict(args[2], measurement_identity={}))]).items():
        monkeypatch.setitem(verify.__globals__, name, value)
    if not with_policy:
        with pytest.raises(ValueError, match='Qualified input receipt is missing quality_policy; regenerate'):
            verify(path)
        assert not path.with_suffix('.consumer.json').exists()
        return
    verify(path)
    result = json.loads(path.with_suffix('.consumer.json').read_text())
    assert result['quality_policy'] == QUALITY_POLICY
    assert result['single_kernel_std_observations'] == 1
    assert result['partitions'][0]['single_kernel_std_observations'] == 1
    assert result['partitions'][0]['maximum_cv'] == pytest.approx(.001 / .009)


def test_consumer_records_priced_schema_and_raw_event_verdicts(curve_rows, tmp_path, monkeypatch):
    from tests.unit.test_step5_moe_curve_analysis import _idle_source_rows
    replica, frame, facts = _idle_source_rows(curve_rows)
    script = Path(__file__).resolve().parents[2] / ('task_memory/task_2026-10-15_step5_preview_h800/'
        'evidence/d31_qualified_moe_inputs_20261031/verify_consumer01.py')
    verify = runpy.run_path(str(script))['verify']
    frame['evidence_kind'] = 'native_measurement'
    path = tmp_path / 'qualified.csv'
    frame.to_csv(path, index=False)
    receipt = dict(status='EXPORTED_FIELDS_VERIFIED', target=str(path), target_sha256=verify.__globals__['digest'](path),
        retained_rows=len(frame), retained_physical_cells=[['CUDA_EVENT', *key] for key in runner.cell_keys(frame)],
        case='h200_32', role='PREFILL', method='CUDA_EVENT', quality_policy=QUALITY_POLICY)
    path.with_suffix('.receipt.json').write_text(json.dumps(receipt))
    monkeypatch.setitem(verify.__globals__, 'ReplicaConfig', lambda **kwargs: replica)
    monkeypatch.setitem(verify.__globals__, 'position_moe_operator_facts', lambda *args: facts)
    verify(path)
    result = json.loads(path.with_suffix('.consumer.json').read_text())
    assert result['status'] == 'PASS'
    for partition in result['partitions']:
        assert partition['features'] == partition['feature_columns'] == ['num_tokens', 'live_routing_token_count']
        assert partition['duration_target'] == 'time_stats.moe_gating_linear.source_pricing_median'
        assert partition['source_duration_statistics'] == dict(idle='device_activity_median', live='median')
        assert partition['raw_rejected_observations'] > 0
        for quality in partition['quality']:
            assert quality['admitted'] and quality['samples'] == 20
            if quality['duration_statistic'] == 'device_activity_median':
                assert quality['actual_ms'] == .006 and not quality['raw_admitted']
                assert quality['raw_actual_ms'] == .2 and quality['actual_kernel_count'] == 3


@pytest.mark.parametrize('method', [MeasurementType.CUDA_EVENT, MeasurementType.KERNEL_ONLY])
def test_fp8_quantize_heldout_evaluation_retains_duration_and_count_queries(curve_rows, tmp_path, method):
    from frontier.profiling.moe.inputs import routing_profile_cell
    from tests.unit.test_step5_measured_ffn import _config
    from tests.unit.test_step5_measured_training import _manager
    from tests.unit.test_step5_moe_curve_analysis import _heldout_rows, _idle_source_rows
    replica, frame, _ = _idle_source_rows(curve_rows)
    frame['measurement_type'] = method.value
    operator = 'moe_input_quantize'
    facts = runner.position_moe_operator_facts(frame, replica)[0][operator]
    selected = runner.filter_moe_operator_rows(frame, operator_facts=facts,
        requested_runtime_path='position_cyclic', source_name='cpu_fixture')
    native = json.loads(selected.iloc[0].native_context)
    assert native['quant_dtype'] == 'float8_e4m3fn' and native['defer_input_quant'] is False
    assert all(operator in json.loads(value) for value in selected.typed_operator_contracts)
    training_path = tmp_path / 'training.csv'
    selected.to_csv(training_path, index=False)
    context = dict(cluster_type=str(ClusterType.PREFILL), device=replica.device,
        model_name=replica.model_name, model_arch=replica.model_config.get_model_arch(),
        model_architecture_profile='step5', input_file=str(training_path), operator_facts=facts,
        step5_generic_compute=replica.model_config)
    selected, bound = runner.step5_operator_training_rows(operator, selected, context, method)[0]
    selected, features = runner.select_moe_operator_features(operator, selected,
        operator_facts=bound['operator_facts'])
    declaration = runner.pricing_declaration(operator, bound)
    cache = tmp_path / method.value / 'cache'
    cache.parent.mkdir()
    model = _manager(cache, method)._train_single_model(operator, selected, features,
        declaration['duration_target'], _config(), training_context=bound, layer_contract=facts['layer_contract'])
    inputs, observations = {}, []
    heldout = _heldout_rows(selected)
    assert not set(heldout.moe_input_id) & set(selected.moe_input_id)
    for _, row in heldout.iterrows():
        cell = routing_profile_cell(dict(routing_input=json.loads(row.routing_input),
            moe_frame_scope=row.moe_frame_scope, source_lane_id=int(row.moe_source_lane_id)))
        inputs[row.moe_input_id] = cell.routing_input
        observations.append(dict(facts['row_metadata'], operator=operator, method=method.value,
            moe_input_id=row.moe_input_id, moe_frame_scope=row.moe_frame_scope,
            moe_source_lane_id=row.moe_source_lane_id, moe_ep_rank='',
            actual_ms=row[declaration['duration_target']], actual_kernel_count=row[f'time_stats.{operator}.kernel_count']))
    key = runner.partition_key(observations[0])
    part = dict(facts['row_metadata'], operator=operator, fitted=True, model_hash=model._frontier_model_hash,
        measurement_identity=runner.measurement_identity(model), **declaration)
    case = SimpleNamespace(analysis=tmp_path, replica=replica, role=ClusterType.PREFILL, method=method,
        observations=observations, inputs=inputs, parts={key: part}, original_models={},
        partition_origins={}, pairing_errors={})
    predictions = runner.evaluate_heldout(case, case.parts, {key: model})
    assert len(predictions) == len(observations) == 6
    assert {row['domain_membership'] for row in predictions} == {'inside'}
    assert features == ['num_tokens', 'live_routing_token_count']
    assert model._frontier_target_col == f'time_stats.{operator}.' + (
        'source_pricing_median' if method == MeasurementType.CUDA_EVENT else 'median')
    assert model._frontier_kernel_count_model._frontier_target_col == f'time_stats.{operator}.kernel_count'
    for row in predictions:
        source = inputs[row['moe_input_id']].source_frames[int(row['moe_source_lane_id'])]
        expected = .03 if source.live_rows else (.006 if method == MeasurementType.CUDA_EVENT else .2)
        assert row['predicted_ms'] == pytest.approx(expected)
        assert row['actual_ms'] == pytest.approx(expected) and row['absolute_error_ms'] == pytest.approx(0)
        assert row['predicted_kernel_count'] == row['actual_kernel_count'] == 3
        assert row['kernel_count_absolute_error'] == 0 and row['prediction_error'] is None
