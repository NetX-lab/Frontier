"""Retain original heldout observations when model provenance cannot be paired."""

import csv
import json
import pickle
from copy import deepcopy
from types import SimpleNamespace

import pytest

from tests.integration.step5_pd import moe_qualified_models as runner


@pytest.fixture
def evaluation(tmp_path, monkeypatch):
    identity = {'gating_runtime_context': 'standalone_legacy', 'generation': 'original'}
    model = SimpleNamespace(
        _frontier_model_hash='original',
        _frontier_measurement_identity=json.dumps(identity),
        _frontier_layer_cache_identity='selected-layer',
        _frontier_cache_model_name='moe_gating_linear',
        _frontier_feature_names=['num_tokens', 'live_routing_token_count'])
    row = dict(operator='moe_gating_linear', moe_layer_ids='3-87',
        gathered_physical_rows='16', native_binding='native', method='KERNEL_ONLY',
        moe_input_id='first', moe_frame_scope='source_local', moe_source_lane_id='0',
        moe_ep_rank='', actual_ms='0.005', actual_kernel_count='1.0',
        observation_admitted='False', observation_cv='0.06', predicted_ms='999')
    key = runner.partition_key(row)
    part = dict(operator='moe_gating_linear', model_hash='original', fitted=True,
                measurement_identity=identity)
    inputs = {}
    for name in ('first', 'second'):
        source = SimpleNamespace(source_lane_id=0, physical_rows=16, live_rows=15,
                                 gating_runtime_context='standalone_legacy')
        inputs[name] = SimpleNamespace(moe_input_id=name, gathered_physical_rows=16,
            source_frames=[source], to_json=lambda: {})
    case = SimpleNamespace(analysis=tmp_path, method=SimpleNamespace(value='KERNEL_ONLY'),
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
    case.role = SimpleNamespace(name='PREFILL')
    case.train_ids = {'training'}
    case.receipt = dict(target=str(tmp_path / 'qualified.csv.gz'), target_sha256='hash',
        retained_physical_cells=[['KERNEL_ONLY', 'cell']], run_id='original', case='h200_32', role='PREFILL')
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
                              measurement_identity=new_identity)
    case.partition_origins = {old_key: old_origin, new_key: new_origin}
    case.observations = [case.observations[0], new_row]
    new_model = deepcopy(new_model)
    new_model._frontier_measurement_identity = json.dumps(dict(new_identity, feature_columns=['num_tokens']))
    new_model._frontier_feature_names = ['num_tokens']
    new_model._frontier_kernel_count_model = SimpleNamespace(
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


@pytest.mark.parametrize('fault', ['none', 'missing_partition', 'identity_conflict'])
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
    records = {str(receipt_path): receipt, str(manifest_path): manifest}
    monkeypatch.setattr(runner, 'read', lambda path: records[str(path)])
    monkeypatch.setattr(runner, 'digest', lambda path: 'hash')
    origins = {old.analysis: old, new.analysis: new}
    monkeypatch.setattr(runner, 'load_generation', lambda analysis, *args: origins[analysis])
    monkeypatch.setattr(runner, 'heldout_query', lambda *args: dict(predicted_ms=.006, predicted_kernel_count=1.0))
    case = runner.load_case(receipt_path)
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
