"""Retain original heldout observations when model provenance cannot be paired."""

import csv
import json
import pickle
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
        parts={key: part}, original_models={}, inputs=inputs,
        observations=[row, dict(row, moe_input_id='second', observation_admitted='True')])
    path = tmp_path / 'KERNEL_ONLY/cache/moe_gating_linear_original.pkl'
    path.parent.mkdir(parents=True)
    with path.open('wb') as stream:
        pickle.dump(model, stream)
    monkeypatch.setattr(runner, 'query_model', lambda *args: dict(predicted_ms=.006, predicted_kernel_count=1.0))
    return case, key, model, path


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
