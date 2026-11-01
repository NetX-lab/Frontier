"""Terminal joins tested with complete synthetic records and the retained H64 prefix.

Run this file by path with the frozen runtime tree on PYTHONPATH. Fixture models
are metadata-only namespaces, never fitted estimators or prediction calls.
"""
from copy import deepcopy
import csv
import gzip
import json
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from position_coverage_audit import ATTEMPT_RUNTIME, audit, main
from position_coverage_support import (ReadOnlyRegistry, canonical, predictor_for, semantic_demands,
    get_moe_gating_prediction_model_name, get_moe_profiling_operators, step5_layer_metadata,
    step5_operator_binding, sha256, resolve_routed_layer_groups, MeasurementType)

WORKING = Path(__file__).resolve().parents[3]
HISTORY = WORKING / 'task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_scheduler_geometry_20261101_01'
KEYS = HISTORY / 'missing_key_causes01/missing_key_causes01.json'
RETAINED = HISTORY / 'runtime_complete01'


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, 'wt') if str(path).endswith('.gz') else path.open('w') as stream:
        json.dump(value, stream)


def rows(path, values):
    with gzip.open(path, 'wt') if str(path).endswith('.gz') else path.open('w') as stream:
        for value in values:
            stream.write(canonical(value) + '\n')


def fixture(root, case='h200_32', gating_context='standalone_legacy', attempt='05'):
    base = root / case
    runtime, normal = base / ATTEMPT_RUNTIME[attempt], base / 'normal_init02'
    runtime.mkdir(parents=True)
    cache = normal / 'cache'
    cache.mkdir(parents=True)
    command = json.loads((RETAINED / 'command.json').read_text())
    dp = 2 if case == 'h200_32' else 4
    for flag, value in (
        ('--replica_config_attn_dp', str(dp)),
        ('--cluster_config_prefill_replica_config_moe_expert_parallel_size', str(8 * dp)),
        ('--cluster_config_decode_replica_config_moe_expert_parallel_size', str(8 * dp)),
        ('--metrics_config_cache_dir', str(cache)), ('--metrics_config_output_dir', str(runtime / 'metrics'))):
        command[command.index(flag) + 1] = value
    dump(runtime / 'command.json', command)
    dump(normal / 'command.json', command)
    dump(normal / 'state01.json', dict(status='COMPLETE', normal_initialization_complete=True))
    source_frames = [dict(source_lane_id=0, query_lens=[6128], context_lens=[0], physical_rows=6128,
                          gating_runtime_context=gating_context)]
    source_frames += [dict(source_lane_id=lane, query_lens=[], context_lens=[], physical_rows=1,
                           gating_runtime_context=gating_context) for lane in range(1, dp)]
    from position_coverage_support import parse_inputs
    inputs, forwards = {}, []
    for role in ('PREFILL', 'DECODE'):
        frames = source_frames if role == 'PREFILL' else [dict(source_lane_id=lane, query_lens=[15],
            context_lens=[6128], physical_rows=16, gating_runtime_context=gating_context) for lane in range(dp)]
        payload = dict(schema_version='moe.position_cyclic.inputs.v1', routing_runtime_path='position_cyclic',
            inputs=[dict(moe_input_id=role + '_fixture', source_frames=frames,
                gathered_physical_rows=sum(frame['physical_rows'] for frame in frames), moe_prediction_coverage='operator_curves')])
        dump(runtime / f'{role.lower()}_inputs.json.gz', payload)
        inputs[role] = parse_inputs(payload)[0]
        for group_id in (0, 1):
            forwards.append(dict(role=role, forward_group_id=group_id, input_index=0,
                gathered_physical_rows=inputs[role].gathered_physical_rows,
                graph_modes=['NONE' if role == 'PREFILL' else 'FULL'] * dp,
                source_batch_ids=list(range(dp))))
    rows(runtime / 'source_forwards.jsonl.gz', forwards)
    # Use actual native binding shapes from the retained packet, adjusting the
    # gathered width/role while deriving layer precision/identity from Frontier.
    with gzip.open(RETAINED / 'operator_queries.jsonl.gz', 'rt') as stream:
        selected = next(json.loads(line)['selected_native_metadata'] for line in stream
                        if json.loads(line).get('selected_native_metadata'))
    registry = ReadOnlyRegistry()
    normal_rows, load_rows, models = [], [], {}
    predictors = {role: predictor_for(command, role, registry) for role in ('PREFILL', 'DECODE')}
    for role, predictor in predictors.items():
        method = 'CUDA_EVENT' if role == 'PREFILL' else 'KERNEL_ONLY'
        for group in resolve_routed_layer_groups(predictor._model_config):
            facts = deepcopy(selected)
            facts.update(gathered_physical_rows=inputs[role].gathered_physical_rows,
                         moe_layer_ids=group.layer_range, prediction_cluster_type=role.lower())
            if group.layer_range == '88-90':
                facts['native_binding'].update(backend='TRITON', experts_class='TritonExperts', quant_dtype=None)
                # Keep this a synthetic binding; exact native layout fidelity is
                # outside fixture claims. Runtime operator applicability is real.
            context = facts['native_binding']
            binding = dict(native_context=context, native_source={'fixture': 'trusted-local'}, selected_native_metadata=facts)
            metadata = step5_layer_metadata(predictor, group.layer_ids[0])
            for op in get_moe_profiling_operators(context):
                base_name = op.name
                name = get_moe_gating_prediction_model_name(base_name, requested_context=gating_context) if op.precision_name() == 'moe_gating' else base_name
                precision, identity = step5_operator_binding(predictor, metadata, base_name, context=context)
                marker = f'{role}_{group.layer_range}_{name}'
                count_marker = marker + '_count'
                features = ['num_tokens', 'live_routing_token_count'] if op.ep_agnostic else [
                    'num_tokens', 'total_routed_tokens', 'num_experts_per_device', 'hidden_dim', 'expert_hidden_dim',
                    'router_topk', 'model_expansion_ratio', 'tokens_per_expert_avg', 'tokens_to_experts_ratio',
                    'expert_utilization', 'min_load_ratio', 'load_imbalance_cv', 'max_load_ratio', 'load_entropy', 'load_gini_coefficient']
                measured = dict(measurement_type=method, operator_precision=precision.name, **binding)
                exact = {tuple(1.0 for _ in features): 0.01}
                pair = SimpleNamespace(_frontier_model_hash=count_marker, _frontier_feature_names=features,
                    _frontier_target_col=f'time_stats.{base_name}.kernel_count',
                    _frontier_measurement_identity=canonical(measured), _frontier_exact_lookup=exact)
                model = SimpleNamespace(_frontier_model_hash=marker, _frontier_feature_names=features,
                    _frontier_target_col=f'time_stats.{base_name}.median', _frontier_measurement_identity=canonical(measured),
                    _frontier_layer_cache_identity=identity, _frontier_exact_lookup=exact,
                    _frontier_kernel_count_model=pair, _frontier_moe_curve_support=SimpleNamespace())
                for n, m in ((name, model), (name + '_kernel_count', pair)):
                    with (cache / f'{n}_{m._frontier_model_hash}.pkl').open('wb') as stream:
                        pickle.dump(m, stream)
                    normal_rows.append(dict(model_name=n, model_hash=m._frontier_model_hash, method=method,
                        cluster=role.lower(), rows=4, features=features, target=m._frontier_target_col,
                        completed_at_utc='2026-11-01T00:00:00Z'))
                load_rows.append({k: v for k, v in normal_rows[-2].items() if k != 'completed_at_utc'})
                models[role, group.layer_range, name] = model
                registry._active_measurement_type = MeasurementType(method)
                registry._store_model_precision(name, precision.name, model)
    rows(normal / 'fit_calls.jsonl', normal_rows)
    rows(runtime / 'cache_loads.jsonl', load_rows)
    query_rows, seen = [], set()
    for role, predictor in predictors.items():
        for demand in semantic_demands(predictor, inputs[role], ['NONE' if role == 'PREFILL' else 'FULL'] * dp):
            model = demand.pop('_model')
            demand.pop('_binding')
            for layer in demand['layer_ids']:
                row = {k: demand[k] for k in ('role', 'method', 'operator', 'features', 'gathered_width', 'ordered_counts',
                    'all_dummy', 'selected_native_metadata')}
                row.update(layer_id=layer, supported=True, duration_ms=0.01,
                    position_call=dict(role=role, forward_group_id=0, ep_rank=demand['ep_rank'],
                        source_lane=demand['source_lane'], source_live_rows=sum(f.live_rows for f in inputs[role].source_frames)),
                    cost=dict(duration_ms=0.01, kernel_count=1, precision=demand['precision'], measurement_type=demand['method'],
                        global_layer_id=layer, duration_model_hash=model._frontier_model_hash,
                        kernel_count_model_hash=model._frontier_kernel_count_model._frontier_model_hash, exact_lookup=False))
                key = canonical({k: v for k, v in row.items() if k not in ('position_call', 'cost')})
                if key not in seen:
                    query_rows.append(row)
                    seen.add(key)
    rows(runtime / 'operator_queries.jsonl.gz', query_rows)
    metrics = runtime / 'metrics'
    metrics.mkdir()
    with (metrics / 'request_metrics.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=['Request Id', 'request_num_prefill_tokens', 'request_num_decode_tokens'])
        writer.writeheader()
        writer.writerows([{'Request Id': i, 'request_num_prefill_tokens': 6144, 'request_num_decode_tokens': 1024} for i in range(128)])
    state = dict(case=case, status='COMPLETE', simulator_initialization_complete=True, runtime_complete=True,
        request_identity_and_tokens_verified=True, observation_verified=True, recording_failures=[],
        model_fitting_executed=False, first_rejection=None, position_prices_executed=True, successful_position_calls=64,
        successful_operator_calls=len(query_rows) * 2, observed_forward_groups=4,
        unique_successful_operator_queries=len(query_rows), cache_load_calls=len(load_rows),
        finished_at_utc='2026-11-01T00:01:00Z', entry_sha256='fixture-observer',
        command_sha256=sha256(runtime / 'command.json'), source_command_sha256=sha256(normal / 'command.json'),
        normal_result_sha256=sha256(normal / 'state01.json'))
    dump(runtime / 'state01.json', state)
    dump(base / f'observer_terminal{attempt}.json', dict(case=case, actual_exit_code=0, timeout_pid=42))
    dump(base / f'observer_start{attempt}.json', dict(case=case, timeout_pid=42, observer_sha256='fixture-observer'))
    before = {p.name: sha256(p) for p in cache.glob('*.pkl')}
    # A different pickle serialization of the same duration artifact is benign.
    path = next(p for p in cache.glob('moe_gating_linear_*.pkl') if '_kernel_count_' not in p.name)
    with path.open('rb') as stream:
        m = pickle.load(stream)
    with path.open('wb') as stream:
        pickle.dump(m, stream, protocol=2)
    dump(base / f'cache_sha_before_observer{attempt}.json', before)
    return runtime, query_rows, state


@pytest.mark.parametrize('case,gating_context', [('h200_32', 'standalone_legacy'), ('h200_64', 'standalone_legacy'), ('h200_32', 'prefill_hot')])
def test_complete_and_global_first_seen_join(tmp_path, case, gating_context):
    runtime, query_rows, _ = fixture(tmp_path, case, gating_context)
    # No new query rows belong to group1. A first sample can also be outside
    # position context; its successful semantic identity must still be retained.
    query_rows[0]['position_call'] = {}
    rows(runtime / 'operator_queries.jsonl.gz', query_rows)
    result = audit(tmp_path, case, KEYS)
    assert result['full_pass'], result
    assert 'step5-d31-11a-verify/frontier/config' in result['audit_environment']['frontier_config_module']
    assert len(result['group_reports']) == 4
    assert all(group['unmatched'] == 0 for group in result['group_reports'])
    assert len(result['historical_dispositions']) == 29
    assert result['historical_disposition_counts']['reached-success'] > 0
    assert result['historical_disposition_counts']['not-reached'] > 0
    assert result['cache_reconciliation']['pass_reconciliation']
    assert result['cache_sha_comparison']['changed']
    assert all(r['explained_by_embedded_pair'] for r in result['cache_reconciliation']['normal_only'])
    assert not result['cache_sha_comparison']['fits_inferred_from_rewrites']
    assert main(['--root', str(tmp_path), '--case', case, '--missing-keys', str(KEYS),
                 '--output-dir', str(tmp_path.parent / (tmp_path.name + '_pass_output'))]) == 0


def test_complete_missing_demand_all_three_dispositions(tmp_path):
    runtime, query_rows, state = fixture(tmp_path)
    removed = next(row for row in query_rows if row['role'] == 'PREFILL' and row['operator'] == 'moe_gating_routing_topk'
                   and row['features']['num_tokens'] == 1 and row['layer_id'] == 88)
    query_rows.remove(removed)
    state['unique_successful_operator_queries'] -= 1
    dump(runtime / 'state01.json', state)
    rows(runtime / 'operator_queries.jsonl.gz', query_rows)
    result = audit(tmp_path, 'h200_32', KEYS)
    assert not result['full_pass']
    assert result['unmatched_demands']
    assert set(result['historical_disposition_counts']) == {'reached-success', 'not-reached', 'reached-reject'}
    assert all(row['forward_group_ids'] == [0, 1] for row in result['unmatched_demands'])
    assert all(row['missing_layer_ids'] == [88] for row in result['unmatched_demands'])
    assert result['first_rejection'] is None  # audit rejection does not invent an exception


@pytest.mark.parametrize('mutation', ['hash', 'features', 'native', 'tokens', 'cache_miss', 'unverified'])
def test_corrupt_identity_and_strict_conditions(tmp_path, mutation):
    runtime, query_rows, state = fixture(tmp_path)
    if mutation == 'hash':
        query_rows[0]['cost']['duration_model_hash'] = 'wrong'
    elif mutation == 'features':
        query_rows[0]['features']['num_tokens'] += 1
    elif mutation == 'native':
        query_rows[0]['selected_native_metadata']['gathered_physical_rows'] += 1
    elif mutation == 'tokens':
        (runtime / 'metrics/request_metrics.csv').write_text('Request Id,request_num_prefill_tokens,request_num_decode_tokens\n0,6144,1023\n')
    elif mutation == 'cache_miss':
        state['cache_miss_reached'] = True
    else:
        state.update(status='UNVERIFIED', observation_verified=False, recording_failures=[{'operation': 'fixture'}])
    rows(runtime / 'operator_queries.jsonl.gz', query_rows)
    dump(runtime / 'state01.json', state)
    result = audit(tmp_path, 'h200_32', KEYS)
    assert not result['full_pass']
    assert not result['exercised_schedule_coverage']


def test_retained_failed_h64_prefix(tmp_path):
    result = audit(RETAINED, 'h200_64', KEYS)
    assert not result['full_pass']
    assert result['retained_prefix']['retained_operator_rows'] == 44
    assert result['retained_prefix']['unique_successful_queries'] == 43
    assert result['retained_prefix']['retained_rejections'] == 1
    assert result['retained_prefix']['retained_source_groups'] == 1
    assert result['retained_prefix']['successful_position_calls'] == 8
    assert len(result['historical_dispositions']) == 29
    rejected = [row for row in result['historical_dispositions'] if row['disposition'] == 'reached-reject']
    assert len(rejected) == 1
    assert rejected[0]['historical_key']['physical_live'] == [1, 0]
    assert result['first_rejection']['position_call']['source_live_rows'] == 6128
    assert not result['group_reports']
    assert main(['--root', str(RETAINED), '--case', 'h200_64', '--missing-keys', str(KEYS),
                 '--output-dir', str(tmp_path)]) == 1
    assert (tmp_path / 'coverage_audit.json').exists()
    assert (tmp_path / 'coverage_audit.md').exists()


def test_unfinished_run_avoids_active_streams(tmp_path):
    runtime = tmp_path / 'h200_32/runtime01'
    dump(runtime / 'state01.json', dict(case='h200_32', status='RUNNING', observed_forward_groups=3))
    (runtime / 'operator_queries.jsonl.gz').write_bytes(b'incomplete gzip')
    result = audit(tmp_path, 'h200_32', KEYS)
    assert result['verdict'] == 'UNVERIFIED'
    assert len(result['historical_dispositions']) == 29
    assert not any('operator_queries' in row['path'] for row in result['input_errors'])


@pytest.mark.parametrize('field,value', [('simulator_initialization_complete', False), ('runtime_complete', False), ('request_identity_and_tokens_verified', False), ('recording_failures', [{'operation': 'fixture'}])])
def test_other_strict_state_failures(tmp_path, field, value):
    runtime, query_rows, state = fixture(tmp_path)
    state[field] = value
    dump(runtime / 'state01.json', state)
    result = audit(tmp_path, 'h200_32', KEYS)
    assert not result['full_pass']
    assert len(result['historical_dispositions']) == 29
    assert result['cache_reconciliation']['pass_reconciliation']


def test_load_metadata_mismatch(tmp_path):
    runtime, _, _ = fixture(tmp_path)
    calls = [json.loads(line) for line in (runtime / 'cache_loads.jsonl').read_text().splitlines()]
    calls[0]['rows'] += 1
    rows(runtime / 'cache_loads.jsonl', calls)
    result = audit(tmp_path, 'h200_32', KEYS)
    assert not result['full_pass']
    assert result['cache_reconciliation']['unmatched_observer_loads']


def test_missing_rejection_stream_preserves_first_rejection_and_dispositions(tmp_path):
    import shutil
    root = tmp_path / 'retained'
    root.mkdir()
    for name in ('state01.json', 'command.json', 'source_forwards.jsonl.gz', 'prefill_inputs.json.gz', 'decode_inputs.json.gz', 'cache_loads.jsonl'):
        shutil.copyfile(RETAINED / name, root / name)
    (root / 'operator_queries.jsonl.gz').write_bytes(b'incomplete')
    result = audit(root, 'h200_64', KEYS)
    assert not result['full_pass']
    assert result['first_rejection']['operator'] == 'moe_gating_linear'
    assert len(result['historical_dispositions']) == 29
    assert result['historical_disposition_counts']['reached-reject'] == 1


def test_attempt06_complete_and_stopped(tmp_path):
    runtime, query_rows, state = fixture(tmp_path, attempt='06')
    rows(runtime / 'operator_queries.jsonl.gz', query_rows)
    assert audit(tmp_path, 'h200_32', KEYS, '06')['full_pass']
    assert main(['--root', str(tmp_path), '--case', 'h200_32', '--missing-keys', str(KEYS), '--attempt', '06',
                 '--output-dir', str(tmp_path.parent / (tmp_path.name + '_06_output'))]) == 0
    # The default attempt reads runtime01 and its 05 receipts, which this root does not have.
    assert not audit(tmp_path, 'h200_32', KEYS)['full_pass']
    # A run stopped by its cap keeps its retained queries but gets no group census and never passes.
    state.update(status='STOPPED', stop_signal='SIGTERM', runtime_complete=False, request_identity_and_tokens_verified=False)
    dump(runtime / 'state01.json', state)
    dump(tmp_path / 'h200_32/observer_terminal06.json', dict(case='h200_32', actual_exit_code=124, timeout_pid=42))
    result = audit(tmp_path, 'h200_32', KEYS, '06')
    assert result['verdict'] == 'FAIL' and not result['full_pass']
    assert not result['input_errors'] and result['prefix_note'] and not result['group_reports']
    assert result['retained_prefix']['retained_source_groups'] == 4
    assert result['historical_disposition_counts']['reached-success'] > 0
    assert result['cache_reconciliation']['pass_reconciliation']
