"""Audit exact native statistics, full-frame isolation and paired candidate identity."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import pickle
import resource
import shutil
import sys
import time

import numpy as np
import pandas as pd
import scipy
import sklearn

from frontier.execution_time_predictor.moe_dataset_training import position_moe_operator_facts, select_moe_operator_features
from frontier.execution_time_predictor.step5 import step5_operator_training_rows
from frontier.execution_time_predictor.step5_moe_pricing import step5_moe_duration_statistic
from frontier.moe_load_imbalance import moe_source_local_features
from frontier.moe_routing_runtime import filter_moe_operator_rows
from frontier.operators.families import get_moe_family_operator_by_profiling_name
from frontier.types import ClusterType, MeasurementType
from tests.integration.step5_pd.moe_curve_analysis import _duration_quality, cell_keys, errors, compare_heldout_pairs
from tests.integration.step5_pd.moe_qualified_models import load_case, validate_candidate_model, partition_key

ROOT = Path(__file__).resolve().parent
TASK = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800')
EVIDENCE = TASK / 'evidence/d31_idle_source_device_activity_20261101_01/native_qualification02/h200_64'
csv.field_size_limit(sys.maxsize)


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def main():
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (31457280 * 1024, 31457280 * 1024))
    assert read(ROOT / 'execution02.json')['status'] == 'COMPLETE'
    summary = read(ROOT / 'analysis02/summary.json')
    policy = dict(max_cv=.05, single_kernel_median_ms=.010, single_kernel_max_std_ms=.001)
    assert summary['quality_policy'] == policy
    native = read(ROOT / 'inputs/native_receipt_verification02.json')
    proof = {(row['split'], row['csv_row']): row for row in native['records'] if row['case'] == 'h200_64'}
    cloud = next(row for row in read(ROOT / 'inputs/cloud_sha25602.json') if row['case'] == 'h200_64')
    traces = {row['path']: row for row in cloud['files'] if '/profiler_traces/' in row['path']}
    assert len(traces) == 216
    raw = {}
    native_checks = []
    for split in ('train', 'heldout'):
        path = ROOT / 'artifacts' / split / 'moe/compute/h200/stepfun-ai/Step-5-Preview/moe.csv'
        frame = pd.read_csv(path, float_precision='round_trip')
        assert len(frame) == (72 if split == 'train' else 144)
        for ordinal, (key, (_, row)) in enumerate(zip(cell_keys(frame), frame.iterrows())):
            raw[(split, key)] = row
            receipt = json.loads(row.device_activity_receipt)
            assert receipt['schema_version'] == 'moe.device_activity.v1'
            cell = receipt['cell']
            assert cell['moe_frame_scope'] == row.moe_frame_scope
            assert cell['source_lane_id'] == int(row.moe_source_lane_id)
            assert cell['ep_id'] == (None if pd.isna(row.moe_ep_rank) else int(row.moe_ep_rank))
            assert cell['routing_input'] == json.loads(row.routing_input)
            assert len(receipt['samples']) == 20
            assert [sample['ordinal'] for sample in receipt['samples']] == list(range(20))
            assert [sample['annotation'] for sample in receipt['samples']] == ['moe_iteration/' + str(i) for i in range(20)]
            assert receipt['skipped_uncorrelated_activity_count'] == 0
            trace = split + '/moe/' + receipt['trace_file']
            assert trace == proof[(split, ordinal)]['trace_file']
            assert traces[trace]['sha256'] == proof[(split, ordinal)]['trace_sha256']
            operators = json.loads(row.typed_operator_contracts)
            assert set(receipt['operator_annotations']) == set(operators)
            for operator in operators:
                samples = np.asarray([sample['operator_times_ms'][operator] for sample in receipt['samples']])
                stats = dict(min=float(np.min(samples)), max=float(np.max(samples)), mean=float(np.mean(samples)),
                    median=float(np.median(samples)), std=float(np.std(samples)), count=len(samples))
                prefix = 'time_stats.' + operator + '.'
                assert all(float(row[prefix + 'device_activity_' + name]) == value for name, value in stats.items())
                kernels = int(row[prefix + 'kernel_count'])
                assert all(sample['operator_kernel_counts'][operator] == kernels for sample in receipt['samples'])
                assert row[prefix + 'count'] == 20
                native_checks.append(dict(split=split, physical_cell=list(key), operator=operator,
                    exact_device_statistics=stats, kernel_count=kernels, trace_file=trace,
                    trace_sha256=traces[trace]['sha256']))
    observations = pd.read_csv(ROOT / 'analysis02/observations.csv', float_precision='round_trip')
    quality_checks = []
    for _, observation in observations.iterrows():
        key = (str(observation.moe_input_id), str(observation.moe_layer_ids), str(observation.moe_frame_scope),
            int(observation.moe_source_lane_id), None if pd.isna(observation.moe_ep_rank) else int(observation.moe_ep_rank))
        row = raw[(observation.split, key)]
        operator = observation.operator
        spec = get_moe_family_operator_by_profiling_name(operator)
        statistic = step5_moe_duration_statistic(ClusterType.PREFILL, MeasurementType.CUDA_EVENT,
            spec, row.live_routing_token_count)
        assert observation.duration_statistic == statistic
        prefix = 'time_stats.' + operator + '.'
        values = [float(row[prefix + statistic.removesuffix('median') + name]) for name in
            ('min', 'max', 'mean', 'median', 'std', 'count')] + [float(row[prefix + 'kernel_count'])]
        verdict = _duration_quality(values, expected_samples=20, quality_policy=policy)
        raw_verdict = _duration_quality([float(row[prefix + name]) for name in
            ('min', 'max', 'mean', 'median', 'std', 'count')] + [float(row[prefix + 'kernel_count'])],
            expected_samples=20, quality_policy=policy)
        assert verdict['admitted'] == bool(observation.admitted)
        assert raw_verdict['admitted'] == bool(observation.raw_admitted)
        assert verdict['actual_std_ms'] == observation.actual_std_ms
        assert raw_verdict['actual_std_ms'] == observation.raw_actual_std_ms
        if verdict['admitted']:
            assert observation.admission == verdict['admission']
        quality_checks.append(dict(split=observation.split, physical_cell=list(key), operator=operator,
            live_rows=int(row.live_routing_token_count), statistic=statistic, **verdict,
            raw_admitted=raw_verdict['admitted'], raw_std_ms=raw_verdict['actual_std_ms'], raw_cv=raw_verdict['cv']))
    receipt_path = ROOT / 'qualified/h200_64/prefill/moe.csv.receipt.json'
    case = load_case(receipt_path)
    receipt = case.receipt
    consumer = read(ROOT / 'qualified/h200_64/prefill/moe.csv.consumer.json')
    candidate = read(ROOT / 'candidate02/summary.json')
    assert consumer['status'] == 'PASS' and candidate['status'] == 'COMPLETE'
    assert consumer['quality_policy'] == candidate['quality_policy'] == receipt['quality_policy'] == policy
    parts = {partition_key(part): part for part in candidate['partitions']}
    models, cache_checks, source_key_checks = {}, [], []
    target = pd.read_csv(receipt['target'], float_precision='round_trip')
    train_ids = set(case.train_ids)
    assert set(target.moe_input_id) <= train_ids
    assert not train_ids & set(case.inputs)
    for group in position_moe_operator_facts(target, case.replica):
        for name, facts in group.items():
            operator = facts['spec'].profiling_name()
            key = (operator, facts['row_metadata']['moe_layer_ids'],
                int(facts['row_metadata']['gathered_physical_rows']), facts['row_metadata']['native_binding'])
            if not parts[key]['fitted']:
                continue
            selected = filter_moe_operator_rows(target, operator_facts=facts,
                requested_runtime_path='position_cyclic', source_name=str(receipt['target']))
            selected, bound = step5_operator_training_rows(name, selected,
                dict(cluster_type=str(ClusterType.PREFILL), input_file=str(receipt['target']),
                    operator_facts=facts, step5_generic_compute=case.replica.model_config), MeasurementType.CUDA_EVENT)[0]
            selected, features = select_moe_operator_features(name, selected, operator_facts=bound['operator_facts'])
            path = ROOT / 'candidate02/CUDA_EVENT/cache' / (name + '_' + parts[key]['model_hash'] + '.pkl')
            with path.open('rb') as stream:
                model = pickle.load(stream)
            validate_candidate_model(case, key, model)
            assert json.loads(model._frontier_measurement_identity) == bound['measurement_identity']
            identity = json.loads(model._frontier_measurement_identity)
            assert json.loads(identity['selected_native_metadata'])['prediction_cluster_type'] == str(ClusterType.PREFILL)
            assert set(parts[key]['training_input_ids']) <= train_ids
            count = model._frontier_kernel_count_model
            for fitted in (model, count):
                fitted_path = path.parent / (fitted._frontier_cache_model_name + '_' + fitted._frontier_model_hash + '.pkl')
                cache_checks.append(dict(path=str(fitted_path), sha256=digest(fitted_path),
                    model_hash=fitted._frontier_model_hash, target=fitted._frontier_target_col,
                    features=list(fitted._frontier_feature_names), measurement_identity_sha256=hashlib.sha256(
                        fitted._frontier_measurement_identity.encode()).hexdigest()))
            models[key] = model
            if facts['spec'].ep_agnostic:
                target_column = parts[key]['duration_target']
                durations = selected.groupby(features, dropna=False)[target_column].mean()
                counts = selected.groupby(features, dropna=False)['time_stats.' + operator + '.kernel_count'].mean()
                for feature_key, rows in selected.groupby(features):
                    expected_duration = float(durations.loc[feature_key])
                    expected_count = float(counts.loc[feature_key])
                    feature_key = feature_key if isinstance(feature_key, tuple) else (feature_key,)
                    feature_key = tuple(float(value) for value in feature_key)
                    assert model._frontier_exact_lookup[feature_key] == expected_duration
                    assert count._frontier_exact_lookup[feature_key] == expected_count
                    source_key_checks.append(dict(operator=operator, layer=key[1], gathered_width=key[2],
                        features=dict(zip(features, feature_key)), duration_target=target_column,
                        exact_ms=expected_duration, exact_count=expected_count))
    copied_cache = read(ROOT / 'candidate02/cache_sources.json')
    cache_copy_checks = []
    for row in copied_cache:
        assert digest(row['path']) == row['sha256']
        source_bytes = Path(row['path']).read_bytes()
        candidate_bytes = Path(row['copy']).read_bytes()
        original, copied = pickle.loads(source_bytes), pickle.loads(candidate_bytes)
        assert set(vars(original)) == set(vars(copied))
        changed = []
        for name in vars(original):
            left, right = getattr(original, name), getattr(copied, name)
            if pickle.dumps(left) != pickle.dumps(right):
                changed.append(name)
                assert name == '_frontier_kernel_count_model'
                assert set(vars(left)) == set(vars(right))
                assert all(pickle.dumps(getattr(left, attribute)) == pickle.dumps(getattr(right, attribute))
                    for attribute in vars(left))
        cache_copy_checks.append(dict(source=row['path'], candidate=row['copy'], source_sha256=row['sha256'],
            candidate_sha256=digest(row['copy']), bytes_identical=source_bytes == candidate_bytes,
            independently_serialized_attributes_equal=True, differing_embedded_object_serialization=changed,
            existing_pair_rebinding_writer='prediction_family_trainers.py:1698-1708'))
    old_query_path = TASK / 'evidence/d31_gate_physical_20261031_01/support_entry03/h200_64/missing_queries.jsonl.gz'
    exact_queries = []
    with gzip.open(old_query_path, 'rt') as stream:
        for line in stream:
            row = json.loads(line)
            if row['role'] != 'PREFILL' or row['method'] != 'CUDA_EVENT':
                continue
            assert row['scope'] == 'source_local' and (row['source_physical_rows'], row['source_live_rows']) == (1, 0)
            matching = [key for key in parts if key[:3] == (row['operator'], row['moe_layer_ids'],
                row['gathered_physical_rows']) and canonical(json.loads(key[3])) == canonical(row['native_binding'])]
            assert len(matching) == 1
            key = matching[0]
            result = dict(original_query=row, candidate_supported=False, prediction_error=parts[key].get('error'))
            if key in models:
                model = models[key]
                identity = json.loads(model._frontier_measurement_identity)
                if 'gating_runtime_context' in identity:
                    assert identity['gating_runtime_context'] == row['gating_context']
                features = moe_source_local_features(row['operator'], physical_rows=row['source_physical_rows'],
                    live_rows=row['source_live_rows'])
                if 'live_routing_token_count' in model._frontier_feature_names:
                    features['live_routing_token_count'] = row['source_live_rows']
                model._frontier_moe_curve_support.validate(model, features,
                    gathered_width=row['gathered_physical_rows'], all_dummy=row['all_dummy'])
                lookup = tuple(float(features[name]) for name in model._frontier_feature_names)
                result.update(candidate_supported=True, prediction_error=None,
                    exact_ms=model._frontier_exact_lookup[lookup],
                    exact_count=model._frontier_kernel_count_model._frontier_exact_lookup[lookup],
                    model_hash=model._frontier_model_hash, features=features)
            exact_queries.append(result)
    assert len(exact_queries) == 60
    samephysical = []
    for key, model in models.items():
        if key[0] != 'moe_gating_linear':
            continue
        assert tuple(model._frontier_feature_names) == ('num_tokens', 'live_routing_token_count')
        assert (1., 0.) in model._frontier_exact_lookup
        try:
            model._frontier_moe_curve_support.validate(model, dict(num_tokens=1., live_routing_token_count=1.),
                gathered_width=key[2], all_dummy=False)
        except ValueError as error:
            assert str(error) == 'MoE source-local curve requires an exact physical/live measured key'
            samephysical.append(dict(layer=key[1], idle_features=[1, 0], idle_ms=model._frontier_exact_lookup[(1., 0.)],
                active_features=[1, 1], active_query='REJECTED_NOT_MEASURED', reason=str(error)))
        else:
            raise AssertionError('Unmeasured same-physical active query aliased to an idle price')
    with (ROOT / 'analysis02/heldout_predictions.csv').open(newline='') as stream:
        original_predictions = list(csv.DictReader(stream))
    with (ROOT / 'candidate02/heldout_predictions.csv').open(newline='') as stream:
        predictions = list(csv.DictReader(stream))
    predictive_fields = {'domain_membership', 'prediction_error', 'predicted_ms', 'predicted_kernel_count',
        'exact_feature_lookup', 'exact_ordered_counts', 'launch_kind', 'absolute_error_ms', 'relative_error',
        'kernel_count_absolute_error', 'kernel_count_relative_error'}
    assert len(predictions) == len(original_predictions)
    for original, predicted in zip(original_predictions, predictions):
        assert {key: value for key, value in original.items() if key not in predictive_fields} == {
            key: value for key, value in predicted.items() if key not in predictive_fields}
        if predicted['domain_membership'] == 'inside':
            absolute, relative = errors(float(predicted['actual_ms']), float(predicted['predicted_ms']))
            assert float(predicted['absolute_error_ms']) == absolute
            assert (predicted['relative_error'] == '' if relative is None else float(predicted['relative_error']) == relative)
    pair_ids = sorted(case.inputs)
    assert len(pair_ids) == 2
    def positions(item):
        return Counter(position for source in item.source_frames
            for start, length in zip(source.context_lens, source.query_lens)
            for position in range(start, start + length))
    assert positions(case.inputs[pair_ids[0]]) == positions(case.inputs[pair_ids[1]])
    pair_predictions = []
    for row in predictions:
        numeric = dict(row)
        for name in ('actual_ms', 'predicted_ms', 'actual_kernel_count', 'predicted_kernel_count'):
            if numeric.get(name) not in (None, ''):
                numeric[name] = float(numeric[name])
            else:
                numeric.pop(name, None)
        pair_predictions.append(numeric)
    pair_frame = pd.DataFrame(compare_heldout_pairs(pair_predictions, [pair_ids]))
    pair_frame.to_csv(ROOT / 'heldout_pairs02.csv', index=False)
    per_operator = []
    for split in ('train', 'heldout'):
        for operator in sorted({row['operator'] for row in quality_checks}):
            rows = [row for row in quality_checks if row['split'] == split and row['operator'] == operator]
            per_operator.append(dict(split=split, operator=operator, total=len(rows),
                admitted=sum(row['admitted'] for row in rows), rejected=sum(not row['admitted'] for row in rows),
                cv_branch=sum(row['admission'] == 'cv' for row in rows),
                single_kernel_std_branch=sum(row['admission'] == 'single_kernel_std' for row in rows),
                raw_admitted=sum(row['raw_admitted'] for row in rows),
                maximum_std_ms=max(row['actual_std_ms'] for row in rows), maximum_cv=max(row['cv'] for row in rows)))
    numerical = []
    for operator in sorted({row['operator'] for row in predictions}):
        rows = [row for row in predictions if row['operator'] == operator]
        supported = [row for row in rows if row['domain_membership'] == 'inside']
        qualified_supported = [row for row in supported if row['observation_admitted'] == 'True']
        worst = max(qualified_supported, key=lambda row: float(row['relative_error']), default=None)
        numerical.append(dict(operator=operator, heldout=len(rows), qualified=sum(row['observation_admitted'] == 'True' for row in rows),
            supported=len(supported), qualified_supported=len(qualified_supported),
            qualified_within_10_percent=sum(float(row['relative_error']) <= .10 for row in qualified_supported),
            maximum_qualified_relative_error=None if worst is None else float(worst['relative_error']),
            worst_qualified_observation=worst,
            unsupported_reasons=dict(Counter(row['prediction_error'] for row in rows if row['domain_membership'] != 'inside'))))
    result = dict(status='PASS', task_id='D31.11a-native-qualification-h20064-02',
        versions=dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__),
        quality_policy=policy, native_physical_cells=len(proof), native_operator_statistics=len(native_checks),
        native_statistics_exactly_recomputed=True, traces_bound_to_primary_cloud_sha_receipt=len(traces),
        cloud_root=cloud['cloud_root'], cloud_access_performed=False,
        quality_observations=len(quality_checks), per_operator_admission=per_operator,
        export_frames=read(ROOT / 'frame_admission02.json'), source_key_checks=source_key_checks,
        train_ids=sorted(train_ids), heldout_ids=sorted(case.inputs), heldout_training_rows=0,
        exact_former_query_evidence=str(old_query_path), exact_former_query_evidence_sha256=digest(old_query_path),
        exact_former_cause_a_queries=len(exact_queries), exact_former_supported=sum(row['candidate_supported'] for row in exact_queries),
        exact_former_unique_keys=len({(row['original_query']['operator'], row['original_query']['moe_layer_ids']) for row in exact_queries}),
        samephysical_gate_checks=samephysical, samephysical_active_native_measurement_available=False,
        fitted_partitions=sum(part['fitted'] for part in parts.values()), available_partitions=len(parts),
        duration_count_cache_checks=len(cache_checks), seed_cache_files=len(copied_cache),
        unchanged_seed_cache_files=sum(row['bytes_identical'] for row in cache_copy_checks),
        unchanged_seed_cache_state_files=len(cache_copy_checks),
        reused_exact_candidate_partitions=sum(part.get('reused_exact_cache', False) for part in parts.values()),
        heldout_rows=len(predictions), numerical=numerical, price_publication=False, runtime_started=False,
        heldout_pair_ids=pair_ids, heldout_pair_rows=len(pair_frame), heldout_pair_global_positions_preserved=True,
        canonical_position_schedule_coverage=False, numerical_acceptance='PENDING_PRIMARY_AND_ANALYZER',
        finished_at_utc=datetime.now(timezone.utc).isoformat())
    for name, content in (('native_statistics02.json', native_checks), ('exact_quality_branches02.json', quality_checks),
        ('cache_identity02.json', cache_checks), ('cache_copy_state02.json', cache_copy_checks),
        ('exact_former_cause_a_support02.json', exact_queries), ('audit_summary02.json', result)):
        save(ROOT / name, content)
        shutil.copyfile(ROOT / name, EVIDENCE / name)
    for name in ('collection.json', 'frame_admission02.json', 'export_identity02.json', 'heldout_pairs02.csv',
        'source_blobs02.json', 'run_workflow02.py', 'audit_outputs02.py'):
        shutil.copyfile(ROOT / name, EVIDENCE / name)
    for directory, names in (('analysis02', ('summary.json', 'observations.csv', 'heldout_predictions.csv')),
        ('candidate02', ('summary.json', 'cache_sources.json', 'heldout_predictions.csv'))):
        destination = EVIDENCE / directory
        destination.mkdir(exist_ok=False)
        for name in names:
            source = ROOT / directory / name
            if name.endswith('.csv'):
                with source.open('rb') as stream, gzip.open(destination / (name + '.gz'), 'wb') as output:
                    shutil.copyfileobj(stream, output)
            else:
                shutil.copyfile(source, destination / name)
    for suffix in ('receipt.json', 'consumer.json'):
        source = ROOT / 'qualified/h200_64/prefill' / ('moe.csv.' + suffix)
        shutil.copyfile(source, EVIDENCE / source.name)
    execution = dict(status='PASS', command=sys.orig_argv, cwd=os.getcwd(),
        environment={name: os.environ.get(name) for name in ('PYTHONPATH', 'TMPDIR', 'OMP_NUM_THREADS',
            'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')},
        virtual_memory_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0], started_at_utc=started_at,
        finished_at_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.monotonic() - started)
    save(ROOT / 'audit_execution02.json', execution)
    shutil.copyfile(ROOT / 'audit_execution02.json', EVIDENCE / 'audit_execution02.json')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
