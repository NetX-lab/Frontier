"""Fit qualified MoE frames and retain every original heldout observation."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pickle
import shutil
from types import SimpleNamespace

import pandas as pd

from frontier.config import MetricsConfig, RandomForrestExecutionTimePredictorConfig, ReplicaConfig
from frontier.execution_time_predictor.moe_dataset_training import (
    position_moe_operator_facts, select_moe_operator_features,
)
from frontier.execution_time_predictor.prediction_model_identity import _serialize_selected_layer_cache_identity
from frontier.execution_time_predictor.shared_prediction_model_manager import ExecutionTimePredictionModelManager
from frontier.execution_time_predictor.step5 import step5_operator_training_rows
from frontier.execution_time_predictor.step5_moe_pricing import step5_moe_duration_statistic
from frontier.moe_gating_runtime import get_moe_gating_prediction_model_name
from frontier.moe_load_imbalance import (
    moe_operator_curve_features, moe_source_local_features,
)
from frontier.moe_routing_runtime import filter_moe_operator_rows
from frontier.operators.families import get_moe_profiling_operators
from frontier.profiling.moe.inputs import read_routing_profile_inputs
from frontier.types import ClusterType, MeasurementType
from tests.integration.step5_pd.frontier_workload import DEVICES, MODEL
from tests.integration.step5_pd.moe_curve_analysis import (
    cell_keys, errors, observation_quality, pricing_declaration, query_model,
)
from tests.integration.step5_pd.moe_curve_coverage import source_counts


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def partition_key(row):
    return (row['operator'], row['moe_layer_ids'], int(row['gathered_physical_rows']), row['native_binding'])


class PairingError(ValueError):
    """An original observation cannot be paired with the selected model."""


def measurement_identity(model):
    value = getattr(model, '_frontier_measurement_identity', None)
    if value is None:
        raise PairingError('Model measurement identity is missing')
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError) as error:
        raise PairingError('Model measurement identity is invalid') from error


def partition_origin(case, key):
    return case.partition_origins.get(key, case)


def original_generations(case):
    return list({origin.analysis: origin for origin in case.partition_origins.values()}.values()) or [case]


def paired_partition(case, key):
    if key not in case.parts:
        raise PairingError('Original measurement partition is missing')
    if key in case.pairing_errors:
        raise PairingError(case.pairing_errors[key])
    return case.parts[key]


def heldout_binding(case, row):
    key = partition_key(row)
    paired_partition(case, key)
    if row['method'] != case.method.value:
        raise PairingError('Original measurement method differs')
    item = partition_origin(case, key).inputs.get(row['moe_input_id'])
    if item is None:
        raise PairingError('Original frozen heldout input is missing')
    if item.gathered_physical_rows != int(row['gathered_physical_rows']):
        raise PairingError('Original heldout physical width differs')
    if len(item.source_frames) != case.replica.attn_dp:
        raise PairingError('Original heldout source topology differs')
    lane = int(row['moe_source_lane_id'])
    if not 0 <= lane < len(item.source_frames) or item.source_frames[lane].source_lane_id != lane:
        raise PairingError('Original heldout source lane differs')
    if row['moe_frame_scope'] == 'dp_gathered':
        rank_value = float(row['moe_ep_rank'])
        if (not rank_value.is_integer() or not 0 <= rank_value < case.replica.moe_expert_parallel_size
                or int(rank_value) // case.replica.attn_tensor_parallel_size != lane):
            raise PairingError('Original heldout expert rank differs')
    elif row['moe_frame_scope'] != 'source_local' or row['moe_ep_rank']:
        raise PairingError('Original heldout physical scope differs')
    return item, item.source_frames[lane]


def load_generation(analysis, case_name, role, method):
    collection = read(analysis.parent / 'collection.json')
    command = collection['analysis_command']
    assert collection['status'] == 'ANALYSIS_COMPLETE'
    assert command[command.index('--role') + 1] == role
    inputs_path = Path(command[command.index('--heldout-inputs') + 1])
    train_path = Path(command[command.index('--train-inputs') + 1])
    inputs = {x.moe_input_id: x for x in read_routing_profile_inputs(inputs_path)}
    train_ids = {x.moe_input_id for x in read_routing_profile_inputs(train_path)}
    assert not train_ids & set(inputs)
    original = read(analysis / 'summary.json')
    if 'quality_policy' not in original:
        raise ValueError('Analysis summary is missing quality_policy; regenerate the analysis receipt')
    parts = {partition_key(p): p for p in original['partitions']}
    assert len(parts) == len(original['partitions'])
    assert original['measurement_methods'] == [method]
    with (analysis / 'heldout_predictions.csv').open(newline='') as stream:
        observations = list(csv.DictReader(stream))
    assert len(observations) == original['heldout_predictions']
    device, network = DEVICES['H200']
    dp = 2 if case_name == 'h200_32' else 4
    replica = ReplicaConfig(model_name=MODEL, device=device, network_device=network,
        attn_tensor_parallel_size=8, attn_dp=dp, moe_tensor_parallel_size=1,
        moe_expert_parallel_size=8 * dp, moe_routing_distribution_type='position_cyclic',
        moe_all2all_backend='allgather_reducescatter')
    config = RandomForrestExecutionTimePredictorConfig(**read(command[command.index('--predictor-options') + 1]))
    seen = set()
    for row in observations:
        lane = int(row['moe_source_lane_id'])
        key = (partition_key(row), row['moe_input_id'], row['moe_frame_scope'], lane, row['moe_ep_rank'])
        assert key not in seen
        seen.add(key)
        assert row['observation_admitted'] in {'True', 'False'}
        assert row['actual_ms'] and row['actual_kernel_count'] and row['observation_cv']
    return SimpleNamespace(analysis=analysis,
        collection=collection, config=config, replica=replica, inputs=inputs, train_ids=train_ids,
        quality_policy=original['quality_policy'],
        parts=parts, observations=observations, method=MeasurementType(method),
        role=ClusterType[role], counts={k: source_counts(v, replica) for k, v in inputs.items()},
        original_models={}, partition_origins={}, pairing_errors={})


def load_case(receipt_path):
    receipt = read(receipt_path)
    assert receipt['status'] == 'EXPORTED_FIELDS_VERIFIED'
    if 'quality_policy' not in receipt:
        raise ValueError('Qualified input receipt is missing quality_policy; regenerate the receipt')
    if 'manifest' in receipt:
        reference = receipt['manifest']
        assert digest(reference['path']) == reference['sha256']
        manifest = read(reference['path'])
        assert all(manifest[name] == receipt[name] for name in ('case', 'role', 'method', 'target'))
        if 'quality_policy' in manifest and manifest['quality_policy'] != receipt['quality_policy']:
            raise ValueError('Qualified input receipt quality_policy differs from the manifest')
        origins = {}
        for source in manifest['sources']:
            for name in ('collection', 'summary', 'observations', 'train_inputs', 'heldout_inputs', 'heldout_predictions'):
                ref = source[name]
                assert digest(ref['path']) == ref['sha256']
            origin = load_generation(Path(source['summary']['path']).parent,
                receipt['case'], receipt['role'], receipt['method'])
            assert origin.collection['run_id'] == source['generation']
            origins[source['name']] = origin
        first = next(iter(origins.values()))
        if any(origin.quality_policy != first.quality_policy for origin in origins.values()):
            raise ValueError('Cannot merge analysis generations with different quality_policy values')
        assert all(origin.config == first.config for origin in origins.values())
        case = SimpleNamespace(**vars(first))
        case.parts, case.partition_origins, case.original_models, case.pairing_errors = {}, {}, {}, {}
        expected_rows = 0
        for entry in manifest['partitions']:
            origin = origins[entry['source']]
            method, operator, layer, width = entry['key']
            key = (operator, layer, int(width), entry['native_binding'])
            assert method == receipt['method'] and key not in case.partition_origins
            case.partition_origins[key] = origin
            part = origin.parts.get(key)
            if part is not None:
                case.parts[key] = part
                if part.get('measurement_identity') != entry['measurement_identity']:
                    case.pairing_errors[key] = 'Original measurement identity differs from selected manifest origin'
            expected_rows += entry['heldout_rows']
        case.observations = [row for origin in origins.values() for row in origin.observations
            if case.partition_origins.get(partition_key(row)) is origin]
        assert len(case.observations) == expected_rows
        case.train_ids = set().union(*(origin.train_ids for origin in origins.values()))
        assert not case.train_ids & {row['moe_input_id'] for row in case.observations}
    else:
        assert digest(receipt['observations']) == receipt['observation_sha256']
        case = load_generation(Path(receipt['observations']).parent,
            receipt['case'], receipt['role'], receipt['method'])
        assert receipt['run_id'] == case.collection['run_id']
    if receipt['quality_policy'] != case.quality_policy:
        raise ValueError('Qualified input receipt quality_policy differs from the analysis policy')
    case.receipt, case.receipt_path = receipt, Path(receipt_path)
    return case


def original_model(case, key):
    part = paired_partition(case, key)
    if part.get('fitted') and not all(
            part.get(name) for name in ('measurement_identity', 'model_hash')):
        raise PairingError('Original measurement identity is missing')
    if not part['fitted']:
        return None
    if key not in case.original_models:
        path = partition_origin(case, key).analysis / case.method.value / 'cache' / f"{part['operator']}_{part['model_hash']}.pkl"
        if not path.is_file():
            raise PairingError('Original selected-layer identity carrier is missing')
        with path.open('rb') as stream:
            model = pickle.load(stream)
        if getattr(model, '_frontier_model_hash', None) != part['model_hash']:
            raise PairingError('Original model hash differs')
        if measurement_identity(model) != part['measurement_identity']:
            raise PairingError('Original model measurement identity is missing or different')
        target = part.get('duration_target', f"time_stats.{key[0]}.{part['measurement_identity'].get('duration_statistic', 'median')}")
        count = getattr(model, '_frontier_kernel_count_model', None)
        if (getattr(model, '_frontier_target_col', None) != target
                or getattr(count, '_frontier_target_col', None) != f'time_stats.{key[0]}.kernel_count'):
            raise PairingError('Original duration/count targets differ from the pricing declaration')
        if measurement_identity(count) != part['measurement_identity']:
            raise PairingError('Original duration/count measurement identities differ')
        if getattr(model, '_frontier_layer_cache_identity', None) is None:
            raise PairingError('Original selected-layer identity is missing')
        case.original_models[key] = model
    return case.original_models[key]


def candidate_identity(case, key):
    """Preserve the observation identity and its declared priced feature schema."""
    part = paired_partition(case, key)
    identity = dict(part['measurement_identity'])
    if key[0] == 'moe_gating_linear':
        columns = part.get('feature_columns', identity.get('feature_columns'))
        if columns is None:
            raise PairingError('Original gate pricing feature declaration is missing')
        columns = list(columns)
        if 'feature_columns' in identity and identity['feature_columns'] != columns:
            raise PairingError('Original gate feature binding conflicts with the candidate schema')
        identity['feature_columns'] = columns
    return identity


def validate_candidate_model(case, key, model):
    expected = candidate_identity(case, key)
    if measurement_identity(model) != expected:
        raise PairingError('Candidate measurement identity differs from the full original observation')
    part = paired_partition(case, key)
    columns = part.get('feature_columns', expected.get('feature_columns'))
    if columns is None:
        columns = original_model(case, key)._frontier_feature_names
    target = part.get('duration_target', f"time_stats.{key[0]}.{expected.get('duration_statistic', 'median')}")
    for fitted, declared_target in ((model, target), (getattr(model, '_frontier_kernel_count_model', None),
                                                   f'time_stats.{key[0]}.kernel_count')):
        if tuple(getattr(fitted, '_frontier_feature_names', ())) != tuple(columns):
            raise PairingError('Candidate model features differ from the pricing declaration')
        if measurement_identity(fitted) != expected:
            raise PairingError('Candidate duration/count identities differ')
        if getattr(fitted, '_frontier_target_col', None) != declared_target:
            raise PairingError('Candidate duration/count targets differ from the pricing declaration')


def heldout_query(case, row, model):
    item, source = heldout_binding(case, row)
    key = partition_key(row)
    old = original_model(case, key)
    if old is None:
        raise PairingError('Original selected-layer identity is unavailable')
    if getattr(model, '_frontier_layer_cache_identity', None) != old._frontier_layer_cache_identity:
        raise PairingError('Selected model layer identity differs from original observation')
    validate_candidate_model(case, key, model)
    identity = measurement_identity(model)
    if 'gating_runtime_context' in identity:
        if identity['gating_runtime_context'] != source.gating_runtime_context:
            raise PairingError('Original heldout gating context differs from model identity')
        name = get_moe_gating_prediction_model_name(row['operator'], requested_context=source.gating_runtime_context)
        if getattr(model, '_frontier_cache_model_name', row['operator']) != name:
            raise PairingError('Selected gating model name differs from original heldout context')
    counts = None
    if row['moe_frame_scope'] == 'source_local':
        spec = next(spec for spec in get_moe_profiling_operators() if spec.profiling_name() == row['operator'])
        statistic = step5_moe_duration_statistic(case.role, case.method, spec, source.live_rows)
        if statistic != 'median' and (identity.get('duration_statistic') != 'source_pricing_median'
                or identity.get('source_duration_statistics') != {
                    'idle': statistic, 'live': step5_moe_duration_statistic(case.role, case.method, spec, 1)}):
            raise PairingError('Idle source requires the declared paired device-activity pricing identity')
        features = moe_source_local_features(row['operator'],
            physical_rows=source.physical_rows, live_rows=source.live_rows)
        if 'live_routing_token_count' in model._frontier_feature_names:
            features['live_routing_token_count'] = source.live_rows
    else:
        rank = int(float(row['moe_ep_rank']))
        size = case.replica.total_expert_num // case.replica.moe_expert_parallel_size
        assert size * case.replica.moe_expert_parallel_size == case.replica.total_expert_num
        counts = tuple(partition_origin(case, key).counts[item.moe_input_id][index]
                       for index in range(rank * size, (rank + 1) * size))
        dimensions = model._frontier_moe_curve_support._dimensions
        assert dimensions['hidden_dim'] == case.replica.model_config.embedding_dim
        assert dimensions['router_topk'] == case.replica.router_topk
        features = moe_operator_curve_features(physical_rows=item.gathered_physical_rows,
            expert_token_counts=counts, hidden_dim=dimensions['hidden_dim'],
            expert_hidden_dim=dimensions['expert_hidden_dim'], router_topk=dimensions['router_topk'])
    if set(features) != set(model._frontier_feature_names):
        raise PairingError('Candidate model features differ from the original physical query')
    ordered_features = {name: float(features[name]) for name in model._frontier_feature_names}
    query = SimpleNamespace(moe_frame_scope=row['moe_frame_scope'],
        expert_token_counts=json.dumps(counts), routing_input=json.dumps(item.to_json()),
        gathered_physical_rows=item.gathered_physical_rows)
    return query_model(model, query, ordered_features)


def evaluate_heldout(case, parts, models):
    predictions = []
    prediction_fields = {'domain_membership', 'prediction_error', 'predicted_ms', 'predicted_kernel_count',
        'exact_feature_lookup', 'exact_ordered_counts', 'launch_kind', 'absolute_error_ms', 'relative_error',
        'kernel_count_absolute_error', 'kernel_count_relative_error'}
    for old_row in case.observations:
        row = {k: v for k, v in old_row.items() if k not in prediction_fields}
        key = partition_key(row)
        part = parts.get(key, {})
        row.update(domain_membership='unavailable', prediction_error=part.get('error'))
        try:
            heldout_binding(case, row)
            if part.get('pairing_error'):
                raise PairingError(part['pairing_error'])
            model = models.get(key)
            if model is not None:
                row.update(heldout_query(case, row, model), domain_membership='inside', prediction_error=None)
                row['absolute_error_ms'], row['relative_error'] = errors(float(row['actual_ms']), row['predicted_ms'])
                row['kernel_count_absolute_error'], row['kernel_count_relative_error'] = errors(
                    float(row['actual_kernel_count']), row['predicted_kernel_count'])
        except PairingError as error:
            row.update(domain_membership='unpaired', prediction_error=str(error))
        except ValueError as error:
            row.update(domain_membership='rejected', prediction_error=str(error))
        predictions.append(row)
    return predictions


def fit_case(case, output, training_jobs, seed_cache=None):
    if case.receipt.get('quality_policy') != case.quality_policy:
        raise ValueError('Qualified input receipt quality_policy differs from the analysis policy')
    output.mkdir(parents=True, exist_ok=False)
    target = Path(case.receipt['target'])
    assert digest(target) == case.receipt['target_sha256']
    frame = pd.read_csv(target, float_precision='round_trip')
    expected = {tuple(row[1:]) for row in case.receipt['retained_physical_cells']}
    assert len(frame) == len(expected) and set(cell_keys(frame)) == expected
    assert set(frame.moe_input_id) <= case.train_ids
    cache = output / case.method.value / 'cache'
    cache.mkdir(parents=True)
    seeded = []
    for origin in original_generations(case):
        for path in sorted((origin.analysis / case.method.value / 'cache').glob('*.pkl')):
            destination = cache / path.name
            assert not destination.exists(), 'Original generation cache filenames overlap'
            shutil.copyfile(path, destination)
            assert destination.stat().st_ino != path.stat().st_ino
            seeded.append(dict(path=str(path), sha256=digest(path), copy=str(destination)))
    if seed_cache is not None:
        for path in sorted(seed_cache.glob('*.pkl')):
            destination = cache / path.name
            if destination.exists():
                continue
            shutil.copyfile(path, destination)
            assert destination.stat().st_ino != path.stat().st_ino
            seeded.append(dict(path=str(path), sha256=digest(path), copy=str(destination)))
    (output / 'cache_sources.json').write_text(json.dumps(seeded, indent=2) + '\n')
    seeded_names = {Path(row['copy']).name for row in seeded}
    manager = ExecutionTimePredictionModelManager({}, MetricsConfig(
        cache_dir=str(cache), output_dir=str(output), write_metrics=False))
    manager._active_measurement_type = case.method
    manager._all_dummy_mode = False
    case.config.num_training_job_threads = training_jobs
    parts, models = {}, {}
    prepared = []
    for group in position_moe_operator_facts(frame, case.replica):
        for name, facts in group.items():
            part = dict(method=case.method.value, operator=facts['spec'].profiling_name(),
                        **facts['row_metadata'], fitted=False)
            key = partition_key(part)
            assert key not in parts
            parts[key] = part
            try:
                paired_partition(case, key)
            except PairingError as error:
                part.update(error=str(error), pairing_error=str(error))
                continue
            selected = filter_moe_operator_rows(frame, operator_facts=facts,
                requested_runtime_path='position_cyclic', source_name=str(target))
            context = dict(cluster_type=str(case.role), device=case.replica.device,
                model_name=case.replica.model_name, model_arch=case.replica.model_config.get_model_arch(),
                model_architecture_profile='step5', input_file=str(target), operator_facts=facts,
                step5_generic_compute=case.replica.model_config)
            selected, bound = step5_operator_training_rows(name, selected, context, case.method)[0]
            selected, features = select_moe_operator_features(name, selected, operator_facts=bound['operator_facts'])
            quality = observation_quality(selected, part['operator'], expected_samples=20,
                quality_policy=case.quality_policy, context=bound, measurement_type=case.method)
            assert all(q['admitted'] for q in quality)
            part.update(**pricing_declaration(part['operator'], bound),
                raw_rejected_train_rows=sum(not q['raw_admitted'] for q in quality))
            prepared.append((name, selected, bound, features, key, part))
    for name, selected, bound, features, key, part in prepared:
        facts = bound['operator_facts']
        try:
            old = original_model(case, key)
            if old is None or bound['measurement_identity'] != candidate_identity(case, key):
                raise PairingError('Original heldout measurement identity is unavailable or different')
            if old._frontier_layer_cache_identity != _serialize_selected_layer_cache_identity(facts['layer_contract']):
                raise PairingError('Original selected layer identity differs from the qualified input')
            model = manager._train_single_model(name, selected, features,
                part['duration_target'], case.config,
                training_context=bound, layer_contract=facts['layer_contract'])
            if getattr(model, '_frontier_layer_cache_identity', None) != old._frontier_layer_cache_identity:
                raise PairingError('New model selected-layer identity differs')
            validate_candidate_model(case, key, model)
            models[key] = model
            part.update(fitted=True, model_hash=model._frontier_model_hash,
                measurement_identity=json.loads(model._frontier_measurement_identity),
                admitted_train_rows=len(selected), training_input_ids=sorted(selected.moe_input_id.unique()),
                matches_original_model_hash=model._frontier_model_hash == old._frontier_model_hash,
                reused_exact_cache=(f'{name}_{model._frontier_model_hash}.pkl' in seeded_names
                    and f'{name}_kernel_count_{model._frontier_kernel_count_model._frontier_model_hash}.pkl'
                    in seeded_names))
        except PairingError as error:
            part.update(error=str(error), pairing_error=str(error))
        except ValueError as error:
            part['error'] = str(error)
        (output / 'fit_progress.json').write_text(json.dumps(dict(partitions=list(parts.values())), indent=2) + '\n')
        print('PARTITION', len(parts), part['operator'], part['gathered_physical_rows'], part['fitted'], flush=True)
    for key, old in case.parts.items():
        if key not in parts:
            parts[key] = {k: v for k, v in old.items() if k in
                {'method', 'operator', 'native_binding', 'moe_layer_ids', 'gathered_physical_rows', 'moe_prediction_coverage'}}
            parts[key].update(fitted=False, error='No jointly qualified training partition')
    predictions = evaluate_heldout(case, parts, models)
    columns = list(dict.fromkeys(k for row in predictions for k in row))
    with (output / 'heldout_predictions.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(predictions)
    qualified = [r for r in predictions if r['observation_admitted'] == 'True']
    supported = [r for r in qualified if r['domain_membership'] == 'inside']
    result = dict(status='COMPLETE', run_id=case.receipt.get('run_id'), case=case.receipt['case'],
        role=case.receipt['role'], method=case.method.value, input_sha256=case.receipt['target_sha256'],
        input_receipt=str(case.receipt_path), quality_policy=case.quality_policy,
        original_generations=[dict(analysis=str(origin.analysis),
            summary_sha256=digest(origin.analysis / 'summary.json'),
            heldout_sha256=digest(origin.analysis / 'heldout_predictions.csv'),
            collection_sha256=digest(origin.analysis.parent / 'collection.json'))
            for origin in original_generations(case)],
        partitions=list(parts.values()), heldout_rows=len(predictions), qualified_heldout_rows=len(qualified),
        unpaired_heldout_rows=sum(r['domain_membership'] == 'unpaired' for r in predictions),
        supported_qualified_heldout_rows=len(supported),
        maximum_qualified_relative_error=max((r['relative_error'] for r in supported), default=None),
        count_mismatches=sum(r['kernel_count_absolute_error'] != 0 for r in supported),
        original_quality_verdicts_reused=True, original_quality_reaudited=False,
        original_actual_fields_preserved=True, heldout_rows_promoted=0,
        canonical_position_schedule_coverage=False, price_publication=False,
        finished_at_utc=datetime.now(timezone.utc).isoformat())
    (output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'partitions'}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-receipt', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--training-jobs', type=int, required=True)
    parser.add_argument('--seed-cache', type=Path,
                        help='Completed qualified-model cache to copy for unchanged full-key reuse')
    args = parser.parse_args()
    if args.training_jobs < 1:
        parser.error('training-jobs must be positive')
    if args.seed_cache is not None and not args.seed_cache.is_dir():
        parser.error('seed-cache must be an existing completed model cache directory')
    fit_case(load_case(args.input_receipt), args.output_dir, args.training_jobs, args.seed_cache)


if __name__ == '__main__':
    main()
