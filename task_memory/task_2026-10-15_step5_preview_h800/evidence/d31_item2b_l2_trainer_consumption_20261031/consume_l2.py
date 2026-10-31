"""Exercise unchanged Step linear trainers with isolated CPU artifacts."""
from __future__ import annotations
import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import pickle
import sys
import time
import traceback

import pandas as pd
from frontier.config import MetricsConfig, RandomForrestExecutionTimePredictorConfig, ReplicaConfig
from frontier.execution_time_predictor.prediction_model_identity import _add_layer_contract_to_training_context, _layer_contract_kwargs
from frontier.execution_time_predictor.shared_prediction_model_manager import ExecutionTimePredictionModelManager
from frontier.execution_time_predictor.step5 import step5_operator_training_rows
from frontier.operators.families import SHARE_EXPERT_FAMILY, STEP5_FFN_FAMILY, get_family_profiling_names
from frontier.types import ClusterType, MeasurementType

REPO = Path('/data/ycfeng/Frontier/.worktrees/step5-preview')
INPUT = Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01/l2_candidates01')
SCRATCH = Path('/data/ycfeng/tmp/d31_l2_trainer_consumption_20261031_01')
BASE = Path('/data/ycfeng/tmp/step5_d31_profiles_20261026/merged04')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=str) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', choices=['PREFILL', 'DECODE'], required=True)
    parser.add_argument('--method', choices=['CUDA_EVENT', 'KERNEL_ONLY'], required=True)
    args = parser.parse_args()
    role, method = ClusterType[args.role], MeasurementType[args.method]
    if role is ClusterType.DECODE and method is MeasurementType.CUDA_EVENT:
        raise ValueError('DECODE CUDA_EVENT is explicitly deferred by the reviewed decision')
    output = SCRATCH / f'{args.role}_{args.method}'
    output.mkdir(exist_ok=False)
    filename = 'linear_op.csv' if method is MeasurementType.CUDA_EVENT else 'linear_op_kernel_only.csv'
    path = INPUT / args.role.lower() / filename
    config = RandomForrestExecutionTimePredictorConfig(
        num_estimators=[250], max_depth=[8], min_samples_split=[2],
        k_fold_cv_splits=2, num_training_job_threads=1, enable_dummy_mode=False,
        linear_op_input_file=str(INPUT / args.role.lower() / 'linear_op.csv'),
        linear_op_kernel_only_input_file=str(INPUT / args.role.lower() / 'linear_op_kernel_only.csv'),
    )
    save(output / 'predictor_config.json', asdict(config))
    replica = ReplicaConfig(model_name='stepfun-ai/Step-5-Preview', device='h200',
        attn_tensor_parallel_size=8, attn_dp=2, moe_tensor_parallel_size=1,
        moe_expert_parallel_size=16)
    provenance = json.loads((INPUT / 'selection.json').read_text())
    selected_file = next(item for item in provenance['files'] if item['candidate_path'] == str(path))
    protected = [path, Path(selected_file['source_path']), INPUT / 'selection.json',
        INPUT / 'observations.json', INPUT / 'observed_source_widths.json', BASE / filename,
        REPO / 'frontier/execution_time_predictor/prediction_family_trainers.py',
        REPO / 'frontier/execution_time_predictor/profiling_dataframe_loaders.py',
        REPO / 'frontier/execution_time_predictor/step5.py',
        REPO / 'frontier/execution_time_predictor/shared_prediction_model_manager.py',
        REPO / 'frontier/execution_time_predictor/prediction_model_registry.py']
    before = {str(p): digest(p) for p in protected}
    if before[str(path)] != selected_file['candidate_sha256']:
        raise ValueError('Persisted candidate checksum differs from its freeze')
    frame = pd.read_csv(path)
    ledger = [item for item in json.loads((INPUT / 'observations.json').read_text())
              if item['role'] == args.role and item['method'] == args.method and item['candidate']]
    fits, calls, errors, models = [], [], [], {}
    current = {'name': None}
    def profile(event_frame, event, arg):
        if event_frame.f_code.co_name != '_fit_single_model' or not event_frame.f_code.co_filename.endswith('/prediction_family_trainers.py'):
            return
        if event == 'return' and isinstance(arg, tuple) and len(arg) == 2:
            local = event_frame.f_locals
            model, precision = arg
            df = local['df']
            record = dict(call=current['name'], model_name=local['model_name'],
                target_col=local['target_col'], feature_cols=list(local['feature_cols']),
                consumed_indices=[int(i) for i in df.index],
                consumed_num_tokens=[int(i) for i in df.num_tokens],
                model_hash=model._frontier_model_hash, precision=precision,
                cache_file=str(output / 'cache' / f'{local["model_name"]}_{model._frontier_model_hash}.pkl'),
                measurement_identity=json.loads(model._frontier_measurement_identity),
                layer_identity=getattr(model, '_frontier_layer_cache_identity', None),
                exact_lookup=[dict(features=list(key), value=float(value))
                              for key, value in model._frontier_exact_lookup.items()],
                fitted_rows=len(local.get('fit_frame', df)),
                estimator_params=model.get_params(),
                cache_hit=local.get('cached_model') is not None,
                input_file=local['training_context'].get('input_file'))
            fits.append(record)
            models[local['model_name']] = model
            save(output / 'fits.json', fits)
    def invoke(name, function):
        current['name'] = name
        call = dict(name=name, status='running', started_monotonic=time.monotonic())
        calls.append(call)
        save(output / 'calls.json', calls)
        try:
            result = function()
            if isinstance(result, dict):
                models.update(result)
            call['status'] = 'PASS'
        except Exception:
            error = traceback.format_exc()
            error_path = output / f'error_{len(errors)+1:02d}.txt'
            error_path.write_text(error)
            errors.append(dict(call=name, traceback_path=str(error_path), traceback=error))
            call.update(status='FAIL', error_path=str(error_path))
            print(error, file=sys.stderr, flush=True)
        finally:
            call['elapsed_seconds'] = time.monotonic() - call.pop('started_monotonic')
            save(output / 'calls.json', calls)
            save(output / 'errors.json', errors)
    manager = None
    def initialize():
        nonlocal manager
        manager = ExecutionTimePredictionModelManager({}, MetricsConfig(
            cache_dir=str(output / 'cache'), output_dir=str(output), write_metrics=False))
        manager._active_measurement_type = method
        manager._all_dummy_mode = False
    invoke('isolated_empty_manager_initialization', initialize)
    if manager is None:
        raise RuntimeError('Isolated manager initialization failed; no fallback')
    context = dict(cluster_type=str(role), device=replica.device, model_name=replica.model_name,
        tensor_parallel_size=1, is_moe_model=True, model_arch=replica.model_config.get_model_arch(),
        model_architecture_profile='step5', use_qk_norm=bool(replica.model_config.use_qk_norm),
        step5_generic_compute=replica.model_config, input_file=str(path))
    sys.setprofile(profile)
    try:
        invoke('input_norm_and_optional_stage_family', lambda: manager._train_step5_input_layernorm_for_cluster(
            role, replica, config, str(path), set()))
        dense_contract = manager._resolve_typed_layer_contract('mlp_up_proj', role, replica, is_moe_model=False)
        dense_context = _add_layer_contract_to_training_context(
            {**context, 'is_moe_model': False, 'tensor_parallel_size': 8}, dense_contract)
        invoke('mixed_layer_dense_mlp_family', lambda: manager._train_dense_mlp_models_for_cluster(
            cluster_type=role, replica_config=replica, execution_time_predictor_config=config,
            linear_ops_file=str(path), ffn_signature=f'isolated_{args.role}_{args.method}',
            ffn_tp_key=8, training_context=dense_context, trained_model_signatures=set(),
            models=models, layer_contract=dense_contract))
        shared_names = list(get_family_profiling_names(SHARE_EXPERT_FAMILY))
        shared_contract = manager._resolve_typed_layer_contract(shared_names[0], role, replica, is_moe_model=True)
        shared_frame = manager._load_linear_op_df(str(path), 8,
            **_layer_contract_kwargs(shared_contract, operator_name=shared_names[0]))
        shared_context = _add_layer_contract_to_training_context(
            {**context, 'tensor_parallel_size': 8}, shared_contract)
        for name in shared_names:
            invoke(f'shared_family_{name}', lambda name=name: manager._train_single_model(
                name, shared_frame, ['num_tokens'], f'time_stats.{name}.median', config,
                training_context=shared_context, **_layer_contract_kwargs(shared_contract)))
        nonlayer_frame = manager._load_linear_op_df(str(path), 1)
        for name in ['post_attention_layernorm', *get_family_profiling_names(STEP5_FFN_FAMILY)]:
            invoke(f'nonlayer_{name}', lambda name=name: manager._train_single_model(
                name, nonlayer_frame, ['num_tokens'], f'time_stats.{name}.median', config,
                training_context=context))
    finally:
        sys.setprofile(None)
    dispositions = []
    for item in ledger:
        duration = [fit for fit in fits if fit['model_name'] == item['operator'] and item['row_index'] in fit['consumed_indices']]
        counts = [fit for fit in fits if fit['model_name'] == item['operator'] + '_kernel_count' and item['row_index'] in fit['consumed_indices']]
        consumed = bool(duration) and (method is MeasurementType.CUDA_EVENT or bool(counts))
        dispositions.append({**item, 'disposition': 'consumed_duration_and_required_count' if consumed else 'not_consumed',
            'duration_models': [fit['model_hash'] for fit in duration], 'count_models': [fit['model_hash'] for fit in counts]})
    save(output / 'observations.json', dispositions)
    receipts = []
    for fit in fits:
        cache = Path(fit['cache_file'])
        with cache.open('rb') as stream:
            persisted = pickle.load(stream)
        identity_equal = json.loads(persisted._frontier_measurement_identity) == fit['measurement_identity']
        exact_equal = persisted._frontier_exact_lookup == models[fit['model_name']]._frontier_exact_lookup
        if not identity_equal or not exact_equal or persisted._frontier_model_hash != fit['model_hash']:
            raise ValueError('Isolated persisted model differs from the actual fit')
        receipts.append(dict(path=str(cache), sha256=digest(cache), bytes=cache.stat().st_size,
            model_hash=persisted._frontier_model_hash, identity_equal=identity_equal, exact_lookup_equal=exact_equal))
    save(output / 'cache_receipts.json', receipts)
    base_frame = pd.read_csv(BASE / filename)
    compatibility = []
    for name in ['measurement_type', 'model_architecture_profile', 'profiling_precision',
                 'quant_signature', 'runtime_stack_signature', 'evidence_kind']:
        left = sorted(base_frame[name].unique().tolist())
        right = sorted(frame[name].unique().tolist())
        compatibility.append(dict(field=name, identical=left == right,
            base_value_sha256=[hashlib.sha256(v.encode()).hexdigest() for v in left],
            candidate_value_sha256=[hashlib.sha256(v.encode()).hexdigest() for v in right]))
    # Exercise the unchanged selector on an actual matching base/candidate norm row.
    # Its error determines compatibility; no values or contracts are relabelled.
    base_row = base_frame.loc[base_frame['time_stats.input_layernorm.median'].notna()].iloc[[0]]
    candidate_row = frame.loc[frame['time_stats.input_layernorm.median'].notna()].iloc[[0]]
    mixed = pd.concat([base_row, candidate_row], ignore_index=True)
    try:
        step5_operator_training_rows('input_layernorm', mixed, context, method)
        base_verdict = 'selector_accepted'
        base_error = None
    except Exception:
        base_verdict = 'selector_rejected'
        base_error = traceback.format_exc()
        (output / 'base_compatibility_error.txt').write_text(base_error)
    save(output / 'base_compatibility.json', dict(base_path=str(BASE / filename),
        candidate_path=str(path), comparisons=compatibility, selector_verdict=base_verdict,
        traceback=base_error, base_rows_in_fit=0,
        reason='Existing single-row branch needs no extra cross-validation rows; incompatible base is excluded.'))
    after = {str(p): digest(p) for p in protected}
    if after != before:
        raise ValueError('A protected input or trainer source changed during this invocation')
    save(output / 'input_preservation.json', dict(before=before, after=after, unchanged=before == after))
    summary = dict(role=args.role, method=args.method, observations=len(ledger),
        consumed=sum(item['disposition'] == 'consumed_duration_and_required_count' for item in dispositions),
        not_consumed=sum(item['disposition'] != 'consumed_duration_and_required_count' for item in dispositions),
        duration_fits=sum(not fit['model_name'].endswith('_kernel_count') for fit in fits),
        count_fits=sum(fit['model_name'].endswith('_kernel_count') for fit in fits),
        calls=calls, errors=errors, input_preserved=before == after,
        base_verdict=base_verdict, publication=False, routing_switch=False,
        full_manager_initialization_exercised=False, python=sys.version,
        versions={name: importlib.metadata.version(name) for name in ['pandas', 'numpy', 'scikit-learn', 'scipy']})
    save(output / 'summary.json', summary)
    print(json.dumps({key: summary[key] for key in ['role', 'method', 'observations', 'consumed', 'not_consumed', 'duration_fits', 'count_fits', 'base_verdict']}, indent=2), flush=True)

if __name__ == '__main__':
    main()
