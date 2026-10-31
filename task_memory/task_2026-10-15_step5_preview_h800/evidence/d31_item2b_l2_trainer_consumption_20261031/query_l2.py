"""Reuse isolated caches through unchanged training and Step operator queries."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import traceback

import pandas as pd
from frontier.config import MetricsConfig, RandomForrestExecutionTimePredictorConfig, ReplicaConfig
from frontier.execution_time_predictor.kernel_gap import read_kernel_gap_ms
from frontier.execution_time_predictor.prediction_model_identity import _add_layer_contract_to_training_context, _layer_contract_kwargs
from frontier.execution_time_predictor.shared_prediction_model_manager import ExecutionTimePredictionModelManager
from frontier.execution_time_predictor.step5_cost import step5_layer_metadata
from frontier.types import ClusterType, MeasurementType
from tests.integration.step5_pd.moe_curve_coverage import CurveCoveragePredictor

INPUT = Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01/l2_candidates01')
SCRATCH = Path('/data/ycfeng/tmp/d31_l2_trainer_consumption_20261031_01')
OPTIONS = Path('/data/ycfeng/tmp/step5_d31_profiles_20261026/merged04/predictor_options.json')


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=str) + '\n')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    width_inventory = json.loads((INPUT / 'observed_source_widths.json').read_text())
    options = json.loads(OPTIONS.read_text())
    before = {str(path): digest(path) for path in [OPTIONS, Path(options['kernel_gap_input_file']),
        INPUT / 'observations.json', INPUT / 'observed_source_widths.json', INPUT / 'selection.json',
        *[Path(row['candidate_path']) for row in json.loads((INPUT / 'selection.json').read_text())['files']]]}
    replay, queries, partitions, cache_preservation = [], [], [], []
    models = {}
    for role_name, method_name in [('PREFILL', 'CUDA_EVENT'), ('PREFILL', 'KERNEL_ONLY'), ('DECODE', 'KERNEL_ONLY')]:
        role, method = ClusterType[role_name], MeasurementType[method_name]
        family = SCRATCH / f'{role_name}_{method_name}'
        filename = 'linear_op.csv' if method is MeasurementType.CUDA_EVENT else 'linear_op_kernel_only.csv'
        path = INPUT / role_name.lower() / filename
        config = RandomForrestExecutionTimePredictorConfig(
            num_estimators=[250], max_depth=[8], min_samples_split=[2],
            k_fold_cv_splits=2, num_training_job_threads=1, enable_dummy_mode=False,
            linear_op_input_file=str(INPUT / role_name.lower() / 'linear_op.csv'),
            linear_op_kernel_only_input_file=str(INPUT / role_name.lower() / 'linear_op_kernel_only.csv'))
        replica = ReplicaConfig(model_name='stepfun-ai/Step-5-Preview', device='h200',
            attn_tensor_parallel_size=8, attn_dp=2, moe_tensor_parallel_size=1, moe_expert_parallel_size=16)
        manager = ExecutionTimePredictionModelManager({}, MetricsConfig(
            cache_dir=str(family / 'cache'), output_dir=str(family), write_metrics=False))
        manager._active_measurement_type = method
        manager._all_dummy_mode = False
        context = dict(cluster_type=str(role), device=replica.device, model_name=replica.model_name,
            tensor_parallel_size=1, is_moe_model=True, model_arch=replica.model_config.get_model_arch(),
            model_architecture_profile='step5', use_qk_norm=bool(replica.model_config.use_qk_norm),
            step5_generic_compute=replica.model_config, input_file=str(path))
        dense_contract = manager._resolve_typed_layer_contract('mlp_up_proj', role, replica, is_moe_model=False)
        shared_contract = manager._resolve_typed_layer_contract('share_expert_up_proj', role, replica, is_moe_model=True)
        frames = dict(nonlayer=manager._load_linear_op_df(str(path), 1),
            dense=manager._load_linear_op_df(str(path), 8, **_layer_contract_kwargs(dense_contract, operator_name='mlp_up_proj')),
            shared=manager._load_linear_op_df(str(path), 8, **_layer_contract_kwargs(shared_contract, operator_name='share_expert_up_proj')))
        original_fits = json.loads((family / 'fits.json').read_text())
        expected_hashes = {item['model_name']: item['model_hash'] for item in original_fits}
        hashes_before = {str(p): digest(p) for p in (family / 'cache').glob('*.pkl')}
        def profile(frame, event, arg):
            if frame.f_code.co_name == '_fit_single_model' and frame.f_code.co_filename.endswith('/prediction_family_trainers.py') and event == 'return' and isinstance(arg, tuple):
                local = frame.f_locals
                name = local['model_name']
                replay.append(dict(role=role_name, method=method_name, model_name=name,
                    expected_hash=expected_hashes[name], actual_hash=arg[0]._frontier_model_hash,
                    cache_hit=local.get('cached_model') is not None))
        sys.setprofile(profile)
        try:
            for fit in original_fits:
                name = fit['model_name']
                if name.endswith('_kernel_count'):
                    continue
                selected_context, contract = context, None
                if name.startswith('mlp_'):
                    selected_frame = frames['dense']
                    contract = dense_contract
                    selected_context = _add_layer_contract_to_training_context(
                        {**context, 'is_moe_model': False, 'tensor_parallel_size': 8}, contract)
                elif name.startswith('share_expert_'):
                    selected_frame = frames['shared']
                    contract = shared_contract
                    selected_context = _add_layer_contract_to_training_context(
                        {**context, 'tensor_parallel_size': 8}, contract)
                else:
                    selected_frame = frames['nonlayer']
                model = manager._train_single_model(name, selected_frame, ['num_tokens'],
                    f'time_stats.{name}.median', config, training_context=selected_context,
                    **_layer_contract_kwargs(contract))
                models[(role_name, method_name, name)] = model
        finally:
            sys.setprofile(None)
        this_replay = [item for item in replay if item['role'] == role_name and item['method'] == method_name]
        if len(this_replay) != len(original_fits) or any(not item['cache_hit'] or item['expected_hash'] != item['actual_hash'] for item in this_replay):
            save(SCRATCH / 'cache_replay.json', replay)
            raise ValueError('Cache replay changed fit identity or did not use every isolated cache')
        hashes_after = {str(p): digest(p) for p in (family / 'cache').glob('*.pkl')}
        if hashes_after != hashes_before:
            raise ValueError('Cache replay rewrote an isolated fitted artifact')
        cache_preservation.append(dict(role=role_name, method=method_name, unchanged=True,
            before=hashes_before, after=hashes_after))
        predictor = CurveCoveragePredictor(replica, role, config, manager)
        predictor._active_measurement_type = method
        predictor._runtime_cache = defaultdict(lambda: defaultdict(dict))
        predictor._predictions = {}
        predictor._kernel_count_scopes = []
        predictor._kernel_gap_ms = read_kernel_gap_ms(options['kernel_gap_input_file'], 8)
        predictor._step5_ffn_costs = {}
        routed = replica.model_config.get_moe_layer_ids()
        dense_layer = next(layer for layer in range(replica.model_config.num_layers) if layer not in routed)
        for item in width_inventory['rows']:
            if item['role'] != role_name or item['method'] != method_name:
                continue
            name = item['operator']
            model = models.get((role_name, method_name, name))
            layer = (replica.model_config.num_layers - 1 if name == 'final_residual' else
                routed[0] if name.startswith('share_expert_') or name in ['post_attention_layernorm', 'step5_ffn_merge'] else dense_layer)
            predictor._step5_layer_metadata = step5_layer_metadata(predictor, layer)
            results = []
            for width in item['source_widths_required']:
                record = dict(role=role_name, method=method_name, operator=name,
                    num_tokens=width, global_layer_id=layer,
                    candidate_exact_observation=width in item['qualified_source_widths'])
                try:
                    value = predictor._predict_step5_ffn_operator(name, {'num_tokens': width})
                    cost = predictor._step5_ffn_costs[name]
                    record.update(status='PASS', duration_ms=float(value),
                        kernel_count=cost['kernel_count'], exact_lookup=cost['exact_lookup'],
                        model_hash=cost['duration_model_hash'], count_model_hash=cost['kernel_count_model_hash'],
                        fitted_widths=sorted(key[0] for key in model._frontier_exact_lookup),
                        feature_bounds=model._frontier_feature_bounds,
                        measurement_identity=json.loads(model._frontier_measurement_identity))
                    if record['kernel_count'] is not None:
                        record['kernel_count_integral'] = record['kernel_count'] == int(record['kernel_count'])
                except Exception:
                    error = traceback.format_exc()
                    error_path = family / f'query_error_{name}_{width}.txt'
                    error_path.write_text(error)
                    record.update(status='FAIL', error_path=str(error_path), traceback=error,
                        fitted_widths=[] if model is None else sorted(key[0] for key in model._frontier_exact_lookup))
                results.append(record)
                queries.append(record)
            partitions.append(dict(role=role_name, method=method_name, operator=name,
                required_widths=item['source_widths_required'],
                passed_widths=[r['num_tokens'] for r in results if r['status'] == 'PASS'],
                rejected_widths=[r['num_tokens'] for r in results if r['status'] == 'FAIL'],
                exact_widths=[r['num_tokens'] for r in results if r.get('exact_lookup')],
                estimated_widths=[r['num_tokens'] for r in results if r['status'] == 'PASS' and not r['exact_lookup']],
                fitted_widths=[] if model is None else sorted(key[0] for key in model._frontier_exact_lookup)))
            save(SCRATCH / 'queries.json', queries)
            save(SCRATCH / 'width_readiness.json', partitions)
    after = {p: digest(p) for p in before}
    if after != before:
        raise ValueError('Readiness validation modified a protected input')
    save(SCRATCH / 'cache_replay.json', replay)
    save(SCRATCH / 'cache_replay_preservation.json', cache_preservation)
    save(SCRATCH / 'query_input_preservation.json', dict(before=before, after=after, unchanged=True))
    summary = dict(query_count=len(queries), passed=sum(r['status']=='PASS' for r in queries),
        rejected=sum(r['status']=='FAIL' for r in queries), exact=sum(r.get('exact_lookup',False) for r in queries),
        estimated=sum(r['status']=='PASS' and not r['exact_lookup'] for r in queries),
        cache_hits=len(replay), no_refits=all(r['cache_hit'] for r in replay),
        full_stage_execution=False, canonical_position_schedule=False,
        numerical_accuracy_verified=False, publication=False, routing_switch=False,
        kernel_gap_input=options['kernel_gap_input_file'], input_preserved=True)
    save(SCRATCH / 'query_summary.json', summary)
    print(json.dumps(summary,indent=2),flush=True)

if __name__ == '__main__':
    main()
