"""The three dense attention training entries share timing rows and cache files."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor

from tests.unit.predictor_cache_fixtures import trained_costs

from frontier.config import ReplicaConfig
from frontier.execution_time_predictor.per_unit_times import PerUnitTimeRegressor, PredictionUndefined
from frontier.execution_time_predictor.shared_prediction_model_manager import ExecutionTimePredictionModelManager as Manager
from frontier.execution_time_predictor.sklearn_execution_time_predictor import SklearnExecutionTimePredictor
from frontier.training.attention_trainer import AttentionTrainer
from frontier.types import ClusterType, MeasurementType
from tests.helpers.provenance_fixtures import stage_existing_test_files

ROOT = Path(__file__).resolve().parents[2] / 'data/profiling/vllm/v0.10.2/compute'
KERNELS = ('attn_prefill', 'attn_decode')
ENTRIES = ('standalone', 'predictor', 'manager')


class ForestPredictor(SklearnExecutionTimePredictor):
    def _get_estimator(self):
        return RandomForestRegressor(random_state=0)

    def _get_grid_search_params(self):
        return Manager._create_estimator_and_params(self._config)[1]


def train(entry, path, cache, model, device, measurement, *, count=False):
    cache.mkdir(parents=True, exist_ok=True)
    trainer = AttentionTrainer(str(path), str(cache), model, device, k_fold_cv_splits=2,
                               num_training_job_threads=1, num_estimators=[4], max_depth=[4], min_samples_split=[2])
    config = trainer.execution_time_predictor_config
    if entry == 'standalone':
        return trainer.train()
    replica = ReplicaConfig(model_name=model, device=device, network_device=f'{device}_dgx', cluster_prefix='monolithic')
    if entry == 'predictor':
        pred = ForestPredictor.__new__(ForestPredictor)
        pred._config, pred._cache_dir, pred._cluster_type = config, str(cache), ClusterType.MONOLITHIC
        pred._replica_config, pred._model_config, pred._block_size = replica, replica.model_config, 16
        pred._attention_input_file, pred._active_measurement_type = str(path), measurement
        pred._kernel_gap_ms = {} if count else None
        pred.to_dict = lambda: {'fixture': model}
        pred._register_profiling_metadata_for_ops = lambda *args: None
        return pred._train_attention_layer_models()
    manager = Manager({}, SimpleNamespace(cache_dir=str(cache)))
    manager._active_measurement_type = measurement
    manager._kernel_gap_ms = {} if count else None
    # Linear operators are outside this comparison. Exercise the attention loader and both kernel fits.
    fit = manager._train_single_model
    manager._train_single_model = lambda **kwargs: fit(**kwargs) if kwargs['model_name'].startswith(KERNELS) else None
    manager._load_linear_op_df = lambda *args, **kwargs: pd.DataFrame({'num_tokens': [1]})
    linear_dir = cache.parent / '_linear_stub'
    linear_dir.mkdir(parents=True, exist_ok=True)
    linear_stub = linear_dir / 'linear_op.csv'
    linear_stub.write_text('num_tokens\n1\n', encoding='utf-8')
    stage_existing_test_files([linear_stub], producer_family='linear_op', measurement_family=measurement.value, vllm_version_label='v0.10.2')
    return manager._train_attn_models_for_cluster(ClusterType.MONOLITHIC, replica, config,
                                                 SimpleNamespace(block_size=16), str(linear_stub), str(path), set())


def test_entries_share_fitted_counts_exact_answers_and_kernel_count_models(tmp_path, monkeypatch):
    model, device = 'Qwen3-30B-A3B-tiny', 'h200'
    source = ROOT/device/model/'attention_kernel_only.csv'
    table = pd.read_csv(source, low_memory=False).query('num_tensor_parallel_workers == 1')
    sample = table.groupby(['is_prefill', 'is_mixed_batch', 'is_true_mixed_batch'], dropna=False).head(80)
    path = tmp_path/'attention_kernel_only.csv'
    sample.to_csv(path, index=False)
    stage_existing_test_files([path], producer_family='attention', measurement_family='KERNEL_ONLY', vllm_version_label='v0.10.2')
    def trained(entry, directory):
        return train(entry, path, directory, model, device, MeasurementType.KERNEL_ONLY, count=True)
    cold = [trained(entry, tmp_path/entry) for entry in ENTRIES]
    for name in KERNELS:
        first = cold[0][name]
        probes = pd.DataFrame(list(first._frontier_exact_lookup)[:3], columns=first._frontier_feature_names) * 1.5
        for entry, models in zip(ENTRIES, cold):
            fit = models[name]
            assert (tmp_path/entry/f'{name}_{first._frontier_model_hash}.pkl').is_file()
            assert isinstance(fit, PerUnitTimeRegressor) and fit._frontier_target_col == first._frontier_target_col
            assert fit._frontier_feature_names == first._frontier_feature_names
            assert fit._frontier_exact_lookup == first._frontier_exact_lookup
            np.testing.assert_array_equal(fit.predict(probes), first.predict(probes))
            if entry != 'standalone':
                pair = fit._frontier_kernel_count_model
                assert isinstance(pair, RandomForestRegressor) and pair._frontier_feature_names == first._frontier_feature_names
                assert set(pair._frontier_exact_lookup) == set(first._frontier_exact_lookup)
    monkeypatch.setattr(PerUnitTimeRegressor, 'from_work_counts', lambda *a: pytest.fail('retrained warm cache'))
    for entry in ENTRIES:
        loaded = trained(entry, tmp_path/'standalone')
        assert all(loaded[n]._frontier_model_hash == cold[0][n]._frontier_model_hash for n in KERNELS)


def test_decode_beside_prefill_requires_training_in_that_dimension(tmp_path):

    from tests.unit.test_operator_work_attention import scheduled_batch

    model, device = 'Llama-3.1-405B-Instruct-FP8', 'h800'
    source = ROOT / device / model / 'attention.csv'
    predictor = ForestPredictor.__new__(ForestPredictor)
    predictor._cluster_type = ClusterType.MONOLITHIC
    predictor._model_config = ReplicaConfig(model_name=model, device=device, network_device='h800_dgx').model_config
    predictor._active_measurement_type = MeasurementType.CUDA_EVENT
    predictor._models = train('standalone', source, tmp_path, model, device, MeasurementType.CUDA_EVENT)
    predictor._operator_costs = trained_costs(predictor, predictor._predict_for_attention_layer_models())
    predictor._supports_operation = lambda name: True
    predictor._attn_decode_calibration_scale = 1.0
    predictor._late_decode_attn_decode_calibration_scale = None
    decode = scheduled_batch(decode_contexts=[65])
    assert predictor._get_attention_decode_execution_time(decode) > 0
    mixed = scheduled_batch(prefill=[(8, 0)], decode_contexts=[65])
    with pytest.raises(ValueError, match=r'Profile mixed prefill\+decode rows') as raised:
        predictor._get_attention_decode_execution_time(mixed)
    assert isinstance(raised.value.__cause__, PredictionUndefined)
    predictor._cluster_type = ClusterType.DECODE
    with pytest.raises(ValueError, match='only supported in co-location'):
        predictor._get_attention_decode_execution_time(mixed)


def test_prefill_logs_each_omitted_count_and_the_result(caplog, monkeypatch):
    from frontier.execution_time_predictor.prediction_family_trainers import dense_attention_kernel_fits
    from frontier.execution_time_predictor.profiling_dataframe_loaders import dense_attention_rows

    rows = pd.DataFrame({'prefill_chunk_size': [1, 2], 'batch_size': [1, 1], 'kv_cache_size': [0, 0],
                         'time_stats.attn_prefill.median': [0.1, 0.2]})
    import logging
    monkeypatch.setattr(logging.getLogger('frontier'), 'handlers', [caplog.handler])
    with caplog.at_level('INFO'):
        prefill, = dense_attention_kernel_fits(dense_attention_rows(rows), MeasurementType.CUDA_EVENT)
    assert prefill['feature_cols'] == ['query_tokens', 'query_key_pairs']
    assert caplog.messages.count('attn_prefill omits prefill_requests: a call has one fixed time whatever its number of requests') == 1
    assert caplog.messages.count('attn_prefill omits key_tokens: cached context is priced through query_key_pairs alone') == 1
    rows['time_stats.attn_prefill.median'] = np.nan
    with pytest.raises(ValueError, match='No measured attn_prefill times'):
        list(dense_attention_kernel_fits(dense_attention_rows(rows), MeasurementType.CUDA_EVENT))
