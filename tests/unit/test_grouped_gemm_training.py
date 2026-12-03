"""The three MoE training entries share only the work-count fit and its cache."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor

from frontier.config.model_config import BaseModelConfig
from frontier.execution_time_predictor import moe_dataset_training, prediction_family_trainers
from frontier.execution_time_predictor.per_unit_times import EstimatorUndefined, PerUnitTimeRegressor, PredictionUndefined
from frontier.execution_time_predictor.shared_prediction_model_manager import ExecutionTimePredictionModelManager as Manager
from frontier.execution_time_predictor.sklearn_moe_execution_time_predictor import SklearnMoEExecutionTimePredictor
from frontier.moe_load_imbalance import (
    MOE_GROUPED_GEMM_PADDED_FEATURES, MOE_LOAD_IMBALANCE_FEATURES, MOE_SHUFFLING_FEATURES,
)
from frontier.training.moe_trainer import create_moe_trainer_from_model_config
from frontier.types import ClusterType, MeasurementType
from tests.helpers.provenance_fixtures import stage_existing_test_files

MODEL = 'Qwen3-30B-A3B-tiny'
NAME = 'moe_grouped_gemm'
TARGET = f'time_stats.{NAME}.median'
PADDED = moe_dataset_training.NUM_TOKENS_POST_PADDED_COLUMN
GRID = dict(k_fold_cv_splits=5, num_training_job_threads=1, num_estimators=[3, 5], max_depth=[1, 2], min_samples_split=[2])


def profiling_rows(ep=1):
    rows = pd.DataFrame({name: [1.] * 4 for name in MOE_LOAD_IMBALANCE_FEATURES})
    rows = rows.assign(num_tokens=[1, 2, 4, 4], num_experts=16, router_topk=8, num_experts_per_device=16//ep,
        total_routed_tokens=np.array([8, 16, 32, 32]) // ep, hidden_dim=2048, expert_hidden_dim=768,
        expert_utilization=[0.5, 1., 1., 0.5], num_tensor_parallel_workers=1, expert_parallel_size=ep,
        load_distribution=['balanced', 'balanced', 'balanced', 'uniform'], profiling_precision='BF16',
        model_arch='generic', model_architecture_profile='generic', quant_signature='none', measurement_type='KERNEL_ONLY',
        moe_native_backend='FLASHINFER_CUTLASS')
    rows[PADDED] = [32, 64, 64, 32]
    rows[moe_dataset_training.BLOCK_SIZE_M_COLUMN] = 4
    rows[moe_dataset_training.BLOCK_SIZE_M_RANGES_COLUMN] = [f'[[1,{tokens},4]]' for tokens in rows.num_tokens]
    rows[TARGET] = [2., 4., 7., 3.]
    rows[f'time_stats.{NAME}.kernel_count'] = [1, 2, 4, 3]
    for name in ('moe_gating_linear', 'moe_gating_routing_topk', 'moe_shuffling'):
        rows[f'time_stats.{name}.median'] = 1.
    return rows


class ForestPredictor(SklearnMoEExecutionTimePredictor):
    def _get_estimator(self):
        return RandomForestRegressor(random_state=0)

    def _get_grid_search_params(self):
        return Manager._create_estimator_and_params(self._config)[1]


def grouped_gemm_entry(entry, path, cache, patch, *, ep=1, measurement=MeasurementType.KERNEL_ONLY, name=NAME):
    cache.mkdir(parents=True, exist_ok=True)
    trainer = create_moe_trainer_from_model_config(str(path), str(cache), MODEL, 'h200', expert_parallel_size=ep, **GRID)
    config = trainer.execution_time_predictor_config
    model = BaseModelConfig.create_from_name(MODEL)
    replica = SimpleNamespace(model_config=model, model_name=MODEL, device='h200', attn_tensor_parallel_size=1,
        moe_tensor_parallel_size=1, moe_expert_parallel_size=ep, attn_dp=1, num_pipeline_stages=1,
        speculative_decoding_config=None)
    if entry == 'standalone':
        patch.setattr(trainer, '_get_model_names', lambda: [name])
        return trainer.train()[name]
    if entry == 'predictor':
        patch.setattr(moe_dataset_training, '_get_moe_family_model_names', lambda: [name])
        predictor = ForestPredictor.__new__(ForestPredictor)
        predictor._config, predictor._cache_dir = config, str(cache)
        predictor._cluster_type = ClusterType.MONOLITHIC
        predictor._moe_input_file, predictor._model_config, predictor._replica_config = str(path), model, replica
        predictor._active_measurement_type = measurement
        predictor._kernel_gap_ms = {}
        predictor.to_dict = lambda: {'fixture': MODEL}
        patch.setattr(predictor, '_register_profiling_metadata_for_ops', lambda *args: None)
        return predictor._train_moe_models()[name]
    assert entry == 'manager'
    patch.setattr(prediction_family_trainers, '_get_moe_family_model_names', lambda: [name])
    manager = Manager({}, SimpleNamespace(cache_dir=str(cache)))
    manager._active_measurement_type = measurement
    manager._kernel_gap_ms = {}
    # The FFN training entry also fits an unrelated norm from the linear table.
    norm = pd.DataFrame({'num_tokens': [1], 'time_stats.post_attention_layernorm.median': [2.],
        'time_stats.post_attention_layernorm.kernel_count': [1], 'profiling_precision': ['BF16'],
        'measurement_type': [measurement.value]})
    patch.setattr(manager, '_load_linear_op_df', lambda *args: norm)
    linear_dir = cache.parent / '_linear_stub'
    linear_dir.mkdir(parents=True, exist_ok=True)
    linear_stub = linear_dir / 'linear_op.csv'
    linear_stub.write_text('num_tokens\n1\n', encoding='utf-8')
    stage_existing_test_files([linear_stub], producer_family='linear_op', measurement_family=measurement.value)
    return manager._train_ffn_models_for_cluster(ClusterType.MONOLITHIC, replica, config,
        str(linear_stub), str(path), True, set())[name]


ENTRIES = ('standalone', 'predictor', 'manager')


def test_three_entries_share_fit_and_cache(tmp_path, monkeypatch):
    path = tmp_path/'moe.csv'
    rows = profiling_rows()
    rows.to_csv(path, index=False)
    stage_existing_test_files([path], producer_family='moe', measurement_family='KERNEL_ONLY')
    fits = [grouped_gemm_entry(entry, path, tmp_path/entry, monkeypatch) for entry in ENTRIES]
    columns = ['domain_routed_rows', 'local_padded_rows']
    probes = pd.DataFrame([[8, 32], [24, 32], [64, 128]], columns=columns)
    filename = f'{NAME}_{fits[0]._frontier_model_hash}.pkl'
    for entry, fit in zip(ENTRIES, fits):
        assert isinstance(fit, PerUnitTimeRegressor) and fit.ratio.random_state == 0
        assert (tmp_path/entry/filename).is_file()
        assert fit._frontier_feature_names == columns
        assert fit._frontier_exact_lookup == {(8, 32): 2., (16, 64): 4., (32, 64): 7., (32, 32): 3.}
        assert fit._frontier_block_size_m_ranges == ((1, 4, 4),) and fit._frontier_moe_permutation_fused
        np.testing.assert_array_equal(fit.per_unit_times._best_fits, fits[0].per_unit_times._best_fits)
        np.testing.assert_array_equal(fit.predict(probes), fits[0].predict(probes))
        if entry != 'standalone':
            count = fit._frontier_kernel_count_model
            assert isinstance(count, RandomForestRegressor) and count._frontier_feature_names == columns
            assert set(count._frontier_exact_lookup) == set(fit._frontier_exact_lookup)
    stored = pd.read_csv(tmp_path/'predictor'/filename.replace('.pkl', '_training_predictions.csv'))
    assert list(stored) == [*columns, TARGET, 'prediction'] and len(stored) == len(rows)
    monkeypatch.setattr(PerUnitTimeRegressor, 'from_work_counts', lambda *a: pytest.fail('retrained warm cache'))
    for entry in ENTRIES:
        loaded = grouped_gemm_entry(entry, path, tmp_path/'standalone', monkeypatch)
        np.testing.assert_array_equal(loaded.predict(probes), fits[0].predict(probes))
        assert loaded._frontier_model_hash == fits[0]._frontier_model_hash


def test_three_entries_fit_shuffling_per_domain_routed_row_and_read_the_loads_in_the_ratio(tmp_path, monkeypatch):
    name = 'moe_shuffling'
    path = tmp_path/'moe.csv'
    # A backend that fuses the shuffle into the grouped GEMM has no shuffling model.
    rows = profiling_rows().drop(columns='moe_native_backend')
    # The two four-token rows order the same rows of the domain and differ in how many experts received them.
    rows[f'time_stats.{name}.median'] = [2., 4., 7., 9.]
    rows[f'time_stats.{name}.kernel_count'] = [1, 1, 2, 2]
    rows.to_csv(path, index=False)
    stage_existing_test_files([path], producer_family='moe', measurement_family='KERNEL_ONLY')
    fits = [grouped_gemm_entry(entry, path, tmp_path/entry, monkeypatch, name=name) for entry in ENTRIES]
    probes = rows.assign(domain_routed_rows=[12, 24, 48, 64])[list(MOE_SHUFFLING_FEATURES)]
    for fit in fits:
        assert isinstance(fit, PerUnitTimeRegressor)
        assert fit._frontier_feature_names == list(MOE_SHUFFLING_FEATURES)
        assert fit.n_features_in_ == len(MOE_SHUFFLING_FEATURES) and fit.per_unit_times.work_count_columns == 1
        assert sorted(fit._frontier_exact_lookup.values()) == [2., 4., 7., 9.]
        assert fit._frontier_model_hash == fits[0]._frontier_model_hash
        np.testing.assert_array_equal(fit.per_unit_times._best_fits, fits[0].per_unit_times._best_fits)
        np.testing.assert_array_equal(fit.predict(probes), fits[0].predict(probes))


@pytest.mark.parametrize('entry', ENTRIES)
def test_undefined_grouped_gemm_fit_and_query(tmp_path, monkeypatch, entry):
    rows = profiling_rows()
    rows[PADDED] = rows.total_routed_tokens * 4
    path = tmp_path/'moe.csv'
    rows.to_csv(path, index=False)
    stage_existing_test_files([path], producer_family='moe', measurement_family='KERNEL_ONLY')
    fit = grouped_gemm_entry(entry, path, tmp_path/entry, monkeypatch)
    with pytest.raises(PredictionUndefined, match=NAME):
        fit.predict(pd.DataFrame([[8, 64]], columns=fit._frontier_feature_names))
    rows.loc[0, TARGET] = 0.
    rows.to_csv(path, index=False)
    stage_existing_test_files([path], producer_family='moe', measurement_family='KERNEL_ONLY')
    with pytest.raises(EstimatorUndefined, match=rf'{NAME} \({path}\)'):
        grouped_gemm_entry(entry, path, tmp_path/entry, monkeypatch)


# Cache keys after removing attention batching fields; off-grid predictions of cfec18f7 for the four-row slice above.
LEGACY_PREDICTIONS = [2.4444444444444446, 5.111111111111112, 2.8888888888888893]


@pytest.mark.parametrize('entry, ep, padded, key, expected', [
    ('predictor', 2, True, 'dd9beb59', LEGACY_PREDICTIONS),
    ('manager', 2, True, '09e728d6', LEGACY_PREDICTIONS),
    ('predictor', 1, False, '54e124a1', LEGACY_PREDICTIONS),
    ('manager', 1, False, '19217fb9', [2.466666666666667, 4.566666666666667, 3.0333333333333337]),
])
def test_unselected_fit_matches_head(tmp_path, monkeypatch, entry, ep, padded, key, expected):
    rows = profiling_rows(ep)
    if not padded:
        rows = rows.drop(columns=PADDED)
    path = tmp_path/'moe.csv'
    rows.to_csv(path, index=False)
    stage_existing_test_files([path], producer_family='moe', measurement_family='KERNEL_ONLY')
    model = grouped_gemm_entry(entry, path, tmp_path/entry, monkeypatch, ep=ep)
    assert isinstance(model, RandomForestRegressor) and model.random_state == 0
    assert model._frontier_model_hash == key
    assert tuple(model._frontier_feature_names) == (MOE_GROUPED_GEMM_PADDED_FEATURES if padded else MOE_LOAD_IMBALANCE_FEATURES)
    probes = pd.DataFrame(list(model._frontier_exact_lookup)[:3], columns=model._frontier_feature_names) * 1.25
    np.testing.assert_array_equal(model.predict(probes), expected)


@pytest.mark.parametrize('entry, old_key', [('manager', '298dbb19'), ('predictor', 'a3cb8773')])
def test_legacy_and_work_count_models_do_not_load_each_other(tmp_path, monkeypatch, entry, old_key):
    path = tmp_path/'moe.csv'
    profiling_rows().to_csv(path, index=False)
    stage_existing_test_files([path], producer_family='moe', measurement_family='KERNEL_ONLY')
    cache = tmp_path/entry
    owner = prediction_family_trainers if entry == 'manager' else moe_dataset_training

    def old_selection(_, rows, **kwargs):
        return rows.assign(num_tokens_post_padded=rows[PADDED]), list(MOE_GROUPED_GEMM_PADDED_FEATURES)

    def train_old(directory):
        with monkeypatch.context() as patch:
            patch.setattr(owner, 'select_moe_operator_features', old_selection)
            return grouped_gemm_entry(entry, path, directory, patch)

    assert train_old(cache)._frontier_model_hash == old_key
    selected = grouped_gemm_entry(entry, path, cache, monkeypatch)
    assert isinstance(selected, PerUnitTimeRegressor) and selected._frontier_model_hash != old_key
    selected_file = f'{NAME}_{selected._frontier_model_hash}.pkl'
    other = tmp_path/'selected_only'
    other.mkdir()
    (other/selected_file).write_bytes((cache/selected_file).read_bytes())
    legacy = train_old(other)
    assert isinstance(legacy, RandomForestRegressor) and legacy._frontier_model_hash == old_key


def test_standalone_uses_the_padded_forest_for_a_partly_known_slice(tmp_path, monkeypatch):
    path = tmp_path/'moe.csv'
    profiling_rows(ep=2).to_csv(path, index=False)
    stage_existing_test_files([path], producer_family='moe', measurement_family='KERNEL_ONLY')
    fit = grouped_gemm_entry('standalone', path, tmp_path/'standalone', monkeypatch, ep=2)
    assert isinstance(fit, RandomForestRegressor) and fit.random_state is None
    assert tuple(fit.feature_names_in_) == MOE_GROUPED_GEMM_PADDED_FEATURES


def test_scalar_standalone_configuration_and_minimal_work_columns(tmp_path, monkeypatch):
    from frontier.training.moe_trainer import MoETrainer

    path = tmp_path/'moe.csv'
    profiling_rows().drop(columns='load_gini_coefficient').to_csv(path, index=False)
    stage_existing_test_files([path], producer_family='moe', measurement_family='KERNEL_ONLY')
    trainer = MoETrainer(str(path), str(tmp_path/'standalone'), num_experts=16, router_topk=8,
                         hidden_dim=2048, expert_hidden_dim=768, **GRID)
    monkeypatch.setattr(trainer, '_get_model_names', lambda: [NAME])
    selected = trainer.train()[NAME]
    assert selected._frontier_model_hash == grouped_gemm_entry('manager', path, tmp_path/'manager', monkeypatch)._frontier_model_hash
