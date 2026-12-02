from __future__ import annotations

from types import SimpleNamespace

import pytest

from frontier.operator_work.attention import DECODE_KERNEL_WORK_COUNTS

from frontier.execution_time_predictor.sklearn_execution_time_predictor import (
    MeasurementType,
    SklearnExecutionTimePredictor,
)
from frontier.model_architectures import ModelArchitectureProfile
from frontier.types import ClusterType


def _dense_model_config() -> SimpleNamespace:
    return SimpleNamespace(
        use_mla=False,
        num_q_heads=32,
        num_kv_heads=8,
        get_model_architecture_profile=ModelArchitectureProfile.generic,
    )


class _DummyPredictorImpl(SklearnExecutionTimePredictor):
    def _get_grid_search_params(self):
        return {}

    def _get_estimator(self):
        raise RuntimeError("Not used in this unit test")


@pytest.mark.parametrize("cluster_type", [ClusterType.MONOLITHIC, ClusterType.DECODE])
def test_eager_decode_cache_preserves_measured_rows_and_trained_feature_order(cluster_type):
    predictor = _DummyPredictorImpl.__new__(_DummyPredictorImpl)
    predictor._cluster_type = cluster_type
    predictor._active_measurement_type = MeasurementType.CUDA_EVENT
    predictor._model_config = _dense_model_config()
    fit = SimpleNamespace(_frontier_feature_names=list(DECODE_KERNEL_WORK_COUNTS),
                          _frontier_exact_lookup={(1, 65, 0): 0.1})
    predictor._models = {"attn_decode": fit}

    record = predictor._predict_for_attention_layer_models()["attn_decode"]

    assert record["_model"] is fit
    assert record["_feature_names"] == list(DECODE_KERNEL_WORK_COUNTS)
    assert record["_exact_lookup"] == {(1, 65, 0): 0.1}
