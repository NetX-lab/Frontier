"""Regression tests for finite prediction lookup and on-demand model fallback."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest

from tests.unit.predictor_cache_fixtures import trained_costs

from frontier.execution_time_predictor.sklearn_execution_time_predictor import (
    SklearnExecutionTimePredictor,
)
from frontier.types import ClusterType, MeasurementType


class _CountingFiniteModel:
    def __init__(self, result: float) -> None:
        self.n_features_in_ = 1
        self._frontier_feature_names = ["num_tokens"]
        self.result = result
        self.calls = 0

    def predict(self, features: Any) -> list[float]:
        self.calls += 1
        assert list(features.columns) == ["num_tokens"]
        return [self.result]


class _CountingTwoFeatureModel:
    def __init__(self, feature_names: tuple[str, str], result: float) -> None:
        self.n_features_in_ = len(feature_names)
        self._frontier_feature_names = list(feature_names)
        self.result = result
        self.calls = 0

    def predict(self, features: Any) -> list[float]:
        self.calls += 1
        assert list(features.columns) == self._frontier_feature_names
        return [self.result]


class _ConcretePredictor(SklearnExecutionTimePredictor):
    def _get_grid_search_params(self):
        raise AssertionError("not used")

    def _get_estimator(self):
        raise AssertionError("not used")


def _build_predictor(
    *,
    model_result: float = 4.5,
    runtime_value: float | None = None,
    exact_lookup: dict[tuple[float, ...], float] | None = None,
) -> tuple[_ConcretePredictor, _CountingFiniteModel]:
    predictor = _ConcretePredictor.__new__(_ConcretePredictor)
    predictor._active_measurement_type = MeasurementType.CUDA_EVENT
    predictor._measurement_family_name = lambda _measurement_type: "eager"

    model = _CountingFiniteModel(model_result)
    if exact_lookup is not None:
        model._frontier_exact_lookup = exact_lookup
    predictor._models = {"test_operator": model}
    predictor._operator_costs = trained_costs(predictor, {"test_operator": {(1,): 1.0}})
    if runtime_value is not None:
        predictor._operator_costs._runtime_cache["eager"]["test_operator"][(2.0,)] = runtime_value
    return predictor, model


def test_finite_exact_measured_row_precedes_materialized_model_value() -> None:
    predictor, model = _build_predictor(
        model_result=6.0,
        exact_lookup={(1.0,): 9.0},
    )

    value = predictor._get_named_linear_op_execution_time(
        op_name="test_operator",
        num_tokens=1,
    )

    assert value == 9.0
    assert model.calls == 0
    assert predictor._operator_costs._runtime_cache["eager"]["test_operator"] == {}


def test_finite_prediction_miss_uses_model_once_and_reuses_runtime_cache() -> None:
    predictor, model = _build_predictor()

    first = predictor._get_named_linear_op_execution_time(
        op_name="test_operator",
        num_tokens=2,
    )
    second = predictor._get_named_linear_op_execution_time(
        op_name="test_operator",
        num_tokens=2,
    )

    assert first == 4.5
    assert second == 4.5
    assert model.calls == 1
    assert predictor._operator_costs._runtime_cache["eager"]["test_operator"] == {(2.0,): 4.5}


def test_finite_prediction_miss_does_not_use_nearest_materialized_row() -> None:
    predictor, model = _build_predictor(model_result=7.25)

    value = predictor._get_named_linear_op_execution_time(
        op_name="test_operator",
        num_tokens=2,
    )

    assert value == 7.25
    assert value != 1.0
    assert model.calls == 1


def test_finite_model_schema_mismatch_fails_before_exact_lookup() -> None:
    predictor, model = _build_predictor()
    model._frontier_feature_names = ["batch_size"]

    with pytest.raises(ValueError, match="Prediction feature schema mismatch"):
        predictor._get_named_linear_op_execution_time(
            op_name="test_operator",
            num_tokens=1,
        )

    assert model.calls == 0


def test_invalid_finite_runtime_cache_value_fails_before_model_invocation() -> None:
    predictor, model = _build_predictor(runtime_value=math.nan)

    with pytest.raises(ValueError, match="runtime cache value.*finite and non-negative"):
        predictor._get_named_linear_op_execution_time(
            op_name="test_operator",
            num_tokens=2,
        )

    assert model.calls == 0


@pytest.mark.parametrize("result", [math.nan, math.inf, -1.0])
def test_invalid_finite_model_output_fails_without_cache(result: float) -> None:
    predictor, model = _build_predictor(model_result=result)

    with pytest.raises(ValueError, match="Prediction output.*finite and non-negative"):
        predictor._get_named_linear_op_execution_time(
            op_name="test_operator",
            num_tokens=2,
        )

    assert model.calls == 1
    assert predictor._operator_costs._runtime_cache["eager"]["test_operator"] == {}


@pytest.mark.parametrize("name,columns,decoding,expected", [
    ("attn_decode", ("decode_requests", "decode_context_tokens", "query_tokens"), True, (1, 129, 0)),
    ("attn_prefill", ("query_tokens", "query_key_pairs"), False, (3, 396)),
])
def test_attention_exact_then_fit_and_cache(name, columns, decoding, expected):
    pred = _ConcretePredictor.__new__(_ConcretePredictor)
    pred._active_measurement_type = MeasurementType.CUDA_EVENT
    pred._cluster_type = ClusterType.MONOLITHIC
    pred._supports_operation = lambda op: True
    model = _CountingTwoFeatureModel(columns, 5.)
    record = dict(_model=model, _feature_names=columns, _on_demand_prediction=True, _exact_lookup={})
    pred._operator_costs = trained_costs(pred, {name: record})
    batch = SimpleNamespace(requests=[object()], num_tokens=[1 if decoding else 3], num_context_tokens=[129],
                            num_decode_tokens=int(decoding), num_prefill_tokens=0 if decoding else 3,
                            request_is_decoding=[decoding], spec_decode_metadata=None)
    query = pred._get_attention_decode_execution_time if decoding else pred._get_attention_prefill_execution_time
    assert query(batch) == query(batch) == 5.
    assert model.calls == 1
    record["_exact_lookup"][expected] = 2.
    assert query(batch) == 2. and model.calls == 1
