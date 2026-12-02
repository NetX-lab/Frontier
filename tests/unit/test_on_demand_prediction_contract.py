"""Regression tests for the predictor's validated on-demand lookup path."""

from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace
from typing import Any

import math

import pandas as pd
import pytest

from frontier.execution_time_predictor.sklearn_execution_time_predictor import (
    SklearnExecutionTimePredictor,
)
from frontier.execution_time_predictor.shared_prediction_model_manager import (
    ExecutionTimePredictionModelManager,
)
from frontier.types import MeasurementType


class _CountingModel:
    def __init__(self, feature_names: tuple[str, ...], result: float) -> None:
        self.n_features_in_ = len(feature_names)
        self.feature_names_in_ = feature_names
        self._frontier_feature_names = list(feature_names)
        self.result = result
        self.calls = 0
        self.inputs: list[pd.DataFrame] = []

    def predict(self, features: pd.DataFrame) -> list[float]:
        self.calls += 1
        self.inputs.append(features.copy())
        return [self.result]


class _LookupWithoutIteration(dict[tuple[float, ...], float]):
    def items(self):
        raise AssertionError("exact lookup must use the canonical key directly")


class _ConcretePredictor(SklearnExecutionTimePredictor):
    def _get_grid_search_params(self):
        raise AssertionError("not used")

    def _get_estimator(self):
        raise AssertionError("not used")


def _build_predictor(
    *,
    feature_names: tuple[str, ...] = ("num_tokens",),
    result: float = 1.5,
    **record_overrides: Any,
) -> tuple[_ConcretePredictor, _CountingModel]:
    predictor = _ConcretePredictor.__new__(_ConcretePredictor)
    predictor._active_measurement_type = MeasurementType.CUDA_EVENT
    predictor._measurement_family_name = lambda _measurement_type: "eager"
    predictor._runtime_cache = defaultdict(lambda: defaultdict(dict))

    model = _CountingModel(feature_names, result)
    record: dict[str, Any] = {
        "_on_demand_prediction": True,
        "_feature_names": list(feature_names),
        "_model": model,
    }
    record.update(record_overrides)
    predictor._predictions = {"test_operator": record}
    return predictor, model


def test_exact_measured_value_precedes_runtime_cache_without_writing_it() -> None:
    predictor, model = _build_predictor(
        _exact_lookup={(4.0,): 2.25},
    )
    predictor._runtime_cache["eager"]["test_operator"][(4.0,)] = 9.0

    value = predictor._get_on_demand_prediction(
        "test_operator",
        {"num_tokens": 4},
    )

    assert value == 2.25
    assert model.calls == 0
    assert predictor._runtime_cache["eager"]["test_operator"] == {(4.0,): 9.0}


def test_exact_measured_value_does_not_create_runtime_cache_entry() -> None:
    predictor, model = _build_predictor(
        _exact_lookup={(4.0,): 2.25},
    )

    assert (
        predictor._get_on_demand_prediction("test_operator", {"num_tokens": 4})
        == 2.25
    )
    assert model.calls == 0
    assert predictor._runtime_cache["eager"]["test_operator"] == {}


def test_exact_lookup_hit_uses_canonical_numeric_key_without_scanning_other_rows() -> None:
    predictor, model = _build_predictor(
        _exact_lookup=_LookupWithoutIteration({(4.0,): 2.25, (5.0,): 3.5}),
    )

    assert (
        predictor._get_on_demand_prediction("test_operator", {"num_tokens": 4})
        == 2.25
    )
    assert model.calls == 0


def test_malformed_exact_lookup_value_fails_before_model_fallback() -> None:
    predictor, model = _build_predictor(
        _exact_lookup={(4.0,): None},
    )

    with pytest.raises(ValueError, match="exact lookup value.*not numeric"):
        predictor._get_on_demand_prediction("test_operator", {"num_tokens": 4})

    assert model.calls == 0


def test_boolean_exact_lookup_value_is_rejected_before_model_fallback() -> None:
    predictor, model = _build_predictor(
        _exact_lookup={(4.0,): True},
    )

    with pytest.raises(ValueError, match="exact lookup value.*numeric"):
        predictor._get_on_demand_prediction("test_operator", {"num_tokens": 4})

    assert model.calls == 0


def test_legal_model_miss_is_cached_using_declared_feature_order() -> None:
    predictor, model = _build_predictor(
        feature_names=("batch_size", "num_tokens"),
        result=3.75,
    )
    features = {"num_tokens": 8, "batch_size": 2}

    assert predictor._get_on_demand_prediction("test_operator", features) == 3.75
    assert predictor._get_on_demand_prediction("test_operator", features) == 3.75

    assert model.calls == 1
    assert list(model.inputs[0].columns) == ["batch_size", "num_tokens"]
    assert predictor._runtime_cache["eager"]["test_operator"] == {(2.0, 8.0): 3.75}


def test_boolean_runtime_cache_value_is_rejected_before_return() -> None:
    predictor, model = _build_predictor()
    predictor._runtime_cache["eager"]["test_operator"][(4.0,)] = True

    with pytest.raises(ValueError, match="runtime cache value.*numeric"):
        predictor._get_on_demand_prediction("test_operator", {"num_tokens": 4})

    assert model.calls == 0


def test_missing_feature_is_rejected_before_runtime_cache_lookup() -> None:
    predictor, model = _build_predictor(
        feature_names=("num_tokens", "batch_size"),
    )
    predictor._runtime_cache["eager"]["test_operator"][(4.0,)] = 8.0

    with pytest.raises(ValueError, match="missing required features"):
        predictor._get_on_demand_prediction("test_operator", {"num_tokens": 4})

    assert model.calls == 0
    assert predictor._runtime_cache["eager"]["test_operator"] == {(4.0,): 8.0}


def test_extra_feature_is_rejected_before_model_invocation() -> None:
    predictor, model = _build_predictor()

    with pytest.raises(ValueError, match="unexpected features"):
        predictor._get_on_demand_prediction(
            "test_operator",
            {"num_tokens": 4, "batch_size": 2},
        )

    assert model.calls == 0
    assert predictor._runtime_cache["eager"]["test_operator"] == {}


def test_model_feature_schema_mismatch_is_rejected_before_prediction() -> None:
    predictor, model = _build_predictor()
    model._frontier_feature_names = ["batch_size"]
    model.feature_names_in_ = ("batch_size",)

    with pytest.raises(ValueError, match="feature schema mismatch"):
        predictor._get_on_demand_prediction("test_operator", {"num_tokens": 4})

    assert model.calls == 0


@pytest.mark.parametrize("value", [math.nan, math.inf, -1.0])
def test_nonfinite_or_negative_feature_is_rejected_before_prediction(value: float) -> None:
    predictor, model = _build_predictor()

    with pytest.raises(ValueError, match="finite|non-negative"):
        predictor._get_on_demand_prediction("test_operator", {"num_tokens": value})

    assert model.calls == 0
    assert predictor._runtime_cache["eager"]["test_operator"] == {}


def test_declared_feature_bound_is_rejected_before_prediction() -> None:
    predictor, model = _build_predictor(
        _feature_bounds={"num_tokens": (1.0, 8.0)},
    )

    with pytest.raises(ValueError, match="above declared maximum"):
        predictor._get_on_demand_prediction("test_operator", {"num_tokens": 9})

    assert model.calls == 0


def test_declared_feature_bound_accepts_rounding_of_the_same_value() -> None:
    # The profiler stored this one-hot CV of 11 experts; the runtime computes
    # the same sqrt(10) one ulp higher from another count vector.
    predictor, model = _build_predictor(
        feature_names=("load_imbalance_cv",),
        _feature_bounds={"load_imbalance_cv": (0.0, 3.162277660168378)},
    )

    assert predictor._get_on_demand_prediction(
        "test_operator", {"load_imbalance_cv": 3.1622776601683786}
    ) == pytest.approx(1.5)
    with pytest.raises(ValueError, match="above declared maximum"):
        predictor._get_on_demand_prediction("test_operator", {"load_imbalance_cv": 3.1622776601684})
    assert model.calls == 1


def test_declared_relational_constraint_is_rejected_before_prediction() -> None:
    predictor, model = _build_predictor(
        feature_names=("batch_size", "total_tokens"),
        _feature_constraints=[
            {
                "type": "linear_lte",
                "terms": {"batch_size": 1.0, "total_tokens": -1.0},
                "max": 0.0,
            }
        ],
    )

    with pytest.raises(ValueError, match="relational constraint"):
        predictor._get_on_demand_prediction(
            "test_operator",
            {"batch_size": 3, "total_tokens": 2},
        )

    assert model.calls == 0


def test_identity_mismatch_is_rejected_before_prediction() -> None:
    predictor, model = _build_predictor(
        _identity={"model_name": "demo", "device": "h800"},
    )
    predictor._prediction_identity = {"model_name": "demo", "device": "a800"}

    with pytest.raises(ValueError, match="identity mismatch"):
        predictor._get_on_demand_prediction("test_operator", {"num_tokens": 4})

    assert model.calls == 0


@pytest.mark.parametrize("result", [-1.0, math.nan, math.inf])
def test_invalid_model_output_is_rejected_without_runtime_cache(result: float) -> None:
    predictor, model = _build_predictor(result=result)

    with pytest.raises(ValueError, match="finite and non-negative"):
        predictor._get_on_demand_prediction("test_operator", {"num_tokens": 4})

    assert model.calls == 1
    assert predictor._runtime_cache["eager"]["test_operator"] == {}


def test_exact_lookup_metadata_survives_model_cache_round_trip_by_default(
    tmp_path,
) -> None:
    predictor = _ConcretePredictor.__new__(_ConcretePredictor)
    predictor._cache_dir = str(tmp_path)
    predictor._config = SimpleNamespace(no_cache=False)
    predictor._get_model_hash = lambda _model_name, _df: "roundtrip"

    legacy_model = _CountingModel(("batch_size", "num_tokens"), result=99.0)
    predictor._store_model_in_cache("test_operator", "roundtrip", legacy_model)
    dataframe = pd.DataFrame(
        {
            "batch_size": [2, 3],
            "num_tokens": [8, 8],
            "target": [2.25, 3.5],
        }
    )

    loaded = predictor._train_model(
        model_name="test_operator",
        df=dataframe,
        feature_cols=["batch_size", "num_tokens"],
        target_col="target",
    )
    reloaded = predictor._load_model_from_cache("test_operator", "roundtrip")

    expected = {(2.0, 8.0): 2.25, (3.0, 8.0): 3.5}
    assert loaded._frontier_exact_lookup == expected
    assert reloaded._frontier_exact_lookup == expected


def test_one_feature_moe_exact_lookup_survives_cache_round_trip_and_precedes_runtime_cache(
    tmp_path,
) -> None:
    model_name = "moe_gating_linear"
    predictor = _ConcretePredictor.__new__(_ConcretePredictor)
    predictor._cache_dir = str(tmp_path)
    predictor._config = SimpleNamespace(no_cache=False)
    predictor._get_model_hash = lambda _model_name, _df: "roundtrip"

    legacy_model = _CountingModel(("num_tokens",), result=99.0)
    predictor._store_model_in_cache(model_name, "roundtrip", legacy_model)
    dataframe = pd.DataFrame(
        {
            "num_tokens": [1, 2],
            "target": [9.0, 4.0],
        }
    )

    predictor._train_model(
        model_name=model_name,
        df=dataframe,
        feature_cols=["num_tokens"],
        target_col="target",
    )
    reloaded = predictor._load_model_from_cache(model_name, "roundtrip")
    predictor._models = {model_name: reloaded}
    predictor._predictions = {model_name: {}}
    predictor._active_measurement_type = MeasurementType.CUDA_EVENT
    predictor._measurement_family_name = lambda _measurement_type: "eager"
    predictor._runtime_cache = defaultdict(lambda: defaultdict(dict))
    predictor._runtime_cache["eager"][model_name][(2.0,)] = 99.0

    observed = predictor._get_prediction_for_features(
        model_name,
        {"num_tokens": 2},
        feature_names=("num_tokens",),
    )

    expected = {(1.0,): 9.0, (2.0,): 4.0}
    assert reloaded._frontier_exact_lookup == expected
    assert observed == 4.0
    assert predictor._runtime_cache["eager"][model_name][(2.0,)] == 99.0


def test_shared_manager_exact_lookup_survives_cache_round_trip_by_default(
    tmp_path,
) -> None:
    manager = ExecutionTimePredictionModelManager.__new__(
        ExecutionTimePredictionModelManager
    )
    manager._cache_dir = str(tmp_path)
    manager._active_measurement_type = MeasurementType.CUDA_EVENT
    manager._get_model_hash = lambda *_args: "roundtrip"
    manager._store_model_precision = lambda *_args: None

    legacy_model = _CountingModel(("batch_size", "num_tokens"), result=99.0)
    manager._store_model_in_cache("test_operator", "roundtrip", legacy_model)
    dataframe = pd.DataFrame(
        {
            "batch_size": [2, 3],
            "num_tokens": [8, 8],
            "target": [2.25, 3.5],
            "profiling_precision": ["FP16", "FP16"],
            "measurement_type": [
                MeasurementType.CUDA_EVENT.value,
                MeasurementType.CUDA_EVENT.value,
            ],
        }
    )

    loaded = manager._train_single_model(
        model_name="test_operator",
        df=dataframe,
        feature_cols=["batch_size", "num_tokens"],
        target_col="target",
        execution_time_predictor_config=SimpleNamespace(),
    )
    reloaded = manager._load_model_from_cache("test_operator", "roundtrip")

    expected = {(2.0, 8.0): 2.25, (3.0, 8.0): 3.5}
    assert loaded._frontier_exact_lookup == expected
    assert reloaded._frontier_exact_lookup == expected


def test_shared_manager_trains_a_one_row_table_without_cross_validation(
    tmp_path, monkeypatch
) -> None:
    from frontier.config.execution_time_predictor_config import (
        RandomForrestExecutionTimePredictorConfig,
    )
    from frontier.execution_time_predictor import prediction_family_trainers

    def _no_grid_search(*_args, **_kwargs):
        raise AssertionError("a one-row table has no cross-validation split")

    monkeypatch.setattr(prediction_family_trainers, "GridSearchCV", _no_grid_search)
    manager = ExecutionTimePredictionModelManager.__new__(
        ExecutionTimePredictionModelManager
    )
    manager._cache_dir = str(tmp_path)
    manager._active_measurement_type = MeasurementType.CUDA_EVENT
    manager._get_model_hash = lambda *_args: "one_row"
    manager._store_model_precision = lambda *_args: None
    dataframe = pd.DataFrame(
        {
            "batch_size": [1],
            "num_prefill_tokens": [2048],
            "num_decode_tokens": [0],
            "schedule_median": [0.2168],
            "profiling_precision": ["FP16"],
            "measurement_type": [MeasurementType.CUDA_EVENT.value],
        }
    )
    feature_cols = ["batch_size", "num_prefill_tokens", "num_decode_tokens"]

    model = manager._train_single_model(
        model_name="schedule",
        df=dataframe,
        feature_cols=feature_cols,
        target_col="schedule_median",
        execution_time_predictor_config=RandomForrestExecutionTimePredictorConfig(),
    )

    unseen = pd.DataFrame({"batch_size": [2], "num_prefill_tokens": [4096], "num_decode_tokens": [0]})
    assert model.predict(unseen)[0] == pytest.approx(0.2168)
    assert model._frontier_exact_lookup == {(1.0, 2048.0, 0.0): 0.2168}
    assert manager._load_model_from_cache("schedule", "one_row") is not None


def test_shared_manager_trains_stage_keyed_cpu_overhead_models(tmp_path, monkeypatch) -> None:
    from frontier.config.execution_time_predictor_config import (
        LinearRegressionExecutionTimePredictorConfig,
    )
    from frontier.types import ClusterType

    manager = ExecutionTimePredictionModelManager.__new__(
        ExecutionTimePredictionModelManager
    )
    manager._cache_dir = str(tmp_path)
    manager._active_measurement_type = MeasurementType.CUDA_EVENT
    manager._get_model_hash = lambda *_args, **_kwargs: "stage_table"
    manager._store_model_precision = lambda *_args, **_kwargs: None
    # Two PP stages: the first stage schedules, the last stage samples.
    stage_table = pd.DataFrame(
        {
            "batch_size": [7, 7, 1, 1],
            "num_prefill_tokens": [0, 0, 2048, 2048],
            "num_decode_tokens": [7, 7, 0, 0],
            "pipeline_stage_id": [0, 1, 0, 1],
            "schedule_median": [0.2, 0.0, 0.3, 0.0],
            "sampler_e2e_median": [0.0, 0.4, 0.0, 0.5],
            "prepare_inputs_e2e_median": [1.0, 1.1, 2.0, 2.1],
            "process_model_outputs_median": [0.0, 0.6, 0.0, 0.7],
            "forward_launch_median": [58.65, 58.98, 70.0, 71.0],
            "ray_comm_time_mean": [0.0, 0.0, 0.0, 0.0],
            "profiling_precision": ["FP16"] * 4,
            "measurement_type": [MeasurementType.CUDA_EVENT.value] * 4,
        }
    )
    manager._get_input_files_for_config = lambda *_args, **_kwargs: ("", "", "", "", "cpu_overheads.csv", "")
    monkeypatch.setattr("frontier.execution_time_predictor.prediction_family_trainers.load_cpu_overhead_dataframe",
                        lambda *_args, **_kwargs: stage_table)
    replica = SimpleNamespace(
        network_device="h800", model_name="moe", attn_tensor_parallel_size=2, device="h800"
    )

    models = manager._train_cpu_overhead_models_for_cluster(
        ClusterType.MONOLITHIC,
        replica,
        LinearRegressionExecutionTimePredictorConfig(skip_cpu_overhead_modeling=False),
        set(),
    )

    launch = models["forward_launch"]
    assert launch._frontier_feature_names == [
        "batch_size", "num_prefill_tokens", "num_decode_tokens", "pipeline_stage_id"
    ]
    assert launch._frontier_exact_lookup == {
        (7.0, 0.0, 7.0, 0.0): 58.65,
        (7.0, 0.0, 7.0, 1.0): 58.98,
        (1.0, 2048.0, 0.0, 0.0): 70.0,
        (1.0, 2048.0, 0.0, 1.0): 71.0,
    }
    assert models["schedule"]._frontier_exact_lookup[(7.0, 0.0, 7.0, 1.0)] == 0.0


CPU_STEP_FEATURES = ("batch_size", "num_prefill_tokens", "num_decode_tokens")
CPU_STEP = SimpleNamespace(size=1, num_prefill_tokens=16, num_decode_tokens=0)


def _cpu_overhead_predictor(predictions: dict[str, Any]) -> _ConcretePredictor:
    predictor = _ConcretePredictor.__new__(_ConcretePredictor)
    predictor._active_measurement_type = MeasurementType.CUDA_EVENT
    predictor._measurement_family_name = lambda _measurement_type: "eager"
    predictor._runtime_cache = defaultdict(lambda: defaultdict(dict))
    predictor._model_config = SimpleNamespace(get_name=lambda: "tiny")
    predictor._replica_config = SimpleNamespace(attn_tensor_parallel_size=1)
    predictor._cpu_overhead_input_file = "cpu_overheads.csv"
    predictor._predictions = predictions
    return predictor


def _cpu_overhead_record(result: float) -> dict[str, Any]:
    return {
        "_on_demand_prediction": True,
        "_feature_names": list(CPU_STEP_FEATURES),
        "_model": _CountingModel(CPU_STEP_FEATURES, result),
    }


def test_a_required_cpu_term_without_a_model_raises_instead_of_pricing_zero() -> None:
    predictor = _cpu_overhead_predictor({})

    with pytest.raises(
        ValueError, match=r"'forward_launch' has no trained model for model_name='tiny', tensor_parallel_degree=1"
    ):
        predictor._lookup_cpu_overhead_prediction("forward_launch", CPU_STEP, 0, required=True)
    assert predictor._lookup_cpu_overhead_prediction("schedule", CPU_STEP, 0) == 0.0


def test_a_required_cpu_term_with_an_invalid_estimate_raises_instead_of_pricing_zero() -> None:
    predictor = _cpu_overhead_predictor(
        {"forward_launch": _cpu_overhead_record(math.nan), "schedule": _cpu_overhead_record(math.nan)}
    )

    with pytest.raises(ValueError, match="finite and non-negative"):
        predictor._lookup_cpu_overhead_prediction("forward_launch", CPU_STEP, 0, required=True)
    assert predictor._lookup_cpu_overhead_prediction("schedule", CPU_STEP, 0) == 0.0


def test_absent_cpu_table_warns_once_through_prediction(tmp_path, monkeypatch) -> None:
    from frontier.execution_time_predictor.profiling_dataframe_loaders import load_cpu_overhead_dataframe
    from frontier.profiling.cpu_overhead.schema import CPU_OVERHEAD_TERMS

    predictor = _cpu_overhead_predictor({})
    predictor._cpu_overhead_input_file = str(tmp_path / "absent.csv")
    warnings = []
    for module in ("profiling_dataframe_loaders", "sklearn_execution_time_predictor"):
        monkeypatch.setattr(f"frontier.execution_time_predictor.{module}.logger.warning",
                            lambda *args: warnings.append(args))
    assert load_cpu_overhead_dataframe(
        predictor._cpu_overhead_input_file, SimpleNamespace(
            model_config=predictor._model_config, attn_tensor_parallel_size=1,
        ), sys_arch="co-location",
    ).empty
    for _ in range(2):
        for term in CPU_OVERHEAD_TERMS:
            assert predictor._lookup_cpu_overhead_prediction(term, CPU_STEP, 0) == 0.0
    assert len(warnings) == 1
    assert predictor._cpu_overhead_input_file in str(warnings[0])
