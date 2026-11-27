"""Raw trained times retain their measurement family and measured-row precedence."""

from types import SimpleNamespace

import pytest

from frontier.execution_time_predictor.operator_cost_source import TrainedOperatorCosts
from frontier.types import MeasurementType


def test_measurement_type_selects_availability_times_and_lane_loads():
    costs = TrainedOperatorCosts(lambda *args: None)
    costs.set_family(MeasurementType.CUDA_EVENT, {}, {"linear": {(4,): 2.0}, "moe_shuffling": {}})
    costs.set_family(MeasurementType.KERNEL_ONLY, {}, {
        "linear": {(4,): 1.0}, "moe_grouped_gemm": {"_on_demand_prediction": True},
    })
    costs.use_measurement_type(MeasurementType.CUDA_EVENT)
    assert costs.time_ms("linear", 4) == 2.0
    assert costs.has_operator("moe_shuffling")
    assert not costs.reads_lane_loads("moe_shuffling")
    costs.use_measurement_type(MeasurementType.KERNEL_ONLY)
    assert costs.time_ms("linear", 4) == 1.0
    assert not costs.has_operator("moe_shuffling")
    assert not costs.reads_lane_loads("moe_shuffling")
    assert costs.reads_lane_loads("moe_grouped_gemm")
    with pytest.raises(ValueError, match="Model moe_shuffling not found"):
        costs.time_ms("moe_shuffling", 4)


def test_measured_row_precedes_materialized_time_and_estimator():
    model = SimpleNamespace(_frontier_feature_names=("num_tokens",), _frontier_exact_lookup={(4,): 3.0})
    costs = TrainedOperatorCosts(lambda *args: None)
    costs.set_family(MeasurementType.DEVICE_EVENT, {"linear": model}, {"linear": {(4,): 9.0}})
    costs.use_measurement_type(MeasurementType.DEVICE_EVENT)
    assert costs.time_ms("linear", 4) == 3.0
