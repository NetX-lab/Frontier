"""Precision and grouping of routed expert products in a roofline comparison."""

from statistics import median

import pandas as pd
import pytest

from frontier.config.device_sku_config import BaseDeviceSKUConfig
from frontier.config.model_config import BaseModelConfig
from frontier.config.precision_type import PrecisionType
from frontier.config.quantization_manager import QuantizationManager
from frontier.operator_work.grouped_gemm import LaneRoutedRows
from frontier.operator_work.roofline.dimensions import OperatorDimensions
from frontier.operator_work.roofline.operators import roofline_work
from frontier.operator_work.roofline.work import RooflineSettings, roofline_time_ms
from tests.comparison.calibration.roofline_against_measured import compare


@pytest.mark.parametrize(("device_name", "recorded", "expected_rows"), [
    ("h200", True, {"FP8": 1, "BF16": 1}),
    ("h200", False, {"FP8": 2}),
    ("a100", True, {"BF16": 1}),
])
def test_moe_comparison_prices_and_groups_expert_precision(tmp_path, device_name, recorded, expected_rows):
    model_name = "stepfun-ai/Step-5-Preview"
    model = BaseModelConfig.create_from_name(model_name)
    device = BaseDeviceSKUConfig.create_from_type_string(device_name)
    settings = RooflineSettings()
    directory = tmp_path / device_name / model_name
    directory.mkdir(parents=True)
    row = {
        "profiling_precision": "bf16", "quant_signature": model.get_quant_signature(),
        "num_tensor_parallel_workers": 1, "expert_parallel_size": 16,
        "num_tokens": 32, "router_topk": 8, "total_routed_tokens": 16,
        "expert_utilization": 0.5, "num_experts_per_device": 22,
        "time_stats.moe_grouped_gemm.median": 1.0, "time_stats.moe_shuffling.median": 1.0,
    }
    target = "time_stats.moe_grouped_gemm.median"
    rows = pd.DataFrame([row, {**row, target: 2.0}])
    if recorded:
        rows["moe_routed_precision"] = ["fp8", "bf16"]
    rows.to_csv(directory / "moe.csv", index=False)
    try:
        summaries, skipped = compare(tmp_path, settings, -0.8)
    finally:
        QuantizationManager.reset()
    assert [entry["operator"] for entry in skipped] == (["moe_grouped_gemm"] if device_name == "a100" else [])
    [shuffle] = [group for group in summaries if group["operator"] == "moe_shuffling"]
    assert shuffle["rows"] == 2
    groups = {group["precision"]: group for group in summaries if group["operator"] == "moe_grouped_gemm"}
    assert {precision: group["rows"] for precision, group in groups.items()} == expected_rows
    for precision, group in groups.items():
        dimensions = OperatorDimensions(model, 1, PrecisionType[precision])
        work = roofline_work("moe_grouped_gemm", dimensions, LaneRoutedRows(16, 256, 16, 11))
        times = rows.loc[rows["moe_routed_precision"] == precision.lower(), target] if recorded else rows[target]
        assert group["ratio_median"] == median(roofline_time_ms(work, device, settings) / times)
