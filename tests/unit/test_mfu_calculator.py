"""MFU: the share of the device's FP16 rate that a batch stage's arithmetic takes."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from frontier.config.device_sku_config import H200DeviceSKUConfig
from frontier.types import ClusterType
from frontier.utils import mfu_calculator
from frontier.utils.mfu_calculator import MFUCalculator


def test_mfu_counts_a_tflops_as_1e12_operations_per_second(monkeypatch):
    mlp_parameters_per_device = 5_000_000_000
    monkeypatch.setattr(
        mfu_calculator,
        "ParamCounter",
        lambda _replica_config, _cluster_type: SimpleNamespace(
            get_num_mlp_parameters_per_device=lambda: mlp_parameters_per_device
        ),
    )
    replica_config = SimpleNamespace(
        model_config=SimpleNamespace(num_layers=2), num_pipeline_stages=1, device_config=H200DeviceSKUConfig()
    )
    batch_stage = SimpleNamespace(num_tokens=[60, 40], execution_time=0.5)

    mfu = MFUCalculator(replica_config, ClusterType.DECODE_FFN).get_mfu(batch_stage)

    operations_per_second = 2 * 100 * mlp_parameters_per_device / 0.5
    assert mfu == pytest.approx(100 * operations_per_second / 989.5e12)
