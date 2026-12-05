"""Device peak arithmetic rates and memory bandwidth: units, coverage and the message for a missing value."""

from __future__ import annotations

from dataclasses import fields

import pytest

from frontier.config.device_sku_config import (
    A40DeviceSKUConfig,
    A800DeviceSKUConfig,
    BaseDeviceSKUConfig,
    H100DeviceSKUConfig,
    H200DeviceSKUConfig,
    MI355XDeviceSKUConfig,
)
from frontier.config.precision_type import PrecisionType
from frontier.config.utils import get_all_subclasses
from frontier.types import DeviceSKUType

# Classes of the device module only: another test file may define a device subclass in the same process.
DEVICES = {
    device.get_type(): device
    for device in get_all_subclasses(BaseDeviceSKUConfig)
    if device.__module__ == BaseDeviceSKUConfig.__module__
}
# Devices with a vendor-published memory bandwidth and at least one dense peak rate.
DEVICES_WITH_PUBLISHED_VALUES = {
    DeviceSKUType.A40,
    DeviceSKUType.A100,
    DeviceSKUType.A800,
    DeviceSKUType.H100,
    DeviceSKUType.H200,
    DeviceSKUType.RTX_PRO_6000,
    DeviceSKUType.MI355X,
}
DEVICES_WITHOUT_PUBLISHED_VALUES = {DeviceSKUType.H800, DeviceSKUType.H20}
# Narrower operands never have a lower peak rate on the same device.
NARROWING_FLOAT_PRECISIONS = (PrecisionType.FP32, PrecisionType.FP16, PrecisionType.FP8, PrecisionType.FP4)


def test_every_registered_device_is_classified():
    assert set(DEVICES) == set(DeviceSKUType)
    assert DEVICES_WITH_PUBLISHED_VALUES | DEVICES_WITHOUT_PUBLISHED_VALUES == set(DEVICES)


@pytest.mark.parametrize("device_type", sorted(DEVICES_WITH_PUBLISHED_VALUES), ids=lambda device: device.name)
def test_published_values_are_returned_in_base_units(device_type):
    device = DEVICES[device_type]()

    assert device.memory_bandwidth() == device.memory_bandwidth_gb_per_s * 1e9 > 0
    assert device.peak_arithmetic_tflops
    for precision, tflops in device.peak_arithmetic_tflops.items():
        assert isinstance(precision, PrecisionType)
        assert device.peak_arithmetic_rate(precision) == tflops * 1e12 > 0
    published = [
        device.peak_arithmetic_tflops[precision]
        for precision in NARROWING_FLOAT_PRECISIONS
        if precision in device.peak_arithmetic_tflops
    ]
    assert published == sorted(published)


@pytest.mark.parametrize("device_type", sorted(DEVICES_WITHOUT_PUBLISHED_VALUES), ids=lambda device: device.name)
def test_device_without_published_values_names_the_missing_value(device_type):
    device = DEVICES[device_type]()

    with pytest.raises(ValueError, match=f"Device {device_type.name} has no memory bandwidth"):
        device.memory_bandwidth()
    with pytest.raises(
        ValueError, match=f"Device {device_type.name} has no peak arithmetic rate for precision BF16"
    ):
        device.peak_arithmetic_rate(PrecisionType.BF16)


def test_precision_without_a_published_dense_rate_is_rejected_by_name():
    device = DEVICES[DeviceSKUType.RTX_PRO_6000]()

    assert device.peak_arithmetic_rate(PrecisionType.FP32) == 120e12
    with pytest.raises(ValueError, match=r"precision FP16; .* covers \['FP32'\]"):
        device.peak_arithmetic_rate(PrecisionType.FP16)


def test_hopper_rates_are_the_dense_half_of_the_printed_figures():
    for device in (H100DeviceSKUConfig(), H200DeviceSKUConfig()):
        assert device.peak_arithmetic_rate(PrecisionType.FP16) == 1979e12 / 2
        assert device.peak_arithmetic_rate(PrecisionType.BF16) == 1979e12 / 2
        assert device.peak_arithmetic_rate(PrecisionType.FP8) == 3958e12 / 2
    assert H100DeviceSKUConfig().memory_bandwidth() == 3.35e12
    assert H200DeviceSKUConfig().memory_bandwidth() == 4.8e12


def test_a40_rates_are_the_columns_without_sparsity():
    assert A40DeviceSKUConfig().peak_arithmetic_tflops == {
        PrecisionType.FP32: 37.4,
        PrecisionType.FP16: 149.7,
        PrecisionType.BF16: 149.7,
        PrecisionType.INT8: 299.3,
        PrecisionType.INT4: 598.7,
    }


def test_a800_sxm_rates_are_the_columns_without_sparsity():
    device = A800DeviceSKUConfig()

    assert device.peak_arithmetic_tflops == {
        PrecisionType.FP32: 19.5,
        PrecisionType.FP16: 312.0,
        PrecisionType.BF16: 312.0,
        PrecisionType.INT8: 624.0,
    }
    assert device.peak_arithmetic_rate(PrecisionType.BF16) == 312e12
    assert device.memory_bandwidth() == 2.039e12


def test_mi355x_rates_are_the_brochure_columns_without_sparsity():
    device = MI355XDeviceSKUConfig()

    assert device.peak_arithmetic_tflops == {
        PrecisionType.FP32: 157.3,
        PrecisionType.FP16: 2516.6,
        PrecisionType.BF16: 2516.6,
        PrecisionType.FP8: 5033.2,
        PrecisionType.INT8: 5033.2,
    }
    assert device.peak_arithmetic_rate(PrecisionType.BF16) == 2516.6e12
    assert device.memory_bandwidth() == 8e12


def test_peak_rates_stay_out_of_the_config_artifact():
    for device in DEVICES.values():
        assert [field.name for field in fields(device)] == ["fp16_tflops", "total_memory_gb", "gpu_platform"]


def test_h200_mfu_rate_is_its_dense_fp16_rate():
    device = H200DeviceSKUConfig()

    assert device.fp16_tflops == device.peak_arithmetic_tflops[PrecisionType.FP16] == 989.5
