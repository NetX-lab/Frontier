from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "tests/comparison/calibration/native_layer_cache_inventory.py"


def load_module():
    spec = importlib.util.spec_from_file_location("native_layer_cache_inventory_devices", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("device_name", ["h200", "h800"])
def test_layer_cache_inventory_resolves_observed_gpu_from_shared_table(device_name):
    module = load_module()
    device = module.gpu_device_for_name(device_name.upper())
    gpu_name = f"NVIDIA {device['gpu_name_substring']}"
    assert module.frontier_device_names(gpu_name) == (
        device["frontier_device"],
        device["network_device"],
    )
