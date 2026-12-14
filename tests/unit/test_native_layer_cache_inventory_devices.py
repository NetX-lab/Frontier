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


@pytest.mark.parametrize("device_name", ["h200", "h800"])
def test_cache_comparison_uses_selected_device_sku(device_name, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from frontier.config import device_sku_config

    module = load_module()
    monkeypatch.setattr(module, "native_cache_owners", lambda _: {})
    sku = getattr(device_sku_config, f"{device_name.upper()}DeviceSKUConfig")()
    expected = int(sku.total_memory_gb * 1024**3 * 0.9)
    rank = {
        "host": "node.example", "groups": {"tp": {"ranks": [0]}},
        "cache": {"kv_cache_groups": [], "num_blocks": 1,
                  "kv_cache_tensors": [{"block_stride": 32, "offset": 0,
                                        "size": 32, "shared_by": []}]},
        "memory": {"native_scalars": {
            "available_kv_cache_memory_bytes": 32, "requested_memory": expected,
            "total_consumed": expected - 32, "peak_activation_memory": 0,
            "cudagraph_memory_estimate": 0}},
    }
    capacity = SimpleNamespace(components=[], groups=[], is_grouped=True,
                               physical_block_size_bytes=32, reserved_blocks=1)
    checks = Mock()
    module.compare_cache(SimpleNamespace(key="dsv4"), checks, [rank], capacity,
                         {}, 0.9, f"NVIDIA {device_name.upper()}")
    requested = [call.args for call in checks.compare.call_args_list
                 if str(call.args[2]).startswith("requested memory bytes")]
    assert len(requested) == 1
    assert requested[0][3:5] == (expected, expected)
