"""CUDA Graph capture sizes that each simulated vLLM version builds for an engine.

The expected lists follow VllmConfig._set_cudagraph_sizes of vLLM v0.28.0 and
of the Step-5 preview image with the inputs Frontier has fields for.
"""

import json
from dataclasses import dataclass, fields
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest

from frontier.config import global_vars
from frontier.config.device_sku_config import BaseDeviceSKUConfig, H200DeviceSKUConfig
from frontier.config.graph_policy import CAPTURE_SIZE_RULES, engine_capture_sizes
from frontier.config.replica_config import ReplicaConfig
from frontier.config.replica_scheduler_config import VllmV1SchedulerConfig
from frontier.config.utils import dataclass_to_dict
from frontier.config.vllm_versions import variant
from tests.e2e.refactor_fidelity.compare import _json_leaf_differences

DSV4_NATIVE_ROWS = Path(__file__).resolve().parents[1] / "fixtures/dsv4_native_dp_sync_rows.json"


@dataclass
class _CapabilityFamily100SKU(H200DeviceSKUConfig):
    default_max_cudagraph_capture_size: ClassVar[int] = 1024


@dataclass
class _PublicFieldSKU(H200DeviceSKUConfig):
    probe_public_field: int = 512


@pytest.fixture(autouse=True)
def reset_simulation_globals():
    global_vars.reset_global_vars()
    yield
    global_vars.reset_global_vars()


def _sizes(version, explicit=None, *, max_num_seqs, max_num_batched_tokens=8192,
           num_speculative_tokens=0, default_max_graph_size=512):
    return CAPTURE_SIZE_RULES[variant(version, "cudagraph_capture_sizes")](
        explicit,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        num_speculative_tokens=num_speculative_tokens,
        default_max_graph_size=default_max_graph_size,
    )


def _engine(device_config, *, batch_size_cap, max_tokens_in_batch=8192):
    return (
        SimpleNamespace(device_config=device_config),
        VllmV1SchedulerConfig(
            batch_size_cap=batch_size_cap, max_tokens_in_batch=max_tokens_in_batch
        ),
    )


def test_v028_engine_builds_the_35_native_capture_sizes():
    global_vars.set_vllm_version("v0.28.0")
    replica, scheduler = _engine(H200DeviceSKUConfig(), batch_size_cap=128)

    sizes = engine_capture_sizes(replica, scheduler, 0)

    assert sizes == json.loads(DSV4_NATIVE_ROWS.read_text())["capture_sizes"]
    assert len(sizes) == 35


@pytest.mark.parametrize("version", ["v0.28.0", "step-5-preview"])
def test_explicit_list_drops_duplicates_and_sizes_above_the_token_budget(version):
    assert _sizes(version, [16, 8, 8, 4, 300], max_num_seqs=64,
                  max_num_batched_tokens=256) == [4, 8, 16]


def test_v0_10_2_keeps_an_explicit_list_and_builds_none_without_one():
    assert _sizes("v0.10.2", [16, 8, 8], max_num_seqs=64) == [16, 8, 8]
    assert _sizes("v0.10.2", max_num_seqs=64) is None


def test_off_stride_token_budget_is_the_largest_size():
    assert _sizes("v0.28.0", max_num_seqs=128, max_num_batched_tokens=100) == (
        [1, 2, 4] + list(range(8, 97, 8)) + [100]
    )


def test_speculative_tokens_widen_the_ceiling_and_add_step_decode_widths():
    assert _sizes("v0.28.0", max_num_seqs=8) == [1, 2, 4, 8, 16]
    assert _sizes("v0.28.0", max_num_seqs=8, num_speculative_tokens=1) == [
        1, 2, 4, 8, 16, 24, 32,
    ]
    # Request counts 1, 2 and 4 at query length 3, within the ceiling 24.
    assert _sizes("step-5-preview", max_num_seqs=4, num_speculative_tokens=2) == [
        1, 2, 3, 4, 6, 8, 12, 16, 24,
    ]


def test_step_adds_max_num_seqs_within_the_token_budget():
    v0_28_0 = [1, 2, 4] + list(range(8, 201, 8))
    assert _sizes("v0.28.0", max_num_seqs=100) == v0_28_0
    assert _sizes("step-5-preview", max_num_seqs=100) == sorted(v0_28_0 + [100])
    assert _sizes("step-5-preview", max_num_seqs=100, max_num_batched_tokens=96) == (
        _sizes("v0.28.0", max_num_seqs=100, max_num_batched_tokens=96)
    )


def test_device_ceiling_bounds_the_default_sizes():
    global_vars.set_vllm_version("v0.28.0")
    base = engine_capture_sizes(*_engine(H200DeviceSKUConfig(), batch_size_cap=512), 0)
    wide = engine_capture_sizes(*_engine(_CapabilityFamily100SKU(), batch_size_cap=512), 0)

    assert BaseDeviceSKUConfig.default_max_cudagraph_capture_size == 512
    assert base == [1, 2, 4] + list(range(8, 256, 8)) + list(range(256, 513, 16))
    assert wide == base + list(range(528, 1025, 16))


def test_device_ceiling_stays_out_of_the_config_artifact():
    replica = ReplicaConfig(device="h200")
    baseline = dataclass_to_dict(replica)
    assert "default_max_cudagraph_capture_size" not in {
        field.name for field in fields(_CapabilityFamily100SKU)
    }

    replica.device_config = _CapabilityFamily100SKU()
    assert _json_leaf_differences(baseline, dataclass_to_dict(replica)) == []

    # The strict comparator still reports a new public field.
    replica.device_config = _PublicFieldSKU()
    assert _json_leaf_differences(baseline, dataclass_to_dict(replica)) == [
        "/device_config/probe_public_field: missing in baseline"
    ]
