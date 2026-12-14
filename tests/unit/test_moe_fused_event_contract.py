"""CPU boundary tests for fused MoE event timing; no native kernels execute."""

from contextlib import nullcontext
import json
import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from frontier.profiling.moe import moe_vllm_kernel as kernel
from frontier.profiling.moe.runners import _modular_oracle, v0_10_2
from frontier.profiling.common.profile_method import profile_method_to_measurement_type
from frontier.profiling.vllm_adapters import vllm_op_adapter_context
from frontier.types import MeasurementType


@pytest.fixture
def event_runtime(monkeypatch):
    import sys

    class Event:
        def __init__(self, **kwargs):
            assert kwargs == {"enable_timing": True}

        def record(self):
            pass

        def elapsed_time(self, other):
            return 2.5

    proxy = SimpleNamespace(
        version=SimpleNamespace(hip="6.4", cuda=None),
        cuda=SimpleNamespace(Event=Event, synchronize=Mock()),
        randn=Mock(side_effect=lambda *shape, **kwargs: torch.zeros(*shape, dtype=kwargs["dtype"])),
        tensor=torch.tensor,
        bfloat16=torch.bfloat16, float16=torch.float16,
        float32=torch.float32, int32=torch.int32, int64=torch.int64,
    )
    monkeypatch.setitem(sys.modules, "torch", proxy)
    monkeypatch.setattr(kernel, "l2_cache_eviction", lambda: Mock(), raising=False)
    functional = Mock()
    monkeypatch.setattr(
        _modular_oracle,
        "get_native_routed_experts",
        Mock(return_value=SimpleNamespace(
            apply=functional,
            backend="TRITON",
            experts_class="TritonExperts",
            triton_tuning_config="default",
        )),
    )
    monkeypatch.setattr(
        _modular_oracle,
        "vllm_config_context",
        lambda **kwargs: nullcontext(),
    )
    routing = Mock()
    routing.to.return_value = routing
    routing.contiguous.return_value = routing
    arguments = dict(
        num_tokens=2, num_experts=2, hidden_dim=32, expert_hidden_dim=32,
        top_k=1, topk_weights=routing, topk_ids=routing,
        warmup_steps=1, active_steps=2,
    )
    with vllm_op_adapter_context("v0.28.0"):
        yield proxy, functional, arguments


@pytest.mark.parametrize("platform,method,measurement", [
    ("rocm", "device_event", MeasurementType.DEVICE_EVENT),
    ("cuda", "cuda_event", MeasurementType.CUDA_EVENT),
    ("cuda", "cuda", MeasurementType.CUDA_EVENT),
])
def test_event_method_reaches_functional_kernel_without_relabeling(event_runtime, platform, method, measurement):
    runtime, functional, arguments = event_runtime
    runtime.version = SimpleNamespace(
        hip="6.4" if platform == "rocm" else None,
        cuda="12.8" if platform == "cuda" else None,
    )

    result = kernel.profile_fused_moe_kernel(**arguments, profile_method=method)

    assert functional.call_count == 3
    assert result["mean"] == pytest.approx(2.5)
    assert result["median"] == pytest.approx(2.5)
    assert result["std"] == pytest.approx(0.0)
    assert profile_method_to_measurement_type(method) == measurement


@pytest.mark.parametrize("platform,method", [
    ("rocm", "cuda_event"), ("cuda", "device_event"),
])
def test_wrong_platform_event_is_rejected_before_allocation(event_runtime, platform, method):
    runtime, _, arguments = event_runtime
    runtime.version = SimpleNamespace(
        hip="6.4" if platform == "rocm" else None,
        cuda="12.8" if platform == "cuda" else None,
    )

    with pytest.raises(ValueError, match="profiling requires"):
        kernel.profile_fused_moe_kernel(**arguments, profile_method=method)

    runtime.randn.assert_not_called()


def test_single_event_sample_has_finite_zero_standard_deviation(event_runtime):
    result = kernel._collect_cuda_event_stats(Mock(), active_steps=1)

    assert all(math.isfinite(value) for value in result.values())
    assert result["std"] == pytest.approx(0.0)
    assert result["mean"] == pytest.approx(2.5)


def test_event_statistics_match_shared_population_contract(event_runtime, monkeypatch):
    runtime, _, _ = event_runtime
    samples = iter([1.0, 3.0])
    monkeypatch.setattr(runtime.cuda.Event, "elapsed_time", lambda self, other: next(samples))

    result = kernel._collect_cuda_event_stats(Mock(), active_steps=2)

    assert result == pytest.approx({
        "min": 1.0, "max": 3.0, "mean": 2.0, "median": 2.0, "std": 1.0, "count": 2,
    })


def test_device_events_reach_legacy_low_level_kernel(event_runtime, monkeypatch):
    import sys
    from types import ModuleType

    runtime, _, arguments = event_runtime
    runtime.empty = lambda *shape, **kwargs: torch.zeros(*shape, dtype=kwargs["dtype"])
    fake_fused_moe = ModuleType("vllm.model_executor.layers.fused_moe.fused_moe")
    fake_fused_moe.get_config_dtype_str = lambda dtype, **flags: "float16"
    fake_fused_moe.try_get_optimal_moe_config = lambda **kwargs: {"BLOCK_SIZE_M": 16}
    fake_fused_moe.moe_align_block_size = (
        lambda *args, **kwargs: (None, torch.tensor([0, -1, 7]), torch.tensor([32]))
    )
    fake_fused_moe.invoke_fused_moe_kernel = lambda **kwargs: None
    fake_vllm = ModuleType("vllm")
    fake_vllm._custom_ops = SimpleNamespace(moe_sum=lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm._custom_ops", fake_vllm._custom_ops)
    monkeypatch.setitem(sys.modules, fake_fused_moe.__name__, fake_fused_moe)
    iteration = Mock()
    monkeypatch.setattr(v0_10_2, "_run_fused_moe_iteration", iteration)

    with vllm_op_adapter_context("v0.10.2"):
        result = kernel.profile_fused_moe_kernel(**arguments, profile_method="device_event")

    assert iteration.call_count == 3
    assert result["mean"] == pytest.approx(2.5)
    assert result["block_size_m"] == 16
    assert result["num_tokens_post_padded"] == 32
    assert result["local_padded_rows"] == 16
    assert json.loads(result["block_size_m_ranges"]) == [[1, 2, 16]]


def test_block_size_ranges_follow_the_kernel_config_at_every_token_count(monkeypatch):
    import sys
    from types import ModuleType

    calls = []

    def nearest_tuned_key(*, w1_shape, w2_shape, top_k, dtype, M, block_shape):
        calls.append((w1_shape, w2_shape, top_k, dtype, block_shape))
        tuned = {64: 16, 256: 64}
        return {"BLOCK_SIZE_M": tuned[min(tuned, key=lambda key: abs(key - M))]}

    fake_fused_moe = ModuleType("vllm.model_executor.layers.fused_moe.fused_moe")
    fake_fused_moe.get_config_dtype_str = lambda *a, **k: "float16"
    fake_fused_moe.try_get_optimal_moe_config = nearest_tuned_key
    fake_fused_moe.moe_align_block_size = lambda *a, **k: None
    fake_fused_moe.invoke_fused_moe_kernel = lambda *a, **k: None
    fake_vllm = ModuleType("vllm")
    fake_vllm._custom_ops = SimpleNamespace(moe_sum=lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm._custom_ops", fake_vllm._custom_ops)
    monkeypatch.setitem(sys.modules, fake_fused_moe.__name__, fake_fused_moe)

    with vllm_op_adapter_context("v0.10.2"):
        ranges = kernel.block_size_m_ranges(
            w1_shape=(128, 1536, 2048), w2_shape=(128, 2048, 768),
            top_k=8, dtype="fp8_w8a8", block_shape=[128, 128], max_tokens=300,
        )

    assert ranges == [[1, 160, 16], [161, 300, 64]]
    assert calls == [((128, 1536, 2048), (128, 2048, 768), 8, "fp8_w8a8", [128, 128])] * 300


@pytest.mark.parametrize("steps", [0, -1, True, 1.5])
def test_invalid_active_steps_fail_before_allocation(event_runtime, steps):
    runtime, _, arguments = event_runtime
    arguments["active_steps"] = steps

    with pytest.raises(ValueError, match="active_steps"):
        kernel.profile_fused_moe_kernel(**arguments, profile_method="device_event")

    runtime.randn.assert_not_called()


@pytest.mark.parametrize("steps", [-1, True, 1.5])
def test_invalid_warmup_steps_fail_before_allocation(event_runtime, steps):
    runtime, _, arguments = event_runtime
    arguments["warmup_steps"] = steps

    with pytest.raises(ValueError, match="warmup_steps"):
        kernel.profile_fused_moe_kernel(**arguments, profile_method="device_event")

    runtime.randn.assert_not_called()


@pytest.mark.parametrize("sample", [float("nan"), float("inf"), -0.5])
def test_invalid_event_sample_is_not_exported(event_runtime, monkeypatch, sample):
    runtime, _, _ = event_runtime
    monkeypatch.setattr(runtime.cuda.Event, "elapsed_time", lambda self, other: sample)

    with pytest.raises(ValueError, match="timing sample"):
        kernel._collect_cuda_event_stats(Mock(), active_steps=1)
