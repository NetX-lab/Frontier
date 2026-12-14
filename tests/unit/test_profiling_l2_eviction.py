"""CPU call-order checks; no GPU latency or eviction efficacy is claimed."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from frontier.profiling.common import l2_cache
from frontier.profiling.moe import moe_vllm_kernel as kernel
from frontier.profiling.moe import moe_wrapper as moe
from frontier.profiling.common.trace import record_function_tracer
from frontier.moe_gating_runtime import PREFILL_HOT_MOE_GATING_RUNTIME_CONTEXT


def test_l2_buffer_uses_device_size_and_is_shared_across_observations(monkeypatch):
    allocations, reads = [], []
    current = [0]
    sizes = {0: 50, 1: 96}
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current[0])
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device: SimpleNamespace(L2_cache_size=sizes[device]))
    def allocate(size, *, dtype, device):
        assert dtype is torch.uint8
        allocations.append((size, device))
        return SimpleNamespace(sum=lambda: reads.append(device))
    monkeypatch.setattr(torch, "empty", allocate)
    l2_cache._l2_buffer.cache_clear()
    try:
        for _ in range(3):
            l2_cache.l2_cache_eviction()()
        current[0] = 1
        l2_cache.l2_cache_eviction()()
        current[0] = 0
        l2_cache.l2_cache_eviction()()
        assert allocations == [(100, 0), (192, 1)]
        assert reads == [0, 0, 0, 1, 0]
    finally:
        l2_cache._l2_buffer.cache_clear()


def test_event_eviction_precedes_each_start_event(monkeypatch):
    calls = []
    class Event:
        def __init__(self, **kwargs):
            self.index = len([value for value in calls if value == "event_created"])
            calls.append("event_created")
        def record(self):
            calls.append("start" if self.index % 2 == 0 else "end")
        def elapsed_time(self, other):
            return 2.5
    monkeypatch.setattr(kernel, "torch", SimpleNamespace(cuda=SimpleNamespace(
        Event=Event, synchronize=lambda: calls.append("sync"))))
    monkeypatch.setattr(kernel, "l2_cache_eviction", lambda: lambda: calls.append("evict"))
    result = kernel._collect_cuda_event_stats(lambda: calls.append("operator"), 3)
    assert calls == ["event_created", "event_created", "evict", "start", "operator", "end", "sync"] * 3
    assert result["mean"] == 2.5 and result["std"] == 0
    assert "kernel_count" not in result


def test_fused_kernel_trace_keeps_l2_for_each_scope(monkeypatch):
    calls, scopes = [], []
    class Tracer:
        def __init__(self, output):
            pass
        def __enter__(self):
            calls.extend(["trace_enter", "prime"])
        def __exit__(self, *exc):
            calls.append("trace_end")
        def get_operation_time_stats(self):
            return {"moe_grouped_gemm": {"median": 2.5, "kernel_count": 7, "count": 3}}
    @contextmanager
    def scope(name):
        scopes.append(name)
        calls.append("scope_enter")
        yield
        calls.append("scope_exit")
        scopes.pop()
    def step():
        assert scopes == ["vidur_moe_grouped_gemm"]
        calls.append("operator")
    monkeypatch.setattr(record_function_tracer, "RecordFunctionTracer", Tracer)
    monkeypatch.setattr(kernel, "l2_cache_eviction", lambda: lambda: calls.append("evict"))
    monkeypatch.setattr(kernel, "torch", SimpleNamespace(profiler=SimpleNamespace(record_function=scope)))
    result = kernel._collect_record_function_stats(step, 3, "unused_cpu_path", "moe_grouped_gemm")
    assert calls == ["trace_enter", "prime"] + ["scope_enter", "operator", "scope_exit"] * 3 + ["trace_end"]
    assert result == {"median": 2.5, "kernel_count": 7, "count": 3}


@pytest.mark.parametrize("method", ["cuda_event", "record_function"])
@pytest.mark.parametrize("operator", ["gating", "shuffling", "grouped_gemm"])
def test_moe_observation_cache_state(monkeypatch, method, operator):
    calls = []
    class Tracer:
        def __init__(self, output):
            pass
        def __enter__(self):
            calls.extend(["trace_enter", "prime"])
        def __exit__(self, *exc):
            calls.append("trace_end")
        def get_operation_time_stats(self):
            return {}
    wrapper = object.__new__(moe.MoEWrapper)
    wrapper.profile_method = method
    wrapper.output_dir = "unused_cpu_path"
    wrapper._evict_l2 = lambda: calls.append("evict")
    wrapper.timer_stats_store = SimpleNamespace(clear_stats=lambda: calls.append("clear"), get_stats=lambda: {})
    wrapper.hidden_dim = 16
    wrapper.num_experts = wrapper.num_experts_per_device = wrapper.router_topk = 1
    wrapper.num_tensor_parallel_workers = 1
    wrapper._dtype = torch.float16
    monkeypatch.setattr(moe, "RecordFunctionTracer", Tracer)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: calls.append("sync"))
    monkeypatch.setattr(torch, "randn", lambda *args, **kwargs: object())
    monkeypatch.setattr(torch, "tensor", lambda *args, **kwargs: object())

    def observe(*args, **kwargs):
        calls.append(operator)

    if operator == "gating":
        wrapper._materialize_gating_hidden_states = lambda _: object()
        wrapper._run_prefill_hot_gating_prefix = lambda hidden: calls.append("prefix")
        wrapper.gating_runtime_context = PREFILL_HOT_MOE_GATING_RUNTIME_CONTEXT
        wrapper.routing_runtime_metadata = wrapper.gating_runtime_context_metadata = {}
        observe.linear_backend = "cpu_fixture"
        wrapper.gating = observe
        wrapper.profile_gating(1)
    elif operator == "shuffling":
        wrapper.shuffler = observe
        wrapper.profile_shuffling(1, routing_inputs=dict(
            topk_ids=[[0]], expert_token_counts=[1], global_num_experts=1, expert_map=None,
        ))
    else:
        wrapper.grouped_gemm = observe
        wrapper._profile_with_loop([1])

    step = ["prefix", operator] if operator == "gating" else [operator]
    if method == "record_function":
        repeats = 1 if operator == "grouped_gemm" else moe.ACTIVE_STEPS
        expected = step + ["sync", "clear", "trace_enter", "prime"] + step * repeats + ["trace_end"]
    else:
        expected = step * moe.WARMUP_STEPS + ["sync", "clear"] + (["evict"] + step) * moe.ACTIVE_STEPS + ["sync"]
    assert calls == expected + ["clear"]
