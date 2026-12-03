"""Shared fixtures for the unit tests, and the shared test helpers on the import path.

Several unit modules reuse the helpers under ``tests/analysis`` and
``tests/comparison/calibration`` by name, the same way the analysis and
calibration scripts import each other. Resolving both directories here keeps
every module collectible on its own, instead of depending on whichever test
module ran first and inserted the path as a side effect of its own import.
"""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

TESTS = Path(__file__).resolve().parents[1]
for helpers in (TESTS / "analysis", TESTS / "comparison/calibration"):
    if str(helpers) not in sys.path:
        sys.path.insert(0, str(helpers))


@pytest.fixture
def absent_kernel_gap_warnings(caplog):
    """A callable that returns the absent-kernel_gap.csv warnings logged so far.

    The ``frontier`` logger does not propagate to the root logger, so the
    capture handler joins it for the test.
    """

    import logging

    frontier_logger = logging.getLogger("frontier")
    frontier_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger="frontier"):
            yield lambda: [
                record.getMessage() for record in caplog.records
                if record.levelno == logging.WARNING
                and "Kernel-gap input file does not exist" in record.getMessage()
            ]
    finally:
        frontier_logger.removeHandler(caplog.handler)


@pytest.fixture
def cpu_vllm_platform(monkeypatch):
    """Resolve vLLM's platform to CPU so vLLM configs build on a host without GPUs.

    A CUDA build of vLLM on such a host detects no platform, and constructing
    ``VllmConfig`` then fails. Tests that build vLLM MoE kernels on CPU request
    this fixture; they choose the backend themselves, so no GPU code runs.
    """

    pytest.importorskip("torch")
    platforms = pytest.importorskip("vllm.platforms")
    from vllm.platforms.cpu import CpuPlatform

    platform = CpuPlatform()
    monkeypatch.setattr(platforms, "_current_platform", platform)
    return platform


@pytest.fixture
def cuda_runtime(monkeypatch):
    """Run ``profile_fused_moe_kernel`` on CPU with the native experts replaced.

    The CUDA calls of the kernel module become CPU stand-ins, the vLLM expert
    builder and the expert-parallel layout become mocks, and every timed step
    reports a 2.5 ms mean. ``args`` holds a block-FP8 EP32 call; tests
    update it for other layer configurations.
    """

    import sys

    torch = pytest.importorskip("torch")
    from frontier.profiling.moe import moe_vllm_kernel as kernel
    from frontier.profiling.moe.runners import _modular_oracle
    from frontier.profiling.vllm_adapters import vllm_op_adapter_context

    runtime = SimpleNamespace(
        version=SimpleNamespace(hip=None, cuda="12.8"),
        cuda=SimpleNamespace(synchronize=Mock()),
        randn=Mock(side_effect=lambda *shape, **kwargs: torch.zeros(*shape, dtype=kwargs["dtype"])),
        empty_like=torch.empty_like,
        bfloat16=torch.bfloat16, float16=torch.float16, float32=torch.float32,
        int32=torch.int32, int64=torch.int64,
    )
    monkeypatch.setitem(sys.modules, "torch", runtime)
    monkeypatch.setattr(
        "frontier.profiling.common.vllm_compat.vllm_config_context", lambda: nullcontext()
    )
    monkeypatch.setattr(
        kernel,
        "_collect_cuda_event_stats",
        lambda step_fn, active_steps: (step_fn(), {"mean": 2.5})[1],
    )
    routed_experts = SimpleNamespace(
        backend="FLASHINFER_CUTLASS",
        experts_class="FlashInferExperts",
        triton_tuning_config=None,
        apply=Mock(),
    )
    build = Mock(return_value=routed_experts)
    monkeypatch.setattr(_modular_oracle, "get_native_routed_experts", build)
    layout = Mock(return_value=(32, 0))
    monkeypatch.setattr(_modular_oracle, "expert_parallel_layout", layout)
    routing = Mock()
    routing.to.return_value = routing
    routing.contiguous.return_value = routing
    expert_map = Mock()
    expert_map.numel.return_value = 256
    expert_map.to.return_value = expert_map
    args = dict(
        num_tokens=4, num_experts=8, hidden_dim=6144, expert_hidden_dim=2048, top_k=8,
        topk_weights=routing, topk_ids=routing, warmup_steps=0, active_steps=2,
        profile_method="cuda_event", use_fp8=True, block_shape=[128, 128],
        global_num_experts=256, expert_map=expert_map, model_type="deepseek_v3",
    )
    with vllm_op_adapter_context("step-5-preview"):
        yield SimpleNamespace(
            kernel=kernel, runtime=runtime, args=args, build=build, layout=layout,
            routed_experts=routed_experts, routing=routing, expert_map=expert_map,
            torch=torch,
        )
