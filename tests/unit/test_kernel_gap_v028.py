"""CPU checks for versioned kernel-gap profiling and TP-row publication."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

from frontier.profiling.other_overhead.kernel_gap.main import (
    configure_vllm_profiler,
    vllm_decode_graph_gaps,
)


def _install_fake_vllm(monkeypatch, captured, *, trace_events):
    class FakeLLM:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.llm_engine = SimpleNamespace(
                vllm_config=SimpleNamespace(
                    scheduler_config=SimpleNamespace(max_num_seqs=1)
                )
            )

        def generate(self, prompts, params, use_tqdm):
            assert len(prompts) == len(params) == 1
            assert use_tqdm is False

        def start_profile(self):
            captured["profile_started"] = True

        def stop_profile(self):
            profiler_config = captured.get("profiler_config", {})
            trace_dir = profiler_config.get("torch_profiler_dir")
            if trace_dir is None:
                import os

                trace_dir = os.environ["VLLM_TORCH_PROFILER_DIR"]
            trace_path = Path(trace_dir) / "rank0.pt.trace.json.gz"
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(trace_path, "wt", encoding="utf-8") as handle:
                json.dump({"traceEvents": trace_events}, handle)

    vllm_module = ModuleType("vllm")
    vllm_module.LLM = FakeLLM
    vllm_module.SamplingParams = lambda **kwargs: SimpleNamespace(**kwargs)
    inputs_module = ModuleType("vllm.inputs")
    inputs_module.TokensPrompt = lambda **kwargs: SimpleNamespace(**kwargs)
    monkeypatch.setitem(sys.modules, "vllm", vllm_module)
    monkeypatch.setitem(sys.modules, "vllm.inputs", inputs_module)
    monkeypatch.setitem(sys.modules, "torch", ModuleType("torch"))


@pytest.mark.parametrize(
    ("version", "expected_hook"),
    [("v0.10.2", "environment_variable"), ("v0.28.0", "engine_argument")],
)
def test_kernel_gap_engine_uses_selected_version_profiler_hook(
    monkeypatch, tmp_path, version, expected_hook
):
    trace_events = [
        {
            "cat": "cuda_runtime",
            "name": "cudaGraphLaunch",
            "ts": 0.0,
            "dur": 10.0,
            "args": {"correlation": 1},
        },
        {
            "cat": "kernel",
            "name": "first_kernel",
            "ts": 11.0,
            "dur": 1.0,
            "args": {"correlation": 1},
        },
        {
            "cat": "kernel",
            "name": "second_kernel",
            "ts": 13.0,
            "dur": 1.0,
            "args": {"correlation": 1},
        },
    ]
    captured = {}
    _install_fake_vllm(monkeypatch, captured, trace_events=trace_events)
    monkeypatch.delenv("VLLM_TORCH_PROFILER_DIR", raising=False)

    engine_args = {"tensor_parallel_size": 1, "worker_extension_cls": "deployment.CustomExtension"}
    gaps = vllm_decode_graph_gaps(
        "qwen2_dense_test",
        engine_args,
        None,
        4,
        tmp_path,
        vllm_version=version,
    )

    assert gaps == {"rank0.pt.trace.json.gz": [pytest.approx(1.0)]}
    assert captured["tensor_parallel_size"] == 1
    assert captured["worker_extension_cls"] == engine_args["worker_extension_cls"]
    if expected_hook == "engine_argument":
        assert captured["profiler_config"] == {
            "profiler": "torch",
            "torch_profiler_dir": str(tmp_path / "vllm_traces"),
        }
        assert "VLLM_TORCH_PROFILER_DIR" not in __import__("os").environ
    else:
        assert "profiler_config" not in captured
        assert __import__("os").environ["VLLM_TORCH_PROFILER_DIR"] == str(
            tmp_path / "vllm_traces"
        )


def test_v028_profiler_config_preserves_existing_engine_options(tmp_path):
    original = {
        "tensor_parallel_size": 2,
        "profiler_config": {"max_iterations": 3, "ignore_frontend": True},
    }
    configured = configure_vllm_profiler(original, "v0.28.0", tmp_path / "traces")

    assert configured == {
        "tensor_parallel_size": 2,
        "profiler_config": {
            "max_iterations": 3,
            "ignore_frontend": True,
            "profiler": "torch",
            "torch_profiler_dir": str(tmp_path / "traces"),
        },
    }
    assert original["profiler_config"] == {
        "max_iterations": 3,
        "ignore_frontend": True,
    }


def test_v028_collection_rejects_conflicting_extension_before_engine_start(monkeypatch, tmp_path):
    captured = {}
    _install_fake_vllm(monkeypatch, captured, trace_events=[])
    engine_args = {"tensor_parallel_size": 2, "worker_extension_cls": "deployment.CustomExtension"}
    with pytest.raises(ValueError, match="conflicting caller-supplied extension.*deployment.CustomExtension"):
        vllm_decode_graph_gaps(
            "qwen2_dense_test", engine_args, None, 4, tmp_path,
            vllm_version="v0.28.0", attestation_ctx={},
        )
    assert captured == {}
    assert engine_args == {
        "tensor_parallel_size": 2, "worker_extension_cls": "deployment.CustomExtension",
    }
    assert not (tmp_path / "model").exists()


def test_step5_kernel_gap_profiler_hook_remains_unsupported(tmp_path):
    with pytest.raises(ValueError, match="does not define a native profiler hook for 'step-5-preview'"):
        configure_vllm_profiler({}, "step-5-preview", tmp_path)
