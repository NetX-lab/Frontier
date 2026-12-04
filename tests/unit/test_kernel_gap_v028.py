"""CPU checks for versioned kernel-gap profiling and TP-row publication."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pandas as pd
import pytest

from frontier.execution_time_predictor.kernel_gap import read_kernel_gap_ms
from frontier.profiling.other_overhead.kernel_gap.main import (
    configure_vllm_profiler,
    load_current_kernel_gap_rows,
    merge_kernel_gap_rows,
    vllm_decode_graph_gaps,
)
from tests.helpers.provenance_fixtures import publish_test_generation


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

    engine_args = {"tensor_parallel_size": 1}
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


def _gap_rows(tp: int, eager: float, graph: float) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "execution_mode": "eager",
                "num_tensor_parallel_workers": tp,
                "kernel_gap_us": eager,
            },
            {
                "execution_mode": "cuda_graph",
                "num_tensor_parallel_workers": tp,
                "kernel_gap_us": graph,
            },
        ]
    )


def test_kernel_gap_generation_carries_two_tp_sizes_and_reader_selects_each(
    tmp_path,
):
    root = tmp_path / "kernel_gap_root"
    first = _gap_rows(1, 1.0, 0.5)
    publish_test_generation(
        root,
        "kernel_gap",
        {"kernel_gap.csv": first.to_csv(index=False)},
        vllm_version_label="v0.28.0",
        measurement_family="KERNEL_ONLY",
    )

    carried = load_current_kernel_gap_rows(root / "kernel_gap.csv")
    merged = merge_kernel_gap_rows(carried, _gap_rows(2, 2.0, 0.75))
    publish_test_generation(
        root,
        "kernel_gap",
        {"kernel_gap.csv": merged.to_csv(index=False)},
        vllm_version_label="v0.28.0",
        measurement_family="KERNEL_ONLY",
    )

    result = load_current_kernel_gap_rows(root / "kernel_gap.csv")
    assert sorted(result["num_tensor_parallel_workers"].unique()) == [1, 2]
    assert len(result) == 4
    assert read_kernel_gap_ms(str(root / "kernel_gap.csv"), 1) == pytest.approx(
        {"eager": 0.001, "cuda_graph": 0.0005}
    )
    assert read_kernel_gap_ms(str(root / "kernel_gap.csv"), 2) == pytest.approx(
        {"eager": 0.002, "cuda_graph": 0.00075}
    )


def test_kernel_gap_generation_rejects_changed_duplicate_tp_rows():
    with pytest.raises(ValueError, match="duplicate kernel-gap key"):
        merge_kernel_gap_rows(_gap_rows(1, 1.0, 0.5), _gap_rows(1, 1.1, 0.5))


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
