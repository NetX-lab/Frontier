"""Shared pytest fixtures for Frontier-Flash tests.

Reuses precompiled H200 `.flut` files from ``FRONTIER_FLASH_TEST_FLUT_DIR`` when
present, otherwise compiles them on demand into a session temp directory so all
tests under ``tests/flash/`` are self-contained inside the repository.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

import pytest

FRONTIER_ROOT = Path(__file__).resolve().parents[2]

_FLUT_FILENAMES: Dict[str, str] = {
    "dsv4_ep32": "dsv4_h200_tp8_dp4_ep32.flut",
    "dsv4_ep16": "dsv4_h200_tp8_dp2_ep16.flut",
    "llama2_7b": "llama2_7b_h200_tp1.flut",
    "llama2_7b_16k": "llama2_7b_h200_tp1_16k.flut",
    "qwen3_235b": "qwen3_235b_h200_tp8_ep1.flut",
}


@pytest.fixture(scope="session")
def flash_flut_paths(tmp_path_factory: pytest.TempPathFactory) -> Dict[str, Path]:
    from frontier.flash.lut_compiler import compile_dsv4_flut, compile_standard_flut

    override = os.environ.get("FRONTIER_FLASH_TEST_FLUT_DIR")
    base_dir = Path(override) if override else tmp_path_factory.mktemp("flut")
    base_dir.mkdir(parents=True, exist_ok=True)
    paths = {k: base_dir / fn for k, fn in _FLUT_FILENAMES.items()}

    if not paths["dsv4_ep32"].is_file():
        compile_dsv4_flut(
            frontier_root=FRONTIER_ROOT,
            output_path=paths["dsv4_ep32"],
            vllm_version="v0.28.0",
            model_name="deepseek-ai/DeepSeek-V4-Flash",
            device="h200",
            tp=8,
            dp=4,
            ep=32,
            block_size=256,
            n_estimators=32,
            max_depth=12,
        )
    if not paths["dsv4_ep16"].is_file():
        compile_dsv4_flut(
            frontier_root=FRONTIER_ROOT,
            output_path=paths["dsv4_ep16"],
            vllm_version="v0.28.0",
            model_name="deepseek-ai/DeepSeek-V4-Flash",
            device="h200",
            tp=8,
            dp=2,
            ep=16,
            block_size=256,
            n_estimators=32,
            max_depth=12,
        )
    if not paths["llama2_7b"].is_file():
        compile_standard_flut(
            frontier_root=FRONTIER_ROOT,
            output_path=paths["llama2_7b"],
            vllm_version="v0.10.2",
            model_name="llama2_7b_dense_example",
            device="h200",
            tp=1,
            dp=1,
            ep=1,
            block_size=16,
            n_estimators=32,
            max_depth=16,
        )
    if not paths["llama2_7b_16k"].is_file():
        compile_standard_flut(
            frontier_root=FRONTIER_ROOT,
            output_path=paths["llama2_7b_16k"],
            vllm_version="v0.10.2",
            model_name="llama2_7b_dense_example",
            device="h200",
            tp=1,
            dp=1,
            ep=1,
            block_size=16,
            max_num_batched_tokens=16384,
            n_estimators=32,
            max_depth=16,
        )
    if not paths["qwen3_235b"].is_file():
        compile_standard_flut(
            frontier_root=FRONTIER_ROOT,
            output_path=paths["qwen3_235b"],
            vllm_version="v0.10.2",
            model_name="Qwen3-235B-A22B",
            device="h200",
            tp=8,
            dp=1,
            ep=1,
            block_size=16,
            n_estimators=32,
            max_depth=16,
        )
    return paths
