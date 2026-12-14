"""Pure-CPU unit tests for isolated attention runners, NO_OP removal, and version guards."""

from __future__ import annotations

import ast
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

from frontier.config.vllm_versions import VLLM_VERSIONS
from frontier.profiling.attention.runners import (
    AttentionRunnerSpec,
    infer_attention_platform,
    inspect_attention_runner_spec,
    load_attention_runner,
    resolve_attention_runner_spec,
)
from frontier.profiling.vllm_adapters import (
    get_active_vllm_op_adapter,
    reset_active_vllm_op_adapter,
)
from frontier.provenance.contract import get_operation_contract

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNERS_DIR = REPO_ROOT / "frontier/profiling/attention/runners"


@pytest.fixture(autouse=True)
def _clean_adapter():
    reset_active_vllm_op_adapter()
    yield
    reset_active_vllm_op_adapter()


def test_runners_init_imports_pure_cpu_with_blocked_gpu_packages():
    script = """
import importlib, sys
blocked = {"torch", "vllm", "flashinfer", "ray"}
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in blocked:
            raise ModuleNotFoundError(f"blocked {name!r}", name=name)
sys.meta_path.insert(0, Block())
importlib.import_module("frontier.profiling.attention.runners")
importlib.import_module("frontier.profiling.attention.runners.v0_10_2_standalone")
importlib.import_module("frontier.profiling.attention.main")
"""
    res = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, res.stderr


def test_attention_runners_ast_no_unconditional_gpu_imports_and_main_size_bound():
    forbidden = {"torch", "vllm", "flashinfer", "ray"}
    for path in (RUNNERS_DIR / "__init__.py", RUNNERS_DIR / "v0_10_2_standalone.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, path
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, path

    main_lines = (REPO_ROOT / "frontier/profiling/attention/main.py").read_text(
        encoding="utf-8"
    ).splitlines()
    assert len(main_lines) < 2000


def test_runner_spec_matrix_enforces_v0102_only_admissibility():
    cuda_ok = inspect_attention_runner_spec("v0.10.2", "FLASHINFER", platform="cuda")
    assert isinstance(cuda_ok, AttentionRunnerSpec)
    assert cuda_ok.supported is True
    assert cuda_ok.runner_module == "frontier.profiling.attention.runners.v0_10_2_standalone"
    assert resolve_attention_runner_spec("v0.10.2", "FLASHINFER", platform="cuda") == cuda_ok
    runner = load_attention_runner("v0.10.2", "FLASHINFER", platform="cuda")
    assert runner.__name__ == "frontier.profiling.attention.runners.v0_10_2_standalone"

    rocm_ok = inspect_attention_runner_spec("v0.10.2", "VLLM_ROCM", platform="rocm")
    assert rocm_ok.supported is True
    assert rocm_ok.runner_module == "frontier.profiling.attention.runners.v0_10_2_standalone"
    assert infer_attention_platform("VLLM_ROCM") == "rocm"
    assert infer_attention_platform("FLASHINFER") == "cuda"

    blocked_cases = [
        ("v0.28.0", "FLASHINFER", "cuda"),
        ("step-5-preview", "FLASHINFER", "cuda"),
        ("v0.10.2", "FLASHINFER", "rocm"),
        ("v0.10.2", "VLLM_ROCM", "cuda"),
        ("v0.28.0", "VLLM_ROCM", "rocm"),
        ("v0.10.2", "NO_OP", "cuda"),
        ("v0.10.2", "FLASHINFER_MLA", "cuda"),
    ]
    for version, backend, platform in blocked_cases:
        spec = inspect_attention_runner_spec(version, backend, platform=platform)
        assert spec.supported is False, (version, backend, platform)
        assert spec.blocked_reason
        with pytest.raises(RuntimeError):
            resolve_attention_runner_spec(version, backend, platform=platform)
        with pytest.raises(RuntimeError):
            load_attention_runner(version, backend, platform=platform)


def test_v0280_attention_main_fails_closed_and_quarantines_outside_data(monkeypatch, tmp_path):
    from frontier.profiling.attention import main as attn_main

    # 1. Fails closed before check_vllm_version or GPU discovery.
    monkeypatch.setattr(
        attn_main,
        "check_vllm_version",
        lambda *_a, **_k: pytest.fail("check_vllm_version must not run for blocked v0.28.0"),
    )
    monkeypatch.setattr(
        attn_main,
        "require_profiling_dependencies",
        lambda *_a, **_k: pytest.fail("dependency check must not precede runner spec check"),
    )
    monkeypatch.setattr(
        attn_main,
        "_get_available_gpus",
        lambda *_a, **_k: pytest.fail("GPU discovery must not precede runner spec check"),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "attention",
            "--vllm_version",
            "v0.28.0",
            "--attention_backend",
            "FLASHINFER",
            "--output_dir",
            str(tmp_path),
            "--device",
            "h200",
            "--disable_ray",
        ],
    )
    with pytest.raises(RuntimeError):
        attn_main.main()
    assert not list(tmp_path.rglob("*.csv"))

    # 2. --allow_unverified_runtime outside data/profiling/vllm writes quarantine only.
    quarantine_root = tmp_path / "debug_sandbox"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "attention",
            "--vllm_version",
            "v0.28.0",
            "--attention_backend",
            "FLASHINFER",
            "--output_dir",
            str(quarantine_root),
            "--device",
            "h200",
            "--disable_ray",
            "--allow_unverified_runtime",
        ],
    )
    attn_main.main()
    quarantines = list(quarantine_root.rglob("*.unverified_debug.json"))
    assert len(quarantines) == 1
    assert not list(quarantine_root.rglob("*.csv"))
    payload = json.loads(quarantines[0].read_text(encoding="utf-8"))
    assert payload["vllm_version_label"] == "v0.28.0"

    # 3. --allow_unverified_runtime inside data/profiling/vllm/ fails closed.
    prod_root = REPO_ROOT / "data/profiling/vllm/v0.28.0"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "attention",
            "--vllm_version",
            "v0.28.0",
            "--attention_backend",
            "FLASHINFER",
            "--output_dir",
            str(prod_root),
            "--device",
            "h200",
            "--disable_ray",
            "--allow_unverified_runtime",
        ],
    )
    with pytest.raises((ValueError, RuntimeError)):
        attn_main.main()


def test_no_op_removed_and_fail_closed_across_attention_surfaces(monkeypatch):
    from frontier.profiling.attention import main as attn_main
    from frontier.profiling.attention.standalone.backends import factory

    example_sh = (REPO_ROOT / "examples/profiling/profile_attention_chunked_prefill.sh").read_text(
        encoding="utf-8"
    )
    assert 'ATTENTION_BACKEND="${ATTENTION_BACKEND:-FLASHINFER}"' in example_sh
    assert 'ATTENTION_BACKEND="${ATTENTION_BACKEND:-NO_OP}"' not in example_sh
    assert factory.ATTENTION_BACKEND == factory.AttentionBackend.FLASHINFER

    # CLI validation checks --vllm_mla_cuda_op_log first, then rejects NO_OP.
    mla_args = attn_main.parse_args(
        [
            "--vllm_version",
            "v0.10.2",
            "--attention_backend",
            "NO_OP",
            "--vllm_mla_cuda_op_log",
            "ops.jsonl",
            "--models",
            "deepseek-v3",
            "--num_tensor_parallel_workers",
            "1",
        ]
    )
    with pytest.raises(ValueError, match="requires --attention_backend FLASHINFER_MLA"):
        attn_main._validate_cli_conflicts(mla_args)

    noop_args = attn_main.parse_args(
        ["--vllm_version", "v0.10.2", "--attention_backend", "NO_OP"]
    )
    with pytest.raises(ValueError, match="NO_OP"):
        attn_main._validate_cli_conflicts(noop_args)

    # NoOpAttentionWrapper fails closed on CPU stub
    fake_torch = ModuleType("torch")
    fake_torch.Tensor = object
    fake_torch.dtype = object
    fake_torch.device = lambda s: s
    fake_torch.nn = SimpleNamespace(Module=object, Parameter=object)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    for mod_name in (
        "frontier.profiling.attention.standalone.backends.base_attention_wrapper",
        "frontier.profiling.attention.standalone.backends.no_op_attention_wrapper",
    ):
        monkeypatch.delitem(sys.modules, mod_name, raising=False)
    noop_mod = importlib.import_module(
        "frontier.profiling.attention.standalone.backends.no_op_attention_wrapper"
    )
    try:
        wrapper = noop_mod.NoOpAttentionWrapper()
        with pytest.raises(RuntimeError, match="NO_OP"):
            wrapper.init(SimpleNamespace(), SimpleNamespace(), 16, "cuda")
        with pytest.raises(RuntimeError, match="NO_OP"):
            wrapper.forward(None, None, None, None)
    finally:
        for mod_name in (
            "frontier.profiling.attention.standalone.backends.base_attention_wrapper",
            "frontier.profiling.attention.standalone.backends.no_op_attention_wrapper",
        ):
            sys.modules.pop(mod_name, None)


def test_flashinfer_attention_wrapper_fail_closed_lazy_loaders(monkeypatch):
    fake_torch = ModuleType("torch")
    fake_torch.device = lambda s: s
    fake_torch.Tensor = object
    fake_torch.float32 = "float32"
    fake_torch.uint8 = "uint8"
    fake_torch.tensor = lambda *a, **k: SimpleNamespace()
    fake_torch.empty = lambda *a, **k: SimpleNamespace()
    fake_torch.empty_like = lambda q: q
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "flashinfer", None)
    monkeypatch.setitem(sys.modules, "vllm", None)
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backends.utils", None)
    monkeypatch.setitem(sys.modules, "vllm._custom_ops", None)
    sys.modules.pop(
        "frontier.profiling.attention.standalone.backends.flashinfer_attention_wrapper",
        None,
    )
    fi_mod = importlib.import_module(
        "frontier.profiling.attention.standalone.backends.flashinfer_attention_wrapper"
    )
    assert not hasattr(fi_mod, "HAS_FLASHINFER")
    assert not hasattr(fi_mod, "HAS_VLLM")
    assert callable(fi_mod._load_flashinfer_wrappers)
    assert callable(fi_mod._load_vllm_attention_ops)

    fi = fi_mod.FlashinferAttentionWrapper()
    with pytest.raises(ImportError, match="flashinfer is not installed"):
        fi.init(SimpleNamespace(), SimpleNamespace(), 16, "cuda")

    fake_flashinfer = ModuleType("flashinfer")
    fake_flashinfer.BatchPrefillWithPagedKVCacheWrapper = object
    fake_flashinfer.BatchDecodeWithPagedKVCacheWrapper = object
    monkeypatch.setitem(sys.modules, "flashinfer", fake_flashinfer)
    with pytest.raises(ImportError, match="vLLM is required"):
        fi.init(SimpleNamespace(), SimpleNamespace(), 16, "cuda")

    fi.is_metadata_initialized = True
    fi._uses_latent_mla = False
    with pytest.raises(ImportError, match="reshape_and_cache_flash"):
        fi.forward(SimpleNamespace(), SimpleNamespace(), SimpleNamespace(), SimpleNamespace())


def test_v0102_standalone_binds_adapter_and_propagates_vllm_version(monkeypatch, tmp_path):
    from frontier.profiling.attention.runners import v0_10_2_standalone
    from frontier.profiling.common.model_config import ModelConfig

    created = []

    class FakeWrapper:
        def __init__(self, **kwargs):
            created.append((kwargs, get_active_vllm_op_adapter().vllm_version))

        def profile(self, attn_input):
            return {"batch_size": attn_input.batch_size}

        def attest_runtime(self, **kwargs):
            return {"ok": kwargs["vllm_version"]}

    monkeypatch.setitem(
        sys.modules,
        "frontier.profiling.attention.standalone.attention_wrapper",
        SimpleNamespace(AttentionWrapper=FakeWrapper),
    )
    monkeypatch.setattr(v0_10_2_standalone, "_CUDA_INITIALIZED", False)
    monkeypatch.setattr(v0_10_2_standalone, "_CUDA_GPU_ID", None)
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(set_device=lambda _i: None, current_device=lambda: 0))
    monkeypatch.setattr(v0_10_2_standalone, "_resolve_torch", lambda: fake_torch)

    v0_10_2_standalone._worker_init_gpu(0, 0, vllm_version="v0.10.2")
    assert get_active_vllm_op_adapter().vllm_version == "v0.10.2"

    reset_active_vllm_op_adapter()
    wrapper_args = {
        "tensor_parallel_size": 1,
        "max_num_blocks": 8,
        "max_model_len": 64,
        "block_size": 16,
        "attention_backend": "FLASHINFER",
        "dtype": "bfloat16",
        "profile_method": "cuda_event",
        "output_dir": str(tmp_path),
        "vllm_version": "v0.10.2",
    }
    res = v0_10_2_standalone._worker_profile_attention_task(
        (
            0,
            0,
            ModelConfig.from_model_name("qwen2_dense_test").to_dict(),
            wrapper_args,
            {"batch_size": 1, "prefill_chunk_size": 16, "kv_cache_size": 0, "is_prefill": True},
        )
    )
    assert res == {"batch_size": 1}
    assert created[-1][0]["vllm_version"] == "v0.10.2"
    assert created[-1][1] == "v0.10.2"


def test_specialized_attention_supported_vllm_versions_match_contracts():
    cases = [
        ("frontier.profiling.attention.dsa.main", ("v0.28.0",), "dsa_attention", "cuda", "native"),
        ("frontier.profiling.attention.dsa.full_dummy", ("v0.28.0",), "dsa_attention", "cuda", "standalone"),
        ("frontier.profiling.attention.dsv4_attn.main", ("v0.28.0",), "dsv4_attention", "cuda", "native"),
        ("frontier.profiling.attention.step5_attn.main", ("step-5-preview",), "step5_attention", "cuda", "native"),
        ("frontier.profiling.attention.gdn.main", ("v0.10.2",), "gdn_attention", "rocm", "native"),
    ]
    for mod_name, expected, op_family, platform, mode in cases:
        mod = importlib.import_module(mod_name)
        assert mod.SUPPORTED_VLLM_VERSIONS == expected
        for version in expected:
            contract = get_operation_contract(
                vllm_version_label=version,
                platform=platform,
                op_family=op_family,
                mode=mode,
            )
            assert contract.admissible_for_timing is True


def test_attention_dry_run_pure_cpu_across_all_vllm_versions_exposes_runner_metadata():
    script = """
import importlib, json, sys
blocked = {"torch", "vllm", "flashinfer", "ray"}
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in blocked:
            raise ModuleNotFoundError(name)
sys.meta_path.insert(0, Block())
from frontier.profiling.attention import main as attn_main
out = {}
for version in ("v0.10.2", "v0.28.0", "step-5-preview"):
    args = attn_main.parse_args([
        "--vllm_version", version,
        "--models", "qwen2_dense_test",
        "--num_tensor_parallel_workers", "1",
        "--max_seq_len", "64",
        "--max_model_len", "64",
        "--precision", "BF16",
        "--dry_run",
    ])
    out[version] = attn_main._dry_run(args)
print(json.dumps(out))
"""
    res = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, res.stderr
    import re

    match = re.search(r"^\{", res.stdout, re.MULTILINE)
    assert match is not None, res.stdout
    payload = json.loads(res.stdout[match.start():])
    assert payload["v0.10.2"]["runner_supported"] is True
    assert payload["v0.28.0"]["runner_supported"] is True
    assert payload["v0.28.0"]["execution_mode"] == "native"
    assert payload["step-5-preview"]["runner_supported"] is False
    assert set(payload) == set(VLLM_VERSIONS)
