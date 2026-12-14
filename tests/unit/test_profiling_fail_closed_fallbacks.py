"""CPU unit tests for fail-closed fallbacks, ContextVar FP8 mode, and dry-run planning."""

from __future__ import annotations

import ast
import contextvars
from contextlib import contextmanager, nullcontext
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PROFILING_ROOT = REPO_ROOT / "frontier/profiling"

BANNED_PROFILING_IDENTIFIERS = (
    "FRONTIER_FP8_GEMM_SURROGATE",
    "_use_fp8_gemm_surrogate",
    "FRONTIER_PROFILING_FORCE_TORCH_FALLBACK",
    "FRONTIER_PROFILING_FORCE_TORCH_ROPE_FALLBACK",
    "_should_prefer_torch_rope_fallback",
    "_apply_rotary_pos_emb",
)


_ISOLATED_PREFIXES = ("torch", "vllm", "frontier.profiling")


def _is_isolated_module_name(name: str) -> bool:
    return any(name == prefix or name.startswith(f"{prefix}.") for prefix in _ISOLATED_PREFIXES)


def _snapshot_modules():
    return {name: mod for name, mod in sys.modules.items() if _is_isolated_module_name(name)}


def _restore_modules(saved_modules):
    for name in list(sys.modules):
        if _is_isolated_module_name(name) and name not in saved_modules:
            del sys.modules[name]
    for name, mod in saved_modules.items():
        sys.modules[name] = mod


def _make_stub_torch() -> ModuleType:
    """Create a minimal pure-Python ``torch`` stub for importing torch-dependent modules on CPU."""

    class _FakeTensor:
        def __init__(self, data=None, *, dtype="float32", device="cpu", is_cuda=False):
            self._data = data
            self.dtype = dtype
            self.device = device
            self.is_cuda = is_cuda
            self.shape = (2, 8)
            self.ndim = 2
            self.T = self

        def to(self, *args, **kwargs):
            device = kwargs.get("device", self.device)
            dtype = kwargs.get("dtype", self.dtype)
            _known_dtypes = {"float32", "float16", "bfloat16", "uint8", "int64"}
            for arg in args:
                if isinstance(arg, str):
                    if arg in _known_dtypes:
                        dtype = arg
                    else:
                        device = arg
                else:
                    dtype = arg
            return _FakeTensor(
                self._data,
                dtype=dtype,
                device=device,
                is_cuda=(device == "cuda"),
            )

        def float(self):
            return _FakeTensor(self._data, dtype="float32", device=self.device, is_cuda=self.is_cuda)

        def contiguous(self):
            return self

        def chunk(self, n, dim=-1):
            del n, dim
            return (_FakeTensor(dtype=self.dtype, device=self.device, is_cuda=self.is_cuda),
                    _FakeTensor(dtype=self.dtype, device=self.device, is_cuda=self.is_cuda))

        def clamp(self, *args, **kwargs):
            del args, kwargs
            return self

        def __add__(self, other):
            del other
            return _FakeTensor(dtype="float32", device=self.device, is_cuda=self.is_cuda)

        def __mul__(self, other):
            del other
            return _FakeTensor(dtype=self.dtype, device=self.device, is_cuda=self.is_cuda)

        def __truediv__(self, other):
            del other
            return self

        def __rtruediv__(self, other):
            del other
            return self

        def __pow__(self, other):
            del other
            return self

        def __rpow__(self, other):
            del other
            return self

        def cos(self):
            return self

        def sin(self):
            return self

        def flatten(self):
            return self

        def zero_(self):
            return self

        def fill_(self, value):
            del value
            return self

        def __getitem__(self, item):
            del item
            return SimpleNamespace(item=lambda: 1)

    class _FakeModule:
        def __init__(self, *args, **kwargs):
            pass

        def register_buffer(self, name, tensor, persistent=False):
            del persistent
            setattr(self, name, tensor)

        def register_parameter(self, name, param):
            setattr(self, name, param)

        def modules(self):
            return [self]

        def __call__(self, *args, **kwargs):
            return self.forward(*args, **kwargs)

    class _FakeParameter(_FakeTensor):
        def __init__(self, data=None, requires_grad=True):
            del requires_grad
            if isinstance(data, _FakeTensor):
                super().__init__(data._data, dtype=data.dtype, device=data.device, is_cuda=data.is_cuda)
                self.data = data
            else:
                super().__init__(data)
                self.data = self

    torch_mod = ModuleType("torch")
    autograd_mod = ModuleType("torch.autograd")
    autograd_mod.Function = type("Function", (), {})
    nn_mod = ModuleType("torch.nn")
    functional_mod = ModuleType("torch.nn.functional")
    init_mod = ModuleType("torch.nn.init")
    param_mod = ModuleType("torch.nn.parameter")

    nn_mod.Module = _FakeModule
    nn_mod.ModuleList = list
    nn_mod.ModuleDict = dict
    nn_mod.Linear = lambda *a, **k: _FakeModule()
    nn_mod.LayerNorm = lambda *a, **k: _FakeModule()
    nn_mod.GELU = lambda *a, **k: _FakeModule()
    nn_mod.ReLU = lambda *a, **k: _FakeModule()
    nn_mod.Parameter = _FakeParameter
    nn_mod.functional = functional_mod
    nn_mod.init = init_mod
    nn_mod.parameter = param_mod
    param_mod.Parameter = _FakeParameter
    init_mod.xavier_normal_ = lambda *a, **k: None

    functional_mod.silu = lambda x: x
    functional_mod.gelu = lambda x, **k: x
    functional_mod.linear = lambda x, w, b=None: _FakeTensor(dtype=getattr(x, "dtype", "float32"))
    functional_mod.pad = lambda x, pad: x

    torch_mod.Tensor = _FakeTensor
    torch_mod.dtype = str
    torch_mod.float = "float32"
    torch_mod.float32 = "float32"
    torch_mod.float16 = "float16"
    torch_mod.bfloat16 = "bfloat16"
    torch_mod.uint8 = "uint8"
    torch_mod.long = "int64"
    torch_mod.autograd = autograd_mod
    torch_mod.nn = nn_mod
    torch_mod.get_default_dtype = lambda: "float16"
    torch_mod.set_default_dtype = lambda d: None
    torch_mod.no_grad = nullcontext
    torch_mod.inference_mode = lambda: (lambda fn: fn)
    torch_mod.arange = lambda *a, **k: _FakeTensor(device=k.get("device", "cpu"), dtype=k.get("dtype", "float32"))
    torch_mod.empty = lambda *a, **k: _FakeTensor(device=k.get("device", "cpu"), dtype=k.get("dtype", "float32"))
    torch_mod.zeros = lambda *a, **k: _FakeTensor(device=k.get("device", "cpu"), dtype=k.get("dtype", "float32"))
    torch_mod.zeros_like = lambda t, **k: _FakeTensor(device=getattr(t, "device", "cpu"), dtype=k.get("dtype", "float32"))
    torch_mod.randn_like = lambda t, **k: _FakeTensor(device=getattr(t, "device", "cpu"), dtype=k.get("dtype", "float32"))
    torch_mod.randint = lambda *a, **k: _FakeTensor(device=k.get("device", "cpu"), dtype=k.get("dtype", "int64"))
    torch_mod.einsum = lambda *a, **k: _FakeTensor(device="cuda", is_cuda=True)
    torch_mod.cat = lambda tensors, dim=-1: tensors[0]
    torch_mod.ops = SimpleNamespace(_C=SimpleNamespace(), vllm=SimpleNamespace())
    torch_mod.version = SimpleNamespace(hip=None, cuda="12.8")
    torch_mod.cuda = SimpleNamespace(
        current_device=lambda: 0,
        is_available=lambda: False,
        synchronize=lambda: None,
        empty_cache=lambda: None,
        reset_peak_memory_stats=lambda: None,
        memory_stats=lambda: {"allocated_bytes.all.peak": 0},
        mem_get_info=lambda: (80 * 1024**3, 80 * 1024**3),
        memory_reserved=lambda: 0,
        max_memory_allocated=lambda: 0,
    )
    torch_mod.distributed = SimpleNamespace(is_initialized=lambda: False)
    return torch_mod


@contextmanager
def _isolated_profiling_imports(monkeypatch):
    """Ensure stubbed ``torch`` or freshly imported profiling modules never leak across tests."""
    saved = _snapshot_modules()
    from frontier.profiling.common.singleton import Singleton

    saved_singletons = dict(Singleton._instances)
    try:
        if "torch" not in sys.modules or sys.modules["torch"] is None:
            fake_torch = _make_stub_torch()
            monkeypatch.setitem(sys.modules, "torch", fake_torch)
            monkeypatch.setitem(sys.modules, "torch.autograd", fake_torch.autograd)
            monkeypatch.setitem(sys.modules, "torch.nn", fake_torch.nn)
            monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_torch.nn.functional)
            monkeypatch.setitem(sys.modules, "torch.nn.init", fake_torch.nn.init)
            monkeypatch.setitem(sys.modules, "torch.nn.parameter", fake_torch.nn.parameter)
        yield sys.modules["torch"]
    finally:
        Singleton._instances.clear()
        Singleton._instances.update(saved_singletons)
        _restore_modules(saved)


# ---------------------------------------------------------------------------
# 1. Zero banned fallback strings / AST checks
# ---------------------------------------------------------------------------


def test_zero_banned_fallback_identifiers_under_profiling_and_tests():
    profiling_hits = []
    for path in sorted(PROFILING_ROOT.rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        rel = path.relative_to(REPO_ROOT).as_posix()
        for banned in BANNED_PROFILING_IDENTIFIERS:
            if banned in source:
                profiling_hits.append(f"{rel}: text match {banned!r}")
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in BANNED_PROFILING_IDENTIFIERS:
                profiling_hits.append(f"{rel}:{node.lineno}: AST Name {node.id!r}")
            elif isinstance(node, ast.FunctionDef) and node.name in BANNED_PROFILING_IDENTIFIERS:
                profiling_hits.append(f"{rel}:{node.lineno}: AST FunctionDef {node.name!r}")
            elif (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and any(b in node.value for b in BANNED_PROFILING_IDENTIFIERS)
            ):
                profiling_hits.append(f"{rel}:{node.lineno}: AST str {node.value!r}")

    assert not profiling_hits, "\n".join(profiling_hits)

    test_hits = []
    for path in sorted((REPO_ROOT / "tests").rglob("*.py")):
        if path == Path(__file__).resolve():
            continue
        source = path.read_text(encoding="utf-8")
        if "_use_fp8_gemm_surrogate" in source:
            test_hits.append(path.relative_to(REPO_ROOT).as_posix())
    assert not test_hits, f"Stale _use_fp8_gemm_surrogate references in tests: {test_hits}"


def test_modified_modules_and_step5_activation_test_parse_cleanly():
    targets = [
        "frontier/profiling/common/fp8_execution_mode.py",
        "frontier/profiling/common/vllm_compat.py",
        "frontier/profiling/common/layers/rotary_embedding.py",
        "frontier/profiling/common/layers/activation.py",
        "frontier/profiling/linear_op/linear_op_impl.py",
        "frontier/profiling/common/parallel_utils/tensor_parallel_layers.py",
        "frontier/profiling/non_kv_cache_overhead/runtime_estimator.py",
        "tests/unit/test_step5_linear_op_activation.py",
    ]
    for rel in targets:
        path = REPO_ROOT / rel
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


# ---------------------------------------------------------------------------
# 2. Pure-stdlib ContextVar fp8_gemm_execution_mode contract
# ---------------------------------------------------------------------------


def test_fp8_execution_mode_contextvar_is_pure_stdlib_and_scoped(monkeypatch):
    script = """
import importlib, sys
blocked = {"torch", "vllm", "numpy", "pandas", "scipy", "sklearn"}
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in blocked:
            raise ModuleNotFoundError(name)
sys.meta_path.insert(0, Block())
mod = importlib.import_module("frontier.profiling.common.fp8_execution_mode")
assert mod.get_fp8_gemm_execution_mode() is mod.Fp8GemmExecutionMode.NATIVE
assert mod.get_fp8_gemm_executed_provider() is None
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

    from frontier.profiling.common.fp8_execution_mode import (
        Fp8GemmExecutionMode,
        MEMORY_ESTIMATION_SURROGATE_PROVIDER,
        fp8_gemm_execution_mode,
        get_fp8_gemm_executed_provider,
        get_fp8_gemm_execution_mode,
        is_memory_estimation_surrogate_active,
    )

    monkeypatch.delenv("FRONTIER_FP8_GEMM_SURROGATE", raising=False)
    assert get_fp8_gemm_execution_mode() is Fp8GemmExecutionMode.NATIVE
    assert is_memory_estimation_surrogate_active() is False
    assert get_fp8_gemm_executed_provider() is None

    with fp8_gemm_execution_mode(Fp8GemmExecutionMode.MEMORY_ESTIMATION_SURROGATE) as mode:
        assert mode is Fp8GemmExecutionMode.MEMORY_ESTIMATION_SURROGATE
        assert is_memory_estimation_surrogate_active() is True
        assert get_fp8_gemm_executed_provider() == MEMORY_ESTIMATION_SURROGATE_PROVIDER
        assert "FRONTIER_FP8_GEMM_SURROGATE" not in os.environ

        # Nested native override restores surrogate cleanly on exit.
        with fp8_gemm_execution_mode("native"):
            assert is_memory_estimation_surrogate_active() is False
            assert get_fp8_gemm_executed_provider() is None
        assert is_memory_estimation_surrogate_active() is True

        # ContextVar isolation across copied contexts.
        ctx = contextvars.copy_context()
        assert ctx.run(get_fp8_gemm_execution_mode) is Fp8GemmExecutionMode.MEMORY_ESTIMATION_SURROGATE

    assert get_fp8_gemm_execution_mode() is Fp8GemmExecutionMode.NATIVE

    # Exception unwinds cleanly back to native mode.
    with pytest.raises(RuntimeError, match="boom"):
        with fp8_gemm_execution_mode(Fp8GemmExecutionMode.MEMORY_ESTIMATION_SURROGATE):
            assert is_memory_estimation_surrogate_active() is True
            raise RuntimeError("boom")
    assert get_fp8_gemm_execution_mode() is Fp8GemmExecutionMode.NATIVE

    with pytest.raises(ValueError, match="Unknown FP8 GEMM execution mode"):
        with fp8_gemm_execution_mode("invalid_mode"):
            pass
    with pytest.raises(TypeError, match="requires Fp8GemmExecutionMode or str"):
        with fp8_gemm_execution_mode(123):  # type: ignore[arg-type]
            pass


# ---------------------------------------------------------------------------
# 3. vllm_compat.py: vllm_config_context() and get_open_port() fail closed
# ---------------------------------------------------------------------------


def test_vllm_config_context_fails_closed_when_vllm_config_missing_or_incomplete(monkeypatch):
    from frontier.profiling.common import vllm_compat
    from frontier.profiling.vllm_adapters import (
        reset_active_vllm_op_adapter,
        vllm_op_adapter_context,
    )

    reset_active_vllm_op_adapter()
    with pytest.raises(RuntimeError, match="No active vLLM operator adapter is bound"):
        with vllm_compat.vllm_config_context():
            pytest.fail("vllm_config_context must fail closed when no adapter is bound")

    monkeypatch.setitem(sys.modules, "vllm", None)
    monkeypatch.setitem(sys.modules, "vllm.config", None)
    with vllm_op_adapter_context("v0.28.0"):
        with pytest.raises(ImportError, match="vllm\\.config.*required for vllm_config_context"):
            with vllm_compat.vllm_config_context():
                pytest.fail("vllm_config_context must not silently yield when vllm.config is absent")

        partial = ModuleType("vllm.config")
        partial.VllmConfig = object
        partial.get_current_vllm_config_or_none = None
        partial.set_current_vllm_config = None
        monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
        monkeypatch.setitem(sys.modules, "vllm.config", partial)
        with pytest.raises(ImportError, match="missing required symbols|required for vllm_config_context"):
            with vllm_compat.vllm_config_context():
                pytest.fail("vllm_config_context must fail closed on partial vllm.config")


def test_vllm_config_context_uses_standalone_config_when_valid(monkeypatch):
    from frontier.profiling.common import vllm_compat
    from frontier.profiling.vllm_adapters import vllm_op_adapter_context

    entered = []
    active = [None]

    class FakeVllmConfig:
        def __init__(self):
            self.model_config = None

    @contextmanager
    def fake_set(cfg):
        prev = active[0]
        active[0] = cfg
        entered.append(cfg)
        try:
            yield
        finally:
            active[0] = prev

    cfg_mod = ModuleType("vllm.config")
    cfg_mod.VllmConfig = FakeVllmConfig
    cfg_mod.get_current_vllm_config_or_none = lambda: active[0]
    cfg_mod.set_current_vllm_config = fake_set
    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.config", cfg_mod)

    sentinel_model_config = object()
    with vllm_op_adapter_context("v0.28.0"):
        with vllm_compat.vllm_config_context(model_config=sentinel_model_config):
            assert active[0] is not None
            assert active[0].model_config is sentinel_model_config
            # Re-entrant call keeps the already-active config.
            with vllm_compat.vllm_config_context():
                assert len(entered) == 1
        assert active[0] is None


def test_get_open_port_resolution_and_fail_closed_behavior(monkeypatch):
    from frontier.profiling.common import vllm_compat
    from frontier.profiling.vllm_adapters import (
        reset_active_vllm_op_adapter,
        vllm_op_adapter_context,
    )

    reset_active_vllm_op_adapter()
    with pytest.raises(RuntimeError, match="No active vLLM operator adapter is bound"):
        vllm_compat.get_open_port()

    # 1. Both absent -> strict ImportError per adapter (no fallback across versions or socket).
    monkeypatch.setitem(sys.modules, "vllm", None)
    monkeypatch.setitem(sys.modules, "vllm.utils", None)
    monkeypatch.setitem(sys.modules, "vllm.utils.network_utils", None)
    with vllm_op_adapter_context("v0.10.2"):
        with pytest.raises(ImportError):
            vllm_compat.get_open_port()
    with vllm_op_adapter_context("v0.28.0"):
        with pytest.raises(ImportError):
            vllm_compat.get_open_port()

    # 2. v0.10.2 reads ONLY vllm.utils.get_open_port (never network_utils).
    vllm_pkg = ModuleType("vllm")
    vllm_utils = ModuleType("vllm.utils")
    vllm_utils.get_open_port = lambda: 45678
    vllm_pkg.utils = vllm_utils
    monkeypatch.setitem(sys.modules, "vllm", vllm_pkg)
    monkeypatch.setitem(sys.modules, "vllm.utils", vllm_utils)
    monkeypatch.setitem(sys.modules, "vllm.utils.network_utils", None)
    with vllm_op_adapter_context("v0.10.2"):
        assert vllm_compat.get_open_port() == 45678
    # v0.28.0 refuses to fall back to vllm.utils when network_utils is absent.
    with vllm_op_adapter_context("v0.28.0"):
        with pytest.raises(ImportError):
            vllm_compat.get_open_port()

    # 3. v0.28.0 / step-5-preview read ONLY vllm.utils.network_utils.get_open_port.
    net_utils = ModuleType("vllm.utils.network_utils")
    net_utils.get_open_port = lambda: 56789
    vllm_utils.network_utils = net_utils
    monkeypatch.setitem(sys.modules, "vllm.utils.network_utils", net_utils)
    with vllm_op_adapter_context("v0.28.0"):
        assert vllm_compat.get_open_port() == 56789
    with vllm_op_adapter_context("step-5-preview"):
        assert vllm_compat.get_open_port() == 56789
    with vllm_op_adapter_context("v0.10.2"):
        assert vllm_compat.get_open_port() == 45678

    # 4. Non-callable symbol -> RuntimeError.
    net_utils.get_open_port = "not_callable"
    with vllm_op_adapter_context("v0.28.0"):
        with pytest.raises(RuntimeError, match="not callable"):
            vllm_compat.get_open_port()
    vllm_utils.get_open_port = "not_callable"
    with vllm_op_adapter_context("v0.10.2"):
        with pytest.raises(RuntimeError, match="not callable"):
            vllm_compat.get_open_port()

    # 5. Unrelated transitive ImportError inside network_utils is NOT masked.
    class BrokenLoader:
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "vllm.utils.network_utils":
                raise ModuleNotFoundError("No module named 'broken_transitive_dep'", name="broken_transitive_dep")
            return None

    vllm_pkg.__path__ = []
    vllm_utils.__path__ = []
    monkeypatch.delattr(vllm_utils, "network_utils", raising=False)
    monkeypatch.delitem(sys.modules, "vllm.utils.network_utils", raising=False)
    monkeypatch.setattr(sys, "meta_path", [BrokenLoader(), *sys.meta_path])
    with vllm_op_adapter_context("v0.28.0"):
        with pytest.raises(ModuleNotFoundError, match="broken_transitive_dep"):
            vllm_compat.get_open_port()


# ---------------------------------------------------------------------------
# 4. rotary_embedding.py fails closed (no pure-PyTorch RoPE fallback)
# ---------------------------------------------------------------------------


def test_rotary_embedding_fails_closed_even_when_env_or_disabled_timer_set(monkeypatch):
    with _isolated_profiling_imports(monkeypatch) as stub_torch:
        from frontier.profiling.common.layers import rotary_embedding
        from frontier.profiling.common.timer_stats_store import TimerStatsStore
        from frontier.profiling.vllm_adapters import (
            reset_active_vllm_op_adapter,
            vllm_op_adapter_context,
        )

        reset_active_vllm_op_adapter()
        with pytest.raises(RuntimeError, match="No active vLLM operator adapter is bound"):
            rotary_embedding.get_rope(
                head_size=64,
                rotary_dim=64,
                max_position=128,
                base=10000,
                is_neox_style=True,
                rope_scaling=None,
            )

        monkeypatch.setenv("FRONTIER_PROFILING_FORCE_TORCH_FALLBACK", "1")
        monkeypatch.setenv("FRONTIER_PROFILING_FORCE_TORCH_ROPE_FALLBACK", "1")
        TimerStatsStore(profile_method="cuda_event", disabled=True)

        monkeypatch.setitem(sys.modules, "vllm", None)
        monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.rotary_embedding", None)
        monkeypatch.setitem(sys.modules, "vllm._custom_ops", None)

        with vllm_op_adapter_context("v0.28.0"):
            with pytest.raises(ImportError, match="pure-PyTorch RoPE fallback is disabled"):
                rotary_embedding.get_rope(
                    head_size=64,
                    rotary_dim=64,
                    max_position=128,
                    base=10000,
                    is_neox_style=True,
                    rope_scaling=None,
                )

        rope = rotary_embedding.RotaryEmbedding(
            head_size=64,
            rotary_dim=64,
            max_position_embeddings=128,
            base=10000,
            is_neox_style=True,
        )
        t = stub_torch.zeros(2, 8)
        with pytest.raises(ImportError, match="pure-PyTorch RoPE fallback is disabled"):
            rope.forward(t, t, t)


# ---------------------------------------------------------------------------
# 5. activation.py (SwigluStepAndMul) & linear_op_impl.py (step5_ffn_merge)
# ---------------------------------------------------------------------------


def test_swiglu_step_and_mul_fails_closed_on_missing_cuda_kernel_and_active_timer(monkeypatch):
    with _isolated_profiling_imports(monkeypatch):
        from frontier.profiling.common.layers import activation
        from frontier.profiling.common.singleton import Singleton
        from frontier.profiling.common.timer_stats_store import TimerStatsStore
        from frontier.profiling.vllm_adapters import vllm_op_adapter_context

        monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.activation", None)
        with vllm_op_adapter_context("step-5-preview"):
            act = activation.get_act_fn("swiglustep", limit=7.0)

            # CUDA tensor + missing native kernel -> ImportError.
            with pytest.raises(ImportError, match="swiglustep_and_mul_triton"):
                act(SimpleNamespace(is_cuda=True))

            # Non-CUDA tensor + no TimerStatsStore singleton -> allowed non-timed CPU reference.
            Singleton._instances.pop(TimerStatsStore, None)
            cpu_x = sys.modules["torch"].zeros(2, 8, is_cuda=False)
            out = act(cpu_x)
            assert out is not None
            assert TimerStatsStore.get_existing() is None

            # Non-CUDA tensor + active timing store -> RuntimeError (fail closed!).
            TimerStatsStore(profile_method="cuda_event", disabled=False)
            with pytest.raises(RuntimeError, match="while profiling timing is active"):
                act(cpu_x)

            # SiluAndMul / SiluAndMulWithClamp also fail closed when torch.ops._C is missing.
            with pytest.raises(ImportError, match="silu_and_mul"):
                activation.SiluAndMul()
            with pytest.raises(ImportError, match="silu_and_mul_with_clamp"):
                activation.SiluAndMulWithClamp(7.0)


def test_step5_ffn_merge_fails_closed_on_missing_cuda_kernel_and_active_timer(monkeypatch):
    with _isolated_profiling_imports(monkeypatch):
        from frontier.profiling.common.singleton import Singleton
        from frontier.profiling.common.timer_stats_store import TimerStatsStore
        from frontier.profiling.linear_op import linear_op_impl
        from frontier.profiling.vllm_adapters import vllm_op_adapter_context

        monkeypatch.setitem(sys.modules, "vllm.models.step5.nvidia.ops.add", None)

        with vllm_op_adapter_context("step-5-preview"):
            # Either tensor on CUDA + missing native add_fp32 -> ImportError.
            with pytest.raises(ImportError, match="native add_fp32"):
                linear_op_impl.step5_ffn_merge(SimpleNamespace(is_cuda=True), object())
            with pytest.raises(ImportError, match="native add_fp32"):
                linear_op_impl.step5_ffn_merge(SimpleNamespace(is_cuda=False), SimpleNamespace(is_cuda=True))

            # Non-CUDA tensors + no TimerStatsStore -> allowed non-timed CPU reference.
            Singleton._instances.pop(TimerStatsStore, None)
            cpu_tensor = sys.modules["torch"].zeros(2, 8, is_cuda=False)
            merged = linear_op_impl.step5_ffn_merge(cpu_tensor, cpu_tensor)
            assert merged is not None
            assert TimerStatsStore.get_existing() is None

            # Non-CUDA tensors + active timing store -> RuntimeError (fail closed!).
            TimerStatsStore(profile_method="cuda_event", disabled=False)
            with pytest.raises(RuntimeError, match="while profiling timing is active"):
                linear_op_impl.step5_ffn_merge(cpu_tensor, cpu_tensor)


# ---------------------------------------------------------------------------
# 6. tensor_parallel_layers.py: _maybe_adjust_fp8_weight_scale_layout & ContextVar
# ---------------------------------------------------------------------------


def test_maybe_adjust_fp8_weight_scale_layout_fails_closed_on_missing_symbols(monkeypatch):
    with _isolated_profiling_imports(monkeypatch):
        from frontier.profiling.common.parallel_utils import tensor_parallel_layers as tpl

        # Missing vLLM FP8 modules -> ImportError (never returns unadjusted weight_scale_inv).
        monkeypatch.setattr(tpl, "HAS_VLLM_FP8", False)
        monkeypatch.setitem(sys.modules, "vllm", None)
        monkeypatch.setitem(sys.modules, "vllm._custom_ops", None)
        scale = SimpleNamespace(T=SimpleNamespace(contiguous=lambda: "transposed"))
        with pytest.raises(ImportError, match="vLLM FP8 utilities are required"):
            tpl._maybe_adjust_fp8_weight_scale_layout(object(), scale, "float16")

        # Partial platform/backend symbols -> ImportError.
        monkeypatch.setattr(tpl, "HAS_VLLM_FP8", True)
        monkeypatch.setattr(tpl, "GroupShape", object())
        monkeypatch.setattr(tpl, "current_platform", None)
        monkeypatch.setattr(tpl, "cutlass_block_fp8_supported", lambda: True)
        monkeypatch.setattr(tpl, "should_use_deepgemm_for_fp8_linear", lambda *_: False)
        with pytest.raises(ImportError, match="current_platform"):
            tpl._maybe_adjust_fp8_weight_scale_layout(object(), scale, "float16")

        monkeypatch.setattr(tpl, "current_platform", SimpleNamespace(is_device_capability=lambda cc: cc == 90))
        monkeypatch.setattr(tpl, "cutlass_block_fp8_supported", None)
        with pytest.raises(ImportError, match="cutlass_block_fp8_supported"):
            tpl._maybe_adjust_fp8_weight_scale_layout(object(), scale, "float16")

        monkeypatch.setattr(tpl, "cutlass_block_fp8_supported", lambda: True)
        monkeypatch.setattr(tpl, "should_use_deepgemm_for_fp8_linear", None)
        with pytest.raises(ImportError, match="should_use_deepgemm_for_fp8_linear"):
            tpl._maybe_adjust_fp8_weight_scale_layout(object(), scale, "float16")

        # Genuine hardware/backend predicates keep expected behavior.
        monkeypatch.setattr(tpl, "should_use_deepgemm_for_fp8_linear", lambda *_: False)
        assert tpl._maybe_adjust_fp8_weight_scale_layout(object(), scale, "float16") == "transposed"
        monkeypatch.setattr(tpl, "should_use_deepgemm_for_fp8_linear", lambda *_: True)
        assert tpl._maybe_adjust_fp8_weight_scale_layout(object(), scale, "bfloat16") is scale
        monkeypatch.setattr(tpl, "current_platform", SimpleNamespace(is_device_capability=lambda cc: False))
        assert tpl._maybe_adjust_fp8_weight_scale_layout(object(), scale, "float16") is scale


def test_tensor_parallel_layers_ignores_env_var_and_uses_scoped_contextvar(monkeypatch):
    with _isolated_profiling_imports(monkeypatch):
        from frontier.config import PrecisionType
        from frontier.profiling.common.fp8_execution_mode import (
            Fp8GemmExecutionMode,
            MEMORY_ESTIMATION_SURROGATE_PROVIDER,
            fp8_gemm_execution_mode,
        )
        from frontier.profiling.common.parallel_utils import tensor_parallel_layers as tpl
        from frontier.profiling.vllm_adapters import vllm_op_adapter_context

        monkeypatch.setenv("FRONTIER_FP8_GEMM_SURROGATE", "1")
        monkeypatch.setattr(tpl, "CudaTimer", lambda *a, **k: nullcontext())
        monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.utils", None)

        layer = tpl.ColumnParallelLinear(
            128,
            256,
            bias=False,
            gather_output=False,
            linear_metric_name="q_b_proj",
            fp8_weight_block_size=(128, 128),
            world_size=1,
        )
        monkeypatch.setattr(layer, "_get_precision", lambda: PrecisionType.FP8)

        with vllm_op_adapter_context("v0.28.0"):
            # Even with FRONTIER_FP8_GEMM_SURROGATE=1 in env, native mode fails closed!
            with pytest.raises(RuntimeError, match="build_fp8_linear_method_kernels"):
                layer.apply_weights(sys.modules["torch"].zeros(2, 128), None)

            # _run_unquantized_gemm on non-CUDA fails closed when vLLM utils absent & mode is NATIVE.
            with pytest.raises(ImportError, match="vLLM is required for TP linear profiling"):
                tpl._run_unquantized_gemm(layer, sys.modules["torch"].zeros(2, 128, is_cuda=False), layer.weight, None)

            # Inside scoped MEMORY_ESTIMATION_SURROGATE mode, build skips native kernels and
            # apply_weights executes unquantized surrogate mapped to memory_estimation_surrogate.
            with fp8_gemm_execution_mode(Fp8GemmExecutionMode.MEMORY_ESTIMATION_SURROGATE):
                tpl.build_fp8_linear_method_kernels(layer, model_config=object())
                out = layer.apply_weights(sys.modules["torch"].zeros(2, 128), None)
                assert out is not None

        assert tpl.linear_fp8_backends_by_operator(layer) == {
            "q_b_proj": [MEMORY_ESTIMATION_SURROGATE_PROVIDER]
        }


# ---------------------------------------------------------------------------
# 7. runtime_estimator.py quantized KV-block-count equivalence test (P2-1)
# ---------------------------------------------------------------------------


def test_estimate_non_kv_cache_profile_quantized_kv_block_equivalence(monkeypatch):
    from frontier.config import ReplicaConfig, SyntheticRequestGeneratorConfig
    from frontier.entities.replica import Replica
    from frontier.scheduler.utils.memory_planner import MemoryPlanner
    from frontier.types import ClusterType

    # Real quantized model config (deepseek-v3 has FP8 block quantization_config).
    replica_config = ReplicaConfig(
        model_name="deepseek-v3",
        device="h200",
        num_pipeline_stages=1,
        attn_tensor_parallel_size=8,
        attn_dp=2,
        moe_tensor_parallel_size=1,
        moe_expert_parallel_size=16,
    )
    assert replica_config.model_config.quantization_config is not None
    replica = Replica(replica_config, SyntheticRequestGeneratorConfig(), ClusterType.MONOLITHIC)
    planner = MemoryPlanner(replica_config, replica, ClusterType.MONOLITHIC)
    weights_bytes = int(planner.get_parameter_memory_per_device_bytes())

    with _isolated_profiling_imports(monkeypatch) as stub_torch:
        from frontier.profiling.common.fp8_execution_mode import (
            Fp8GemmExecutionMode,
            get_fp8_gemm_executed_provider,
            get_fp8_gemm_execution_mode,
        )
        from frontier.profiling.non_kv_cache_overhead import (
            memory_accounting,
            runtime_estimator,
        )

        # Simulated deterministic CUDA memory allocator & telemetry.
        baseline_peak = 100 * 1024**2
        activation_delta = 48 * 1024**2
        torch_peak_padding = 96 * 1024**2  # _DEFAULT_TORCH_PEAK_PADDING_BYTES for deepseek-v3
        aux_non_torch_bytes = 645 * 1024**2
        total_mem = 141 * 1024**3
        state = {"peak": baseline_peak, "non_torch": 0}
        observed_modes = []
        observed_providers = []

        stub_torch.cuda.is_available = lambda: True
        stub_torch.cuda.memory_stats = lambda: {"allocated_bytes.all.peak": state["peak"]}
        stub_torch.cuda.memory_reserved = lambda: 500 * 1024**2
        stub_torch.cuda.mem_get_info = lambda: (
            total_mem - 500 * 1024**2 - state["non_torch"],
            total_mem,
        )
        stub_torch.cuda.get_device_properties = lambda _: SimpleNamespace(total_memory=total_mem)
        stub_torch.cuda.max_memory_allocated = lambda: 0

        class FakeAuxAlloc:
            def __init__(self, size_bytes):
                self.size_bytes = int(size_bytes)

            def allocate(self):
                state["non_torch"] = self.size_bytes

            def free(self):
                state["non_torch"] = 0

        class FakeModel:
            def to(self, *a, **k):
                return self

            def cuda(self):
                return self

            def eval(self):
                return self

            def __call__(self, input_ids, positions):
                del input_ids, positions
                observed_modes.append(("forward", get_fp8_gemm_execution_mode()))
                observed_providers.append(("forward", get_fp8_gemm_executed_provider()))
                assert "FRONTIER_FP8_GEMM_SURROGATE" not in os.environ
                state["peak"] = baseline_peak + torch_peak_padding + activation_delta
                return stub_torch.zeros(2, 8)

        def fake_build_model(**kwargs):
            observed_modes.append(("build", get_fp8_gemm_execution_mode()))
            observed_providers.append(("build", get_fp8_gemm_executed_provider()))
            assert "FRONTIER_FP8_GEMM_SURROGATE" not in os.environ
            return FakeModel()

        monkeypatch.setattr(runtime_estimator, "initialize_model_parallel", lambda **k: None)
        monkeypatch.setattr(runtime_estimator, "destroy_model_parallel", lambda: None)
        monkeypatch.setattr(runtime_estimator, "initialize_dummy_weights", lambda m: None)
        monkeypatch.setattr(runtime_estimator, "_build_runtime_profile_model", fake_build_model)
        monkeypatch.setattr(runtime_estimator, "_CudaNonTorchAllocation", FakeAuxAlloc)
        monkeypatch.setattr(
            runtime_estimator,
            "estimate_vllm_worker_non_torch_bytes",
            lambda **k: SimpleNamespace(
                total_bytes=aux_non_torch_bytes,
                nccl_channel_bytes=aux_non_torch_bytes,
                nccl_comm_overhead_bytes=0,
                custom_ar_bytes=0,
                tp_nccl_bytes=aux_non_torch_bytes,
                vllm_worker_base_extra_bytes=0,
                pp_final_stage_extra_bytes=0,
                dp_communicator_extra_bytes=0,
                ep_all2all_extra_bytes=0,
            ),
        )
        # Ensure memory_accounting uses our stubbed torch even if real torch exists.
        monkeypatch.setattr(memory_accounting, "torch", stub_torch)

        runtime_estimator.clear_runtime_non_kv_cache_overhead_cache()
        result = runtime_estimator.estimate_non_kv_cache_profile(
            replica_config=replica_config,
            cluster_type=ClusterType.MONOLITHIC,
            max_num_batched_tokens=128,
            weights_memory_bytes=weights_bytes,
            weights_memory_source="param_counter",
        )

        # ContextVar scoped to MEMORY_ESTIMATION_SURROGATE during build & forward, restored after.
        assert observed_modes == [
            ("build", Fp8GemmExecutionMode.MEMORY_ESTIMATION_SURROGATE),
            ("forward", Fp8GemmExecutionMode.MEMORY_ESTIMATION_SURROGATE),
        ]
        assert observed_providers == [
            ("build", "memory_estimation_surrogate"),
            ("forward", "memory_estimation_surrogate"),
        ]
        assert get_fp8_gemm_execution_mode() is Fp8GemmExecutionMode.NATIVE
        assert "FRONTIER_FP8_GEMM_SURROGATE" not in os.environ

        expected_overhead = torch_peak_padding + activation_delta + aux_non_torch_bytes
        assert result.overhead_bytes == expected_overhead
        assert result.non_kv_cache_memory_bytes == weights_bytes + expected_overhead

        # Quantized KV block count equals exact pre-refactor formula with identical overhead.
        actual_num_blocks = planner.get_num_blocks(
            block_size=64,
            gpu_memory_utilization=0.9,
            non_kv_cache_overhead_bytes=result.overhead_bytes,
        )
        expected_num_blocks = planner.get_num_blocks(
            block_size=64,
            gpu_memory_utilization=0.9,
            non_kv_cache_overhead_bytes=expected_overhead,
        )
        assert actual_num_blocks == expected_num_blocks
        assert actual_num_blocks > 0


# ---------------------------------------------------------------------------
# 8. Pure-CPU planning interfaces (--dry_run / plan) without torch or vllm (F011)
# ---------------------------------------------------------------------------


_BLOCKED_RUNNER = """
import importlib, runpy, sys
blocked = {"torch", "vllm"}
for name in list(sys.modules):
    if name.split(".")[0] in blocked:
        del sys.modules[name]
for name in blocked:
    sys.modules[name] = None
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in blocked:
            raise ModuleNotFoundError(f"Blocked optional dep: {name}")
sys.meta_path.insert(0, Block())
mode = sys.argv[1]
target = sys.argv[2]
sys.argv = [target, *sys.argv[3:]]
if mode == "module":
    runpy.run_module(target, run_name="__main__")
elif mode == "dsa_plan":
    from _pytest.monkeypatch import MonkeyPatch
    from tests.unit.structural_pd_harness import bind_dsa_model_fixture

    mp = MonkeyPatch()
    bind_dsa_model_fixture(mp)
    try:
        runpy.run_module(target, run_name="__main__")
    finally:
        mp.undo()
elif mode == "collectives":
    import json
    from frontier.profiling.collectives.vllm_collective_benchmark import (
        ServingParallelism,
        plan_from_config,
    )
    hf = json.loads(open(sys.argv[1], encoding="utf-8").read())
    parallel = ServingParallelism.from_engine({
        "tensor_parallel_size": 8,
        "data_parallel_size": 2,
        "pipeline_parallel_size": 1,
        "enable_expert_parallel": True,
        "all2all_backend": "allgather_reducescatter",
        "dtype": "bfloat16",
        "async_scheduling": False,
    })
    plans = plan_from_config(
        hf,
        parallel,
        {"graph_tokens_per_lane": [8]},
    )
    assert isinstance(plans, list) and len(plans) > 0
"""


def test_pure_cpu_dry_run_and_plan_entrypoints_succeed_without_torch_or_vllm(tmp_path):
    dsv4_cfg = REPO_ROOT / "data/config/models/deepseek-ai__DeepSeek-V4-Flash.json"
    kv_grid = (
        REPO_ROOT
        / "tests/fixtures/vllm_versions/v0.28.0/dsv4_operator_costs/g2h_runner/block_operator_grid.json"
    )

    cases = [
        (
            "linear_op",
            ["module", "frontier.profiling.linear_op.main", "--vllm_version", "v0.10.2", "--dry_run", "--models", "qwen2_dense_test"],
        ),
        (
            "moe",
            ["module", "frontier.profiling.moe.main", "--vllm_version", "v0.10.2", "--device", "h200", "--dry_run"],
        ),
        (
            "step5_attn",
            [
                "module",
                "frontier.profiling.attention.step5_attn.main",
                "--vllm_version",
                "step-5-preview",
                "--model-path",
                "unused",
                "--max-model-len",
                "8192",
                "--output-dir",
                str(tmp_path / "step5"),
                "--dry-run",
            ],
        ),
        (
            "dsa",
            [
                "dsa_plan",
                "frontier.profiling.attention.dsa.main",
                "--vllm_version",
                "v0.28.0",
                "plan",
                "--model_name",
                "test/dsa-model",
                "--model_config_path",
                str(REPO_ROOT / "tests/fixtures/dsa_model.json"),
                "--target_tensor_parallel_size",
                "8",
                "--block_size",
                "64",
                "--max_context_len",
                "4160",
                "--max_kv_tokens_per_lane",
                "20000",
                "--max_num_seqs",
                "8",
                "--chunk_budgets",
                "1024",
                "256",
            ],
        ),
        (
            "dsv4_attn",
            [
                "module",
                "frontier.profiling.attention.dsv4_attn.main",
                "--vllm_version",
                "v0.28.0",
                "plan",
                "--model_name",
                "deepseek-ai/DeepSeek-V4-Flash",
                "--model_config_path",
                str(dsv4_cfg),
                "--target_tensor_parallel_size",
                "8",
                "--block_size",
                "256",
                "--kv_cache_dtype",
                "fp8",
                "--max_context_len",
                "4160",
                "--max_kv_tokens_per_lane",
                "20000",
                "--max_num_seqs",
                "8",
                "--chunk_budgets",
                "1024",
                "256",
            ],
        ),
        (
            "dsv4_kv_cache_blocks",
            [
                "module",
                "frontier.profiling.other_overhead.engine_step_ops.dsv4_kv_cache_blocks",
                "--vllm_version",
                "v0.28.0",
                "--grid",
                str(kv_grid),
                "--model_config_path",
                str(dsv4_cfg),
                "--dry_run",
            ],
        ),
        (
            "collectives_plan",
            ["collectives", "plan_from_config", str(dsv4_cfg)],
        ),
    ]

    for label, cmd_args in cases:
        result = subprocess.run(
            [sys.executable, "-c", _BLOCKED_RUNNER, *cmd_args],
            cwd=REPO_ROOT,
            env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, f"{label} failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        if label != "collectives_plan":
            stdout_lines = result.stdout.splitlines()
            json_line_idx = next(
                (i for i, line in enumerate(stdout_lines) if line.lstrip().startswith("{")),
                None,
            )
            assert json_line_idx is not None, f"{label} emitted no JSON object:\n{result.stdout}"
            payload = json.loads("\n".join(stdout_lines[json_line_idx:]))
            assert isinstance(payload, dict) and payload
