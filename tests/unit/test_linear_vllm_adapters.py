"""Pure-CPU unit tests for per-version vLLM operator adapters and caller propagation."""

from __future__ import annotations

import ast
from contextlib import nullcontext
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

from frontier.config.vllm_versions import resolve_vllm_version
from frontier.profiling.vllm_adapters import (
    VLLM_ADAPTER_REGISTRY,
    bind_vllm_op_adapter,
    get_active_vllm_op_adapter,
    get_vllm_op_adapter,
    reset_active_vllm_op_adapter,
    validate_supported_vllm_version,
    vllm_op_adapter_context,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
ADAPTERS_DIR = REPO_ROOT / "frontier/profiling/vllm_adapters"


@pytest.fixture(autouse=True)
def _clean_adapter_binding():
    saved_keys = set(sys.modules)
    reset_active_vllm_op_adapter()
    yield
    reset_active_vllm_op_adapter()
    for mod_name in list(sys.modules):
        if mod_name not in saved_keys and mod_name.startswith(
            (
                "torch",
                "vllm",
                "frontier.profiling.common.layers",
                "frontier.profiling.common.parallel_utils",
                "frontier.profiling.linear_op.linear_op_impl",
            )
        ):
            sys.modules.pop(mod_name, None)


def _install_fake_torch(monkeypatch):
    fake_ops_vllm = SimpleNamespace()
    fake_ops_c = SimpleNamespace()
    fake_torch = ModuleType("torch")
    fake_torch.ops = SimpleNamespace(vllm=fake_ops_vllm, _C=fake_ops_c)
    fake_torch.Tensor = object
    fake_torch.dtype = object
    fake_torch.float = "float32"
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.float16 = "float16"
    fake_torch.float32 = "float32"
    fake_torch.uint8 = "uint8"
    fake_torch.int64 = "int64"
    fake_torch.long = "int64"
    fake_torch.device = lambda *a, **k: "cpu"
    fake_torch.get_default_dtype = lambda: "float16"
    fake_torch.set_default_dtype = lambda _d: None
    fake_torch.no_grad = nullcontext
    fake_torch.inference_mode = lambda: (lambda fn: fn)
    fake_torch.version = SimpleNamespace(hip=None, cuda="12.8")
    fake_torch.cuda = SimpleNamespace(
        is_available=lambda: False,
        current_device=lambda: 0,
        synchronize=lambda: None,
        empty_cache=lambda: None,
        Event=lambda *a, **k: SimpleNamespace(record=lambda: None, elapsed_time=lambda _o: 1.0),
    )
    fake_torch.distributed = SimpleNamespace(is_initialized=lambda: False)
    fake_torch.profiler = SimpleNamespace(
        record_function=lambda _name: nullcontext(),
        ProfilerActivity=SimpleNamespace(CPU="cpu", CUDA="cuda"),
    )
    fake_autograd = ModuleType("torch.autograd")
    fake_autograd.Function = type("Function", (), {})
    fake_torch.autograd = fake_autograd

    class _Module:
        def __init__(self):
            self._parameters = {}
            self._modules = {}

        def modules(self):
            yield self
            for mod in self._modules.values():
                yield from mod.modules()

        def register_parameter(self, name, param):
            self._parameters[name] = param
            setattr(self, name, param)

    class _Parameter:
        def __init__(self, data=None, dtype=None):
            self.data = data
            self.dtype = dtype

    fake_torch.__path__ = []
    fake_nn = ModuleType("torch.nn")
    fake_nn.__path__ = []
    fake_nn.Module = _Module
    fake_nn.Parameter = _Parameter
    fake_nn.GELU = object
    fake_nn.ReLU = object
    fake_nn.LayerNorm = object
    fake_nn.Linear = object
    fake_nn.functional = ModuleType("torch.nn.functional")
    fake_init = ModuleType("torch.nn.init")
    fake_init.xavier_normal_ = lambda *a, **k: None
    fake_param_mod = ModuleType("torch.nn.parameter")
    fake_param_mod.Parameter = _Parameter
    fake_nn.init = fake_init
    fake_nn.parameter = fake_param_mod
    fake_torch.nn = fake_nn
    fake_torch.ones = lambda *shape, dtype=None, device=None: _Parameter(shape, dtype=dtype)
    fake_torch.zeros = lambda *shape, dtype=None, device=None: _Parameter(shape, dtype=dtype)
    fake_torch.empty = lambda *shape, dtype=None, device=None: SimpleNamespace(
        shape=shape, dtype=dtype, device=device
    )
    fake_torch.empty_like = lambda tensor: SimpleNamespace(
        shape=getattr(tensor, "shape", ()),
        dtype=getattr(tensor, "dtype", None),
        device=getattr(tensor, "device", None),
        source=tensor,
    )

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.autograd", fake_autograd)
    monkeypatch.setitem(sys.modules, "torch.nn", fake_nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_nn.functional)
    monkeypatch.setitem(sys.modules, "torch.nn.init", fake_init)
    monkeypatch.setitem(sys.modules, "torch.nn.parameter", fake_param_mod)
    for mod_name in list(sys.modules):
        if mod_name.startswith(
            (
                "frontier.profiling.common.layers",
                "frontier.profiling.common.parallel_utils",
                "frontier.profiling.linear_op.linear_op_impl",
            )
        ):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
    return fake_torch


def test_vllm_adapters_import_pure_cpu_with_blocked_gpu_packages():
    script = """
import importlib, sys
blocked = {"torch", "vllm", "flashinfer", "ray"}
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in blocked:
            raise ModuleNotFoundError(f"blocked {name!r}", name=name)
sys.meta_path.insert(0, Block())
for mod in (
    "frontier.profiling.vllm_adapters",
    "frontier.profiling.vllm_adapters.shared",
    "frontier.profiling.vllm_adapters.v0_10_2",
    "frontier.profiling.vllm_adapters.v0_28_0",
    "frontier.profiling.vllm_adapters.step_5_preview",
):
    importlib.import_module(mod)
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


def test_adapter_ast_strict_isolation_and_no_legacy_probes():
    version_files = {
        "v0_10_2": ADAPTERS_DIR / "v0_10_2.py",
        "v0_28_0": ADAPTERS_DIR / "v0_28_0.py",
        "step_5_preview": ADAPTERS_DIR / "step_5_preview.py",
    }
    forbidden_top_imports = {"torch", "vllm", "flashinfer", "ray"}

    for rel_path in [*ADAPTERS_DIR.glob("*.py")]:
        source = rel_path.read_text(encoding="utf-8")
        assert "FRONTIER_FP8_GEMM_SURROGATE" not in source
        assert "has_legacy_block_fp8_op" not in source
        assert "DEFAULT_VLLM_VERSION" not in source
        assert "inspect.signature" not in source
        tree = ast.parse(source, filename=str(rel_path))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_top_imports, rel_path
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_top_imports, rel_path

    for own_name, path in version_files.items():
        source = path.read_text(encoding="utf-8")
        sibling_names = set(version_files) - {own_name}
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(sib in alias.name for sib in sibling_names), path
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not any(sib in node.module for sib in sibling_names), path

    rotary_src = (REPO_ROOT / "frontier/profiling/common/layers/rotary_embedding.py").read_text(
        encoding="utf-8"
    )
    assert "inspect.signature" not in rotary_src
    fp8_linear_src = (
        REPO_ROOT / "frontier/profiling/common/parallel_utils/fp8_block_linear.py"
    ).read_text(encoding="utf-8")
    assert "has_legacy_block_fp8_op" not in fp8_linear_src
    compat_src = (REPO_ROOT / "frontier/profiling/common/vllm_compat.py").read_text(
        encoding="utf-8"
    )
    assert "_resolve_vllm_get_open_port" not in compat_src


def test_registry_contextvar_binding_nesting_and_validation():
    assert set(VLLM_ADAPTER_REGISTRY) == {"v0.10.2", "v0.28.0", "step-5-preview"}
    assert resolve_vllm_version(" v0.28.0 ") == "v0.28.0"
    with pytest.raises(ValueError):
        resolve_vllm_version("")
    with pytest.raises(ValueError):
        resolve_vllm_version("unknown-vllm")

    with pytest.raises(RuntimeError, match="No active vLLM operator adapter"):
        get_active_vllm_op_adapter()

    bound = bind_vllm_op_adapter("v0.10.2")
    assert get_active_vllm_op_adapter() is bound
    assert get_active_vllm_op_adapter("v0.28.0").vllm_version == "v0.28.0"
    assert get_vllm_op_adapter("step-5-preview").vllm_version == "step-5-preview"

    with vllm_op_adapter_context("v0.28.0") as outer:
        assert outer.vllm_version == "v0.28.0"
        assert get_active_vllm_op_adapter().vllm_version == "v0.28.0"
        with pytest.raises(RuntimeError, match="boom"):
            with vllm_op_adapter_context("step-5-preview") as inner:
                assert inner.vllm_version == "step-5-preview"
                assert get_active_vllm_op_adapter().vllm_version == "step-5-preview"
                raise RuntimeError("boom")
        assert get_active_vllm_op_adapter().vllm_version == "v0.28.0"

    assert get_active_vllm_op_adapter().vllm_version == "v0.10.2"
    reset_active_vllm_op_adapter()
    with pytest.raises(RuntimeError):
        get_active_vllm_op_adapter()

    assert (
        validate_supported_vllm_version(
            " v0.28.0 ",
            ("v0.28.0",),
            component="DeepseekV4OperatorWrapper",
        )
        == "v0.28.0"
    )
    with pytest.raises(ValueError, match="DeepseekV4OperatorWrapper"):
        validate_supported_vllm_version(
            "v0.10.2",
            ("v0.28.0",),
            component="DeepseekV4OperatorWrapper",
        )


def test_get_open_port_strict_per_version_modules(monkeypatch):
    from frontier.profiling.common import vllm_compat

    vllm_pkg = ModuleType("vllm")
    vllm_utils = ModuleType("vllm.utils")
    net_utils = ModuleType("vllm.utils.network_utils")
    vllm_utils.get_open_port = lambda: 10002
    net_utils.get_open_port = lambda: 28000
    vllm_pkg.utils = vllm_utils
    vllm_utils.network_utils = net_utils
    monkeypatch.setitem(sys.modules, "vllm", vllm_pkg)
    monkeypatch.setitem(sys.modules, "vllm.utils", vllm_utils)
    monkeypatch.setitem(sys.modules, "vllm.utils.network_utils", net_utils)

    assert vllm_compat.get_open_port("v0.10.2") == 10002
    assert vllm_compat.get_open_port("v0.28.0") == 28000
    assert vllm_compat.get_open_port("step-5-preview") == 28000

    # Removing network_utils breaks v0.28.0 / step-5-preview without probing vllm.utils.
    monkeypatch.setitem(sys.modules, "vllm.utils.network_utils", None)
    assert vllm_compat.get_open_port("v0.10.2") == 10002
    for label in ("v0.28.0", "step-5-preview"):
        with vllm_op_adapter_context(label):
            with pytest.raises(ImportError):
                vllm_compat.get_open_port()


def test_block_fp8_linear_isolation_and_no_legacy_probe(monkeypatch):
    fake_torch = _install_fake_torch(monkeypatch)
    calls = []
    fake_torch.ops.vllm.apply_w8a8_block_fp8_linear = lambda **kw: calls.append(kw) or "legacy_out"

    v0102 = get_vllm_op_adapter("v0.10.2")
    v0280 = get_vllm_op_adapter("v0.28.0")
    step5 = get_vllm_op_adapter("step-5-preview")

    assert v0102.uses_legacy_block_fp8_op is True
    assert v0280.uses_legacy_block_fp8_op is False
    assert step5.uses_legacy_block_fp8_op is False

    assert v0102.apply_block_fp8_linear("x", "w", (128, 128), "s") == "legacy_out"
    assert calls[0]["input"] == "x"
    assert v0102.build_fp8_linear_method_kernels(object(), model_config=object()) is None

    for modern in (v0280, step5):
        with pytest.raises(RuntimeError, match="Fp8LinearMethodKernel is required"):
            modern.apply_block_fp8_linear("x", "w", (128, 128), "s")

    from frontier.profiling.common.parallel_utils import fp8_block_linear

    assert not hasattr(fp8_block_linear, "has_legacy_block_fp8_op")


def test_layernorm_and_rotary_embedding_per_version_contracts(monkeypatch):
    _install_fake_torch(monkeypatch)

    # 1. LayerNorm isolation
    rms_calls = []
    fused_calls = []

    def fake_rms_norm(out, x, weight, eps):
        rms_calls.append((out, x, weight, eps))
        return None

    def fake_fused_add_rms_norm(x, residual, weight, eps):
        fused_calls.append((x, residual, weight, eps))
        return None

    custom_ops = ModuleType("vllm._custom_ops")
    custom_ops.rms_norm = fake_rms_norm
    custom_ops.fused_add_rms_norm = fake_fused_add_rms_norm

    class ModernRMSNorm:
        def __init__(self, hidden_size, eps=1e-6):
            self.hidden_size = hidden_size
            self.eps = eps
            self.weight = "w"

        def __call__(self, x, residual=None):
            return ("modern_rms", self.eps, residual)

    class FakeGemmaRMSNorm:
        def __init__(self, hidden_size, eps=1e-6):
            self.weight = "gw"

    ln_mod = ModuleType("vllm.model_executor.layers.layernorm")
    ln_mod.RMSNorm = ModernRMSNorm
    ln_mod.GemmaRMSNorm = FakeGemmaRMSNorm

    cfg_mod = ModuleType("vllm.config")
    cfg_mod.VllmConfig = lambda: SimpleNamespace(model_config=None)
    cfg_mod.get_current_vllm_config_or_none = lambda: None
    cfg_mod.set_current_vllm_config = lambda _cfg: nullcontext()

    step5_ln = ModuleType("vllm.models.step5.nvidia.layernorm")
    step5_ln.make_step5_rms_norm = lambda hidden_size, **kw: SimpleNamespace(
        hidden_size=hidden_size, kw=kw
    )

    monkeypatch.setitem(sys.modules, "vllm._custom_ops", custom_ops)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.layernorm", ln_mod)
    monkeypatch.setitem(sys.modules, "vllm.config", cfg_mod)
    monkeypatch.setitem(sys.modules, "vllm.models.step5.nvidia.layernorm", step5_ln)

    assert get_vllm_op_adapter("v0.10.2").uses_custom_rms_norm_ops is True
    assert get_vllm_op_adapter("v0.10.2").load_custom_rms_norm_ops() == (
        custom_ops.rms_norm,
        custom_ops.fused_add_rms_norm,
    )
    from frontier.profiling.common.layers import layernorm

    x = SimpleNamespace(shape=(4, 8), dtype="bfloat16", device="cuda")
    residual = SimpleNamespace(shape=(4, 8), dtype="bfloat16", device="cuda")
    norm_v0102 = layernorm.RMSNorm(
        hidden_size=8, eps=1e-5, norm_name=None, vllm_version="v0.10.2"
    )
    out = norm_v0102.forward(x)
    assert out is not None
    assert out.source is x
    assert rms_calls[-1] == (out, x, norm_v0102.weight.data, 1e-5)

    out_x, out_res = norm_v0102.forward(x, residual)
    assert out_x is x
    assert out_res is residual
    assert fused_calls[-1] == (x, residual, norm_v0102.weight.data, 1e-5)

    norm_v0280 = layernorm.RMSNorm(
        hidden_size=8, eps=1e-5, norm_name=None, vllm_version="v0.28.0"
    )
    assert norm_v0280.forward(x) == ("modern_rms", 1e-5, None)
    assert norm_v0280.forward(x, residual) == ("modern_rms", 1e-5, residual)
    for modern in ("v0.28.0", "step-5-preview"):
        with pytest.raises(RuntimeError, match="v0.10.2"):
            get_vllm_op_adapter(modern).load_custom_rms_norm_ops()

    for non_step in ("v0.10.2", "v0.28.0"):
        with pytest.raises(RuntimeError, match="step-5-preview"):
            get_vllm_op_adapter(non_step).make_step5_rms_norm(
                64, eps=1e-6, zero_centered=True, dtype="float32", fp32_residual_connection=False
            )
    assert (
        get_vllm_op_adapter("step-5-preview")
        .make_step5_rms_norm(
            64, eps=1e-6, zero_centered=True, dtype="float32", fp32_residual_connection=False
        )
        .hidden_size
        == 64
    )

    # 2. RoPE kwargs passed directly (zero inspect.signature)
    rope_calls = []
    rope_mod = ModuleType("vllm.model_executor.layers.rotary_embedding")

    def fake_get_rope(**kwargs):
        rope_calls.append(kwargs)
        return kwargs

    rope_mod.get_rope = fake_get_rope
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.rotary_embedding", rope_mod)

    from frontier.profiling.common.layers import rotary_embedding

    with vllm_op_adapter_context("v0.10.2"):
        rotary_embedding.get_rope(128, 64, 4096, 10000, True, None, dtype="bfloat16")
    assert "rotary_dim" in rope_calls[-1]
    assert "rope_parameters" not in rope_calls[-1]
    assert rope_calls[-1]["rotary_dim"] == 64

    for modern in ("v0.28.0", "step-5-preview"):
        with vllm_op_adapter_context(modern):
            rotary_embedding.get_rope(128, 64, 4096, 500000, False, None, dtype="bfloat16")
        assert "rope_parameters" in rope_calls[-1]
        assert "rotary_dim" not in rope_calls[-1]
        assert rope_calls[-1]["rope_parameters"] == {
            "rope_type": "default",
            "rope_theta": 500000,
            "rope_dim": 64,
        }


def test_step5_and_dsv4_adapter_isolation(monkeypatch):
    _install_fake_torch(monkeypatch)
    from frontier.profiling.common.layers import activation, layernorm
    from frontier.profiling.linear_op import linear_op_impl
    from frontier.profiling.linear_op.deepseek_v4_operators import (
        DeepseekV4OperatorWrapper,
        SUPPORTED_VLLM_VERSIONS as DSV4_VERSIONS,
    )

    assert DSV4_VERSIONS == ("v0.28.0",)
    with pytest.raises(ValueError, match="DeepseekV4OperatorWrapper"):
        DeepseekV4OperatorWrapper(
            model_config=SimpleNamespace(),
            num_tensor_parallel_workers=1,
            profile_method="cuda_event",
            rank=0,
            output_dir="/tmp/unused",
            profiling_plan=None,
            vllm_version="v0.10.2",
        )

    for wrong in ("v0.10.2", "step-5-preview"):
        with pytest.raises(RuntimeError, match="v0.28.0"):
            get_vllm_op_adapter(wrong).load_dsv4_tilelang_backend()

    tilelang_mod = ModuleType("vllm.model_executor.kernels.mhc.tilelang")
    ir_mod = ModuleType("vllm.ir")
    ln_mod = ModuleType("vllm.model_executor.layers.layernorm")
    ln_mod.RMSNorm = object()
    ln_mod.GemmaRMSNorm = object()
    monkeypatch.setitem(sys.modules, tilelang_mod.__name__, tilelang_mod)
    monkeypatch.setitem(sys.modules, ir_mod.__name__, ir_mod)
    monkeypatch.setitem(sys.modules, ln_mod.__name__, ln_mod)
    backend = get_vllm_op_adapter("v0.28.0").load_dsv4_tilelang_backend()
    assert backend["tilelang"] is tilelang_mod
    assert backend["ir"] is ir_mod

    for wrong in ("v0.10.2", "v0.28.0"):
        with pytest.raises(RuntimeError, match="step-5-preview"):
            get_vllm_op_adapter(wrong).load_swiglustep_and_mul_triton()
        with pytest.raises(RuntimeError, match="step-5-preview"):
            get_vllm_op_adapter(wrong).step5_ffn_merge("a", "b")
        with pytest.raises(ValueError, match="Step5RMSNorm"):
            layernorm.Step5RMSNorm(
                64,
                eps=1e-6,
                zero_centered=True,
                dtype="float32",
                fp32_residual_connection=False,
                vllm_version=wrong,
            )
        with pytest.raises(ValueError, match="SwigluStepAndMul"):
            activation.SwigluStepAndMul(limit=7.0, vllm_version=wrong)
        with pytest.raises(ValueError, match="step5_ffn_merge"):
            linear_op_impl.step5_ffn_merge(
                SimpleNamespace(is_cuda=False),
                SimpleNamespace(is_cuda=False),
                vllm_version=wrong,
            )


def test_linear_op_workers_and_kernel_gap_propagate_vllm_version(monkeypatch, tmp_path):
    from frontier.profiling.linear_op import main as linear_main
    from frontier.profiling.other_overhead.kernel_gap import main as kernel_gap_main

    captured_calls = []

    class DummyWrapper:
        def __init__(self, **kwargs):
            captured_calls.append(("wrapper", kwargs, get_active_vllm_op_adapter().vllm_version))

        def profile(self, num_tokens):
            return {"num_tokens": num_tokens}

        def get_worker_receipt(self):
            return {"ok": True}

    monkeypatch.setattr(linear_main, "_CUDA_INITIALIZED", True)
    monkeypatch.setattr(linear_main, "_CUDA_GPU_ID", 0)
    monkeypatch.setattr(linear_main, "_CUDA_GPU_LOCAL_IDX", 0)
    monkeypatch.setattr(
        linear_main,
        "_ensure_torch_available",
        lambda: SimpleNamespace(cuda=SimpleNamespace(current_device=lambda: 0)),
    )
    monkeypatch.setattr(linear_main, "ModelConfig", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setitem(
        sys.modules,
        "frontier.profiling.linear_op.linear_op_wrapper",
        SimpleNamespace(linear_op_wrapper_class=lambda _plan: DummyWrapper),
    )

    wrapper_args = {
        "model_config_dict": {"name": "stub"},
        "num_tensor_parallel_workers": 1,
        "profile_method": "cuda_event",
        "output_dir": str(tmp_path),
        "profiling_plan": {"enabled_ops": []},
        "vllm_version": "v0.28.0",
    }
    res = linear_main._worker_profile_linear_op_task((wrapper_args, 16, 0, 0))
    assert res == {"num_tokens": 16}
    assert captured_calls[-1][1]["vllm_version"] == "v0.28.0"
    assert captured_calls[-1][2] == "v0.28.0"

    attest_res = linear_main._worker_attest_linear_op_task(
        (wrapper_args, 0, 0, "step-5-preview", False)
    )
    assert attest_res == {"ok": True}
    assert captured_calls[-1][1]["vllm_version"] == "step-5-preview"
    assert captured_calls[-1][2] == "step-5-preview"

    # linear_op.main rejects wrong --vllm_version before GPU work on DSV4 grid
    grid_file = tmp_path / "grid.json"
    grid_file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "linear_op",
            "--vllm_version",
            "v0.10.2",
            "--models",
            "deepseek-ai/DeepSeek-V4-Flash",
            "--deepseek_v4_operator_grid",
            str(grid_file),
            "--output_dir",
            str(tmp_path),
            "--disable_ray",
        ],
    )
    monkeypatch.setattr(
        linear_main,
        "run_preflight_version_and_dependency_checks",
        lambda **_kw: pytest.fail("preflight should follow DSV4 version validation"),
    )
    with pytest.raises(ValueError, match="DeepseekV4OperatorWrapper"):
        linear_main.main()

    # kernel_gap.decoder_layer_chain forwards vllm_version
    kg_calls = []

    class DummyKGWrapper:
        def __init__(self, *args, **kwargs):
            self.padded_vocab_size = 16
            kg_calls.append((args, kwargs))

    monkeypatch.setitem(
        sys.modules,
        "frontier.profiling.linear_op.linear_op_wrapper",
        SimpleNamespace(LinearOpWrapper=DummyKGWrapper),
    )
    monkeypatch.setitem(
        sys.modules,
        "frontier.profiling.common.model_config",
        SimpleNamespace(
            ModelConfig=SimpleNamespace(
                from_model_name=lambda _m: SimpleNamespace(max_position_embeddings=64)
            )
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "frontier.profiling.common.token_grids",
        SimpleNamespace(build_profile_position_indices=lambda *_a: [0]),
    )
    _install_fake_torch(monkeypatch)
    kernel_gap_main.decoder_layer_chain(
        "qwen2_dense_test", 1, tmp_path, vllm_version="v0.28.0"
    )
    assert kg_calls[-1][1]["vllm_version"] == "v0.28.0"
