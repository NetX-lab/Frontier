"""Architecture, AST, and subprocess isolation gates for versioned profiling runners."""

from __future__ import annotations

import ast
from contextlib import contextmanager
import importlib
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from frontier.profiling.moe.runners import (
    MoERunnerSpec,
    clear_moe_runner_cache,
    get_active_moe_runner,
    inspect_moe_runner_spec,
    load_moe_runner,
    resolve_moe_runner_spec,
)
from frontier.profiling.vllm_adapters import (
    get_active_vllm_op_adapter,
    reset_active_vllm_op_adapter,
    vllm_op_adapter_context,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
PROFILING_ROOT = REPO_ROOT / "frontier" / "profiling"

BANNED_SYMBOLS = frozenset(
    {
        "VLLM_API_VERSION",
        "has_legacy_block_fp8_op",
        "FRONTIER_FP8_GEMM_SURROGATE",
        "DEFAULT_VLLM_VERSION",
        "VLLM_AVAILABLE",
        "FP8_QUANT_AVAILABLE",
        "HAS_VLLM",
        "HAS_VLLM_REPLICATED_LINEAR",
        "HAS_FLASHINFER",
    }
)

THIRD_PARTY_PREFIXES = (
    "vllm",
    "flashinfer",
    "deep_gemm",
    "triton",
    "torch.ops",
    "vllm_flash_attn",
    "flash_attn",
    "aiter",
)

ALLOWLISTED_HOOKS = frozenset(
    {
        ("attention/dsa/vllm_runner.py", "_wrap_execute_model"),
        ("attention/dsv4_attn/graph_replay_runner.py", "_wrap_dispatch"),
        ("attention/dsv4_attn/runner.py", "patch_dummy_weight_finalizers"),
        ("collectives/vllm_collective_benchmark.py", "observe_collective_execution"),
    }
)

ATTESTATION_MARKERS = (
    "attest_worker_runtime",
    "attest_runtime",
    "run_preflight_version_and_dependency_checks",
    "validate_worker_payloads_or_quarantine",
    "write_unverified_debug_quarantine",
    "allow_unverified",
    "allow_unverified_runtime",
)


def _profiling_python_files() -> list[Path]:
    return sorted(PROFILING_ROOT.rglob("*.py"))


def _touches_third_party(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.ImportFrom):
            mod = sub.module or ""
            if any(mod == p or mod.startswith(f"{p}.") for p in THIRD_PARTY_PREFIXES):
                return True
        elif isinstance(sub, ast.Import):
            for alias in sub.names:
                if any(
                    alias.name == p or alias.name.startswith(f"{p}.")
                    for p in THIRD_PARTY_PREFIXES
                ):
                    return True
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            for p in THIRD_PARTY_PREFIXES:
                if sub.value == p or sub.value.startswith(f"{p}."):
                    return True
        elif isinstance(sub, (ast.Name, ast.Attribute)):
            unparsed = ast.unparse(sub)
            for p in THIRD_PARTY_PREFIXES:
                if unparsed == p or unparsed.startswith(f"{p}."):
                    return True
    return False


def _stmt_always_exits(stmt: ast.stmt) -> bool:
    if isinstance(stmt, (ast.Raise, ast.Return)):
        return True
    if isinstance(stmt, ast.If):
        return (
            _block_always_exits(stmt.body)
            and bool(stmt.orelse)
            and _block_always_exits(stmt.orelse)
        )
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        return _block_always_exits(stmt.body)
    return False


def _block_always_exits(stmts: list[ast.stmt]) -> bool:
    return bool(stmts) and _stmt_always_exits(stmts[-1])


def _stmt_always_raises(stmt: ast.stmt) -> bool:
    if isinstance(stmt, ast.Raise):
        return True
    if isinstance(stmt, ast.If):
        return (
            _block_always_raises(stmt.body)
            and bool(stmt.orelse)
            and _block_always_raises(stmt.orelse)
        )
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        return _block_always_raises(stmt.body)
    return False


def _block_always_raises(stmts: list[ast.stmt]) -> bool:
    return bool(stmts) and _stmt_always_raises(stmts[-1])


def _has_nested_try_with_handlers(stmts: list[ast.stmt]) -> bool:
    for stmt in stmts:
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.Try) and sub.handlers:
                return True
    return False


def _audit_source(
    rel_path: str, source: str, *, seen_allowlisted: set[tuple[str, str]] | None = None
) -> list[str]:
    tree = ast.parse(source, filename=rel_path)
    violations: list[str] = []

    # Part (a): zero-exception banned identifiers across AST + string literals
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in BANNED_SYMBOLS:
            violations.append(f"{rel_path}:{node.lineno}: banned identifier {node.id!r}")
        elif isinstance(node, ast.Attribute) and node.attr in BANNED_SYMBOLS:
            violations.append(f"{rel_path}:{node.lineno}: banned attribute {node.attr!r}")
        elif isinstance(node, ast.alias) and (
            node.name in BANNED_SYMBOLS or node.asname in BANNED_SYMBOLS
        ):
            violations.append(f"{rel_path}:{node.lineno}: banned import alias {node.name!r}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and (
            node.name in BANNED_SYMBOLS
        ):
            violations.append(f"{rel_path}:{node.lineno}: banned def {node.name!r}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and (
            node.value in BANNED_SYMBOLS
        ):
            violations.append(f"{rel_path}:{node.lineno}: banned literal {node.value!r}")

    stack: list[str] = []

    def _visit(node: ast.AST, enclosed_in_try_handler: bool = False) -> None:
        pushed = False
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            stack.append(node.name)
            pushed = True
        qual = ".".join(stack) if stack else "<module>"
        hook_key = (rel_path, qual)

        if isinstance(node, ast.Call):
            fn = ast.unparse(node.func)
            if fn in {"inspect.signature", "signature"}:
                if hook_key in ALLOWLISTED_HOOKS:
                    if seen_allowlisted is not None:
                        seen_allowlisted.add(hook_key)
                else:
                    violations.append(
                        f"{rel_path}:{node.lineno} ({qual}): forbidden {fn} call"
                    )
            elif fn == "hasattr":
                third_party_arg = any(_touches_third_party(arg) for arg in node.args)
                extra_native_target = any(
                    isinstance(sub, ast.Name) and sub.id in {"DeepseekV4ForCausalLM"}
                    for arg in node.args
                    for sub in ast.walk(arg)
                )
                if third_party_arg or extra_native_target:
                    if hook_key in ALLOWLISTED_HOOKS:
                        if seen_allowlisted is not None:
                            seen_allowlisted.add(hook_key)
                    else:
                        violations.append(
                            f"{rel_path}:{node.lineno} ({qual}): forbidden third-party hasattr({ast.unparse(node)})"
                        )

        next_enclosed = enclosed_in_try_handler
        if isinstance(node, ast.Try) and node.handlers:
            handler_names = [
                ast.unparse(h.type) if h.type is not None else "<bare>"
                for h in node.handlers
            ]
            relevant = any(
                any(
                    exc in name
                    for exc in (
                        "ImportError",
                        "ModuleNotFoundError",
                        "AttributeError",
                        "Exception",
                        "<bare>",
                    )
                )
                for name in handler_names
            )
            if relevant and any(_touches_third_party(stmt) for stmt in node.body):
                if hook_key in ALLOWLISTED_HOOKS:
                    if seen_allowlisted is not None:
                        seen_allowlisted.add(hook_key)
                else:
                    import_or_attr_only = all(
                        any(
                            exc in name
                            for exc in ("ImportError", "ModuleNotFoundError", "AttributeError")
                        )
                        and "Exception" not in name
                        and name != "<bare>"
                        for name in handler_names
                    )
                    if import_or_attr_only:
                        if enclosed_in_try_handler or _has_nested_try_with_handlers(node.body):
                            violations.append(
                                f"{rel_path}:{node.lineno} ({qual}): nested third-party try/except cascade"
                            )
                        elif not all(_block_always_raises(h.body) for h in node.handlers):
                            violations.append(
                                f"{rel_path}:{node.lineno} ({qual}): swallowed ImportError/AttributeError without unconditional raise"
                            )
                    else:
                        node_text = ast.unparse(node)
                        is_attestation = any(
                            marker in node_text for marker in ATTESTATION_MARKERS
                        )
                        all_raise = all(_block_always_raises(h.body) for h in node.handlers)
                        if not (all_raise or is_attestation):
                            violations.append(
                                f"{rel_path}:{node.lineno} ({qual}): unguarded third-party except {handler_names}"
                            )
            next_enclosed = True

        for child in ast.iter_child_nodes(node):
            child_enclosed = (
                False
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                else next_enclosed
            )
            _visit(child, enclosed_in_try_handler=child_enclosed)

        if pushed:
            stack.pop()

    _visit(tree)
    return violations


def _top_level_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    return imports


def _all_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            imports.add(mod)
            for alias in node.names:
                if mod:
                    imports.add(f"{mod}.{alias.name}")
                else:
                    imports.add(alias.name)
    return imports


@contextmanager
def _fake_torch_env(monkeypatch):
    fake_torch = ModuleType("torch")
    fake_torch.__path__ = []
    fake_nn = ModuleType("torch.nn")
    fake_nn.__path__ = []
    fake_functional = ModuleType("torch.nn.functional")
    fake_init = ModuleType("torch.nn.init")
    fake_init.xavier_normal_ = lambda *a, **k: None
    fake_init.xavier_uniform_ = lambda *a, **k: None
    fake_init.zeros_ = lambda *a, **k: None
    fake_parameter_mod = ModuleType("torch.nn.parameter")
    fake_distributed = ModuleType("torch.distributed")
    fake_autograd = ModuleType("torch.autograd")
    fake_autograd.Function = type("Function", (), {})
    fake_profiler = ModuleType("torch.profiler")

    class _Module:
        def __init__(self):
            pass

        def register_buffer(self, name, val):
            setattr(self, name, val)

        def to(self, *args, **kwargs):
            return self

        def cuda(self):
            return self

        def eval(self):
            return self

        def parameters(self):
            return ()

    class _Linear(_Module):
        def __init__(self, in_features, out_features, bias=True, dtype=None):
            super().__init__()
            self.in_features = in_features
            self.out_features = out_features

    class _Parameter:
        def __init__(self, data, requires_grad=True):
            self.data = data
            self.requires_grad = requires_grad

    fake_nn.Module = _Module
    fake_nn.Linear = _Linear
    fake_nn.GELU = _Module
    fake_nn.ReLU = _Module
    fake_nn.Parameter = _Parameter
    fake_parameter_mod.Parameter = _Parameter
    fake_nn.parameter = fake_parameter_mod
    fake_nn.functional = fake_functional
    fake_nn.init = fake_init
    fake_torch.nn = fake_nn
    fake_torch.distributed = fake_distributed
    fake_torch.autograd = fake_autograd
    fake_torch.profiler = fake_profiler
    fake_torch.Tensor = object
    fake_torch.dtype = object
    fake_torch.device = lambda d: d
    fake_torch.float16 = "float16"
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.float32 = "float32"
    fake_torch.int32 = "int32"
    fake_torch.int64 = "int64"
    fake_torch.uint8 = "uint8"
    fake_torch.float8_e4m3fn = "float8_e4m3fn"
    fake_torch.inference_mode = lambda: (lambda fn: fn)
    fake_torch.zeros = lambda *args, **kwargs: SimpleNamespace(shape=args, dtype=kwargs.get("dtype"))
    fake_torch.empty = lambda *args, **kwargs: SimpleNamespace(shape=args, dtype=kwargs.get("dtype"))
    fake_cuda = ModuleType("torch.cuda")
    fake_cuda.set_device = lambda idx: None
    fake_cuda.current_device = lambda: 0
    fake_cuda.synchronize = lambda: None
    fake_torch.cuda = fake_cuda
    fake_torch.version = SimpleNamespace(cuda="12.8", hip=None)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.nn", fake_nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_functional)
    monkeypatch.setitem(sys.modules, "torch.nn.init", fake_init)
    monkeypatch.setitem(sys.modules, "torch.nn.parameter", fake_parameter_mod)
    monkeypatch.setitem(sys.modules, "torch.cuda", fake_cuda)
    monkeypatch.setitem(sys.modules, "torch.distributed", fake_distributed)
    monkeypatch.setitem(sys.modules, "torch.autograd", fake_autograd)
    monkeypatch.setitem(sys.modules, "torch.profiler", fake_profiler)
    touched_modules = (
        "frontier.profiling.common.cuda_timer",
        "frontier.profiling.common.l2_cache",
        "frontier.profiling.common.layers",
        "frontier.profiling.common.layers.activation",
        "frontier.profiling.common.layers.layernorm",
        "frontier.profiling.common.layers.rotary_embedding",
        "frontier.profiling.common.parallel_utils",
        "frontier.profiling.common.parallel_utils.fp8_block_linear",
        "frontier.profiling.common.parallel_utils.parallel_state",
        "frontier.profiling.common.parallel_utils.tensor_parallel_layers",
        "frontier.profiling.common.parallel_utils.tensor_parallel_mappings",
        "frontier.profiling.common.parallel_utils.tensor_parallel_utils",
        "frontier.profiling.moe.balanced_routing",
        "frontier.profiling.moe.moe_impl",
        "frontier.profiling.moe.moe_wrapper",
    )
    for mod_name in touched_modules:
        sys.modules.pop(mod_name, None)
        if "." in mod_name:
            parent_name, child_attr = mod_name.rsplit(".", 1)
            parent_mod = sys.modules.get(parent_name)
            if parent_mod is not None and child_attr in parent_mod.__dict__:
                del parent_mod.__dict__[child_attr]
    before_profiling = {
        name: mod
        for name, mod in sys.modules.items()
        if name == "frontier.profiling" or name.startswith("frontier.profiling.")
    }
    try:
        yield fake_torch
    finally:
        for mod_name in sorted(
            [
                name
                for name in list(sys.modules)
                if (name == "frontier.profiling" or name.startswith("frontier.profiling."))
                and name not in before_profiling
            ],
            key=len,
            reverse=True,
        ):
            sys.modules.pop(mod_name, None)
            if "." in mod_name:
                parent_name, child_attr = mod_name.rsplit(".", 1)
                parent_mod = sys.modules.get(parent_name)
                if parent_mod is not None and child_attr in parent_mod.__dict__:
                    del parent_mod.__dict__[child_attr]
        reset_active_vllm_op_adapter()


# ---------------------------------------------------------------------------
# (a) & (b) Repo-wide AST audit + allowlisted hooks + planted negative tests
# ---------------------------------------------------------------------------


def test_profiling_repo_passes_ast_isolation_and_preserves_allowlisted_hooks() -> None:
    files = _profiling_python_files()
    assert len(files) >= 50
    all_violations: list[str] = []
    seen_allowlisted: set[tuple[str, str]] = set()
    for path in files:
        rel = path.relative_to(PROFILING_ROOT).as_posix()
        all_violations.extend(
            _audit_source(rel, path.read_text(encoding="utf-8"), seen_allowlisted=seen_allowlisted)
        )
    assert all_violations == [], "AST isolation violations:\n" + "\n".join(all_violations)
    assert seen_allowlisted == ALLOWLISTED_HOOKS


@pytest.mark.parametrize(
    ("name", "snippet", "expected_fragment"),
    [
        (
            "banned_symbol",
            "VLLM_API_VERSION = '0.10.x'\n",
            "banned identifier 'VLLM_API_VERSION'",
        ),
        (
            "nested_cascade",
            (
                "def f():\n"
                "    try:\n"
                "        try:\n"
                "            from vllm.a import X\n"
                "        except ImportError:\n"
                "            from vllm.b import X\n"
                "    except ImportError as exc:\n"
                "        raise ImportError('missing') from exc\n"
            ),
            "nested third-party try/except cascade",
        ),
        (
            "swallowed_import",
            (
                "try:\n"
                "    from flashinfer import Wrapper\n"
                "except ImportError:\n"
                "    Wrapper = None\n"
            ),
            "swallowed ImportError/AttributeError without unconditional raise",
        ),
        (
            "swallowed_attribute_error",
            (
                "def probe():\n"
                "    try:\n"
                "        return torch.ops.vllm.foo\n"
                "    except AttributeError:\n"
                "        return None\n"
            ),
            "swallowed ImportError/AttributeError without unconditional raise",
        ),
        (
            "unallowlisted_hasattr",
            (
                "def probe():\n"
                "    return hasattr(torch.ops.vllm, 'all_reduce')\n"
            ),
            "forbidden third-party hasattr",
        ),
        (
            "unallowlisted_inspect_signature",
            (
                "import inspect\n"
                "def wrap(fn):\n"
                "    return inspect.signature(fn)\n"
            ),
            "forbidden inspect.signature call",
        ),
        (
            "unguarded_exception",
            (
                "def f():\n"
                "    try:\n"
                "        from vllm import ops\n"
                "    except Exception:\n"
                "        return None\n"
            ),
            "unguarded third-party except",
        ),
    ],
)
def test_ast_isolation_auditor_rejects_planted_regressions(
    name: str, snippet: str, expected_fragment: str
) -> None:
    violations = _audit_source(f"planted/{name}.py", snippet)
    assert any(expected_fragment in item for item in violations), (
        f"Expected {expected_fragment!r} for {name}, got {violations}"
    )


# ---------------------------------------------------------------------------
# (c) Cross-version & shared-shell import isolation
# ---------------------------------------------------------------------------


def test_moe_runner_and_shell_cross_version_import_isolation() -> None:
    runners_dir = PROFILING_ROOT / "moe" / "runners"
    forbidden_runtime_top = {"torch", "vllm", "flashinfer", "triton", "ray"}

    for path in list(runners_dir.glob("*.py")) + [PROFILING_ROOT / "moe" / "moe_vllm_kernel.py"]:
        top_roots = {mod.split(".")[0] for mod in _top_level_imports(path)}
        assert not (top_roots & forbidden_runtime_top), (
            f"{path.name} leaked top-level runtime imports: {sorted(top_roots & forbidden_runtime_top)}"
        )

    v0102_imports = _all_imports(runners_dir / "v0_10_2.py")
    for forbidden in (
        "frontier.profiling.moe.runners._modular_oracle",
        "frontier.profiling.moe.fp8_block_experts",
        "frontier.profiling.moe.mxfp4_marlin_experts",
        "frontier.profiling.moe.runners.v0_28_0",
        "frontier.profiling.moe.runners.step_5_preview",
    ):
        assert not any(
            mod == forbidden or mod.startswith(f"{forbidden}.")
            for mod in v0102_imports
        ), f"v0_10_2.py illegally imports {forbidden}"

    v0280_imports = _all_imports(runners_dir / "v0_28_0.py")
    for forbidden in (
        "frontier.profiling.moe.runners.v0_10_2",
        "frontier.profiling.moe.runners.step_5_preview",
        "frontier.profiling.moe.fp8_block_experts",
        "frontier.profiling.moe.mxfp4_marlin_experts",
    ):
        assert forbidden not in v0280_imports, f"v0_28_0.py illegally imports {forbidden}"

    step5_imports = _all_imports(runners_dir / "step_5_preview.py")
    for forbidden in (
        "frontier.profiling.moe.runners.v0_10_2",
        "frontier.profiling.moe.runners.v0_28_0",
        "frontier.profiling.moe.fp8_block_experts",
        "frontier.profiling.moe.mxfp4_marlin_experts",
    ):
        assert forbidden not in step5_imports, f"step_5_preview.py illegally imports {forbidden}"

    oracle_imports = _all_imports(runners_dir / "_modular_oracle.py")
    for forbidden in (
        "frontier.profiling.moe.runners.v0_10_2",
        "frontier.profiling.moe.runners.v0_28_0",
        "frontier.profiling.moe.runners.step_5_preview",
        "frontier.profiling.moe.fp8_block_experts",
        "frontier.profiling.moe.mxfp4_marlin_experts",
    ):
        assert forbidden not in oracle_imports, f"_modular_oracle.py illegally imports {forbidden}"

    for shell_name in ("moe_vllm_kernel.py", "moe_impl.py", "moe_wrapper.py", "main.py"):
        shell_imports = _all_imports(PROFILING_ROOT / "moe" / shell_name)
        for direct in (
            "frontier.profiling.moe.runners.v0_10_2",
            "frontier.profiling.moe.runners.v0_28_0",
            "frontier.profiling.moe.runners.step_5_preview",
            "frontier.profiling.moe.runners._modular_oracle",
            "frontier.profiling.moe.fp8_block_experts",
            "frontier.profiling.moe.mxfp4_marlin_experts",
        ):
            assert not any(
                mod == direct or mod.startswith(f"{direct}.")
                for mod in shell_imports
            ), f"Shared shell moe/{shell_name} directly imports {direct}"


@pytest.mark.parametrize("first", ["vllm_adapters", "moe.runners"])
def test_pure_cpu_moe_runners_import_without_runtime_packages(first: str) -> None:
    script = (
        "import sys\n"
        "class Blocker:\n"
        "    BLOCKED = {'torch', 'vllm', 'flashinfer', 'triton', 'ray'}\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname.split('.')[0] in self.BLOCKED:\n"
        "            raise ImportError(f'blocked {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, Blocker())\n"
        f"import frontier.profiling.{first}\n"
        "from frontier.profiling.vllm_adapters import VLLM_ADAPTER_REGISTRY\n"
        "from frontier.profiling.moe import moe_vllm_kernel\n"
        "from frontier.profiling.moe.runners import inspect_moe_runner_spec, load_moe_runner\n"
        "for version, adapter in VLLM_ADAPTER_REGISTRY.items():\n"
        "    assert inspect_moe_runner_spec(version) is adapter.moe_runner_spec\n"
        "    assert adapter.moe_runner_spec.module_path not in sys.modules\n"
        "assert inspect_moe_runner_spec('v0.10.2').runner_id == 'v0.10.2_triton_moe'\n"
        "load_moe_runner('v0.10.2')\n"
        "assert 'frontier.profiling.moe.runners._modular_oracle' not in sys.modules\n"
        "assert 'frontier.profiling.moe.runners.v0_28_0' not in sys.modules\n"
        "assert 'frontier.profiling.moe.runners.step_5_preview' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"


# ---------------------------------------------------------------------------
# (d) MoE runner isolation, fail-closed ReplicatedLinear, frontier_loop gate
# ---------------------------------------------------------------------------


def test_moe_runner_registry_binding_and_version_capabilities(monkeypatch) -> None:
    reset_active_vllm_op_adapter()
    clear_moe_runner_cache()
    with pytest.raises(RuntimeError, match="No active vLLM operator adapter"):
        resolve_moe_runner_spec()
    with pytest.raises(RuntimeError, match="No active vLLM operator adapter"):
        get_active_moe_runner()
    with pytest.raises(ValueError, match="is not a known version"):
        inspect_moe_runner_spec("v0.9.9")

    assert inspect_moe_runner_spec("v0.10.2").supports_mxfp4 is False
    assert inspect_moe_runner_spec("v0.28.0") == MoERunnerSpec(
        vllm_version="v0.28.0",
        runner_id="v0.28.0_modular_moe",
        module_path="frontier.profiling.moe.runners.v0_28_0",
        symbol_name="Vllm0280MoERunner",
        supports_bf16=True,
        supports_block_fp8=True,
        supports_mxfp4=True,
        supports_position_cyclic=False,
        supports_sigmoid_bias_gating=False,
        supports_swiglustep=False,
        isolation_boundary=inspect_moe_runner_spec("v0.28.0").isolation_boundary,
    )
    assert inspect_moe_runner_spec("step-5-preview").supports_swiglustep is True

    with vllm_op_adapter_context("v0.10.2"):
        runner = get_active_moe_runner()
        assert runner.vllm_version == "v0.10.2"
        with pytest.raises(NotImplementedError, match="GateLinear"):
            runner.load_gate_linear()
        with pytest.raises(NotImplementedError, match="grouped_topk_sigmoid"):
            runner.load_grouped_topk()

    v0280 = load_moe_runner("v0.28.0")
    with pytest.raises(NotImplementedError, match="step-5-preview"):
        v0280.load_sigmoid_bias_router()
    with pytest.raises(NotImplementedError, match="step-5-preview"):
        v0280.load_position_router()
    with pytest.raises(NotImplementedError, match="swiglustep"):
        v0280.get_native_routed_experts(activation="swiglustep")

    monkeypatch.setitem(sys.modules, "vllm", None)
    monkeypatch.setitem(sys.modules, "vllm.config", None)
    monkeypatch.setitem(sys.modules, "vllm.forward_context", None)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.fused_moe.router.gate_linear", None)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router", None)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.fused_moe.router.router_factory", None)
    step5 = load_moe_runner("step-5-preview")
    with pytest.raises(ImportError, match="step-5-preview"):
        step5.load_sigmoid_bias_router()
    with pytest.raises(ImportError, match="step-5-preview"):
        step5.load_position_router()
    with pytest.raises(ImportError, match="step-5-preview"):
        step5.load_forward_context_helpers()


def test_v0102_runner_rejects_mxfp4_and_non_silu_and_missing_vllm(monkeypatch) -> None:
    with _fake_torch_env(monkeypatch):
        runner = load_moe_runner("v0.10.2")
        with pytest.raises(NotImplementedError, match="MXFP4"):
            runner.profile_fused_moe_kernel(
                num_tokens=2,
                num_experts=2,
                hidden_dim=16,
                expert_hidden_dim=16,
                top_k=1,
                topk_weights=None,
                topk_ids=None,
                use_mxfp4=True,
            )
        with pytest.raises(NotImplementedError, match="MXFP4"):
            runner.profile_fused_moe_kernel(
                num_tokens=2,
                num_experts=2,
                hidden_dim=16,
                expert_hidden_dim=16,
                top_k=1,
                topk_weights=None,
                topk_ids=None,
                mxfp4_weight_source="checkpoint",
            )
        with pytest.raises(NotImplementedError, match="swiglustep"):
            runner.profile_fused_moe_kernel(
                num_tokens=2,
                num_experts=2,
                hidden_dim=16,
                expert_hidden_dim=16,
                top_k=1,
                topk_weights=None,
                topk_ids=None,
                activation="swiglustep",
            )

        monkeypatch.setitem(sys.modules, "vllm", None)
        monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.linear", None)
        monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.fused_moe.fused_moe", None)
        with pytest.raises(ImportError, match="ReplicatedLinear"):
            runner.load_replicated_linear()
        with pytest.raises(ImportError, match="fused_topk"):
            runner.load_fused_topk()
        with pytest.raises(ImportError, match="moe_align_block_size"):
            runner.load_moe_align_block_size()


def test_moe_impl_replicated_linear_and_shuffler_fail_closed(monkeypatch) -> None:
    with _fake_torch_env(monkeypatch):
        monkeypatch.setitem(sys.modules, "vllm", None)
        monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.linear", None)
        monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.fused_moe", None)
        monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.fused_moe.fused_moe", None)
        monkeypatch.setitem(
            sys.modules, "vllm.model_executor.layers.fused_moe.moe_align_block_size", None
        )
        moe_impl = importlib.import_module("frontier.profiling.moe.moe_impl")
        assert not hasattr(moe_impl, "HAS_VLLM")
        assert not hasattr(moe_impl, "HAS_VLLM_REPLICATED_LINEAR")
        monkeypatch.setattr(moe_impl, "CudaTimer", lambda *a: None)
        monkeypatch.setattr(moe_impl, "raise_if_fp8_requested", lambda *a: None)
        monkeypatch.setattr(moe_impl, "ensure_vllm_single_rank_parallel_state", lambda: None)

        # use_vllm_fused_topk=True with missing ReplicatedLinear must raise ImportError (never torch_linear)
        fused_mod = ModuleType("vllm.model_executor.layers.fused_moe")
        fused_mod.fused_topk = lambda *a, **k: None
        monkeypatch.setitem(sys.modules, fused_mod.__name__, fused_mod)
        with vllm_op_adapter_context("v0.28.0"):
            with pytest.raises(ImportError, match="ReplicatedLinear"):
                moe_impl.MoEGatingNetwork(64, 4, 2, use_vllm_fused_topk=True)

        # torch.nn.Linear fallback is allowed ONLY when use_vllm_fused_topk=False
        gate = moe_impl.MoEGatingNetwork(64, 4, 2, use_vllm_fused_topk=False)
        assert gate.linear_backend == "torch_linear"

        # MoETokenShuffler fails closed when unbound or missing vllm
        reset_active_vllm_op_adapter()
        with pytest.raises(RuntimeError, match="No active vLLM operator adapter"):
            moe_impl.MoETokenShuffler(4, 2, 64, 64, "float16", True)
        with vllm_op_adapter_context("v0.28.0"):
            with pytest.raises(ImportError, match="moe_align_block_size"):
                moe_impl.MoETokenShuffler(4, 2, 64, 64, "float16", True)

        # SigmoidBiasGatingNetwork rejects non-step-5-preview versions
        router = SimpleNamespace(
            scoring_func="sigmoid",
            uses_selection_bias=True,
            gate_precision=moe_impl.PrecisionType.FP32,
            renormalize=True,
            routed_scaling_factor=1.0,
        )
        with pytest.raises(ValueError, match="step-5-preview"):
            moe_impl.SigmoidBiasGatingNetwork(
                hidden_dim=64,
                num_experts=8,
                router_topk=2,
                router=router,
                vllm_version="v0.28.0",
            )


def test_frontier_loop_and_disable_load_imbalance_fail_closed_and_quarantine(
    monkeypatch, tmp_path: Path
) -> None:
    script = (REPO_ROOT / "examples" / "profiling" / "profile_moe.sh").read_text(
        encoding="utf-8"
    )
    assert "--disable_load_imbalance" not in script

    from frontier.profiling.moe import main as moe_main

    # 1) Without --allow_unverified_runtime -> RuntimeError before Ray/GPU work, zero outputs
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "moe.main",
            "--vllm_version",
            "v0.28.0",
            "--device",
            "h200",
            "--disable_load_imbalance",
            "--output_dir",
            str(tmp_path / "fail_closed"),
        ],
    )
    with pytest.raises(RuntimeError, match="non-admissible for native timing"):
        moe_main.main()
    assert not (tmp_path / "fail_closed").exists()

    # 2) With --allow_unverified_runtime -> quarantine JSON only, no CSV/YAML/sidecar
    quarantine_dir = tmp_path / "quarantined"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "moe.main",
            "--vllm_version",
            "v0.28.0",
            "--device",
            "h200",
            "--disable_load_imbalance",
            "--allow_unverified_runtime",
            "--output_dir",
            str(quarantine_dir),
        ],
    )
    moe_main.main()
    files = list(quarantine_dir.rglob("*"))
    assert len(files) == 1
    assert files[0].name.endswith(".unverified_debug.json")
    payload = json.loads(files[0].read_text(encoding="utf-8"))
    assert payload["executed_provider"] == "frontier_loop"

    # 3) MoEWrapper construction with use_vllm_kernel=False remains valid, but profile() rejects
    with _fake_torch_env(monkeypatch):
        moe_wrapper = importlib.import_module("frontier.profiling.moe.moe_wrapper")
        assert (
            moe_wrapper.resolve_grouped_gemm_backend(
                use_vllm_kernel=False, mxfp4_weight_source=None
            )
            == "frontier_loop"
        )
        wrapper = object.__new__(moe_wrapper.MoEWrapper)
        wrapper.use_vllm_kernel = False
        wrapper.allow_unverified_runtime = False
        wrapper.routing_runtime_path = "standard_fused_topk"
        with pytest.raises(RuntimeError, match="non-admissible for native timing"):
            wrapper.profile(num_tokens=4)

        class _DummySubmodule:
            def __init__(self, *args, **kwargs):
                pass

            def to(self, *args, **kwargs):
                return self

            def cuda(self):
                return self

            def eval(self):
                return self

        monkeypatch.setattr(moe_wrapper, "MoEGatingNetwork", _DummySubmodule)
        monkeypatch.setattr(moe_wrapper, "MoETokenShuffler", _DummySubmodule)
        monkeypatch.setattr(moe_wrapper, "MoEGroupedGEMM", _DummySubmodule)
        monkeypatch.setattr(moe_wrapper, "l2_cache_eviction", lambda: (lambda: None))
        monkeypatch.setattr(moe_wrapper.MoEWrapper, "_initialize_weights", lambda self: None)
        monkeypatch.setattr(moe_wrapper.MoEWrapper, "_init_gating_runtime_context_state", lambda self: None)
        from frontier.profiling.common.model_config import ModelConfig
        constructed = moe_wrapper.MoEWrapper(
            model_config=ModelConfig.from_model_name("Qwen3-30B-A3B-tiny"),
            num_tensor_parallel_workers=1,
            expert_parallel_size=1,
            profile_method="cuda_event",
            rank=0,
            output_dir=str(tmp_path / "constructed"),
            use_vllm_kernel=False,
        )
        assert constructed.use_vllm_kernel is False
        with pytest.raises(RuntimeError, match="non-admissible for native timing"):
            constructed.profile(num_tokens=4)


def test_worker_profile_and_attest_tasks_forward_and_bind_vllm_version(monkeypatch) -> None:
    from frontier.profiling.moe import main as moe_main

    captured = {}

    class _FakeWrapper:
        def __init__(self, **kwargs):
            captured["wrapper_kwargs"] = kwargs
            captured["active_adapter"] = get_active_vllm_op_adapter().vllm_version

        def get_worker_receipt(self):
            return {"worker_pid": 1}

        def profile(self, **kwargs):
            captured["profile_kwargs"] = kwargs
            return {"ok": True}

    reset_active_vllm_op_adapter()
    monkeypatch.setattr(moe_main, "_ensure_torch_available", lambda: SimpleNamespace(
        cuda=SimpleNamespace(set_device=lambda idx: None)
    ))
    monkeypatch.setattr(moe_main, "_get_moe_wrapper_class", lambda: _FakeWrapper)
    monkeypatch.setattr(moe_main, "ModelConfig", lambda **kwargs: SimpleNamespace(**kwargs))
    monkeypatch.setattr(moe_main, "_CUDA_INITIALIZED", False)
    monkeypatch.setattr(moe_main, "_CUDA_GPU_ID", None)

    receipt = moe_main._worker_attest_moe_task(
        (
            0,
            0,
            {},
            {
                "num_tensor_parallel_workers": 1,
                "expert_parallel_size": 8,
                "rank": 0,
                "profile_method": "cuda_event",
                "output_dir": "/unused",
                "use_vllm_kernel": True,
                "routed_layer_group": None,
            },
            "step-5-preview",
            True,
        )
    )
    assert receipt == {"worker_pid": 1}
    assert captured["active_adapter"] == "step-5-preview"
    assert captured["wrapper_kwargs"]["vllm_version"] == "step-5-preview"
    assert captured["wrapper_kwargs"]["allow_unverified_runtime"] is True

    reset_active_vllm_op_adapter()
    monkeypatch.setattr(moe_main, "_CUDA_INITIALIZED", False)
    monkeypatch.setattr(moe_main, "_CUDA_GPU_ID", None)

    result = moe_main._worker_profile_task(
        (
            0,
            0,
            {},
            {
                "num_tensor_parallel_workers": 1,
                "expert_parallel_size": 8,
                "rank": 0,
                "profile_method": "cuda_event",
                "output_dir": "/unused",
                "use_vllm_kernel": True,
                "routed_layer_group": None,
                "vllm_version": "v0.28.0",
                "allow_unverified_runtime": True,
            },
            {"num_tokens": 16, "load_distribution": "uniform", "seed": 0},
        )
    )
    assert result == {"ok": True}
    assert captured["active_adapter"] == "v0.28.0"
    assert captured["wrapper_kwargs"]["vllm_version"] == "v0.28.0"
    assert captured["wrapper_kwargs"]["allow_unverified_runtime"] is True


# ---------------------------------------------------------------------------
# (e) Fresh-subprocess pure-CPU --dry_run checks across all 4 families
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("module_name", "argv", "expected_keys"),
    [
        (
            "frontier.profiling.linear_op.main",
            ["--vllm_version", "v0.10.2", "--models", "qwen2_dense_test", "--dry_run"],
            {"models", "num_tokens", "profile_method"},
        ),
        (
            "frontier.profiling.moe.main",
            [
                "--vllm_version",
                "v0.28.0",
                "--device",
                "h200",
                "--models",
                "Qwen3-30B-A3B-tiny",
                "--dry_run",
            ],
            {"models", "num_tokens", "profile_method"},
        ),
        (
            "frontier.profiling.attention.main",
            ["--vllm_version", "v0.10.2", "--models", "qwen2_dense_test", "--dry_run"],
            {"vllm_version", "attention_backend", "runner_module"},
        ),
        (
            "frontier.profiling.collectives.main",
            [
                "--vllm_version",
                "step-5-preview",
                "--num_gpus",
                "4",
                "--num_workers_per_node_combinations",
                "2",
                "4",
                "--dry_run",
            ],
            {"vllm_version", "num_gpus", "worker_counts"},
        ),
    ],
)
def test_pure_cpu_subprocess_dry_run_all_four_families(
    module_name: str, argv: list[str], expected_keys: set[str]
) -> None:
    harness = (
        "import runpy, sys\n"
        "class Blocker:\n"
        "    BLOCKED = {'torch', 'vllm', 'flashinfer', 'triton', 'ray'}\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname.split('.')[0] in self.BLOCKED:\n"
        "            raise ImportError(f'blocked in pure-CPU check: {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, Blocker())\n"
        "mod = sys.argv[1]\n"
        "sys.argv = [mod, *sys.argv[2:]]\n"
        "runpy.run_module(mod, run_name='__main__')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", harness, module_name, *argv],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"{module_name} failed dry_run rc={proc.returncode}\n"
        f"stderr={proc.stderr}\nstdout={proc.stdout}"
    )
    json_start = proc.stdout.find("{")
    assert json_start != -1, f"Expected JSON in stdout for {module_name}, got:\n{proc.stdout}"
    payload = json.loads(proc.stdout[json_start:])
    assert expected_keys <= set(payload.keys())


# ---------------------------------------------------------------------------
# (f) Module-level symtable + AST undefined global/free reference audit
# ---------------------------------------------------------------------------

_MODULE_DUNDERS = frozenset(
    {
        "__class__",
        "__name__",
        "__file__",
        "__doc__",
        "__package__",
        "__spec__",
        "__annotations__",
        "__builtins__",
        "__cached__",
        "__loader__",
        "__path__",
        "__all__",
    }
)


def _collect_ast_target_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    if isinstance(node, ast.Name):
        names.add(node.id)
    elif isinstance(node, (ast.Tuple, ast.List)):
        for elt in node.elts:
            names.update(_collect_ast_target_names(elt))
    elif isinstance(node, ast.Starred):
        names.update(_collect_ast_target_names(node.value))
    return names


def _collect_module_bindings(stmts: list[ast.stmt]) -> set[str]:
    bound: set[str] = set()
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(stmt.name)
        elif isinstance(stmt, ast.Import):
            for alias in stmt.names:
                bound.add(alias.asname or alias.name.split(".", 1)[0])
        elif isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                if alias.name != "*":
                    bound.add(alias.asname or alias.name)
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                bound.update(_collect_ast_target_names(target))
        elif isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                bound.update(_collect_ast_target_names(stmt.target))
        elif isinstance(stmt, ast.AugAssign):
            bound.update(_collect_ast_target_names(stmt.target))
        elif isinstance(stmt, ast.If):
            bound.update(_collect_module_bindings(stmt.body))
            bound.update(_collect_module_bindings(stmt.orelse))
        elif isinstance(stmt, ast.Try):
            bound.update(_collect_module_bindings(stmt.body))
            for handler in stmt.handlers:
                if handler.name:
                    bound.add(handler.name)
                bound.update(_collect_module_bindings(handler.body))
            bound.update(_collect_module_bindings(stmt.orelse))
            bound.update(_collect_module_bindings(stmt.finalbody))
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                if item.optional_vars is not None:
                    bound.update(_collect_ast_target_names(item.optional_vars))
            bound.update(_collect_module_bindings(stmt.body))
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            bound.update(_collect_ast_target_names(stmt.target))
            bound.update(_collect_module_bindings(stmt.body))
            bound.update(_collect_module_bindings(stmt.orelse))
    return bound


def _find_undefined_global_references(rel_path: str, source: str) -> list[str]:
    import builtins
    import symtable

    allowed = frozenset(dir(builtins)) | _MODULE_DUNDERS
    tree = ast.parse(source, filename=rel_path)
    table = symtable.symtable(source, rel_path, "exec")
    module_bound = _collect_module_bindings(tree.body)
    issues: list[str] = []

    def _walk(st: symtable.SymbolTable, defined_above: set[str]) -> None:
        local_defined = set(defined_above)
        if st.get_type() != "module":
            for sym in st.get_symbols():
                if sym.is_local() or sym.is_parameter() or sym.is_imported():
                    local_defined.add(sym.get_name())
        for sym in st.get_symbols():
            name = sym.get_name()
            if (
                sym.is_referenced()
                and not (sym.is_local() or sym.is_parameter() or sym.is_imported())
            ):
                if name in allowed or name in defined_above:
                    continue
                if sym.is_global():
                    if name not in module_bound:
                        issues.append(
                            f"{rel_path}:{st.get_lineno()}:{st.get_name()}: undefined global {name!r}"
                        )
                elif sym.is_free():
                    issues.append(
                        f"{rel_path}:{st.get_lineno()}:{st.get_name()}: undefined free {name!r}"
                    )
                elif st.get_type() == "module" and name not in module_bound:
                    issues.append(
                        f"{rel_path}:{st.get_lineno()}:{st.get_name()}: undefined module name {name!r}"
                    )
        next_defined = defined_above if st.get_type() == "class" else local_defined
        for child in st.get_children():
            _walk(child, next_defined)

    _walk(table, set())
    return issues


def test_profiling_modules_have_no_undefined_global_references() -> None:
    planted = _find_undefined_global_references(
        "planted/missing_global.py",
        (
            "class Block:\n"
            "    nullcontext = 1\n"
            "    def forward(self):\n"
            "        with nullcontext():\n"
            "            return 1\n"
        ),
    )
    assert any("undefined global 'nullcontext'" in item for item in planted), planted

    issues: list[str] = []
    for path in _profiling_python_files():
        rel = path.relative_to(PROFILING_ROOT).as_posix()
        issues.extend(_find_undefined_global_references(rel, path.read_text(encoding="utf-8")))
    assert issues == [], "Undefined global/free references:\n" + "\n".join(issues)
