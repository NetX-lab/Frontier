"""Tests for the staged profiling/runtime import boundary."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path
from typing import Mapping

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
PREDICTOR_ROOT = REPO_ROOT / "frontier/execution_time_predictor"
MEASUREMENT_CONTRACTS_PACKAGES = (
    "frontier.measurement_contracts",
    "frontier.measurement_contracts.kernel_gap",
    "frontier.measurement_contracts.moe_routing",
    "frontier.measurement_contracts.routed_layer_groups",
    "frontier.measurement_contracts.runtime_identity",
    "frontier.measurement_contracts.step5_attention",
    "frontier.measurement_contracts.step5_collectives",
)
# Simulator dependencies that the vLLM serving image the profilers run in lacks.
SIMULATOR_ONLY_PACKAGES = ("fasteners", "sklearn")
MEASUREMENT_CONTRACT_FORBIDDEN_PACKAGES = (
    "frontier.profiling",
    "torch",
    "vllm",
    "sklearn",
    "fasteners",
)
FORBIDDEN_PROFILER_MAINS = frozenset({
    "frontier.profiling.attention.main",
    "frontier.profiling.collectives.main",
    "frontier.profiling.cpu_overhead.benchmark_runner",
    "frontier.profiling.other_overhead.kernel_gap.main",
    "frontier.profiling.linear_op.main",
    "frontier.profiling.moe.main",
})
# Modules a GPU worker imports directly, besides each profiling package's main.
WORKER_ENTRY_MODULES = (
    "frontier.profiling.attention.dsv4_attn.graph_replay_runner",
    "frontier.profiling.collectives.vllm_collective_benchmark",
)
_BLOCKED_IMPORT = """
import importlib, sys
blocked = set(sys.argv[1].split(","))
for name in list(sys.modules):
    if name.split(".")[0] in blocked or any(name == b or name.startswith(b + ".") for b in blocked):
        del sys.modules[name]
for b in blocked:
    sys.modules[b] = None
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in blocked or any(name == b or name.startswith(b + ".") for b in blocked):
            raise ModuleNotFoundError(f"No module named {name!r}")
sys.meta_path.insert(0, Block())
for module in sys.argv[2:]:
    importlib.import_module(module)
"""

# Explicit per-file and per-symbol allowlist for legacy predictor schema/validation
# imports. No new predictor exemptions may be added here.
PREDICTOR_RUNTIME_SYMBOL_ALLOWLIST: dict[str, dict[str, frozenset[str]]] = {
    "frontier/execution_time_predictor/deepseek_v4.py": {
        "frontier.profiling.common.runtime_identity": frozenset({
            "IDENTITY_COLUMNS",
            "RuntimeIdentity",
        }),
        "frontier.profiling.other_overhead.engine_step_ops.schema": frozenset({
            "INPUT_SCOPE",
            "SAMPLING_SCOPE",
            "WRITE_SCOPE",
            "ZERO_SCOPE",
        }),
    },
    "frontier/execution_time_predictor/dsv4_composition.py": {
        "frontier.profiling.other_overhead.engine_step_ops.schema": frozenset({
            "INPUT_SCOPE",
        }),
        "frontier.profiling.other_overhead.kernel_gap.schema": frozenset({
            "CUDA_GRAPH",
            "CUDA_GRAPH_PIECEWISE",
            "EAGER",
        }),
    },
    "frontier/execution_time_predictor/dsv4_engine_step_ops.py": {
        "frontier.profiling.other_overhead.engine_step_ops.schema": frozenset({
            "LOGITS_PROCESSING_OFF",
            "LOGITS_PROCESSING_ON",
            "PREPARATION_COLUMNS",
            "SAMPLING_COLUMNS",
        }),
    },
    "frontier/execution_time_predictor/dsv4_operator_predictor.py": {
        "frontier.profiling.other_overhead.engine_step_ops.schema": frozenset({
            "ACTIVITY_COLUMNS",
            "INPUT_SCOPE",
            "KV_CACHE_BLOCKS_TABLE",
            "LOGITS_PROCESSING_OFF",
            "LOGITS_PROCESSING_ON",
            "NEW_ROW_ENTRIES",
            "PREPARATION_COLUMNS",
            "SAMPLING_COLUMNS",
            "SAMPLING_SCOPE",
            "WRITE_SCOPE",
            "ZERO_SCOPE",
        }),
    },
    "frontier/execution_time_predictor/dsv4_predictor.py": {
        "frontier.profiling.attention.dsv4_attn.replay_rows": frozenset({
            "DSV4_REPLAY_OP_NAME",
            "DSV4_REPLAY_ROW_SCHEMA_VERSION",
            "GAP_STATS_PREFIX",
        }),
        "frontier.profiling.attention.dsv4_attn.rows": frozenset({
            "routing_columns",
        }),
        "frontier.profiling.moe.moe_profile_identity": frozenset({
            "BALANCED_ROUTING_SHA256",
        }),
    },
    "frontier/execution_time_predictor/dsv4_runtime.py": {
        "frontier.profiling.other_overhead.engine_step_ops.schema": frozenset({
            "INPUT_SCOPE",
            "SAMPLING_SCOPE",
            "WRITE_SCOPE",
            "ZERO_SCOPE",
        }),
    },
    "frontier/execution_time_predictor/kernel_gap.py": {
        "frontier.profiling.other_overhead.kernel_gap.schema": frozenset({
            "DSV4_EXECUTION_MODES",
            "EXECUTION_MODE_COLUMN",
            "EXECUTION_MODES",
            "KERNEL_GAP_US_COLUMN",
            "TENSOR_PARALLEL_COLUMN",
        }),
    },
    "frontier/execution_time_predictor/measurement_input_paths.py": {
        "frontier.profiling.cpu_overhead.schema": frozenset({
            "CPU_OVERHEAD_FORWARD_LAUNCH_COLUMNS",
            "CPU_OVERHEAD_PIPELINE_STAGE_COLUMN",
        }),
        "frontier.profiling.cpu_overhead.validation": frozenset({
            "select_cpu_overhead_rows",
        }),
    },
    "frontier/execution_time_predictor/prediction_family_trainers.py": {
        "frontier.profiling.cpu_overhead.validation": frozenset({
            "cpu_overhead_feature_columns",
            "cpu_overhead_model_names",
        }),
    },
    "frontier/execution_time_predictor/profiling_dataframe_loaders.py": {
        "frontier.profiling.cpu_overhead.validation": frozenset({
            "apply_cpu_overhead_schema_v2_defaults",
            "select_cpu_overhead_rows",
            "validate_cpu_overhead_dataframe",
        }),
    },
    "frontier/execution_time_predictor/sklearn_execution_time_predictor.py": {
        "frontier.profiling.cpu_overhead.schema": frozenset({
            "CPU_OVERHEAD_ENGINE_IDLE_COLUMN",
            "CPU_OVERHEAD_PIPELINE_STAGE_COLUMN",
            "CPU_OVERHEAD_TERMS",
            "DEFAULT_NUM_DECODE_TOKENS_AMPLIFICATION_FACTOR",
            "DEFAULT_NUM_PREFILL_TOKENS",
        }),
        "frontier.profiling.cpu_overhead.validation": frozenset({
            "cpu_overhead_feature_columns",
            "cpu_overhead_model_names",
        }),
        "frontier.profiling.other_overhead.pp_stage_boundary.validation": frozenset({
            "validate_pp_producer_send_path_dataframe",
            "validate_pp_receiver_head_dataframe",
            "validate_pp_stage_boundary_dataframe",
        }),
    },
}

# Non-predictor allowlist: strictly limited to lazy memory_planner_profiled
# hooks and MTP structural config outside predictor schemas.
NON_PREDICTOR_RUNTIME_SYMBOL_ALLOWLIST: dict[str, dict[str, frozenset[str]]] = {
    "frontier/scheduler/replica_scheduler/base_replica_scheduler.py": {
        "frontier.profiling.non_kv_cache_overhead.runtime_estimator": frozenset({
            "estimate_non_kv_cache_profile",
        }),
        "frontier.profiling.non_kv_cache_overhead.nccl_buffer_estimator": frozenset({
            "NCCLBufferEstimationConfig",
        }),
    },
    "frontier/spec_decode/mtp_runtime.py": {
        "frontier.profiling.common.model_config": frozenset({
            "ModelConfig",
        }),
    },
}

RUNTIME_PROFILING_SYMBOL_ALLOWLIST: dict[str, dict[str, frozenset[str]]] = {
    **PREDICTOR_RUNTIME_SYMBOL_ALLOWLIST,
    **NON_PREDICTOR_RUNTIME_SYMBOL_ALLOWLIST,
}

# Backwards-compatible module-level view for predictor files.
RUNTIME_IMPORTS: dict[str, set[str]] = {
    Path(rel_path).name: set(modules)
    for rel_path, modules in PREDICTOR_RUNTIME_SYMBOL_ALLOWLIST.items()
}


def _iter_runtime_python_files(repo_root: Path) -> list[Path]:
    """Return every runtime Python file under ``frontier/`` excluding profiling and collective-sim."""
    files: list[Path] = []
    for path in sorted((repo_root / "frontier").rglob("*.py")):
        rel = path.relative_to(repo_root).as_posix()
        if rel.startswith("frontier/profiling/") or rel.startswith(
            "frontier/cc_backend/backends/collective-sim/"
        ):
            continue
        files.append(path)
    return files


def _resolve_import_from_module(path: Path, repo_root: Path, node: ast.ImportFrom) -> str | None:
    """Resolve absolute or relative ``ImportFrom.module`` into a dotted module name."""
    if node.level == 0:
        return node.module
    package_parts = list(path.relative_to(repo_root).parts[:-1])
    up = node.level - 1
    if up > len(package_parts):
        return None
    anchor = package_parts[: len(package_parts) - up]
    if node.module:
        return ".".join([*anchor, node.module])
    return ".".join(anchor)


def _extract_module_symbols(path: Path, repo_root: Path) -> dict[str, set[str]]:
    """Return ``{module_name: {imported_symbols}}`` from AST ``Import`` / ``ImportFrom`` nodes."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.setdefault(alias.name, set()).add("*")
        elif isinstance(node, ast.ImportFrom):
            resolved = _resolve_import_from_module(path, repo_root, node)
            if not resolved:
                continue
            for alias in node.names:
                if resolved == "frontier" and alias.name == "profiling":
                    imports.setdefault("frontier.profiling", set()).add("*")
                else:
                    imports.setdefault(resolved, set()).add(alias.name)
    return imports


def _is_profiling_module(module: str) -> bool:
    return module == "frontier.profiling" or module.startswith("frontier.profiling.")


def _extract_profiling_symbol_imports(path: Path, repo_root: Path) -> dict[str, frozenset[str]]:
    raw = _extract_module_symbols(path, repo_root)
    return {
        module: frozenset(symbols)
        for module, symbols in raw.items()
        if _is_profiling_module(module)
    }


def _find_runtime_profiling_violations(
    repo_root: Path,
    allowlist: Mapping[str, Mapping[str, frozenset[str]]] = RUNTIME_PROFILING_SYMBOL_ALLOWLIST,
) -> list[str]:
    """Audit all runtime modules under ``frontier/`` against the per-file/per-symbol allowlist."""
    violations: list[str] = []
    seen_files: set[str] = set()
    for path in _iter_runtime_python_files(repo_root):
        rel = path.relative_to(repo_root).as_posix()
        seen_files.add(rel)
        actual = _extract_profiling_symbol_imports(path, repo_root)
        forbidden_mains = sorted(set(actual) & FORBIDDEN_PROFILER_MAINS)
        if forbidden_mains:
            violations.append(f"{rel}: imports profiler entry point(s) {forbidden_mains}")
        expected = dict(allowlist.get(rel, {}))
        if actual != expected:
            violations.append(f"{rel}: actual={actual!r} != allowlist={expected!r}")
    for rel in sorted(set(allowlist) - seen_files):
        violations.append(f"{rel}: stale allowlist entry (file not found)")
    return violations


def _resolve_frontier_module_file(repo_root: Path, module_name: str) -> Path | None:
    if not module_name.startswith("frontier."):
        return None
    rel = Path(*module_name.split("."))
    py_path = repo_root / rel.with_suffix(".py")
    if py_path.is_file():
        return py_path
    init_path = repo_root / rel / "__init__.py"
    if init_path.is_file():
        return init_path
    return None


def _extract_top_level_module_symbols(path: Path, repo_root: Path) -> dict[str, set[str]]:
    """Return module-scope imports, skipping ``if TYPE_CHECKING:`` and def/class bodies."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: dict[str, set[str]] = {}

    def is_type_checking_guard(test: ast.expr) -> bool:
        return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
            isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
        )

    def walk_stmts(stmts: list[ast.stmt]) -> None:
        for node in stmts:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.setdefault(alias.name, set()).add("*")
            elif isinstance(node, ast.ImportFrom):
                resolved = _resolve_import_from_module(path, repo_root, node)
                if not resolved:
                    continue
                for alias in node.names:
                    if resolved == "frontier" and alias.name == "profiling":
                        imports.setdefault("frontier.profiling", set()).add("*")
                    else:
                        imports.setdefault(resolved, set()).add(alias.name)
            elif isinstance(node, ast.If):
                if is_type_checking_guard(node.test):
                    continue
                walk_stmts(node.body)
                walk_stmts(node.orelse)
            elif isinstance(node, (ast.Try, ast.With, ast.AsyncWith, ast.For, ast.While)):
                for attr in ("body", "orelse", "finalbody"):
                    if hasattr(node, attr):
                        walk_stmts(getattr(node, attr))
                for handler in getattr(node, "handlers", []):
                    walk_stmts(handler.body)

    walk_stmts(tree.body)
    return imports


def _find_transitive_measurement_contract_violations(repo_root: Path) -> list[str]:
    """Walk the import-time transitive AST closure of ``frontier/measurement_contracts/**``."""
    contracts_root = repo_root / "frontier/measurement_contracts"
    # Also verify lazy runtime targets invoked by contract helpers.
    extra_roots = [
        p
        for p in (repo_root / "frontier/attention/step5.py",)
        if p.is_file()
    ]
    queue = [*sorted(contracts_root.rglob("*.py")), *extra_roots]
    visited: set[Path] = set()
    violations: list[str] = []
    while queue:
        path = queue.pop(0)
        if path in visited:
            continue
        visited.add(path)
        in_contracts = path.is_relative_to(contracts_root)
        imports = (
            _extract_module_symbols(path, repo_root)
            if in_contracts
            else _extract_top_level_module_symbols(path, repo_root)
        )
        rel = path.relative_to(repo_root).as_posix()
        for module in sorted(imports):
            top = module.split(".")[0]
            if _is_profiling_module(module) or top in MEASUREMENT_CONTRACT_FORBIDDEN_PACKAGES:
                violations.append(f"{rel}: transitive forbidden import {module!r}")
                continue
            if module.startswith("frontier."):
                target = _resolve_frontier_module_file(repo_root, module)
                if target is not None and target not in visited:
                    queue.append(target)
                for sym in imports[module]:
                    if sym == "*":
                        continue
                    sub_target = _resolve_frontier_module_file(repo_root, f"{module}.{sym}")
                    if sub_target is not None and sub_target not in visited:
                        queue.append(sub_target)
    return violations


def test_all_runtime_modules_enforce_per_file_and_per_symbol_allowlist() -> None:
    violations = _find_runtime_profiling_violations(REPO_ROOT)
    assert not violations, "\n".join(violations)


def test_runtime_predictors_use_only_allowlisted_profiling_helpers() -> None:
    for path in sorted(PREDICTOR_ROOT.glob("*.py")):
        rel = path.relative_to(REPO_ROOT).as_posix()
        actual = _extract_profiling_symbol_imports(path, REPO_ROOT)
        expected = PREDICTOR_RUNTIME_SYMBOL_ALLOWLIST.get(rel, {})
        assert actual == expected, rel
        assert not set(actual) & FORBIDDEN_PROFILER_MAINS


def test_runtime_subpackages_without_exemptions_import_zero_profiling_modules() -> None:
    for subdir in (
        "frontier/config",
        "frontier/kv_cache_transfer",
        "frontier/measurement_contracts",
        "frontier/training",
    ):
        for path in sorted((REPO_ROOT / subdir).rglob("*.py")):
            rel = path.relative_to(REPO_ROOT).as_posix()
            actual = _extract_profiling_symbol_imports(path, REPO_ROOT)
            assert not actual, f"{rel}: {actual!r}"
    for path in sorted((REPO_ROOT / "frontier").glob("*.py")):
        rel = path.relative_to(REPO_ROOT).as_posix()
        actual = _extract_profiling_symbol_imports(path, REPO_ROOT)
        assert not actual, f"{rel}: {actual!r}"


def test_training_python_modules_do_not_import_profiling_implementation() -> None:
    training_root = REPO_ROOT / "frontier/training"
    for path in sorted(training_root.rglob("*.py")):
        profiling_imports = _extract_profiling_symbol_imports(path, REPO_ROOT)
        assert not profiling_imports, f"{path}: {sorted(profiling_imports)}"


def test_base_replica_scheduler_profiling_imports_are_lazy_under_runtime_overhead_guard() -> None:
    path = REPO_ROOT / "frontier/scheduler/replica_scheduler/base_replica_scheduler.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found_modules: set[str] = set()

    def visit(node: ast.AST, *, in_guard: bool) -> None:
        if isinstance(node, ast.ImportFrom) and node.module and _is_profiling_module(node.module):
            assert in_guard, (
                f"{path.name}:{node.lineno} imports {node.module} outside `if runtime_overhead_enabled:`"
            )
            found_modules.add(node.module)
        next_guard = in_guard or (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "runtime_overhead_enabled"
        )
        for child in ast.iter_child_nodes(node):
            visit(child, in_guard=next_guard)

    visit(tree, in_guard=False)
    assert found_modules == set(
        NON_PREDICTOR_RUNTIME_SYMBOL_ALLOWLIST[
            "frontier/scheduler/replica_scheduler/base_replica_scheduler.py"
        ]
    )


def test_measurement_contracts_have_zero_transitive_forbidden_imports() -> None:
    violations = _find_transitive_measurement_contract_violations(REPO_ROOT)
    assert not violations, "\n".join(violations)


def test_measurement_contracts_import_pure_cpu_with_blocked_packages_in_subprocess() -> None:
    script = _BLOCKED_IMPORT + """
import frontier.measurement_contracts as mc
from frontier.config.model_config import BaseModelConfig

assert mc.canonical_json({"b": 1, "a": 2}) == '{"a":2,"b":1}'
assert mc.EAGER_PREPARATION == "eager_preparation"
assert mc.ceil_div(5, 2) == 3
assert mc.bytes_per_row((4, 2), ("bfloat16", "float32")) == 16
frame = mc.MoESourceFrame(0, (2,), (0,), 2, "standalone_legacy")
inp = mc.MoERoutingProfileInput("id0", (frame,), 2)
cell = mc.routing_profile_cell({"routing_input": inp.to_json(), "moe_frame_scope": "source_local", "source_lane_id": 0})
assert cell.routing_input == inp
model = BaseModelConfig.create_from_name("stepfun-ai/Step-5-Preview")
assert len(mc.resolve_routed_layer_groups(model)) == 2
assert len(mc.operator_contracts(model, 0, 8)) == len(mc.OPERATOR_NAMES)
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            ",".join(MEASUREMENT_CONTRACT_FORBIDDEN_PACKAGES),
            *MEASUREMENT_CONTRACTS_PACKAGES,
        ],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr


def test_profiling_shims_preserve_identity_with_measurement_contracts() -> None:
    from frontier import measurement_contracts as mc
    from frontier.profiling.attention.step5_attn import rows as step5_rows
    from frontier.profiling.collectives import vllm_forward_collectives as collectives
    from frontier.profiling.common import runtime_identity
    from frontier.profiling.moe import inputs as moe_inputs
    from frontier.profiling.moe import moe_rank_plan
    from frontier.profiling.moe import routed_layer_groups
    from frontier.profiling.other_overhead.kernel_gap import schema as kernel_gap_schema

    assert routed_layer_groups.RoutedLayerGroup is mc.RoutedLayerGroup
    assert routed_layer_groups.RoutedLayerRouter is mc.RoutedLayerRouter
    assert routed_layer_groups.resolve_routed_layer_groups is mc.resolve_routed_layer_groups
    assert moe_inputs.MoESourceFrame is mc.MoESourceFrame
    assert moe_inputs.MoERoutingProfileInput is mc.MoERoutingProfileInput
    assert moe_inputs.MoERoutingProfileCell is mc.MoERoutingProfileCell
    assert moe_inputs.routing_profile_cell is mc.routing_profile_cell
    assert moe_rank_plan.CLASS_COLUMNS is mc.CLASS_COLUMNS
    assert collectives.DTYPE_BYTES is mc.DTYPE_BYTES
    assert collectives.TOPK_WEIGHTS_DTYPE is mc.TOPK_WEIGHTS_DTYPE
    assert collectives.ceil_div is mc.ceil_div
    assert collectives.bytes_per_row is mc.bytes_per_row
    assert collectives.step5_dispatch_row is mc.step5_dispatch_row
    assert step5_rows.OPERATOR_NAMES is mc.OPERATOR_NAMES
    assert step5_rows.operator_contracts is mc.operator_contracts
    assert runtime_identity.canonical_json is mc.canonical_json
    assert kernel_gap_schema.EAGER_PREPARATION is mc.EAGER_PREPARATION


@pytest.mark.parametrize(
    ("planted_relpath", "planted_source"),
    (
        (
            "frontier/kv_cache_transfer/planted_violation.py",
            "from frontier.profiling.moe.main import main\n",
        ),
        (
            "frontier/measurement_contracts/planted_violation.py",
            "from frontier.profiling.common.runtime_identity import canonical_json\n",
        ),
    ),
)
def test_planted_profiling_imports_under_runtime_or_contracts_fail_boundary_check(
    tmp_path: Path, planted_relpath: str, planted_source: str
) -> None:
    synthetic_root = tmp_path / "repo"
    for path in _iter_runtime_python_files(REPO_ROOT):
        dest = synthetic_root / path.relative_to(REPO_ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    planted = synthetic_root / planted_relpath
    planted.parent.mkdir(parents=True, exist_ok=True)
    planted.write_text(planted_source, encoding="utf-8")

    violations = _find_runtime_profiling_violations(synthetic_root)
    assert any(planted_relpath in item for item in violations), violations
    if planted_relpath.startswith("frontier/measurement_contracts/"):
        transitive = _find_transitive_measurement_contract_violations(synthetic_root)
        assert any(planted_relpath in item for item in transitive), transitive


def test_planted_torch_import_and_symbol_drift_and_stale_allowlist_fail(tmp_path: Path) -> None:
    synthetic_root = tmp_path / "repo"
    for path in _iter_runtime_python_files(REPO_ROOT):
        dest = synthetic_root / path.relative_to(REPO_ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")

    # 1. Forbidden torch import in measurement_contracts fails transitive check.
    planted_torch = synthetic_root / "frontier/measurement_contracts/planted_torch.py"
    planted_torch.write_text("import torch\n", encoding="utf-8")
    transitive = _find_transitive_measurement_contract_violations(synthetic_root)
    assert any("planted_torch.py" in item and "torch" in item for item in transitive), transitive

    # 2. Extra symbol imported from an allowlisted profiling module fails per-symbol check.
    kernel_gap_path = synthetic_root / "frontier/execution_time_predictor/kernel_gap.py"
    kernel_gap_path.write_text(
        kernel_gap_path.read_text(encoding="utf-8").replace(
            "TENSOR_PARALLEL_COLUMN,", "TENSOR_PARALLEL_COLUMN,\n    EAGER_PREPARATION,"
        ),
        encoding="utf-8",
    )
    symbol_violations = _find_runtime_profiling_violations(synthetic_root)
    assert any("kernel_gap.py" in item for item in symbol_violations), symbol_violations

    # 3. Stale allowlist entry fails check.
    stale_allowlist = {
        **RUNTIME_PROFILING_SYMBOL_ALLOWLIST,
        "frontier/nonexistent_runtime_module.py": {
            "frontier.profiling.common.runtime_identity": frozenset({"canonical_json"}),
        },
    }
    stale_violations = _find_runtime_profiling_violations(synthetic_root, allowlist=stale_allowlist)
    assert any("nonexistent_runtime_module.py" in item for item in stale_violations), stale_violations


def test_moe_load_imbalance_features_have_a_runtime_owned_definition() -> None:
    from frontier.moe_load_imbalance import MoELoadImbalanceInput
    from frontier.profiling.moe.moe_input import (
        MoELoadImbalanceInput as ProfilingMoELoadImbalanceInput,
    )

    assert ProfilingMoELoadImbalanceInput is MoELoadImbalanceInput


def test_profiler_entry_points_import_without_simulator_only_packages() -> None:
    profiling_root = REPO_ROOT / "frontier/profiling"
    entries = sorted(
        ".".join(path.relative_to(REPO_ROOT).with_suffix("").parts)
        for pattern in ("**/main.py", "**/*_main.py")
        for path in profiling_root.glob(pattern)
    )
    result = subprocess.run(
        [sys.executable, "-c", _BLOCKED_IMPORT, ",".join(SIMULATOR_ONLY_PACKAGES),
         *entries, *WORKER_ENTRY_MODULES],
        cwd=REPO_ROOT, env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stderr


def test_keyed_cpu_tables_validate_without_simulator_only_packages() -> None:
    script = _BLOCKED_IMPORT + """
from pathlib import Path
import pandas as pd
from frontier.profiling.cpu_overhead.validation import validate_cpu_overhead_dataframe
path = Path("data/profiling/vllm/v0.10.2/cpu_overhead/h200_dgx/llama2_7b_dense_example/cpu_overheads.csv")
rows = validate_cpu_overhead_dataframe(pd.read_csv(path))
assert set(rows["sys_arch"]) == {"co-location", "pd-disaggregation"}
"""
    result = subprocess.run(
        [sys.executable, "-c", script, ",".join(SIMULATOR_ONLY_PACKAGES)],
        cwd=REPO_ROOT, env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stderr


_RAW_READ_WRITE_ONLY_MODES = frozenset({
    "w", "wb", "wt", "a", "ab", "at", "x", "xb", "xt",
})
_RAW_READ_ATTR_METHODS = frozenset({
    "open",
    "read_csv",
    "read_json",
    "read_parquet",
    "read_feather",
    "read_excel",
    "read_table",
    "read_text",
    "read_bytes",
    "loadtxt",
    "genfromtxt",
    "fromfile",
})
_OPEN_WITH_PATH_ARG1_MODULES = frozenset({"io", "codecs", "gzip", "bz2", "lzma"})

# Audited warm-cache pickle / manifest readers under runtime frontier/.
WARM_CACHE_RAW_READ_ALLOWLIST: dict[str, dict[str, frozenset[str]]] = {
    "frontier/cc_backend/backends/vidur_cc_backend.py": {
        "VidurCCBackend._load_model_from_cache": frozenset({"open"}),
        "VidurCCBackend._load_prediction_cache": frozenset({"open"}),
    },
    "frontier/execution_time_predictor/gdn_predictor.py": {
        "GDNPredictor.from_directory": frozenset({".open"}),
    },
    "frontier/execution_time_predictor/prediction_model_registry.py": {
        "PredictionModelRegistry._load_model_from_cache": frozenset({"open"}),
    },
    "frontier/execution_time_predictor/sklearn_execution_time_predictor.py": {
        "SklearnExecutionTimePredictor._load_model_from_cache": frozenset({"open"}),
        "SklearnExecutionTimePredictor._load_model_predication_cache": frozenset({"open"}),
    },
    "frontier/training/base_trainer.py": {
        "BaseTrainer._load_model_from_cache": frozenset({"open"}),
    },
}

# Audited non-profiling readers (HF model configs, workload traces, trace calibration,
# expected session fixtures, and standalone CLI precision diagnostics).
NON_PROFILING_RAW_READ_ALLOWLIST: dict[str, dict[str, frozenset[str]]] = {
    "frontier/config/model_config.py": {
        "BaseModelConfig._create_from_hf_json": frozenset({"open"}),
    },
    "frontier/config/speculative_decoding_config.py": {
        "SpeculativeDecodingConfig._load_trace_calibration_payload": frozenset({"open"}),
        "SpeculativeDecodingConfig._load_acceptance_trace_payload": frozenset({"open"}),
    },
    "frontier/execution_time_predictor/dsa_full_dummy_input.py": {
        "load_full_dummy_rows": frozenset({".read_bytes"}),
    },
    "frontier/request_generator/trace_replay_request_generator.py": {
        "TraceReplayRequestGenerator.__init__": frozenset({".read_csv"}),
        "_validate_canonical_trace_arrivals": frozenset({".read_text"}),
    },
    "frontier/request_generator/trace_request_interval_generator.py": {
        "TraceRequestIntervalGenerator.__init__": frozenset({".read_csv"}),
    },
    "frontier/request_generator/trace_request_length_generator.py": {
        "TraceRequestLengthGenerator.__init__": frozenset({".read_csv"}),
    },
    "frontier/scheduler/utils/prefix_cache.py": {
        "validate_prefix_cache_config": frozenset({".open"}),
    },
    "frontier/simulator.py": {
        "Simulator._load_checkpoint_expected_session_ids": frozenset({"open"}),
    },
    "frontier/spec_decode/mtp_runtime.py": {
        "_load_structural_model_config_from_json": frozenset({"open"}),
    },
    "frontier/utils/check_profiling_precision.py": {
        "scan_profiling_files": frozenset({"open"}),
    },
}

RAW_READ_ALLOWLIST: dict[str, dict[str, frozenset[str]]] = {
    **WARM_CACHE_RAW_READ_ALLOWLIST,
    **NON_PROFILING_RAW_READ_ALLOWLIST,
}


def _iter_admission_enforced_runtime_files(repo_root: Path) -> list[Path]:
    files: list[Path] = []
    for path in _iter_runtime_python_files(repo_root):
        rel = path.relative_to(repo_root).as_posix()
        if rel.startswith("frontier/provenance/") or rel == "frontier/utils/admitted_io.py":
            continue
        files.append(path)
    return files


def _static_open_mode(call: ast.Call, pos_idx: int) -> str | None:
    for kw in call.keywords:
        if (
            kw.arg == "mode"
            and isinstance(kw.value, ast.Constant)
            and isinstance(kw.value.value, str)
        ):
            return kw.value.value
    if (
        len(call.args) > pos_idx
        and isinstance(call.args[pos_idx], ast.Constant)
        and isinstance(call.args[pos_idx].value, str)
    ):
        return call.args[pos_idx].value
    return None


def _extract_raw_file_reads(path: Path) -> dict[str, set[str]]:
    """Return ``{qualified_scope: {read_call_kinds}}`` for non-write file reads in ``path``."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    reads: dict[str, set[str]] = {}

    def walk(node: ast.AST, scope: str) -> None:
        next_scope = scope
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            next_scope = f"{scope}.{node.name}" if scope else node.name
        if isinstance(node, ast.Call):
            fn = node.func
            hit: str | None = None
            if isinstance(fn, ast.Name) and fn.id == "open":
                if _static_open_mode(node, 1) not in _RAW_READ_WRITE_ONLY_MODES:
                    hit = "open"
            elif isinstance(fn, ast.Attribute) and fn.attr == "open":
                pos = (
                    1
                    if (isinstance(fn.value, ast.Name) and fn.value.id in _OPEN_WITH_PATH_ARG1_MODULES)
                    else 0
                )
                if _static_open_mode(node, pos) not in _RAW_READ_WRITE_ONLY_MODES:
                    hit = ".open"
            elif isinstance(fn, ast.Attribute) and fn.attr in (_RAW_READ_ATTR_METHODS - {"open"}):
                hit = f".{fn.attr}"
            elif (
                isinstance(fn, ast.Attribute)
                and fn.attr == "load"
                and isinstance(fn.value, ast.Name)
                and fn.value.id in {"np", "numpy", "torch"}
            ):
                hit = f"{fn.value.id}.load"
            if hit is not None:
                reads.setdefault(next_scope or "<module>", set()).add(hit)
        for child in ast.iter_child_nodes(node):
            walk(child, next_scope)

    walk(tree, "")
    return reads


def _find_raw_file_read_violations(
    repo_root: Path,
    allowlist: Mapping[str, Mapping[str, frozenset[str]]] = RAW_READ_ALLOWLIST,
) -> list[str]:
    violations: list[str] = []
    seen_files: set[str] = set()
    for path in _iter_admission_enforced_runtime_files(repo_root):
        rel = path.relative_to(repo_root).as_posix()
        seen_files.add(rel)
        actual = {
            scope: frozenset(kinds)
            for scope, kinds in _extract_raw_file_reads(path).items()
        }
        expected = dict(allowlist.get(rel, {}))
        if actual != expected:
            violations.append(f"{rel}: raw_reads={actual!r} != allowlist={expected!r}")
    for rel in sorted(set(allowlist) - seen_files):
        violations.append(f"{rel}: stale raw-read allowlist entry (file not found)")
    return violations


def _find_provenance_non_stdlib_imports(repo_root: Path) -> list[str]:
    violations: list[str] = []
    provenance_root = repo_root / "frontier/provenance"
    stdlib = sys.stdlib_module_names | {"__future__"}
    for path in sorted(provenance_root.rglob("*.py")):
        rel = path.relative_to(repo_root).as_posix()
        imports = _extract_module_symbols(path, repo_root)
        for module in sorted(imports):
            if module == "frontier.provenance" or module.startswith("frontier.provenance."):
                continue
            top = module.split(".")[0]
            if top not in stdlib:
                violations.append(f"{rel}: forbidden non-stdlib import {module!r}")
    return violations


def _find_admission_bypass_switch_violations(admission_path: Path) -> list[str]:
    source = admission_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(admission_path))
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in {"environ", "getenv"}:
            violations.append(f"line {node.lineno}: forbidden attribute .{node.attr}")
        if isinstance(node, ast.Name) and node.id in {"environ", "getenv"}:
            violations.append(f"line {node.lineno}: forbidden name {node.id}")
        if isinstance(node, ast.Global):
            violations.append(f"line {node.lineno}: forbidden global statement {node.names!r}")
    forbidden_switch_tokens = (
        "BYPASS",
        "DISABLE_ADMISSION",
        "SKIP_ADMISSION",
        "ALLOW_UNVERIFIED",
        "UNSAFE_OVERRIDE",
    )
    for stmt in tree.body:
        targets: list[str] = []
        if isinstance(stmt, ast.Assign):
            targets = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            targets = [stmt.target.id]
        for name in targets:
            upper = name.upper()
            if any(tok in upper for tok in forbidden_switch_tokens):
                violations.append(f"line {stmt.lineno}: forbidden module switch {name!r}")
    return violations


def _find_unverified_policy_flag_violations(repo_root: Path) -> list[str]:
    violations: list[str] = []
    for path in _iter_admission_enforced_runtime_files(repo_root):
        rel = path.relative_to(repo_root).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            for kw in node.keywords:
                if kw.arg in {"allow_development_only", "allow_extrapolated"}:
                    if isinstance(kw.value, ast.Constant) and kw.value.value is False:
                        continue
                    violations.append(
                        f"{rel}:{node.lineno}: passes {kw.arg}={ast.dump(kw.value)}"
                    )
    return violations


def test_allowlisted_raw_read_files_exist_and_cli_diagnostic_is_isolated() -> None:
    for rel in RAW_READ_ALLOWLIST:
        assert (REPO_ROOT / rel).is_file(), f"Missing allowlisted file: {rel}"
    for path in _iter_runtime_python_files(REPO_ROOT):
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel == "frontier/utils/check_profiling_precision.py":
            continue
        imports = _extract_module_symbols(path, REPO_ROOT)
        assert "frontier.utils.check_profiling_precision" not in imports, rel
        assert not (
            "frontier.utils" in imports
            and "check_profiling_precision" in imports["frontier.utils"]
        ), rel


def test_runtime_raw_file_reads_strictly_limited_to_allowlist() -> None:
    violations = _find_raw_file_read_violations(REPO_ROOT)
    assert not violations, "\n".join(violations)


@pytest.mark.parametrize(
    ("target_relpath", "injected_call"),
    (
        (
            "frontier/execution_time_predictor/sklearn_execution_time_predictor.py",
            "\ndef _planted_raw_read(p):\n    return open(p, 'r').read()\n",
        ),
        (
            "frontier/execution_time_predictor/kernel_gap.py",
            "\ndef _planted_csv(p):\n    import pandas as pd\n    return pd.read_csv(p)\n",
        ),
        (
            "frontier/cc_backend/backends/measured_cc_backend.py",
            "\ndef _planted_read_text(p):\n    from pathlib import Path\n    return Path(p).read_text()\n",
        ),
    ),
)
def test_planted_raw_file_reads_fail_runtime_boundary_check(
    tmp_path: Path, target_relpath: str, injected_call: str
) -> None:
    synthetic_root = tmp_path / "repo"
    for path in _iter_runtime_python_files(REPO_ROOT):
        dest = synthetic_root / path.relative_to(REPO_ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    target = synthetic_root / target_relpath
    target.write_text(target.read_text(encoding="utf-8") + injected_call, encoding="utf-8")

    violations = _find_raw_file_read_violations(synthetic_root)
    assert any(target_relpath in item for item in violations), violations


def test_provenance_package_is_pure_stdlib_and_planted_non_stdlib_fails(tmp_path: Path) -> None:
    assert not _find_provenance_non_stdlib_imports(REPO_ROOT)

    synthetic_root = tmp_path / "repo"
    for path in sorted((REPO_ROOT / "frontier/provenance").rglob("*.py")):
        dest = synthetic_root / path.relative_to(REPO_ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    admission = synthetic_root / "frontier/provenance/admission.py"
    admission.write_text("import pandas as pd\n" + admission.read_text(encoding="utf-8"), encoding="utf-8")
    violations = _find_provenance_non_stdlib_imports(synthetic_root)
    assert any("frontier/provenance/admission.py" in item and "pandas" in item for item in violations), violations


def test_admission_module_has_zero_env_or_mutable_bypass_switches(tmp_path: Path) -> None:
    admission_path = REPO_ROOT / "frontier/provenance/admission.py"
    assert not _find_admission_bypass_switch_violations(admission_path)

    planted = tmp_path / "admission_planted.py"
    planted.write_text(
        admission_path.read_text(encoding="utf-8") + "\n_BYPASS_FLAG = os.getenv('ALLOW_ALL')\n",
        encoding="utf-8",
    )
    violations = _find_admission_bypass_switch_violations(planted)
    joined = "\n".join(violations)
    assert "getenv" in joined and "_BYPASS_FLAG" in joined, violations


def test_runtime_modules_never_pass_allow_development_or_extrapolated_flags(tmp_path: Path) -> None:
    violations = _find_unverified_policy_flag_violations(REPO_ROOT)
    assert not violations, "\n".join(violations)

    synthetic_root = tmp_path / "repo"
    for path in _iter_runtime_python_files(REPO_ROOT):
        dest = synthetic_root / path.relative_to(REPO_ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    planted = synthetic_root / "frontier/execution_time_predictor/planted_policy.py"
    planted.write_text(
        "from frontier.provenance import AdmissionPolicy\n"
        "P1 = AdmissionPolicy(allow_development_only=True)\n"
        "P2 = AdmissionPolicy(allow_extrapolated=True)\n",
        encoding="utf-8",
    )
    planted_violations = _find_unverified_policy_flag_violations(synthetic_root)
    assert any("allow_development_only" in v for v in planted_violations), planted_violations
    assert any("allow_extrapolated" in v for v in planted_violations), planted_violations
