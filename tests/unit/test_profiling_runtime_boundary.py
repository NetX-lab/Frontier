"""Tests for the staged profiling/runtime import boundary."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
PREDICTOR_ROOT = REPO_ROOT / "frontier/execution_time_predictor"
# Simulator dependencies that the vLLM serving image the profilers run in lacks.
SIMULATOR_ONLY_PACKAGES = ("fasteners", "sklearn")
# Modules a GPU worker imports directly, besides each profiling package's main.
WORKER_ENTRY_MODULES = (
    "frontier.profiling.attention.dsv4_attn.graph_replay_runner",
    "frontier.profiling.collectives.vllm_collective_benchmark",
)
_BLOCKED_IMPORT = """
import importlib, sys
blocked = set(sys.argv[1].split(","))
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in blocked:
            raise ModuleNotFoundError(f"No module named {name!r}")
sys.meta_path.insert(0, Block())
for module in sys.argv[2:]:
    importlib.import_module(module)
"""
# Profiling helpers each predictor module may import; any module not listed
# imports none.
RUNTIME_IMPORTS = {
    "dsv4_engine_step_ops.py": {"frontier.profiling.other_overhead.engine_step_ops.schema"},
    "dsv4_operator_predictor.py": {"frontier.profiling.other_overhead.engine_step_ops.schema"},
    "dsv4_runtime.py": {"frontier.profiling.other_overhead.engine_step_ops.schema"},

    # Attention composition retains the shared segment-class names for other scopes.
    "dsv4_composition.py": {"frontier.profiling.other_overhead.engine_step_ops.schema", "frontier.profiling.other_overhead.kernel_gap.schema"},
    # Replay admission reads the aggregate schema and balanced routing identity.
    "dsv4_predictor.py": {
        "frontier.profiling.attention.dsv4_attn.replay_rows",
        "frontier.profiling.attention.dsv4_attn.rows",
        "frontier.profiling.moe.moe_profile_identity",
    },
    # V4 non-attention receipts retain only the CPU provenance format.
    "deepseek_v4.py": {"frontier.profiling.other_overhead.engine_step_ops.schema", "frontier.profiling.common.runtime_identity"},
    "sklearn_execution_time_predictor.py": {
        "frontier.profiling.cpu_overhead.schema",
        "frontier.profiling.cpu_overhead.validation",
        "frontier.profiling.other_overhead.pp_stage_boundary.validation",
    },
    "profiling_dataframe_loaders.py": {
        "frontier.profiling.cpu_overhead.validation",
    },
    "prediction_family_trainers.py": {
        "frontier.profiling.cpu_overhead.validation",
    },
    "measurement_input_paths.py": {
        "frontier.profiling.cpu_overhead.schema",
        "frontier.profiling.cpu_overhead.validation",
    },
    "kernel_gap.py": {
        "frontier.profiling.other_overhead.kernel_gap.schema",
    },
}


def _absolute_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            imports.add(node.module)
    return imports


def test_runtime_predictors_use_only_allowlisted_profiling_helpers() -> None:
    for path in sorted(PREDICTOR_ROOT.glob("*.py")):
        profiling_imports = {
            module
            for module in _absolute_imports(path)
            if module.startswith("frontier.profiling")
        }
        assert profiling_imports == RUNTIME_IMPORTS.get(path.name, set()), path.name
        assert not profiling_imports & {
            "frontier.profiling.attention.main",
            "frontier.profiling.collectives.main",
            "frontier.profiling.cpu_overhead.benchmark_runner",
            "frontier.profiling.other_overhead.kernel_gap.main",
            "frontier.profiling.linear_op.main",
            "frontier.profiling.moe.main",
        }


def test_training_python_modules_do_not_import_profiling_implementation() -> None:
    training_root = REPO_ROOT / "frontier/training"
    for path in training_root.rglob("*.py"):
        profiling_imports = {
            module
            for module in _absolute_imports(path)
            if module.startswith("frontier.profiling")
        }
        assert not profiling_imports, f"{path}: {sorted(profiling_imports)}"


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
