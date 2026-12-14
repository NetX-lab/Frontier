#!/usr/bin/env python3
"""Run the T16 exact-image CPU-only source and dependency preflight."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any


TASK_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_DIR.parents[3]
T01_DIR = TASK_DIR.parent
PREPARED_ROOT = REPO_ROOT / "cache" / "v028_h800_t01" / "models"
UPSTREAM_MANIFEST = T01_DIR / "upstream" / "files_manifest.json"
SOURCE_PATHS = (
    TASK_DIR / "preflight.py",
    TASK_DIR / "plan.py",
    TASK_DIR / "worker.py",
    TASK_DIR / "sitecustomize.py",
    TASK_DIR / "routing.py",
    TASK_DIR / "run_state.py",
    TASK_DIR / "trace.py",
    TASK_DIR / "experiment.json",
    T01_DIR / "prepared_inputs.py",
    T01_DIR / "worker.py",
    T01_DIR / "submit_t01.py",
    T01_DIR / "parse_engine_log.py",
    T01_DIR / "vllm_worker_probe.py",
    UPSTREAM_MANIFEST,
    REPO_ROOT / "tests" / "fixtures" / "v028_gpu_devices.py",
)
IMPORTS = (
    "vllm",
    "vllm.config",
    "vllm.model_executor.layers.fused_moe.config",
    "vllm.model_executor.layers.fused_moe.runner.moe_runner",
    "vllm.model_executor.layers.fused_moe.router.fused_moe_router",
)


def _load_module(name: str, path: Path):
    original_path = list(sys.path)
    try:
        if str(path.parent) not in sys.path:
            sys.path.insert(0, str(path.parent))
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load preflight helper: {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path[:] = original_path


def _assert_source_paths(repo_root: Path) -> dict[str, str]:
    resolved_root = repo_root.resolve()
    paths: dict[str, str] = {}
    for path in SOURCE_PATHS:
        resolved = path.resolve()
        if not resolved.is_relative_to(resolved_root):
            raise RuntimeError(f"Preflight source path escapes mounted worktree: {resolved}")
        if not resolved.is_file():
            raise RuntimeError(f"Preflight source path is missing: {resolved}")
        paths[str(path.relative_to(resolved_root))] = str(resolved)
    return paths


def _assert_cuda_uninitialized(torch_module: Any, phase: str) -> bool:
    initialized = bool(torch_module.cuda.is_initialized())
    if initialized:
        raise RuntimeError(f"CUDA was initialized during CPU-only preflight ({phase})")
    return initialized


def _expected_vllm_version() -> str:
    config = json.loads((TASK_DIR / "experiment.json").read_text(encoding="utf-8"))
    runtime = config.get("runtime")
    if not isinstance(runtime, dict) or not isinstance(runtime.get("vllm_version"), str):
        raise RuntimeError("T16 experiment config lacks runtime.vllm_version")
    return runtime["vllm_version"]


def _verify_image_imports() -> dict[str, Any]:
    torch_module = importlib.import_module("torch")
    before = _assert_cuda_uninitialized(torch_module, "before vLLM imports")
    expected_vllm = _expected_vllm_version()
    vllm_version = importlib.metadata.version("vllm")
    if not vllm_version.startswith(expected_vllm):
        raise RuntimeError(f"expected vLLM {expected_vllm}, observed {vllm_version!r}")
    vllm_executable = shutil.which("vllm")
    if vllm_executable is None:
        raise RuntimeError("vLLM executable is missing from PATH")
    versions = {
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "torch": importlib.metadata.version("torch"),
        "vllm": vllm_version,
    }
    imported = []
    for module_name in IMPORTS:
        importlib.import_module(module_name)
        imported.append(module_name)
    router = sys.modules["vllm.model_executor.layers.fused_moe.router.fused_moe_router"]
    runner = sys.modules["vllm.model_executor.layers.fused_moe.runner.moe_runner"]
    router_class = getattr(router, "FusedMoERouter", None)
    runner_class = getattr(runner, "MoERunner", None)
    if not callable(getattr(router_class, "select_experts", None)):
        raise RuntimeError("vLLM FusedMoERouter.select_experts is unavailable")
    if not callable(getattr(runner_class, "forward", None)):
        raise RuntimeError("vLLM MoERunner.forward is unavailable")
    after = _assert_cuda_uninitialized(torch_module, "after vLLM imports")
    return {
        "versions": versions,
        "vllm_executable": vllm_executable,
        "imports": imported,
        "cuda_initialized": {"before": before, "after": after},
    }


def _validate_prepared_containment(
    prepared: dict[str, dict[str, Any]],
    repo_root: Path,
) -> None:
    resolved_repo_root = repo_root.resolve()
    expected_root = repo_root / "cache" / "v028_h800_t01" / "models"
    resolved_expected_root = expected_root.resolve()
    try:
        resolved_expected_root.relative_to(resolved_repo_root)
    except ValueError as error:
        raise RuntimeError(
            "Prepared model cache resolves outside the mounted worktree: "
            f"expected under {resolved_repo_root}, observed {resolved_expected_root}"
        ) from error
    for stem, record in prepared.items():
        model_root = resolved_expected_root / stem
        resolved_directory = Path(record["directory"]).resolve()
        try:
            resolved_directory.relative_to(model_root)
        except ValueError as error:
            raise RuntimeError(
                "Prepared model directory resolves outside its expected root: "
                f"expected under {model_root}, observed {resolved_directory}"
            ) from error
        expected_files = set(record["expected"].get("files", {})) | {"PREPARED_MANIFEST.json"}
        for filename in expected_files:
            candidate = Path(record["directory"]) / filename
            resolved_candidate = candidate.resolve()
            try:
                resolved_candidate.relative_to(resolved_directory)
            except ValueError as error:
                raise RuntimeError(
                    "Prepared model file resolves outside its expected model directory: "
                    f"expected under {resolved_directory}, observed {resolved_candidate}"
                ) from error


def _prepared_record(prepared: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        stem: {
            "directory": str(record["directory"].resolve()),
            "files": [
                {"name": name, "sha256": digest}
                for name, digest in record["expected"]["files"].items()
            ],
        }
        for stem, record in prepared.items()
    }


def run_preflight(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    if repo_root != REPO_ROOT.resolve():
        raise RuntimeError(f"Preflight must run from the mounted T16 worktree: {repo_root}")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU-only preflight requires CUDA_VISIBLE_DEVICES to be empty")
    if os.environ.get("NVIDIA_VISIBLE_DEVICES") != "void":
        raise RuntimeError("CPU-only preflight requires NVIDIA_VISIBLE_DEVICES=void")
    if os.environ.get("PYTHONSAFEPATH") != "1":
        raise RuntimeError("CPU-only preflight requires PYTHONSAFEPATH=1")

    source_paths = _assert_source_paths(repo_root)
    prepared_inputs = _load_module("t16_preflight_prepared_inputs", T01_DIR / "prepared_inputs.py")
    prepared = prepared_inputs.verify_prepared_models(
        PREPARED_ROOT,
        UPSTREAM_MANIFEST,
        repo_root,
    )
    _validate_prepared_containment(prepared, repo_root)
    image = _verify_image_imports()
    return {
        "status": "succeeded",
        "mode": "preflight",
        "repo_root": str(repo_root),
        "source_paths": source_paths,
        "prepared_inputs": _prepared_record(prepared),
        "image": image,
        "cuda": {"initialized": False, "server_started": False},
        "durable_cloud_artifacts_written": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="run the CPU-only checks")
    args = parser.parse_args(argv)
    if not args.run:
        parser.error("--run is required inside the exact image")
    print(json.dumps(run_preflight(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
