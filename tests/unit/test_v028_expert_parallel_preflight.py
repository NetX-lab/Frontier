from __future__ import annotations

import builtins
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]
PLAN_PATH = ROOT / "tests/integration/v028_h800/expert_parallel/plan.py"
PREFLIGHT_PATH = ROOT / "tests/integration/v028_h800/expert_parallel/preflight.py"
PINNED_IMAGE = (
    "hub.i.basemind.com/vllm-openai/vllm-openai@sha256:"
    "2286e8533ca8b6bc777594bae30524f1426ba46ca21797524e06df6a94b06635"
)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_plan():
    return load_module(PLAN_PATH, "v028_expert_plan_preflight_test")


def load_preflight():
    return load_module(PREFLIGHT_PATH, "v028_expert_preflight_test")


def _plan_fixture(monkeypatch, tmp_path):
    module = load_plan()
    repo_root = tmp_path / "repo"
    prepared_root = repo_root / "cache" / "v028_h800_t01" / "models"
    model_path = prepared_root / "qwen3-a3b-30b-moe"
    model_path.mkdir(parents=True)
    (model_path / "config.json").write_text("valid", encoding="utf-8")
    manifest_path = tmp_path / "upstream" / "files_manifest.json"
    manifest_path.parent.mkdir()
    manifest_path.write_text("{}", encoding="utf-8")

    class Worker:
        PREPARED_ROOT = prepared_root
        UPSTREAM_MANIFEST = manifest_path

        @staticmethod
        def verify_prepared_models(root, manifest, repo):
            assert root == prepared_root
            assert manifest == manifest_path
            assert repo == repo_root
            return {
                "qwen3-a3b-30b-moe": {
                    "directory": model_path,
                    "expected": {"files": {"config.json": "fixture"}},
                    "verified_files": ["config.json"],
                }
            }

        @staticmethod
        def prepared_input_record(prepared):
            return {stem: {"directory": str(row["directory"])} for stem, row in prepared.items()}

    class Submitter:
        PINNED_IMAGE = PINNED_IMAGE

        @staticmethod
        def resource_arguments(*, device):
            selected = module.get_gpu_device(device)
            return {
                "cpu": 16,
                "gpu": 8,
                "mem_gb": 128,
                "replica": 1,
                "image": PINNED_IMAGE,
                "positive_tags": [selected["platform_tag"]],
                "extra_requirements": [],
                "mounts": [
                    "juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp"
                ],
                "envs": {module.DEVICE_ENV: device},
                "command": "{COMMAND}",
                "preemptible": False,
                "task_specs": {"default": {"is_critical": True}},
            }

    monkeypatch.setattr(module, "ROOT", repo_root)
    monkeypatch.setattr(module, "existing_worker", lambda: Worker)
    monkeypatch.setattr(module, "existing_submitter", lambda: Submitter)
    return module, repo_root, prepared_root, model_path


def test_preflight_plan_is_zero_gpu_exact_image_and_current_mount(monkeypatch, tmp_path):
    module, repo_root, prepared_root, _model_path = _plan_fixture(monkeypatch, tmp_path)

    plan = module.build_preflight_plan("h800")
    resources = plan["submission"]["resource_constructor_arguments"]
    spawn = plan["submission"]["spawn_tasks_arguments"]

    assert plan["mode"] == "preflight"
    assert resources["gpu"] == 0
    assert resources["cpu"] == 4
    assert resources["mem_gb"] == 16
    assert resources["replica"] == 1
    assert resources["image"] == PINNED_IMAGE
    assert resources["mounts"] == []
    assert resources["positive_tags"] == []
    assert resources["envs"]["PYTHONSAFEPATH"] == "1"
    assert spawn["use_image"] is True
    assert spawn["code_mount_point"] == str(repo_root)
    assert str(module.PREFLIGHT_SCRIPT) in spawn["command"]
    assert "CUDA_VISIBLE_DEVICES=" in spawn["command"]
    assert "NVIDIA_VISIBLE_DEVICES=void" in spawn["command"]
    assert "PYTHONSAFEPATH=1" in spawn["command"]
    assert "vllm serve" not in spawn["command"]
    assert str(prepared_root) == plan["prepared_inputs"]["root"]


def test_preflight_cli_emits_json_without_stepmind_import(monkeypatch, tmp_path, capsys):
    module, _repo_root, _prepared_root, _model_path = _plan_fixture(monkeypatch, tmp_path)
    real_import = builtins.__import__

    def reject_stepmind(name, *args, **kwargs):
        if name == "steptron" or name.startswith("steptron."):
            raise AssertionError(f"StepMind SDK imported during preflight: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_stepmind)
    assert module.main(["--device", "h200", "--preflight"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["mode"] == "preflight"
    assert plan["submission"]["resource_constructor_arguments"]["gpu"] == 0
    assert not any(name == "steptron" or name.startswith("steptron.") for name in sys.modules)


def test_submit_plan_keeps_formal_eight_gpu_contract(monkeypatch, tmp_path):
    module, _repo_root, _prepared_root, _model_path = _plan_fixture(monkeypatch, tmp_path)
    plan = module.build_plan("h800")
    assert plan["submission"]["resource_constructor_arguments"]["gpu"] == 8
    assert plan["submission"]["resource_constructor_arguments"]["mounts"] == [
        "juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp"
    ]


def _fake_vllm_modules(monkeypatch, preflight):
    class FakeCuda:
        @staticmethod
        def is_initialized():
            return False

    fake_torch = ModuleType("torch")
    fake_torch.cuda = FakeCuda()
    router_class = type("FusedMoERouter", (), {"select_experts": lambda self: None})
    runner_class = type("MoERunner", (), {"forward": lambda self: None})
    modules = {
        "torch": fake_torch,
        "vllm": ModuleType("vllm"),
        "vllm.config": ModuleType("vllm.config"),
        "vllm.model_executor.layers.fused_moe.config": ModuleType(
            "vllm.model_executor.layers.fused_moe.config"
        ),
        "vllm.model_executor.layers.fused_moe.runner.moe_runner": SimpleNamespace(
            MoERunner=runner_class
        ),
        "vllm.model_executor.layers.fused_moe.router.fused_moe_router": SimpleNamespace(
            FusedMoERouter=router_class
        ),
    }
    for name, value in modules.items():
        monkeypatch.setitem(sys.modules, name, value)
    monkeypatch.setattr(preflight.importlib.metadata, "version", lambda name: "0.28.0" if name == "vllm" else "2.13.0")
    monkeypatch.setattr(preflight.shutil, "which", lambda name: "/usr/bin/vllm" if name == "vllm" else None)


def _prepared_fixture(tmp_path):
    repo_root = tmp_path / "repo"
    model_root = repo_root / "cache" / "v028_h800_t01" / "models" / "qwen3-a3b-30b-moe"
    model_root.mkdir(parents=True)
    (model_root / "config.json").write_text("valid", encoding="utf-8")
    return repo_root, model_root


def test_image_preflight_checks_imports_and_prepared_containment(monkeypatch, tmp_path):
    preflight = load_preflight()
    repo_root, model_root = _prepared_fixture(tmp_path)
    monkeypatch.setattr(preflight, "REPO_ROOT", repo_root)
    monkeypatch.setattr(preflight, "PREPARED_ROOT", model_root.parent.parent)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("NVIDIA_VISIBLE_DEVICES", "void")
    monkeypatch.setenv("PYTHONSAFEPATH", "1")
    _fake_vllm_modules(monkeypatch, preflight)
    monkeypatch.setattr(preflight, "_assert_source_paths", lambda root: {"source": str(root)})
    monkeypatch.setattr(preflight, "_load_module", lambda *args: SimpleNamespace(
        verify_prepared_models=lambda root, manifest, repo: {
            "qwen3-a3b-30b-moe": {
                "directory": model_root,
                "expected": {"files": {"config.json": "fixture"}},
            }
        }
    ))

    result = preflight.run_preflight(repo_root)
    assert result["status"] == "succeeded"
    assert result["image"]["versions"]["vllm"] == "0.28.0"
    assert result["image"]["vllm_executable"] == "/usr/bin/vllm"
    assert result["cuda"] == {"initialized": False, "server_started": False}


def test_image_preflight_requires_explicit_gpu_hiding(monkeypatch, tmp_path):
    preflight = load_preflight()
    repo_root, _model_root = _prepared_fixture(tmp_path)
    monkeypatch.setattr(preflight, "REPO_ROOT", repo_root)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("NVIDIA_VISIBLE_DEVICES", "void")
    monkeypatch.setenv("PYTHONSAFEPATH", "1")
    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
        preflight.run_preflight(repo_root)


def test_image_preflight_rejects_prepared_symlink_escape(monkeypatch, tmp_path):
    preflight = load_preflight()
    repo_root, model_root = _prepared_fixture(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_file = outside / "config.json"
    outside_file.write_text("valid", encoding="utf-8")
    (model_root / "config.json").unlink()
    (model_root / "config.json").symlink_to(outside_file)
    monkeypatch.setattr(preflight, "REPO_ROOT", repo_root)
    monkeypatch.setattr(preflight, "PREPARED_ROOT", model_root.parent.parent)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("NVIDIA_VISIBLE_DEVICES", "void")
    monkeypatch.setenv("PYTHONSAFEPATH", "1")
    monkeypatch.setattr(preflight, "_assert_source_paths", lambda root: {})
    monkeypatch.setattr(preflight, "_load_module", lambda *args: SimpleNamespace(
        verify_prepared_models=lambda root, manifest, repo: {
            "qwen3-a3b-30b-moe": {
                "directory": model_root,
                "expected": {"files": {"config.json": "fixture"}},
            }
        }
    ))
    with pytest.raises(RuntimeError, match="outside its expected model directory"):
        preflight.run_preflight(repo_root)
