from __future__ import annotations

import builtins
import importlib.util
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "tests/integration/v028_h800/expert_parallel/plan.py"


def load_module():
    spec = importlib.util.spec_from_file_location("v028_expert_plan", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("device", ["h200", "h800"])
def test_plan_covers_three_layouts_on_pinned_eight_gpu_node_without_stepmind(
    monkeypatch, device
):
    module = load_module()
    real_import = builtins.__import__

    def reject_stepmind(name, *args, **kwargs):
        if name == "steptron" or name.startswith("steptron."):
            raise AssertionError(f"StepMind SDK imported during dry-run: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_stepmind)
    plan = module.build_plan(device)
    selected_device = module.get_gpu_device(device)
    resource = plan["submission"]["resource_constructor_arguments"]
    assert resource["gpu"] == 8
    assert resource["positive_tags"] == [selected_device["platform_tag"]]
    assert resource["envs"][module.DEVICE_ENV] == device
    assert plan["platform_tag"] == selected_device["platform_tag"]
    assert plan["charged_group"] == selected_device["charged_group"]
    assert plan["experiment_id"] == module.experiment_id(device, "t16")
    assert plan["artifact_root"] == f"{selected_device['artifact_root']}/expert_parallel"
    assert plan["submission"]["spawn_tasks_arguments"]["charged_group"] == selected_device["charged_group"]
    assert resource["image"].endswith("sha256:2286e8533ca8b6bc777594bae30524f1426ba46ca21797524e06df6a94b06635")
    assert resource["mounts"] == ["juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp"]
    assert "exec python3 " in plan["submission"]["spawn_tasks_arguments"]["command"]
    assert module.PYTHON not in plan["submission"]["spawn_tasks_arguments"]["command"]
    assert [item["layout"]["name"] for item in plan["layouts"]] == ["tp2_ep2", "tp4_ep4", "tp8_ep8"]
    for item in plan["layouts"]:
        command = item["clean_server_command"]
        assert "--enable-expert-parallel" in command
        assert "--no-enable-prefix-caching" in command
        assert "--load-format" in command and command[command.index("--load-format") + 1] == "dummy"
        assert "--profiler-config" in command
        assert item["trace_output"].startswith(f"{selected_device['artifact_root']}/expert_parallel/")
        assert "--enforce-eager" in item["diagnostic_server_command"]
    assert plan["run_root"].startswith(f"{selected_device['artifact_root']}/expert_parallel/")
    assert "--device" in plan["submit_command"] and device in plan["submit_command"]
    assert "analyze-run" in plan["analysis_command"]
    assert plan["analysis_command"][-2] == "--output"
    assert plan["analysis_command"][-1].endswith("/<run-id>/analysis.json")
    routing_expectation = next(
        item for item in plan["source_expectations"]
        if "KernelConfig.moe_backend" in item["expectation"]
    )
    assert "triton_moe.py:59-83" in routing_expectation["source"]
    assert "FusedMoERouter.select_experts" in routing_expectation["expectation"]
    assert "Confirm the selected backend in the engine log" in routing_expectation["expectation"]
    assert not any(name == "steptron" or name.startswith("steptron.") for name in sys.modules)


@pytest.mark.parametrize("device", ["h200", "h800"])
def test_dry_run_cli_prints_json_without_importing_platform_sdk(monkeypatch, capsys, device):
    module = load_module()
    assert module.main(["--device", device, "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["submission"]["resource_constructor_arguments"]["gpu"] == 8
    assert len(plan["layouts"]) == 3
    assert plan["device"] == device
    assert plan["experiment_id"].startswith(f"frontier-v028-{device}-")
    assert not any(name == "steptron" or name.startswith("steptron.") for name in sys.modules)


@pytest.mark.parametrize("arguments", [["--dry-run"], ["--device", "a100", "--dry-run"]])
def test_device_argument_fails_before_stepmind_import(monkeypatch, capsys, arguments):
    module = load_module()
    real_import = builtins.__import__

    def reject_stepmind(name, *args, **kwargs):
        if name == "steptron" or name.startswith("steptron."):
            raise AssertionError(f"StepMind SDK imported before device validation: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_stepmind)
    with pytest.raises(SystemExit):
        module.main(arguments)
    error = capsys.readouterr().err
    assert "h200" in error
    assert "h800" in error


@pytest.mark.parametrize("device", ["h200", "h800"])
def test_worker_runtime_check_rejects_the_other_device(device, monkeypatch):
    plan = load_module()
    monkeypatch.syspath_prepend(str(MODULE_PATH.parent))
    worker_path = MODULE_PATH.parent / "worker.py"
    spec = importlib.util.spec_from_file_location("v028_expert_worker_test", worker_path)
    assert spec is not None and spec.loader is not None
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    other_device = next(name for name in plan.SUPPORTED_GPU_DEVICES if name != device)
    gpu_name = f"NVIDIA {plan.get_gpu_device(other_device)['gpu_name_substring']}"
    probe = {
        "versions": {"vllm": "0.28.0"},
        "cuda_available": True,
        "gpu_count": 8,
        "gpu_names": [gpu_name] * 8,
    }
    with pytest.raises(RuntimeError, match="Expected"):
        worker._check_runtime(plan.load_config(), probe, device)


def test_submit_binds_current_worktree_from_another_directory(monkeypatch, tmp_path):
    from types import SimpleNamespace
    module = load_module()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("STEPMIND_BACKEND", "rjob")
    monkeypatch.setenv("BRAINPP_ACCESS_KEY", "test")
    monkeypatch.setenv("BRAINPP_SECRET_KEY", "test")
    monkeypatch.setattr(module, "existing_worker", lambda: SimpleNamespace(verify_prepared_models=lambda: None))
    monkeypatch.setattr(module, "existing_submitter", lambda: SimpleNamespace(print_job_metadata=lambda _: None))
    plan = {"experiment_id": "test", "submission": {
        "resource_constructor_arguments": {}, "spawn_tasks_arguments": {}}}
    monkeypatch.setattr(module, "build_plan", lambda device: plan)
    def spawn(*args, **kwargs):
        assert Path.cwd() == module.ROOT
        return SimpleNamespace(rjob=SimpleNamespace(meta=SimpleNamespace(name="test")),
                               poll=lambda: "succeeded")
    monkeypatch.setitem(sys.modules, "steptron.exp.base_exp", SimpleNamespace(ResourceConfig=lambda **kwargs: kwargs))
    monkeypatch.setitem(sys.modules, "steptron.utils.stepmind", SimpleNamespace(spawn_tasks=spawn))
    assert module.submit("h200") == 0


def test_plan_uses_independent_decode_request_without_increasing_token_budget():
    module = load_module()
    config = module.load_config()
    sequence = module.request_sequence(config)
    mixed = next(row for row in sequence if row["phase"] == "mixed" and row["max_tokens"] == 256)
    decode = next(row for row in sequence if row["phase"] == "decode")
    for field in ("prompt_tokens", "max_tokens"):
        assert mixed[field] == decode[field] == config["requests"]["background_decode"][field]
    assert "before profiler stop/flush" in mixed["purpose"]
    assert "independent" in decode["purpose"] and "require new traces" in decode["purpose"]
    for layout in module.build_plan("h200")["layouts"]:
        assert "worker-local" in layout["routing_write_location"]
        assert "not observed native step kinds" in layout["phase_label_basis"]
