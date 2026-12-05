from __future__ import annotations

import builtins
import importlib.util
import json
import os
from pathlib import Path
import sys
import shlex
import subprocess
import types

import pytest

import submit_t01


@pytest.mark.parametrize("device", submit_t01.SUPPORTED_GPU_DEVICES)
def test_dry_run_prints_device_and_verified_prepared_directories_without_download_steps(
    prepared_inputs_fixture, monkeypatch, capsys, device,
):
    fixture = prepared_inputs_fixture
    monkeypatch.setattr(submit_t01, "PREPARED_ROOT", fixture["output_root"])
    monkeypatch.setattr(submit_t01, "REPO_ROOT", fixture["repo_root"])
    monkeypatch.setattr(submit_t01, "UPSTREAM_MANIFEST", fixture["manifest_path"])
    result = submit_t01.main(["--device", device, "--dry-run"])
    output = capsys.readouterr().out
    plan = json.loads(output)
    selected_device = submit_t01.get_gpu_device(device)
    assert result == 0
    assert plan["prepared_inputs"]["root"] == str(fixture["output_root"])
    assert set(plan["prepared_inputs"]["models"]) == set(fixture["prepared"])
    assert plan["prepared_inputs"]["worker_hash_checks"] == ["before_run", "after_run"]
    assert plan["device"] == device
    assert plan["experiment_id"] == submit_t01.experiment_id(device, "t01")
    assert plan["artifact_root"] == selected_device["artifact_root"]
    assert plan["resource_constructor_arguments"]["positive_tags"] == [selected_device["platform_tag"]]
    assert plan["resource_constructor_arguments"]["envs"][submit_t01.DEVICE_ENV] == device
    assert plan["spawn_tasks_arguments"]["charged_group"] == selected_device["charged_group"]
    assert "download" not in output.lower()
    assert "curl" not in output.lower()


@pytest.mark.parametrize(
    ("model_stem", "filename", "alter"),
    [
        ("llama3.1-8b", "tokenizer.json", False),
        ("qwen3-a3b-30b-moe", "tokenizer_config.json", True),
    ],
)
def test_dry_run_refuses_missing_or_altered_input_and_names_it(
    prepared_inputs_fixture, monkeypatch, capsys, model_stem, filename, alter
):
    fixture = prepared_inputs_fixture
    monkeypatch.setattr(submit_t01, "PREPARED_ROOT", fixture["output_root"])
    monkeypatch.setattr(submit_t01, "REPO_ROOT", fixture["repo_root"])
    monkeypatch.setattr(submit_t01, "UPSTREAM_MANIFEST", fixture["manifest_path"])
    path = fixture["prepared"][model_stem] / filename
    if alter:
        path.write_text("changed")
    else:
        path.unlink()
    with pytest.raises(RuntimeError, match=filename):
        submit_t01.main(["--device", "h200", "--dry-run"])
    assert capsys.readouterr().out == ""


def _install_fake_stepmind(monkeypatch, spawn_tasks):
    steptron = types.ModuleType("steptron")
    steptron.__path__ = []
    exp = types.ModuleType("steptron.exp")
    exp.__path__ = []
    base_exp = types.ModuleType("steptron.exp.base_exp")
    base_exp.ResourceConfig = lambda **kwargs: kwargs
    utils = types.ModuleType("steptron.utils")
    utils.__path__ = []
    stepmind = types.ModuleType("steptron.utils.stepmind")
    stepmind.spawn_tasks = spawn_tasks
    stepmind.get_rjob_client = lambda: None
    for module in (steptron, exp, base_exp, utils, stepmind):
        monkeypatch.setitem(sys.modules, module.__name__, module)


@pytest.mark.parametrize(
    ("platform_status", "worker_status", "expected_exit"),
    [
        ("succeeded", "succeeded", 0),
        ("stopped", "succeeded", 1),
        ("succeeded", "failed", 1),
    ],
)
def test_submit_success_requires_platform_and_worker_success(
    prepared_inputs_fixture,
    monkeypatch,
    tmp_path,
    platform_status,
    worker_status,
    expected_exit,
):
    fixture = prepared_inputs_fixture
    monkeypatch.setattr(submit_t01, "PREPARED_ROOT", fixture["output_root"])
    monkeypatch.setattr(submit_t01, "REPO_ROOT", fixture["repo_root"])
    monkeypatch.setattr(submit_t01, "UPSTREAM_MANIFEST", fixture["manifest_path"])
    monkeypatch.setattr(submit_t01, "WORKER_SUMMARY_ROOT", tmp_path / "worker-summaries")
    stepmind_file = tmp_path / "stepmind.py"
    stepmind_file.write_text("fixture")
    monkeypatch.setattr(submit_t01, "STEPMIND_CLIENT", stepmind_file)
    monkeypatch.setenv("STEPMIND_BACKEND", "rjob")
    monkeypatch.setenv("BRAINPP_ACCESS_KEY", "test-access")
    monkeypatch.setenv("BRAINPP_SECRET_KEY", "test-secret")
    # submit() changes into REPO_ROOT and sets EXP_ID; let pytest restore both.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EXP_ID", "fixture")
    spawn_calls = []

    class Workers:
        rjob = types.SimpleNamespace(meta=types.SimpleNamespace(name="fixture-job"))

        def poll(self):
            return platform_status

    def spawn_tasks(resource, **kwargs):
        spawn_calls.append(kwargs)
        summary_path = Path(resource["envs"]["T01_WORKER_SUMMARY_PATH"])
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps({"status": worker_status}))
        return Workers()

    _install_fake_stepmind(monkeypatch, spawn_tasks)
    monkeypatch.setattr(submit_t01, "print_job_metadata", lambda _: None)
    exit_code = submit_t01.submit("h200")
    assert spawn_calls
    assert os.environ["EXP_ID"] == "frontier-v028-h200-t01"
    assert exit_code == expected_exit


@pytest.mark.parametrize(
    ("model_stem", "filename", "alter"),
    [
        ("llama3.1-8b", "generation_config.json", False),
        ("qwen3-a3b-30b-moe", "tokenizer.json", True),
    ],
)
def test_actual_submit_rejects_bad_inputs_before_spawn(
    prepared_inputs_fixture,
    monkeypatch,
    tmp_path,
    model_stem,
    filename,
    alter,
):
    fixture = prepared_inputs_fixture
    monkeypatch.setattr(submit_t01, "PREPARED_ROOT", fixture["output_root"])
    monkeypatch.setattr(submit_t01, "REPO_ROOT", fixture["repo_root"])
    monkeypatch.setattr(submit_t01, "UPSTREAM_MANIFEST", fixture["manifest_path"])
    stepmind_file = tmp_path / "stepmind.py"
    stepmind_file.write_text("fixture")
    monkeypatch.setattr(submit_t01, "STEPMIND_CLIENT", stepmind_file)
    monkeypatch.setenv("STEPMIND_BACKEND", "rjob")
    monkeypatch.setenv("BRAINPP_ACCESS_KEY", "test-access")
    monkeypatch.setenv("BRAINPP_SECRET_KEY", "test-secret")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EXP_ID", "fixture")
    path = fixture["prepared"][model_stem] / filename
    if alter:
        path.write_text("changed")
    else:
        path.unlink()
    spawn_calls = []
    _install_fake_stepmind(monkeypatch, lambda *args, **kwargs: spawn_calls.append(kwargs))
    with pytest.raises(RuntimeError, match=filename):
        submit_t01.submit("h200")
    assert spawn_calls == []


@pytest.mark.parametrize("arguments", [["--dry-run"], ["--device", "a100", "--dry-run"]])
def test_device_argument_fails_before_stepmind_import(monkeypatch, capsys, arguments):
    real_import = builtins.__import__

    def reject_stepmind(name, *args, **kwargs):
        if name == "steptron" or name.startswith("steptron."):
            raise AssertionError(f"StepMind SDK imported before device validation: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_stepmind)
    with pytest.raises(SystemExit):
        submit_t01.main(arguments)
    error = capsys.readouterr().err
    assert "h200" in error
    assert "h800" in error


def test_resource_arguments_requires_explicit_device_even_with_environment(monkeypatch):
    monkeypatch.setenv(submit_t01.DEVICE_ENV, "h200")
    with pytest.raises(TypeError, match="device"):
        submit_t01.resource_arguments()
    with pytest.raises(ValueError, match="h200.*h800"):
        submit_t01.resource_arguments(device=None)


@pytest.mark.parametrize("device", submit_t01.SUPPORTED_GPU_DEVICES)
@pytest.mark.parametrize("ticket", ["t01", "t16"])
@pytest.mark.parametrize("inherited", [None, "/inherited/lib:/other/lib"])
def test_launch_sets_loader_path_before_python(tmp_path, monkeypatch, device, ticket, inherited):
    if ticket == "t01":
        command = submit_t01.worker_command(device)
    else:
        plan_path = Path(submit_t01.__file__).parent / "expert_parallel" / "plan.py"
        spec = importlib.util.spec_from_file_location("v028_t16_loader_test", plan_path)
        plan = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(plan)
        command = plan.build_plan(device)["submission"]["spawn_tasks_arguments"]["command"]
    binary = tmp_path / "python3"
    binary.write_text(
        f"#!{sys.executable}\n"
        "import json, os\n"
        'print(json.dumps({"loader_path": os.environ.get("LD_LIBRARY_PATH")}))\n'
    )
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    if inherited is None:
        monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    else:
        monkeypatch.setenv("LD_LIBRARY_PATH", inherited)
    shell, mode, body = shlex.split(command)
    assert (shell, mode) == ("bash", "-lc")
    # Execute the actual command body with a CPU shim at the Python boundary.
    # A non-login shell retains the test's PATH to that shim.
    result = subprocess.run([shell, "-c", body], text=True, capture_output=True, check=True)
    expected = inherited
    if device == "h200":
        expected = "/usr/local/cuda-13.0/compat" + (f":{inherited}" if inherited else "")
    assert json.loads(result.stdout)["loader_path"] == expected
