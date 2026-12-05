from __future__ import annotations

import json
from pathlib import Path
import sys
import types

import pytest

import submit_t01


def test_dry_run_prints_verified_prepared_directories_without_download_steps(
    prepared_inputs_fixture, monkeypatch, capsys
):
    fixture = prepared_inputs_fixture
    monkeypatch.setattr(submit_t01, "PREPARED_ROOT", fixture["output_root"])
    monkeypatch.setattr(submit_t01, "REPO_ROOT", fixture["repo_root"])
    monkeypatch.setattr(submit_t01, "UPSTREAM_MANIFEST", fixture["manifest_path"])
    result = submit_t01.main(["--dry-run"])
    output = capsys.readouterr().out
    plan = json.loads(output)
    assert result == 0
    assert plan["prepared_inputs"]["root"] == str(fixture["output_root"])
    assert set(plan["prepared_inputs"]["models"]) == set(fixture["prepared"])
    assert plan["prepared_inputs"]["worker_hash_checks"] == ["before_run", "after_run"]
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
        submit_t01.main(["--dry-run"])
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
    exit_code = submit_t01.submit()
    assert spawn_calls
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
        submit_t01.submit()
    assert spawn_calls == []
