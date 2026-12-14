"""CPU pre-launch admission and submission ordering for prepared co-location cases."""

import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

from tests.comparison.calibration import check_groundtruth_run as checker
from tests.comparison.calibration.client_metrics import native_client_rows
from tests.comparison.calibration.pd_replay import canonical_workload
from tests.comparison.e2e_gate.admission import client_reference
from tests.unit.test_native_colocation_launcher import (
    make_config, make_mounted_config, make_pinned_harness, write_json,
)
from tests.integration.v028_h800 import submit_t07
from tests.unit.test_submit_t07 import _make_staged_site


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    monkeypatch.setattr(checker, "sys", SimpleNamespace(
        executable=os.environ.get("FRONTIER_PYTHON", sys.executable), argv=[]))
    config, path = make_mounted_config(tmp_path, monkeypatch)
    staged = _make_staged_site(tmp_path / "staging")
    monkeypatch.setattr(submit_t07, "T07_STAGING_SOURCE", staged)
    monkeypatch.setattr(submit_t07, "T07_STAGING_SOURCE_LABEL", "fixture-staging-v1")
    contexts, result = submit_t07.prepare_and_check(config, path)
    assert result["status"] == "PASS", result
    return config, path, contexts[0]


def update_input(context, name, value):
    case = Path(context["case_dir"])
    write_json(case / name, value)
    manifest_path = Path(context["manifest_path"])
    manifest = json.loads(manifest_path.read_text())
    manifest["inputs_sha256"][name] = submit_t07.launcher.sha256_file(case / name)
    write_json(manifest_path, manifest)


def test_prepared_case_passes_prelaunch_but_not_postrun_or_metric_admission(prepared, tmp_path):
    config, _, context = prepared
    case, run = Path(context["case_dir"]), Path(context["run_dir"])
    assert list(run.iterdir()) == [run / "run_manifest.json"]
    result = checker.check_colocation_prelaunch(case, context["run_tag"])
    assert result["status"] == "PASS", result
    assert result["phase"] == "pre-launch"
    assert not (case / "analysis/run_check_status.groundtruth_clean.json").exists()
    assert checker.check(case, context["run_tag"], "clean")["status"] == "FAIL"
    trace = case / "inputs/trace"
    with pytest.raises(FileNotFoundError):
        native_client_rows(run, canonical_workload(trace), json.loads((trace / "request_ids.json").read_text()))
    receipt = tmp_path / "prelaunch.json"
    write_json(receipt, result)
    cell = {"case_id": json.loads((case / "manifest.yaml").read_text())["case_id"]}
    evidence = client_reference(cell, {"native_client_source": "vllm028"}, run, receipt)
    assert evidence["status"] == "UNVERIFIED"
    assert evidence["reasons"]


@pytest.mark.parametrize("fault", ["image", "dirty_harness", "ports", "devices", "model", "trace", "timestamp",
                                        "command", "server_env", "outside_model"])
def test_prelaunch_rejects_invalid_prepared_inputs(prepared, fault):
    config, _, context = prepared
    case = Path(context["case_dir"])
    if fault in ("image", "timestamp"):
        path = Path(context["manifest_path"])
        manifest = json.loads(path.read_text())
        if fault == "image":
            manifest["resources"]["image"] = "wrong@sha256:" + "0" * 64
        else:
            manifest["written_before_launch_utc"] = "2999-01-01T00:00:00Z"
        write_json(path, manifest)
    elif fault == "dirty_harness":
        path = Path(config["harness_worktree"]) / "tests/comparison/calibration/pd_replay.py"
        path.write_text(path.read_text() + "\n# Uncommitted fixture change.\n")
    elif fault in ("ports", "devices"):
        submission = json.loads((case / "inputs/submission.json").read_text())
        submission["ports" if fault == "ports" else "device_ids"] = [1] * 8
        update_input(context, "inputs/submission.json", submission)
    elif fault == "model":
        execution = json.loads((case / "inputs/native_config.json").read_text())
        execution["model_dir"] = str(case / "not-prepared-on-host")
        update_input(context, "inputs/native_config.json", execution)
    elif fault in ("command", "server_env"):
        engine = json.loads((case / "inputs/engine.json").read_text())
        if fault == "command":
            engine.pop("dtype")
        else:
            engine["moe_gating_routing_runtime_path"] = "unsupported"
        update_input(context, "inputs/engine.json", engine)
        execution = json.loads((case / "inputs/native_config.json").read_text())
        execution["engine"] = engine
        update_input(context, "inputs/native_config.json", execution)
    elif fault == "outside_model":
        outside = case.parent / "outside-model"
        outside.mkdir()
        (outside / "config.json").write_bytes((case / "model/config.json").read_bytes())
        execution = json.loads((case / "inputs/native_config.json").read_text())
        execution["model_dir"] = str(outside)
        update_input(context, "inputs/native_config.json", execution)
        manifest = json.loads(Path(context["manifest_path"]).read_text())
        manifest["inputs_sha256"][str(outside / "config.json")] = execution["model_hashes"]["config.json"]
        write_json(Path(context["manifest_path"]), manifest)
    elif fault == "trace":
        path = case / "inputs/trace/trace.csv"
        path.write_text(path.read_text() + "0,512,128\n")
        manifest = json.loads(Path(context["manifest_path"]).read_text())
        manifest["inputs_sha256"]["inputs/trace/trace.csv"] = submit_t07.launcher.sha256_file(path)
        write_json(Path(context["manifest_path"]), manifest)
    result = checker.check_colocation_prelaunch(case, context["run_tag"])
    assert result["status"] == "FAIL", result
    if fault in ("command", "server_env"):
        assert result["checks"]["harness_pinned_and_trace"].startswith("FAIL"), result
    if fault == "outside_model":
        assert "inside its mounted case" in result["checks"]["inputs_unchanged"], result


def test_prelaunch_binds_stride_to_planned_server_count(tmp_path, monkeypatch):
    monkeypatch.setattr(checker, "sys", SimpleNamespace(
        executable=os.environ.get("FRONTIER_PYTHON", sys.executable)))
    harness = make_pinned_harness(tmp_path, monkeypatch)
    config, _ = make_config(tmp_path / "job", harness)
    contexts = submit_t07.launcher.prepare_job(config)
    context = contexts[0]
    # The resource allocation and engine remain internally consistent, but contradict the layout.
    manifest = json.loads(Path(context["manifest_path"]).read_text())
    manifest["resources"].update(gpus=6, gpu=6)
    write_json(Path(context["manifest_path"]), manifest)
    result = checker.check_colocation_prelaunch(Path(context["case_dir"]), context["run_tag"])
    assert result["status"] == "FAIL", result
    assert "stride does not cover" in result["checks"]["prepared_deployment"], result


@pytest.mark.parametrize("fault", [None, "image", "already_launched", "unmounted_plan"])
def test_submit_checks_existing_prepared_case_before_spawn(prepared, monkeypatch, fault):
    config, plan, context = prepared
    monkeypatch.setenv("STEPMIND_BACKEND", "rjob")
    monkeypatch.setenv("BRAINPP_ACCESS_KEY", "offline-test")
    monkeypatch.setenv("BRAINPP_SECRET_KEY", "offline-test")
    monkeypatch.chdir(submit_t07.REPO_ROOT)
    monkeypatch.setenv("EXP_ID", "offline-test")
    for name in ("steptron", "steptron.exp", "steptron.exp.base_exp",
                 "steptron.utils", "steptron.utils.stepmind", "steptron.utils.stepmind_control"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules["steptron.exp.base_exp"].ResourceConfig = SimpleNamespace
    sys.modules["steptron.utils.stepmind_control"].RJobBackend = SimpleNamespace(submit=lambda *args: None)
    calls = []

    class SpawnReached(Exception):
        pass

    def spawn(*args, **kwargs):
        calls.append("spawn")
        raise SpawnReached

    sys.modules["steptron.utils.stepmind"].spawn_tasks = spawn
    sys.modules["steptron.utils.stepmind"].get_rjob_client = lambda: None
    if fault:
        if fault == "image":
            manifest = json.loads(Path(context["manifest_path"]).read_text())
            manifest["resources"]["image"] = "wrong@sha256:" + "0" * 64
            write_json(Path(context["manifest_path"]), manifest)
        elif fault == "unmounted_plan":
            plan = plan.parent.parent / "outside-outputs.json"
            write_json(plan, config)
        else:
            write_json(Path(context["run_dir"]) / "launcher_receipt.json", {"rjob_name": "previous-job"})
        assert submit_t07.submit(config, plan) == 1
        assert calls == []
    else:
        with pytest.raises(SpawnReached):
            submit_t07.submit(config, plan)
        assert calls == ["spawn"]


@pytest.mark.parametrize("misplaced", ["plan", "run_root"])
def test_dry_run_rejects_ineligible_paths_before_writing(tmp_path, monkeypatch, capsys, misplaced):
    config, plan = make_mounted_config(tmp_path, monkeypatch)
    if misplaced == "plan":
        plan = tmp_path / "outside-mount.json"
    else:
        config["run_root"] = str(submit_t07.REPO_ROOT / "outside-outputs")
    write_json(plan, config)
    before = plan.read_bytes(), plan.stat().st_mtime_ns

    assert submit_t07.main(["--plan", str(plan), "--device", "h800", "--dry-run"]) == 1
    verdict = json.loads(capsys.readouterr().out)["prelaunch"]
    assert verdict["status"] == "FAIL"
    assert "under the ignored repository outputs directory" in verdict["runs"][0]["error"]
    assert submit_t07.prepare_and_check(config, plan) == ([], verdict)
    assert not Path(config["run_root"]).exists()
    assert (plan.read_bytes(), plan.stat().st_mtime_ns) == before


def test_dry_run_reuses_frozen_inputs_and_reports_failed_prelaunch(prepared, capsys):
    config, plan, context = prepared
    manifest = Path(context["manifest_path"])
    before = manifest.read_bytes(), manifest.stat().st_mtime_ns
    assert submit_t07.main(["--plan", str(plan), "--device", "h800", "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["prelaunch"]["status"] == "PASS"
    assert (manifest.read_bytes(), manifest.stat().st_mtime_ns) == before
    execution = Path(context["case_dir"]) / "inputs/native_config.json"
    execution.write_text(execution.read_text() + "\n")
    assert submit_t07.main(["--plan", str(plan), "--device", "h800", "--dry-run"]) == 1
    assert json.loads(capsys.readouterr().out)["prelaunch"]["status"] == "FAIL"


def test_prelaunch_cli_does_not_write_clean_admission(prepared, capsys):
    _, _, context = prepared
    case = Path(context["case_dir"])
    checker.sys.argv = ["check_groundtruth_run.py", str(case), context["run_tag"], "clean", "--pre-launch"]
    assert checker.main() == 0
    assert json.loads(capsys.readouterr().out)["phase"] == "pre-launch"
    assert not (case / "analysis").exists()
