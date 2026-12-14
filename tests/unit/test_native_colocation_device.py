"""Device selection and failure archive checks without platform access."""

import builtins
from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.fixtures.v028_gpu_devices import GPU_DEVICES, get_gpu_device
from tests.integration.v028_h800 import submit_t07, submit_t08
from tests.comparison.calibration import native_colocation_launcher as launcher
from tests.unit.test_native_colocation_launcher import make_config, make_pinned_harness


@pytest.mark.parametrize("device", ["h200", "h800"])
def test_host_worker_resolution_and_frozen_submission_match(tmp_path, monkeypatch, device):
    selected = get_gpu_device(device)
    monkeypatch.setitem(selected, "artifact_root", str(tmp_path / "cloud" / device))
    harness = make_pinned_harness(tmp_path, monkeypatch)
    config, path = make_config(tmp_path / "case", harness, device=device)
    raw = deepcopy(config)
    for name in ("device", "experiment_id", "cloud_output_path"):
        raw.pop(name)
    raw["resources"].pop("gpu_type")
    raw["resources"].pop("charged_group")
    raw["platform"].pop("positive_tags")
    path.write_text(json.dumps(raw))
    host = submit_t07.load_config(path, device)
    worker = launcher.resolve_job_config(json.loads(path.read_text()), device)
    assert host == worker == config
    assert launcher.resolve_job_config(host, device) == host
    assert raw == json.loads(path.read_text())
    context = launcher.prepare_job(host)[0]
    manifest = launcher._verify_frozen_inputs(
        Path(context["case_dir"]), Path(context["manifest_path"]), worker)
    assert "tests/fixtures/v028_gpu_devices.py" in manifest["harness_sha256"]
    assert json.loads((Path(context["case_dir"]) / "inputs/submission.json").read_text()) == worker
    changed = deepcopy(worker)
    changed["device"] = "h800" if device == "h200" else "h200"
    with pytest.raises(ValueError, match="frozen copy"):
        launcher._verify_frozen_inputs(Path(context["case_dir"]), Path(context["manifest_path"]), changed)
    command = submit_t07.worker_command(path, device)
    assert f"--device {device}" in command
    if selected["cuda_compat_path"]:
        assert command.index(selected["cuda_compat_path"]) < command.index("exec python")
        assert "LD_LIBRARY_PATH" in command
    else:
        assert "LD_LIBRARY_PATH" not in command
    called = []
    monkeypatch.setattr(launcher, "run_prepared_job", lambda actual: called.append(actual) or {"runs": [], "sizing_report": {}})
    assert launcher.main(["--config", str(path), "--device", device]) == 0
    assert called == [host]


@pytest.mark.parametrize("entry,flag", [(submit_t07.main, "--plan"), (submit_t08.main, "--plan"), (launcher.main, "--config")])
@pytest.mark.parametrize("device_args", [[], ["--device", "unknown"]])
def test_device_is_required_before_sdk_or_input_read(tmp_path, monkeypatch, entry, flag, device_args):
    original_import = builtins.__import__

    def reject_sdk(name, *args, **kwargs):
        if name.split(".", 1)[0] in {"steptron", "brainpp"}:
            pytest.fail(f"Unexpected platform import {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_sdk)
    with pytest.raises(SystemExit) as error:
        entry([flag, str(tmp_path / "not-present.json"), *device_args])
    assert error.value.code == 2


@pytest.mark.parametrize("device", ["h200", "h800"])
@pytest.mark.parametrize("wrong_device", [False, True])
def test_worker_gpu_inventory_matches_selected_device(monkeypatch, device, wrong_device):
    observed = "h800" if device == "h200" else "h200"
    name = get_gpu_device(observed if wrong_device else device)["gpu_name_substring"]
    commands = []

    def inventory(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(stdout="".join(f"{index}, NVIDIA {name}\n" for index in range(8)))

    monkeypatch.setattr(launcher, "subprocess", SimpleNamespace(run=inventory))
    config = {"device": device, "device_ids": [str(i) for i in range(8)]}
    if wrong_device:
        with pytest.raises(ValueError, match="does not match selected device"):
            launcher.device_ids(config)
    else:
        assert launcher.device_ids(config) == config["device_ids"]
    assert commands == [["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"]]


@pytest.mark.parametrize("failure", ["exception", "returncode"])
@pytest.mark.parametrize("run_kind", ["sizing", "clean-repeats"])
def test_native_failure_archives_raw_case_and_propagates(tmp_path, monkeypatch, failure, run_kind):
    monkeypatch.setitem(GPU_DEVICES["h800"], "artifact_root", str(tmp_path / "cloud"))
    harness = make_pinned_harness(tmp_path, monkeypatch)
    config, _ = make_config(tmp_path / "job", harness, run_kind=run_kind)
    contexts = launcher.prepare_job(config)
    attempted = []
    error = OSError("native server failed")

    def replay(argv):
        output = Path(argv[argv.index("--output-dir") + 1])
        attempted.append(output)
        (output / "run").mkdir()
        (output / "run/server.log").write_text("native error evidence\n")
        (output / "run/client_requests.jsonl").write_text('{"status":"failed"}\n')
        if failure == "exception":
            raise error
        return 4

    monkeypatch.setattr(launcher, "_load_replay", lambda path: SimpleNamespace(main=replay))
    monkeypatch.setattr(launcher, "device_ids", lambda config: [str(i) for i in range(8)])
    monkeypatch.setattr(launcher, "reserve_ports", lambda count: list(range(18000, 18000 + count)))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "original")
    with pytest.raises(OSError if failure == "exception" else RuntimeError) as raised:
        launcher.run_prepared_job(config)
    if failure == "exception":
        assert raised.value is error
    else:
        assert "status 4" in str(raised.value)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "original"
    assert attempted == [Path(contexts[0]["run_dir"])]
    context = contexts[0]
    case_dir, run_dir = Path(context["case_dir"]), Path(context["run_dir"])
    archived = Path(config["cloud_output_path"]) / context["run_tag"] / run_dir.relative_to(case_dir)
    for name in ("run/server.log", "run/client_requests.jsonl", "replay_finished.json", "sizing_observation.json"):
        assert (archived / name).read_bytes() == (run_dir / name).read_bytes()
    observation = json.loads((archived / "sizing_observation.json").read_text())
    assert observation["status"] == "FAILED"
    assert observation["error"]
    if run_kind == "sizing":
        report = json.loads((Path(config["run_root"]) / "sizing_report.json").read_text())
        assert report["observations"] == [observation]
        assert report == json.loads((Path(config["cloud_output_path"]) / "sizing_report.json").read_text())
        assert report["estimated_saturation_qps"] is None


@pytest.mark.parametrize("fault", ["intact", "source", "input", "missing_hash", "extra_hash", "wrong_hash"])
def test_worker_verifies_frozen_hashes_without_git(tmp_path, monkeypatch, fault):
    identity = launcher.harness_identity
    run = launcher.subprocess.run
    harness = make_pinned_harness(tmp_path, monkeypatch)
    config, _ = make_config(tmp_path / "job", harness)
    context = launcher.prepare_job(config)[0]
    case_dir = Path(context["case_dir"])
    manifest_path = Path(context["manifest_path"])
    manifest = json.loads(manifest_path.read_text())
    name = launcher.RUNNER_FILES[0]
    if fault == "source":
        source = harness / name
        source.write_bytes(source.read_bytes() + b"\n# Changed after preparation.\n")
    elif fault == "input":
        (case_dir / "inputs/engine.json").write_text("{}")
    elif fault == "missing_hash":
        del manifest["harness_sha256"][name]
    elif fault == "extra_hash":
        manifest["harness_sha256"]["unexpected.py"] = "0" * 64
    elif fault == "wrong_hash":
        manifest["harness_sha256"][name] = "0" * 64
    manifest_path.write_text(json.dumps(manifest))

    # Restore the real verifier after host preparation; emulate the image's missing Git.
    monkeypatch.setattr(launcher, "harness_identity", identity)
    monkeypatch.setenv("PATH", str(tmp_path / "no-executables"))
    commands = []

    def record_command(command, **kwargs):
        commands.append(command)
        return run(command, **kwargs)

    monkeypatch.setattr(launcher, "subprocess", SimpleNamespace(run=record_command))
    if fault == "intact":
        assert launcher._verify_frozen_inputs(case_dir, manifest_path, config) == manifest
    else:
        message = "Prepared inputs changed" if fault == "input" else "harness"
        with pytest.raises(ValueError, match=message):
            launcher._verify_frozen_inputs(case_dir, manifest_path, config)
    assert commands == []
    if fault == "intact":
        with pytest.raises(FileNotFoundError, match="git"):
            launcher.prepare_job(config)
        assert len(commands) == 1 and commands[0][0] == "git"
