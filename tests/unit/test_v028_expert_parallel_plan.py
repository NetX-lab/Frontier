from __future__ import annotations

import builtins
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "tests/integration/v028_h800/expert_parallel/plan.py"


def load_module():
    spec = importlib.util.spec_from_file_location("v028_expert_plan", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def plan_fixture(monkeypatch, tmp_path):
    module = load_module()
    repo_root = tmp_path / "repo"
    cache_root = repo_root / "cache"
    prepared_root = cache_root / "v028_h800_t01" / "models"
    model_path = prepared_root / "qwen3-a3b-30b-moe"
    model_path.mkdir(parents=True)
    manifest_path = tmp_path / "upstream" / "files_manifest.json"
    manifest_path.parent.mkdir()
    manifest_path.write_text("{}")
    calls = []

    class Worker:
        PREPARED_ROOT = prepared_root
        UPSTREAM_MANIFEST = manifest_path

        @staticmethod
        def verify_prepared_models(root, manifest, repo):
            calls.append((root, manifest, repo))
            if not root.is_dir():
                raise RuntimeError(f"Prepared model directory is missing: {root}")
            if not (model_path / "config.json").is_file():
                raise RuntimeError(f"Prepared input file is missing: {model_path / 'config.json'}")
            if (model_path / "config.json").read_text() != "valid":
                raise RuntimeError(f"Prepared input file hash differs from manifest: {model_path / 'config.json'}")
            return {
                "qwen3-a3b-30b-moe": {
                    "directory": model_path,
                    "expected": {"files": {"config.json": "fixture"}},
                    "verified_files": ["config.json"],
                }
            }

        @staticmethod
        def prepared_input_record(prepared):
            return {stem: {"directory": str(value["directory"])} for stem, value in prepared.items()}

    (model_path / "config.json").write_text("valid")
    class Submitter:
        @staticmethod
        def resource_arguments(*, device):
            selected = module.get_gpu_device(device)
            return {
                "cpu": 16,
                "gpu": 8,
                "mem_gb": 128,
                "replica": 1,
                "image": "image@sha256:2286e8533ca8b6bc777594bae30524f1426ba46ca21797524e06df6a94b06635",
                "positive_tags": [selected["platform_tag"]],
                "extra_requirements": [],
                "mounts": ["juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp"],
                "envs": {module.DEVICE_ENV: device},
                "command": "{COMMAND}",
                "preemptible": False,
                "task_specs": {"default": {"is_critical": True}},
            }

    monkeypatch.setattr(module, "ROOT", repo_root)
    monkeypatch.setattr(module, "existing_worker", lambda: Worker)
    monkeypatch.setattr(module, "existing_submitter", lambda: Submitter)
    return {
        "module": module,
        "repo_root": repo_root,
        "cache_root": cache_root,
        "prepared_root": prepared_root,
        "model_path": model_path,
        "manifest_path": manifest_path,
        "worker": Worker,
        "calls": calls,
    }


@pytest.mark.parametrize("device", ["h200", "h800"])
def test_plan_covers_three_layouts_on_pinned_eight_gpu_node_without_stepmind(
    monkeypatch, tmp_path, device
):
    fixture = plan_fixture(monkeypatch, tmp_path)
    module = fixture["module"]
    real_import = builtins.__import__

    def reject_stepmind(name, *args, **kwargs):
        if name == "steptron" or name.startswith("steptron."):
            raise AssertionError(f"StepMind SDK imported during dry-run: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_stepmind)
    plan = module.build_plan(device)
    assert fixture["calls"] == [(fixture["prepared_root"], fixture["manifest_path"], fixture["repo_root"])]
    selected_device = module.get_gpu_device(device)
    resource = plan["submission"]["resource_constructor_arguments"]
    assert resource["gpu"] == 8
    assert resource["positive_tags"] == [selected_device["platform_tag"]]
    assert resource["envs"][module.DEVICE_ENV] == device
    assert plan["platform_tag"] == selected_device["platform_tag"]
    assert plan["charged_group"] == selected_device["charged_group"]
    assert plan["experiment_id"] == module.experiment_id(device, "t16")
    assert module.load_config()["server"]["profiler_config"]["ignore_frontend"] is True
    assert plan["artifact_root"] == f"{selected_device['artifact_root']}/expert_parallel"
    assert plan["submission"]["spawn_tasks_arguments"]["charged_group"] == selected_device["charged_group"]
    assert resource["image"].endswith("sha256:2286e8533ca8b6bc777594bae30524f1426ba46ca21797524e06df6a94b06635")
    assert resource["mounts"] == ["juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp"]
    worker_command = plan["submission"]["spawn_tasks_arguments"]["command"]
    assert "exec python3 " in worker_command
    assert str(module.TASK_DIR / "worker.py") in worker_command
    assert f"PYTHONPATH={module.STEPMIND_PYTHONPATH}" in plan["submit_command"]
    assert str(module.STEPMIND_PYTHON) in plan["submit_command"]
    assert module.PYTHON not in plan["submission"]["spawn_tasks_arguments"]["command"]
    assert [item["layout"]["name"] for item in plan["layouts"]] == ["tp2_ep2", "tp4_ep4", "tp8_ep8"]
    for item in plan["layouts"]:
        command = item["clean_server_command"]
        assert "--enable-expert-parallel" in command
        assert "--no-enable-prefix-caching" in command
        assert "--load-format" in command and command[command.index("--load-format") + 1] == "dummy"
        assert "--profiler-config" in command
        profiler = json.loads(command[command.index("--profiler-config") + 1])
        assert profiler["torch_profiler_dir"] == "/tmp/frontier-expert-traces-<worker>"
        assert profiler["torch_profiler_dir"] != item["trace_output"]
        assert item["trace_output"].startswith(f"{selected_device['artifact_root']}/expert_parallel/")
        assert "worker-local tempfile" in item["trace_write_location"]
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
def test_dry_run_cli_prints_json_without_importing_platform_sdk(monkeypatch, tmp_path, capsys, device):
    module = plan_fixture(monkeypatch, tmp_path)["module"]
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


def test_prepared_root_validation_rejects_missing_and_out_of_root(monkeypatch, tmp_path):
    fixture = plan_fixture(monkeypatch, tmp_path)
    module = fixture["module"]
    fixture["worker"].PREPARED_ROOT = fixture["cache_root"] / "v028_h800_t01" / "missing"
    with pytest.raises(RuntimeError, match="missing"):
        module._validated_prepared_root(fixture["worker"])

    outside = tmp_path / "outside"
    outside.mkdir()
    fixture["worker"].PREPARED_ROOT = outside
    with pytest.raises(RuntimeError, match="stay under"):
        module._validated_prepared_root(fixture["worker"])


def test_prepared_model_validation_rejects_corrupt_and_out_of_root_paths(monkeypatch, tmp_path):
    fixture = plan_fixture(monkeypatch, tmp_path)
    module = fixture["module"]
    fixture["model_path"].joinpath("config.json").unlink()
    with pytest.raises(RuntimeError, match="file is missing"):
        module.build_plan("h200")

    fixture["model_path"].joinpath("config.json").write_text("corrupt")
    with pytest.raises(RuntimeError, match="hash differs"):
        module.build_plan("h200")

    outside = tmp_path / "outside-model"
    outside.mkdir()
    with pytest.raises(RuntimeError, match="worktree cache"):
        module._validated_model_path(
            outside,
            "qwen3-a3b-30b-moe",
            fixture["prepared_root"],
            fixture["prepared_root"],
        )


def test_prepared_model_validation_rejects_symlink_resolving_outside_expected_root(
    monkeypatch, tmp_path
):
    fixture = plan_fixture(monkeypatch, tmp_path)
    module = fixture["module"]
    model_path = fixture["model_path"]
    model_path.joinpath("config.json").unlink()
    outside = tmp_path / "outside-model"
    outside.mkdir()
    model_path.rmdir()
    model_path.symlink_to(outside, target_is_directory=True)
    with pytest.raises(RuntimeError, match="resolves outside"):
        module._validated_model_path(
            model_path,
            "qwen3-a3b-30b-moe",
            fixture["prepared_root"],
            fixture["prepared_root"],
        )


def test_submit_binds_current_worktree_from_another_directory(monkeypatch, tmp_path):
    from types import SimpleNamespace
    module = load_module()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("STEPMIND_BACKEND", "rjob")
    monkeypatch.setenv("BRAINPP_ACCESS_KEY", "test")
    monkeypatch.setenv("BRAINPP_SECRET_KEY", "test")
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
    monkeypatch.setitem(sys.modules, "steptron.utils.stepmind_control", SimpleNamespace(
        RJobBackend=type("RJobBackend", (), {"submit": lambda self, *a, **k: None})
    ))
    assert module.submit("h200") == 0


def test_plan_uses_independent_decode_request_without_increasing_token_budget(monkeypatch, tmp_path):
    module = plan_fixture(monkeypatch, tmp_path)["module"]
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


def test_validate_config_requires_frontend_ignore():
    module = load_module()
    config = module.load_config()
    config["server"]["profiler_config"].pop("ignore_frontend")
    with pytest.raises(ValueError, match="ignore_frontend=true"):
        module.validate_config(config)


def test_persist_failure_evidence_extracts_only_explicit_replica_records(monkeypatch, tmp_path):
    module = load_module()
    monkeypatch.setattr(module, "_failure_evidence_name", lambda job_name: "safe-job-1")
    receipt = (
        "ordinary status output\n"
        'RJOB_METADATA {"name":"safe-job-1","phase":"Failed"}\n'
        "ordinary output after metadata\n"
        "REPLICA_LOG_TAIL replica-0\n"
        "worker failed to initialize\n"
        "traceback line\n"
        "REPLICA_LOG_READ_ERROR TimeoutError: log endpoint unavailable\n"
    )

    class Submitter:
        def print_job_metadata(self, job_name):
            print(receipt, end="")

    evidence_dir = module._persist_failure_evidence(
        Submitter(),
        "job/name with spaces",
        "failed",
        poll_error="poll failed",
        root=tmp_path,
    )

    assert evidence_dir == tmp_path / "safe-job-1"
    assert json.loads((evidence_dir / "job_metadata.json").read_text()) == {
        "name": "safe-job-1",
        "phase": "Failed",
    }
    replica_logs = (evidence_dir / "replica_logs.txt").read_text()
    assert replica_logs == (
        "REPLICA_LOG_TAIL replica-0\n"
        "worker failed to initialize\n"
        "traceback line\n"
        "REPLICA_LOG_READ_ERROR TimeoutError: log endpoint unavailable\n"
    )
    assert "ordinary status output" not in replica_logs
    assert "ordinary output after metadata" not in replica_logs
    summary = json.loads((evidence_dir / "failure_summary.json").read_text())
    assert summary["job_name"] == "job/name with spaces"
    assert summary["final_status"] == "failed"
    assert summary["poll_error"] == "poll failed"


def test_persist_failure_evidence_records_metadata_api_failure(monkeypatch, tmp_path):
    module = load_module()
    monkeypatch.setattr(module, "_failure_evidence_name", lambda job_name: "unsafe_name")

    class Submitter:
        def print_job_metadata(self, job_name):
            raise ConnectionError("metadata API unavailable")

    evidence_dir = module._persist_failure_evidence(
        Submitter(),
        "job/name",
        "poll_error",
        poll_error="RuntimeError: poll endpoint failed",
        root=tmp_path,
    )

    assert evidence_dir == tmp_path / "unsafe_name"
    metadata = json.loads((evidence_dir / "job_metadata.json").read_text())
    assert metadata == {
        "job_name": "job/name",
        "error": "ConnectionError: metadata API unavailable",
    }
    assert (evidence_dir / "replica_logs.txt").read_text() == ""
    summary = json.loads((evidence_dir / "failure_summary.json").read_text())
    assert summary["final_status"] == "poll_error"
    assert summary["poll_error"] == "RuntimeError: poll endpoint failed"
    assert summary["metadata_error"] == "ConnectionError: metadata API unavailable"


def test_failure_evidence_name_sanitizes_job_name(monkeypatch):
    module = load_module()
    monkeypatch.setattr(module, "datetime", SimpleNamespace(
        now=lambda timezone: SimpleNamespace(strftime=lambda fmt: "20261207T000000Z")
    ))
    monkeypatch.setattr(module.os, "getpid", lambda: 123)
    assert module._failure_evidence_name("job/name with spaces") == "20261207T000000Z-job_name_with_spaces-123"


def _install_submit_fakes(monkeypatch, module, *, poll_result=None, poll_error=None, raise_after_submit=False):
    evidence = []
    metadata_calls = []

    class Workers:
        rjob = SimpleNamespace(meta=SimpleNamespace(name="job/secret"))

        def poll(self):
            if poll_error is not None:
                raise poll_error
            return poll_result

    class RJobBackend:
        def submit(self, *args, **kwargs):
            return Workers()

    def spawn_tasks(*args, **kwargs):
        workers = RJobBackend().submit(*args, **kwargs)
        if raise_after_submit:
            raise RuntimeError("spawn wait secret")
        return workers

    class Submitter:
        def redact(self, value):
            return str(value).replace("secret", "[REDACTED]")

        def print_job_metadata(self, job_name):
            metadata_calls.append(job_name)

    monkeypatch.setattr(module, "build_plan", lambda device: {
        "experiment_id": "fixture",
        "submission": {
            "resource_constructor_arguments": {},
            "spawn_tasks_arguments": {},
        },
    })
    monkeypatch.setattr(module, "existing_submitter", lambda: Submitter())
    monkeypatch.setattr(module, "_persist_failure_evidence", lambda submitter, job_name, status, **kwargs: evidence.append((submitter, job_name, status, kwargs)))
    monkeypatch.setitem(sys.modules, "steptron.exp.base_exp", SimpleNamespace(ResourceConfig=lambda **kwargs: kwargs))
    monkeypatch.setitem(sys.modules, "steptron.utils.stepmind", SimpleNamespace(spawn_tasks=spawn_tasks))
    monkeypatch.setitem(sys.modules, "steptron.utils.stepmind_control", SimpleNamespace(RJobBackend=RJobBackend))
    return evidence, metadata_calls


@pytest.mark.parametrize("status", ["stopped", "unknown"])
def test_submit_persists_evidence_for_terminal_failure_statuses(monkeypatch, status):
    module = load_module()
    monkeypatch.setenv("STEPMIND_BACKEND", "rjob")
    monkeypatch.setenv("BRAINPP_ACCESS_KEY", "access")
    monkeypatch.setenv("BRAINPP_SECRET_KEY", "secret")
    evidence, metadata_calls = _install_submit_fakes(
        monkeypatch, module, poll_result=status
    )
    assert module.submit("h200") == 1
    assert metadata_calls == []
    assert len(evidence) == 1
    _, job_name, final_status, kwargs = evidence[0]
    assert job_name == "job/secret"
    assert final_status == status
    assert kwargs["poll_error"] is None


def test_submit_persists_captured_worker_when_poll_raises(monkeypatch):
    module = load_module()
    monkeypatch.setenv("STEPMIND_BACKEND", "rjob")
    monkeypatch.setenv("BRAINPP_ACCESS_KEY", "access")
    monkeypatch.setenv("BRAINPP_SECRET_KEY", "secret")
    evidence, metadata_calls = _install_submit_fakes(
        monkeypatch, module, poll_error=RuntimeError("poll secret")
    )
    assert module.submit("h200") == 1
    assert metadata_calls == []
    assert len(evidence) == 1
    _, job_name, final_status, kwargs = evidence[0]
    assert job_name == "job/secret"
    assert final_status == "poll_error"
    assert kwargs["poll_error"] == "RuntimeError: poll [REDACTED]"


def test_submit_persists_captured_worker_when_spawn_wait_raises(monkeypatch):
    module = load_module()
    monkeypatch.setenv("STEPMIND_BACKEND", "rjob")
    monkeypatch.setenv("BRAINPP_ACCESS_KEY", "access")
    monkeypatch.setenv("BRAINPP_SECRET_KEY", "secret")
    evidence, metadata_calls = _install_submit_fakes(
        monkeypatch, module, raise_after_submit=True
    )
    assert module.submit("h200") == 1
    assert metadata_calls == []
    assert len(evidence) == 1
    _, job_name, final_status, kwargs = evidence[0]
    assert job_name == "job/secret"
    assert final_status == "spawn_error"
    assert kwargs["poll_error"] == "RuntimeError: spawn wait [REDACTED]"


def test_persist_failure_evidence_redacts_receipt_and_exceptions(monkeypatch, tmp_path):
    module = load_module()
    monkeypatch.setattr(module, "_failure_evidence_name", lambda job_name: "redacted-job")
    calls = []

    class Submitter:
        def redact(self, value):
            return str(value).replace("secret", "[REDACTED]")

        def print_job_metadata(self, job_name):
            calls.append(job_name)
            print('RJOB_METADATA {"name":"job/secret"}')
            print("REPLICA_LOG_TAIL replica-0")
            print("worker secret failure")

    evidence_dir = module._persist_failure_evidence(
        Submitter(),
        "job/secret",
        "failed",
        poll_error="poll secret",
        root=tmp_path,
    )
    assert calls == ["job/secret"]
    for path in evidence_dir.iterdir():
        assert "secret" not in path.read_text(encoding="utf-8")
    metadata = json.loads((evidence_dir / "job_metadata.json").read_text())
    assert metadata["name"] == "job/[REDACTED]"
    summary = json.loads((evidence_dir / "failure_summary.json").read_text())
    assert summary["job_name"] == "job/[REDACTED]"
    assert summary["poll_error"] == "poll [REDACTED]"
