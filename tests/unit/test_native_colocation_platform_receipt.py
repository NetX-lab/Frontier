"""Offline checks of native co-location submission and Replica receipts."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

from tests.comparison.calibration import check_groundtruth_run
from tests.integration.v028_h800 import submit_t07
from tests.fixtures.v028_gpu_devices import experiment_id

IMAGE = submit_t07.launcher.V028_IMAGE
JOB_NAME = "exp-1205-162539-888466"
REPLICA_NAME = f"{JOB_NAME}-cfcd2084"
NODE = "gpu-h200-1192.lgcm.sh.istep.fun"


class ReplicaClient:
    """Serve the camelCase CustomObject shape retained by the H200 smoke."""

    group = "rjob.brainpp.cn"
    version = "v1alpha1"
    namespace = "fixture"
    plural = "rjobs"

    def __init__(self):
        self.api = self
        self.calls = []
        self.job = {
            "metadata": {
                "name": JOB_NAME,
                "labels": {
                    "kubebrain.brainpp.cn/creator": "i-fengyicheng",
                    "quotagroup.brainpp.cn/quotagroup": "step_main",
                },
            },
            "spec": {"taskSpecs": {"default": {
                "replicas": 1,
                "template": {"spec": {"containers": [
                    {"resources": {"limits": {"nvidia.com/gpu": "8"}}},
                ]}},
            }}},
            "status": {"phase": "Succeeded", "finishTime": "2026-12-05T08:26:30Z"},
        }
        self.replica = {
            "apiVersion": "rjob.brainpp.cn/v1alpha1",
            "kind": "Replica",
            "metadata": {"name": REPLICA_NAME},
            "status": {
                "nodeName": NODE,
                "hostIP": "10.204.4.99",
                "phase": "Succeeded",
                "containerStatuses": [{
                    "name": "default",
                    "imageID": f"docker-pullable://{IMAGE}",
                    "restartCount": 0,
                    "lastState": {},
                    "state": {"terminated": {
                        "exitCode": 0,
                        "reason": "Completed",
                        "startedAt": "2026-12-05T08:26:02Z",
                        "finishedAt": "2026-12-05T08:26:29Z",
                        "containerID": "containerd://fixture-container",
                    }},
                }],
            },
        }
        self.rows = {
            "default": [{"name": REPLICA_NAME}],
            "auxiliary": [{"name": "unrelated-auxiliary-replica"}],
        }

    def get_rjob_infos(self, job_name):
        assert job_name == JOB_NAME
        self.calls.append(("infos", job_name))
        return deepcopy(self.rows)

    def get_namespaced_custom_object(self, **kwargs):
        assert kwargs == {
            "group": self.group, "version": self.version,
            "namespace": self.namespace, "plural": kwargs["plural"],
            "name": kwargs["name"], "_request_timeout": 40,
        }
        self.calls.append((kwargs["plural"], kwargs["name"]))
        if kwargs["plural"] == "rjobs":
            assert kwargs["name"] == JOB_NAME
            return deepcopy(self.job)
        assert kwargs["plural"] == "replicas"
        assert kwargs["name"] == REPLICA_NAME
        return deepcopy(self.replica)


class MultiReplicaClient(ReplicaClient):
    """Expose two default replicas so receipt fields remain independently bound."""

    def __init__(self):
        super().__init__()
        second_name = f"{JOB_NAME}-second"
        self.second_replica = deepcopy(self.replica)
        self.second_replica["metadata"]["name"] = second_name
        self.second_replica["status"]["nodeName"] = "gpu-h200-1193.lgcm.sh.istep.fun"
        self.second_replica["status"]["hostIP"] = "10.204.4.100"
        self.rows["default"] = [{"name": REPLICA_NAME}, {"name": second_name}]

    def get_namespaced_custom_object(self, **kwargs):
        if kwargs.get("plural") == "replicas" and kwargs.get("name") == self.second_replica["metadata"]["name"]:
            self.calls.append((kwargs["plural"], kwargs["name"]))
            return deepcopy(self.second_replica)
        return super().get_namespaced_custom_object(**kwargs)


def prepared_context(tmp_path):
    case_dir = tmp_path / "case"
    run_dir = case_dir / "runs/groundtruth_clean/receipt-test"
    manifest_path = run_dir / "run_manifest.json"
    manifest = {
        "run_generation": "offline-receipt-test",
        "written_before_launch_utc": "2026-12-05T08:25:00Z",
        "execution_config": "inputs/native_config.json",
        "inputs_sha256": {
            "inputs/native_config.json": "offline-execution-digest",
            "inputs/submission.json": "offline-submission-digest",
        },
        "resources": {"image": IMAGE, "charged_group": "step_main", "replica": 1, "gpu": 8},
    }
    submit_t07.launcher.write_json(manifest_path, manifest)
    context = {
        "case_dir": str(case_dir), "run_dir": str(run_dir),
        "manifest_path": str(manifest_path), "run_tag": "receipt-test",
    }
    return context, manifest


def check_receipt(tmp_path, receipt):
    context, manifest = prepared_context(tmp_path)
    submit_t07.launcher.write_launcher_receipts([context], JOB_NAME)
    submit_t07.launcher.write_terminal_receipts([context], receipt)
    return check_groundtruth_run.native_platform(
        Path(context["manifest_path"]), manifest,
        lambda path: json.loads(path.read_text()), {NODE},
    )


def test_replica_receipt_preserves_each_default_replica_host_ip():
    client = MultiReplicaClient()
    receipt = submit_t07.platform_terminal_receipt(client, JOB_NAME)
    assert [(row["node"], row["host_ip"]) for row in receipt["replicas"]] == [
        (NODE, "10.204.4.99"),
        ("gpu-h200-1193.lgcm.sh.istep.fun", "10.204.4.100"),
    ]


def test_replica_receipt_uses_exact_job_default_tasks_and_passes_native_check(tmp_path):
    client = ReplicaClient()
    receipt = submit_t07.platform_terminal_receipt(client, JOB_NAME)
    assert client.calls == [
        ("rjobs", JOB_NAME), ("infos", JOB_NAME), ("replicas", REPLICA_NAME),
    ]
    assert receipt["replicas"][0]["node"] == NODE
    assert receipt["replicas"][0]["host_ip"] == "10.204.4.99"
    container = receipt["replicas"][0]["containers"][0]
    assert container["imageID"] == IMAGE
    assert container["state"] == client.replica["status"]["containerStatuses"][0]["state"]
    assert check_receipt(tmp_path, receipt)[0] is True


@pytest.mark.parametrize("failure", ["job", "replica", "exit", "restart", "image", "waiting"])
def test_replica_receipt_preserves_failures_for_native_check(tmp_path, failure):
    client = ReplicaClient()
    container = client.replica["status"]["containerStatuses"][0]
    if failure == "job":
        client.job["status"]["phase"] = "Failed"
    elif failure == "replica":
        client.replica["status"]["phase"] = "Failed"
    elif failure == "exit":
        container["state"]["terminated"].update(exitCode=137, reason="OOMKilled")
    elif failure == "restart":
        container["restartCount"] = 2
        container["lastState"] = {"terminated": {"exitCode": 137, "reason": "OOMKilled"}}
    elif failure == "image":
        container["imageID"] = "docker-pullable://other-image@sha256:incorrect"
    else:
        container["state"] = {"waiting": {"reason": "CrashLoopBackOff"}}
    receipt = submit_t07.platform_terminal_receipt(client, JOB_NAME)
    observed = receipt["replicas"][0]["containers"][0]
    assert observed["state"] == container["state"]
    assert observed["lastState"] == container["lastState"]
    assert observed["restartCount"] == container["restartCount"]
    assert receipt["status"] == client.job["status"]
    assert receipt["replicas"][0]["phase"] == client.replica["status"]["phase"]
    with pytest.raises((ValueError, KeyError)):
        check_receipt(tmp_path, receipt)


def test_missing_default_replicas_does_not_admit_auxiliary_tasks(tmp_path):
    client = ReplicaClient()
    del client.rows["default"]
    receipt = submit_t07.platform_terminal_receipt(client, JOB_NAME)
    assert receipt["replicas"] == []
    assert client.calls == [("rjobs", JOB_NAME), ("infos", JOB_NAME)]
    with pytest.raises(ValueError, match="Platform terminal status"):
        check_receipt(tmp_path, receipt)


def test_missing_finish_time_is_not_suppressed():
    client = ReplicaClient()
    del client.job["status"]["finishTime"]
    with pytest.raises(ValueError, match="status.finishTime"):
        submit_t07.platform_terminal_receipt(client, JOB_NAME)


def test_replica_api_error_is_not_suppressed(monkeypatch):
    client = ReplicaClient()
    read = client.get_namespaced_custom_object

    def fail_replica(**kwargs):
        if kwargs["plural"] == "replicas":
            raise PermissionError("offline Replica read denied")
        return read(**kwargs)

    monkeypatch.setattr(client, "get_namespaced_custom_object", fail_replica)
    with pytest.raises(PermissionError, match="Replica read denied"):
        submit_t07.platform_terminal_receipt(client, JOB_NAME)


@pytest.fixture
def mounted_config(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(submit_t07, "REPO_ROOT", repo)
    plan = repo / "outputs/plan.json"
    config = {
        "harness_worktree": str(repo),
        "run_root": str(repo / "outputs/runs"),
        "cloud_output_path": str(submit_t07.CLOUD_ROOT / "offline-test"),
        "model_config": str(repo / "data/model.json"),
        "engine_config": str(repo / "outputs/engine.json"),
    }
    for path in (plan, Path(config["model_config"]), Path(config["engine_config"])):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")
    return config, plan


def test_submission_paths_accept_mounted_inputs(mounted_config):
    config, plan = mounted_config
    submit_t07.check_submission_paths(config, plan)
    assert Path(config["run_root"]).is_dir()


@pytest.mark.parametrize("field", ["harness_worktree", "model_config", "engine_config"])
@pytest.mark.parametrize("symlink", [False, True])
def test_submission_paths_reject_unmounted_inputs(tmp_path, mounted_config, field, symlink):
    config, plan = mounted_config
    external = tmp_path / "outside-mount"
    if field == "harness_worktree":
        external.mkdir()
    else:
        external.write_text("{}")
    if symlink:
        link = submit_t07.REPO_ROOT / "external-link"
        link.symlink_to(external, target_is_directory=external.is_dir())
        config[field] = str(link)
    else:
        config[field] = str(external)
    with pytest.raises(ValueError, match=field):
        submit_t07.check_submission_paths(config, plan)
    assert not Path(config["run_root"]).exists()


@pytest.mark.parametrize("terminal_read_fails", [False, True])
@pytest.mark.parametrize("wait_fails", [False, True])
def test_submit_binds_receipt_before_sdk_wait_and_preserves_failure(
        tmp_path, monkeypatch, mounted_config, capsys, terminal_read_fails, wait_fails):
    config, plan = mounted_config
    context, _ = prepared_context(tmp_path)
    config.update(run_tag="offline-test", device="h200",
                  experiment_id=experiment_id("h200", "offline-test"),
                  resources={"charged_group": "step_main"})
    monkeypatch.setenv("STEPMIND_BACKEND", "rjob")
    monkeypatch.setenv("BRAINPP_ACCESS_KEY", "offline-test")
    monkeypatch.setenv("BRAINPP_SECRET_KEY", "offline-test")
    monkeypatch.setenv("EXP_ID", "offline-test")
    monkeypatch.chdir(submit_t07.REPO_ROOT)
    monkeypatch.setattr(submit_t07, "prepare_and_check", lambda config, config_path=None: (
        [context], {"phase": "pre-launch", "status": "PASS"}))
    monkeypatch.setattr(submit_t07, "resource_arguments", lambda *args: {"resolved_command": "offline"})
    for name in ("steptron", "steptron.exp", "steptron.exp.base_exp",
                 "steptron.utils", "steptron.utils.stepmind", "steptron.utils.stepmind_control"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules["steptron.exp.base_exp"].ResourceConfig = SimpleNamespace
    stepmind = sys.modules["steptron.utils.stepmind"]
    stepmind.get_rjob_client = ReplicaClient
    receipt_path = Path(context["run_dir"]) / "launcher_receipt.json"
    initial_receipt, events = [], []
    wait_error = RuntimeError("SDK workers.wait reported the exact job failed")

    def wait():
        events.append("wait")
        assert json.loads(receipt_path.read_text())["rjob_name"] == JOB_NAME
        initial_receipt.append(receipt_path.read_bytes())
        if wait_fails:
            raise wait_error

    workers = SimpleNamespace(rjob=SimpleNamespace(meta=SimpleNamespace(name=JOB_NAME)), wait=wait)

    class Backend:
        def submit(self, *args, **kwargs):
            events.append("backend_submit")
            return workers

    original_submit = Backend.submit
    sys.modules["steptron.utils.stepmind_control"].RJobBackend = Backend

    def spawn(*args, **kwargs):
        # Match the real RJob SDK: submit, synchronous wait (which may raise), then return.
        events.append("spawn")
        actual = Backend().submit(*args, **kwargs)
        actual.wait()
        events.append("spawn_return")
        return actual

    stepmind.spawn_tasks = spawn
    original_read = submit_t07.platform_terminal_receipt

    def terminal_read(client, job_name):
        events.append("terminal")
        assert job_name == JOB_NAME
        assert Backend.submit is original_submit
        assert receipt_path.read_bytes() == initial_receipt[0]
        if wait_fails:
            client.job["status"]["phase"] = "Failed"
            client.replica["status"]["phase"] = "Failed"
            client.replica["status"]["containerStatuses"][0]["state"]["terminated"]["exitCode"] = 1
        if terminal_read_fails:
            del client.job["status"]["finishTime"]
        return original_read(client, job_name)

    monkeypatch.setattr(submit_t07, "platform_terminal_receipt", terminal_read)
    submit_t07.launcher.write_json(Path(config["run_root"]) / "prepared_runs.json", {"runs": [context]})
    checker = ModuleType("check_groundtruth_run")
    checker.check_and_write_status = lambda *args: {"status": "FAIL" if wait_fails else "PASS"}
    monkeypatch.setitem(sys.modules, "check_groundtruth_run", checker)
    if wait_fails:
        with pytest.raises(RuntimeError) as raised:
            submit_t07.submit(config, plan)
        assert raised.value is wait_error
    elif terminal_read_fails:
        with pytest.raises(ValueError, match="status.finishTime"):
            submit_t07.submit(config, plan)
    else:
        assert submit_t07.submit(config, plan) == 0
    assert Backend.submit is original_submit
    assert events == ["spawn", "backend_submit", "wait"] + ([] if wait_fails else ["spawn_return"]) + ["terminal"]
    if not terminal_read_fails:
        terminal = json.loads((receipt_path.parent / "platform_terminal_receipt.json").read_text())
        assert terminal["job"] == JOB_NAME
        assert terminal["status"]["phase"] == ("Failed" if wait_fails else "Succeeded")
        assert json.loads((receipt_path.parent / "run_check.json").read_text())["status"] == (
            "FAIL" if wait_fails else "PASS")
    elif wait_fails:
        assert "TERMINAL_EVIDENCE_ERROR" in capsys.readouterr().err
    assert receipt_path.read_bytes() == initial_receipt[0]
