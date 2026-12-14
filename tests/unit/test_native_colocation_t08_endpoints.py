"""T08 CPU endpoint/launch acceptance and platform node/IP binding."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from tests.comparison.calibration import colocation_replay
from tests.comparison.dp_placement_pp import vllm_replay
from tests.unit.test_native_colocation_replay import engine_config, make_model_dir, make_trace, write_json
from tests.unit.test_native_colocation_run_check import make_case, pinned_harness, run_check

ENDPOINT_HOSTS = ("10.31.0.11", "10.31.0.12")


@pytest.mark.parametrize("fault,failed_check", [
    (None, None),
    ("missing_launch", "harness_pinned_and_client_rows"),
    ("extra_launch", "harness_pinned_and_client_rows"),
    ("node", "terminal_status"),
    ("platform_host_ip", "terminal_status"),
    ("missing_host_ip", "terminal_status"),
    ("swap", "terminal_status"),
    ("endpoint", "harness_pinned_and_client_rows"),
    ("endpoint_ip", "harness_pinned_and_client_rows"),
    ("host", "server_launch_records"),
    ("index", "harness_pinned_and_client_rows"),
    ("engine_hash", "harness_pinned_and_client_rows"),
    ("command", "harness_pinned_and_client_rows"),
    ("environment", "harness_pinned_and_client_rows"),
    ("bind_host", "harness_pinned_and_client_rows"),
])
def test_two_node_run_check(tmp_path, pinned_harness, monkeypatch, fault, failed_check):
    fixture = make_case(
        tmp_path / "case", pinned_harness,
        missing_launch_index=1 if fault == "missing_launch" else None,
        endpoint_hosts=("127.0.0.1", ENDPOINT_HOSTS[1]) if fault == "bind_host" else ENDPOINT_HOSTS,
        bind_host="127.0.0.1" if fault == "bind_host" else "0.0.0.0",
    )
    launch_path = fixture["run_dir"] / "run/server_01/launch.json"
    if fault == "extra_launch":
        write_json(
            fixture["run_dir"] / "run/server_02/launch.json",
            json.loads(launch_path.read_text()),
        )
    elif fault == "swap":
        for index, node in ((0, "node1"), (1, "node0")):
            path = fixture["run_dir"] / f"run/server_{index:02d}/launch.json"
            launch = json.loads(path.read_text())
            launch["node"] = node
            write_json(path, launch)
    if fault not in {"missing_launch", "extra_launch", "swap"}:
        launch = json.loads(launch_path.read_text())
    if fault == "node":
        launch["node"] = "unexpected-node"
    elif fault in {"platform_host_ip", "missing_host_ip"}:
        receipt_path = fixture["run_dir"] / "platform_terminal_receipt.json"
        receipt = json.loads(receipt_path.read_text())
        if fault == "platform_host_ip":
            receipt["replicas"][1]["host_ip"] = "10.31.0.99"
        else:
            receipt["replicas"][1].pop("host_ip")
        write_json(receipt_path, receipt)
    elif fault == "endpoint":
        launch["endpoint"] = "http://10.31.0.99:8001"
    elif fault == "endpoint_ip":
        launch["endpoint"] = "http://10.31.0.99:8001"
        launch["host"] = "10.31.0.99"
    elif fault == "host":
        launch["host"] = ENDPOINT_HOSTS[0]
    elif fault == "index":
        launch["index"] = 0
    elif fault == "engine_hash":
        launch["engine_config_sha256"] = "0" * 64
    elif fault == "command":
        launch["server_command"][launch["server_command"].index("--host") + 1] = ENDPOINT_HOSTS[1]
    elif fault == "environment":
        launch["server_env_set"]["CUDA_VISIBLE_DEVICES"] = "1"
    if fault not in {"missing_launch", "extra_launch", "swap"}:
        write_json(launch_path, launch)

    _, result = run_check(fixture, monkeypatch)
    assert result["status"] == ("PASS" if fault is None else "FAIL"), result["checks"]
    if failed_check:
        assert result["checks"][failed_check].startswith("FAIL"), result["checks"]
    if fault == "missing_launch":
        assert "server_01" in result["checks"][failed_check], result["checks"]
    elif fault == "extra_launch":
        evidence = result["checks"][failed_check]
        assert "server_02" in evidence and "unexpected" in evidence, result["checks"]
    elif fault in {"endpoint", "endpoint_ip", "index", "engine_hash", "command", "environment", "host", "bind_host"}:
        assert "server 1" in result["checks"]["server_launch_records"]
        assert "server_01" in result["checks"]["harness_pinned_and_client_rows"]


@pytest.mark.parametrize("fault", [
    None, "missing", "malformed", "endpoint", "endpoint_ip", "host", "node", "index", "engine_hash", "command", "environment", "bind_host",
])
def test_attached_replay_checks_launch_before_http(tmp_path, monkeypatch, fault):
    engine = engine_config() | {"host": "127.0.0.1" if fault == "bind_host" else "0.0.0.0"}
    engine_path = tmp_path / "engine.json"
    write_json(engine_path, engine)
    engine_hash = hashlib.sha256(engine_path.read_bytes()).hexdigest()
    model = make_model_dir(tmp_path / "model", "LlamaForCausalLM")
    trace = make_trace(tmp_path / "trace", repetitions=1)
    output = tmp_path / "replay"
    endpoint_hosts = ("127.0.0.1", ENDPOINT_HOSTS[1]) if fault == "bind_host" else ENDPOINT_HOSTS
    endpoints = [f"http://{host}:8000" for host in endpoint_hosts]
    sources = []
    versions = {"vllm": "0.28.0", "torch": "2.13.0+cu130", "triton": "3.7.1",
                "flashinfer-python": "0.6.16.post3"}
    monkeypatch.setattr(colocation_replay.importlib.metadata, "version", versions.__getitem__)
    monkeypatch.setattr(colocation_replay.subprocess, "check_output",
                        lambda *args, **kwargs: "GPU 0: NVIDIA H200 (UUID: synthetic)\n")
    for index, endpoint in enumerate(endpoints):
        _, env_set = vllm_replay.server_env("clean", engine, tmp_path / f"node{index}", {})
        launch = colocation_replay.server_launch_record(
            index, endpoint, urlsplit(endpoint).hostname, f"node{index}", ["0"],
            vllm_replay.server_command(engine, model, 8000),
            env_set | {"CUDA_VISIBLE_DEVICES": "0"}, engine_hash)
        if index == 1:
            if fault == "endpoint":
                launch["endpoint"] = "http://10.31.0.99:8000"
            elif fault == "endpoint_ip":
                launch["endpoint"] = "http://10.31.0.99:8000"
                launch["host"] = "10.31.0.99"
            elif fault == "host":
                launch["host"] = "10.31.0.99"
            elif fault == "node":
                launch["node"] = ""
            elif fault == "index":
                launch["index"] = 0
            elif fault == "engine_hash":
                launch["engine_config_sha256"] = "0" * 64
            elif fault == "command":
                launch["server_command"][launch["server_command"].index("--host") + 1] = ENDPOINT_HOSTS[1]
            elif fault == "environment":
                launch["server_env_set"]["CUDA_VISIBLE_DEVICES"] = "1"
        source = tmp_path / f"node{index}.json"
        if index == 1 and fault == "missing":
            sources.append(str(source))
            continue
        if index == 1 and fault == "malformed":
            source.write_text("{ malformed json", encoding="utf-8")
        else:
            write_json(source, launch)
        sources.append(str(source))
    deployment = tmp_path / "deployment.json"
    write_json(deployment, {"endpoints": endpoints, "launch_records": sources})
    contacted = []
    monkeypatch.setattr(colocation_replay, "check_vllm_runtime", lambda version: None)

    def ready(process, port, timeout, *, host):
        contacted.append(host)
        return 0.1

    async def replay(*args, **kwargs):
        assert args[2] == endpoints
        return {"client_workload_verified": True}, []

    monkeypatch.setattr(colocation_replay, "wait_until_ready", ready)
    monkeypatch.setattr(colocation_replay, "replay_repetitions", replay)
    args = ["--engine-config", str(engine_path), "--model-dir", str(model),
            "--trace-dir", str(trace), "--deployment-config", str(deployment),
            "--output-dir", str(output)]
    if fault:
        expected = {
            "missing": r"server 1: FileNotFoundError",
            "malformed": r"server 1: JSONDecodeError",
            "endpoint": r"server 1: .*endpoint differs",
            "endpoint_ip": r"server 1: .*endpoint differs",
            "host": r"server 1: .*Invalid native server launch endpoint or node identity",
            "node": r"server 1: .*Invalid native server launch endpoint or node identity",
            "index": r"server 1: .*index differs",
            "engine_hash": r"server 1: .*engine configuration hash differs",
            "command": r"server 1: .*command/environment differs",
            "environment": r"server 1: .*command/environment differs",
            "bind_host": r"server 1: .*bind host does not serve",
        }[fault]
        with pytest.raises(ValueError, match=expected):
            colocation_replay.main(args)
        assert contacted == []
    else:
        assert colocation_replay.main(args) == 0
        assert contacted == list(ENDPOINT_HOSTS)
        for index, source in enumerate(sources):
            assert (output / f"run/server_{index:02d}/launch.json").read_bytes() == Path(source).read_bytes()
