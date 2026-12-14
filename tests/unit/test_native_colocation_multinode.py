"""Exercise multi-node native replay with shared files, local HTTP servers and no platform client."""
import asyncio
from contextvars import ContextVar
import json
import os
import shutil
import subprocess
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
from aiohttp import web

from tests.comparison.calibration import check_groundtruth_run as checker
from tests.comparison.calibration import native_colocation_launcher as native
from tests.comparison.calibration import native_colocation_multinode as worker
from tests.fixtures.v028_gpu_devices import get_gpu_device
from tests.integration.v028_h800 import submit_t07, submit_t08
from tests.unit import test_native_colocation_launcher as fixtures
from tests.unit.test_submit_t07 import _make_staged_site


def read(path):
    return json.loads(path.read_text())


def plan(tmp, harness, nodes, ports=None, run_kind="smoke"):
    config, path = fixtures.make_config(tmp, harness, device="h200", layout=f"llama-8x-tp{nodes}",
                                        run_kind=run_kind, ports=ports)
    model = tmp / "model_config.json"
    shutil.copyfile(config["model_config"], model)
    config.update(coordination_timeout_s=60, model_config=str(model))
    if run_kind == "clean-repeats":
        config["client_processes"] = 2
        config["workload"]["repetitions"] = 3
    config["resources"].update(replica=nodes, gpus=8 * nodes)
    config["platform"].update(custom_resources=list(submit_t08.RDMA), envs={"DISTRIBUTED_JOB": "true"})
    engine = Path(config["engine_config"])
    fixtures.write_json(engine, read(engine) | {"host": "0.0.0.0"})
    fixtures.write_json(path, config)
    return path


def prepare(tmp, nodes, ports, monkeypatch, capsys, run_kind="smoke"):
    harness = fixtures.make_pinned_harness(tmp, monkeypatch)
    for name in native.MULTINODE_FILES:
        shutil.copyfile(fixtures.ROOT / name, harness / name)
    monkeypatch.setattr(submit_t07, "REPO_ROOT", harness)
    monkeypatch.setattr(submit_t07, "CLOUD_ROOT", tmp / "archive")
    monkeypatch.setattr(submit_t08, "RUNNER", harness / native.MULTINODE_FILES[0])
    def snapshot(root, extra):
        return dict(root=str(root), commit="offline", branch="fixture", dirty_paths=[], sha256={
            name: native.sha256_file(root / name) for name in native.RUN_CHECK_FILES + native.RUNNER_FILES + extra})

    def pinned(manifest, required):
        assert manifest["harness_sha256"] == snapshot(harness, native.MULTINODE_FILES)["sha256"]
        assert required <= manifest["harness_sha256"].keys()
        return manifest["harness_worktree"], manifest["harness_commit"]

    monkeypatch.setattr(native, "harness_identity", snapshot)
    monkeypatch.setattr(checker, "native_harness_pinned", pinned)
    monkeypatch.setattr(checker, "sys", SimpleNamespace(executable=os.environ["FRONTIER_PYTHON"]))
    monkeypatch.setitem(sys.modules, "check_groundtruth_run", checker)
    monkeypatch.setattr(submit_t07, "T07_STAGING_SOURCE", _make_staged_site(tmp / "staging"))
    monkeypatch.setitem(get_gpu_device("h200"), "artifact_root", str(tmp / "archive"))
    path = plan(harness / "outputs", harness, nodes, ports, run_kind)
    assert submit_t08.main(["--plan", str(path), "--device", "h200", "--dry-run"]) == 0
    submission = json.loads(capsys.readouterr().out)
    assert submission["prelaunch"]["status"] == "PASS"
    resources = submission["resources"]
    assert (resources["gpu"], resources["replica"], resources["preemptible"]) == (8, nodes, False)
    assert resources["custom_resources"] == ["mellanox.com/mlnx_rdma:1", "rdma/mlnx_shared:8"]
    assert resources["envs"]["DISTRIBUTED_JOB"] == "true" and resources["positive_tags"] == ["H200"]
    assert submission["spawn_tasks_arguments"] == dict(charged_group="step_main", use_image=True,
                                                      code_mount_point=str(harness))
    assert str(submit_t08.RUNNER) in submission["command"] and "runtime_check=True" in submission["command"]
    return read(path)


def fake_receipt(config, hosts):
    job = fixtures.FakePlatformClient(config["resources"]["image"], "node0", charged_group="step_main")
    task = job.job["spec"]["taskSpecs"]["default"]
    task["replicas"] = len(hosts)
    task["template"]["spec"]["containers"][0]["resources"]["limits"].update({"mellanox.com/mlnx_rdma": "1", "rdma/mlnx_shared": "8"})
    def get(**kw):
        if kw["plural"] != "replicas":
            return job.job
        rank = int(kw["name"])
        return {"status": job.replica["status"] | {"nodeName": f"node{rank}", "hostIP": hosts[rank]}}
    job.get_namespaced_custom_object = get
    job.get_rjob_infos = lambda name: {"default": [{"name": str(r)} for r in reversed(range(len(hosts)))]}
    return submit_t07.platform_terminal_receipt(job, job.job["metadata"]["name"])


@pytest.mark.parametrize("nodes,fault,rtt_fault,run_kind", [
    (2, False, None, "smoke"), (4, False, None, "smoke"),
    (4, True, "endpoint", "smoke"), (2, False, "write", "smoke"),
    pytest.param(4, False, None, "clean-repeats", id="clean-two-clients"),
])
def test_attached_replay(tmp_path, monkeypatch, capsys, nodes, fault, rtt_fault, run_kind):
    hosts = [f"127.0.0.{i+1}" for i in range(nodes)]
    monkeypatch.setenv("no_proxy", ",".join(hosts))
    per_node = 8 // nodes
    test_server = fixtures.TestServer
    listeners = []
    version_requests = []

    def server_on_node(app):
        index = len(listeners)
        rank, local_index = divmod(len(listeners), per_node)
        async def version(request):
            version_requests.append((index, request.transport))
            assert (run_dir / "run/replay_summary.json").is_file() and not stops
            if rtt_fault == "endpoint" and index == 7:
                return web.Response(status=503)
            return web.json_response({"version": "0.28.0"})

        app.router.add_get("/version", version)
        port = listeners[local_index].port if rank else 0
        server = test_server(app, host=hosts[rank], port=port)
        listeners.append(server)
        return server

    monkeypatch.setattr(fixtures, "TestServer", server_on_node)
    rank_context = ContextVar("rank")
    client_ranks, groups, stops = [], [], []
    gpu_ids = [str(i) for i in range(8)]
    monkeypatch.setattr(native, "device_ids", lambda cfg: gpu_ids)
    replay = native._load_replay(fixtures.ROOT)
    monkeypatch.setattr(native, "_load_replay", lambda path: replay)
    monkeypatch.setattr(replay, "check_vllm_runtime", lambda version: None)
    monkeypatch.setattr(replay.importlib.metadata, "version", fixtures.RUNTIME_VERSIONS.__getitem__)
    inventory = "".join(f"GPU {i}: NVIDIA H200 (UUID: fixture-{i})\n" for i in gpu_ids)
    monkeypatch.setattr(replay, "subprocess", SimpleNamespace(check_output=lambda *a, **k: inventory, Popen=subprocess.Popen))
    def spawn(command, *, env, **kwargs):
        groups.append((rank_context.get(), env["CUDA_VISIBLE_DEVICES"], command))
        return SimpleNamespace(poll=lambda: None)
    monkeypatch.setattr(worker, "subprocess", SimpleNamespace(Popen=spawn, STDOUT=-2))
    monkeypatch.setattr(replay, "stop_server", lambda *args: stops.append(rank_context.get()))
    client = replay.replay
    async def timed_client(*args, **kwargs):
        client_ranks.append(rank_context.get())
        return await client(*args, **kwargs)
    monkeypatch.setattr(replay, "replay", timed_client)
    if fault:
        def broken_launch(*args, **kwargs):
            raise OSError("injected launch validator failure")
        monkeypatch.setattr(replay, "validate_server_launch", broken_launch)
        def broken(*args, **kwargs):
            raise ValueError("injected metrics failure")
        monkeypatch.setattr(replay, "formal_metrics", broken)

    async def exercise():
        nonlocal run_dir
        servers, ports, received = await fixtures.start_fake_servers(8, 0.001)
        try:
            config = prepare(tmp_path, nodes, ports, monkeypatch, capsys, run_kind)
            [context] = read(Path(config["run_root"]) / "prepared_runs.json")["runs"]
            run_dir = Path(context["run_dir"])
            native.write_launcher_receipts([context], "ticket07-fake-rjob")
            if rtt_fault == "write":
                write = native.write_json
                def fail_rtt_write(path, *args, **kwargs):
                    if path == run_dir / "http_rtt.json":
                        raise OSError("injected RTT write failure")
                    return write(path, *args, **kwargs)
                monkeypatch.setattr(native, "write_json", fail_rtt_write)
            def run(rank):
                rank_context.set(rank)
                worker.run_node(config, (rank, f"node{rank}", hosts[rank]))
            await asyncio.gather(*(asyncio.to_thread(run, rank) for rank in reversed(range(nodes))))
            # The terminal API cannot return until the workload has finished.
            receipt = fake_receipt(config, hosts)
            [checked] = submit_t07.finalize_run(config, receipt["job"], receipt)
            assert read(run_dir / "platform_terminal_receipt.json") == receipt
            assert checked["result"]["status"] == ("FAIL" if fault else "PASS"), checked
            workload = config["workload"]
            repeats = workload["repetitions"]
            if run_kind == "clean-repeats":
                summary = read(run_dir / "run/replay_summary.json")
                assert summary["client_processes"] == 2
                drains = summary["canonical_repetitions"]["idle_boundaries"]
                assert len(drains) == 1 + 2 * repeats and all(d["verified"] for d in drains)
            phases_per_repeat = 2 if run_kind == "clean-repeats" else 1
            assert len(client_ranks) == phases_per_repeat * repeats and set(client_ranks) == {0}
            assert len(groups) == len(stops) == 8
            for rank in range(nodes):
                local = [ids.split(",") for r, ids, cmd in groups if r == rank]
                assert all(len(group) == nodes for group in local) and sum(local, []) == gpu_ids
            assert read(run_dir / "deployment.json")["endpoints"] == [
                f"http://{hosts[i // (8 // nodes)]}:{p}" for i, p in enumerate(ports)]
            rows = [json.loads(line) for line in (run_dir / "run/client_requests.jsonl").read_text().splitlines()]
            assert len(rows) == sum(received) == repeats * (workload["num_formal_requests"] + workload["num_warmup_requests"])
            assert all(r["status"] == "completed" for r in rows)
            assert all(r["server_index"] == r["frontier_request_id"] % 8 for r in rows)
            assert read(run_dir / "replay_finished.json")["returncode"] == (4 if fault else 0)
            archive = Path(config["cloud_output_path"]) / config["run_tag"] / run_dir.relative_to(context["case_dir"])
            status = "UNVERIFIED" if rtt_fault else "COMPLETE"
            assert read(archive / "replay_finished.json")["http_rtt"] == status
            assert [index for index, _ in version_requests] == list(range(8)) * 5
            assert len({transport for _, transport in version_requests}) == 8
            for index in range(8):
                assert len({transport for target, transport in version_requests if target == index}) == 1
            stdout = capsys.readouterr().out
            if rtt_fault:
                assert "NATIVE_COLOCATION_AUXILIARY_UNVERIFIED http_rtt" in stdout
            if rtt_fault == "write":
                assert not (archive / "http_rtt.json").exists() and "injected RTT write failure" in stdout
            else:
                rtt = read(archive / "http_rtt.json")
                assert rtt["client"] == dict(rank=0, node="node0", host=hosts[0])
                assert rtt["status"] == status and rtt["expected_samples_per_endpoint"] == 5
                assert len(rtt["targets"]) == 8
                for index, target in enumerate(rtt["targets"]):
                    rank = index // per_node
                    assert (target["rank"], target["node"], target["url"], target["locality"]) == (
                        rank, f"node{rank}", f"http://{hosts[rank]}:{ports[index]}/version",
                        "cross_node" if rank else "same_node")
                    samples = target["samples"]
                    assert [s["round"] for s in samples] == list(range(5))
                    assert [s["connections"] for s in samples] == [["new"]] + [["reused"]] * 4
                    if rtt_fault == "endpoint" and index == 7:
                        assert target["sample_count"] == 0 and all("503" in s["error"] for s in samples)
                    else:
                        assert target["sample_count"] == 5
                        assert all(s["end_ns"] - s["start_ns"] == s["rtt_ns"] > 0 for s in samples)
            if run_kind == "clean-repeats":
                # A replay using only one sender must not qualify for this two-sender submission.
                (run_dir / "run/replay_summary.json").write_text(json.dumps(summary | {"client_processes": 1}))
                changed = checker.check(Path(context["case_dir"]), context["run_tag"], "clean")
                assert changed["status"] == "FAIL"
                assert "client process count differs" in changed["checks"]["requests_and_replay"]
            if fault:
                errors = read(run_dir / "run/canonical_repetitions.json")["observation_errors"]
                assert sum("injected metrics failure" in e for e in errors) == 2
                assert sum("injected launch validator failure" in e for e in errors) == 8
        finally:
            for server in servers:
                await server.close()
    run_dir = None
    asyncio.run(exercise())


@pytest.mark.parametrize("fault", ["model", "server", "io"])
def test_native_failure_is_not_soft(tmp_path, monkeypatch, capsys, fault):
    config = prepare(tmp_path, 4, None, monkeypatch, capsys)
    case = Path(config["run_root"]) / config["run_tag"]
    if fault == "model":
        (case / "model/config.json").write_text("{}")
        expected, message = ValueError, "Prepared inputs changed"
    else:
        monkeypatch.setattr(native, "device_ids", lambda cfg: list(map(str, range(8))))
        replay = native._load_replay(fixtures.ROOT)
        monkeypatch.setattr(native, "_load_replay", lambda root: replay)
        monkeypatch.setattr(replay, "stop_server", lambda *a: None)
        monkeypatch.setattr(replay, "server_launch_record", lambda *args: {})
        dead = SimpleNamespace(poll=lambda: 17, returncode=17)
        monkeypatch.setattr(worker, "subprocess", SimpleNamespace(Popen=lambda *a, **k: dead, STDOUT=-2))
        expected, message = RuntimeError, "exited unexpectedly: 17"
        if fault == "io":
            def full(*args, **kwargs):
                raise OSError("disk full")
            monkeypatch.setattr(native, "write_json", full)
            expected, message = OSError, "disk full"
    with pytest.raises(expected, match=message):
        worker.run_node(config, (3, "node3", "10.1.0.4"))
    assert (case / "runs/groundtruth_clean" / config["run_tag"] / "node_03/failed").exists()


def test_rank_and_rendezvous_reject_mismatch(tmp_path, monkeypatch):
    env = dict(NODE_RANK="1", NODE_COUNT="2", PROC_PER_NODE="8", NODE_NAME="platform-node1")
    monkeypatch.setattr(worker.socket, "gethostbyname", lambda name: "10.10.0.2")
    assert worker.node_identity(env, 2) == (1, "platform-node1", "10.10.0.2")
    with pytest.raises(ValueError, match="Platform rank"):
        worker.node_identity(env, 4)
    nodes = [tmp_path / str(i) for i in range(2)]
    for rank, node in enumerate(nodes):
        native.write_json(node / "servers.json", dict(rank=rank, host="10.1.0.1", node=f"node{rank}", ports=[8000]*4))
    with pytest.raises(ValueError, match="same host"):
        worker.attached_deployment(nodes, 4)


def test_sizing_replays_each_prepared_rate_on_every_node(tmp_path, monkeypatch, capsys):
    config = prepare(tmp_path, 4, None, monkeypatch, capsys, run_kind="sizing")
    contexts = read(Path(config["run_root"]) / "prepared_runs.json")["runs"]
    seen = []
    monkeypatch.setattr(worker, "run_case", lambda cfg, identity, row: seen.append((identity[0], row["qps"])))
    for rank in range(4):
        worker.run_node(config, (rank, f"node{rank}", f"10.0.0.{rank+1}"))
    assert seen == [(rank, qps) for rank in range(4) for qps in [50.0, 100.0]]
    for row in contexts:
        manifest = read(Path(row["manifest_path"]))
        assert manifest["collection_policy"]["servers"] == 8
        assert set(native.MULTINODE_FILES) <= manifest["harness_sha256"].keys()
