"""CPU tests for the one-node native vLLM 0.28.0 launcher."""

from __future__ import annotations

import asyncio
import builtins
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from tests.comparison.calibration import check_groundtruth_run
from tests.comparison.calibration import native_colocation_launcher as launcher
from tests.comparison.dp_placement_pp import vllm_replay
from tests.comparison.e2e_gate.admission import client_reference
from tests.integration.v028_h800 import submit_t07
from tests.fixtures.v028_gpu_devices import get_gpu_device

ROOT = Path(__file__).resolve().parents[2]
MODEL_CONFIGS = {
    "llama3.1-8b": ROOT / "data/config/models/llama3.1-8b.json",
    "qwen3-a3b-30b-moe": ROOT / "data/config/models/qwen3-a3b-30b-moe.json",
}
RUNTIME_VERSIONS = {
    "vllm": "0.28.0",
    "torch": "2.13.0+cu130",
    "triton": "3.7.1",
    "flashinfer-python": "0.6.16.post3",
}


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def make_engine(model: str, tp: int, ep: int) -> dict:
    return {
        "vllm_version": "0.28.0",
        "native_reference": {
            "source_sha": vllm_replay.V028_SOURCE,
            "instrumentation_sha": "0123456789abcdef0123456789abcdef01234567",
            "image": vllm_replay.V028_IMAGE,
        },
        "load_format": "dummy",
        "skip_tokenizer_init": True,
        "moe_uniform_routing": False,
        "enable_return_routed_experts": False,
        "tensor_parallel_size": tp,
        "pipeline_parallel_size": 1,
        "data_parallel_size": 1,
        "enable_expert_parallel": ep > 1,
        "enforce_eager": False,
        "enable_chunked_prefill": True,
        "enable_prefix_caching": False,
        "block_size": 16,
        "dtype": "bfloat16",
        "max_num_batched_tokens": 8192,
        "max_num_seqs": 32,
        "max_model_len": 8192,
        "gpu_memory_utilization": 0.9,
        "seed": 1,
    }


def make_config(
    root: Path,
    harness: Path,
    *,
    device: str = "h800",
    model: str = "llama3.1-8b",
    layout: str = "llama-8x-tp1",
    run_kind: str = "clean-repeats",
    qps_values: list[float] | None = None,
    ports: list[int] | None = None,
    minimum_delivery_fraction: float = 0.5,
) -> tuple[dict, Path]:
    if qps_values is None:
        qps_values = [50.0, 100.0] if run_kind == "sizing" else [50.0]
    engine_path = root / "source_engine.json"
    topology = launcher.LAYOUTS[model][layout]
    write_json(engine_path, make_engine(
        model, topology["tensor_parallel_size"], topology["expert_parallel_size"]))
    config = {
        "schema": launcher.SCHEMA,
        "model": model,
        "layout": layout,
        "run_kind": run_kind,
        "run_tag": f"{model}-{layout}-{run_kind}",
        "case_id": f"ticket07-{model}-{layout}",
        "run_generation": f"fixture-{model}-{layout}-{run_kind}",
        "authorization": "CPU-only ticket 07 fixture",
        "harness_worktree": str(harness.resolve()),
        "run_root": str((root / "runs").resolve()),
        "cloud_output_path": str((root / "cloud" / "frontier_v028_h800").resolve()),
        "model_config": str(MODEL_CONFIGS[model].resolve()),
        "engine_config": str(engine_path.resolve()),
        "resources": {
            "image": vllm_replay.V028_IMAGE,
            "gpus": 8,
            "gpu": 8,
            "gpu_type": "H800",
            "replica": 1,
            "charged_group": "codesign",
            "cpu": 32,
            "mem_gb": 256,
        },
        "platform": {
            "positive_tags": ["H800"],
            "extra_requirements": [],
            "mounts": [submit_t07.CLOUD_VOLUME],
            "custom_resources": [],
            "envs": {"DISTRIBUTED_JOB": "false"},
            "preemptible": False,
            "task_specs": {"default": {"is_critical": True}},
        },
        "workload": {
            "seed": 20261204,
            "num_formal_requests": 8,
            "num_warmup_requests": 25,
            "warmup_prompt_length_classes": [
                {"min": 512, "max": 1024, "max_inclusive": False},
                {"min": 1024, "max": 2048, "max_inclusive": False},
                {"min": 2048, "max": 4096, "max_inclusive": True},
            ],
            "warmup_server_stride": 8,
            "prompt_min_tokens": 512,
            "prompt_max_tokens": 4096,
            "output_min_tokens": 128,
            "output_max_tokens": 1024,
            "repetitions": 2,
            "qps_values": qps_values,
            "minimum_delivery_fraction": minimum_delivery_fraction,
        },
    }
    if ports is not None:
        config["ports"] = ports
    if model == "llama3.1-8b" and layout == "llama-8x-tp1":
        config["device_ids"] = [str(index) for index in range(8)]
    config = launcher.resolve_job_config(config, device)
    config_path = root / "plan.json"
    write_json(config_path, config)
    return config, config_path


def make_pinned_harness(root: Path, monkeypatch) -> Path:
    """Snapshot current source; mock only Git identity for this offline replay test."""
    harness = root / "harness"
    shutil.copytree(ROOT / "tests/comparison", harness / "tests/comparison")
    for name in launcher.RUNNER_FILES:
        target = harness / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    hashes = {name: launcher.sha256_file(harness / name)
              for name in launcher.RUN_CHECK_FILES + launcher.RUNNER_FILES}
    identity = {"root": str(harness), "commit": "offline-source-snapshot",
                "branch": "offline-fixture", "dirty_paths": [], "sha256": hashes}

    def snapshot_identity(path):
        assert path.resolve() == harness.resolve()
        if any(launcher.sha256_file(harness / name) != digest for name, digest in hashes.items()):
            raise ValueError("Harness tree is dirty relative to the offline source snapshot")
        return identity

    def pinned(manifest, required):
        actual = snapshot_identity(Path(manifest["harness_worktree"]))
        assert required <= hashes.keys()
        assert manifest["harness_sha256"] == actual["sha256"]
        assert manifest["harness_commit"] == actual["commit"]
        return str(harness), actual["commit"]

    monkeypatch.setattr(launcher, "harness_identity", snapshot_identity)
    monkeypatch.setattr(check_groundtruth_run, "native_harness_pinned", pinned)
    return harness


def make_mounted_config(tmp_path, monkeypatch, **options):
    """Build a plan inside a scratch copy of the submit host's mounted layout."""
    harness = make_pinned_harness(tmp_path, monkeypatch)
    monkeypatch.setattr(submit_t07, "REPO_ROOT", harness)
    config, plan = make_config(harness / "outputs", harness, **options)
    source = Path(config["model_config"])
    mounted = harness / source.relative_to(ROOT)
    mounted.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, mounted)
    config["model_config"] = str(mounted)
    write_json(plan, config)
    return config, plan


@pytest.mark.parametrize(("model", "layout", "servers", "tp", "ep"), [
    ("llama3.1-8b", "llama-8x-tp1", 8, 1, 1),
    ("llama3.1-8b", "llama-4x-tp2", 4, 2, 1),
    ("llama3.1-8b", "llama-2x-tp4", 2, 4, 1),
    ("qwen3-a3b-30b-moe", "qwen3-4x-tp2-ep2", 4, 2, 2),
    ("qwen3-a3b-30b-moe", "qwen3-2x-tp4-ep4", 2, 4, 4),
    ("qwen3-a3b-30b-moe", "qwen3-1x-tp8-ep8", 1, 8, 8),
])
@pytest.mark.parametrize("run_kind", ["sizing", "clean-repeats"])
@pytest.mark.parametrize("device", ["h200", "h800"])
def test_submitter_dry_run_lists_named_layout_without_stepmind(
        tmp_path, monkeypatch, capsys, model, layout, servers, tp, ep, run_kind, device):
    from tests.unit.test_submit_t07 import _make_staged_site

    staged = _make_staged_site(tmp_path / "staging")
    monkeypatch.setattr(submit_t07, "T07_STAGING_SOURCE", staged)
    monkeypatch.setattr(submit_t07, "T07_STAGING_SOURCE_LABEL", "fixture-staging-v1")
    monkeypatch.setattr(check_groundtruth_run, "sys", SimpleNamespace(
        executable=os.environ.get("FRONTIER_PYTHON", sys.executable)))
    qps = [50.0, 100.0] if run_kind == "sizing" else [50.0]
    config, config_path = make_mounted_config(
        tmp_path, monkeypatch, model=model, layout=layout,
        run_kind=run_kind, qps_values=qps, device=device)
    original_import = builtins.__import__

    def reject_platform_import(name, *args, **kwargs):
        if name.split(".", 1)[0] in {"steptron", "brainpp"}:
            raise AssertionError(f"dry-run imported platform package {name}")
        return original_import(name, *args, **kwargs)

    def reject_platform_call(*args, **kwargs):
        raise AssertionError("dry-run reached a platform call")

    monkeypatch.setattr(builtins, "__import__", reject_platform_import)
    monkeypatch.setattr(submit_t07, "submit", reject_platform_call)
    assert submit_t07.main(["--plan", str(config_path), "--device", device, "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)

    assert plan["mode"] == "dry-run"
    assert plan["prelaunch"]["status"] == "PASS", plan["prelaunch"]
    assert all(row["phase"] == "pre-launch" for row in plan["prelaunch"]["runs"])
    assert (plan["model"], plan["layout"], plan["run_kind"]) == (model, layout, run_kind)
    assert plan["pinned_image"] == vllm_replay.V028_IMAGE
    assert plan["resources"]["gpu"] == 8
    assert plan["resources"]["replica"] == 1
    assert plan["mounts"] == [submit_t07.CLOUD_VOLUME]
    selected = get_gpu_device(device)
    assert plan["device"] == device
    assert plan["resources"]["positive_tags"] == [selected["platform_tag"]]
    assert plan["cloud_output_path"] == str(Path(selected["artifact_root"]) / config["run_tag"])
    assert plan["experiment_id"] == f"{selected['experiment_id_prefix']}-{config['run_tag']}"
    assert plan["spawn_tasks_arguments"]["charged_group"] == selected["charged_group"]
    assert f"--device {device}" in plan["command"]
    assert plan["spawn_tasks_arguments"]["use_image"] is True
    assert plan["run_tags"]
    assert plan["workload"]["qps_values"] == qps
    assert f"--config {config_path}" in plan["command"]
    assert "native_colocation_launcher.py" in plan["command"]
    assert launcher.LAYOUTS[model][layout] == {
        "servers": servers, "tensor_parallel_size": tp, "expert_parallel_size": ep}


class FakePlatformClient:
    group = "batch.volcano.sh"
    version = "v1alpha1"
    namespace = "fixture"
    plural = "rjobs"

    def __init__(self, image: str, node: str, *, phase: str = "Succeeded", exit_code: int = 0, charged_group: str = "codesign"):
        self.job = {
            "metadata": {
                "name": "ticket07-fake-rjob",
                "labels": {
                    "kubebrain.brainpp.cn/creator": "i-fengyicheng",
                    "quotagroup.brainpp.cn/quotagroup": charged_group,
                },
            },
            "status": {
                "phase": phase,
                "finishTime": datetime.now(timezone.utc).isoformat(),
            },
            "spec": {
                "taskSpecs": {
                    "default": {
                        "replicas": 1,
                        "template": {"spec": {"containers": [{
                            "resources": {"limits": {"nvidia.com/gpu": "8"}},
                        }]}},
                    },
                },
            },
        }
        self.replica = {"status": {
            "phase": "Succeeded", "nodeName": node,
            "containerStatuses": [{
                "state": {"terminated": {"exitCode": exit_code}},
                "restartCount": 0, "imageID": "docker-pullable://" + image,
            }],
        }}
        self.api = self

    def get_namespaced_custom_object(self, **kwargs):
        return self.replica if kwargs["plural"] == "replicas" else self.job

    def get_rjob_infos(self, job_name):
        return {"default": [{"name": "ticket07-fake-pod"}]}


def install_fake_replay(monkeypatch, loaded_replays: list, device: str = "h800") -> None:
    gpu_name = get_gpu_device(device)["gpu_name_substring"]
    inventory = "".join(f"GPU {index}: NVIDIA {gpu_name} (UUID: fixture-{index})\n" for index in range(8))
    monkeypatch.setattr(launcher, "subprocess", SimpleNamespace(run=lambda *args, **kwargs:
        SimpleNamespace(stdout="".join(f"{index}, NVIDIA {gpu_name}\n" for index in range(8)))))
    class FakeProcess:
        returncode = None

        def poll(self):
            return None

    def load_replay(harness):
        replay = ORIGINAL_LOAD_REPLAY(harness)
        loaded_replays.append(replay)
        monkeypatch.setattr(replay, "check_vllm_runtime", lambda version: None)
        monkeypatch.setattr(replay, "wait_until_ready",
                            lambda process, port, timeout, host="127.0.0.1": 0.01)
        monkeypatch.setattr(replay, "stop_server",
                            lambda process, timeout: {"returncode": 0, "signal": None})
        monkeypatch.setattr(replay.importlib.metadata, "version", RUNTIME_VERSIONS.__getitem__)
        monkeypatch.setattr(replay, "subprocess", SimpleNamespace(
            Popen=lambda *args, **kwargs: FakeProcess(),
            check_output=lambda command, text: inventory,
            STDOUT=subprocess.STDOUT,
        ))
        return replay

    monkeypatch.setattr(launcher, "_load_replay", load_replay)


ORIGINAL_LOAD_REPLAY = launcher._load_replay


async def start_fake_servers(count: int, service_delay_s: float) -> tuple[list[TestServer], list[int], list[int]]:
    servers, completion_counts, received = [], [0] * count, [0] * count
    capacity = [asyncio.Semaphore(1) for _ in range(count)]
    running, waiting = [0] * count, [0] * count
    for index in range(count):
        app = web.Application()

        async def complete(request, server_index=index):
            body = await request.json()
            received[server_index] += 1
            waiting[server_index] += 1
            async with capacity[server_index]:
                waiting[server_index] -= 1
                running[server_index] += 1
                await asyncio.sleep(service_delay_s)
                running[server_index] -= 1
                completion_counts[server_index] += 1
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            payloads = [
                {"choices": [{"index": 0, "token_ids": [17] * body["max_tokens"],
                              "finish_reason": "length"}]},
                {"choices": [], "usage": {
                    "prompt_tokens": len(body["prompt"]),
                    "completion_tokens": body["max_tokens"],
                    "total_tokens": len(body["prompt"]) + body["max_tokens"],
                }},
                "[DONE]",
            ]
            for payload in payloads:
                data = payload if isinstance(payload, str) else json.dumps(payload)
                await response.write(f"data: {data}\n\n".encode())
            return response

        async def metrics(request, server_index=index):
            labels = 'model_name="dp_pp_case",engine="0"'
            text = "\n".join((
                f"vllm:num_requests_running{{{labels}}} {running[server_index]}",
                f"vllm:num_requests_waiting{{{labels}}} {waiting[server_index]}",
                f"vllm:kv_cache_usage_perc{{{labels}}} 0",
                f'vllm:request_success_total{{{labels},finished_reason="length"}} {completion_counts[server_index]}',
                "",
            ))
            return web.Response(text=text, content_type="text/plain")

        async def health(request):
            return web.Response(status=200)

        app.router.add_post("/v1/completions", complete)
        app.router.add_get("/metrics", metrics)
        app.router.add_get("/health", health)
        server = TestServer(app)
        await server.start_server()
        servers.append(server)
    ports = [urlsplit(str(server.make_url(""))).port for server in servers]
    return servers, ports, received


@pytest.mark.parametrize("device", ["h200", "h800"])
def test_worker_replay_builds_evidence_and_ticket20_accepts_it(tmp_path, monkeypatch, device):
    # Keep the real checker rooted in the repository and use the simulator environment
    # for its isolated reader; the fake HTTP servers run in the aiohttp environment.
    monkeypatch.setitem(sys.modules, "check_groundtruth_run", check_groundtruth_run)
    monkeypatch.setattr(check_groundtruth_run, "sys", SimpleNamespace(
        executable=os.environ.get("FRONTIER_PYTHON", sys.executable)))
    selected = get_gpu_device(device)
    monkeypatch.setitem(selected, "artifact_root", str(tmp_path / "cloud" / device))
    harness = make_pinned_harness(tmp_path, monkeypatch)
    loaded_replays: list = []
    install_fake_replay(monkeypatch, loaded_replays, device)

    async def exercise() -> None:
        servers, ports, received = await start_fake_servers(8, service_delay_s=0.15)
        try:
            config, config_path = make_config(
                tmp_path / "positive", harness, run_kind="sizing", qps_values=[10.0, 200.0],
                ports=ports, minimum_delivery_fraction=0.9, device=device)
            config["workload"]["num_formal_requests"] = 40
            write_json(config_path, config)
            contexts = launcher.prepare_job(config)
            prepared_before_run = [Path(row["manifest_path"]) for row in contexts]
            assert all(path.is_file() for path in prepared_before_run)
            assert all(json.loads(path.read_text())["written_before_launch_utc"] for path in prepared_before_run)

            assert await asyncio.to_thread(launcher.main, ["--config", str(config_path), "--device", device]) == 0
            assert len(loaded_replays) == 1

            prepared = json.loads((Path(config["run_root"]) / "prepared_runs.json").read_text())
            run_dirs = [Path(row["run_dir"]) for row in prepared["runs"]]
            assert len(run_dirs) == 2
            replay_record_count = 0
            for run_dir in run_dirs:
                run_manifest = json.loads((run_dir / "run_manifest.json").read_text())
                assert run_manifest["resources"] == {
                    "image": vllm_replay.V028_IMAGE,
                    "gpus": 8,
                    "gpu": 8,
                    "gpu_type": selected["gpu_name_substring"],
                    "replica": 1,
                    "charged_group": selected["charged_group"],
                    "cpu": 32,
                    "mem_gb": 256,
                    "preemptible": False,
                }
                assert run_manifest["authorization"] == config["authorization"]
                assert "groundtruth_commit" not in run_manifest
                assert "groundtruth_tree_dirty" not in run_manifest
                assert run_manifest["harness_commit"]
                assert not run_manifest["harness_tree_dirty_paths"]
                assert run_manifest["inputs_sha256"]
                assert run_manifest["execution_config"] == "inputs/native_config.json"
                assert run_manifest["engine_config"] == "inputs/engine.json"
                replay_dir = run_dir / "run"
                summary = json.loads((replay_dir / "replay_summary.json").read_text())
                repetitions = json.loads((replay_dir / "canonical_repetitions.json").read_text())
                records = [json.loads(line) for line in
                           (replay_dir / "client_requests.jsonl").read_text().splitlines()]
                assert summary["status"] == 0
                assert all(row["verified"] for row in repetitions["idle_boundaries"])
                for repetition in repetitions["repetitions"]:
                    assert repetition["warmup_class_coverage"] == [
                        {"server_index": index, "class_counts": [2 if index == 0 else 1, 1, 1]}
                        for index in range(8)]
                assert len(list(replay_dir.glob("server_*/launch.json"))) == 8
                assert all(row["server_index"] == row["frontier_request_id"] % 8 for row in records)
                for index in range(8):
                    launch = json.loads((replay_dir / f"server_{index:02d}/launch.json").read_text())
                    assert launch["node"] == socket.gethostname()
                    assert launch["devices"] == [str(index)]
                    assert launch["server_command"]
                replay_record_count += len(records)
                cloud_case = Path(config["cloud_output_path"]) / run_manifest["run_tag"]
                assert (cloud_case / "runs/groundtruth_clean" / run_manifest["run_tag"]
                        / "sizing_observation.json").is_file()

            assert sum(received) == replay_record_count
            report = json.loads((Path(config["run_root"]) / "sizing_report.json").read_text())
            assert report["schema"] == "frontier.v028_one_node_sizing_report.v1"
            assert [row["qps"] for row in report["observations"]] == [10.0, 200.0]
            assert all(row["delivery"]["completed_requests"] > 0 for row in report["observations"])
            assert report["observations"][0]["delivery"]["delivery_fraction"] >= 0.9
            assert report["observations"][1]["delivery"]["delivery_fraction"] < 0.9
            assert report["cell_duration_estimate_s"] == report["observations"][0]["elapsed_s"]
            assert report["estimated_saturation_qps"] == 10.0
            assert report["saturation_bracket"]["last_stable_qps"] == 10.0
            assert report["saturation_bracket"]["first_below_delivery_threshold_qps"] == 200.0

            node = socket.gethostname()
            receipt = submit_t07.platform_terminal_receipt(
                FakePlatformClient(vllm_replay.V028_IMAGE, node, charged_group=selected["charged_group"]), "ticket07-fake-rjob")
            assert receipt["replicas"][0]["node"] == node
            assert receipt["replicas"][0]["containers"][0]["imageID"] == vllm_replay.V028_IMAGE
            launcher.write_launcher_receipts(prepared["runs"], "ticket07-fake-rjob")
            results = submit_t07.finalize_run(config, "ticket07-fake-rjob", receipt)
            assert all(row["result"]["status"] == "PASS" for row in results), results
            for context, result in zip(prepared["runs"], results):
                origin = Path(context["case_dir"])
                status_path = origin / "analysis/run_check_status.groundtruth_clean.json"
                aggregate = json.loads(status_path.read_text())
                assert aggregate["runs"][context["run_tag"]] == result["result"]
                evidence = client_reference(
                    {"case_id": aggregate["case_id"]}, {"native_client_source": "vllm028"},
                    Path(context["run_dir"]), status_path)
                assert evidence["status"] == "PASS", evidence

            case_dir = Path(prepared["runs"][0]["case_dir"])
            run_tag = prepared["runs"][0]["run_tag"]
            run_dir = Path(prepared["runs"][0]["run_dir"])
            receipt_path = run_dir / "platform_terminal_receipt.json"
            success_bytes = receipt_path.read_bytes()
            receipt_path.unlink()
            missing = check_groundtruth_run.check(case_dir, run_tag, "clean")
            assert missing["status"] == "FAIL"
            assert missing["checks"]["terminal_status"].startswith("FAIL")

            write_json(receipt_path, receipt | {"status": {"phase": "Failed", "finishTime": receipt["status"]["finishTime"]}})
            failed = check_groundtruth_run.check(case_dir, run_tag, "clean")
            assert failed["status"] == "FAIL"
            assert failed["checks"]["terminal_status"].startswith("FAIL")

            receipt_path.write_bytes(success_bytes)
            launch_path = run_dir / "run/server_00/launch.json"
            launch_bytes = launch_path.read_bytes()
            launch = json.loads(launch_bytes)
            launch["node"] = "unexpected-platform-node"
            write_json(launch_path, launch)
            mismatch = check_groundtruth_run.check(case_dir, run_tag, "clean")
            assert mismatch["status"] == "FAIL"
            assert mismatch["checks"]["terminal_status"].startswith("FAIL")
            launch_path.write_bytes(launch_bytes)

            changed_config, _ = make_config(
                tmp_path / "changed-input", harness, run_kind="clean-repeats", qps_values=[50.0], device=device)
            changed_contexts = launcher.prepare_job(changed_config)
            trace_path = Path(changed_contexts[0]["case_dir"]) / "inputs/trace/trace.csv"
            trace_path.write_text(trace_path.read_text() + "\n", encoding="utf-8")
            with pytest.raises(ValueError, match="changed after the run manifest"):
                launcher.run_prepared_job(changed_config)

            dirty_config, _ = make_config(
                tmp_path / "dirty-harness", harness, run_kind="clean-repeats", qps_values=[50.0], device=device)
            source = harness / "tests/comparison/calibration/colocation_replay.py"
            original = source.read_bytes()
            source.write_bytes(original + b"\n")
            try:
                with pytest.raises(ValueError, match="tree is dirty"):
                    launcher.prepare_job(dirty_config)
            finally:
                source.write_bytes(original)
        finally:
            for server in servers:
                await server.close()

    asyncio.run(exercise())


def test_observer_only_rc4_archives_completed_requests_without_saturation(tmp_path, monkeypatch):
    monkeypatch.setitem(get_gpu_device("h800"), "artifact_root", str(tmp_path / "cloud"))
    harness = make_pinned_harness(tmp_path, monkeypatch)
    install_fake_replay(monkeypatch, [])
    load_replay = launcher._load_replay

    async def failed_observer(*args, **kwargs):
        raise OSError("idle metrics observer unavailable")

    def replay_with_failed_observer(path):
        replay = load_replay(path)
        monkeypatch.setattr(replay, "observe_idle", failed_observer)
        return replay

    monkeypatch.setattr(launcher, "_load_replay", replay_with_failed_observer)

    async def exercise():
        servers, ports, received = await start_fake_servers(8, service_delay_s=0.001)
        try:
            config, _ = make_config(tmp_path / "observer", harness, run_kind="sizing", ports=ports)
            contexts = launcher.prepare_job(config)
            with pytest.raises(RuntimeError, match="Native replay returned status 4"):
                await asyncio.to_thread(launcher.run_prepared_job, config)
            context = contexts[0]
            run_dir = Path(context["run_dir"])
            records = [json.loads(line) for line in
                       (run_dir / "run/client_requests.jsonl").read_text().splitlines()]
            warmup = [row for row in records if row["segment"] == "warmup"]
            formal = [row for row in records if row["segment"] == "formal"]
            assert len(warmup) == sum(received) == config["workload"]["num_warmup_requests"]
            assert all(row["status"] == "completed" for row in warmup)
            assert len(formal) == config["workload"]["num_formal_requests"]
            assert all(row["dispatch_monotonic"] is None for row in formal)
            repetitions = json.loads((run_dir / "run/canonical_repetitions.json").read_text())
            assert repetitions["formal_dispatch_withheld_after_warmup_repeat"] == 1
            assert repetitions["status"] == "REFERENCE_UNSTABLE"
            assert not repetitions["client_workload_verified"]
            assert repetitions["observation_errors"]
            assert all("idle metrics observer unavailable" in error
                       for error in repetitions["observation_errors"])
            assert all(not phase["failed_request_ids"] for repeat in repetitions["repetitions"]
                       for phase in repeat["phases"].values())
            report = json.loads((Path(config["run_root"]) / "sizing_report.json").read_text())
            [observation] = report["observations"]
            assert observation["status"] == "FAILED" and observation["returncode"] == 4
            assert report["estimated_saturation_qps"] is None
            assert report["saturation_bracket"]["first_below_delivery_threshold_qps"] is None
            assert not (Path(context["case_dir"]) / "analysis/run_check_status.groundtruth_clean.json").exists()
            archive = Path(config["cloud_output_path"]) / context["run_tag"]
            archived_run = archive / run_dir.relative_to(context["case_dir"])
            for name in ("run/client_requests.jsonl", "run/canonical_repetitions.json",
                         "replay_finished.json", "sizing_observation.json"):
                assert (archived_run / name).read_bytes() == (run_dir / name).read_bytes()
        finally:
            for server in servers:
                await server.close()

    asyncio.run(exercise())
