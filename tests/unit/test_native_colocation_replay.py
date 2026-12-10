"""CPU-only native v0.28 co-location replay tests using local HTTP servers."""

from __future__ import annotations

import asyncio
import hashlib
import json
import socket
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlsplit

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from tests.comparison.calibration import colocation_replay
from tests.comparison.calibration.build_canonical_trace_workload import build
from tests.comparison.calibration.client_metrics import native_client_rows
from tests.comparison.calibration.pd_replay import canonical_workload
from tests.comparison.dp_placement_pp import vllm_replay

ROOT = Path(__file__).resolve().parents[2]
# The fake servers need aiohttp and frontier.main needs the simulator dependencies; when one
# interpreter lacks either, FRONTIER_PYTHON names the simulator interpreter.
FRONTIER_PYTHON = os.environ.get("FRONTIER_PYTHON", sys.executable)
TRACE_SETTINGS = dict(seed=73, qps=4.0, num_formal_requests=6, num_warmup_requests=3,
                      prompt_min_tokens=8, prompt_max_tokens=16,
                      output_min_tokens=2, output_max_tokens=4, repetitions=2)


def make_trace(path: Path, *, warmup=3, repetitions=2) -> Path:
    build(path, **(TRACE_SETTINGS | {"num_warmup_requests": warmup, "repetitions": repetitions}))
    return path


def engine_config(*, expert_parallel=False) -> dict:
    return {
        "vllm_version": "0.28.0",
        "native_reference": {
            "source_sha": "2cf0a6915ce544dc493a0990f2ea38d81601128a",
            "instrumentation_sha": "0123456789abcdef0123456789abcdef01234567",
            "image": vllm_replay.V028_IMAGE,
        },
        "load_format": "dummy",
        "skip_tokenizer_init": True,
        "moe_uniform_routing": False,
        "enable_return_routed_experts": False,
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "data_parallel_size": 1,
        "enable_expert_parallel": expert_parallel,
        "enforce_eager": False,
        "enable_chunked_prefill": True,
        "enable_prefix_caching": False,
        "block_size": 16,
        "dtype": "bfloat16",
        "max_num_batched_tokens": 2048,
        "max_num_seqs": 32,
        "max_model_len": 64,
        "gpu_memory_utilization": 0.9,
        "seed": 1,
    }


def make_model_dir(path: Path, architecture: str) -> Path:
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps({"architectures": [architecture], "vocab_size": 32768}),
                                       encoding="utf-8")
    return path


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1) + "\n", encoding="utf-8")


def sse(payload: dict | str) -> bytes:
    data = payload if type(payload) is str else json.dumps(payload)
    return f"data: {data}\n\n".encode()


def fake_metrics(completed: int) -> str:
    labels = 'model_name="dp_pp_case",engine="0"'
    lines = [f"vllm:num_requests_running{{{labels}}} 0",
             f"vllm:num_requests_waiting{{{labels}}} 0",
             f"vllm:kv_cache_usage_perc{{{labels}}} 0",
             f'vllm:request_success_total{{{labels},finished_reason="length"}} {completed}']
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize("architecture,expert_parallel", [
    ("LlamaForCausalLM", False),
    ("Qwen3MoeForCausalLM", True),
])
def test_v028_adapter_binds_supported_architectures_and_rejects_other_architectures(
        tmp_path, architecture, expert_parallel):
    model_dir = make_model_dir(tmp_path / "model", architecture)
    engine = engine_config(expert_parallel=expert_parallel)

    version, model = colocation_replay.validate_engine(engine, model_dir)
    command = vllm_replay.server_command(engine, model_dir, 8000)

    assert version == "0.28.0"
    assert model["architectures"] == [architecture]
    assert "--skip-tokenizer-init" in command
    assert vllm_replay.adapter_record(version)["skip_tokenizer_init"] is True

    unsupported = make_model_dir(tmp_path / "unsupported", "OtherForCausalLM")
    with pytest.raises(ValueError, match="prepares only"):
        vllm_replay.local_model_config(unsupported, version)


def test_deployment_config_orders_attached_servers_and_contiguous_local_gpu_groups():
    engine = engine_config()
    local = colocation_replay.deployment_instances(
        {"ports": [8001, 8002], "device_ids": ["2", "3"]}, engine, {})
    attached = colocation_replay.deployment_instances(
        {"endpoints": ["http://node-b:8100", "http://node-a:8200"],
         "launch_records": ["node-b.json", "node-a.json"]}, engine, {})

    assert [instance["devices"] for instance in local] == [["2"], ["3"]]
    assert [instance["endpoint"] for instance in attached] == [
        "http://node-b:8100", "http://node-a:8200"]
    assert [instance["index"] for instance in attached] == [0, 1]


def test_replay_rejects_fewer_warmup_rows_than_servers(tmp_path):
    trace_dir = make_trace(tmp_path / "trace", warmup=1, repetitions=1)
    workload = canonical_workload(trace_dir)
    request_ids = json.loads((trace_dir / "request_ids.json").read_text(encoding="utf-8"))

    with pytest.raises(ValueError, match="at least 2 warm-up requests for 2 servers"):
        asyncio.run(colocation_replay.replay_repetitions(
            workload, request_ids, ["http://127.0.0.1:1", "http://127.0.0.1:2"],
            32768, 0.0, 1.0, 0.01))


@pytest.mark.parametrize("lifecycle_owner,bind_host,class_warmup,drain,clients", [
    (owner, host, classes, False, 1) for owner, host in (
        ("attached", "127.0.0.1"), ("attached", "0.0.0.0"), ("local", "127.0.0.1"))
    for classes in (False, True)
] + [pytest.param("attached", "127.0.0.1", True, True, 1, id="delayed-drain"),
     pytest.param("attached", "127.0.0.1", True, True, 2, id="two-clients")])
def test_fake_servers_replay_one_round_robin_stream_and_write_gate_format(
        tmp_path, monkeypatch, lifecycle_owner, bind_host, class_warmup, drain, clients):
    if class_warmup:
        trace_dir = tmp_path / "trace"
        build(trace_dir, **(TRACE_SETTINGS | {
            "num_warmup_requests": 7, "qps": 20.0,
            "warmup_prompt_length_classes": [
                {"min": 8, "max": 10, "max_inclusive": False},
                {"min": 10, "max": 13, "max_inclusive": False},
                {"min": 13, "max": 16, "max_inclusive": True}],
            "warmup_server_stride": 2, "drain_server_count": 2 if drain else None}))
    else:
        trace_dir = make_trace(tmp_path / "trace")
    trace_rows = json.loads((trace_dir / "request_ids.json").read_text(encoding="utf-8"))["rows"]
    engine_path = tmp_path / "engine.json"
    write_json(engine_path, engine_config() | {"host": bind_host})
    model_dir = make_model_dir(tmp_path / "model", "LlamaForCausalLM")
    deployment_path = tmp_path / "deployment.json"
    output_dir = tmp_path / "native"
    output_dir.mkdir()
    write_json(output_dir / "run_manifest.json", {
        **({"collection_policy": canonical_workload(trace_dir)[0]["collection_policy"]} if drain else {}),
        "schema": "frontier.native_colocation_run.v1", "mode": "clean",
        "harness_commit": "synthetic-oracle", "harness_tree_dirty_paths": [],
        "resources": {"image": vllm_replay.V028_IMAGE},
    })
    os.utime(output_dir / "run_manifest.json", (1, 1))
    received: list[list[tuple[str, dict]]] = [[], []]
    completion_counts = [0, 0]

    async def exercise() -> tuple[int, list[str]]:
        applications = []
        servers = []
        for index in range(2):
            app = web.Application()

            async def complete(request, server_index=index):
                body = await request.json()
                identity = request.headers["X-Request-Id"]
                received[server_index].append((identity, body))
                if drain and "warmup-r000006" in identity:
                    await asyncio.sleep(0.2)
                completion_counts[server_index] += 1
                token_ids = [17] * body["max_tokens"]
                response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await response.prepare(request)
                await response.write(sse({"choices": [{"index": 0, "token_ids": token_ids,
                                                        "finish_reason": "length"}]}))
                await response.write(sse({"choices": [], "usage": {
                    "prompt_tokens": len(body["prompt"]),
                    "completion_tokens": body["max_tokens"],
                    "total_tokens": len(body["prompt"]) + body["max_tokens"],
                }}))
                await response.write(sse("[DONE]"))
                return response

            async def metrics(request, server_index=index):
                return web.Response(text=fake_metrics(completion_counts[server_index]),
                                    content_type="text/plain")

            async def health(request):
                return web.Response(status=200)

            app.router.add_post("/v1/completions", complete)
            app.router.add_get("/health", health)
            app.router.add_get("/metrics", metrics)
            applications.append(app)
            server = TestServer(app)
            await server.start_server()
            servers.append(server)
        endpoints = [str(server.make_url("")).rstrip("/") for server in servers]
        engine = engine_config() | {"host": bind_host}
        if lifecycle_owner == "attached":
            launch_records = []
            engine_hash = hashlib.sha256(engine_path.read_bytes()).hexdigest()
            for index, endpoint in enumerate(endpoints):
                parsed = urlsplit(endpoint)
                server_dir = tmp_path / f"attached_server_{index:02d}"
                _, env_set = vllm_replay.server_env("clean", engine, server_dir, {})
                launch = {
                    "schema": "frontier.native_colocation_server_launch.v1",
                    "index": index,
                    "endpoint": endpoint,
                    "host": parsed.hostname,
                    "node": socket.gethostname(),
                    "devices": [str(index)],
                    "server_command": vllm_replay.server_command(engine, model_dir, parsed.port),
                    "server_env_set": env_set | {"CUDA_VISIBLE_DEVICES": str(index)},
                    "engine_config_sha256": engine_hash,
                    "versions": {"vllm": "0.28.0", "torch": "2.13.0+cu130",
                                 "triton": "3.7.1", "flashinfer": "0.6.16.post3"},
                    "nvidia_smi": "GPU 0: NVIDIA H800 (UUID: fixture-0)\nGPU 1: NVIDIA H800 (UUID: fixture-1)\n",
                }
                launch_path = tmp_path / f"server_{index:02d}_launch.json"
                write_json(launch_path, launch)
                launch_records.append(str(launch_path))
            write_json(deployment_path, {"endpoints": endpoints, "launch_records": launch_records})
        else:
            ports = [urlsplit(endpoint).port for endpoint in endpoints]
            write_json(deployment_path, {"ports": ports, "device_ids": ["0", "1"]})
            versions = {"vllm": "0.28.0", "torch": "2.13.0+cu130", "triton": "3.7.1",
                        "flashinfer-python": "0.6.16.post3"}
            monkeypatch.setattr(colocation_replay.importlib.metadata, "version", versions.__getitem__)
            monkeypatch.setattr(colocation_replay.subprocess, "check_output",
                                lambda command, text: "GPU 0: NVIDIA H800 (UUID: fixture-0)\n"
                                                      "GPU 1: NVIDIA H800 (UUID: fixture-1)\n")

            class FakeProcess:
                def poll(self):
                    return None

            monkeypatch.setattr(colocation_replay.subprocess, "Popen", lambda *args, **kwargs: FakeProcess())
            monkeypatch.setattr(colocation_replay, "wait_until_ready",
                                lambda process, port, timeout, host: 0.01)
            monkeypatch.setattr(colocation_replay, "stop_server",
                                lambda process, timeout: {"returncode": 0, "signal": None})
        monkeypatch.setattr(colocation_replay, "check_vllm_runtime", lambda version: None)
        args = [
            "--engine-config", str(engine_path),
            "--deployment-config", str(deployment_path),
            "--trace-dir", str(trace_dir),
            "--output-dir", str(output_dir),
            "--model-dir", str(model_dir),
            "--origin-lead-s", "0.02",
            "--idle-timeout-s", "5",
            "--idle-poll-s", "0.005",
        ]
        if clients == 2:
            args.extend(["--client-processes", "2"])
        try:
            status = await asyncio.to_thread(colocation_replay.main, args)
        finally:
            for server in servers:
                await server.close()
        return status, endpoints

    status, endpoints = asyncio.run(exercise())
    run_dir = output_dir / "run"
    summary = json.loads((run_dir / "replay_summary.json").read_text(encoding="utf-8"))
    repetitions = json.loads((run_dir / "canonical_repetitions.json").read_text(encoding="utf-8"))
    records = [json.loads(line) for line in (run_dir / "client_requests.jsonl").read_text().splitlines()]
    request_ids = json.loads((trace_dir / "request_ids.json").read_text(encoding="utf-8"))
    workload = canonical_workload(trace_dir)

    assert status == 0
    for index in range(len(endpoints)):
        copied = run_dir / f"server_{index:02d}" / "launch.json"
        if lifecycle_owner == "attached":
            source = Path(json.loads(deployment_path.read_text())["launch_records"][index])
            assert copied.read_bytes() == source.read_bytes()
        else:
            launch = json.loads(copied.read_text())
            assert launch["schema"] == "frontier.native_colocation_server_launch.v1"
            assert launch["index"] == index
            assert launch["endpoint"] == endpoints[index]
            assert launch["host"] == urlsplit(endpoints[index]).hostname
            assert launch["node"] == socket.gethostname()
            assert launch["devices"] == [str(index)]
            assert launch["versions"] == {"vllm": "0.28.0", "torch": "2.13.0+cu130",
                                           "triton": "3.7.1", "flashinfer": "0.6.16.post3"}
            assert summary["instances"][str(index)]["launch_record"] == (
                f"run/server_{index:02d}/launch.json")
    assert summary.get("client_processes", 1) == clients
    assert summary["status"] == 0
    assert repetitions["client_workload_verified"] is True
    assert [boundary["boundary"] for boundary in repetitions["idle_boundaries"]] == [
        "before_repeat01_warmup", *[f"after_repeat{r:02d}_{phase}" for r in (1, 2)
            for phase in (("warmup", "formal") if drain else ("formal",))]]
    assert all(boundary["verified"] for boundary in repetitions["idle_boundaries"])
    assert len(records) == 2 * len(trace_rows)
    for index, server in enumerate(repetitions["servers"]):
        lengths = [row["num_prefill_tokens"] for row in trace_rows
                   if row["role"] == "warmup" and row["frontier_request_id"] % 2 == index]
        assert server["warmup_count"] == len(lengths)
        assert server["warmup_prompt_length_range"] == {"min": min(lengths), "max": max(lengths)}
    if class_warmup:
        for repetition in repetitions["repetitions"]:
            assert repetition["warmup_class_coverage"] == [
                {"server_index": 0, "class_counts": [2, 1, 1]},
                {"server_index": 1, "class_counts": [1, 1, 1]}]
    for record in records:
        template = next(row for row in trace_rows if row["request_id"] == record["template_request_id"])
        assert record["server_index"] == template["frontier_request_id"] % 2
        assert record["server_endpoint"] == endpoints[record["server_index"]]
        assert record["arrived_at"] == template["phase_arrived_at"]
        assert record["trace_arrived_at"] == template["arrived_at"]
        assert 0 <= record["dispatch_offset_s"] - template["phase_arrived_at" if drain else "arrived_at"] < 0.1
        assert record["status"] == "completed"
    for repeat in (1, 2):
        current = [record for record in records if record["repeat"] == repeat]
        assert [record["template_request_id"] for record in current] == [
            row["request_id"] for row in trace_rows]
        if clients == 1:
            assert [record["dispatch_monotonic"] for record in current] == sorted(
                record["dispatch_monotonic"] for record in current)
    assert all([identity for identity, _ in received[index]] == [
        record["request_id"] for record in records if record["server_index"] == index]
        for index in range(2))
    per_server_count = [sum(row["frontier_request_id"] % 2 == index for row in trace_rows)
                        for index in range(2)]
    expected_boundaries = [0, 1, 2]
    for boundary, completed_repeats in zip([b for b in repetitions["idle_boundaries"] if not b["boundary"].startswith("after")
                                                      or b["boundary"].endswith("formal")], expected_boundaries):
        observed = boundary["observations"][-1]["roles"]
        assert [observed[f"server{index:02d}"]["completed_requests"] for index in range(2)] == [
            completed_repeats * count for count in per_server_count]

    # The unchanged native reader consumes the runner's run directory and artifacts.
    repeats = native_client_rows(run_dir.parent, workload, request_ids)
    assert sorted(repeats) == ["repeat01", "repeat02"]
    assert all(list(frame["request_id"]) == request_ids["formal_request_ids"]
               for frame in repeats.values())

    if drain:
        for rep in repetitions["repetitions"]:
            warm = [r for r in records if r["repeat"] == rep["repeat"] and r["role"] == "warmup"]
            last = max(warm, key=lambda r: r["response_monotonic"])
            assert last["response_monotonic"] - last["dispatch_monotonic"] >= 0.2
            assert rep["phases"]["formal"]["origin_monotonic"] >= last["response_monotonic"]
        path = run_dir / "replay_summary.json"
        original = path.read_bytes()
        for damage in ("missing", "busy", "counter", "late", "clock"):
            evidence = json.loads(original)
            rep = evidence["canonical_repetitions"]
            boundary = rep["idle_boundaries"][1]
            server = boundary["observations"][-1]["roles"]["server00"]
            if damage == "missing":
                rep["idle_boundaries"].pop(1)
            elif damage == "busy":
                server["lanes"]["0"]["num_requests_waiting"] = 1
            elif damage == "counter":
                server["completed_requests"] -= 1
            elif damage == "late":
                boundary["observed_until"] += 10
            else:
                rep["repetitions"][0]["phases"]["formal"]["origin_monotonic"] -= 1
            write_json(path, evidence)
            with pytest.raises(ValueError):
                native_client_rows(output_dir, workload, request_ids)
        path.write_bytes(original)
    if lifecycle_owner == "attached":
        _run_frontier_and_gate(tmp_path, trace_dir, run_dir.parent, request_ids, workload)


def _run_frontier_and_gate(tmp_path: Path, trace_dir: Path, native_dir: Path,
                           request_ids: dict, workload: tuple) -> None:
    frontier_dir = tmp_path / "frontier"
    cache_dir = tmp_path / "frontier-cache"
    maximum = max(row["num_prefill_tokens"] + row["num_decode_tokens"]
                  for row in request_ids["rows"])
    command = [
        FRONTIER_PYTHON, "-m", "frontier.main",
        "--simulation_mode", "online", "--sys_arch", "co-location", "--no-enable_parallel_clusters",
        "--vllm_version", "v0.28.0", "--cc_backend_config_type", "analytical",
        "--replica_config_device", "h800", "--replica_config_network_device", "h800_dgx",
        "--replica_config_num_pipeline_stages", "1", "--replica_scheduler_config_type", "vllm_v1",
        "--cluster_scheduler_config_type", "round_robin", "--vllm_v1_scheduler_config_async_scheduling",
        "--vllm_v1_scheduler_config_enable_chunked_prefill",
        "--no-vllm_v1_scheduler_config_enable_prefix_caching",
        "--vllm_v1_scheduler_config_max_model_len", str(maximum),
        "--request_generator_config_type", "trace_replay",
        "--trace_request_generator_config_trace_file", str(trace_dir / "trace.csv"),
        "--trace_request_generator_config_max_tokens", str(maximum),
        "--metrics_config_output_dir", str(frontier_dir / "metrics"),
        "--metrics_config_cache_dir", str(cache_dir),
        "--metrics_config_run_id", "ticket19-colocation",
        "--metrics_config_write_metrics", "--metrics_config_store_request_metrics",
        "--metrics_config_enable_metrics_ground_truth_trace",
        "--metrics_config_store_frontier_stage_batch_ledger",
        "--no-metrics_config_store_plots", "--no-metrics_config_enable_chrome_trace",
        "--no-metrics_config_write_json_trace",
        "--replica_config_model_name", "llama3.1-8b",
        "--replica_config_attn_tensor_parallel_size", "1",
        "--cluster_config_num_replicas", "2",
        "--random_forrest_execution_time_predictor_config_enable_dummy_mode",
    ]
    if "collection_policy" in workload[0]:
        command[command.index("frontier.main")] = "tests.comparison.calibration.colocation_frontier"
    env = dict(os.environ, PYTHONPATH=str(ROOT), WANDB_DISABLED="true", VIDUR_DISABLE_WANDB="1",
               PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True, timeout=90)
    assert result.returncode == 0, f"Frontier dummy replay failed:\n{result.stdout}\n{result.stderr}"
    metrics_root = frontier_dir / "metrics"
    truth_path, = metrics_root.rglob("metrics_ground_truth.jsonl")
    ledger_path, = metrics_root.rglob("frontier_stage_batch_ledger.jsonl")
    assert truth_path.is_file()
    assert ledger_path.is_file()
    ledger = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines()]
    placements: dict[str, set[int]] = {}
    for batch in ledger:
        if batch["stage_id"] == 0:
            for request_id in batch["request_ids"]:
                placements.setdefault(str(request_id), set()).add(batch["replica_id"])
    expected = {str(row["frontier_request_id"]): row["frontier_request_id"] % 2
                for row in request_ids["rows"]}
    actual = {request_id: next(iter(replicas)) for request_id, replicas in placements.items()
              if len(replicas) == 1}
    assert actual == expected, f"Frontier round_robin stage ledger differs: {actual} != {expected}"
    native_records = [json.loads(line) for line in
                      (native_dir / "run" / "client_requests.jsonl").read_text().splitlines()]
    for record in native_records:
        assert record["server_index"] == expected[str(record["frontier_request_id"])]

    gate_script = r'''
import json, sys
from pathlib import Path
from tests.comparison.calibration.pd_replay import canonical_workload
from tests.comparison.e2e_gate import normalize
from tests.comparison.e2e_gate.gate import gate_reading
root, trace_path, native_path, frontier_path, rows_path = map(Path, sys.argv[1:])
request_ids = json.loads((trace_path / "request_ids.json").read_text())
workload = canonical_workload(trace_path)
normalize.client_reference = lambda *args: {"status": "PASS", "reasons": [], "inputs": {}}
cell = {"cell_id": "ticket19/round-robin", "case_id": "ticket19", "gate": "client"}
case = {"native_client_source": "vllm028", "routing": {"status": "NOT_APPLICABLE"}}
normalize.normalize_cell(cell, case, request_ids, {"native": native_path},
                         {"frontier": frontier_path}, rows_path, workload)
reading = gate_reading(cell, case, rows_path)
assert reading["formal_request_count"] == len(request_ids["formal_request_ids"])
assert reading["blocked_status"] is None, reading
assert reading["reference_admission"] == {"native": "PASS"}
assert len(reading["repetitions"]) == len(workload[0]["repetitions"]["repeat_indices"])
assert reading["verdict"] in {"PASS", "FAIL"}
print(json.dumps({"verdict": reading["verdict"], "metrics": reading["metrics"],
                  "repetitions": len(reading["repetitions"])}, default=str))
'''
    rows_dir = tmp_path / "gate-rows"
    result = subprocess.run(
        [FRONTIER_PYTHON, "-c", gate_script, str(tmp_path), str(trace_dir), str(native_dir),
         str(frontier_dir), str(rows_dir)], cwd=ROOT, env=env, text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, f"E2E gate normalization failed:\n{result.stdout}\n{result.stderr}"
    reading = json.loads(result.stdout.strip().splitlines()[-1])
    assert reading["repetitions"] == len(workload[0]["repetitions"]["repeat_indices"])

    if "collection_policy" in workload[0]:
        from tests.comparison.calibration.colocation_frontier import verify_replay
        # Normalization uses this same proof before selecting the formal population.
        original = ledger_path.read_bytes()
        first, *rest = original.splitlines()
        batch = json.loads(first)
        batch["replica_id"] ^= 1
        ledger_path.write_bytes(b"\n".join([json.dumps(batch).encode(), *rest]))
        with pytest.raises(ValueError, match="placement"):
            verify_replay(frontier_dir, request_ids["rows"], 2)
        ledger_path.write_bytes(original)
        original = truth_path.read_text()
        truth_path.write_text("\n".join(line for line in original.splitlines() if not (
            json.loads(line)["request_id"] == 0 and json.loads(line)["event_type"] == "request_completion")))
        with pytest.raises(ValueError, match="completion"):
            verify_replay(frontier_dir, request_ids["rows"], 2)
        truth_path.write_text(original)
