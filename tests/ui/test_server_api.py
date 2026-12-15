import asyncio
import json
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

from ui.studio.server.app import create_app
from ui.studio.server.runner import (
    JobRecord,
    SimulationRunner,
    _LOG_SEGMENT_LIMIT,
    _take_log_segments,
)


REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_temp_coloc_run(run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "system_metrics.json").write_text(
        json.dumps(
            {
                "simulation_metadata": {
                    "total_requests": 2,
                    "completed_requests": 2,
                    "system_architecture": "co-location",
                },
                "ttft_statistics": {"count": 2, "mean": 120.0, "p50": 120.0, "p95": 140.0, "p99": 140.0, "unit": "ms"},
                "tpot_statistics": {"count": 2, "mean": 14.0, "p50": 14.0, "p95": 16.0, "p99": 16.0, "unit": "ms"},
                "request_e2e_time_statistics": {"count": 2, "mean": 400.0, "p50": 400.0, "p95": 450.0, "p99": 450.0, "unit": "ms"},
                "throughput_metrics": {
                    "total_duration_seconds": 5.0,
                    "requests_per_second": 0.4,
                    "tokens_per_second": 200.0,
                    "decode_tokens_per_second": 80.0,
                },
                "memory_utilization_percent": {"MONOLITHIC": 30.0},
                "system_architecture_info": {
                    "system_architecture": "co-location",
                    "cluster_configurations": {
                        "MONOLITHIC": {
                            "num_replicas": 1,
                            "parallel_parameters": {"PP": 1, "ATTN_TP": 1, "MOE_TP": 1, "MOE_EP": 1},
                            "model_name": "llama2_7b_dense_example",
                            "device_type": "H200",
                        }
                    },
                },
            }
        )
    )
    (run_dir / "config.json").write_text(
        json.dumps({"sys_arch": "co-location", "simulation_mode": "online", "seed": 42})
    )
    (run_dir / "request_metrics.csv").write_text(
        "Request Id,ttft,ttft_prefill_only,ttft_kv_transfer,request_first_scheduling_delay,tpot,request_e2e_time\n"
        "0,100.0,95.0,0.0,5.0,12.0,300.0\n"
        "1,140.0,130.0,0.0,10.0,16.0,450.0\n"
    )
    (run_dir / "frontier_stage_batch_ledger.jsonl").write_text(
        json.dumps(
            {
                "cluster_type": "MONOLITHIC",
                "replica_id": 0,
                "stage_id": 0,
                "stage_start_ts": 0.0,
                "stage_end_ts": 0.1,
                "request_ids": ["0", "1"],
                "request_num_tokens": [32, 32],
                "request_num_prefill_tokens": [32, 32],
                "execution_time": {"total_time_ms": 15.0, "model_time_ms": 14.0},
            }
        )
        + "\n"
    )


def test_api_endpoints_and_guard_rejection(tmp_path: Path):
    _write_temp_coloc_run(tmp_path / "temp_coloc_run")
    app = create_app(outputs_dir=tmp_path, repo_root=REPO_ROOT)
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        health = r.json()
        assert health["status"] == "ok"
        assert health["indexed_runs"] == 1

        runs = client.get("/api/runs").json()["runs"]
        assert len(runs) == 1
        rid = runs[0]["run_id"]
        assert rid == "temp_coloc_run"

        summary = client.get(f"/api/runs/{rid}/summary")
        assert summary.status_code == 200
        assert summary.json()["run_id"] == rid

        cdf = client.get(f"/api/runs/{rid}/cdf?metrics=ttft,tpot")
        assert cdf.status_code == 200
        assert "cdfs" in cdf.json()

        reqs = client.get(f"/api/runs/{rid}/requests?page=1&page_size=10")
        assert reqs.status_code == 200
        assert reqs.json()["total"] == 2

        reqs_csv = client.get(f"/api/runs/{rid}/requests.csv")
        assert reqs_csv.status_code == 200
        assert "text/csv" in reqs_csv.headers["content-type"]
        assert "Request Id" in reqs_csv.text

        series = client.get(f"/api/series?run_ids={rid}&metric=batch_tokens&max_points=200")
        assert series.status_code == 200
        assert len(series.json()["series"]) >= 1

        pareto = client.get("/api/pareto")
        assert pareto.status_code == 200
        assert "points" in pareto.json()

        schema = client.get("/api/schema")
        assert schema.status_code == 200
        assert schema.json()["total_fields"] > 600

        presets = client.get("/api/presets")
        assert presets.status_code == 200
        assert len(presets.json()["presets"]) >= 20

        # Invalid config rejected by /api/validate and /api/runs (422)
        bad_payload = {
            "params": {
                "sys_arch": "pd-disaggregation",
                "enable_parallel_clusters": True,
            },
            "mode": "run",
        }
        v = client.post("/api/validate", json={"params": bad_payload["params"]})
        assert v.status_code == 200
        assert v.json()["valid"] is False

        launch = client.post("/api/runs", json=bad_payload)
        assert launch.status_code == 422


def test_dummy_check_clears_duration_and_blocks_roofline_full_run(tmp_path: Path):
    """A duration-based Roofline preset launched via Dummy Check must clear duration,
    select a dummy-compatible predictor, and never launch a full duration Roofline run."""
    from ui.studio.server.runner import prepare_dummy_check_params

    roofline_duration_params = {
        "sys_arch": "co-location",
        "execution_time_predictor_config_type": "roofline",
        "roofline_execution_time_predictor_config_compute_efficiency": 0.85,
        "roofline_execution_time_predictor_config_memory_efficiency": 0.9,
        "request_generator_config_type": "synthetic",
        "synthetic_request_generator_config_duration": 120.0,
        "synthetic_request_generator_config_num_requests": 500,
        "metrics_config_run_id": "roofline_dur_test",
    }

    prepared = prepare_dummy_check_params(roofline_duration_params)
    assert "synthetic_request_generator_config_duration" not in prepared
    assert prepared["synthetic_request_generator_config_num_requests"] == 2
    assert prepared["execution_time_predictor_config_type"] == "random_forrest"
    assert prepared["random_forrest_execution_time_predictor_config_enable_dummy_mode"] is True
    assert not any(k.startswith("roofline_execution_time_predictor_config_") for k in prepared)

    # Also verify via POST /api/runs with a mocked _execute so we inspect the exact CLI command
    app = create_app(outputs_dir=tmp_path, repo_root=REPO_ROOT)
    with TestClient(app) as client:
        # Reject trace_replay presets under dummy_check with HTTP 422
        trace_resp = client.post(
            "/api/runs",
            json={
                "params": {
                    "sys_arch": "co-location",
                    "request_generator_config_type": "trace_replay",
                },
                "mode": "dummy_check",
            },
        )
        assert trace_resp.status_code == 422

        # Duration-based Roofline preset launched via dummy_check runs as a fast 2-req dummy check
        presets = client.get("/api/presets").json()["presets"]
        base_preset = next(p for p in presets if p["id"] == "co-location/offline/dense_model_basic")
        roofline_preset = dict(base_preset["params"])
        roofline_preset["execution_time_predictor_config_type"] = "roofline"
        roofline_preset["roofline_execution_time_predictor_config_compute_efficiency"] = 0.85
        roofline_preset["synthetic_request_generator_config_duration"] = 180.0
        roofline_preset["synthetic_request_generator_config_num_requests"] = 1000
        roofline_preset["metrics_config_run_id"] = "roofline_dur_dummy_check"

        resp = client.post("/api/runs", json={"params": roofline_preset, "mode": "dummy_check"})
        assert resp.status_code == 202, resp.text
        job = resp.json()
        assert job["compute_predictor"] == "dummy"
        cli = job["cli_command"]
        assert "--synthetic_request_generator_config_duration" not in cli
        assert "--roofline_execution_time_predictor_config_" not in cli
        assert "--execution_time_predictor_config_type random_forrest" in cli
        assert "--random_forrest_execution_time_predictor_config_enable_dummy_mode" in cli
        assert "--synthetic_request_generator_config_num_requests 2" in cli

        # Wait for the 2-request dummy run to finish cleanly
        deadline = time.time() + 45.0
        final_job = None
        while time.time() < deadline:
            jobs = client.get("/api/jobs").json()["jobs"]
            cur = next(j for j in jobs if j["job_id"] == job["job_id"])
            if cur["status"] in {"completed", "failed", "cancelled"}:
                final_job = cur
                break
            time.sleep(0.25)
        assert final_job is not None and final_job["status"] == "completed", final_job


def test_live_dummy_check_end_to_end(tmp_path: Path):
    """Run a real Frontier dummy simulation asynchronously via POST /api/runs and verify auto-indexing."""
    app = create_app(outputs_dir=tmp_path, repo_root=REPO_ROOT)
    with TestClient(app) as client:
        presets = client.get("/api/presets").json()["presets"]
        moe_preset = next(p for p in presets if p["id"] == "co-location/online/moe_model_basic_online")
        params = dict(moe_preset["params"])
        params["synthetic_request_generator_config_num_requests"] = 2
        params["fixed_request_length_generator_config_prefill_tokens"] = 32
        params["fixed_request_length_generator_config_decode_tokens"] = 8
        params["metrics_config_run_id"] = "ui_smoke_dummy"

        resp = client.post("/api/runs", json={"params": params, "mode": "dummy_check"})
        assert resp.status_code == 202, resp.text
        job_id = resp.json()["job_id"]

        # Poll job until terminal state (max 45s)
        deadline = time.time() + 45.0
        final_job = None
        while time.time() < deadline:
            jobs = client.get("/api/jobs").json()["jobs"]
            job = next(j for j in jobs if j["job_id"] == job_id)
            if job["status"] in {"completed", "failed", "cancelled"}:
                final_job = job
                break
            time.sleep(0.3)

        assert final_job is not None, "Dummy check job did not finish in time"
        assert final_job["status"] == "completed", f"Job failed: {final_job}"

        # SSE log stream should yield lines + done event
        sse = client.get(f"/api/jobs/{job_id}/logs")
        assert sse.status_code == 200
        assert "event: status" in sse.text

        # Outputs should have been automatically indexed!
        runs = client.get("/api/runs").json()["runs"]
        assert len(runs) >= 1
        assert any("ui_smoke_dummy" in r["run_id"] for r in runs)


def test_cors_is_localhost_only_and_missing_bundle_returns_503(tmp_path: Path):
    missing = tmp_path / "no-bundle"
    missing.mkdir()
    app = create_app(outputs_dir=tmp_path / "outputs", repo_root=REPO_ROOT, static_dir=missing)
    with TestClient(app) as client:
        local = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
        assert local.status_code == 200
        assert local.headers["access-control-allow-origin"] == "http://localhost:5173"

        loopback = client.get("/api/health", headers={"Origin": "https://127.0.0.1:8443"})
        assert loopback.headers["access-control-allow-origin"] == "https://127.0.0.1:8443"

        bare = client.get("/api/health", headers={"Origin": "http://localhost"})
        assert bare.headers["access-control-allow-origin"] == "http://localhost"

        preflight = client.options(
            "/api/health",
            headers={
                "Origin": "http://127.0.0.1:3000",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers["access-control-allow-origin"] == "http://127.0.0.1:3000"

        for origin in (
            "https://evil.example",
            "http://localhost.evil.com",
            "http://127.0.0.1.evil.com",
            "http://evil.com",
        ):
            rejected = client.get("/api/health", headers={"Origin": origin})
            assert rejected.status_code == 200
            assert "access-control-allow-origin" not in rejected.headers

        blocked_preflight = client.options(
            "/api/health",
            headers={
                "Origin": "https://evil.example",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert blocked_preflight.status_code == 400
        assert blocked_preflight.headers.get("access-control-allow-origin") != "https://evil.example"

        root = client.get("/")
        assert root.status_code == 503
        assert "text/html" in root.headers["content-type"]
        assert "not built" in root.text.lower()
        assert "cd ui && npm run build:studio" in root.text

    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html>studio-ok</html>", encoding="utf-8")
    built = create_app(outputs_dir=tmp_path / "outputs", repo_root=REPO_ROOT, static_dir=dist)
    with TestClient(built) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert "studio-ok" in page.text


def test_log_segments_split_cr_lf_and_bound_long_lines():
    lines, rest = _take_log_segments("hello\r\nworld\r", limit=_LOG_SEGMENT_LIMIT, final=False)
    assert lines == ["hello"]
    assert rest == "world\r"

    lines, rest = _take_log_segments(rest + "!\n", limit=_LOG_SEGMENT_LIMIT, final=True)
    assert lines == ["world", "!"]
    assert rest == ""

    payload = "A" * (_LOG_SEGMENT_LIMIT + 100) + "\nEND"
    lines, rest = _take_log_segments(payload, limit=_LOG_SEGMENT_LIMIT, final=True)
    assert rest == ""
    assert all(len(line) <= _LOG_SEGMENT_LIMIT for line in lines)
    assert "".join(lines) == "A" * (_LOG_SEGMENT_LIMIT + 100) + "END"


def _runner_record(job_id: str) -> JobRecord:
    return JobRecord(
        job_id=job_id,
        mode="run",
        run_id=job_id,
        status="queued",
        created_at=time.time(),
        cli_command="short-cmd",
    )


def test_runner_reads_over_64kib_cr_output_without_crash(tmp_path: Path):
    async def scenario() -> None:
        runner = SimulationRunner(REPO_ROOT, tmp_path)
        record = _runner_record("longcr")
        script = (
            "import sys\n"
            "sys.stdout.write('A' * 70000 + '\\r')\n"
            "sys.stdout.write('B' * 20000 + '\\n')\n"
            "sys.stdout.write('TAIL')\n"
            "sys.stdout.flush()\n"
        )
        await runner._execute(record, [sys.executable, "-c", script])
        payload = "".join(record.logs)
        assert record.status == "completed", record.logs
        assert "LimitOverrunError" not in payload
        assert "A" * 70000 in payload
        assert "B" * 20000 in payload
        assert "TAIL" in payload
        assert all(len(line) <= _LOG_SEGMENT_LIMIT for line in record.logs)

    asyncio.run(scenario())


def test_cancel_during_spawn_reaps_process(tmp_path: Path, monkeypatch):
    async def scenario() -> None:
        runner = SimulationRunner(REPO_ROOT, tmp_path)
        record = _runner_record("cancel-race")
        holder: dict[str, asyncio.subprocess.Process] = {}
        real = asyncio.create_subprocess_exec

        async def wrapped(*args, **kwargs):
            proc = await real(*args, **kwargs)
            holder["proc"] = proc
            record._cancel_requested = True
            return proc

        monkeypatch.setattr(asyncio, "create_subprocess_exec", wrapped)
        started = time.monotonic()
        try:
            await asyncio.wait_for(
                runner._execute(
                    record,
                    [sys.executable, "-c", "import time; time.sleep(30)"],
                ),
                timeout=8.0,
            )
        finally:
            proc = holder.get("proc")
            if proc is not None and proc.returncode is None:
                proc.kill()
                await proc.wait()
        assert record.status == "cancelled", record.logs
        assert any("cancelled" in line.lower() for line in record.logs)
        assert holder["proc"].returncode is not None
        assert time.monotonic() - started < 8.0

    asyncio.run(scenario())


def test_execute_exception_does_not_leave_orphan_process(tmp_path: Path, monkeypatch):
    async def scenario() -> None:
        runner = SimulationRunner(REPO_ROOT, tmp_path)
        record = _runner_record("orphan")
        holder: dict[str, asyncio.subprocess.Process] = {}
        real = asyncio.create_subprocess_exec

        async def wrapped(*args, **kwargs):
            proc = await real(*args, **kwargs)
            holder["proc"] = proc

            async def boom(*_args, **_kwargs):
                raise RuntimeError("read failed")

            assert proc.stdout is not None
            proc.stdout.read = boom  # type: ignore[method-assign]
            return proc

        monkeypatch.setattr(asyncio, "create_subprocess_exec", wrapped)
        try:
            await asyncio.wait_for(
                runner._execute(
                    record,
                    [sys.executable, "-c", "import time; time.sleep(30)"],
                ),
                timeout=8.0,
            )
        finally:
            proc = holder.get("proc")
            if proc is not None and proc.returncode is None:
                proc.kill()
                await proc.wait()
        assert record.status == "failed"
        assert any("read failed" in line for line in record.logs)
        assert holder["proc"].returncode is not None

    asyncio.run(scenario())


def test_close_subscribers_unblocks_full_queue_and_stream(tmp_path: Path):
    record = _runner_record("queue")
    empty_q: asyncio.Queue[str | None] = asyncio.Queue(maxsize=1)
    full_q: asyncio.Queue[str | None] = asyncio.Queue(maxsize=1)
    full_q.put_nowait("oldest")
    record._subscribers.extend([empty_q, full_q])
    record.close_subscribers()
    assert empty_q.get_nowait() is None
    assert full_q.get_nowait() is None
    assert empty_q.empty()
    assert full_q.empty()

    async def scenario() -> None:
        runner = SimulationRunner(REPO_ROOT, tmp_path)
        live = _runner_record("stream")
        live.status = "running"
        runner._jobs[live.job_id] = live

        async def consume() -> list[str]:
            return [chunk async for chunk in runner.stream_logs(live.job_id)]

        task = asyncio.create_task(consume())
        for _ in range(50):
            if live._subscribers:
                break
            await asyncio.sleep(0.01)
        assert live._subscribers, "stream_logs did not subscribe"
        queue = live._subscribers[0]
        while True:
            try:
                queue.put_nowait("saturated")
            except asyncio.QueueFull:
                break
        live.close_subscribers()
        chunks = await asyncio.wait_for(task, timeout=2.0)
        assert any(chunk.startswith("event: status") for chunk in chunks)

    asyncio.run(scenario())


def test_runner_normalizes_run_id_to_match_frontier_output_paths(
    tmp_path: Path, monkeypatch
):
    async def noop_execute(_self, _record, _cmd):
        return None

    monkeypatch.setattr(SimulationRunner, "_execute", noop_execute)

    async def scenario() -> None:
        runner = SimulationRunner(REPO_ROOT, tmp_path)
        rec = runner.submit(
            {"sys_arch": "co-location", "metrics_config_run_id": "My-Exp-01"},
            mode="dummy_check",
        )
        assert rec.run_id == "my_exp_01_dummy"
        assert rec.params["metrics_config_run_id"] == "my_exp_01_dummy"

    asyncio.run(scenario())



def test_runner_reserves_distinct_ids_and_never_serves_an_earlier_job(tmp_path, monkeypatch):
    async def noop_execute(_self, _record, _cmd):
        return None

    monkeypatch.setattr(SimulationRunner, "_execute", noop_execute)

    async def scenario():
        runner = SimulationRunner(REPO_ROOT, tmp_path)
        params = {"sys_arch": "co-location", "metrics_config_run_id": "same"}
        for mode in ("run", "dummy_check"):
            first = runner.submit(params, mode=mode)
            queued = runner.submit(params, mode=mode)
            assert queued.run_id != first.run_id
            old = tmp_path / "model" / "offline_batch" / first.run_id
            old.mkdir(parents=True)
            (old / "runtime_timeline.jsonl").write_text('{"type":"sample","index":0}\n')
            restarted = SimulationRunner(REPO_ROOT, tmp_path)
            latest = restarted.submit(params, mode=mode)
            assert latest.run_id != first.run_id
            assert latest.run_id == latest.params["metrics_config_run_id"]
            assert restarted.resolve_job_timeline_path(latest.job_id) is None

    asyncio.run(scenario())
