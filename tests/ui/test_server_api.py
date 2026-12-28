import asyncio
import json
import os
import shlex
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ui.studio.server.app import create_app
from ui.studio.server.cli import format_browser_url, main as cli_main
from ui.studio.server.runner import (
    JobRecord,
    SimulationRunner,
    _LOG_SEGMENT_LIMIT,
    _take_log_segments,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
STUDIO_HEADERS = {"X-Frontier-Studio": "1"}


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
        v = client.post("/api/validate", json={"params": bad_payload["params"]}, headers=STUDIO_HEADERS)
        assert v.status_code == 200
        assert v.json()["valid"] is False

        launch = client.post("/api/runs", json=bad_payload, headers=STUDIO_HEADERS)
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
            headers=STUDIO_HEADERS,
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

        resp = client.post("/api/runs", json={"params": roofline_preset, "mode": "dummy_check"}, headers=STUDIO_HEADERS)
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

        resp = client.post("/api/runs", json={"params": params, "mode": "dummy_check"}, headers=STUDIO_HEADERS)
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
    """P1-3 & SPA hygiene: Explicit loopback/dev CORS origins only + 503 on root and non-/ SPA routes."""
    missing = tmp_path / "no-bundle"
    missing.mkdir()
    app = create_app(outputs_dir=tmp_path / "outputs", repo_root=REPO_ROOT, static_dir=missing)
    with TestClient(app) as client:
        local = client.get("/api/health", headers={"Origin": "http://localhost:5174"})
        assert local.status_code == 200
        assert local.headers["access-control-allow-origin"] == "http://localhost:5174"

        loopback = client.get("/api/health", headers={"Origin": "http://127.0.0.1:8080"})
        assert loopback.headers["access-control-allow-origin"] == "http://127.0.0.1:8080"

        preflight = client.options(
            "/api/health",
            headers={
                "Origin": "http://127.0.0.1:5174",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers["access-control-allow-origin"] == "http://127.0.0.1:5174"

        # Arbitrary unlisted localhost ports AND external origins must NOT receive CORS headers.
        for origin in (
            "http://127.0.0.1:3000",
            "https://127.0.0.1:8443",
            "http://localhost:9999",
            "https://evil.example",
            "http://localhost.evil.com",
            "http://127.0.0.1.evil.com",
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

        # Both / and nested SPA routes return 503 when unbuilt; /api/* still returns 404.
        for spa_route in ("/", "/studio", "/explorer/run1"):
            page = client.get(spa_route)
            assert page.status_code == 503
            assert "text/html" in page.headers["content-type"]
            assert "not built" in page.text.lower()
            assert "cd ui && npm run build:studio" in page.text
        assert client.get("/api/nonexistent").status_code == 404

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
    ev1 = asyncio.Event()
    ev2 = asyncio.Event()
    record._log_subscribers.extend([(ev1, [0]), (ev2, [0])])
    record.close_subscribers()
    assert ev1.is_set() and ev2.is_set()
    assert record._log_closed is True

    async def scenario() -> None:
        runner = SimulationRunner(REPO_ROOT, tmp_path)
        live = _runner_record("stream")
        live.status = "running"
        runner._jobs[live.job_id] = live

        async def consume() -> list[str]:
            return [chunk async for chunk in runner.stream_logs(live.job_id)]

        task = asyncio.create_task(consume())
        for _ in range(50):
            if live._log_subscribers:
                break
            await asyncio.sleep(0.01)
        assert live._log_subscribers, "stream_logs did not subscribe"
        live.append_log("burst-line")
        live.close_subscribers()
        chunks = await asyncio.wait_for(task, timeout=2.0)
        assert any("burst-line" in chunk for chunk in chunks)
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


def test_csrf_origin_host_bearer_auth_and_cli_remote_guard(tmp_path: Path):
    """P1-3: Require X-Frontier-Studio header + Origin/Host check; enforce auth token & CLI remote opt-in."""
    app = create_app(outputs_dir=tmp_path / "outputs", repo_root=REPO_ROOT)
    with TestClient(app) as client:
        # Missing CSRF header -> 403 on all mutating POSTs
        assert client.post("/api/runs/refresh").status_code == 403
        assert client.post("/api/validate", json={"params": {}}).status_code == 403
        assert client.post("/api/runs", json={"params": {}, "mode": "run"}).status_code == 403
        assert client.post("/api/jobs/nonexistent/cancel").status_code == 403

        # Disallowed Origin on POST even with custom header -> 403
        assert (
            client.post(
                "/api/runs/refresh",
                headers={**STUDIO_HEADERS, "Origin": "https://evil.example"},
            ).status_code
            == 403
        )
        # Cross-site Sec-Fetch-Site -> 403
        assert (
            client.post(
                "/api/runs/refresh",
                headers={**STUDIO_HEADERS, "Sec-Fetch-Site": "cross-site"},
            ).status_code
            == 403
        )
        # DNS-rebinding Host header -> 403
        assert (
            client.get("/api/health", headers={"Host": "attacker.example:8080"}).status_code == 403
        )

    # Bearer token mode
    secured = create_app(
        outputs_dir=tmp_path / "outputs",
        repo_root=REPO_ROOT,
        auth_token="super-secret-token",
        allow_remote=True,
    )
    with TestClient(secured) as client:
        assert client.get("/api/health").status_code == 401
        assert client.get("/api/health", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert (
            client.get("/api/health", headers={"Authorization": "Bearer super-secret-token"}).status_code
            == 200
        )
        assert (
            client.post(
                "/api/runs/refresh",
                headers={**STUDIO_HEADERS, "Authorization": "Bearer super-secret-token"},
            ).status_code
            == 200
        )

    # CLI must refuse non-loopback --host without --allow-remote + --auth-token
    with pytest.raises(SystemExit) as exc_info:
        cli_main(["--host", "0.0.0.0", "--no-open"])
    assert exc_info.value.code == 2
    with pytest.raises(SystemExit) as exc_info2:
        cli_main(["--host", "0.0.0.0", "--allow-remote", "--no-open"])
    assert exc_info2.value.code == 2

    # Browser URL normalizes wildcard bind hosts to 127.0.0.1
    assert format_browser_url("0.0.0.0", 8080) == "http://127.0.0.1:8080"
    assert format_browser_url("::", 9000) == "http://127.0.0.1:9000"
    assert format_browser_url("::1", 8080) == "http://[::1]:8080"


def test_runner_serializes_enforced_output_dir_and_run_id_last(tmp_path: Path, monkeypatch):
    """P0-1 & P0-2: Enforced output_dir and run_id always serialize LAST and forbidden fields are stripped."""
    async def noop_execute(_self, _record, _cmd):
        return None

    monkeypatch.setattr(SimulationRunner, "_execute", noop_execute)

    async def scenario() -> None:
        runner = SimulationRunner(REPO_ROOT, tmp_path)
        rec = runner.submit(
            {
                "metrics_config_output_dir": "outputs/attempt_early",
                "metrics_config_run_id": "early_id",
                "metrics_config_cache_dir": "/tmp/evil_cache",
                "enable_cluster_event_logging": True,
                "cluster_event_log_dir": "/tmp/evil_logs",
                "sys_arch": "co-location",
            },
            mode="run",
        )
        tokens = shlex.split(rec.cli_command)
        assert "--metrics_config_cache_dir" not in tokens
        assert "/tmp/evil_logs" not in tokens
        assert tokens[-4:] == [
            "--metrics_config_output_dir",
            str(tmp_path.resolve()),
            "--metrics_config_run_id",
            "early_id",
        ]
        log_idx = tokens.index("--cluster_event_log_dir")
        assert Path(tokens[log_idx + 1]).resolve().is_relative_to(tmp_path.resolve())

    asyncio.run(scenario())


def test_cancel_kills_child_process_group_and_shutdown_awaits_tasks(tmp_path: Path):
    """P1-4: Cancel terminates entire child process group (grandchild included) and shutdown awaits tasks."""
    if os.name != "posix":
        pytest.skip("POSIX process-group test")

    async def scenario() -> None:
        runner = SimulationRunner(REPO_ROOT, tmp_path)
        pid_file = tmp_path / "grandchild.pid"
        script = (
            "import subprocess, sys, time; "
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
            f"open({str(pid_file)!r}, 'w').write(str(p.pid)); "
            "time.sleep(60)"
        )
        rec = JobRecord(
            job_id="pgtest",
            mode="run",
            run_id="pgtest",
            status="queued",
            created_at=time.time(),
            params={"sys_arch": "co-location"},
        )
        runner._jobs[rec.job_id] = rec
        task = asyncio.create_task(runner._execute(rec, [sys.executable, "-c", script]))
        runner._tasks.add(task)
        task.add_done_callback(runner._tasks.discard)

        deadline = time.monotonic() + 10.0
        while not pid_file.is_file() and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        assert pid_file.is_file(), "Grandchild PID file was not created"
        grandchild_pid = int(pid_file.read_text().strip())

        await runner.shutdown()
        assert len(runner._tasks) == 0
        assert rec.status == "cancelled"

        # Give OS a short window to reap the grandchild process
        reaped = False
        for _ in range(40):
            try:
                os.kill(grandchild_pid, 0)
            except ProcessLookupError:
                reaped = True
                break
            await asyncio.sleep(0.05)
        assert reaped, f"Grandchild process {grandchild_pid} survived shutdown"

    asyncio.run(scenario())


def test_setup_error_transitions_job_to_failed_and_closes_subscribers(tmp_path: Path, monkeypatch):
    """P1-5: Setup failures (e.g. mkdir OSError) must transition job to failed and unblock subscribers."""
    async def scenario() -> None:
        runner = SimulationRunner(REPO_ROOT, tmp_path)
        rec = JobRecord(
            job_id="failsetup",
            mode="run",
            run_id="failsetup",
            status="queued",
            created_at=time.time(),
            params={"sys_arch": "co-location"},
        )
        runner._jobs[rec.job_id] = rec
        ev = asyncio.Event()
        rec._log_subscribers.append((ev, [0]))

        orig_mkdir = Path.mkdir

        def failing_mkdir(self, *args, **kwargs):
            if ".live_runtime" in str(self):
                raise PermissionError("simulated read-only outputs_dir")
            return orig_mkdir(self, *args, **kwargs)

        monkeypatch.setattr(Path, "mkdir", failing_mkdir)
        await runner._execute(rec, [sys.executable, "-c", "print('never')"])
        assert rec.status == "failed"
        assert rec.finished_at is not None
        assert any("simulated read-only outputs_dir" in ln for ln in rec.logs)
        assert ev.is_set()
        assert rec._log_closed is True

    asyncio.run(scenario())


def test_runner_bounds_retained_terminal_jobs_and_rejects_pointer_escape(tmp_path: Path):
    """P1-6 & P1-2: Bound retained terminal jobs and reject timeline pointer files pointing outside outputs_dir."""
    async def scenario() -> None:
        outputs = tmp_path / "outputs"
        outputs.mkdir()
        outside = tmp_path / "outside.jsonl"
        outside.write_text('{"type":"meta"}\n{"type":"sample","index":0}\n')

        runner = SimulationRunner(REPO_ROOT, outputs, max_retained_terminal_jobs=3)

        # P1-2: Pointer escaping outputs_dir must be refused
        live_dir = outputs / ".live_runtime"
        live_dir.mkdir(parents=True)
        ptr = live_dir / "esc.path"
        ptr.write_text(str(outside.resolve()))
        esc_rec = JobRecord(
            job_id="esc",
            mode="run",
            run_id="esc",
            status="running",
            created_at=time.time(),
            params={"sys_arch": "co-location"},
            timeline_pointer_path=ptr,
        )
        runner._jobs[esc_rec.job_id] = esc_rec
        assert runner.resolve_job_timeline_path("esc") is None
        assert runner.read_job_runtime("esc")["available"] is False

        # P1-6: Bound retained terminal jobs to 3 (while keeping running job 'esc')
        for idx in range(5):
            rec = JobRecord(
                job_id=f"done_{idx}",
                mode="run",
                run_id=f"done_{idx}",
                status="completed",
                created_at=float(idx),
                finished_at=float(idx + 1),
                params={"sys_arch": "co-location"},
            )
            rec.append_log(f"line {idx}")
            runner._jobs[rec.job_id] = rec
        runner._prune_terminal_jobs()
        retained_terminal = sorted(
            j.job_id for j in runner._jobs.values() if j.status == "completed"
        )
        assert retained_terminal == ["done_2", "done_3", "done_4"]
        assert "esc" in runner._jobs

    asyncio.run(scenario())


def test_g2_p1_3_runner_refuses_symlinked_live_runtime_dir(tmp_path: Path):
    """G2-P1-3: Refuse symlinked outputs/.live_runtime without creating/unlinking files outside outputs_dir."""
    async def scenario() -> None:
        outputs = tmp_path / "outputs"
        outputs.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        sentinel = outside / "symlinkjob.path"
        sentinel.write_text("do-not-delete")
        (outputs / ".live_runtime").symlink_to(outside)

        runner = SimulationRunner(REPO_ROOT, outputs)
        rec = JobRecord(
            job_id="symlinkjob",
            mode="run",
            run_id="symlinkjob",
            status="queued",
            created_at=time.time(),
            params={"sys_arch": "co-location"},
        )
        runner._jobs[rec.job_id] = rec
        await runner._execute(rec, [sys.executable, "-c", "print('should-not-run')"])
        assert rec.status == "failed"
        assert any("symlinked .live_runtime" in line for line in rec.logs)
        assert sentinel.is_file() and sentinel.read_text() == "do-not-delete"

    asyncio.run(scenario())


def test_g2_p1_5_session_cookie_auth_replaces_query_token(tmp_path: Path):
    """G2-P1-5: Mint HttpOnly SameSite=Strict Path=/api/ cookie via POST /api/auth/session and reject ?token=."""
    outputs = tmp_path / "outputs"
    run_dir = outputs / "demo_run"
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps({"sys_arch": "co-location"}))
    (run_dir / "request_metrics.csv").write_text("Request Id,ttft,tpot\n0,12.0,2.0\n")
    (run_dir / "chrome_trace.json").write_text(json.dumps({"traceEvents": []}))

    secured = create_app(
        outputs_dir=outputs,
        repo_root=REPO_ROOT,
        auth_token="super-secret-token",
        allow_remote=True,
    )
    with TestClient(secured) as client:
        # Query-string ?token= must be rejected everywhere (never leak bearer tokens in URLs)
        assert client.get("/api/runs/demo_run/requests.csv?token=super-secret-token").status_code == 401
        assert client.get("/api/runs/demo_run/trace?token=super-secret-token").status_code == 401

        # POST /api/auth/session requires valid bearer token + CSRF header
        assert client.post("/api/auth/session", headers=STUDIO_HEADERS).status_code == 401
        assert (
            client.post(
                "/api/auth/session",
                headers={"Authorization": "Bearer super-secret-token"},
            ).status_code
            == 403
        )
        resp = client.post(
            "/api/auth/session",
            headers={**STUDIO_HEADERS, "Authorization": "Bearer super-secret-token"},
        )
        assert resp.status_code == 200
        set_cookie = resp.headers.get("set-cookie", "")
        assert "frontier_studio_session=" in set_cookie
        assert "httponly" in set_cookie.lower()
        assert "samesite=strict" in set_cookie.lower()
        assert "path=/api/" in set_cookie.lower()
        assert "super-secret-token" not in set_cookie

        # Streaming/download GET endpoints accept the HttpOnly cookie without Authorization header
        csv_resp = client.get("/api/runs/demo_run/requests.csv")
        assert csv_resp.status_code == 200
        assert "Request Id,ttft,tpot" in csv_resp.text
        trace_resp = client.get("/api/runs/demo_run/trace")
        assert trace_resp.status_code == 200

        # Non-streaming JSON endpoints still require Authorization: Bearer (cookie alone is rejected)
        assert client.get("/api/health").status_code == 401


def test_g2_p1_6_reaps_grandchild_after_leader_exit_and_cancels_queued_task_immediately(tmp_path: Path):
    """G2-P1-6: Reap descendants even after leader exit and immediately cancel queued tasks."""
    if os.name != "posix":
        pytest.skip("POSIX process-group test")

    async def scenario() -> None:
        # Part A: Leader spawns grandchild holding stdout open, then leader exits immediately
        runner = SimulationRunner(REPO_ROOT, tmp_path / "orphan_test")
        pid_file = tmp_path / "orphan_grandchild.pid"
        script = (
            "import os, subprocess, sys; "
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
            f"open({str(pid_file)!r}, 'w').write(str(p.pid)); "
            "os._exit(0)"
        )
        rec = JobRecord(
            job_id="orphan",
            mode="run",
            run_id="orphan",
            status="queued",
            created_at=time.time(),
            params={"sys_arch": "co-location"},
        )
        runner._jobs[rec.job_id] = rec
        task = asyncio.create_task(runner._execute(rec, [sys.executable, "-c", script]))
        rec._task = task
        runner._tasks.add(task)
        task.add_done_callback(runner._tasks.discard)

        deadline = time.monotonic() + 10.0
        while not pid_file.is_file() and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        assert pid_file.is_file(), "Orphan grandchild PID file was not created"
        grandchild_pid = int(pid_file.read_text().strip())
        # Wait briefly so the leader definitely exits while grandchild still holds stdout pipe
        await asyncio.sleep(0.2)

        t0 = time.monotonic()
        await asyncio.wait_for(runner.shutdown(), timeout=6.0)
        assert time.monotonic() - t0 < 5.5
        assert len(runner._tasks) == 0

        reaped = False
        for _ in range(40):
            try:
                os.kill(grandchild_pid, 0)
            except ProcessLookupError:
                reaped = True
                break
            await asyncio.sleep(0.05)
        assert reaped, f"Orphan grandchild {grandchild_pid} survived shutdown"

        # Part B: Cancelling queued jobs cancels their asyncio.Tasks immediately
        qrunner = SimulationRunner(REPO_ROOT, tmp_path / "queue_test", max_concurrent=1)
        blocker = JobRecord(
            job_id="blocker",
            mode="run",
            run_id="blocker",
            status="queued",
            created_at=time.time(),
            params={"sys_arch": "co-location"},
        )
        qrunner._jobs[blocker.job_id] = blocker
        btask = asyncio.create_task(
            qrunner._execute(blocker, [sys.executable, "-c", "import time; time.sleep(30)"])
        )
        blocker._task = btask
        qrunner._tasks.add(btask)
        btask.add_done_callback(qrunner._tasks.discard)
        while blocker.status != "running":
            await asyncio.sleep(0.02)

        queued_ids = []
        for idx in range(4):
            qrec = JobRecord(
                job_id=f"q_{idx}",
                mode="run",
                run_id=f"q_{idx}",
                status="queued",
                created_at=time.time(),
                params={"sys_arch": "co-location"},
            )
            qrunner._jobs[qrec.job_id] = qrec
            qtask = asyncio.create_task(
                qrunner._execute(qrec, [sys.executable, "-c", "print('never')"])
            )
            qrec._task = qtask
            qrunner._tasks.add(qtask)
            qtask.add_done_callback(qrunner._tasks.discard)
            queued_ids.append(qrec.job_id)

        await asyncio.sleep(0.05)
        assert len(qrunner._tasks) == 5
        for qid in queued_ids:
            await qrunner.cancel(qid)
        await asyncio.sleep(0.1)
        # All 4 queued tasks must have been cancelled and removed while blocker is still running
        assert len(qrunner._tasks) == 1
        await qrunner.shutdown()
        assert len(qrunner._tasks) == 0

    asyncio.run(scenario())


def test_g2_p1_14_log_stream_monotonic_seq_and_after_seq_across_truncation(tmp_path: Path):
    """G2-P1-14: Monotonic log sequence IDs prevent missed/duplicated lines across 5000->4000 buffer truncation."""
    async def scenario() -> None:
        runner = SimulationRunner(REPO_ROOT, tmp_path)
        rec = _runner_record("seqjob")
        rec.status = "completed"
        for i in range(1, 5051):
            rec.append_log(f"line-{i}")
        runner._jobs[rec.job_id] = rec
        # Ring buffer truncated to 4000 lines, but monotonic seqs reach 5050
        assert len(rec._log_entries) <= 5000
        assert rec._log_entries[-1] == (5050, "line-5050")

        chunks = [c async for c in runner.stream_logs("seqjob", after_seq=5040)]
        data_payloads = [
            json.loads(c.removeprefix("data: ").strip())
            for c in chunks
            if c.startswith("data: ")
        ]
        assert [p["seq"] for p in data_payloads] == list(range(5041, 5051))
        assert [p["line"] for p in data_payloads] == [f"line-{i}" for i in range(5041, 5051)]

    asyncio.run(scenario())


def test_r2_p1_9_long_255_byte_run_id_stays_within_255_bytes_after_dummy_and_dedup_suffixes(
    tmp_path: Path, monkeypatch
):
    """R2-P1-9: A 255-byte run_id must not overflow 255 UTF-8 bytes after _dummy or _2 suffixing."""
    async def noop_execute(_self, _record, _cmd):
        return None

    monkeypatch.setattr(SimulationRunner, "_execute", noop_execute)

    async def scenario() -> None:
        runner = SimulationRunner(REPO_ROOT, tmp_path)
        max_id = "r" * 255
        rec_dummy_1 = runner.submit(
            {"sys_arch": "co-location", "metrics_config_run_id": max_id},
            mode="dummy_check",
        )
        rec_dummy_2 = runner.submit(
            {"sys_arch": "co-location", "metrics_config_run_id": max_id},
            mode="dummy_check",
        )
        rec_full_1 = runner.submit(
            {"sys_arch": "co-location", "metrics_config_run_id": max_id},
            mode="run",
        )
        rec_full_2 = runner.submit(
            {"sys_arch": "co-location", "metrics_config_run_id": max_id},
            mode="run",
        )
        all_ids = [rec_dummy_1.run_id, rec_dummy_2.run_id, rec_full_1.run_id, rec_full_2.run_id]
        assert len(set(all_ids)) == 4
        for rid in all_ids:
            assert len(rid.encode("utf-8")) <= 255, f"run_id overflowed 255 bytes: {len(rid)}"
        assert rec_dummy_1.run_id.endswith("_dummy")
        assert rec_dummy_2.run_id.endswith("_2")
        assert rec_full_2.run_id.endswith("_2")

    asyncio.run(scenario())


def test_r2_p1_10_natural_leader_exit_bounds_stdout_drain_and_reaps_descendants(tmp_path: Path):
    """R2-P1-10: Natural leader exit must neither hang on grandchild-held stdout nor leak redirected grandchildren."""
    if os.name != "posix":
        pytest.skip("POSIX process-group test")

    async def _assert_reaped(pid: int) -> None:
        reaped = False
        for _ in range(40):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                reaped = True
                break
            await asyncio.sleep(0.05)
        assert reaped, f"Descendant PID {pid} leaked after natural leader exit"

    async def scenario() -> None:
        # Repro A: Leader spawns grandchild inheriting stdout FD, then exits naturally (rc=0)
        runner_a = SimulationRunner(REPO_ROOT, tmp_path / "repro_a", max_concurrent=1)
        pid_a = tmp_path / "gc_a.pid"
        script_a = (
            "import subprocess, sys; "
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
            f"open({str(pid_a)!r}, 'w').write(str(p.pid)); "
            "print('leader-done', flush=True)"
        )
        rec_a = _runner_record("repro_a")
        runner_a._jobs[rec_a.job_id] = rec_a
        await asyncio.wait_for(
            runner_a._execute(rec_a, [sys.executable, "-c", script_a]),
            timeout=6.0,
        )
        assert rec_a.status == "completed"
        assert any("leader-done" in ln for ln in rec_a.logs)
        await _assert_reaped(int(pid_a.read_text().strip()))
        # Semaphore must have been released
        assert not runner_a._get_semaphore().locked()

        # Repro B: Leader spawns grandchild redirecting stdout to DEVNULL, then exits naturally (rc=0)
        runner_b = SimulationRunner(REPO_ROOT, tmp_path / "repro_b", max_concurrent=1)
        pid_b = tmp_path / "gc_b.pid"
        script_b = (
            "import subprocess, sys; "
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], "
            "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
            f"open({str(pid_b)!r}, 'w').write(str(p.pid)); "
            "print('leader-b-done', flush=True)"
        )
        rec_b = _runner_record("repro_b")
        runner_b._jobs[rec_b.job_id] = rec_b
        await asyncio.wait_for(
            runner_b._execute(rec_b, [sys.executable, "-c", script_b]),
            timeout=6.0,
        )
        assert rec_b.status == "completed"
        await _assert_reaped(int(pid_b.read_text().strip()))
        assert not runner_b._get_semaphore().locked()

    asyncio.run(scenario())


def test_r2_p1_14_slow_live_subscriber_drops_zero_lines_across_1002_burst(tmp_path: Path):
    """R2-P1-14: Cursor-driven Event-based stream_logs drops 0 lines even for a slow subscriber across 1002+ lines."""
    async def scenario() -> None:
        runner = SimulationRunner(REPO_ROOT, tmp_path)
        rec = _runner_record("burst1002")
        rec.status = "running"
        runner._jobs[rec.job_id] = rec

        stream = runner.stream_logs("burst1002")
        # Subscribe and read first line, then pause while 1002 lines burst and job closes
        rec.append_log("line-1")
        first_chunk = await stream.__anext__()
        assert json.loads(first_chunk.removeprefix("data: ").strip()) == {"seq": 1, "line": "line-1"}

        for seq in range(2, 1003):
            rec.append_log(f"line-{seq}")
        rec.status = "completed"
        rec.close_subscribers()

        received = [1]
        async for chunk in stream:
            if chunk.startswith("data: "):
                payload = json.loads(chunk.removeprefix("data: ").strip())
                received.append(payload["seq"])
        assert received == list(range(1, 1003))

    asyncio.run(scenario())


def test_r3_p1_6_subscriber_pinned_ring_buffer_trim_disconnect_and_explicit_gap(
    tmp_path: Path, monkeypatch
):
    """R3-P1-6: Active SSE subscribers pin unread lines across 5000+ trims, release on catch-up/disconnect, and emit event: gap when truncated."""
    import ui.studio.server.runner as runner_mod

    async def scenario() -> None:
        runner = SimulationRunner(REPO_ROOT, tmp_path)

        # (a) 5,001-line burst while subscriber is paused -> 0 lines dropped
        rec_a = _runner_record("pin5001")
        rec_a.status = "running"
        runner._jobs[rec_a.job_id] = rec_a
        stream_a = runner.stream_logs("pin5001")
        rec_a.append_log("line-1")
        first = await stream_a.__anext__()
        assert json.loads(first.removeprefix("data: ").strip())["seq"] == 1
        for seq in range(2, 5002):
            rec_a.append_log(f"line-{seq}")
        rec_a.status = "completed"
        rec_a.close_subscribers()
        seqs_a = [1]
        async for chunk in stream_a:
            if chunk.startswith("data: "):
                seqs_a.append(json.loads(chunk.removeprefix("data: ").strip())["seq"])
            assert not chunk.startswith("event: gap")
        assert seqs_a == list(range(1, 5002))
        # After subscriber finishes/disconnects, buffer trims back to 4,000
        assert len(rec_a._log_entries) == 4000

        # (b) Multiple trims (>10,000 lines) + post-catch-up trim
        rec_b = _runner_record("pin10500")
        rec_b.status = "running"
        runner._jobs[rec_b.job_id] = rec_b
        stream_b = runner.stream_logs("pin10500")
        rec_b.append_log("line-1")
        assert json.loads((await stream_b.__anext__()).removeprefix("data: ").strip())["seq"] == 1
        for seq in range(2, 10501):
            rec_b.append_log(f"line-{seq}")
        assert len(rec_b._log_entries) >= 10499
        seqs_b = [1]
        for _ in range(10499):
            chunk = await stream_b.__anext__()
            seqs_b.append(json.loads(chunk.removeprefix("data: ").strip())["seq"])
        assert seqs_b == list(range(1, 10501))
        # Once caught up, buffer trims back to 4,000 even while still connected
        await asyncio.sleep(0)
        rec_b.status = "completed"
        rec_b.close_subscribers()
        _ = [c async for c in stream_b]
        assert len(rec_b._log_entries) == 4000

        # (c) Concurrent fast + slow subscribers + (d) slow disconnect frees memory back to 4,000
        rec_c = _runner_record("fast_slow")
        rec_c.status = "running"
        runner._jobs[rec_c.job_id] = rec_c
        fast = runner.stream_logs("fast_slow")
        slow = runner.stream_logs("fast_slow")
        rec_c.append_log("line-1")
        assert json.loads((await fast.__anext__()).removeprefix("data: ").strip())["seq"] == 1
        assert json.loads((await slow.__anext__()).removeprefix("data: ").strip())["seq"] == 1
        for seq in range(2, 6002):
            rec_c.append_log(f"line-{seq}")
        # Fast consumer catches up while slow stays pinned at seq=1
        fast_seqs = [1]
        for _ in range(6000):
            chunk = await fast.__anext__()
            fast_seqs.append(json.loads(chunk.removeprefix("data: ").strip())["seq"])
        assert fast_seqs == list(range(1, 6002))
        assert len(rec_c._log_entries) >= 6000  # still pinned for slow
        # Disconnect slow consumer -> memory immediately trims back to 4,000
        await slow.aclose()
        assert len(rec_c._log_entries) == 4000
        rec_c.status = "completed"
        rec_c.close_subscribers()
        _ = [c async for c in fast]

        # (e) Explicit event: gap on stale after_seq AND on hard cap overflow
        stale_chunks = [c async for c in runner.stream_logs("fast_slow", after_seq=10)]
        gap_chunks = [c for c in stale_chunks if c.startswith("event: gap")]
        assert len(gap_chunks) == 1
        gap_data = json.loads(gap_chunks[0].split("data: ", 1)[1].strip())
        assert gap_data == {"dropped_from": 11, "dropped_to": 2001, "dropped_count": 1991}
        first_data_after_gap = next(c for c in stale_chunks if c.startswith("data: "))
        assert json.loads(first_data_after_gap.removeprefix("data: ").strip())["seq"] == 2002

        # Hard cap overflow emits explicit event: gap
        monkeypatch.setattr(runner_mod, "MAX_PINNED_LOG_ENTRIES", 4500)
        rec_cap = _runner_record("hardcap")
        rec_cap.status = "running"
        runner._jobs[rec_cap.job_id] = rec_cap
        cap_stream = runner.stream_logs("hardcap")
        rec_cap.append_log("line-1")
        assert json.loads((await cap_stream.__anext__()).removeprefix("data: ").strip())["seq"] == 1
        for seq in range(2, 5502):
            rec_cap.append_log(f"line-{seq}")
        assert len(rec_cap._log_entries) <= 4500
        rec_cap.status = "completed"
        rec_cap.close_subscribers()
        cap_chunks = [c async for c in cap_stream]
        cap_gaps = [c for c in cap_chunks if c.startswith("event: gap")]
        assert len(cap_gaps) == 1
        cap_gap = json.loads(cap_gaps[0].split("data: ", 1)[1].strip())
        assert cap_gap["dropped_from"] == 2
        assert cap_gap["dropped_count"] > 0

    asyncio.run(scenario())


def test_r4_p1_4_pruning_terminal_job_defers_log_clear_for_active_subscriber_and_empty_buffer_emits_gap(
    tmp_path: Path,
):
    """R4-P1-4: Pruning a completed job must not wipe unread logs for active subscribers; empty buffer emits event: gap."""
    runner = SimulationRunner(repo_root=REPO_ROOT, outputs_dir=tmp_path, max_retained_terminal_jobs=1)

    async def scenario():
        rec = _runner_record("prune_active")
        rec.status = "running"
        rec.finished_at = 1.0
        runner._jobs[rec.job_id] = rec
        stream = runner.stream_logs("prune_active")
        rec.append_log("line-1")
        assert json.loads((await stream.__anext__()).removeprefix("data: ").strip())["seq"] == 1
        for seq in range(2, 101):
            rec.append_log(f"line-{seq}")
        rec.status = "completed"

        # Add a newer terminal job and trigger eviction while `stream` is paused at seq=1
        newer = _runner_record("prune_newer")
        newer.status = "completed"
        newer.finished_at = 2.0
        runner._jobs[newer.job_id] = newer
        runner._prune_terminal_jobs()

        # Job is removed from self._jobs, but its log entries remain until subscriber drains
        assert "prune_active" not in runner._jobs
        assert rec._pruned is True
        assert len(rec._log_entries) == 100

        seqs = [1]
        async for chunk in stream:
            if chunk.startswith("data: "):
                seqs.append(json.loads(chunk.removeprefix("data: ").strip())["seq"])
            assert not chunk.startswith("event: gap")
        assert seqs == list(range(1, 101))
        # Once the last subscriber exits, deferred cleanup frees all entries
        assert len(rec._log_entries) == 0

        # Empty entries while _next_log_seq > last_sent_seq + 1 must emit explicit event: gap
        cleared = _runner_record("cleared_gap")
        cleared.status = "completed"
        runner._jobs[cleared.job_id] = cleared
        for seq in range(1, 21):
            cleared.append_log(f"line-{seq}")
        cleared._log_entries.clear()
        chunks = [c async for c in runner.stream_logs("cleared_gap", after_seq=5)]
        gap_chunks = [c for c in chunks if c.startswith("event: gap")]
        assert len(gap_chunks) == 1
        gap_data = json.loads(gap_chunks[0].split("data: ", 1)[1].strip())
        assert gap_data == {"dropped_from": 6, "dropped_to": 20, "dropped_count": 15}

    asyncio.run(scenario())
