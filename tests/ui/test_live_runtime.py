"""End-to-end tests for Live Runtime incremental timeline streaming and persistence."""

from __future__ import annotations

import os
import time
from pathlib import Path

from fastapi.testclient import TestClient

from frontier.metrics.runtime_timeline import runtime_timeline_enabled
from ui.studio.server.app import create_app


REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_changing_load_trace(path: Path, *, with_shared_prefix: bool = False) -> None:
    """Create a changing-load trace: quiet start -> heavy burst -> quiet drain."""
    rows = ["arrived_at,num_prefill_tokens,num_decode_tokens,block_hash_ids"]
    # Phase 1 (0.0s..1.0s): light load (2 requests)
    t = 0.0
    for i in range(2):
        hashes = "100|101|102|103" if with_shared_prefix else ""
        rows.append(f"{t:.6f},64,24,{hashes}")
        t += 0.5
    # Phase 2 (1.0s..3.0s): burst of 48 requests (24 req/s) exceeding batch_size_cap=4
    t = 1.0
    for i in range(48):
        hashes = "100|101|102|103" if with_shared_prefix else ""
        rows.append(f"{t:.6f},64,24,{hashes}")
        t += 0.04
    # Phase 3 (5.0s..6.0s): light tail after queue drains
    t = 5.0
    for i in range(2):
        hashes = "100|101|102|103" if with_shared_prefix else ""
        rows.append(f"{t:.6f},64,24,{hashes}")
        t += 0.5
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_runtime_timeline_disabled_by_default(monkeypatch):
    monkeypatch.delenv("FRONTIER_RUNTIME_TIMELINE", raising=False)
    assert runtime_timeline_enabled() is False


def test_changing_load_live_runtime_builds_and_drains_before_completion_and_persists(
    tmp_path: Path,
):
    """Verify a changing-load run streams incremental scheduler samples BEFORE the job
    finishes, shows the waiting queue building and draining, reports prefix cache N/A
    when disabled, and keeps the exact same timeline available after completion."""
    trace_path = tmp_path / "changing_load.csv"
    _write_changing_load_trace(trace_path, with_shared_prefix=False)
    outputs_dir = tmp_path / "outputs"

    app = create_app(outputs_dir=outputs_dir, repo_root=REPO_ROOT)
    with TestClient(app) as client:
        presets = client.get("/api/presets").json()["presets"]
        base_preset = next(p for p in presets if p["id"] == "co-location/offline/dense_model_basic")
        params = dict(base_preset["params"])
        params["request_generator_config_type"] = "trace_replay"
        params["trace_request_generator_config_trace_file"] = str(trace_path)
        params["vllm_v1_scheduler_config_batch_size_cap"] = 4
        params["vllm_v1_scheduler_config_enable_prefix_caching"] = False
        params["random_forrest_execution_time_predictor_config_enable_dummy_mode"] = True
        params["random_forrest_execution_time_predictor_config_dummy_execution_time_ms"] = 10.0
        params["metrics_config_run_id"] = "changing_load_live"
        params["metrics_config_store_plots"] = False
        params["metrics_config_enable_chrome_trace"] = False

        resp = client.post("/api/runs", json={"params": params, "mode": "run"})
        assert resp.status_code == 202, resp.text
        job_id = resp.json()["job_id"]
        run_id = resp.json()["run_id"]

        seen_samples_while_running = 0
        seen_queue_building_while_running = False
        final_status = None

        deadline = time.time() + 60.0
        while time.time() < deadline:
            rt = client.get(f"/api/jobs/{job_id}/runtime").json()
            status = rt["status"]
            samples = rt["samples"]
            if status == "running" and len(samples) > 0:
                seen_samples_while_running = max(seen_samples_while_running, len(samples))
                if any(s["waiting_requests"] > 0 for s in samples):
                    seen_queue_building_while_running = True
            if status in {"completed", "failed", "cancelled"}:
                final_status = status
                break
            time.sleep(0.05)

        assert final_status == "completed", f"Expected completed, got {final_status}"
        assert seen_samples_while_running > 0, (
            "Expected incremental runtime samples to arrive BEFORE the job finished"
        )
        assert seen_queue_building_while_running, (
            "Expected waiting queue buildup to be observed while job was still running"
        )

        job_rt = client.get(f"/api/jobs/{job_id}/runtime").json()
        assert job_rt["available"] is True
        samples = job_rt["samples"]
        assert len(samples) >= 5

        # Queue built during the burst and drained by the end of the run
        waiting_series = [s["waiting_requests"] for s in samples]
        running_series = [s["running_requests"] for s in samples]
        assert max(waiting_series) >= 10, f"Expected queue buildup, got waiting={waiting_series}"
        assert max(running_series) >= 1
        assert waiting_series[-1] == 0
        assert running_series[-1] == 0

        # Simulated time strictly advances across windows
        sim_times = [s["sim_time_s"] for s in samples]
        assert sim_times == sorted(sim_times)
        assert sim_times[-1] > sim_times[0]

        # Demand, latency (separate TTFT & TPOT), and throughput metrics populated
        assert max(s["arrival_rate_rps"] for s in samples) > 0
        assert max(s["completed_rps"] for s in samples) > 0
        assert max(s["output_tokens_per_s"] for s in samples) > 0
        assert max(s["total_tokens_per_s"] for s in samples) >= max(
            s["output_tokens_per_s"] for s in samples
        )
        assert any(s["ttft_p50_ms"] is not None and s["ttft_p95_ms"] is not None for s in samples)
        assert any(s["tpot_p50_ms"] is not None and s["tpot_p95_ms"] is not None for s in samples)

        # Prefix caching disabled -> hit rate must be None (N/A) on every window
        assert all(s["prefix_cache_enabled"] is False for s in samples)
        assert all(s["prefix_cache_hit_rate"] is None for s in samples)

        # Exact same timeline remains available after completion via /api/runs/{run_id}/runtime
        runs = client.post("/api/runs/refresh").json()["runs"]
        matched = next(r for r in runs if r["run_id"] == run_id)
        assert matched["has_runtime_timeline"] is True

        run_rt = client.get(f"/api/runs/{run_id}/runtime").json()
        assert run_rt["available"] is True
        assert run_rt["samples"] == job_rt["samples"]
        assert run_rt["meta"] == job_rt["meta"]


def test_prefix_cache_hit_rate_recorded_per_window_and_na_when_no_queries(tmp_path: Path):
    """Verify prefix cache hit rate is hit_blocks/query_blocks when enabled and N/A on empty windows."""
    trace_path = tmp_path / "prefix_trace.csv"
    rows = ["arrived_at,num_prefill_tokens,num_decode_tokens,session_id,block_hash_ids"]
    # Two bursts sharing identical session & prefix hashes separated by a quiet gap
    for t in [0.0, 0.05, 0.1, 0.15, 2.0, 2.05]:
        rows.append(f"{t:.6f},64,8,7,10|11|12|13")
    trace_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    outputs_dir = tmp_path / "outputs"
    app = create_app(outputs_dir=outputs_dir, repo_root=REPO_ROOT)
    with TestClient(app) as client:
        presets = client.get("/api/presets").json()["presets"]
        pc_preset = next(p for p in presets if p["id"] == "co-location/offline/moe_prefix_caching")
        params = dict(pc_preset["params"])
        params["cluster_config_num_replicas"] = 1
        params["trace_request_generator_config_trace_file"] = str(trace_path)
        params["vllm_v1_scheduler_config_enable_prefix_caching"] = True
        params["vllm_v1_scheduler_config_block_size"] = 16
        params["random_forrest_execution_time_predictor_config_enable_dummy_mode"] = True
        params["random_forrest_execution_time_predictor_config_dummy_execution_time_ms"] = 5.0
        params["metrics_config_run_id"] = "prefix_cache_live"
        params["metrics_config_store_plots"] = False
        params["metrics_config_enable_chrome_trace"] = False

        resp = client.post("/api/runs", json={"params": params, "mode": "run"})
        assert resp.status_code == 202, resp.text
        job_id = resp.json()["job_id"]

        deadline = time.time() + 45.0
        while time.time() < deadline:
            rt = client.get(f"/api/jobs/{job_id}/runtime").json()
            if rt["status"] in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.1)

        rt = client.get(f"/api/jobs/{job_id}/runtime").json()
        if rt["status"] != "completed":
            logs = client.get(f"/api/jobs/{job_id}/logs").text
            raise AssertionError(f"Job failed ({rt['status']}):\n{logs[:3000]}")
        samples = rt["samples"]
        assert any(s["prefix_cache_enabled"] is True for s in samples)
        queried_windows = [s for s in samples if s["prefix_cache_query_blocks"] > 0]
        assert queried_windows, f"Expected queried prefix-cache windows, got {samples}"
        for w in queried_windows:
            expected_rate = round(w["prefix_cache_hit_blocks"] / w["prefix_cache_query_blocks"], 6)
            assert w["prefix_cache_hit_rate"] == expected_rate
            assert 0.0 <= w["prefix_cache_hit_rate"] <= 1.0
        assert any(w["prefix_cache_hit_blocks"] > 0 for w in queried_windows), (
            f"Expected cache hits on repeated shared prefix blocks, got {queried_windows}"
        )
        for w in samples:
            if w["prefix_cache_query_blocks"] == 0:
                assert w["prefix_cache_hit_rate"] is None
