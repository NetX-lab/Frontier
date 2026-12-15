"""End-to-end tests for Live Runtime incremental timeline streaming and persistence."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from frontier.metrics.runtime_timeline import RuntimeTimelineRecorder, runtime_timeline_enabled
from frontier.types import ClusterType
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
        assert all(a < b for a, b in zip(sim_times, sim_times[1:]))
        _assert_window_totals(samples, 52, 64, 24)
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


def _assert_window_totals(samples, requests, prompt, output):
    previous = 0
    for sample in samples:
        assert sample["window_start_s"] == previous
        previous = sample["window_end_s"]
        duration = sample["window_duration_s"]
        assert duration > 0
        assert sample["completed_rps"] * duration == pytest.approx(
            sample["completed_count"], abs=1e-4
        )
    assert sum(s["arrivals_count"] for s in samples) == requests
    assert sum(s["completed_count"] for s in samples) == requests
    for metric, expected in (
        ("output_tokens_per_s", output),
        ("total_tokens_per_s", prompt + output),
    ):
        tokens = sum(s[metric] * s["window_duration_s"] for s in samples)
        assert tokens == pytest.approx(requests * expected, abs=0.01)


@pytest.mark.parametrize(
    "arch,example,length",
    [
        (arch, "dense_model_basic", length)
        for arch in ("co-location", "pdd", "pd-af-disagg")
        for length in (1, 3)
    ] + [
        ("co-location", "thinking_mode_basic", 16),
        ("co-location", "moe_spec_dec", 16),
        ("pd-af-disagg", "moe_model_ep", 3),
    ],
)
def test_live_runtime_reports_visible_tokens_and_replicas(tmp_path, monkeypatch, arch, example, length):
    if arch == "pd-af-disagg":
        monkeypatch.setenv("FRONTIER_RUNTIME_TIMELINE_WINDOW_S", "0.05")
    count = 1 if example in {"thinking_mode_basic", "moe_spec_dec"} else 4
    with TestClient(create_app(outputs_dir=tmp_path, repo_root=REPO_ROOT)) as client:
        presets = client.get("/api/presets").json()["presets"]
        params = next(p["params"] for p in presets if p["id"] == f"{arch}/offline/{example}")
        params.update(
            synthetic_request_generator_config_num_requests=count,
            fixed_request_length_generator_config_prefill_tokens=32,
            fixed_request_length_generator_config_decode_tokens=length,
            random_forrest_execution_time_predictor_config_enable_dummy_mode=True,
            metrics_config_store_plots=False,
            metrics_config_enable_chrome_trace=False,
        )
        response = client.post("/api/runs", json={"params": params, "mode": "run"})
        assert response.status_code == 202, response.text
        job_id = response.json()["job_id"]
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            result = client.get(f"/api/jobs/{job_id}/runtime").json()
            if result["status"] in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.05)
        assert result["status"] == "completed"
        samples = result["samples"]
        _assert_window_totals(samples, count, 32, length)
        if count == 1:
            with next(tmp_path.rglob("request_metrics.csv")).open() as f:
                row = next(csv.DictReader(f))
            for metric in ("ttft", "tpot"):
                values = [s[f"{metric}_p50_ms"] for s in samples]
                assert [v for v in values if v is not None] == [pytest.approx(float(row[metric]), abs=1e-4)]
        if arch == "pd-af-disagg":
            ffn = [
                r["running_requests"] for s in samples for r in s["by_role"]
                if r["cluster_role"] == "DECODE_FFN"
            ]
            assert max(ffn) > 0 and ffn[-1] == 0
        for sample in samples:
            assert [
                {key: replica[key] for key in ("cluster_role", "replica_id")}
                for replica in sample["by_replica"]
            ] == result["meta"]["replicas"]
            assert sample["running_requests"] <= count


def test_role_aggregates_pool_observations_and_cache_blocks(tmp_path):
    class Lane:
        _config = SimpleNamespace(enable_prefix_caching=True)

        def __init__(self, hits, queries):
            self._kv_cache_manager = SimpleNamespace(
                prefix_cache_stats=SimpleNamespace(hits=hits, queries=queries)
            )

        def get_request_load(self):
            return SimpleNamespace(waiting=0, running=0)

    role = ClusterType.MONOLITHIC
    cluster = SimpleNamespace(
        _request_queue=[object()],
        _replica_schedulers={(4, 0): Lane(1, 1), (5, 0): Lane(0, 9)},
    )
    recorder = RuntimeTimelineRecorder(
        output_dir=tmp_path, sys_arch="co-location", window_s=0.5,
        global_scheduler=SimpleNamespace(_cluster_schedulers={role: cluster}),
    )
    for i in range(100):
        recorder.before_event(0.5)
        req = SimpleNamespace(
            id=i, is_final_thinking_round=True, user_facing_num_prefill_tokens=10,
            is_prefill_complete=True, num_processed_tokens=11, ttft=0.01 if i < 99 else 1.0,
            num_emitted_decode_tokens=1, completed=True, user_facing_num_decode_tokens=1,
        )
        recorder.on_batch_end(SimpleNamespace(requests=[req]), 4 if i < 99 else 5, role)
    recorder.before_event(0.75)
    recorder.finalize(0.75)
    _, first, second = map(json.loads, recorder.timeline_path.read_text().splitlines())
    for view in (first, first["by_role"][0]):
        assert view["prefix_cache_hit_rate"] == 0.1
        assert view["ttft_p50_ms"] == view["ttft_p95_ms"] == 10
        assert view["waiting_requests"] == 1
    assert [r["prefix_cache_hit_rate"] for r in first["by_replica"]] == [1, 0]
    assert all(r["waiting_requests"] == 0 for r in first["by_replica"])
    assert first["completed_count"] == 100
    assert second["completed_count"] == 0
    for view in (second, *second["by_role"], *second["by_replica"]):
        assert view["prefix_cache_hit_rate"] is None


def test_runtime_reader_replays_cursors_and_waits_for_complete_records(tmp_path, monkeypatch):
    from ui.studio.server.runtime_timeline import RuntimeTimelineReader

    path = tmp_path / "runtime_timeline.jsonl"
    reader = RuntimeTimelineReader(path)
    assert not reader.read()["available"]
    path.write_bytes(b'{"type":"meta"}\n{"type":"sample","index":0}\n{"type":"sample","in')
    first = reader.read()
    assert first["next_index"] == 1
    assert reader.read(after_index=1)["samples"] == []
    with path.open("ab") as stream:
        stream.write(b'dex":1}\n')
    original_loads = json.loads
    parsed = []

    def observe(line):
        parsed.append(line)
        return original_loads(line)

    monkeypatch.setattr(json, "loads", observe)
    second = reader.read(after_index=1)
    assert [s["index"] for s in second["samples"]] == [1]
    assert second["meta"] == first["meta"]
    assert reader.read(after_index=2)["samples"] == []
    assert len(parsed) == 1
    assert reader.read()["samples"] == first["samples"] + second["samples"]


def test_runtime_preserves_arrivals_and_fixed_rates_across_gaps(tmp_path):
    from frontier.metrics.metrics_store import MetricsStore

    recorder = RuntimeTimelineRecorder(
        output_dir=tmp_path, sys_arch="co-location", window_s=0.5,
        global_scheduler=SimpleNamespace(_cluster_schedulers={}),
    )
    store = object.__new__(MetricsStore)
    store._config = SimpleNamespace(write_metrics=True, store_request_metrics=False)
    store.set_runtime_timeline(recorder)
    request = SimpleNamespace()
    for role in (ClusterType.PREFILL, ClusterType.DECODE):
        store.on_request_arrival(0, request, role)
    recorder.before_event(2.5002)
    for _ in range(4):
        recorder.on_request_arrival()
    recorder.finalize(2.5002)
    _, *samples = map(json.loads, recorder.timeline_path.read_text().splitlines())
    assert [s["sim_time_s"] for s in samples] == [0.5, 1.0, 2.5, 2.5002]
    assert [s["arrival_rate_rps"] for s in samples] == [2, 0, 0, 8]
    assert samples[-1]["window_end_s"] == 3
    assert samples[-1]["window_duration_s"] == 0.5


def test_ffn_counts_unique_waiting_sources_without_inflating_global_load(tmp_path):
    role = ClusterType.DECODE_FFN
    transfer = SimpleNamespace(target_ffn_replica_id=4)
    raw = SimpleNamespace(request_ids=[1, 2], is_idle=False)
    queued = SimpleNamespace(source_batches=[raw, SimpleNamespace(request_ids=[3])])
    stage = SimpleNamespace(get_queue_batches=lambda: [queued])
    lane = SimpleNamespace(
        _config=SimpleNamespace(enable_prefix_caching=False),
        _m2n_immediate_batch_queue=[queued],
        _replica_stage_schedulers={0: stage},
    )
    cluster = SimpleNamespace(
        _request_queue=[], _replica_schedulers={}, _full_stage_replica_schedulers={4: lane},
        _m2n_waiting_by_layer={0: {"per_lane_queues": {0: [(raw, transfer)]}}},
        _m2n_ready_groups=[[(SimpleNamespace(is_idle=False, request_ids=[4]), transfer)]],
    )
    recorder = RuntimeTimelineRecorder(
        output_dir=tmp_path, sys_arch="pd-af-disaggregation",
        global_scheduler=SimpleNamespace(_cluster_schedulers={role: cluster}),
    )
    recorder.finalize(0.25)
    _, sample = map(json.loads, recorder.timeline_path.read_text().splitlines())
    assert sample["by_replica"][0]["waiting_requests"] == 4
    assert sample["by_role"][0]["waiting_requests"] == 4
    assert sample["waiting_requests"] == 0
