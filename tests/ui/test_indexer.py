import json
import shutil
from pathlib import Path

import pytest

from ui.studio.server.indexer import RunIndexer


REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_OUTPUTS = REPO_ROOT / "outputs"


def _write_synthetic_run(
    run_dir: Path,
    *,
    sys_arch: str,
    model_name: str,
    cluster_configs: dict,
    ttft_values: list[float],
    tpot_values: list[float],
    with_batch_csv: bool = False,
    with_util_csv: bool = False,
    with_trace: bool = False,
    include_client_ttft: bool = False,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    sys_metrics = {
        "simulation_metadata": {
            "total_requests": len(ttft_values),
            "completed_requests": len(ttft_values),
            "system_architecture": sys_arch,
        },
        "ttft_statistics": {
            "count": len(ttft_values),
            "mean": sum(ttft_values) / len(ttft_values),
            "p50": sorted(ttft_values)[len(ttft_values) // 2],
            "p95": max(ttft_values),
            "p99": max(ttft_values),
            "unit": "ms",
        },
        "tpot_statistics": {
            "count": len(tpot_values),
            "mean": sum(tpot_values) / len(tpot_values),
            "p50": sorted(tpot_values)[len(tpot_values) // 2],
            "p95": max(tpot_values),
            "p99": max(tpot_values),
            "unit": "ms",
        },
        "request_e2e_time_statistics": {
            "count": len(ttft_values),
            "mean": 1000.0,
            "p50": 1000.0,
            "p95": 1200.0,
            "p99": 1200.0,
            "unit": "ms",
        },
        "throughput_metrics": {
            "total_duration_seconds": 10.0,
            "requests_per_second": len(ttft_values) / 10.0,
            "tokens_per_second": 500.0,
            "decode_tokens_per_second": 250.0,
        },
        "memory_utilization_percent": {k: 45.0 for k in cluster_configs},
        "system_architecture_info": {
            "system_architecture": sys_arch,
            "cluster_configurations": cluster_configs,
        },
    }
    (run_dir / "system_metrics.json").write_text(json.dumps(sys_metrics))
    (run_dir / "config.json").write_text(
        json.dumps({"sys_arch": sys_arch, "simulation_mode": "online", "seed": 42})
    )

    # Mirror Frontier's canonical request_metrics.csv semantics:
    # ttft = request_first_scheduling_delay + ttft_prefill_only (ends at prefill completion).
    # ttft_kv_transfer occurs AFTER prefill completion (belongs to client_ttft in PDD).
    client_col = ",client_ttft" if include_client_ttft else ""
    header = (
        f"Request Id,ttft{client_col},ttft_prefill_only,ttft_kv_transfer,ttft_decode_first_token,"
        "request_first_scheduling_delay,tpot,tpot_computation,tpot_transfer,"
        "request_e2e_time,request_num_prefill_tokens,request_num_decode_tokens\n"
    )
    rows = []
    for idx, (ttft, tpot) in enumerate(zip(ttft_values, tpot_values)):
        sched = round(min(5.0, ttft * 0.2), 4)
        prefill = round(ttft - sched, 4)
        kv_tx = 12.0 if sys_arch != "co-location" else 0.0
        legacy_dec = max(0.0, ttft - prefill - kv_tx)
        client_val = f",{round(ttft + kv_tx + 8.0, 4)}" if include_client_ttft else ""
        rows.append(
            f"{idx},{ttft}{client_val},{prefill},{kv_tx},{legacy_dec},"
            f"{sched},{tpot},{tpot * 0.8},{tpot * 0.2},{ttft + tpot * 16},256,16\n"
        )
    (run_dir / "request_metrics.csv").write_text(header + "".join(rows))

    ledger_lines = []
    for step in range(6):
        for role in cluster_configs:
            ledger_lines.append(
                json.dumps(
                    {
                        "cluster_type": role,
                        "replica_id": 0,
                        "stage_id": 0,
                        "stage_start_ts": float(step),
                        "stage_end_ts": float(step) + 0.2,
                        "request_ids": ["0", "1"],
                        "request_num_tokens": [32, 1],
                        "request_num_prefill_tokens": [32, 0],
                        "execution_time": {"total_time_ms": 20.0 + step, "model_time_ms": 18.0},
                    }
                )
            )
    (run_dir / "frontier_stage_batch_ledger.jsonl").write_text("\n".join(ledger_lines) + "\n")

    if with_batch_csv:
        role = next(iter(cluster_configs)).lower()
        (run_dir / f"{role}_batch_metrics.csv").write_text(
            "Batch Id,batch_num_tokens,batch_execution_time\n0,64,12.5\n1,128,18.2\n"
        )
    if with_util_csv:
        role = next(iter(cluster_configs)).lower()
        plot_dir = run_dir / "plots" / role
        plot_dir.mkdir(parents=True, exist_ok=True)
        (plot_dir / "replica_1_local_0_memory_usage.json").write_text(
            json.dumps(
                {
                    "replica_1_local_0_memory_usage_min": 10.0,
                    "replica_1_local_0_memory_usage_max": 55.0,
                    "replica_1_local_0_memory_usage_weighted_mean": 35.0,
                    "time_series": [
                        {"time": 0.0, "value": 10.0},
                        {"time": 1.0, "value": 42.5},
                        {"time": 2.0, "value": 55.0},
                    ],
                }
            )
        )
        # Frontier's SeriesAverageMeter emits summary-only JSON (no time_series) for busy_time_percent/mfu
        (plot_dir / "replica_1_local_0_stage_1_busy_time_percent.json").write_text(
            json.dumps(
                {
                    "replica_1_local_0_stage_1_busy_time_percent_min": 0.0,
                    "replica_1_local_0_stage_1_busy_time_percent_max": 90.0,
                    "replica_1_local_0_stage_1_busy_time_percent_weighted_mean": 62.5,
                }
            )
        )
    if with_trace:
        (run_dir / "chrome_trace.json").write_text(json.dumps({"traceEvents": []}))


@pytest.mark.parametrize(
    "predictor, expected",
    [
        ({"name": "roofline"}, "roofline"),
        ({"name": "random_forrest", "enable_dummy_mode": False}, "random_forrest"),
        ({"name": "linear_regression"}, "linear_regression"),
        ({"name": "linear_regression", "enable_dummy_mode": True}, "dummy"),
        ({}, None),
    ],
)
def test_saved_predictor_uses_recorded_config(tmp_path, predictor, expected):
    run = tmp_path / "saved"
    run.mkdir()
    config = {"cluster_config": {"execution_time_predictor_config": predictor}}
    (run / "config.json").write_text(json.dumps(config))
    index = RunIndexer(tmp_path)
    index.refresh()
    assert index.list_runs()[0]["compute_predictor"] == expected


def test_indexer_scans_generated_runs_across_all_three_architectures(tmp_path: Path):
    """Generate temporary runs across all 3 architectures (never assuming local outputs/)
    and assert non-overlapping TTFT and client_ttft breakdowns sum exactly to reported means."""
    _write_synthetic_run(
        tmp_path / "coloc_2req",
        sys_arch="co-location",
        model_name="llama2_7b_dense_example",
        cluster_configs=_monolithic_cluster(),
        ttft_values=[100.0, 140.0],
        tpot_values=[10.0, 14.0],
    )
    _write_synthetic_run(
        tmp_path / "pdd_2req",
        sys_arch="pd-disaggregation",
        model_name="llama2_7b_dense_example",
        cluster_configs={
            "PREFILL": {
                "num_replicas": 1,
                "parallel_parameters": {"PP": 1, "ATTN_TP": 1, "MOE_TP": 1, "MOE_EP": 1},
                "model_name": "llama2_7b_dense_example",
                "device_type": "H200",
            },
            "DECODE": {
                "num_replicas": 1,
                "parallel_parameters": {"PP": 1, "ATTN_TP": 1, "MOE_TP": 1, "MOE_EP": 1},
                "model_name": "llama2_7b_dense_example",
                "device_type": "H200",
            },
        },
        ttft_values=[1.10, 1.374],
        tpot_values=[2.0, 2.5],
        include_client_ttft=True,
    )
    _write_synthetic_run(
        tmp_path / "pdaf_2req",
        sys_arch="pd-af-disaggregation",
        model_name="Qwen3-30B-A3B",
        cluster_configs={
            "PREFILL": {
                "num_replicas": 1,
                "parallel_parameters": {"PP": 1, "ATTN_TP": 2, "MOE_TP": 1, "MOE_EP": 2},
                "model_name": "Qwen3-30B-A3B",
                "device_type": "H200",
            },
            "DECODE_ATTN": {
                "num_replicas": 1,
                "parallel_parameters": {"PP": 1, "ATTN_TP": 2, "MOE_TP": 1, "MOE_EP": 1},
                "model_name": "Qwen3-30B-A3B",
                "device_type": "H200",
            },
            "DECODE_FFN": {
                "num_replicas": 1,
                "parallel_parameters": {"PP": 1, "ATTN_TP": 1, "MOE_TP": 2, "MOE_EP": 2},
                "model_name": "Qwen3-30B-A3B",
                "device_type": "H200",
            },
        },
        ttft_values=[320.0, 396.0],
        tpot_values=[11.0, 13.0],
    )

    indexer = RunIndexer(tmp_path)
    runs = indexer.list_runs()
    assert len(runs) == 3

    for rid in ("coloc_2req", "pdd_2req", "pdaf_2req"):
        summary = indexer.get_run_summary(rid)
        assert summary["system_metrics"]["ttft_statistics"]["count"] == 2
        assert "batch_tokens" in summary["available_series"]

        series = indexer.query_series(run_ids=[rid], metric="batch_tokens")
        assert len(series["series"]) >= 1
        assert len(series["series"][0]["points"]) > 0

        cdf = indexer.get_cdf(rid)
        ttft_mean = cdf["stats"]["ttft"]["mean"]
        ttft_b = cdf["breakdown"]["ttft"]
        # KV transfer must NEVER be stacked inside ttft (ttft ends at prefill completion)
        assert "ttft_kv_transfer" not in ttft_b
        assert "ttft_decode_first_token" not in ttft_b
        assert pytest.approx(sum(ttft_b.values()), abs=1e-3) == ttft_mean

        if rid == "pdd_2req":
            client_mean = cdf["stats"]["client_ttft"]["mean"]
            client_b = cdf["breakdown"]["client_ttft"]
            assert client_b["ttft_kv_transfer"] > 0
            assert pytest.approx(sum(client_b.values()), abs=1e-3) == client_mean
        else:
            assert cdf["breakdown"]["client_ttft"] == {}


def test_indexer_multi_arch_cdf_pareto_and_utilization(tmp_path: Path):
    _write_synthetic_run(
        tmp_path / "pdd_run",
        sys_arch="pd-disaggregation",
        model_name="Qwen3-30B-A3B",
        cluster_configs={
            "PREFILL": {
                "num_replicas": 1,
                "parallel_parameters": {"PP": 1, "ATTN_TP": 2, "ATTN_DP": 1, "MOE_TP": 1, "MOE_EP": 2},
                "model_name": "Qwen3-30B-A3B",
                "device_type": "H200",
            },
            "DECODE": {
                "num_replicas": 2,
                "parallel_parameters": {"PP": 1, "ATTN_TP": 2, "ATTN_DP": 1, "MOE_TP": 1, "MOE_EP": 2},
                "model_name": "Qwen3-30B-A3B",
                "device_type": "H200",
            },
        },
        ttft_values=[100.0, 120.0, 140.0, 180.0],
        tpot_values=[15.0, 16.0, 17.0, 20.0],
        with_batch_csv=True,
        with_util_csv=True,
        with_trace=True,
    )
    _write_synthetic_run(
        tmp_path / "pdaf_run",
        sys_arch="pd-af-disaggregation",
        model_name="Qwen3-30B-A3B",
        cluster_configs={
            "PREFILL": {
                "num_replicas": 1,
                "parallel_parameters": {"PP": 1, "ATTN_TP": 2, "ATTN_DP": 1, "MOE_TP": 1, "MOE_EP": 2},
                "model_name": "Qwen3-30B-A3B",
                "device_type": "H200",
            },
            "DECODE_ATTN": {
                "num_replicas": 1,
                "parallel_parameters": {"PP": 1, "ATTN_TP": 2, "ATTN_DP": 1, "MOE_TP": 1, "MOE_EP": 1},
                "model_name": "Qwen3-30B-A3B",
                "device_type": "H200",
            },
            "DECODE_FFN": {
                "num_replicas": 1,
                "parallel_parameters": {"PP": 1, "ATTN_TP": 1, "ATTN_DP": 1, "MOE_TP": 2, "MOE_EP": 2},
                "model_name": "Qwen3-30B-A3B",
                "device_type": "H200",
            },
        },
        ttft_values=[80.0, 90.0, 100.0, 110.0],
        tpot_values=[12.0, 13.0, 14.0, 15.0],
    )

    indexer = RunIndexer(tmp_path)
    runs = indexer.list_runs()
    assert len(runs) == 2

    pdd_runs = indexer.list_runs(sys_arch="pd-disaggregation")
    assert len(pdd_runs) == 1
    pdd_id = pdd_runs[0]["run_id"]
    assert pdd_runs[0]["total_gpus"] == 6  # 1*2 + 2*2
    assert pdd_runs[0]["has_chrome_trace"] is True

    cdf = indexer.get_cdf(pdd_id, ["ttft", "client_ttft", "tpot"])
    assert len(cdf["cdfs"]["ttft"]) == 101
    assert "ttft_kv_transfer" not in cdf["breakdown"]["ttft"]
    assert pytest.approx(sum(cdf["breakdown"]["ttft"].values()), abs=1e-3) == cdf["stats"]["ttft"]["mean"]

    reqs = indexer.get_requests(pdd_id, page=1, page_size=2, sort_by="ttft", order="desc")
    assert reqs["total"] == 4
    assert len(reqs["rows"]) == 2
    assert reqs["rows"][0]["ttft"] == 180.0

    mem_series = indexer.query_series(
        run_ids=[pdd_id], metric="memory_usage_percent", cluster_role="PREFILL"
    )
    assert len(mem_series["series"]) == 1
    assert mem_series["series"][0]["points"][-1][1] == 55.0

    pareto = indexer.get_pareto(run_ids=None, x_metric="tokens_per_second_per_gpu", y_metric="ttft_p50", gpu_hour_cost=4.0)
    assert len(pareto["points"]) == 2
    assert any(p["is_pareto_optimal"] for p in pareto["points"])

    diff = indexer.diff_runs(pdd_id, runs[0]["run_id"] if runs[0]["run_id"] != pdd_id else runs[1]["run_id"])
    assert "config_diffs" in diff

    with pytest.raises(KeyError):
        indexer.get_run_summary("../etc/passwd")


def test_saved_topology_uses_shared_dp_when_metrics_omit_it(tmp_path):
    run = tmp_path / "dp"
    run.mkdir()
    cluster = {"num_replicas": 3, "parallel_parameters": {"ATTN_TP": 2, "PP": 2}}
    metrics = {"system_architecture_info": {"cluster_configurations": {"MONOLITHIC": cluster}}}
    (run / "system_metrics.json").write_text(json.dumps(metrics))
    config = {"cluster_config": {"replica_config": {"attn_dp": 2}}}
    (run / "config.json").write_text(json.dumps(config))
    assert RunIndexer(tmp_path).list_runs()[0]["total_gpus"] == 24


def test_indexer_non_overlapping_ttft_breakdown_and_distinct_lanes(tmp_path: Path):
    run_dir = tmp_path / "dp2_run"
    _write_synthetic_run(
        run_dir,
        sys_arch="co-location",
        model_name="Qwen3-30B-A3B",
        cluster_configs={
            "MONOLITHIC": {
                "num_replicas": 1,
                "parallel_parameters": {"PP": 2, "ATTN_TP": 2, "ATTN_DP": 2, "MOE_TP": 1, "MOE_EP": 4},
                "model_name": "Qwen3-30B-A3B",
                "device_type": "H200",
            }
        },
        ttft_values=[100.0, 200.0],
        tpot_values=[15.0, 20.0],
        with_util_csv=True,
    )
    # Write a request_metrics.csv mirroring real Frontier semantics where
    # ttft == request_first_scheduling_delay + ttft_prefill_only (ends at prefill completion)
    # and client_ttft adds post-prefill KV transfer + decode handoff.
    (run_dir / "request_metrics.csv").write_text(
        "Request Id,ttft,client_ttft,ttft_prefill_only,ttft_kv_transfer,ttft_decode_first_token,"
        "request_first_scheduling_delay,tpot,tpot_computation,tpot_transfer,request_e2e_time\n"
        "0,100.0,125.0,80.0,15.0,5.0,20.0,15.0,12.0,3.0,340.0\n"
        "1,200.0,245.0,120.0,25.0,55.0,80.0,20.0,16.0,4.0,520.0\n"
    )
    # Add second utilization JSON (full_stage_world) + multi-lane ledger
    plot_dir = run_dir / "plots" / "monolithic"
    (plot_dir / "replica_1_full_stage_world_memory_usage.json").write_text(
        json.dumps(
            {
                "replica_1_full_stage_world_memory_usage_min": 15.0,
                "replica_1_full_stage_world_memory_usage_max": 60.0,
                "replica_1_full_stage_world_memory_usage_weighted_mean": 37.5,
                "time_series": [
                    {"time": 0.0, "value": 15.0},
                    {"time": 1.0, "value": 60.0},
                ],
            }
        )
    )
    ledger_rows = [
        {
            "cluster_type": "MONOLITHIC",
            "replica_id": 0,
            "replica_local_id": lane,
            "stage_id": 0,
            "stage_start_ts": float(step),
            "request_ids": ["0"],
            "request_num_tokens": [32 * (lane + 1)],
            "request_num_prefill_tokens": [32],
            "execution_time": {"total_time_ms": 10.0, "model_time_ms": 8.0},
        }
        for lane in (0, 1)
        for step in (0, 1)
    ]
    (run_dir / "frontier_stage_batch_ledger.jsonl").write_text(
        "\n".join(json.dumps(r) for r in ledger_rows) + "\n"
    )

    indexer = RunIndexer(tmp_path)
    runs = indexer.list_runs()
    assert runs[0]["total_gpus"] == 8  # PP=2, Attention TP=2, DP=2

    cdf = indexer.get_cdf("dp2_run", ["ttft", "client_ttft"])
    b = cdf["breakdown"]["ttft"]
    # Mean TTFT = 150.0; sched=50, prefill=100 -> sum == 150.0 (no KV transfer stacked in TTFT)
    assert "ttft_kv_transfer" not in b
    assert pytest.approx(sum(b.values()), abs=1e-3) == 150.0
    assert pytest.approx(b["request_first_scheduling_delay"], abs=1e-3) == 50.0
    assert pytest.approx(b["ttft_prefill_only"], abs=1e-3) == 100.0

    # Separate client_ttft breakdown: mean=185.0 == ttft(150) + kv(20) + decode_handoff(15)
    cb = cdf["breakdown"]["client_ttft"]
    assert pytest.approx(sum(cb.values()), abs=1e-3) == 185.0
    assert pytest.approx(cb["ttft"], abs=1e-3) == 150.0
    assert pytest.approx(cb["ttft_kv_transfer"], abs=1e-3) == 20.0
    assert pytest.approx(cb["client_ttft_decode_handoff"], abs=1e-3) == 15.0

    # Utilization CSVs must have distinct lane labels (local_0 vs full_stage_world)
    mem_series = indexer.query_series(run_ids=["dp2_run"], metric="memory_usage_percent")
    lanes = {s["labels"].get("lane") for s in mem_series["series"]}
    assert lanes == {"local_0", "full_stage_world"}

    # Multi-lane stage batch ledger must split by lane
    batch_series = indexer.query_series(run_ids=["dp2_run"], metric="batch_tokens")
    batch_lanes = {s["labels"].get("lane") for s in batch_series["series"]}
    assert batch_lanes == {"local_0", "local_1"}


def _monolithic_cluster() -> dict:
    return {
        "MONOLITHIC": {
            "num_replicas": 1,
            "parallel_parameters": {"PP": 1, "ATTN_TP": 1, "MOE_TP": 1, "MOE_EP": 1},
            "model_name": "llama2_7b_dense_example",
            "device_type": "H200",
        }
    }


def test_batch_csv_execution_time_is_converted_from_seconds_to_ms(tmp_path: Path):
    run_dir = tmp_path / "batch_csv_run"
    _write_synthetic_run(
        run_dir,
        sys_arch="co-location",
        model_name="llama2_7b_dense_example",
        cluster_configs=_monolithic_cluster(),
        ttft_values=[10.0],
        tpot_values=[1.0],
        with_batch_csv=True,
    )
    # Ledger is preferred and already stores milliseconds. Drop it so the
    # *_batch_metrics.csv fallback (seconds) is the source under test.
    (run_dir / "frontier_stage_batch_ledger.jsonl").unlink()

    indexer = RunIndexer(tmp_path)
    timing = indexer.query_series(run_ids=["batch_csv_run"], metric="stage_execution_time_ms")
    assert timing["series"], timing
    assert [point[1] for point in timing["series"][0]["points"]] == [12500.0, 18200.0]
    assert timing["series"][0]["y_unit"] == "ms"

    tokens = indexer.query_series(run_ids=["batch_csv_run"], metric="batch_tokens")
    assert [point[1] for point in tokens["series"][0]["points"]] == [64.0, 128.0]


def test_get_requests_replaces_nan_and_inf_with_none(tmp_path: Path):
    run_dir = tmp_path / "nonfinite_run"
    _write_synthetic_run(
        run_dir,
        sys_arch="co-location",
        model_name="llama2_7b_dense_example",
        cluster_configs=_monolithic_cluster(),
        ttft_values=[10.0, 11.0, 12.0],
        tpot_values=[1.0, 1.0, 1.0],
    )
    (run_dir / "request_metrics.csv").write_text(
        "Request Id,ttft,tpot\n"
        "0,1.5,2.5\n"
        "1,nan,inf\n"
        "2,-inf,3.25\n"
    )

    indexer = RunIndexer(tmp_path)
    rows = indexer.get_requests("nonfinite_run", page=1, page_size=10)["rows"]
    by_id = {row["Request Id"]: row for row in rows}
    assert by_id[0]["ttft"] == 1.5
    assert by_id[0]["tpot"] == 2.5
    assert by_id[1]["ttft"] is None
    assert by_id[1]["tpot"] is None
    assert by_id[2]["ttft"] is None
    assert by_id[2]["tpot"] == 3.25

    encoded = json.dumps(rows)
    assert "NaN" not in encoded
    assert "Infinity" not in encoded
    assert encoded.count("null") == 3


def test_refresh_swaps_run_index_atomically(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _write_synthetic_run(
        tmp_path / "keep_run",
        sys_arch="co-location",
        model_name="llama2_7b_dense_example",
        cluster_configs=_monolithic_cluster(),
        ttft_values=[10.0],
        tpot_values=[1.0],
    )
    indexer = RunIndexer(tmp_path)
    assert set(indexer._runs) == {"keep_run"}

    _write_synthetic_run(
        tmp_path / "new_run",
        sys_arch="co-location",
        model_name="llama2_7b_dense_example",
        cluster_configs=_monolithic_cluster(),
        ttft_values=[20.0],
        tpot_values=[2.0],
    )
    original = indexer._load_run
    seen: list[set[str]] = []

    def spy_load(run_id: str, run_dir: Path, rel_path: str):
        seen.append(set(indexer._runs))
        return original(run_id, run_dir, rel_path)

    monkeypatch.setattr(indexer, "_load_run", spy_load)
    indexer.refresh()
    assert len(seen) == 2
    assert all(snap == {"keep_run"} for snap in seen)
    assert set(indexer._runs) == {"keep_run", "new_run"}

    shutil.rmtree(tmp_path / "keep_run")
    seen.clear()
    indexer.refresh()
    assert seen
    assert all("keep_run" in snap and "new_run" in snap for snap in seen)
    assert set(indexer._runs) == {"new_run"}


def test_empty_or_truncated_csvs_do_not_crash_indexer(tmp_path: Path):
    run_dir = tmp_path / "crashed_run"
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps({"sys_arch": "co-location"}), encoding="utf-8")
    (run_dir / "request_metrics.csv").write_text("", encoding="utf-8")
    (run_dir / "monolithic_batch_metrics.csv").write_text("", encoding="utf-8")

    indexer = RunIndexer(tmp_path)
    cdf = indexer.get_cdf("crashed_run")
    assert cdf["cdfs"] == {}
    reqs = indexer.get_requests("crashed_run")
    assert reqs["total"] == 0
    assert reqs["rows"] == []
    assert indexer.query_series(run_ids=["crashed_run"], metric="request_ttft_ms")["series"] == []
    assert indexer.query_series(run_ids=["crashed_run"], metric="batch_tokens")["series"] == []


def test_indexer_rejects_file_level_symlink_escapes(tmp_path: Path):
    """P1-2: File-level symlinks escaping outputs_dir must be ignored across all artifact reads."""
    from ui.studio.server.runtime_timeline import read_run_runtime_timeline

    secret_dir = tmp_path / "outside"
    secret_dir.mkdir()
    secret_csv = secret_dir / "secret.csv"
    secret_csv.write_text("Request Id,ttft,tpot\n0,99.0,10.0\n")
    secret_jsonl = secret_dir / "secret.jsonl"
    secret_jsonl.write_text('{"type":"meta"}\n{"type":"sample","index":0}\n')
    secret_plot = secret_dir / "secret_plot.json"
    secret_plot.write_text(json.dumps({"time_series": [{"time": 0.0, "value": 99.0}]}))

    outputs = tmp_path / "outputs"
    run = outputs / "symlink_run"
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"sys_arch": "co-location"}))
    (run / "request_metrics.csv").symlink_to(secret_csv)
    (run / "runtime_timeline.jsonl").symlink_to(secret_jsonl)
    plots_dir = run / "plots" / "monolithic"
    plots_dir.mkdir(parents=True)
    (plots_dir / "replica_1_local_0_memory_usage.json").symlink_to(secret_plot)

    indexer = RunIndexer(outputs)
    assert indexer.resolve_requests_csv_path("symlink_run") is None
    assert indexer.get_requests("symlink_run")["total"] == 0
    assert indexer.get_cdf("symlink_run")["cdfs"] == {}
    assert indexer.query_series(run_ids=["symlink_run"], metric="memory_usage_percent")["series"] == []
    tl = read_run_runtime_timeline(run, outputs_dir=outputs)
    assert tl["available"] is False


def test_indexer_serializes_concurrent_refreshes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """P1-7: Concurrent refresh() calls must not let an older scan overwrite a newer scan."""
    import threading

    _write_synthetic_run(
        tmp_path / "run_a",
        sys_arch="co-location",
        model_name="m",
        cluster_configs=_monolithic_cluster(),
        ttft_values=[10.0],
        tpot_values=[1.0],
    )
    indexer = RunIndexer(tmp_path)

    entered_first = threading.Event()
    release_first = threading.Event()
    orig_load = indexer._load_run
    calls = 0

    def slow_first(run_id, run_dir, rel_path):
        nonlocal calls
        calls += 1
        if calls == 1:
            entered_first.set()
            release_first.wait(timeout=5.0)
        return orig_load(run_id, run_dir, rel_path)

    monkeypatch.setattr(indexer, "_load_run", slow_first)

    t1 = threading.Thread(target=indexer.refresh)
    t1.start()
    assert entered_first.wait(timeout=5.0)

    _write_synthetic_run(
        tmp_path / "run_b",
        sys_arch="co-location",
        model_name="m",
        cluster_configs=_monolithic_cluster(),
        ttft_values=[20.0],
        tpot_values=[2.0],
    )
    t2 = threading.Thread(target=indexer.refresh)
    t2.start()
    release_first.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    ids = {r["run_id"] for r in indexer.list_runs()}
    assert ids == {"run_a", "run_b"}


def test_indexer_tolerates_malformed_non_dict_json(tmp_path: Path):
    """P1-8: Non-dict JSON arrays/scalars in config/metrics/ledger must not crash startup or refresh."""
    bad = tmp_path / "weird_run"
    bad.mkdir()
    (bad / "config.json").write_text("[1, 2, 3]")
    (bad / "system_metrics.json").write_text("42")
    (bad / "request_metrics.csv").write_text("Request Id,ttft,tpot\n0,10.0,2.0\n")
    (bad / "frontier_stage_batch_ledger.jsonl").write_text(
        '[1,2]\n"scalar"\n{"cluster_type":"MONOLITHIC","replica_id":0,"stage_id":0,"stage_start_ts":0.0,"request_num_tokens":[16]}\n'
    )

    indexer = RunIndexer(tmp_path)
    runs = indexer.list_runs()
    assert len(runs) == 1
    series = indexer.query_series(run_ids=["weird_run"], metric="batch_tokens")
    assert len(series["series"]) == 1


def test_indexer_config_only_disaggregated_and_unknown_gpu_pareto_exclusion(tmp_path: Path):
    """P1-11: Reconstruct disaggregated topology from config.json; exclude unknown GPU runs from per-GPU Pareto."""
    pdd_only = tmp_path / "pdd_config_only"
    pdd_only.mkdir()
    (pdd_only / "config.json").write_text(
        json.dumps(
            {
                "sys_arch": "pd-disaggregation",
                "cluster_config": {
                    "prefill_cluster_num_replicas": 2,
                    "decode_cluster_num_replicas": 3,
                    "replica_config": {
                        "model_name": "Qwen3-30B-A3B",
                        "device": "h200",
                        "attn_tensor_parallel_size": 2,
                        "attn_dp": 1,
                        "num_pipeline_stages": 1,
                    },
                },
            }
        )
    )

    csv_only = tmp_path / "csv_only_unknown_gpus"
    csv_only.mkdir()
    (csv_only / "system_metrics.json").write_text(
        json.dumps(
            {
                "ttft_statistics": {"p50": 50.0},
                "throughput_metrics": {"tokens_per_second": 500.0},
            }
        )
    )

    indexer = RunIndexer(tmp_path)
    by_id = {r["run_id"]: r for r in indexer.list_runs()}
    assert by_id["pdd_config_only"]["cluster_roles"] == ["DECODE", "PREFILL"]
    assert by_id["pdd_config_only"]["total_gpus"] == 10
    assert by_id["pdd_config_only"]["device"] == "h200"
    assert by_id["pdd_config_only"]["model"] == "Qwen3-30B-A3B"

    assert by_id["csv_only_unknown_gpus"]["total_gpus"] is None
    assert by_id["csv_only_unknown_gpus"]["tokens_per_second_per_gpu"] is None
    assert by_id["csv_only_unknown_gpus"]["cluster_roles"] == []

    pareto_per_gpu = indexer.get_pareto(x_metric="tokens_per_second_per_gpu", y_metric="ttft_p50")
    assert all(p["run_id"] != "csv_only_unknown_gpus" for p in pareto_per_gpu["points"])
    pareto_cost = indexer.get_pareto(x_metric="cost_per_million_tokens", y_metric="ttft_p50")
    assert all(p["run_id"] != "csv_only_unknown_gpus" for p in pareto_cost["points"])
    pareto_raw = indexer.get_pareto(x_metric="tokens_per_second", y_metric="ttft_p50")
    assert any(p["run_id"] == "csv_only_unknown_gpus" for p in pareto_raw["points"])


def test_indexer_utilization_summary_vs_timeseries_and_run_scoped_request_series_and_inf_filter(
    tmp_path: Path,
):
    """P1-12, P1-13 & inf hygiene: JSON utilization summaries vs time series, run-scoped request series, finite CDF."""
    run = tmp_path / "pdd_util"
    _write_synthetic_run(
        run,
        sys_arch="pd-disaggregation",
        model_name="Qwen3-30B-A3B",
        cluster_configs={
            "PREFILL": {
                "num_replicas": 1,
                "parallel_parameters": {"PP": 1, "ATTN_TP": 2},
                "model_name": "Qwen3-30B-A3B",
                "device_type": "H200",
            },
            "DECODE": {
                "num_replicas": 1,
                "parallel_parameters": {"PP": 1, "ATTN_TP": 2},
                "model_name": "Qwen3-30B-A3B",
                "device_type": "H200",
            },
        },
        ttft_values=[100.0, 200.0],
        tpot_values=[10.0, 20.0],
        with_util_csv=True,
    )
    with (run / "request_metrics.csv").open("a", encoding="utf-8") as fh:
        fh.write("99,inf,inf,0,0,0,-inf,0,0,inf,64,8\n")

    indexer = RunIndexer(tmp_path)
    summary = indexer.get_run_summary("pdd_util")
    assert "memory_usage_percent" in summary["available_series"]
    assert "busy_time_percent" not in summary["available_series"]
    assert "busy_time_percent" in summary["utilization_summaries"]
    assert summary["utilization_summaries"]["busy_time_percent"][0]["has_time_series"] is False
    assert summary["utilization_summaries"]["busy_time_percent"][0]["weighted_mean"] == 62.5

    req_series = indexer.query_series(run_ids=["pdd_util"], metric="request_ttft_ms")
    assert len(req_series["series"]) == 1
    labels = req_series["series"][0]["labels"]
    assert labels["scope"] == "run"
    assert "cluster_role" not in labels
    assert "replica_id" not in labels
    assert "stage_id" not in labels
    assert len(req_series["series"][0]["points"]) == 2
    cdf = indexer.get_cdf("pdd_util", ["ttft", "tpot"])
    assert cdf["stats"]["ttft"]["count"] == 2
    assert cdf["stats"]["tpot"]["count"] == 2


def test_g2_p1_7_malformed_nested_ledger_fields_do_not_500(tmp_path: Path):
    """G2-P1-7: Malformed nested ledger fields (ints, strings, dicts) must skip cleanly instead of crashing."""
    run = tmp_path / "bad_ledger"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"sys_arch": "co-location"}))
    records = [
        {"cluster_type": "MONOLITHIC", "replica_id": 0, "stage_id": 0, "stage_start_ts": 0.1, "request_num_tokens": 123, "request_num_prefill_tokens": "bad", "request_ids": "not-a-list"},
        {"cluster_type": "MONOLITHIC", "replica_id": 0, "stage_id": 0, "stage_start_ts": 0.2, "request_num_tokens": ["bad", 1], "request_num_prefill_tokens": [True], "request_ids": 42},
        {"cluster_type": "MONOLITHIC", "replica_id": 0, "stage_id": 0, "stage_start_ts": 0.3, "request_num_tokens": [32, 16], "request_num_prefill_tokens": [30, 0], "request_ids": [1, 2]},
    ]
    (run / "frontier_stage_batch_ledger.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n"
    )

    indexer = RunIndexer(tmp_path)
    for metric, expected in (
        ("batch_tokens", 48.0),
        ("batch_prefill_tokens", 30.0),
        ("batch_decode_tokens", 18.0),
        ("batch_size", 2.0),
    ):
        res = indexer.query_series(run_ids=["bad_ledger"], metric=metric)
        assert len(res["series"]) == 1
        assert res["series"][0]["points"] == [[0.3, expected]]


def test_g2_p1_10_partial_system_metrics_cluster_configs_supplements_or_unknown(tmp_path: Path):
    """G2-P1-10: Partial system_metrics.json must supplement from config.json or return total_gpus=None."""
    # Run A: partial system_metrics.json (DECODE missing num_replicas) + complete config.json -> supplemented to 10
    run_a = tmp_path / "pdd_partial_with_cfg"
    run_a.mkdir()
    (run_a / "system_metrics.json").write_text(
        json.dumps(
            {
                "system_architecture_info": {
                    "system_architecture": "pd-disaggregation",
                    "cluster_configurations": {
                        "PREFILL": {"num_replicas": 2, "parallel_parameters": {"PP": 1, "ATTN_TP": 2}},
                        "DECODE": {"parallel_parameters": {"PP": 1, "ATTN_TP": 2}},
                    },
                }
            }
        )
    )
    (run_a / "config.json").write_text(
        json.dumps(
            {
                "sys_arch": "pd-disaggregation",
                "cluster_config": {
                    "prefill_cluster_num_replicas": 2,
                    "decode_cluster_num_replicas": 3,
                    "replica_config": {"attn_tensor_parallel_size": 2, "attn_dp": 1, "num_pipeline_stages": 1},
                },
            }
        )
    )

    # Run B: partial system_metrics.json (missing DECODE role) and no config.json -> total_gpus=None
    run_b = tmp_path / "pdd_partial_no_cfg"
    run_b.mkdir()
    (run_b / "system_metrics.json").write_text(
        json.dumps(
            {
                "system_architecture_info": {
                    "system_architecture": "pd-disaggregation",
                    "cluster_configurations": {
                        "PREFILL": {"num_replicas": 2, "parallel_parameters": {"PP": 1, "ATTN_TP": 2}},
                    },
                }
            }
        )
    )

    # Run C: DECODE num_replicas=0 and no config.json -> total_gpus=None
    run_c = tmp_path / "pdd_zero_rep"
    run_c.mkdir()
    (run_c / "system_metrics.json").write_text(
        json.dumps(
            {
                "system_architecture_info": {
                    "system_architecture": "pd-disaggregation",
                    "cluster_configurations": {
                        "PREFILL": {"num_replicas": 2, "parallel_parameters": {"PP": 1, "ATTN_TP": 2}},
                        "DECODE": {"num_replicas": 0, "parallel_parameters": {"PP": 1, "ATTN_TP": 2}},
                    },
                }
            }
        )
    )

    indexer = RunIndexer(tmp_path)
    by_id = {r["run_id"]: r for r in indexer.list_runs()}
    assert by_id["pdd_partial_with_cfg"]["total_gpus"] == 10
    assert by_id["pdd_partial_no_cfg"]["total_gpus"] is None
    assert by_id["pdd_zero_rep"]["total_gpus"] is None


def test_g2_p1_11_request_series_preserves_original_row_indices_on_missing_values(tmp_path: Path):
    """G2-P1-11: Filtering NaN/Inf in request_ttft_ms / request_tpot_ms must preserve original row indices."""
    run = tmp_path / "sparse_tpot"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"sys_arch": "co-location"}))
    (run / "request_metrics.csv").write_text(
        "Request Id,ttft,tpot\n"
        "0,10.0,2.0\n"
        "1,nan,nan\n"
        "2,30.0,inf\n"
        "3,40.0,5.0\n"
    )
    indexer = RunIndexer(tmp_path)
    tpot_series = indexer.query_series(run_ids=["sparse_tpot"], metric="request_tpot_ms")
    assert tpot_series["series"][0]["points"] == [[0.0, 2.0], [3.0, 5.0]]
    ttft_series = indexer.query_series(run_ids=["sparse_tpot"], metric="request_ttft_ms")
    assert ttft_series["series"][0]["points"] == [[0.0, 10.0], [2.0, 30.0], [3.0, 40.0]]


def test_r2_p1_11_partial_parallel_parameters_merges_from_config_or_returns_none_and_batch_csv_preserves_indices(
    tmp_path: Path,
):
    """R2-P1-11 + polish: Require explicit parallel_parameters (merging from config.json when missing), preserve batch CSV indices, handle OverflowError."""
    from ui.studio.server.indexer import _safe_float

    assert _safe_float(10**400) is None

    # Run A: DECODE has num_replicas=3 + error but omits parallel_parameters -> merge PP/ATTN_TP from config.json -> 10 GPUs
    run_a = tmp_path / "pdd_missing_pp_with_cfg"
    run_a.mkdir()
    (run_a / "system_metrics.json").write_text(
        json.dumps(
            {
                "system_architecture_info": {
                    "system_architecture": "pd-disaggregation",
                    "cluster_configurations": {
                        "PREFILL": {"num_replicas": 2, "parallel_parameters": {"PP": 1, "ATTN_TP": 2}},
                        "DECODE": {"num_replicas": 3, "error": "config unavailable"},
                    },
                }
            }
        )
    )
    (run_a / "config.json").write_text(
        json.dumps(
            {
                "sys_arch": "pd-disaggregation",
                "cluster_config": {
                    "prefill_cluster_num_replicas": 2,
                    "decode_cluster_num_replicas": 3,
                    "replica_config": {"attn_tensor_parallel_size": 2, "attn_dp": 1, "num_pipeline_stages": 1},
                },
            }
        )
    )

    # Run B: DECODE omits parallel_parameters and no config.json -> must return None (NOT default TP=1 -> 7 GPUs!)
    run_b = tmp_path / "pdd_missing_pp_no_cfg"
    run_b.mkdir()
    (run_b / "system_metrics.json").write_text(
        json.dumps(
            {
                "system_architecture_info": {
                    "system_architecture": "pd-disaggregation",
                    "cluster_configurations": {
                        "PREFILL": {"num_replicas": 2, "parallel_parameters": {"PP": 1, "ATTN_TP": 2}},
                        "DECODE": {"num_replicas": 3, "error": "config unavailable"},
                    },
                }
            }
        )
    )
    (run_b / "monolithic_batch_metrics.csv").write_text(
        "batch_num_tokens,batch_execution_time\n64,0.01\nnan,nan\n128,0.02\n"
    )

    indexer = RunIndexer(tmp_path)
    by_id = {r["run_id"]: r for r in indexer.list_runs()}
    assert by_id["pdd_missing_pp_with_cfg"]["total_gpus"] == 10
    assert by_id["pdd_missing_pp_no_cfg"]["total_gpus"] is None
    batch_series = indexer.query_series(run_ids=["pdd_missing_pp_no_cfg"], metric="batch_tokens")
    assert batch_series["series"][0]["points"] == [[0.0, 64.0], [2.0, 128.0]]


def test_r3_p1_4_missing_dp_or_parallel_params_never_default_to_one_and_complementary_merge_works(
    tmp_path: Path,
):
    """R3-P1-4: Never default missing ATTN_DP/TP/PP to 1; merge complementary metrics num_replicas + config parallel_parameters."""
    # Case 1: metrics-only MoE run omits ATTN_DP (no config.json) -> total_gpus MUST be None (not 4!)
    metrics_only = tmp_path / "metrics_no_dp"
    metrics_only.mkdir()
    (metrics_only / "system_metrics.json").write_text(
        json.dumps(
            {
                "system_architecture_info": {
                    "system_architecture": "co-location",
                    "cluster_configurations": {
                        "MONOLITHIC": {
                            "num_replicas": 1,
                            "parallel_parameters": {"PP": 1, "ATTN_TP": 4, "MOE_EP": 8},
                        }
                    },
                },
                "throughput_metrics": {"tokens_per_second": 800.0},
            }
        )
    )

    # Case 2: config-only run has num_replicas=2 but omits parallel params -> total_gpus MUST be None
    cfg_only_incomplete = tmp_path / "cfg_missing_tp"
    cfg_only_incomplete.mkdir()
    (cfg_only_incomplete / "config.json").write_text(
        json.dumps(
            {
                "sys_arch": "co-location",
                "cluster_config": {
                    "num_replicas": 2,
                    "replica_config": {"num_pipeline_stages": 1},
                },
            }
        )
    )

    # Case 3: Complementary merge — metrics has num_replicas without parallel_parameters,
    # config has parallel_parameters without num_replicas -> merges cleanly to 16 GPUs!
    complementary = tmp_path / "complementary_merge"
    complementary.mkdir()
    (complementary / "system_metrics.json").write_text(
        json.dumps(
            {
                "system_architecture_info": {
                    "system_architecture": "co-location",
                    "cluster_configurations": {
                        "MONOLITHIC": {"num_replicas": 2, "error": "partial"},
                    },
                }
            }
        )
    )
    (complementary / "config.json").write_text(
        json.dumps(
            {
                "sys_arch": "co-location",
                "cluster_config": {
                    "replica_config": {
                        "num_pipeline_stages": 2,
                        "attn_tensor_parallel_size": 2,
                        "attn_dp": 2,
                    }
                },
            }
        )
    )

    indexer = RunIndexer(tmp_path)
    by_id = {r["run_id"]: r for r in indexer.list_runs()}
    assert by_id["metrics_no_dp"]["total_gpus"] is None
    assert by_id["metrics_no_dp"]["tokens_per_second_per_gpu"] is None
    assert by_id["cfg_missing_tp"]["total_gpus"] is None
    assert by_id["complementary_merge"]["total_gpus"] == 16


def test_r4_p1_3_missing_sys_arch_infers_expected_roles_from_config_and_metrics(tmp_path: Path):
    """R4-P1-3: Missing sys_arch must consult config.json/metrics disaggregated roles before trusting partial GPUs."""
    # Case 1: sys_arch omitted everywhere; metrics only has PREFILL (4 GPUs), config declares decode_cluster_num_replicas=3
    # without DECODE topology -> must return total_gpus=None (not 4).
    partial_pdd = tmp_path / "unknown_arch_partial_pdd"
    partial_pdd.mkdir()
    (partial_pdd / "system_metrics.json").write_text(
        json.dumps(
            {
                "system_architecture_info": {
                    "cluster_configurations": {
                        "PREFILL": {
                            "num_replicas": 2,
                            "parallel_parameters": {"PP": 1, "ATTN_TP": 2, "ATTN_DP": 1},
                        }
                    }
                }
            }
        )
    )
    (partial_pdd / "config.json").write_text(
        json.dumps({"cluster_config": {"decode_cluster_num_replicas": 3}})
    )

    # Case 2: sys_arch omitted everywhere; metrics has PREFILL, config supplies DECODE replicas + shared replica topology -> merges to 10 GPUs.
    complete_pdd = tmp_path / "unknown_arch_complete_pdd"
    complete_pdd.mkdir()
    (complete_pdd / "system_metrics.json").write_text(
        json.dumps(
            {
                "system_architecture_info": {
                    "cluster_configurations": {
                        "PREFILL": {
                            "num_replicas": 2,
                            "parallel_parameters": {"PP": 1, "ATTN_TP": 2, "ATTN_DP": 1},
                        }
                    }
                }
            }
        )
    )
    (complete_pdd / "config.json").write_text(
        json.dumps(
            {
                "cluster_config": {
                    "decode_cluster_num_replicas": 3,
                    "replica_config": {
                        "num_pipeline_stages": 1,
                        "attn_tensor_parallel_size": 2,
                        "attn_dp": 1,
                    },
                }
            }
        )
    )

    # Case 3: sys_arch omitted; metrics has complete PREFILL + DECODE and config only has shared replica_config (no decode_cluster_num_replicas)
    # -> must NOT falsely infer MONOLITHIC and must compute 10 GPUs.
    metrics_pdd_shared_cfg = tmp_path / "unknown_arch_metrics_pdd_shared_cfg"
    metrics_pdd_shared_cfg.mkdir()
    (metrics_pdd_shared_cfg / "system_metrics.json").write_text(
        json.dumps(
            {
                "system_architecture_info": {
                    "cluster_configurations": {
                        "PREFILL": {
                            "num_replicas": 2,
                            "parallel_parameters": {"PP": 1, "ATTN_TP": 2, "ATTN_DP": 1},
                        },
                        "DECODE": {
                            "num_replicas": 3,
                            "parallel_parameters": {"PP": 1, "ATTN_TP": 2, "ATTN_DP": 1},
                        },
                    }
                }
            }
        )
    )
    (metrics_pdd_shared_cfg / "config.json").write_text(
        json.dumps({"cluster_config": {"replica_config": {"attn_dp": 1}}})
    )

    indexer = RunIndexer(tmp_path)
    by_id = {r["run_id"]: r for r in indexer.list_runs()}
    assert by_id["unknown_arch_partial_pdd"]["total_gpus"] is None
    assert by_id["unknown_arch_partial_pdd"]["cluster_roles"] == ["DECODE", "PREFILL"]
    assert by_id["unknown_arch_complete_pdd"]["total_gpus"] == 10
    assert by_id["unknown_arch_complete_pdd"]["cluster_roles"] == ["DECODE", "PREFILL"]
    assert by_id["unknown_arch_metrics_pdd_shared_cfg"]["total_gpus"] == 10
    assert by_id["unknown_arch_metrics_pdd_shared_cfg"]["cluster_roles"] == ["DECODE", "PREFILL"]
