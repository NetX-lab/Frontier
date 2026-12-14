"""CPU contract tests for the canonical variable-length Poisson client workload."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from frontier.config import TraceRequestGeneratorConfig
from frontier.request_generator.trace_replay_request_generator import TraceReplayRequestGenerator
from tests.comparison.calibration.build_canonical_trace_workload import build
from tests.comparison.calibration.client_metrics import frontier_client_rows, native_client_rows
from tests.comparison.calibration.pd_replay import canonical_workload
from tests.comparison.e2e_gate import run_gate
from tests.comparison.dp_placement_pp.vllm_replay import V028_IMAGE

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = dict(seed=73, qps=2.0, num_formal_requests=5, num_warmup_requests=3,
                prompt_min_tokens=10, prompt_max_tokens=30,
                output_min_tokens=2, output_max_tokens=8, repetitions=3)
REPRODUCED_SETTINGS = (
    dict(seed=2, qps=30.0, num_formal_requests=4000, num_warmup_requests=32,
         prompt_min_tokens=512, prompt_max_tokens=4096,
         output_min_tokens=128, output_max_tokens=1024, repetitions=3),
    dict(seed=29, qps=100.0, num_formal_requests=256, num_warmup_requests=32,
         prompt_min_tokens=128, prompt_max_tokens=4096,
         output_min_tokens=64, output_max_tokens=512, repetitions=3),
)
UNTIED_PACKAGE_SHA256 = {
    "SHA256SUMS": "c3471ff0b3452ae2c24b3de90ec2ffc31f2de5f7288be0f451b0b3a8b5dc8248",
    "manifest.json": "e81a0e4d5cee132678c8b7f321a641c926ec5a65c38270d99b1781ba44225a8c",
    "request_ids.json": "adf9c35d9e7fc7bf56f9e802ea1bda910afdabf7af47f3fcc80df0c409583593",
    "trace.csv": "c405f3f17bfef6d8a57bcefa24cd5fa0d4b1e268c553424f9b58982da02bbd75",
    "warmup_pool.csv": "266efe35b0f757ceb61097b039a6343f6cccb25e21f611b74555e2b23bf3d69e",
}
CASE = {"routing": {"status": "NOT_APPLICABLE"}, "architecture": "co-location"}
CELL = {"cell_id": "trace/poisson", "case_id": "trace", "status": "claimed", "gate": "client"}


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def create_workload(root: Path) -> Path:
    path = root / "trace"
    build(path, **SETTINGS)
    return path


def refresh_checksum(trace_dir: Path, changed_name: str) -> None:
    checksums_path = trace_dir / "SHA256SUMS"
    entries = [line.split() for line in checksums_path.read_text(encoding="utf-8").splitlines()]
    checksums_path.write_text("".join(
        f"{hashlib.sha256((trace_dir / name).read_bytes()).hexdigest()}  {name}\n"
        if name == changed_name else f"{checksum}  {name}\n"
        for checksum, name in entries
    ), encoding="utf-8")


def client_latency(row: dict) -> tuple[float, float]:
    ordinal = row["frontier_request_id"]
    return 8.0 + ordinal % 3, 2.0 + row["num_decode_tokens"]


def make_native(root: Path, trace_dir: Path, latency=client_latency) -> tuple[Path, dict, list[dict]]:
    run_dir = root / "case/runs/groundtruth_clean/native"
    run_dir.mkdir(parents=True)
    manifest_path = run_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps({
        "schema": "frontier.native_colocation_run.v1", "mode": "clean",
        "harness_commit": "synthetic-oracle", "harness_tree_dirty_paths": [],
        "resources": {"image": V028_IMAGE},
    }), encoding="utf-8")
    os.utime(manifest_path, (1, 1))

    workload, formal_rows, warmup_rows = canonical_workload(trace_dir)
    records = []
    by_id = {row["request_id"]: row for row in json.loads(
        (trace_dir / "request_ids.json").read_text(encoding="utf-8"))["rows"]}
    for repeat in workload["repetitions"]["repeat_indices"]:
        repeat_origin = repeat * 1000.0
        for phase, templates in (("warmup", warmup_rows), ("formal", formal_rows)):
            for template in templates:
                trace_row = by_id[template["request_id"]]
                ttft_ms, tpot_ms = latency(trace_row)
                dispatch = repeat_origin + trace_row["arrived_at"]
                first = dispatch + ttft_ms / 1000.0
                last = first + (template["num_decode_tokens"] - 1) * tpot_ms / 1000.0
                prompt_tokens = template["num_prefill_tokens"]
                output_tokens = template["num_decode_tokens"]
                records.append({
                    "template_request_id": template["request_id"],
                    "request_id": f"{template['request_id']}-repeat{repeat:02d}",
                    "repeat": repeat,
                    "arrived_at": template["arrived_at"],
                    "trace_arrived_at": trace_row["arrived_at"],
                    "role": phase,
                    "segment": phase,
                    "status": "completed",
                    "http_status": 200,
                    "validation_errors": [],
                    "stream_done": True,
                    "finish_reason": "length",
                    "num_prefill_tokens": prompt_tokens,
                    "num_decode_tokens": output_tokens,
                    "output_token_count": output_tokens,
                    "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": output_tokens,
                              "total_tokens": prompt_tokens + output_tokens},
                    "dispatch_monotonic": dispatch,
                    "dispatch_offset_s": dispatch - repeat_origin,
                    "send_lateness_s": 0.0,
                    "first_token_monotonic": first,
                    "last_token_monotonic": last,
                    "ttft_ms": ttft_ms,
                    "tpot_ms": tpot_ms,
                    "e2e_ms": (last - dispatch) * 1000.0,
                })
    write_jsonl(run_dir / "run/client_requests.jsonl", records)
    summary = {
        "mode": "clean", "vllm_version": "0.28.0", "status": 0,
        "engine_config": {"native_reference": {"image": V028_IMAGE}},
        "canonical_repetitions": {
            "client_workload_verified": True,
            "observation_errors": [],
            "repetitions": [{"repeat": repeat, "origin_monotonic": repeat * 1000.0}
                            for repeat in workload["repetitions"]["repeat_indices"]],
            "idle_boundaries": [
                {"boundary": boundary, "verified": True}
                for boundary in ["before_repeat01_warmup"] + [
                    f"after_repeat{repeat:02d}_formal"
                    for repeat in workload["repetitions"]["repeat_indices"]
                ]
            ],
        },
    }
    (run_dir / "run/replay_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return run_dir, summary, records


def make_frontier(root: Path, trace_dir: Path) -> Path:
    run_dir = root / "frontier"
    metrics_dir = run_dir / "metrics/run"
    metrics_dir.mkdir(parents=True)
    config_path = metrics_dir / "config.json"
    config_path.write_text("{}", encoding="utf-8")
    os.utime(config_path, (1, 1))
    trace_rows = json.loads((trace_dir / "request_ids.json").read_text(encoding="utf-8"))["rows"]
    records = []
    for row in trace_rows:
        ttft_ms, tpot_ms = client_latency(row)
        first = row["arrived_at"] + ttft_ms / 1000.0
        completed = first + (row["num_decode_tokens"] - 1) * tpot_ms / 1000.0
        records.append({
            "event_type": "request_completion",
            "request_id": row["frontier_request_id"],
            "arrived_at": row["arrived_at"],
            "first_decode_token_completed_at": first,
            "completed_at": completed,
            "num_prefill_tokens": row["num_prefill_tokens"],
            "num_decode_tokens": row["num_decode_tokens"],
            "ttft_ms": 1.0,
            "client_ttft_ms": ttft_ms,
        })
    write_jsonl(metrics_dir / "metrics_ground_truth.jsonl", records)
    (run_dir / "trace.csv").write_bytes((trace_dir / "trace.csv").read_bytes())
    return run_dir


def write_run_check(run_dir: Path, case_root: Path) -> Path:
    path = case_root / "analysis/run_check_status.groundtruth_clean.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({
        "entry": "groundtruth-run-check", "mode": "groundtruth_clean", "case_id": "trace",
        "runs": {run_dir.name: {
            "status": "PASS", "checks": {"synthetic_oracle": "PASS: fixture only"},
            "run_manifest": f"runs/groundtruth_clean/{run_dir.name}/run_manifest.json",
        }},
    }), encoding="utf-8")
    return path


def artifact(path: Path, root: Path) -> dict:
    return {"path": str(path.relative_to(root)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def run_normalize_and_gate(tmp_path: Path, trace_dir: Path, native_dir: Path,
                           frontier_dir: Path) -> dict:
    root = tmp_path
    request_ids_path = trace_dir / "request_ids.json"
    manifest_path = trace_dir / "manifest.json"
    receipt_path = write_run_check(native_dir, native_dir.parents[2])
    cell = {
        **CELL,
        "trace": {"request_ids": artifact(request_ids_path, root),
                  "workload": artifact(manifest_path, root)},
        "run_check": artifact(receipt_path, root),
    }
    matrix_path = root / "matrix.json"
    matrix_path.write_text(json.dumps({"cases": {"trace": CASE}, "cells": [cell]}), encoding="utf-8")
    rows_dir = root / "rows"
    env = dict(os.environ, PYTHONPATH=str(ROOT), WANDB_DISABLED="true", VIDUR_DISABLE_WANDB="1")
    normalize = subprocess.run(
        [sys.executable, str(Path(run_gate.__file__),), "normalize", "--matrix", str(matrix_path),
         "--cell", CELL["cell_id"], "--artifacts-root", str(root), "--vllm-run-dir", str(native_dir),
         "--frontier-run", f"trace={frontier_dir}", "--output-dir", str(rows_dir)],
        cwd=ROOT, env=env, capture_output=True, text=True)
    if normalize.returncode:
        raise AssertionError(f"normalize failed: {normalize.stdout}\n{normalize.stderr}")
    reading_path = root / "reading.json"
    gate = subprocess.run(
        [sys.executable, str(Path(run_gate.__file__)), "gate", "--matrix", str(matrix_path),
         "--cell", CELL["cell_id"], "--rows", str(rows_dir), "--output", str(reading_path)],
        cwd=ROOT, env=env, capture_output=True, text=True)
    if gate.returncode:
        raise AssertionError(f"gate failed: {gate.stdout}\n{gate.stderr}")
    return {"normalize": normalize.stdout, "gate": gate.stdout,
            "reading": json.loads(reading_path.read_text(encoding="utf-8")), "rows_dir": rows_dir}


def test_trace_generator_is_byte_deterministic_and_records_settings(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    manifest = build(first, **SETTINGS)
    build(second, **SETTINGS)

    assert {path.name: path.read_bytes() for path in first.iterdir()} == {
        path.name: path.read_bytes() for path in second.iterdir()}
    assert manifest["schema"] == "frontier.canonical_trace_workload.v1"
    assert manifest["generator"]["seed"] == SETTINGS["seed"]
    assert manifest["generator"]["target_qps"] == SETTINGS["qps"]
    assert manifest["generator"]["prompt_tokens"] == {
        "distribution": "uniform_integer_inclusive", "min": 10, "max": 30}
    assert manifest["generator"]["output_tokens"] == {
        "distribution": "uniform_integer_inclusive", "min": 2, "max": 8}
    assert manifest["selection"]["num_formal_requests"] == SETTINGS["num_formal_requests"]
    rows = json.loads((first / "request_ids.json").read_text(encoding="utf-8"))["rows"]
    warmup_rows = [row for row in rows if row["role"] == "warmup"]
    formal_rows = [row for row in rows if row["role"] == "formal"]
    assert manifest["arrivals"]["formal_phase_offset_s"] == warmup_rows[-1]["arrived_at"]
    assert formal_rows[0]["arrived_at"] - warmup_rows[-1]["arrived_at"] == formal_rows[0]["phase_arrived_at"]
    assert all(left["arrived_at"] < right["arrived_at"] for left, right in zip(rows, rows[1:]))


def test_trace_without_rounded_arrival_ties_keeps_its_original_bytes(tmp_path):
    trace_dir = tmp_path / "trace"

    build(trace_dir, **SETTINGS)

    assert {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in trace_dir.iterdir()} == UNTIED_PACKAGE_SHA256


@pytest.mark.parametrize("settings", REPRODUCED_SETTINGS, ids=["seed-2-qps-30", "seed-29-qps-100"])
def test_reproduced_poisson_traces_pass_both_readers_with_stable_placement(tmp_path, settings):
    trace_dir = tmp_path / "trace"
    build(trace_dir, **settings)
    workload = canonical_workload(trace_dir)
    request_ids = json.loads((trace_dir / "request_ids.json").read_text(encoding="utf-8"))
    trace_rows = request_ids["rows"]

    assert workload is not None
    assert len(trace_rows) == settings["num_warmup_requests"] + settings["num_formal_requests"]
    assert [row["frontier_request_id"] for row in trace_rows] == list(range(len(trace_rows)))
    phase_indices = {"warmup": 0, "formal": 0}
    for row in trace_rows:
        phase = row["role"]
        assert row["request_id"] == (
            f"trace-seed-{settings['seed']}-{phase}-r{phase_indices[phase]:06d}"
        )
        phase_indices[phase] += 1

    manifest = workload[0]
    frontier_config = TraceRequestGeneratorConfig(
        trace_file=str(trace_dir / "trace.csv"),
        prefill_scale_factor=1.0,
        decode_scale_factor=1.0,
        time_scale_factor=1.0,
        max_tokens=manifest["frontier_replay"]["minimum_max_tokens"],
    )
    frontier_requests = TraceReplayRequestGenerator(frontier_config).generate()
    assert [(request.arrived_at, request.num_prefill_tokens, request.num_decode_tokens)
            for request in frontier_requests] == [
                (row["arrived_at"], row["num_prefill_tokens"], row["num_decode_tokens"])
                for row in trace_rows
            ]

    native_dir, _, _ = make_native(
        tmp_path / "native", trace_dir, latency=lambda row: (8.0, 2.0)
    )
    native_repeats = native_client_rows(native_dir, workload, request_ids)
    assert set(native_repeats) == {f"repeat{repeat:02d}" for repeat in range(1, settings["repetitions"] + 1)}
    assert all(len(rows) == settings["num_formal_requests"] for rows in native_repeats.values())
    for server_count in (2, 4):
        placement = [row["frontier_request_id"] % server_count for row in trace_rows]
        assert placement == [index % server_count for index in range(len(trace_rows))]


def test_frontier_trace_reader_rejects_nonincreasing_canonical_arrivals(tmp_path):
    trace_dir = create_workload(tmp_path)
    trace_path = trace_dir / "trace.csv"
    trace = pd.read_csv(trace_path)
    trace.loc[1, "arrived_at"] = trace.loc[0, "arrived_at"]
    trace.to_csv(trace_path, index=False, float_format="%.6f", lineterminator="\n")
    refresh_checksum(trace_dir, "trace.csv")
    config = TraceRequestGeneratorConfig(
        trace_file=str(trace_path), prefill_scale_factor=1.0, decode_scale_factor=1.0,
        time_scale_factor=1.0, max_tokens=64,
    )

    with pytest.raises(ValueError, match="strictly increasing"):
        TraceReplayRequestGenerator(config)


def test_trace_builder_does_not_return_when_frontier_reader_rejects_output(tmp_path, monkeypatch):
    def reject_generated_trace(self):
        raise ValueError("synthetic Frontier reader rejection")

    monkeypatch.setattr(TraceReplayRequestGenerator, "generate", reject_generated_trace)

    with pytest.raises(ValueError, match="synthetic Frontier reader rejection"):
        build(tmp_path / "rejected", **SETTINGS)


def test_trace_loader_rejects_a_formal_offset_that_breaks_the_poisson_timeline(tmp_path):
    trace_dir = create_workload(tmp_path)
    manifest_path = trace_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["arrivals"]["formal_phase_offset_s"] += 1.0 / SETTINGS["qps"]
    manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    refresh_checksum(trace_dir, "manifest.json")

    with pytest.raises(ValueError, match="offset must equal the last warmup arrival"):
        canonical_workload(trace_dir)


def test_trace_loader_rejects_nonincreasing_global_arrivals(tmp_path):
    trace_dir = create_workload(tmp_path)
    ids_path = trace_dir / "request_ids.json"
    request_ids = json.loads(ids_path.read_text(encoding="utf-8"))
    warmup_last = next(row for row in reversed(request_ids["rows"]) if row["role"] == "warmup")
    formal_first = next(row for row in request_ids["rows"] if row["role"] == "formal")
    formal_first["arrived_at"] = warmup_last["arrived_at"]
    ids_path.write_text(json.dumps(request_ids, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    refresh_checksum(trace_dir, "request_ids.json")

    with pytest.raises(ValueError, match="Invalid canonical trace row"):
        canonical_workload(trace_dir)


def test_trace_loader_rejects_arrival_text_that_pandas_may_parse_differently(tmp_path):
    trace_dir = create_workload(tmp_path)
    trace_path = trace_dir / "trace.csv"
    trace = pd.read_csv(trace_path, dtype=str)
    trace.loc[0, "arrived_at"] = format(float(trace.loc[0, "arrived_at"]), ".17g")
    trace.to_csv(trace_path, index=False, lineterminator="\n")
    refresh_checksum(trace_dir, "trace.csv")

    with pytest.raises(ValueError, match="trace CSV and request identity rows disagree"):
        canonical_workload(trace_dir)


def test_frontier_trace_generator_replays_the_generated_trace_rows_exactly(tmp_path):
    trace_dir = tmp_path / "trace"
    build(trace_dir, **(SETTINGS | dict(num_formal_requests=256, num_warmup_requests=32)))
    rows = json.loads((trace_dir / "request_ids.json").read_text(encoding="utf-8"))["rows"]
    manifest = json.loads((trace_dir / "manifest.json").read_text(encoding="utf-8"))
    config = TraceRequestGeneratorConfig(
        trace_file=str(trace_dir / "trace.csv"),
        prefill_scale_factor=1.0,
        decode_scale_factor=1.0,
        time_scale_factor=1.0,
        max_tokens=manifest["frontier_replay"]["minimum_max_tokens"],
    )

    requests = TraceReplayRequestGenerator(config).generate()

    assert len(requests) == len(rows)
    assert [request.arrived_at for request in requests] == [row["arrived_at"] for row in rows]
    assert [(request.num_prefill_tokens, request.num_decode_tokens) for request in requests] == [
        (row["num_prefill_tokens"], row["num_decode_tokens"]) for row in rows]


def test_trace_loader_and_client_gate_use_actual_formal_rows_only(tmp_path):
    trace_dir = create_workload(tmp_path / "artifacts")
    workload = canonical_workload(trace_dir)
    ids = json.loads((trace_dir / "request_ids.json").read_text(encoding="utf-8"))
    assert [row["request_id"] for row in workload[1]] == ids["formal_request_ids"]
    assert [row["request_id"] for row in workload[2]] == ids["warmup_request_ids"]
    assert len(ids["rows"]) == SETTINGS["num_formal_requests"] + SETTINGS["num_warmup_requests"]

    native_dir, _, _ = make_native(tmp_path / "native", trace_dir)
    frontier_dir = make_frontier(tmp_path, trace_dir)
    result = run_normalize_and_gate(tmp_path, trace_dir, native_dir, frontier_dir)
    reading = result["reading"]
    assert reading["verdict"] == "PASS"
    assert len(reading["metrics"]) == 4
    assert {row["metric"] for row in reading["metrics"]} == {
        "ttft_ms", "tpot_ms", "request_e2e_time_ms", "token_throughput_tps"}

    formal_by_id = {row["request_id"]: row for row in workload[1]}
    expected_tokens = sum(row["num_prefill_tokens"] + row["num_decode_tokens"]
                          for row in workload[1])
    formal_frame = pd.read_csv(result["rows_dir"] / "vllm/native-repeat01.csv")
    assert set(formal_frame["request_id"]) == set(ids["formal_request_ids"])
    assert not set(formal_frame["request_id"]) & set(ids["warmup_request_ids"])
    assert reading["formal_windows"]["vllm/native-repeat01"]["total_tokens"] == expected_tokens

    expected_tpot = sum(
        client_latency(ids_row)[1]
        for ids_row in ids["rows"]
        if ids_row["role"] == "formal"
    ) / SETTINGS["num_formal_requests"]
    [tpot] = [row for row in reading["metrics"] if row["metric"] == "tpot_ms"]
    assert tpot["vllm"] == pytest.approx(expected_tpot)
    assert tpot["frontier"] == pytest.approx(expected_tpot)
    assert tpot["vllm"] != pytest.approx(
        sum(client_latency(ids_row)[1] * (formal_by_id[ids_row["request_id"]]["num_decode_tokens"] - 1)
            for ids_row in ids["rows"] if ids_row["role"] == "formal")
        / sum(formal_by_id[ids_row["request_id"]]["num_decode_tokens"] - 1
              for ids_row in ids["rows"] if ids_row["role"] == "formal"))

    throughput = [row for row in reading["metrics"] if row["metric"] == "token_throughput_tps"]
    assert all(row["vllm"] == pytest.approx(row["frontier"]) for row in throughput)
    assert reading["formal_windows"]["vllm/native-repeat01"]["window_s"] == pytest.approx(
        reading["formal_windows"]["frontier/trace"]["window_s"])


@pytest.mark.parametrize("side", ["native", "frontier"])
def test_trace_gate_rejects_request_token_counts_that_do_not_match_trace(tmp_path, side):
    trace_dir = create_workload(tmp_path / "artifacts")
    native_dir, _, native_records = make_native(tmp_path / "native", trace_dir)
    frontier_dir = make_frontier(tmp_path, trace_dir)
    ids = json.loads((trace_dir / "request_ids.json").read_text(encoding="utf-8"))
    target = next(row for row in ids["rows"] if row["role"] == "formal")

    if side == "native":
        record = next(row for row in native_records if row["template_request_id"] == target["request_id"]
                      and row["repeat"] == 1 and row["role"] == "formal")
        record["num_prefill_tokens"] += 1
        record["usage"]["prompt_tokens"] += 1
        record["usage"]["total_tokens"] += 1
        write_jsonl(native_dir / "run/client_requests.jsonl", native_records)
        with pytest.raises(ValueError, match="Invalid native client identity"):
            native_client_rows(native_dir, canonical_workload(trace_dir), ids)
        return

    truth_path = next((frontier_dir / "metrics").rglob("metrics_ground_truth.jsonl"))
    records = [json.loads(line) for line in truth_path.read_text(encoding="utf-8").splitlines()]
    record = next(row for row in records if row["request_id"] == target["frontier_request_id"])
    record["num_decode_tokens"] += 1
    write_jsonl(truth_path, records)
    with pytest.raises(ValueError, match="token counts disagree"):
        frontier_client_rows(frontier_dir, pd.DataFrame(ids["rows"]))


def test_native_reader_accepts_formal_requests_dispatched_while_warmup_requests_decode(tmp_path):
    trace_dir = create_workload(tmp_path / "artifacts")
    native_dir, _, records = make_native(
        tmp_path, trace_dir,
        latency=lambda row: (8.0, 10_000.0) if row["role"] == "warmup" else client_latency(row))
    for repeat in (1, 2, 3):
        warmup_end = max(r["last_token_monotonic"] for r in records
                         if r["repeat"] == repeat and r["role"] == "warmup")
        formal_start = min(r["dispatch_monotonic"] for r in records
                           if r["repeat"] == repeat and r["role"] == "formal")
        assert formal_start < warmup_end
    ids = json.loads((trace_dir / "request_ids.json").read_text(encoding="utf-8"))

    repeats = native_client_rows(native_dir, canonical_workload(trace_dir), ids)

    assert sorted(repeats) == ["repeat01", "repeat02", "repeat03"]
    assert all(list(frame["request_id"]) == ids["formal_request_ids"] for frame in repeats.values())


def test_native_reader_rejects_a_repeat_that_starts_before_the_previous_one_ends(tmp_path):
    trace_dir = create_workload(tmp_path / "artifacts")
    native_dir, _, _ = make_native(
        tmp_path, trace_dir,
        latency=lambda row: (8.0, 500_000.0) if row["role"] == "formal" else client_latency(row))
    ids = json.loads((trace_dir / "request_ids.json").read_text(encoding="utf-8"))

    with pytest.raises(ValueError, match="Overlapping native warmup/formal windows"):
        native_client_rows(native_dir, canonical_workload(trace_dir), ids)


def test_frontier_reader_takes_colocation_client_ttft_from_the_request_endpoints(tmp_path):
    trace_dir = create_workload(tmp_path / "artifacts")
    frontier_dir = make_frontier(tmp_path, trace_dir)
    records_path = frontier_dir / "metrics/run/metrics_ground_truth.jsonl"
    records = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines()]
    for record in records:
        del record["client_ttft_ms"]
    write_jsonl(records_path, records)
    rows = json.loads((trace_dir / "request_ids.json").read_text(encoding="utf-8"))["rows"]

    frame = frontier_client_rows(frontier_dir, pd.DataFrame(rows))

    assert list(frame["request_id"]) == [row["request_id"] for row in rows]
    assert list(frame["ttft_ms"]) == pytest.approx([client_latency(row)[0] for row in rows])


@pytest.mark.parametrize("fault", [None, "dirty", "missing_dirty", "missing_commit",
                                  "image", "engine_image", "mode"])
def test_colocation_reader_uses_harness_and_image_provenance(tmp_path, fault):
    trace = create_workload(tmp_path / "artifacts")
    run, summary, _ = make_native(tmp_path, trace)
    manifest_path = run / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert "groundtruth_commit" not in manifest
    assert "groundtruth_tree_dirty" not in manifest
    if fault == "dirty":
        manifest["harness_tree_dirty_paths"] = ["tests/comparison/calibration/client_metrics.py"]
    elif fault == "missing_dirty":
        manifest.pop("harness_tree_dirty_paths")
    elif fault == "missing_commit":
        manifest.pop("harness_commit")
    elif fault == "image":
        manifest["resources"]["image"] = "wrong-image"
    elif fault == "engine_image":
        summary["engine_config"]["native_reference"]["image"] = "wrong-image"
    elif fault == "mode":
        manifest["mode"] = "instrumented"
    manifest_path.write_text(json.dumps(manifest))
    os.utime(manifest_path, (1, 1))
    (run / "run/replay_summary.json").write_text(json.dumps(summary))
    ids = json.loads((trace / "request_ids.json").read_text())
    if fault is None:
        assert len(native_client_rows(run, canonical_workload(trace), ids)) == SETTINGS["repetitions"]
    else:
        with pytest.raises(ValueError, match="provenance"):
            native_client_rows(run, canonical_workload(trace), ids)


@pytest.mark.parametrize("fault", [None, "early", "phase_local", "trace_arrival",
                                  "missing_origin", "nan_origin", "missing_offset",
                                  "offset", "lateness", "nan_lateness"])
def test_trace_dispatch_binds_global_arrival_to_recorded_repeat_origin(tmp_path, fault):
    trace = create_workload(tmp_path / "artifacts")
    run, summary, records = make_native(tmp_path, trace)
    # Preserve the token latencies while changing dispatch, so endpoint arithmetic
    # cannot substitute for verifying the pinned trace schedule.
    for row in records:
        origin = row["repeat"] * 1000.0
        lag = -0.85 if fault == "early" else 0.25
        if fault == "phase_local" and row["role"] == "formal":
            lag = row["arrived_at"] - row["trace_arrived_at"]
        for key in ("dispatch_monotonic", "first_token_monotonic", "last_token_monotonic"):
            row[key] += lag
        row["dispatch_offset_s"] = row["dispatch_monotonic"] - origin
        row["send_lateness_s"] = row["dispatch_monotonic"] - (origin + row["trace_arrived_at"])
    row = records[-1]
    if fault == "trace_arrival":
        row["trace_arrived_at"] = row["arrived_at"]
    elif fault == "missing_origin":
        summary["canonical_repetitions"]["repetitions"][-1].pop("origin_monotonic")
    elif fault == "nan_origin":
        summary["canonical_repetitions"]["repetitions"][-1]["origin_monotonic"] = float("nan")
    elif fault == "missing_offset":
        row.pop("dispatch_offset_s")
    elif fault == "offset":
        row["dispatch_offset_s"] += 0.1
    elif fault == "lateness":
        row["send_lateness_s"] += 0.1
    elif fault == "nan_lateness":
        row["send_lateness_s"] = float("nan")
    write_jsonl(run / "run/client_requests.jsonl", records)
    (run / "run/replay_summary.json").write_text(json.dumps(summary))
    ids = json.loads((trace / "request_ids.json").read_text())
    if fault is None:
        frames = native_client_rows(run, canonical_workload(trace), ids)
        expected = [client_latency(row)[0] for row in ids["rows"] if row["role"] == "formal"]
        assert list(frames["repeat01"]["ttft_ms"]) == pytest.approx(expected)
    else:
        with pytest.raises(ValueError, match="[Tt]race"):
            native_client_rows(run, canonical_workload(trace), ids)
