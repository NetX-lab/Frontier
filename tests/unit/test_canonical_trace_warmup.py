"""Versioned warm-up placement and observed per-server prompt-class coverage."""

import asyncio
import csv
import json

import pytest

from tests.comparison.calibration.build_canonical_trace_workload import build
from tests.comparison.calibration.colocation_replay import replay_repetitions
from tests.comparison.calibration.pd_replay import canonical_workload, warmup_class_coverage
from tests.unit.test_canonical_trace_client_metrics import (
    make_frontier, make_native, refresh_checksum, run_normalize_and_gate,
)
from tests.unit.test_native_colocation_run_check import (
    make_case, pinned_harness, run_check, write_json,
)

CLASSES = [
    {"min": 512, "max": 1024, "max_inclusive": False},
    {"min": 1024, "max": 2048, "max_inclusive": False},
    {"min": 2048, "max": 4096, "max_inclusive": True},
]
SETTINGS = dict(seed=73, qps=4.0, num_formal_requests=5, num_warmup_requests=25,
                prompt_min_tokens=512, prompt_max_tokens=4096,
                output_min_tokens=2, output_max_tokens=4, repetitions=2,
                warmup_prompt_length_classes=CLASSES, warmup_server_stride=8)


@pytest.mark.parametrize("warmup_count", [24, 25, 31])
def test_v2_covers_every_class_for_every_divisor_of_stride(tmp_path, warmup_count):
    trace = tmp_path / "trace"
    manifest = build(trace, **(SETTINGS | {"num_warmup_requests": warmup_count}))
    assert manifest["generator"]["algorithm"] == "python_random_expovariate_and_uniform_integer_v2"
    assert manifest["generator"]["warmup_prompt_length_classes"] == CLASSES
    assert manifest["generator"]["warmup_server_stride"] == 8
    workload = canonical_workload(trace)
    for server_count in (1, 2, 4, 8):
        for server in range(server_count):
            lengths = [row["num_prefill_tokens"] for row in workload[2]
                       if row["frontier_request_id"] % server_count == server]
            assert any(512 <= n < 1024 for n in lengths)
            assert any(1024 <= n < 2048 for n in lengths)
            assert any(2048 <= n <= 4096 for n in lengths)
    assert workload[0]["arrivals"]["formal_phase_offset_s"] == workload[2][-1]["arrived_at"]
    other = tmp_path / "same"
    build(other, **(SETTINGS | {"num_warmup_requests": warmup_count}))
    assert {p.name: p.read_bytes() for p in trace.iterdir()} == {
        p.name: p.read_bytes() for p in other.iterdir()}


@pytest.mark.parametrize("changes", [
    {"num_warmup_requests": 23}, {"warmup_server_stride": 0},
    {"warmup_server_stride": None}, {"warmup_prompt_length_classes": None},
    {"warmup_prompt_length_classes": []},
    {"warmup_prompt_length_classes": [CLASSES[0], CLASSES[2]]},
    {"warmup_prompt_length_classes": [CLASSES[0] | {"max_inclusive": True}, *CLASSES[1:]]},
    {"warmup_prompt_length_classes": [*CLASSES[:-1], CLASSES[-1] | {"max": 4095}]},
])
def test_v2_refuses_invalid_class_configuration_before_writing(tmp_path, changes):
    trace = tmp_path / "trace"
    with pytest.raises(ValueError, match="Warm-up"):
        build(trace, **(SETTINGS | changes))
    assert not trace.exists()


@pytest.mark.parametrize("fault", ["classes", "stride", "both", "incompatible_stride", "too_few"])
def test_launcher_rejects_invalid_warmup_before_preparation(tmp_path, fault):
    from tests.comparison.calibration import native_colocation_launcher as launcher
    from tests.unit.test_native_colocation_launcher import make_config

    config, _ = make_config(tmp_path, tmp_path / "unused_harness")
    workload = config["workload"]
    if fault in ("classes", "both"):
        workload.pop("warmup_prompt_length_classes")
    if fault in ("stride", "both"):
        workload.pop("warmup_server_stride")
    if fault == "incompatible_stride":
        workload.update(warmup_server_stride=6, num_warmup_requests=24)
    if fault == "too_few":
        workload["num_warmup_requests"] = 23
    for validate in (launcher.validate_job_config, launcher.prepare_job):
        with pytest.raises(ValueError, match="[Ww]arm-up"):
            validate(config)
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize(("index", "prompt"), [(0, 1024), (8, 512), (16, 2047), (24, 4096)])
def test_reader_rejects_wrong_warmup_class_with_consistent_hashes(tmp_path, index, prompt):
    trace = tmp_path / "trace"
    build(trace, **SETTINGS)
    identities = json.loads((trace / "request_ids.json").read_text())
    identities["rows"][index]["num_prefill_tokens"] = prompt
    write_json(trace / "request_ids.json", identities)
    refresh_checksum(trace, "request_ids.json")
    for name in ("trace.csv", "warmup_pool.csv"):
        path = trace / name
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            fields, rows = reader.fieldnames, list(reader)
        rows[index]["num_prefill_tokens"] = prompt
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        refresh_checksum(trace, name)
    with pytest.raises(ValueError, match=f"warm-up row {index}.*declared prompt class"):
        canonical_workload(trace)


def test_v1_reader_preserves_random_warmup_placement(tmp_path):
    trace = tmp_path / "trace"
    build(trace, **{key: value for key, value in SETTINGS.items()
                   if key not in ("warmup_prompt_length_classes", "warmup_server_stride")})
    manifest, formal, warmup = canonical_workload(trace)
    assert manifest["generator"]["algorithm"] == "python_random_expovariate_and_uniform_integer_v1"
    assert len(formal) == SETTINGS["num_formal_requests"]
    assert len(warmup) == SETTINGS["num_warmup_requests"]


@pytest.mark.parametrize(("prompt", "expected"), [
    (512, [1, 0, 0]), (1023, [1, 0, 0]), (1024, [0, 1, 0]),
    (2047, [0, 1, 0]), (2048, [0, 0, 1]), (4096, [0, 0, 1]),
])
def test_declared_class_boundaries_are_counted_once(prompt, expected):
    rows = [{"segment": "warmup", "status": "completed", "server_index": 0,
             "num_prefill_tokens": prompt}]
    assert warmup_class_coverage(rows, CLASSES, 1) == [
        {"server_index": 0, "class_counts": expected}]


def test_v2_passes_frontier_native_and_gate_readers(tmp_path):
    trace = tmp_path / "trace"
    build(trace, **SETTINGS)
    native, _, _ = make_native(tmp_path / "native", trace)
    frontier = make_frontier(tmp_path, trace)
    result = run_normalize_and_gate(tmp_path, trace, native, frontier)
    assert result["reading"]["verdict"] == "PASS"


@pytest.mark.parametrize("algorithm", [
    "python_random_expovariate_and_uniform_integer_v1", "unknown",
])
def test_reader_rejects_classes_with_wrong_generator_version(tmp_path, algorithm):
    trace = tmp_path / "trace"
    manifest = build(trace, **SETTINGS)
    manifest["generator"]["algorithm"] = algorithm
    (trace / "manifest.json").write_text(json.dumps(manifest))
    refresh_checksum(trace, "manifest.json")
    with pytest.raises(ValueError, match="generator"):
        canonical_workload(trace)


def test_replay_rejects_server_count_not_dividing_stride_before_http(tmp_path):
    trace = tmp_path / "trace"
    build(trace, **SETTINGS)
    ids = json.loads((trace / "request_ids.json").read_text())
    with pytest.raises(ValueError, match="divide"):
        asyncio.run(replay_repetitions(canonical_workload(trace), ids,
                                     ["http://unused:1", "http://unused:2", "http://unused:3"],
                                     32768, 0.0, 1.0, 0.01))


@pytest.mark.parametrize("fault", [None, "class", "receipt", "missing_receipt"])
def test_run_check_recomputes_every_server_class_pair(tmp_path, pinned_harness, monkeypatch, fault):
    fixture = make_case(tmp_path / "case", pinned_harness, trace_settings=SETTINGS,
                        cold="class" if fault == "class" else None)
    run = fixture["run_dir"] / "run"
    repetitions = json.loads((run / "canonical_repetitions.json").read_text())
    if fault == "class":
        assert repetitions["repetitions"][0]["warmup_class_coverage"][0]["class_counts"][-1] == 0
    if fault in ("receipt", "missing_receipt"):
        last = repetitions["repetitions"][-1]
        if fault == "receipt":
            last["warmup_class_coverage"][0]["class_counts"][0] += 1
        else:
            last.pop("warmup_class_coverage")
        summary = json.loads((run / "replay_summary.json").read_text())
        summary["canonical_repetitions"] = repetitions
        write_json(run / "replay_summary.json", summary)
        write_json(run / "canonical_repetitions.json", repetitions)
    _, result = run_check(fixture, monkeypatch)
    assert result["status"] == ("PASS" if fault is None else "FAIL"), result["checks"]
    if fault is not None:
        assert result["checks"]["harness_pinned_and_client_rows"].startswith("PASS"), result["checks"]
        assert "Incomplete or inconsistent server/class" in result["checks"]["warm_servers"]
