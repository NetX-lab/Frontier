"""Post-run soft gates of a ticket 34 dummy_forward run, on a synthetic stage."""

import gzip
import json
from pathlib import Path

import pytest

from tests.integration.step5_pd import dummy_forward_gates as gates

TP, DP = 2, 2
ROLES = ("prefill", "decode")
WAVE = {"requests": 3, "interval_s": 10, "lead_s": 3, "prompt_tokens": 64, "output_tokens": 2}
ORIGINS = {"dummy_wave": 5_000.0, "dummy_wave_profiled": 5_100.0}
ALL_DUMMY = 40  # all-dummy steps after each wave's mixed step
STEP_S = 0.02
SPAN_MS = 30.0
MS = 1_000_000
BASE_NS = 4_000 * 10**9  # the traces' base time
CLEAN_TTFT = {"clean1": (100.0, 102.0, 104.0), "clean2": (101.0, 103.0, 105.0)}
CLEAN_TPOT = {"clean1": (20.0, 20.2, 20.4), "clean2": (20.1, 20.3, 20.5)}


def pid(role, dp, tp):
    return (1000 if role == "prefill" else 2000) + 10 * dp + tp


def schedule(profiled_shift_ms):
    """Steps of one role as (wall_s, engines with requests, CUDA-event span).

    Each wave runs one mixed step, in which engine 0 holds the request, then `ALL_DUMMY`
    all-dummy steps whose span grows by 0.2 ms per wave.
    """
    steps = []
    for phase, origin in ORIGINS.items():
        shift = profiled_shift_ms if phase == "dummy_wave_profiled" else 0.0
        for wave in range(WAVE["requests"]):
            start = origin + WAVE["lead_s"] + wave * WAVE["interval_s"] + 0.1
            steps.append((start, {0}, 25.0))
            steps += [(start + (index + 1) * STEP_S, set(), SPAN_MS + 0.2 * wave + shift)
                      for index in range(ALL_DUMMY)]
    return steps


def probe_records(role, dp, tp, steps):
    perf = 7 * 10**15 + dp * 10**12  # each host has its own perf_counter origin
    records = [{"kind": "header", "role": role, "host": f"{role}-{dp}", "pid": pid(role, dp, tp),
                "tp_rank": tp, "tp_size": TP, "dp_rank": dp, "dp_size": DP, "clock": "perf_counter_ns",
                "wall_ns": 0, "perf_ns": perf}]
    for _ in range(2):
        records.append({"kind": "step", "seq": len(records), "wall_ns": 10**12, "enter": perf, "dummy": True,
                        "profile": True, "reqs": 1, "tokens": 1})
    for ordinal, (wall_s, real, span) in enumerate(steps, 1):
        enter = perf + int(wall_s * 1e9)
        records.append({"kind": "step", "seq": len(records), "wall_ns": int(wall_s * 1e9), "enter": enter,
                        "dummy": dp not in real, "profile": False, "reqs": 1, "tokens": 64 if dp in real else 1,
                        "sync": {"ordinal": ordinal, "enter": enter + 10_000, "reduce_enter": enter + 20_000,
                                 "reduce_exit": enter + MS, "exit": enter + MS + 100_000},
                        "launch": enter + 2 * MS, "exit": enter + 5 * MS, "gap_ms": 0.08, "span_ms": span})
    return records


def trace(role, dp, tp, steps):
    """One worker's trace: a CUDA graph launch 50 us into each profiled step, and its kernels."""
    events = []
    for wall_s, _, _ in steps:
        if wall_s >= ORIGINS["dummy_wave_profiled"]:
            ts = (int(wall_s * 1e9) + 2 * MS - BASE_NS) / 1e3 + 50
            events += [{"ph": "X", "cat": "cuda_runtime", "name": "cudaGraphLaunch", "pid": pid(role, dp, tp),
                        "tid": 7, "ts": ts, "dur": 20},
                       {"ph": "X", "cat": "kernel", "name": "gemm", "pid": 0, "tid": 7, "ts": ts + 30, "dur": 900}]
    return {"schemaVersion": 1, "distributedInfo": {"rank": dp * TP + tp, "world_size": DP * TP},
            "baseTimeNanoseconds": BASE_NS, "traceEvents": events}


def write_gz(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as stream:
        stream.write(text)


def summary(name, probe_ttft, lifecycles):
    if name != "probe":
        return {"status": "CLIENT_WORKLOAD_VERIFIED", "repetitions": [
            {"metrics": {"ttft_ms": {"mean": ttft}, "tpot_ms": {"mean": tpot}}}
            for ttft, tpot in zip(CLEAN_TTFT[name], CLEAN_TPOT[name])]}
    return {"status": "CLIENT_WORKLOAD_VERIFIED",
            "repeat_metric_means": {"ttft_ms": probe_ttft, "tpot_ms": 20.3} if len(lifecycles) > 1 else None,
            "dummy_waves": {phase: {"origin_monotonic": 0.0, "origin_wall": origin, "client_verified": True}
                            for phase, origin in ORIGINS.items()}}


def build_stage(root: Path, lifecycles=("clean1", "probe", "clean2"), probe_ttft=103.0, profiled_shift_ms=0.0):
    stage = root / "stage"
    stage.mkdir()
    (stage / "config.json").write_text(json.dumps({
        "case_id": "h200_32", "job_tag": "t34test", "replica": 4,
        "engine": {"tensor_parallel_size": TP, "data_parallel_size": DP},
        "canonical_replay": {"kind": "dummy_forward"},
        "lifecycles": [{"name": name, "settings": {"host_step_probe": True} if name == "probe" else {}}
                       for name in lifecycles]}))
    plan = {"kind": "dummy_forward", "dummy_wave": WAVE, "dummy_wave_profile_windows": [
        {"role": role, "start_s": 0, "stop_s": 40, "request": {"profile_prefix": f"dummy_wave_{role}",
                                                               "max_iterations": 512}} for role in ROLES]}
    (stage / "trace/probe").mkdir(parents=True)
    (stage / "trace/probe/replay_plan.json").write_text(json.dumps(plan))
    steps = schedule(profiled_shift_ms)
    for name in lifecycles:
        evidence = stage / "evidence/lifecycles" / name
        for position, (role, dp) in enumerate((role, dp) for role in ROLES for dp in range(DP)):
            node = evidence / "nodes" / f"{role}-{dp}"
            node.mkdir(parents=True)
            node_plan = {"role": role, "lane": dp, "position": position}
            (node / "result.json").write_text(json.dumps(
                {"stage": "finished", "plan": node_plan, "workload_returncode": 0}))
            for marker in ("drained.json", "native_stopped.json") + (("server_ready.json",) if dp == 0 else ()):
                (node / marker).write_text("{}")
            if position == 0:
                (node / "replay.log").write_text('CANONICAL_DONE {"status": "CLIENT_WORKLOAD_VERIFIED"}\n')
            if name != "probe":
                continue
            for tp in range(TP):
                write_gz(node / "host_probe" / f"{role}_{dp}_{tp}.jsonl.gz",
                         "".join(json.dumps(record) + "\n" for record in probe_records(role, dp, tp, steps)))
                write_gz(node / "torch_trace" / f"dummy_wave_{role}_dp{dp}_pp0_tp{tp}_dcp0_ep{dp * TP + tp}"
                                                f"_rank{tp}.1793.pt.trace.json.gz",
                         json.dumps(trace(role, dp, tp, steps)))
        (evidence / "replay").mkdir()
        (evidence / "replay/canonical_summary.json").write_text(json.dumps(summary(name, probe_ttft, lifecycles)))
    return stage


def probe_path(stage, role, dp, tp):
    return stage / "evidence/lifecycles/probe/nodes" / f"{role}-{dp}" / "host_probe" / f"{role}_{dp}_{tp}.jsonl.gz"


def edit_probe(stage, role, dp, tp, edit):
    path = probe_path(stage, role, dp, tp)
    with gzip.open(path, "rt") as stream:
        records = [json.loads(line) for line in stream]
    write_gz(path, "".join(json.dumps(record) + "\n" for record in edit(records)))


def trace_path(stage, role, dp, tp):
    return next((stage / "evidence/lifecycles/probe/nodes" / f"{role}-{dp}" / "torch_trace").glob(
        f"dummy_wave_{role}_dp{dp}_pp0_tp{tp}_*"))


def run(stage, capsys, *extra):
    report_path = stage.parent / "gates.json"
    assert gates.main(["--stage-dir", str(stage), "--report", str(report_path), *extra]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed[0].startswith("DUMMY_FORWARD_GATES ")
    return json.loads(report_path.read_text()), json.loads(printed[0].split(" ", 1)[1])


def test_complete_run_passes_every_gate(tmp_path, capsys):
    report, line = run(build_stage(tmp_path), capsys)
    assert line == {gate: "PASS" for gate in ("lifecycle_completeness", "probe_files", "wave_capture",
                                              "trace_files", "profiler_check", "admission")}
    assert report["unverified"] == []
    assert report["lifecycles"] == ["clean1", "probe", "clean2"]
    for role in ROLES:
        # No probe file has its `end` line: the force-killed workers never write it.
        assert report["gates"]["probe_files"][role] == {
            "status": "PASS", "processes": DP * TP, "joined_all_reduces": 2 * 3 * (1 + ALL_DUMMY),
            "trailing_partial_all_reduces": 0}
        for phase in gates.PHASES:
            capture = report["gates"]["wave_capture"][role][phase]
            assert (capture["all_dummy_steps"], capture["outside_waves"]) == (3 * ALL_DUMMY, 0)
            assert capture["per_wave"] == {str(wave): ALL_DUMMY for wave in range(3)}
        files = report["gates"]["trace_files"][role]["files"]
        assert sorted(entry["rank"] for entry in files.values()) == list(range(DP * TP))
        assert {entry["all_dummy_steps_with_graph_launch"] for entry in files.values()} == {3 * ALL_DUMMY}
        check = report["gates"]["profiler_check"][role]
        assert check["unprofiled_wave_means_ms"] == pytest.approx([SPAN_MS + 0.2, SPAN_MS + 0.4])
        assert (check["shift_ms"], check["unprofiled_wave_range_ms"]) == pytest.approx((0.0, 0.2))
    admission = report["gates"]["admission"]
    assert (admission["clean_repeats"], admission["metrics"]["ttft_ms"]["clean_mean"]) == (6, pytest.approx(102.5))
    assert admission["metrics"]["ttft_ms"]["clean_repeat_range"] == pytest.approx(5.0)


def test_steps_a_force_killed_worker_left_unwritten_are_allowed(tmp_path, capsys):
    stage = build_stage(tmp_path)
    edit_probe(stage, "decode", 1, 1, lambda records: records[:-2])
    report, line = run(stage, capsys)
    assert line["probe_files"] == line["wave_capture"] == "PASS"
    assert report["gates"]["probe_files"]["decode"]["trailing_partial_all_reduces"] == 2
    assert report["gates"]["wave_capture"]["decode"]["dummy_wave_profiled"]["all_dummy_steps"] == 3 * ALL_DUMMY - 2


def test_missing_marker_marks_only_its_lifecycle(tmp_path, capsys):
    stage = build_stage(tmp_path)
    (stage / "evidence/lifecycles/clean2/nodes/decode-1/drained.json").unlink()
    report, line = run(stage, capsys)
    completeness = report["gates"]["lifecycle_completeness"]
    assert completeness["clean2"] == {"status": "UNVERIFIED", "problems": ["decode-1: no drained.json"]}
    assert completeness["clean1"]["status"] == completeness["probe"]["status"] == "PASS"
    assert report["unverified"] == ["lifecycle clean2"]
    assert line["admission"] == "PASS"


def test_probe_error_line_makes_only_that_role_unverified(tmp_path, capsys):
    stage = build_stage(tmp_path)
    edit_probe(stage, "prefill", 0, 1, lambda records: records + [{"kind": "error", "error": "boom"}])
    report, _ = run(stage, capsys)
    assert "disabled itself" in report["gates"]["probe_files"]["prefill"]["error"]
    for gate in ("trace_files", "profiler_check"):
        assert report["gates"][gate]["prefill"]["status"] == "UNVERIFIED"
        assert report["gates"][gate]["decode"]["status"] == "PASS"
    assert report["unverified"] == ["probe spans of prefill", "dummy_wave phase of prefill",
                                    "dummy_wave_profiled phase of prefill", "trace values of prefill",
                                    "trace spans and gaps of prefill"]


def test_too_few_all_dummy_steps_mark_the_phases(tmp_path, capsys):
    report, line = run(build_stage(tmp_path), capsys, "--min-all-dummy-steps", str(3 * ALL_DUMMY + 1))
    assert line["wave_capture"] == "UNVERIFIED"
    assert line["trace_files"] == line["profiler_check"] == "PASS"
    assert len(report["unverified"]) == 4


@pytest.mark.parametrize("fault, problem", [
    ("missing", "expected 0 to 3 once each"),
    ("rank", "is not engine 1 TP rank 0"),
    ("pid", "belong to no probe process"),
    ("outside", "no CUDA graph launch inside an all-dummy step"),
])
def test_trace_fault_marks_that_role(tmp_path, capsys, fault, problem):
    stage = build_stage(tmp_path)
    path = trace_path(stage, "decode", 1, 0)
    content = json.loads(gzip.open(path, "rt").read())
    if fault == "missing":
        path.unlink()
    else:
        if fault == "rank":
            content["distributedInfo"]["rank"] = 3
        for event in content["traceEvents"]:
            if fault == "pid" and event["pid"]:
                event["pid"] = 9
            if fault == "outside":
                event["ts"] += 5e6
        write_gz(path, json.dumps(content))
    report, _ = run(stage, capsys)
    assert report["gates"]["trace_files"]["prefill"]["status"] == "PASS"
    decode = report["gates"]["trace_files"]["decode"]
    assert decode["status"] == "UNVERIFIED"
    assert any(problem in text for text in decode["problems"])
    assert report["unverified"] == ["trace values of decode"]


def test_perturbed_admission_keeps_the_probe_spans_exploratory(tmp_path, capsys):
    report, line = run(build_stage(tmp_path, probe_ttft=110.0), capsys)
    assert line["admission"] == "PERTURBED"
    assert report["gates"]["admission"]["metrics"]["tpot_ms"]["within"]
    assert report["unverified"] == ["probe spans (admission PERTURBED; exploratory only)"]


def test_profiler_shift_beyond_the_unprofiled_range(tmp_path, capsys):
    report, line = run(build_stage(tmp_path, profiled_shift_ms=0.5), capsys)
    assert line["profiler_check"] == "UNVERIFIED"
    assert line["trace_files"] == "PASS"
    assert report["gates"]["profiler_check"]["decode"]["shift_ms"] == pytest.approx(0.5)
    assert report["unverified"] == ["trace spans and gaps of prefill", "trace spans and gaps of decode"]


def test_an_unreadable_trace_fails_only_its_gate(tmp_path, capsys):
    stage = build_stage(tmp_path)
    trace_path(stage, "prefill", 0, 0).write_bytes(b"not gzip")
    report, line = run(stage, capsys)
    assert "BadGzipFile" in report["gates"]["trace_files"]["prefill"]["error"]
    assert {gate: status for gate, status in line.items() if status != "PASS"} == {"trace_files": "UNVERIFIED"}


def test_probe_only_run_has_no_admission(tmp_path, capsys):
    report, line = run(build_stage(tmp_path, lifecycles=("probe",)), capsys)
    assert report["gates"]["admission"] == {"status": "NOT_APPLICABLE"}
    assert line["admission"] == "NOT_APPLICABLE"
    assert report["unverified"] == []


def test_other_run_kinds_are_rejected(tmp_path):
    stage = build_stage(tmp_path)
    config = json.loads((stage / "config.json").read_text())
    config["canonical_replay"]["kind"] = "canonical"
    (stage / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="not a dummy_forward run"):
        gates.run_gates(stage, 100)
