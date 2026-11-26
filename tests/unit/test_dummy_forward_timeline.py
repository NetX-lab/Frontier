"""Per-role forward tables of a ticket 34 dummy_forward run, on the synthetic stage of the gate tests."""

import json

import pytest

from tests.integration.step5_pd import dummy_forward_timeline as timeline
from tests.unit.test_dummy_forward_gates import (
    BASE_NS, DP, MS, ORIGINS, ROLES, SPAN_MS, TP, build_stage, pid, schedule, trace_path, write_gz)

STEPS_PER_ROLE = 2 * 40  # all-dummy steps of the profiled waves 1 and 2; wave 0 is left out


def forward_trace(role, dp, tp, extra_all_gather_at=None):
    """Per profiled step: a graph launch 50 us after the launch stamp with an all-gather, a GEMM and a
    reduce-scatter whose collectives wait longer on higher ranks, then a tail kernel after the exit."""
    rank = dp * TP + tp
    events, correlation = [], 0
    for wall_s, _, _ in schedule(0.0):
        if wall_s < ORIGINS["dummy_wave_profiled"]:
            continue
        step_us = (int(wall_s * 1e9) - BASE_NS) / 1e3
        launch = step_us + 2 * MS / 1e3 + 50
        exit_us = step_us + 5 * MS / 1e3
        correlation += 2
        kernels = [("ncclDevKernel_AllGather_RING_LL", launch + 30, 100 + 10 * rank),
                   ("grouped_gemm", launch + 140 + 10 * rank, 500),
                   ("ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL", launch + 650 + 10 * rank, 60 + 5 * rank)]
        if wall_s == extra_all_gather_at:
            kernels.append(("ncclDevKernel_AllGather_RING_LL", launch + 800, 10))
        events.append({"ph": "X", "cat": "cuda_runtime", "name": "cudaGraphLaunch", "pid": pid(role, dp, tp),
                       "tid": 7, "ts": launch, "dur": 20, "args": {"correlation": correlation}})
        events += [{"ph": "X", "cat": "kernel", "name": name, "pid": 0, "tid": 7, "ts": ts, "dur": dur,
                    "args": {"correlation": correlation}} for name, ts, dur in kernels]
        events += [{"ph": "X", "cat": "cuda_runtime", "name": "cudaLaunchKernel", "pid": pid(role, dp, tp),
                    "tid": 7, "ts": exit_us + 100, "dur": 5, "args": {"correlation": correlation + 1}},
                   {"ph": "X", "cat": "kernel", "name": "tail_kernel", "pid": 0, "tid": 7, "ts": exit_us + 110,
                    "dur": 40, "args": {"correlation": correlation + 1}}]
    return {"schemaVersion": 1, "distributedInfo": {"rank": rank, "world_size": DP * TP},
            "baseTimeNanoseconds": BASE_NS, "traceEvents": events}


def forward_stage(tmp_path, extra_all_gather_at=None):
    stage = build_stage(tmp_path, lifecycles=("probe",))
    for role in ROLES:
        for dp in range(DP):
            for tp in range(TP):
                write_gz(trace_path(stage, role, dp, tp), json.dumps(forward_trace(
                    role, dp, tp, extra_all_gather_at if (role, dp, tp) == ("decode", 1, 1) else None)))
    return stage


def test_each_role_gets_its_forward_tables(tmp_path, capsys):
    stage = forward_stage(tmp_path)
    output = tmp_path / "timeline.json"
    assert timeline.main(["--stage-dir", str(stage), "--output", str(output)]) == 0
    assert capsys.readouterr().out.startswith("DUMMY_FORWARD_TIMELINE ")
    result = json.loads(output.read_text())
    assert (result["case"], result["lifecycle"]) == ("h200_32", "probe")
    for role in ROLES:
        entry = result["roles"][role]
        assert (entry["all_dummy_steps"], entry["steps_on_every_rank"]) == (STEPS_PER_ROLE, STEPS_PER_ROLE)
        assert sorted(trace["rank"] for trace in entry["traces"].values()) == list(range(DP * TP))
        assert {trace["steps_without_graph_launch"] for trace in entry["traces"].values()} == {0}
        forward = entry["forward"]
        assert forward["device_span_ms"]["n"] == DP * TP * STEPS_PER_ROLE
        # The span grows with the rank's collective waits: 680 + 15 * rank us.
        assert (forward["device_span_ms"]["min"], forward["device_span_ms"]["max"]) == pytest.approx((0.680, 0.725))
        assert forward["graph_launches"]["mean"] == 1 and forward["device_activities"]["mean"] == 3
        assert forward["span_with_tail_ms"]["mean"] == pytest.approx(3.070)
        assert forward["probe_span_ms"]["mean"] == pytest.approx(SPAN_MS + 0.3)
        collectives = entry["dp_collectives"]
        assert collectives["all_gather"]["kernels_per_forward"] == [1]
        assert collectives["all_gather"]["minimum_ms"]["mean"] == pytest.approx(0.100)
        assert collectives["all_gather"]["rank_mean_ms"]["mean"] == pytest.approx(0.115)
        assert collectives["reduce_scatter"]["minimum_ms"]["mean"] == pytest.approx(0.060)
        [group] = entry["routed_groups"]
        assert (group["kernels"], group["forwards"], group["segments_per_forward"]) == (
            ["grouped_gemm"], DP * TP * STEPS_PER_ROLE, 1)
        assert group["segment_span_ms"] == pytest.approx(0.520)
        assert entry["tail"]["device_ms_by_name"] == {"tail_kernel": pytest.approx(0.040)}


def test_a_step_with_uneven_collective_counts_is_left_out_of_the_minimum(tmp_path):
    profiled = [wall_s for wall_s, real, _ in schedule(0.0) if wall_s >= ORIGINS["dummy_wave_profiled"] + 13 and not real]
    stage = forward_stage(tmp_path, extra_all_gather_at=profiled[0])
    result = timeline.timeline(stage)
    assert result["roles"]["prefill"]["dp_collectives"]["all_gather"]["steps_with_uneven_kernel_counts"] == 0
    decode = result["roles"]["decode"]["dp_collectives"]["all_gather"]
    assert decode["steps_with_uneven_kernel_counts"] == 1
    assert decode["minimum_ms"]["n"] == STEPS_PER_ROLE - 1
