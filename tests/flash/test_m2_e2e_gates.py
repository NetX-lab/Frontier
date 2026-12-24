"""Milestone M2 end-to-end acceptance gate tests (Gates A, B, and C)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = REPO_ROOT / "benchmarks"
FRONTIER_ROOT = REPO_ROOT

if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))


def test_gate_a_c1_qps2_real_h200_e2e_gate(flash_flut_paths) -> None:
    import eval_m2_gates as em

    em.LLAMA_16K_FLUT = str(flash_flut_paths["llama2_7b_16k"])
    res = em.run_gate_a_c1_qps2()
    assert res["verdict"] == "PASS", f"Gate A failed: {res}"
    assert res["oop_fraction"] == 0.0, f"Expected 0.0 OOP fraction, got {res['oop_fraction']}"
    for metric_name, m in res["metrics"].items():
        assert m["relative_error_pct"] <= 10.0, (
            f"Gate A metric {metric_name} exceeded 10%: {m}"
        )


def test_gate_b_dsv4_64rank_smoke_and_parity(flash_flut_paths) -> None:
    import eval_m2_gates as em
    from frontier.flash.clock_supervisor import (
        HostCPUTimer,
        VirtualClockSupervisor,
        load_frontier_trace,
    )
    from frontier.flash.lut_evaluator import FrontierFlashLUT

    parity = em.run_dsv4_frontier_parity_check()
    assert parity["checks"], "Expected non-empty DSV4 parity checks"
    assert parity["max_relative_error_pct"] <= 0.1, f"DSV4 parity failed: {parity}"
    assert all(not c["oop"] for c in parity["checks"]), f"Unexpected OOP in parity: {parity}"

    trace_path = FRONTIER_ROOT / "data/processed_traces/canonical_fixed_6144_1024_req128_qps1/trace.csv"
    reqs = load_frontier_trace(
        trace_path,
        max_requests=16,
        default_qps=1.0,
        max_total_tokens=8192,
        prefix_id="dsv4_smoke",
    )
    lut = FrontierFlashLUT.load(flash_flut_paths["dsv4_ep32"])
    try:
        for cfg_name in ("2x_tp8_dp4_ep32_coloc", "p32_d32_disagg_tp8_dp4_ep32"):
            lanes, dp_groups, roles = em._build_dsv4_64rank_cluster(cfg_name, lut)
            sup = VirtualClockSupervisor(
                lanes,
                dp_groups=dp_groups,
                pd_roles=roles,
                host_timer=HostCPUTimer(charge_host_cpu=True, watchdog_ms=50.0),
            )
            res = sup.run(reqs)
            for eng in lanes.values():
                eng.shutdown()
            summary = res.summary()
            assert summary["num_requests"] == len(reqs)
            assert summary["out_of_profile_step_fraction"] < 0.05, (
                f"{cfg_name} OOP fraction too high: {summary['out_of_profile_step_fraction']}"
            )
    finally:
        lut.close()


def test_gate_c_throughput_1k_requests_under_2s(flash_flut_paths) -> None:
    import eval_m2_gates as em
    from frontier.flash.clock_supervisor import (
        HostCPUTimer,
        VirtualClockSupervisor,
        load_frontier_trace,
    )
    from frontier.flash.lut_evaluator import FrontierFlashLUT

    trace_path = FRONTIER_ROOT / "data/processed_traces/splitwise_code.csv"
    reqs = load_frontier_trace(
        trace_path,
        max_requests=1000,
        default_qps=10.0,
        max_total_tokens=8192,
        prefix_id="gate_c",
    )
    assert len(reqs) == 1000

    # 1. Llama-2 7B TP=1
    llama_lut = FrontierFlashLUT.load(flash_flut_paths["llama2_7b_16k"])
    try:
        llama_reqs = load_frontier_trace(
            trace_path,
            max_requests=1000,
            default_qps=10.0,
            max_total_tokens=4096,
            prefix_id="gate_c_llama",
        )
        eng = em._make_engine(
            "llama2_7b_dense_example",
            llama_lut,
            max_model_len=4096,
            max_num_seqs=64,
            max_num_batched_tokens=4096,
            block_size=16,
            enable_chunked_prefill=False,
            dtype="float16",
            tp=1,
            cudagraph_capture_sizes=tuple(range(1, 65)),
            decode_cuda_graph_mode="full_decode_only",
            lane_id=0,
        )
        sup = VirtualClockSupervisor(
            {0: eng},
            host_timer=HostCPUTimer(charge_host_cpu=True, watchdog_ms=50.0),
        )
        res = sup.run(llama_reqs)
        eng.shutdown()
        assert res.sim_wallclock_s < 2.0, (
            f"Llama-2 1k throughput exceeded 2.0s: {res.sim_wallclock_s:.4f}s"
        )
    finally:
        llama_lut.close()

    # 2. DeepSeek-V4-Flash 64-rank (2x TP8/DP4/EP32)
    dsv4_lut = FrontierFlashLUT.load(flash_flut_paths["dsv4_ep32"])
    try:
        lanes, dp_groups, roles = em._build_dsv4_64rank_cluster("2x_tp8_dp4_ep32_coloc", dsv4_lut)
        sup = VirtualClockSupervisor(
            lanes,
            dp_groups=dp_groups,
            pd_roles=roles,
            host_timer=HostCPUTimer(charge_host_cpu=True, watchdog_ms=50.0),
        )
        res = sup.run(reqs)
        for eng in lanes.values():
            eng.shutdown()
        assert res.sim_wallclock_s < 2.0, (
            f"DSV4 64-rank 1k throughput exceeded 2.0s: {res.sim_wallclock_s:.4f}s"
        )
    finally:
        dsv4_lut.close()
