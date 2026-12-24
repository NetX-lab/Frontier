"""Evaluate Frontier-Flash Milestone M3 Acceptance Gates.

1. ForkServer throughput benchmark: 96 full 1,000-request vLLM candidates across
   32 vCPUs (target: > 500 evals/min measured on 32 vCPUs, > 1,000/min projected
   on 64 cores, < 5 ms os.fork() spawn).
2. Opt-in step_fast_forward(K) wave folding parity & speedup on DSV4
   canonical_fixed_6144_1024 (block_size=256), single-lane and 2x_tp8_dp4_ep32_coloc.
3. End-to-end RSI anti-reward-hacking & CRN sensitivity demonstration.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

FRONTIER_ROOT = Path(__file__).resolve().parents[1]
if str(FRONTIER_ROOT) not in sys.path:
    sys.path.insert(0, str(FRONTIER_ROOT))

from frontier.flash.clock_supervisor import (
    HostCPUTimer,
    VirtualClockSupervisor,
    WorkloadRequest,
    load_frontier_trace,
)
from frontier.flash.ghost_executor import (
    FrontierGhostExecutor,
    GhostExecutorConfig,
    build_vllm_config_for_ghost,
    ghost_executor_context,
)
from frontier.flash.ghost_realizer import StoppingHazardConfig
from frontier.flash.lut_evaluator import FrontierFlashLUT
from frontier.flash.rsi_runner import CandidateSpec, FrontierFlashForkServer

FLUT_DIR = Path(os.environ.get("FRONTIER_FLASH_TEST_FLUT_DIR", "/tmp/flut_test"))
LLAMA_16K_FLUT = str(FLUT_DIR / "llama2_7b_h200_tp1_16k.flut")
DSV4_DP4_FLUT = str(FLUT_DIR / "dsv4_h200_tp8_dp4_ep32.flut")
TRACE_DIR = FRONTIER_ROOT / "data" / "processed_traces"


def _write_patch(patch_dir: Path, rel_path: str, content: str) -> Path:
    dst = patch_dir / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(content)
    return dst


def bench_fork_server_throughput(num_candidates: int = 96, max_workers: int = 32) -> Dict[str, Any]:
    trace_csv = TRACE_DIR / "splitwise_code.csv"
    with FrontierFlashForkServer(
        flut_path=LLAMA_16K_FLUT,
        frontier_model_name="llama2_7b_dense_example",
        trace_path=trace_csv,
        trace_loader_kwargs=dict(max_requests=1000, default_qps=10.0, max_total_tokens=4096),
        vllm_config_kwargs=dict(
            max_model_len=4096,
            max_num_seqs=64,
            max_num_batched_tokens=16384,
            block_size=16,
            dtype="float16",
        ),
        executor_config_kwargs=dict(num_gpu_blocks_override=14310),
        watchdog_ms=50.0,
        charge_host_cpu=True,
        enable_wave_folding=False,
        max_workers=max_workers,
    ) as srv:
        # Measure clean solo os.fork() spawn latency before 32-way burst contention
        solo_pforks = [
            srv.evaluate_one(CandidateSpec(candidate_id=f"solo_probe_{i}")).parent_fork_ms
            for i in range(5)
        ]
        specs = [CandidateSpec(candidate_id=f"cand_{i:03d}") for i in range(num_candidates)]
        t0 = time.perf_counter()
        results = srv.evaluate_batch(specs, max_workers=max_workers)
        elapsed_s = time.perf_counter() - t0
        parent_threads = srv.parent_threads
        boot_s = srv.boot_time_s

    ok = [r for r in results if r.status == "OK"]
    pforks = np.array([r.parent_fork_ms for r in ok], dtype=np.float64)
    spawns = np.array([r.spawn_ms for r in ok], dtype=np.float64)
    walls = np.array([r.wallclock_ms for r in ok], dtype=np.float64)
    sims = np.array([r.sim_wallclock_s for r in ok], dtype=np.float64)
    solo_p50 = float(np.percentile(solo_pforks, 50))
    evals_per_min = (len(ok) / elapsed_s) * 60.0
    projected_64_core = evals_per_min * (64.0 / max_workers)
    return {
        "gate": "fork_server_throughput_1k_reqs",
        "num_candidates": num_candidates,
        "ok_candidates": len(ok),
        "max_workers": max_workers,
        "parent_threads": parent_threads,
        "boot_time_s": round(boot_s, 3),
        "batch_wallclock_s": round(elapsed_s, 3),
        "evals_per_min_measured": round(evals_per_min, 1),
        "evals_per_min_projected_64core": round(projected_64_core, 1),
        "solo_parent_fork_ms_p50": round(solo_p50, 3),
        "solo_parent_fork_ms_all": [round(x, 3) for x in solo_pforks],
        "burst_parent_fork_ms_p50": round(float(np.percentile(pforks, 50)), 3),
        "burst_parent_fork_ms_p99": round(float(np.percentile(pforks, 99)), 3),
        "spawn_ms_p50": round(float(np.percentile(spawns, 50)), 3),
        "spawn_ms_p99": round(float(np.percentile(spawns, 99)), 3),
        "candidate_wall_ms_p50": round(float(np.percentile(walls, 50)), 1),
        "candidate_sim_s_p50": round(float(np.percentile(sims, 50)), 3),
        "pass": evals_per_min > 500.0 and solo_p50 < 5.0 and parent_threads == 1,
    }


def bench_wave_folding_dsv4() -> Dict[str, Any]:
    from vllm.v1.engine.core import EngineCore

    trace_csv = TRACE_DIR / "canonical_fixed_6144_1024_req128_qps1" / "trace.csv"
    reqs_128 = load_frontier_trace(trace_csv)

    def _run(topology: str, fold: bool, charge_cpu: bool, reqs: List[WorkloadRequest]):
        lut = FrontierFlashLUT.load(DSV4_DP4_FLUT)
        if topology == "single_lane":
            lids = [0]
            dp_groups = [[0]]
        else:
            lids = list(range(8))
            dp_groups = [[0, 1, 2, 3], [4, 5, 6, 7]]
        lanes = {}
        for lid in lids:
            vcfg = build_vllm_config_for_ghost(
                "deepseek-ai/DeepSeek-V4-Flash",
                max_model_len=8192,
                max_num_seqs=64,
                max_num_batched_tokens=8192,
                block_size=256,
                enable_chunked_prefill=True,
                dtype="bfloat16",
                tp=8,
            )
            gcfg = GhostExecutorConfig(
                lut=lut,
                crn_seed=42,
                cudagraph_capture_sizes=(8, 16, 24),
                frontier_model_name="deepseek-ai/DeepSeek-V4-Flash",
                lane_id=lid,
            )
            with ghost_executor_context(gcfg):
                lanes[lid] = EngineCore(vcfg, FrontierGhostExecutor, log_stats=False)
        sup = VirtualClockSupervisor(
            lanes,
            dp_groups=dp_groups,
            host_timer=HostCPUTimer(charge_host_cpu=charge_cpu, watchdog_ms=50.0),
            enable_wave_folding=fold,
            max_fold_k=256,
        )
        res = sup.run(reqs)
        for eng in lanes.values():
            eng.shutdown()
        lut.close()
        return res

    out: Dict[str, Any] = {}
    for topo, reqs in (("single_lane", reqs_128[:32]), ("2x_tp8_dp4_ep32_coloc", reqs_128)):
        rk1_nc = _run(topo, False, False, reqs)
        rwf_nc = _run(topo, True, False, reqs)
        max_ttft_diff = max(
            abs(rwf_nc.requests[rid].ttft_ms - rk1_nc.requests[rid].ttft_ms)
            for rid in rk1_nc.requests
        )
        max_tpot_diff = max(
            abs(rwf_nc.requests[rid].tpot_ms - rk1_nc.requests[rid].tpot_ms)
            for rid in rk1_nc.requests
        )
        max_e2e_diff = max(
            abs(rwf_nc.requests[rid].request_e2e_time_ms - rk1_nc.requests[rid].request_e2e_time_ms)
            for rid in rk1_nc.requests
        )
        rk1_cpu = _run(topo, False, True, reqs)
        rwf_cpu = _run(topo, True, True, reqs)
        s_k1 = rk1_cpu.summary()
        s_wf = rwf_cpu.summary()
        tpot_pct_diff = abs(s_wf["tpot_mean_ms"] - s_k1["tpot_mean_ms"]) / max(1e-9, s_k1["tpot_mean_ms"]) * 100.0
        out[topo] = {
            "num_requests": len(reqs),
            "k1_wall_s_no_cpu": round(rk1_nc.sim_wallclock_s, 4),
            "wf_wall_s_no_cpu": round(rwf_nc.sim_wallclock_s, 4),
            "speedup_no_cpu": round(rk1_nc.sim_wallclock_s / max(1e-9, rwf_nc.sim_wallclock_s), 2),
            "k1_wall_s_with_cpu": round(rk1_cpu.sim_wallclock_s, 4),
            "wf_wall_s_with_cpu": round(rwf_cpu.sim_wallclock_s, 4),
            "speedup_with_cpu": round(rk1_cpu.sim_wallclock_s / max(1e-9, rwf_cpu.sim_wallclock_s), 2),
            "total_steps": rwf_nc.total_steps,
            "total_folded_steps": rwf_nc.total_folded_steps,
            "total_wave_jumps": rwf_nc.total_wave_jumps,
            "folded_fraction": round(rwf_nc.total_folded_steps / max(1, rwf_nc.total_steps), 4),
            "exact_parity_max_ttft_diff_ms": max_ttft_diff,
            "exact_parity_max_tpot_diff_ms": max_tpot_diff,
            "exact_parity_max_e2e_diff_ms": max_e2e_diff,
            "cpu_charged_tpot_rel_diff_pct": round(tpot_pct_diff, 4),
            "k1_tpot_mean_ms": round(s_k1["tpot_mean_ms"], 4),
            "wf_tpot_mean_ms": round(s_wf["tpot_mean_ms"], 4),
        }
    return out


def bench_anti_reward_hacking_and_crn() -> Dict[str, Any]:
    sched_src = Path(importlib.import_module("vllm.v1.core.sched.scheduler").__file__).read_text()
    bp_src = Path(importlib.import_module("vllm.v1.core.block_pool").__file__).read_text()

    with tempfile.TemporaryDirectory(prefix="ff_m3_guards_") as td:
        tdir = Path(td)
        # 1. Severe O(N^2) stall -> WATCHDOG_TIMEOUT
        idx = sched_src.index("    def schedule(")
        colon = sched_src.index(":\n", idx)
        p_on2 = tdir / "on2"
        _write_patch(
            p_on2,
            "vllm/v1/core/sched/scheduler.py",
            sched_src[: colon + 2]
            + "        _acc = 0\n"
            + "        for _i in range(4000):\n"
            + "            for _j in range(4000):\n"
            + "                _acc += _i ^ _j\n"
            + sched_src[colon + 2 :],
        )

        # 2. Synthetic BlockPool aliasing -> KV_INVARIANT_VIOLATION
        bp_idx = bp_src.index("    def get_new_blocks(")
        bp_colon = bp_src.index(":\n", bp_idx)
        p_alias = tdir / "alias"
        _write_patch(
            p_alias,
            "vllm/v1/core/block_pool.py",
            bp_src[: bp_colon + 2] + "        return [self.blocks[1]] * num_blocks\n" + bp_src[bp_colon + 2 :],
        )

        # 3. Mild 0.3 ms scheduler inefficiency for CRN sensitivity demo
        p_slow3 = tdir / "slow3"
        _write_patch(
            p_slow3,
            "vllm/v1/core/sched/scheduler.py",
            sched_src[: colon + 2]
            + "        import time as _t\n"
            + "        _s = _t.clock_gettime_ns(_t.CLOCK_THREAD_CPUTIME_ID)\n"
            + "        while _t.clock_gettime_ns(_t.CLOCK_THREAD_CPUTIME_ID) - _s < 300_000:\n"
            + "            pass\n"
            + sched_src[colon + 2 :],
        )

        reqs_guard = [WorkloadRequest(f"r{i}", 0.0, 2048, 8) for i in range(8)]
        reqs_crn = [WorkloadRequest(f"c{i}", i * 0.04, 128, 128, ignore_eos=False) for i in range(16)]
        with FrontierFlashForkServer(
            flut_path=LLAMA_16K_FLUT,
            frontier_model_name="llama2_7b_dense_example",
            traces={"guard": reqs_guard, "crn": reqs_crn},
            vllm_config_kwargs=dict(
                max_model_len=4096,
                max_num_seqs=32,
                max_num_batched_tokens=4096,
                block_size=16,
                dtype="float16",
            ),
            executor_config_kwargs=dict(num_gpu_blocks_override=4096),
            stopping_config=StoppingHazardConfig(mode="hazard", hazard_rate=0.015, min_tokens=16, max_tokens=200),
            watchdog_ms=50.0,
            charge_host_cpu=True,
        ) as srv:
            r_on2 = srv.evaluate_one(CandidateSpec("on2_stall", patch_dir=p_on2, trace_name="guard"))
            r_alias = srv.evaluate_one(CandidateSpec("kv_alias", patch_dir=p_alias, trace_name="guard"))
            r_oop_pen = srv.evaluate_one(
                CandidateSpec(
                    "oop_batch_262k_pen",
                    trace_name="guard",
                    vllm_config_overrides={"max_num_batched_tokens": 262144},
                    executor_config_overrides={"oop_mode": "penalize", "oop_penalty_multiplier": 1.5},
                )
            )
            r_oop_warn = srv.evaluate_one(
                CandidateSpec(
                    "oop_batch_262k_warn",
                    trace_name="guard",
                    vllm_config_overrides={"max_num_batched_tokens": 262144},
                )
            )
            r_oop_strict = srv.evaluate_one(
                CandidateSpec(
                    "oop_batch_262k_strict",
                    trace_name="guard",
                    vllm_config_overrides={"max_num_batched_tokens": 262144},
                    executor_config_overrides={"oop_mode": "strict"},
                )
            )
            r_a = srv.evaluate_one(CandidateSpec("crn_cand_A", patch_dir=p_slow3, trace_name="crn", crn_seed=101))
            r_b = srv.evaluate_one(CandidateSpec("crn_cand_B", trace_name="crn", crn_seed=101))

    return {
        "on2_watchdog": {"status": r_on2.status, "error": r_on2.error[:120]},
        "kv_aliasing": {"status": r_alias.status, "error": r_alias.error[:120]},
        "oop_batching": {
            "warn_oop_fraction": round(r_oop_warn.oop_fraction, 4),
            "warn_ttft_p50": round(r_oop_warn.ttft_p50, 3),
            "penalized_ttft_p50": round(r_oop_pen.ttft_p50, 3),
            "strict_status": r_oop_strict.status,
        },
        "crn_resolution": {
            "cand_a_tpot_p50": round(r_a.tpot_p50, 4),
            "cand_b_tpot_p50": round(r_b.tpot_p50, 4),
            "cand_a_steps": r_a.total_steps,
            "cand_b_steps": r_b.total_steps,
            "rel_improvement_pct": round((r_a.tpot_p50 - r_b.tpot_p50) / max(1e-9, r_a.tpot_p50) * 100.0, 2),
        },
    }


def main() -> None:
    report = {
        "throughput": bench_fork_server_throughput(num_candidates=96, max_workers=32),
        "wave_folding_dsv4": bench_wave_folding_dsv4(),
        "anti_reward_hacking_and_crn": bench_anti_reward_hacking_and_crn(),
    }
    print(json.dumps(report, indent=2))
    out_path = Path("/tmp/m3_gate_report.json")
    out_path.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
