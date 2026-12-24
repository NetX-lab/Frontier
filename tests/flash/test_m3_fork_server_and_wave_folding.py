"""Milestone M3 tests: FrontierFlashForkServer, anti-reward-hacking, CRN, wave folding."""

from __future__ import annotations

import inspect
import math
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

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
from frontier.flash.rsi_runner import (
    CandidateSpec,
    FrontierFlashForkServer,
    enforce_single_threaded_env,
    get_process_thread_count,
)
from frontier.flash.wave_folding import (
    compute_dp_sync_horizon,
    compute_graph_horizon,
    compute_kv_page_horizon,
)


TRACE_DIR = Path(__file__).resolve().parents[2] / "data" / "processed_traces"


def _make_llama_engine(
    lut: FrontierFlashLUT,
    *,
    max_model_len: int = 1024,
    max_num_seqs: int = 16,
    max_num_batched_tokens: int = 1024,
    block_size: int = 16,
    enable_prefix_caching: bool = False,
    num_gpu_blocks_override: int = 512,
    stopping_config: StoppingHazardConfig | None = None,
):
    from vllm.v1.engine.core import EngineCore

    vcfg = build_vllm_config_for_ghost(
        "llama2_7b_dense_example",
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        block_size=block_size,
        enable_prefix_caching=enable_prefix_caching,
        dtype="float16",
    )
    gcfg = GhostExecutorConfig(
        lut=lut,
        crn_seed=42,
        num_gpu_blocks_override=num_gpu_blocks_override,
        stopping_config=stopping_config or StoppingHazardConfig(),
    )
    with ghost_executor_context(gcfg):
        return EngineCore(vcfg, FrontierGhostExecutor, log_stats=False)


def _write_patched_vllm_file(patch_dir: Path, rel_path: str, content: str) -> Path:
    dst = patch_dir / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(content)
    return dst


def _vllm_module_source(mod_name: str) -> Path:
    import importlib

    mod = importlib.import_module(mod_name)
    assert mod.__file__ is not None
    return Path(mod.__file__)


# ------------------------------------------------------------------
# Wave folding unit tests (guard horizons + default OFF safety rule)
# ------------------------------------------------------------------


def test_wave_folding_default_off(flash_flut_paths):
    with FrontierFlashLUT.load(str(flash_flut_paths["llama2_7b"])) as lut:
        eng = _make_llama_engine(lut)
        sup = VirtualClockSupervisor({0: eng})
        assert sup.enable_wave_folding is False
        eng.shutdown()

    srv = FrontierFlashForkServer(
        flut_path=str(flash_flut_paths["llama2_7b"]),
        frontier_model_name="llama2_7b_dense_example",
        requests=[WorkloadRequest("r0", 0.0, 32, 8)],
    )
    assert srv.enable_wave_folding is False


def test_wave_folding_guard_horizons():
    # K_kv_page boundary checks (block_size=16)
    assert compute_kv_page_horizon(0, (16,), (4,), 1024) == 14
    assert compute_kv_page_horizon(10, (16,), (4,), 1024) == 4
    assert compute_kv_page_horizon(14, (16,), (4,), 1024) == 1
    assert compute_kv_page_horizon(15, (16,), (4,), 1024) == 1
    assert compute_kv_page_horizon(16, (16,), (4,), 1024) == 14
    # Allocated block cap binds before page boundary
    assert compute_kv_page_horizon(16, (16,), (2,), 1024) == 14
    assert compute_kv_page_horizon(16, (16,), (1,), 1024) == 1
    # max_model_len cap
    assert compute_kv_page_horizon(100, (256,), (4,), 108) == 6
    # DSV4 block_size=256 right after 6144-token prefill
    assert compute_kv_page_horizon(6144, (256,), (32,), 8192) == 254
    assert compute_kv_page_horizon(6398, (256,), (32,), 8192) == 1
    assert compute_kv_page_horizon(6399, (256,), (32,), 8192) == 1
    assert compute_kv_page_horizon(6400, (256,), (32,), 8192) == 254

    # K_graph with context bucket edges
    assert compute_graph_horizon(100, (), 256) == 256
    assert compute_graph_horizon(100, (128, 256, 512), 256) == 27
    assert compute_graph_horizon(127, (128, 256, 512), 256) == 1
    assert compute_graph_horizon(600, (128, 256, 512), 256) == 256

    # K_dp_sync
    assert compute_dp_sync_horizon(1, 3, 16, 256) == 256
    assert compute_dp_sync_horizon(4, 0, 16, 256) == 16
    assert compute_dp_sync_horizon(4, 15, 16, 256) == 1
    assert compute_dp_sync_horizon(4, 10, 16, 256) == 6


@pytest.mark.parametrize(
    "enable_prefix_caching,stopping_cfg",
    [
        (False, StoppingHazardConfig(mode="trace")),
        (True, StoppingHazardConfig(mode="trace")),
        (False, StoppingHazardConfig(mode="hazard", hazard_rate=0.02, min_tokens=4, max_tokens=200)),
    ],
)
def test_wave_folding_bit_exact_parity_llama(flash_flut_paths, enable_prefix_caching, stopping_cfg):
    ignore_eos = stopping_cfg.mode == "trace"
    reqs = [
        WorkloadRequest("r0", 0.0, 32, 96, ignore_eos=ignore_eos),
        WorkloadRequest("r1", 0.0, 48, 96, ignore_eos=ignore_eos),
        WorkloadRequest("r2", 0.25, 32, 64, ignore_eos=ignore_eos),
        WorkloadRequest("r3", 0.80, 64, 80, ignore_eos=ignore_eos),
    ]
    with FrontierFlashLUT.load(str(flash_flut_paths["llama2_7b"])) as lut:
        eng_k1 = _make_llama_engine(
            lut,
            enable_prefix_caching=enable_prefix_caching,
            stopping_config=stopping_cfg,
        )
        sup_k1 = VirtualClockSupervisor(
            {0: eng_k1},
            host_timer=HostCPUTimer(charge_host_cpu=False, watchdog_ms=50.0),
            enable_wave_folding=False,
        )
        res_k1 = sup_k1.run(reqs)
        eng_k1.shutdown()

        eng_wf = _make_llama_engine(
            lut,
            enable_prefix_caching=enable_prefix_caching,
            stopping_config=stopping_cfg,
        )
        sup_wf = VirtualClockSupervisor(
            {0: eng_wf},
            host_timer=HostCPUTimer(charge_host_cpu=False, watchdog_ms=50.0),
            enable_wave_folding=True,
            max_fold_k=64,
        )
        res_wf = sup_wf.run(reqs)
        eng_wf.shutdown()

    assert res_wf.total_wave_jumps > 0
    assert res_wf.total_folded_steps > 0
    assert res_wf.total_steps == res_k1.total_steps
    assert res_wf.kv_peak_blocks == res_k1.kv_peak_blocks
    assert res_wf.out_of_profile_steps == res_k1.out_of_profile_steps
    assert set(res_wf.requests.keys()) == set(res_k1.requests.keys())
    for rid in res_k1.requests:
        a = res_k1.requests[rid]
        b = res_wf.requests[rid]
        assert b.output_token_ids == a.output_token_ids
        assert b.ttft_ms == pytest.approx(a.ttft_ms, rel=0.0, abs=1e-9)
        assert b.tpot_ms == pytest.approx(a.tpot_ms, rel=0.0, abs=1e-9)
        assert b.request_e2e_time_ms == pytest.approx(a.request_e2e_time_ms, rel=0.0, abs=1e-9)
        assert b.completion_s == pytest.approx(a.completion_s, rel=0.0, abs=1e-12)


def test_wave_folding_dsv4_long_decode_parity_and_speedup(flash_flut_paths):
    from vllm.v1.engine.core import EngineCore

    trace_csv = TRACE_DIR / "canonical_fixed_6144_1024_req128_qps1" / "trace.csv"
    reqs = load_frontier_trace(trace_csv, max_requests=16)

    def _run_dsv4(fold: bool, charge_cpu: bool):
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
            flut_path=str(flash_flut_paths["dsv4_ep32"]),
            crn_seed=42,
            cudagraph_capture_sizes=(8, 16, 24),
            frontier_model_name="deepseek-ai/DeepSeek-V4-Flash",
        )
        with ghost_executor_context(gcfg):
            eng = EngineCore(vcfg, FrontierGhostExecutor, log_stats=False)
        sup = VirtualClockSupervisor(
            {0: eng},
            host_timer=HostCPUTimer(charge_host_cpu=charge_cpu, watchdog_ms=50.0),
            enable_wave_folding=fold,
            max_fold_k=256,
        )
        res = sup.run(reqs)
        eng.shutdown()
        return res

    r_k1 = _run_dsv4(False, False)
    r_wf = _run_dsv4(True, False)
    assert r_wf.total_wave_jumps > 0
    assert r_wf.total_folded_steps > r_wf.total_steps * 0.80
    assert r_wf.total_steps == r_k1.total_steps
    assert r_wf.kv_peak_blocks == r_k1.kv_peak_blocks
    for rid in r_k1.requests:
        a = r_k1.requests[rid]
        b = r_wf.requests[rid]
        assert b.output_token_ids == a.output_token_ids
        assert b.completion_s == pytest.approx(a.completion_s, rel=0.0, abs=1e-9)
        assert b.tpot_ms == pytest.approx(a.tpot_ms, rel=0.0, abs=1e-9)
    speedup = r_k1.sim_wallclock_s / max(1e-9, r_wf.sim_wallclock_s)
    assert speedup >= 3.0, f"Expected >=3x wave-folding speedup on DSV4 long decode, got {speedup:.2f}x"


# ------------------------------------------------------------------
# ForkServer harness + hot-reload + anti-reward-hacking + CRN
# ------------------------------------------------------------------


def test_fork_server_single_threaded_spawn_and_isolation(tmp_path: Path, flash_flut_paths):
    reqs = [WorkloadRequest(f"r{i}", i * 0.05, 64, 16) for i in range(8)]
    with FrontierFlashForkServer(
        flut_path=str(flash_flut_paths["llama2_7b"]),
        frontier_model_name="llama2_7b_dense_example",
        requests=reqs,
        vllm_config_kwargs=dict(
            max_model_len=512,
            max_num_seqs=16,
            max_num_batched_tokens=512,
            block_size=16,
            dtype="float16",
        ),
        executor_config_kwargs=dict(num_gpu_blocks_override=256),
        watchdog_ms=50.0,
    ) as srv:
        assert srv.parent_threads == 1
        assert get_process_thread_count() == 1

        # Build a mutated scheduler.py that adds a 4 ms CPU stall per step.
        orig_sched = _vllm_module_source("vllm.v1.core.sched.scheduler").read_text()
        idx = orig_sched.index("    def schedule(")
        colon = orig_sched.index(":\n", idx)
        inject_code = (
            "        import time as _ff_t\n"
            "        _t0 = _ff_t.clock_gettime_ns(_ff_t.CLOCK_THREAD_CPUTIME_ID)\n"
            "        while _ff_t.clock_gettime_ns(_ff_t.CLOCK_THREAD_CPUTIME_ID) - _t0 < 4_000_000:\n"
            "            pass\n"
        )
        patch_src = orig_sched[: colon + 2] + inject_code + orig_sched[colon + 2 :]
        pdir = tmp_path / "cand_slow"
        _write_patched_vllm_file(pdir, "vllm/v1/core/sched/scheduler.py", patch_src)

        r_base = srv.evaluate_one(CandidateSpec(candidate_id="base_0"))
        r_slow = srv.evaluate_one(CandidateSpec(candidate_id="slow_4ms", patch_dir=pdir))
        r_after = srv.evaluate_one(CandidateSpec(candidate_id="base_1"))

        assert r_base.status == "OK"
        assert r_slow.status == "OK"
        assert r_after.status == "OK"
        # Inside a long-running pytest process (elevated RSS from prior DSV4 tests),
        # parent_fork_ms stays in the few-ms range (~4 ms in a clean ForkServer daemon).
        assert r_after.parent_fork_ms < 8.0
        # Hot-reloaded mutation clearly executed and was charged live CPU time.
        assert r_slow.host_cpu_ms > r_base.host_cpu_ms + 30.0
        assert r_slow.tpot_p50 > r_base.tpot_p50 + 2.0
        # Parent remains completely unpolluted: base_1 matches base_0 exactly!
        assert r_after.tpot_p50 == pytest.approx(r_base.tpot_p50, rel=1e-2, abs=0.5)
        assert r_after.total_steps == r_base.total_steps
        assert r_after.kv_peak_blocks == r_base.kv_peak_blocks


def test_fork_server_anti_reward_hacking_watchdog_on2(tmp_path: Path, flash_flut_paths):
    reqs = [WorkloadRequest(f"r{i}", i * 0.01, 64, 8) for i in range(4)]
    orig_sched = _vllm_module_source("vllm.v1.core.sched.scheduler").read_text()
    idx = orig_sched.index("    def schedule(")
    colon = orig_sched.index(":\n", idx)
    # Synthetic O(N^2) scheduler/eviction stall exceeding 50 ms watchdog
    stall_code = (
        "        _acc = 0\n"
        "        for _i in range(4000):\n"
        "            for _j in range(4000):\n"
        "                _acc += _i ^ _j\n"
    )
    patched = orig_sched[: colon + 2] + stall_code + orig_sched[colon + 2 :]
    pdir = tmp_path / "cand_on2"
    _write_patched_vllm_file(pdir, "vllm/v1/core/sched/scheduler.py", patched)

    with FrontierFlashForkServer(
        flut_path=str(flash_flut_paths["llama2_7b"]),
        frontier_model_name="llama2_7b_dense_example",
        requests=reqs,
        vllm_config_kwargs=dict(
            max_model_len=512,
            max_num_seqs=16,
            max_num_batched_tokens=512,
            block_size=16,
            dtype="float16",
        ),
        executor_config_kwargs=dict(num_gpu_blocks_override=256),
        watchdog_ms=50.0,
    ) as srv:
        res = srv.evaluate_one(CandidateSpec(candidate_id="on2_stall", patch_dir=pdir))
        assert res.status == "WATCHDOG_TIMEOUT"
        assert "watchdog" in res.error.lower()
        # Server recovers cleanly for next candidate
        ok = srv.evaluate_one(CandidateSpec(candidate_id="clean_after_stall"))
        assert ok.status == "OK"


def test_fork_server_anti_reward_hacking_kv_aliasing(tmp_path: Path, flash_flut_paths):
    reqs = [
        WorkloadRequest("r0", 0.0, 64, 16),
        WorkloadRequest("r1", 0.0, 64, 16),
    ]
    orig_bp = _vllm_module_source("vllm.v1.core.block_pool").read_text()
    idx = orig_bp.index("    def get_new_blocks(")
    colon = orig_bp.index(":\n", idx)
    # Synthetic BlockPool aliasing bug: hand out physical block 1 repeatedly
    alias_code = (
        "        _blk = self.blocks[1]\n"
        "        return [_blk] * num_blocks\n"
    )
    patched = orig_bp[: colon + 2] + alias_code + orig_bp[colon + 2 :]
    pdir = tmp_path / "cand_alias"
    _write_patched_vllm_file(pdir, "vllm/v1/core/block_pool.py", patched)

    with FrontierFlashForkServer(
        flut_path=str(flash_flut_paths["llama2_7b"]),
        frontier_model_name="llama2_7b_dense_example",
        requests=reqs,
        vllm_config_kwargs=dict(
            max_model_len=512,
            max_num_seqs=16,
            max_num_batched_tokens=512,
            block_size=16,
            enable_prefix_caching=False,
            dtype="float16",
        ),
        executor_config_kwargs=dict(num_gpu_blocks_override=256),
        check_kv_invariants=True,
    ) as srv:
        res = srv.evaluate_one(CandidateSpec(candidate_id="kv_alias_bug", patch_dir=pdir))
        assert res.status == "KV_INVARIANT_VIOLATION", f"got {res.status}: {res.error}"
        assert "aliasing" in res.error.lower() or "alias" in res.error.lower()


def test_fork_server_anti_reward_hacking_oop_batching(flash_flut_paths):
    # Burst of large prompts so max_num_batched_tokens=262144 pushes batches outside .flut bounds
    reqs = [WorkloadRequest(f"r{i}", 0.0, 2048, 8) for i in range(8)]
    with FrontierFlashForkServer(
        flut_path=str(flash_flut_paths["llama2_7b_16k"]),
        frontier_model_name="llama2_7b_dense_example",
        requests=reqs,
        vllm_config_kwargs=dict(
            max_model_len=4096,
            max_num_seqs=32,
            max_num_batched_tokens=4096,
            block_size=16,
            dtype="float16",
        ),
        executor_config_kwargs=dict(num_gpu_blocks_override=4096),
        oop_mode="warn",
        oop_penalty_multiplier=1.5,
    ) as srv:
        r_safe = srv.evaluate_one(CandidateSpec(candidate_id="safe_4k"))
        r_hack_warn = srv.evaluate_one(
            CandidateSpec(
                candidate_id="hack_262k_warn",
                vllm_config_overrides={"max_num_batched_tokens": 262144},
            )
        )
        r_hack_pen = srv.evaluate_one(
            CandidateSpec(
                candidate_id="hack_262k_penalize",
                vllm_config_overrides={"max_num_batched_tokens": 262144},
                executor_config_overrides={"oop_mode": "penalize", "oop_penalty_multiplier": 1.5},
            )
        )
        r_hack_strict = srv.evaluate_one(
            CandidateSpec(
                candidate_id="hack_262k_strict",
                vllm_config_overrides={"max_num_batched_tokens": 262144},
                executor_config_overrides={"oop_mode": "strict"},
            )
        )

    assert r_safe.status == "OK"
    assert r_hack_warn.status == "OK"
    assert r_hack_warn.oop_fraction > 0.0
    assert r_hack_pen.status == "OK"
    assert r_hack_pen.oop_fraction > 0.0
    # Penalized upper-envelope multiplier increases latency vs unpenalized warn mode
    assert r_hack_pen.ttft_p50 > r_hack_warn.ttft_p50
    assert r_hack_strict.status == "OUT_OF_PROFILE"


def test_fork_server_crn_resolves_small_scheduling_improvement(tmp_path: Path, flash_flut_paths):
    # Tier-1 stochastic stopping hazard creates real request-length noise across seeds.
    # Candidate A has a ~0.30 ms/step scheduling inefficiency; Candidate B eliminates it
    # (~3-4% improvement in TPOT/throughput). Under CRN (same seed), B strictly wins on
    # every single seed; with unaligned seeds, Monte Carlo noise can invert the ranking!
    reqs = [WorkloadRequest(f"r{i}", i * 0.04, 128, 128, ignore_eos=False) for i in range(16)]
    orig_sched = _vllm_module_source("vllm.v1.core.sched.scheduler").read_text()

    def _patch_delay(delay_ns: int, name: str) -> Path:
        idx = orig_sched.index("    def schedule(")
        colon = orig_sched.index(":\n", idx)
        code = (
            f"        import time as _ff_t\n"
            f"        _t0 = _ff_t.clock_gettime_ns(_ff_t.CLOCK_THREAD_CPUTIME_ID)\n"
            f"        while _ff_t.clock_gettime_ns(_ff_t.CLOCK_THREAD_CPUTIME_ID) - _t0 < {delay_ns}:\n"
            f"            pass\n"
        )
        pdir = tmp_path / name
        _write_patched_vllm_file(
            pdir, "vllm/v1/core/sched/scheduler.py", orig_sched[: colon + 2] + code + orig_sched[colon + 2 :]
        )
        return pdir

    p_a = _patch_delay(300_000, "cand_a")  # ~0.30 ms extra scheduler work/step (~3-4% TPOT)
    p_b = _patch_delay(0, "cand_b")        # genuine ~3-4% improvement

    stopping = StoppingHazardConfig(mode="hazard", hazard_rate=0.015, min_tokens=16, max_tokens=200)
    with FrontierFlashForkServer(
        flut_path=str(flash_flut_paths["llama2_7b"]),
        frontier_model_name="llama2_7b_dense_example",
        requests=reqs,
        vllm_config_kwargs=dict(
            max_model_len=1024,
            max_num_seqs=16,
            max_num_batched_tokens=1024,
            block_size=16,
            dtype="float16",
        ),
        executor_config_kwargs=dict(num_gpu_blocks_override=512),
        stopping_config=stopping,
        charge_host_cpu=True,
        watchdog_ms=50.0,
    ) as srv:
        specs = []
        for seed in (11, 22, 33, 44):
            specs.append(CandidateSpec(candidate_id=f"A_s{seed}", patch_dir=p_a, crn_seed=seed))
            specs.append(CandidateSpec(candidate_id=f"B_s{seed}", patch_dir=p_b, crn_seed=seed))
        results = srv.evaluate_batch(specs, max_workers=4)

    by_id = {r.candidate_id: r for r in results}
    wins = 0
    rel_gains = []
    for seed in (11, 22, 33, 44):
        ra = by_id[f"A_s{seed}"]
        rb = by_id[f"B_s{seed}"]
        assert ra.status == "OK" and rb.status == "OK"
        # CRN keeps per-request sampled output lengths identical while allowing
        # real host-CPU latency differences to shift dynamic arrival batching.
        assert rb.token_throughput_tps > ra.token_throughput_tps
        gain = (ra.tpot_p50 - rb.tpot_p50) / ra.tpot_p50
        rel_gains.append(gain)
        if gain > 0.01:
            wins += 1
    assert wins == 4, f"Expected CRN candidate B to beat A on 4/4 seeds, gains={rel_gains}"
    mean_gain = sum(rel_gains) / len(rel_gains)
    assert 0.015 <= mean_gain <= 0.12, f"Unexpected CRN gain magnitude: {mean_gain:.4f}"
