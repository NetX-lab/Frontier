"""RSI guard tests: KV aliasing/capacity traps, OOP accumulator, CPU watchdog."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from frontier.flash.clock_supervisor import (
    CPUWatchdogTimeoutError,
    HostCPUTimer,
    VirtualClockSupervisor,
    WorkloadRequest,
)
from frontier.flash.ghost_executor import (
    FrontierGhostExecutor,
    GhostExecutorConfig,
    build_vllm_config_for_ghost,
    ghost_executor_context,
)
from frontier.flash.invariants import (
    KVAccountingInvariantChecker,
    KVAliasingError,
    KVCapacityError,
    OutsideProfileAccumulator,
)
from frontier.flash.lut_evaluator import OutOfProfileError


def _mock_sched_output(
    *,
    new_reqs=(),
    cached_ids=(),
    resumed=None,
    new_block_ids=(),
    num_computed=(),
    num_scheduled=None,
    finished=None,
    preempted=None,
):
    return SimpleNamespace(
        scheduled_new_reqs=list(new_reqs),
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=list(cached_ids),
            resumed_req_ids=set(resumed or ()),
            new_block_ids=list(new_block_ids),
            num_computed_tokens=list(num_computed),
        ),
        num_scheduled_tokens=dict(num_scheduled or {}),
        finished_req_ids=set(finished or ()),
        preempted_req_ids=set(preempted or ()),
    )


def test_kv_aliasing_trap_without_prefix_caching():
    checker = KVAccountingInvariantChecker(
        num_gpu_blocks=16, block_size=16, enable_prefix_caching=False
    )
    so = _mock_sched_output(
        new_reqs=[
            SimpleNamespace(req_id="a", prompt_token_ids=[1] * 16, num_computed_tokens=0, block_ids=([1, 2],)),
            SimpleNamespace(req_id="b", prompt_token_ids=[2] * 16, num_computed_tokens=0, block_ids=([2, 3],)),
        ],
        num_scheduled={"a": 16, "b": 16},
    )
    with pytest.raises(KVAliasingError, match="aliasing"):
        checker.verify_step(so)


def test_kv_aliasing_trap_with_prefix_caching_mismatch_and_valid_share():
    checker = KVAccountingInvariantChecker(
        num_gpu_blocks=16, block_size=4, enable_prefix_caching=True
    )
    # Valid shared full prefix block [1, 2, 3, 4] at pos 0
    so_ok = _mock_sched_output(
        new_reqs=[
            SimpleNamespace(req_id="a", prompt_token_ids=[1, 2, 3, 4, 5, 6], num_computed_tokens=0, block_ids=([1, 2],)),
            SimpleNamespace(req_id="b", prompt_token_ids=[1, 2, 3, 4, 7, 8], num_computed_tokens=4, block_ids=([1, 3],)),
        ],
        num_scheduled={"a": 6, "b": 2},
    )
    checker.verify_step(so_ok)
    assert checker.live_block_count == 3

    # Invalid mismatched prefix block share on block_id=2
    so_bad = _mock_sched_output(
        new_reqs=[
            SimpleNamespace(req_id="c", prompt_token_ids=[9, 9, 9, 9, 9, 9], num_computed_tokens=0, block_ids=([2, 4],)),
        ],
        num_scheduled={"c": 6},
    )
    with pytest.raises(KVAliasingError, match="mismatch"):
        checker.verify_step(so_bad)


def test_kv_capacity_traps():
    checker = KVAccountingInvariantChecker(num_gpu_blocks=4, block_size=16)
    # Out-of-range block ID
    with pytest.raises(KVCapacityError, match="out-of-range"):
        checker.verify_step(
            _mock_sched_output(
                new_reqs=[SimpleNamespace(req_id="a", prompt_token_ids=[1] * 16, num_computed_tokens=0, block_ids=([4],))],
                num_scheduled={"a": 16},
            )
        )

    # Scheduled tokens exceed allocated blocks
    checker2 = KVAccountingInvariantChecker(num_gpu_blocks=16, block_size=16)
    with pytest.raises(KVCapacityError, match="exceeding allocated capacity"):
        checker2.verify_step(
            _mock_sched_output(
                new_reqs=[SimpleNamespace(req_id="a", prompt_token_ids=[1] * 32, num_computed_tokens=0, block_ids=([1],))],
                num_scheduled={"a": 32},
            )
        )


def test_outside_profile_accumulator_modes():
    w = OutsideProfileAccumulator(mode="warn", penalty_multiplier=1.5)
    assert w.record(10.0, False) == 10.0
    assert w.record(10.0, True, reason="tok_oob") == 10.0
    assert w.out_of_profile_step_fraction == pytest.approx(0.5)
    assert w.total_epistemic_upper_ms == pytest.approx(25.0)

    p = OutsideProfileAccumulator(mode="penalize", penalty_multiplier=1.5)
    assert p.record(10.0, True) == pytest.approx(15.0)

    s = OutsideProfileAccumulator(mode="strict")
    with pytest.raises(OutOfProfileError):
        s.record(10.0, True, reason="strict_trip")


def test_host_cpu_watchdog_finite_stall_and_infinite_loop():
    timer = HostCPUTimer(watchdog_ms=50.0, charge_host_cpu=True)

    # Finite ~80 ms busy stall
    with pytest.raises(CPUWatchdogTimeoutError):
        with timer.measure_step("busy_stall"):
            t0 = time.monotonic()
            while (time.monotonic() - t0) < 0.08:
                pass

    # Infinite loop interrupted promptly by SIGPROF ITIMER_PROF
    t_start = time.monotonic()
    with pytest.raises(CPUWatchdogTimeoutError):
        with timer.measure_step("infinite_loop"):
            while True:
                pass
    elapsed_s = time.monotonic() - t_start
    assert elapsed_s < 0.5, f"Watchdog took too long to abort infinite loop: {elapsed_s:.3f}s"


def test_live_thread_cpu_time_charges_virtual_clock(flash_flut_paths):
    from vllm.v1.engine.core import EngineCore

    flut = str(flash_flut_paths["llama2_7b"])
    reqs = [WorkloadRequest("r0", 0.0, 64, 4)]

    def _run_with_spin(spin_ms: float):
        vcfg = build_vllm_config_for_ghost(
            "llama2_7b_dense_example",
            max_model_len=512,
            max_num_seqs=8,
            max_num_batched_tokens=512,
            block_size=16,
            dtype="float16",
        )
        gcfg = GhostExecutorConfig(flut_path=flut, crn_seed=42, num_gpu_blocks_override=256)
        with ghost_executor_context(gcfg):
            eng = EngineCore(vcfg, FrontierGhostExecutor, log_stats=False)
        if spin_ms > 0:
            orig = eng.scheduler.schedule

            def _slow_schedule(*args, **kwargs):
                t0 = time.clock_gettime_ns(time.CLOCK_THREAD_CPUTIME_ID)
                target = int(spin_ms * 1e6)
                while time.clock_gettime_ns(time.CLOCK_THREAD_CPUTIME_ID) - t0 < target:
                    pass
                return orig(*args, **kwargs)

            eng.scheduler.schedule = _slow_schedule
        sup = VirtualClockSupervisor(
            {0: eng},
            host_timer=HostCPUTimer(watchdog_ms=50.0, charge_host_cpu=True),
        )
        res = sup.run(reqs)
        eng.shutdown()
        return res

    base = _run_with_spin(0.0)
    spun = _run_with_spin(8.0)
    # 4 steps * ~8 ms host CPU spin should add >= 25 ms to virtual time & E2E
    assert spun.requests["r0"].request_e2e_time_ms - base.requests["r0"].request_e2e_time_ms >= 25.0
    assert spun.total_host_cpu_ms > base.total_host_cpu_ms + 25.0


def test_async_host_gpu_overlap_and_stall_exposure(flash_flut_paths):
    from vllm.v1.engine.core import EngineCore

    flut = str(flash_flut_paths["llama2_7b"])
    reqs = [WorkloadRequest("r0", 0.0, 64, 8)]

    def _run(*, async_overlap: bool, spin_ms: float):
        vcfg = build_vllm_config_for_ghost(
            "llama2_7b_dense_example",
            max_model_len=512,
            max_num_seqs=8,
            max_num_batched_tokens=512,
            block_size=16,
            dtype="float16",
        )
        gcfg = GhostExecutorConfig(
            flut_path=flut,
            crn_seed=42,
            num_gpu_blocks_override=256,
            async_host_overlap=async_overlap,
        )
        with ghost_executor_context(gcfg):
            eng = EngineCore(vcfg, FrontierGhostExecutor, log_stats=False)
        if spin_ms > 0:
            orig = eng.scheduler.schedule

            def _slow_schedule(*args, **kwargs):
                t0 = time.clock_gettime_ns(time.CLOCK_THREAD_CPUTIME_ID)
                target = int(spin_ms * 1e6)
                while time.clock_gettime_ns(time.CLOCK_THREAD_CPUTIME_ID) - t0 < target:
                    pass
                return orig(*args, **kwargs)

            eng.scheduler.schedule = _slow_schedule
        sup = VirtualClockSupervisor(
            {0: eng},
            host_timer=HostCPUTimer(watchdog_ms=50.0, charge_host_cpu=True),
            async_host_overlap=async_overlap,
        )
        res = sup.run(reqs)
        eng.shutdown()
        return res

    # Fast host (~2 ms < ~4.6 ms GPU step) overlaps under async_host_overlap=True
    fast_sync = _run(async_overlap=False, spin_ms=2.0)
    fast_async = _run(async_overlap=True, spin_ms=2.0)
    assert fast_async.requests["r0"].request_e2e_time_ms < (
        fast_sync.requests["r0"].request_e2e_time_ms - 8.0
    )

    # Slow host stall (~12 ms > ~4.6 ms GPU step) is still exposed under async_host_overlap=True
    base_async = _run(async_overlap=True, spin_ms=0.0)
    slow_async = _run(async_overlap=True, spin_ms=12.0)
    assert slow_async.requests["r0"].request_e2e_time_ms - base_async.requests["r0"].request_e2e_time_ms >= 35.0
