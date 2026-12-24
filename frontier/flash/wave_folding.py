"""Opt-in gray-box symbolic wave folding (`step_fast_forward(K)`) for Frontier-Flash.

Strictly OFF (`enable_wave_folding=False`, i.e., `K=1`) by default during
internal scheduler/BlockPool RSI mutations, where an agent may introduce
per-step decay counters or intra-block eviction rules.

Intended for fixed-scheduler configuration, routing, and long-horizon RL
rollout sweeps where pure-decode stationary stretches span multiple steps
without crossing any control-flow branch:

    K_max = min(K_ext, K_kv_page, K_eos, K_graph, K_dp_sync)
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class WaveFoldConfig:
    """Configuration controlling opt-in pure-decode wave folding."""

    enabled: bool = False
    max_fold_k: int = 256
    dp_sync_interval: int = 16
    context_bucket_boundaries: Tuple[int, ...] = ()


def compute_kv_page_horizon(
    computed_tokens: int,
    group_block_sizes: Sequence[int],
    group_alloc_blocks: Sequence[int],
    max_model_len: int,
) -> int:
    """Return max decode steps K >= 1 guaranteeing zero block allocations/fills.

    Enforces strictly that for every step s in {0, ..., K-1}, both the computed
    position `c + s` and `num_tokens = c + s + 1` remain strictly below the next
    multiple of `block_size` in every KV cache group (so `BlockPool` neither
    allocates a new block nor seals/hashes a newly full prefix block mid-jump),
    and strictly below `max_model_len`.
    """
    c = int(computed_tokens)
    horizon = max_model_len - c - 2
    if horizon <= 1:
        return 1
    for i, bs in enumerate(group_block_sizes):
        bs_i = int(bs)
        if bs_i <= 2:
            return 1
        # Distance from (c + 1) to the next block boundary (exclusive).
        # Example (bs=16): c=0 -> 14 (ends at c=14, num_tokens=15 < 16);
        # c=14 -> 0 -> clamped to 1; c=15 -> -1 -> clamped to 1; c=16 -> 14.
        rem_boundary = bs_i - (c % bs_i) - 2
        if rem_boundary <= 1:
            return 1
        if rem_boundary < horizon:
            horizon = rem_boundary
        if i < len(group_alloc_blocks):
            rem_alloc = int(group_alloc_blocks[i]) * bs_i - c - 2
            if rem_alloc <= 1:
                return 1
            if rem_alloc < horizon:
                horizon = rem_alloc
    return horizon


def compute_graph_horizon(
    max_c_before: int,
    context_bucket_boundaries: Sequence[int],
    max_fold_k: int,
) -> int:
    """Return steps until `max_c_before` crosses a context-bucketed CUDA graph edge."""
    if not context_bucket_boundaries:
        return max_fold_k
    idx = bisect.bisect_right(context_bucket_boundaries, max_c_before)
    if idx >= len(context_bucket_boundaries):
        return max_fold_k
    dist = int(context_bucket_boundaries[idx]) - int(max_c_before) - 1
    if dist <= 1:
        return 1
    return min(max_fold_k, dist)


def compute_dp_sync_horizon(
    group_size: int,
    group_step_idx: int,
    dp_sync_interval: int,
    max_fold_k: int,
) -> int:
    """Return steps remaining until the next DP finish-check AllReduce boundary."""
    if group_size <= 1:
        return max_fold_k
    interval = max(1, int(dp_sync_interval))
    rem = interval - (int(group_step_idx) % interval)
    return max(1, min(max_fold_k, rem))


def _check_lane_eligible_and_bound(
    lr: Any,
    tracked: dict[str, Any],
    *,
    max_fold_k: int,
    context_bucket_boundaries: Sequence[int],
) -> Tuple[bool, int, int, int, int, int]:
    """Validate pure-decode preconditions for one active lane.

    Returns (eligible, k_bound, num_seqs, max_c, sum_c, max_model_len).
    """
    from vllm.v1.core.sched.interface import PauseState

    sched = lr.engine.scheduler
    ex = lr.executor

    if getattr(sched, "_pause_state", PauseState.UNPAUSED) != PauseState.UNPAUSED:
        return (False, 1, 0, 0, 0, 0)
    if sched.waiting:
        return (False, 1, 0, 0, 0, 0)
    skipped = getattr(sched, "skipped_waiting", None)
    if skipped:
        return (False, 1, 0, 0, 0, 0)
    if not sched.running:
        # Empty sibling lane in a multi-DP group may still fold dummy steps.
        return (True, max_fold_k, 0, 0, 0, 0)

    # Disallow features with per-step control-flow side effects outside pure decode.
    if ex.cfg.spec_decode_config.enabled:
        return (False, 1, 0, 0, 0, 0)
    if ex.cfg.semantic_hook is not None:
        return (False, 1, 0, 0, 0, 0)
    if ex.cfg.moe_routing_config.policy != "balanced":
        return (False, 1, 0, 0, 0, 0)
    if ex.kv_connector is not None and ex.kv_connector.has_completed_pending():
        return (False, 1, 0, 0, 0, 0)
    if getattr(sched, "num_waiting_for_streaming_input", 0) > 0:
        return (False, 1, 0, 0, 0, 0)
    if getattr(sched, "delay_free_blocks", False) and getattr(sched, "deferred_free_blocks", None):
        return (False, 1, 0, 0, 0, 0)

    running = sched.running
    num_seqs = len(running)
    if num_seqs > int(lr.engine.vllm_config.scheduler_config.max_num_batched_tokens):
        return (False, 1, 0, 0, 0, 0)

    max_model_len = int(lr.engine.vllm_config.model_config.max_model_len)
    kv_mgr = sched.kv_cache_manager
    checker = ex.invariant_checker
    if checker is not None and getattr(checker, "_group_block_sizes", None):
        group_bs: Tuple[int, ...] = checker._group_block_sizes
    else:
        group_bs = (int(lr.engine.vllm_config.cache_config.block_size or 16),)

    gr = ex.ghost_realizer
    k_limit = int(max_fold_k)
    max_c = 0
    sum_c = 0

    for req in running:
        rid = req.request_id
        # Require pure decode with TTFT already captured and no pending prefill/spec/stop rules.
        if req.num_in_flight_tokens != 0:
            return (False, 1, 0, 0, 0, 0)
        if req.spec_token_ids:
            return (False, 1, 0, 0, 0, 0)
        if req.pooling_params is not None or req.structured_output_request is not None:
            return (False, 1, 0, 0, 0, 0)
        if req.has_encoder_inputs:
            return (False, 1, 0, 0, 0, 0)
        if req.is_finished():
            return (False, 1, 0, 0, 0, 0)
        c = int(req.num_computed_tokens)
        p_len = int(req.num_prompt_tokens)
        n_out = len(req._output_token_ids)
        if c < p_len or n_out < 1 or req.num_tokens != c + 1:
            return (False, 1, 0, 0, 0, 0)
        tr = tracked.get(rid)
        if tr is None or tr.first_token_s is None:
            return (False, 1, 0, 0, 0, 0)
        sp = req.sampling_params
        if sp is not None and not sp.ignore_eos:
            if getattr(sp, "stop", None) or getattr(sp, "stop_token_ids", None):
                return (False, 1, 0, 0, 0, 0)

        # K_kv_page
        block_ids_by_group = kv_mgr.get_block_ids(rid)
        alloc_counts = [len(g) for g in block_ids_by_group]
        k_page = compute_kv_page_horizon(c, group_bs, alloc_counts, max_model_len)
        if k_page <= 1:
            return (False, 1, 0, 0, 0, 0)
        if k_page < k_limit:
            k_limit = k_page

        # K_eos (also respects vLLM's req.max_tokens - len(output_token_ids) - 1)
        req_rem_cap = int(req.max_tokens) - n_out - 1
        if req_rem_cap <= 1:
            return (False, 1, 0, 0, 0, 0)
        if req_rem_cap < k_limit:
            k_limit = req_rem_cap

        k_eos = gr.steps_until_possible_stop(rid, k_limit, req_max_tokens=int(req.max_tokens))
        if k_eos <= 1:
            return (False, 1, 0, 0, 0, 0)
        if k_eos < k_limit:
            k_limit = k_eos

        if c > max_c:
            max_c = c
        sum_c += c

    # K_graph
    k_graph = compute_graph_horizon(max_c, context_bucket_boundaries, k_limit)
    if k_graph <= 1:
        return (False, 1, 0, 0, 0, 0)
    if k_graph < k_limit:
        k_limit = k_graph

    return (True, k_limit, num_seqs, max_c, sum_c, max_model_len)


def compute_wave_horizon(
    supervisor: Any,
    gid: int,
    *,
    max_k: int = 256,
    next_ext_ms: float = math.inf,
    context_bucket_boundaries: Sequence[int] = (),
) -> Tuple[int, float, List[Tuple[Any, int, int, int, int, bool, int, float]]]:
    """Compute exact K_max = min(K_ext, K_kv_page, K_eos, K_graph, K_dp_sync).

    Returns `(K, total_gpu_ms, lane_plans)` where `K == 0` signals fallback to K=1.
    """
    if max_k < 2:
        return (0, 0.0, [])

    group_lids = supervisor._dp_groups[gid]
    k_limit = compute_dp_sync_horizon(
        len(group_lids),
        supervisor._group_step_idx[gid],
        supervisor.dp_sync_interval,
        max_k,
    )
    if k_limit < 2:
        return (0, 0.0, [])

    any_active = False
    lane_meta: List[Tuple[Any, int, int, int, int, bool, int]] = []
    for lid in group_lids:
        lr = supervisor._lanes[lid]
        eligible, lk, num_seqs, max_c, sum_c, _ = _check_lane_eligible_and_bound(
            lr,
            supervisor._tracked,
            max_fold_k=k_limit,
            context_bucket_boundaries=context_bucket_boundaries,
        )
        if not eligible or lk < 2:
            return (0, 0.0, [])
        if lk < k_limit:
            k_limit = lk
        if num_seqs > 0:
            any_active = True
            padded_rows, use_graph, mode_id = lr.executor.get_decode_batch_graph_params(num_seqs)
            lane_meta.append((lr, num_seqs, max_c, sum_c, padded_rows, use_graph, mode_id))
        else:
            lane_meta.append((lr, 0, 0, 0, 0, False, 0))

    if not any_active or k_limit < 2:
        return (0, 0.0, [])

    # Price step-by-step up to K_ext so timing matches K=1 bit-for-bit.
    now_ms = supervisor._now_ms
    prev_gpu_end = max(supervisor._lanes[lid].gpu_busy_until_ms for lid in group_lids)
    t_cur = max(now_ms, prev_gpu_end)
    base_step_idx = supervisor._group_step_idx[gid]

    cum_ms = 0.0
    folded_k = 0
    per_lane_oop = [0] * len(lane_meta)
    per_lane_last_gpu: List[float] = [0.0] * len(lane_meta)
    per_lane_last_comm: List[float] = [0.0] * len(lane_meta)
    per_lane_last_kv: List[float] = [0.0] * len(lane_meta)
    per_lane_last_oop: List[bool] = [False] * len(lane_meta)
    per_lane_total_lower: List[float] = [0.0] * len(lane_meta)
    per_lane_total_upper: List[float] = [0.0] * len(lane_meta)

    for s in range(k_limit):
        # Step s launches at t_cur + cum_ms. It matches K=1 iff launch time < next_ext_ms.
        if s > 0 and (t_cur + cum_ms) >= next_ext_ms:
            break
        max_step_ms = 0.0
        step_idx_s = base_step_idx + s
        for i, (lr, num_seqs, max_c, sum_c, padded_rows, use_graph, mode_id) in enumerate(lane_meta):
            ex = lr.executor
            if num_seqs > 0:
                gpu_ms, comm_ms, kv_ms, oop = ex.price_pure_decode_step_raw(
                    num_seqs=num_seqs,
                    total_tokens=num_seqs,
                    max_c_before=max_c + s,
                    sum_c_before=sum_c + s * num_seqs,
                    padded_rows=padded_rows,
                    use_graph=use_graph,
                    mode_id=mode_id,
                    step_idx=step_idx_s,
                )
            else:
                gpu_ms, comm_ms, kv_ms, oop = ex.price_dummy_step_raw()
            acc = ex.oop_accumulator
            if oop:
                per_lane_oop[i] += 1
                upper = gpu_ms * acc.penalty_multiplier
                per_lane_total_lower[i] += gpu_ms
                per_lane_total_upper[i] += upper
                adj_gpu = upper if acc.mode == "penalize" else gpu_ms
                # Check strict / max_oop_fraction immediately
                if acc.mode == "strict" or (
                    acc.max_oop_fraction is not None
                    and ((acc.out_of_profile_steps + per_lane_oop[i]) / (acc.total_steps + s + 1))
                    > acc.max_oop_fraction
                ):
                    # Defer to K=1 so exact OutOfProfileError message & step number fire.
                    return (0, 0.0, [])
            else:
                per_lane_total_lower[i] += gpu_ms
                per_lane_total_upper[i] += gpu_ms
                adj_gpu = gpu_ms

            per_lane_last_gpu[i] = adj_gpu
            per_lane_last_comm[i] = comm_ms
            per_lane_last_kv[i] = kv_ms
            per_lane_last_oop[i] = oop
            tot_s = adj_gpu + kv_ms
            if tot_s > max_step_ms:
                max_step_ms = tot_s

        cum_ms += max_step_ms
        folded_k += 1

    if folded_k < 2:
        return (0, 0.0, [])

    lane_plans = []
    for i, (lr, num_seqs, max_c, sum_c, padded_rows, use_graph, mode_id) in enumerate(lane_meta):
        lane_plans.append(
            (
                lr,
                num_seqs,
                max_c,
                per_lane_oop[i],
                per_lane_total_lower[i],
                per_lane_total_upper[i],
                per_lane_last_gpu[i],
                per_lane_last_comm[i],
                per_lane_last_kv[i],
                per_lane_last_oop[i],
            )
        )
    return (folded_k, cum_ms, lane_plans)


def step_fast_forward(
    supervisor: Any,
    gid: int,
    *,
    max_k: int = 256,
    next_ext_ms: float = math.inf,
    context_bucket_boundaries: Sequence[int] = (),
) -> int:
    """Fold K >= 2 pure-decode steps for DP group `gid` in O(1) scheduler calls.

    Returns the number of folded steps `K >= 2`, or `0` if ineligible (caller
    should fall back to a normal `K=1` step).
    """
    from frontier.flash.ghost_executor import StepTiming

    host_timer = supervisor.host_timer
    t0 = host_timer.begin_step("wave_fold")
    try:
        k, total_gpu_ms, lane_plans = compute_wave_horizon(
            supervisor,
            gid,
            max_k=max_k,
            next_ext_ms=next_ext_ms,
            context_bucket_boundaries=context_bucket_boundaries,
        )
        if k < 2:
            return 0

        tracked = supervisor._tracked
        active_folded_lane_steps = 0
        for (
            lr,
            num_seqs,
            max_c,
            oop_steps,
            total_lower_ms,
            total_upper_ms,
            last_gpu_ms,
            last_comm_ms,
            last_kv_ms,
            last_oop,
        ) in lane_plans:
            ex = lr.executor
            acc = ex.oop_accumulator
            acc.total_steps += k
            acc.total_epistemic_lower_ms += total_lower_ms
            acc.total_epistemic_upper_ms += total_upper_ms
            if oop_steps > 0:
                acc.out_of_profile_steps += oop_steps
                reason = "dummy_step" if num_seqs == 0 else f"decode_wave_ctx{max_c}"
                acc.reasons[reason] += oop_steps

            ex.step_idx += k
            if num_seqs > 0:
                ex.total_steps += k
                active_folded_lane_steps += k
                gr = ex.ghost_realizer
                req_comp = ex._req_computed
                checker = ex.invariant_checker
                chk_comp = checker._req_computed if checker is not None else None
                for req in lr.engine.scheduler.running:
                    rid = req.request_id
                    toks = gr.sample_non_eos_tokens_batch(rid, k)
                    req.num_computed_tokens += k
                    req.append_output_token_ids(toks)
                    if rid in req_comp:
                        req_comp[rid] += k
                    else:
                        req_comp[rid] = int(req.num_computed_tokens)
                    if chk_comp is not None:
                        chk_comp[rid] = int(req.num_computed_tokens)
                    tr = tracked.get(rid)
                    if tr is not None:
                        tr.output_token_ids.extend(toks)
                if checker is not None:
                    checker._steps_checked += k
            else:
                ex.total_dummy_steps += k

            ex.last_step_timing = StepTiming(
                gpu_step_ms=last_gpu_ms,
                comm_ms=last_comm_ms,
                kv_transfer_ms=last_kv_ms,
                out_of_profile=last_oop,
                num_seqs=num_seqs,
                total_tokens=num_seqs,
                is_dummy=(num_seqs == 0),
                moe_straggler_ratio=1.0,
                worker_host_ms=0.0,
            )
            lr.inflight_step = None
    finally:
        wave_cpu_ms = host_timer.end_step(t0, "wave_fold")

    now_ms = supervisor._now_ms
    group_lids = supervisor._dp_groups[gid]
    prev_gpu_end = max(supervisor._lanes[lid].gpu_busy_until_ms for lid in group_lids)
    if supervisor.async_host_overlap:
        eff_ms = max(total_gpu_ms, wave_cpu_ms)
        t_gpu_end = max(now_ms, prev_gpu_end) + eff_ms
    else:
        launch_time_ms = max(max(supervisor._lanes[lid].vtime_ms, now_ms) for lid in group_lids)
        launch_time_ms += wave_cpu_ms
        t_gpu_end = max(launch_time_ms, prev_gpu_end) + total_gpu_ms

    for lid in group_lids:
        lr = supervisor._lanes[lid]
        lr.vtime_ms = max(lr.vtime_ms, now_ms) + (0.0 if supervisor.async_host_overlap else wave_cpu_ms)
        lr.gpu_busy_until_ms = t_gpu_end

    supervisor._group_step_idx[gid] += k
    supervisor._group_busy[gid] = True
    supervisor._group_folded[gid] = True
    supervisor._total_folded_steps += active_folded_lane_steps
    supervisor._total_wave_jumps += 1
    supervisor._push_gpu_step_complete(t_gpu_end, gid)
    return k
