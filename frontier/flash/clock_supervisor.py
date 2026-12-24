"""VirtualClockSupervisor: causal-frontier DES driving unmodified vLLM EngineCore.

Eliminates APIServer/ZMQ/async spin loops and provides:
  - Min-heap tau* causal wakeup frontier (REQUEST_ARRIVAL, GPU_STEP_COMPLETE,
    NIXL_WIRE_COMPLETE, DP_BARRIER)
  - Live `CLOCK_THREAD_CPUTIME_ID` host-CPU timing around Scheduler.schedule()
    and Scheduler.update_from_output() with a hard SIGPROF watchdog (default 50 ms)
  - Multi-lane DP/EP dummy-forward wave lockstep and disaggregated P-D handoffs
  - Native Frontier trace loaders and e2e_gate CSV export
"""

from __future__ import annotations

import csv
import heapq
import math
import signal
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Generator, List, Literal, Optional, Sequence, Tuple

import numpy as np

from frontier.flash.crn import CRNStreamManager
from frontier.flash.ghost_executor import FrontierGhostExecutor


class CPUWatchdogTimeoutError(RuntimeError):
    """Raised when a single Scheduler step exceeds the live host-CPU watchdog."""


class HostCPUTimer:
    """Measures live thread CPU time via CLOCK_THREAD_CPUTIME_ID with periodic SIGPROF watchdog.

    Inside `session()`, installs SIGPROF/ITIMER_PROF ONCE for the whole run so
    per-step `begin_step()` / `end_step()` perform zero signal syscalls while
    still interrupting infinite loops within <= watchdog_ms.
    """

    def __init__(
        self,
        *,
        alpha_hw: float = 1.0,
        watchdog_ms: float = 50.0,
        charge_host_cpu: bool = True,
    ) -> None:
        self.alpha_hw = float(alpha_hw)
        self.watchdog_ms = float(watchdog_ms)
        self._watchdog_ns = int(self.watchdog_ms * 1e6) if self.watchdog_ms > 0.0 else 0
        self.charge_host_cpu = bool(charge_host_cpu)
        self.total_host_cpu_ms: float = 0.0
        self.max_step_cpu_ms: float = 0.0
        self.last_step_cpu_ms: float = 0.0
        self._has_thread_clock = hasattr(time, "CLOCK_THREAD_CPUTIME_ID")
        self._has_itimer = hasattr(signal, "ITIMER_PROF") and hasattr(signal, "SIGPROF")
        self._in_session: bool = False
        self._in_step: bool = False
        self._active_step_start_ns: int = 0
        self._active_phase: str = "step"
        self._clock_fn = (
            (lambda: time.clock_gettime_ns(time.CLOCK_THREAD_CPUTIME_ID))
            if self._has_thread_clock
            else time.perf_counter_ns
        )

    def _read_ns(self) -> int:
        return self._clock_fn()

    @contextmanager
    def session(self) -> Generator[None, None, None]:
        use_watchdog = (
            self.watchdog_ms > 0.0
            and self._has_itimer
            and threading.current_thread() is threading.main_thread()
        )
        if not use_watchdog:
            self._in_session = True
            try:
                yield
            finally:
                self._in_session = False
                self._in_step = False
            return

        wd_ms = self.watchdog_ms
        wd_ns = self._watchdog_ns
        interval = min(0.015, max(0.002, wd_ms / 2000.0))

        def _on_prof(signum: int, frame: Any) -> None:
            if self._in_step and (self._clock_fn() - self._active_step_start_ns) >= wd_ns:
                raise CPUWatchdogTimeoutError(
                    f"CPU watchdog tripped during {self._active_phase} (limit={wd_ms:.1f} ms)"
                )

        prev_handler = signal.signal(signal.SIGPROF, _on_prof)
        signal.setitimer(signal.ITIMER_PROF, interval, interval)
        self._in_session = True
        try:
            yield
        finally:
            self._in_step = False
            self._in_session = False
            signal.setitimer(signal.ITIMER_PROF, 0.0)
            signal.signal(signal.SIGPROF, prev_handler)

    def begin_step(self, phase: str = "step") -> int:
        t0 = self._clock_fn()
        self._active_phase = phase
        self._active_step_start_ns = t0
        self._in_step = True
        return t0

    def end_step(self, t0: int, phase: str = "step") -> float:
        t1 = self._clock_fn()
        self._in_step = False
        elapsed_ns = t1 - t0
        elapsed_ms = elapsed_ns * 1e-6
        self.last_step_cpu_ms = elapsed_ms
        self.total_host_cpu_ms += elapsed_ms
        if elapsed_ms > self.max_step_cpu_ms:
            self.max_step_cpu_ms = elapsed_ms
        if self._watchdog_ns > 0 and elapsed_ns > self._watchdog_ns:
            raise CPUWatchdogTimeoutError(
                f"CPU watchdog tripped after {phase}: {elapsed_ms:.2f} ms > {self.watchdog_ms:.1f} ms"
            )
        return self.alpha_hw * elapsed_ms if self.charge_host_cpu else 0.0

    @contextmanager
    def measure_step(self, phase: str = "step") -> Generator[None, None, None]:
        if self._in_session:
            t0 = self.begin_step(phase)
            try:
                yield
            finally:
                self.end_step(t0, phase)
            return

        use_watchdog = (
            self.watchdog_ms > 0.0
            and self._has_itimer
            and threading.current_thread() is threading.main_thread()
        )
        prev_handler = None
        if use_watchdog:
            wd_ms = self.watchdog_ms

            def _on_prof(signum: int, frame: Any) -> None:
                raise CPUWatchdogTimeoutError(
                    f"CPU watchdog tripped during {phase} (limit={wd_ms:.1f} ms)"
                )

            prev_handler = signal.signal(signal.SIGPROF, _on_prof)
            signal.setitimer(signal.ITIMER_PROF, wd_ms / 1000.0)

        t0 = self._clock_fn()
        try:
            yield
        finally:
            t1 = self._clock_fn()
            if use_watchdog:
                signal.setitimer(signal.ITIMER_PROF, 0.0)
                if prev_handler is not None:
                    signal.signal(signal.SIGPROF, prev_handler)
            elapsed_ms = (t1 - t0) * 1e-6
            self.last_step_cpu_ms = elapsed_ms
            self.total_host_cpu_ms += elapsed_ms
            if elapsed_ms > self.max_step_cpu_ms:
                self.max_step_cpu_ms = elapsed_ms
            if self.watchdog_ms > 0.0 and elapsed_ms > self.watchdog_ms:
                raise CPUWatchdogTimeoutError(
                    f"CPU watchdog tripped after {phase}: {elapsed_ms:.2f} ms > {self.watchdog_ms:.1f} ms"
                )

    @property
    def charged_ms(self) -> float:
        return self.alpha_hw * self.last_step_cpu_ms if self.charge_host_cpu else 0.0


# Event kinds ordered for deterministic tie-breaking at identical timestamps
_EVT_NIXL_WIRE_COMPLETE = 0
_EVT_GPU_STEP_COMPLETE = 1
_EVT_REQUEST_ARRIVAL = 2


@dataclass(frozen=True)
class WorkloadRequest:
    request_id: str
    arrival_s: float
    prompt_tokens: int
    output_tokens: int
    prompt_token_ids: Optional[List[int]] = None
    ignore_eos: bool = True
    kv_transfer_params: Optional[Dict[str, Any]] = None


@dataclass(slots=True)
class RequestMetrics:
    request_id: str
    arrival_s: float
    first_token_s: float
    completion_s: float
    ttft_ms: float
    tpot_ms: float
    request_e2e_time_ms: float
    request_num_prefill_tokens: int
    request_num_decode_tokens: int
    output_token_ids: List[int]
    num_preemptions: int
    lane_id: int


@dataclass
class SimulationResult:
    requests: Dict[str, RequestMetrics]
    total_steps: int
    total_dummy_steps: int
    sim_wallclock_s: float
    sim_vtime_s: float
    total_host_cpu_ms: float
    max_step_cpu_ms: float
    out_of_profile_step_fraction: float
    kv_peak_blocks: int
    out_of_profile_steps: int = 0
    total_folded_steps: int = 0
    total_wave_jumps: int = 0

    def to_e2e_gate_csv(self, path: str | Path, *, formal_ids: Optional[Sequence[str]] = None) -> Path:
        """Write exact Frontier e2e_metrics_gap.py NORMALIZED_COLUMNS CSV."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        ids = list(formal_ids) if formal_ids is not None else sorted(self.requests.keys())
        with out.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "request_id",
                "arrival_s",
                "completion_s",
                "ttft_ms",
                "tpot_ms",
                "request_e2e_time_ms",
                "request_num_prefill_tokens",
                "request_num_decode_tokens",
            ])
            for rid in ids:
                m = self.requests[rid]
                writer.writerow([
                    m.request_id,
                    f"{m.arrival_s:.17g}",
                    f"{m.completion_s:.17g}",
                    f"{m.ttft_ms:.17g}",
                    f"{m.tpot_ms:.17g}",
                    f"{m.request_e2e_time_ms:.17g}",
                    m.request_num_prefill_tokens,
                    m.request_num_decode_tokens,
                ])
        return out

    def summary(self) -> Dict[str, Any]:
        reqs = list(self.requests.values())
        if not reqs:
            return {"num_requests": 0, "sim_wallclock_s": self.sim_wallclock_s}
        ttfts = np.array([r.ttft_ms for r in reqs], dtype=np.float64)
        tpots = np.array(
            [r.tpot_ms for r in reqs if r.request_num_decode_tokens > 1], dtype=np.float64
        )
        e2es = np.array([r.request_e2e_time_ms for r in reqs], dtype=np.float64)
        first_arr = min(r.arrival_s for r in reqs)
        last_comp = max(r.completion_s for r in reqs)
        window_s = max(1e-9, last_comp - first_arr)
        total_toks = sum(r.request_num_prefill_tokens + r.request_num_decode_tokens for r in reqs)
        return {
            "num_requests": len(reqs),
            "total_steps": self.total_steps,
            "total_dummy_steps": self.total_dummy_steps,
            "sim_wallclock_s": self.sim_wallclock_s,
            "sim_vtime_s": self.sim_vtime_s,
            "total_host_cpu_ms": self.total_host_cpu_ms,
            "max_step_cpu_ms": self.max_step_cpu_ms,
            "out_of_profile_step_fraction": self.out_of_profile_step_fraction,
            "out_of_profile_steps": self.out_of_profile_steps,
            "kv_peak_blocks": self.kv_peak_blocks,
            "total_folded_steps": self.total_folded_steps,
            "total_wave_jumps": self.total_wave_jumps,
            "ttft_mean_ms": float(ttfts.mean()),
            "ttft_p50_ms": float(np.percentile(ttfts, 50)),
            "ttft_p99_ms": float(np.percentile(ttfts, 99)),
            "tpot_mean_ms": float(tpots.mean()) if len(tpots) else 0.0,
            "tpot_p50_ms": float(np.percentile(tpots, 50)) if len(tpots) else 0.0,
            "tpot_p99_ms": float(np.percentile(tpots, 99)) if len(tpots) else 0.0,
            "e2e_mean_ms": float(e2es.mean()),
            "e2e_p50_ms": float(np.percentile(e2es, 50)),
            "e2e_p99_ms": float(np.percentile(e2es, 99)),
            "request_throughput_rps": len(reqs) / window_s,
            "token_throughput_tps": total_toks / window_s,
            "total_preemptions": sum(r.num_preemptions for r in reqs),
            "window_s": window_s,
        }


@dataclass(slots=True)
class _LaneRuntime:
    lane_id: int
    engine: Any
    executor: FrontierGhostExecutor
    role: Literal["coloc", "prefill", "decode"]
    group_id: int
    vtime_ms: float = 0.0
    gpu_busy_until_ms: float = 0.0
    inflight_step: Optional[Tuple[Any, Any]] = None  # (sched_out, model_out)
    pending_dp_group: bool = False
    is_active: bool = False


@dataclass(slots=True)
class _TrackedRequest:
    spec: WorkloadRequest
    original_arrival_s: float
    prefill_lane_id: Optional[int] = None
    decode_lane_id: Optional[int] = None
    first_token_s: Optional[float] = None
    output_token_ids: List[int] = field(default_factory=list)
    num_preemptions: int = 0
    pd_handoff_done: bool = False


_PROMPT_POOL: List[int] = list(range(16, 16 + 131072))

def _deterministic_prompt_tokens(
    crn: CRNStreamManager, req_id: str, prompt_tokens: int, vocab_size: int = 32000,
    *, unique_per_req: bool = True,
) -> List[int]:
    """Generate deterministic prompt token IDs keyed by request_id (fast vectorized)."""
    if prompt_tokens <= 0:
        return []
    if not unique_per_req and prompt_tokens <= len(_PROMPT_POOL):
        offset = crn.fast_u64("prompt_off", req_id) % max(1, len(_PROMPT_POOL) - prompt_tokens)
        return _PROMPT_POOL[offset : offset + prompt_tokens]
    gen = crn.stream("prompt", req_id)
    hi = max(32, vocab_size - 1)
    return gen.integers(16, hi, size=prompt_tokens, dtype=np.int32).tolist()


class VirtualClockSupervisor:
    """Deterministic causal-frontier supervisor driving 1+ vLLM EngineCore lanes."""

    def __init__(
        self,
        lanes: Dict[int, Any],
        *,
        dp_groups: Optional[List[List[int]]] = None,
        pd_roles: Optional[Dict[int, Literal["coloc", "prefill", "decode"]]] = None,
        host_timer: Optional[HostCPUTimer] = None,
        crn_seed: int = 42,
        dp_sync_interval: int = 16,
        async_host_overlap: bool = False,
        enable_wave_folding: bool = False,
        max_fold_k: int = 256,
        context_bucket_boundaries: Sequence[int] = (),
    ) -> None:
        if not lanes:
            raise ValueError("VirtualClockSupervisor requires at least one EngineCore lane")
        self.host_timer = host_timer or HostCPUTimer()
        self.crn = CRNStreamManager(master_seed=crn_seed)
        self.dp_sync_interval = max(1, int(dp_sync_interval))
        self.async_host_overlap = bool(async_host_overlap)
        # Mandatory RSI safety rule: wave folding MUST default to False (K=1).
        self.enable_wave_folding = bool(enable_wave_folding)
        self.max_fold_k = max(1, int(max_fold_k))
        self.context_bucket_boundaries: Tuple[int, ...] = tuple(sorted(int(b) for b in context_bucket_boundaries))

        roles = pd_roles or {lid: "coloc" for lid in lanes}
        if dp_groups is None:
            dp_groups = [[lid] for lid in sorted(lanes.keys())]
        self._dp_groups: List[List[int]] = [list(g) for g in dp_groups]
        self._group_busy: List[bool] = [False] * len(self._dp_groups)
        self._group_step_idx: List[int] = [0] * len(self._dp_groups)
        self._group_folded: List[bool] = [False] * len(self._dp_groups)
        self._total_folded_steps: int = 0
        self._total_wave_jumps: int = 0

        lane_to_group: Dict[int, int] = {}
        for gid, grp in enumerate(self._dp_groups):
            for lid in grp:
                lane_to_group[lid] = gid

        self._lanes: Dict[int, _LaneRuntime] = {}
        self._prefill_lanes: List[int] = []
        self._decode_lanes: List[int] = []
        self._coloc_lanes: List[int] = []
        for lid in sorted(lanes.keys()):
            eng = lanes[lid]
            exec_obj = eng.model_executor
            role = roles.get(lid, "coloc")
            lr = _LaneRuntime(
                lane_id=lid,
                engine=eng,
                executor=exec_obj,
                role=role,
                group_id=lane_to_group[lid],
            )
            exec_obj.bind_nixl_schedule_callback(self._schedule_nixl_event)
            sched_conn = eng.scheduler.get_kv_connector()
            if sched_conn is not None and hasattr(sched_conn, "set_lane_id"):
                sched_conn.set_lane_id(lid)
            if exec_obj.kv_connector is not None:
                exec_obj.kv_connector.set_lane_id(lid)
            self._lanes[lid] = lr
            if role == "prefill":
                self._prefill_lanes.append(lid)
            elif role == "decode":
                self._decode_lanes.append(lid)
            else:
                self._coloc_lanes.append(lid)

        self._heap: List[Tuple[float, int, int, Any]] = []
        self._seq: int = 0
        self._now_ms: float = 0.0
        self._tracked: Dict[str, _TrackedRequest] = {}
        self._results: Dict[str, RequestMetrics] = {}
        self._rr_coloc: int = 0
        self._rr_prefill: int = 0
        self._rr_decode: int = 0
        self._active_groups: set[int] = set()
        self._dirty_groups: set[int] = set()

    def _push(self, ts_ms: float, kind: int, payload: Any) -> None:
        self._seq += 1
        heapq.heappush(self._heap, (ts_ms, kind, self._seq, payload))

    def _push_gpu_step_complete(self, ts_ms: float, gid: int) -> None:
        self._push(ts_ms, _EVT_GPU_STEP_COMPLETE, gid)

    def _next_external_event_ms(self, gid: int) -> float:
        heap = self._heap
        if not heap:
            return math.inf
        if len(self._dp_groups) == 1:
            return heap[0][0]
        group_set = set(self._dp_groups[gid])
        has_prefill = bool(self._prefill_lanes)
        best = math.inf
        for ts, kind, _, payload in heap:
            if ts >= best:
                continue
            if kind == _EVT_REQUEST_ARRIVAL:
                best = ts
            elif kind == _EVT_NIXL_WIRE_COMPLETE:
                _, src_lid, dst_lid, _ = payload
                if (src_lid in group_set) or (dst_lid in group_set):
                    best = ts
            elif kind == _EVT_GPU_STEP_COMPLETE and has_prefill:
                other_gid = payload
                if other_gid != gid and any(
                    self._lanes[l].role == "prefill" for l in self._dp_groups[other_gid]
                ):
                    best = ts
        return best

    def _schedule_nixl_event(
        self,
        t_wire_end_ms: float,
        req_id: str,
        src_lane_id: Optional[int],
        dst_lane_id: Optional[int],
        kind: str,
    ) -> None:
        self._push(
            float(t_wire_end_ms),
            _EVT_NIXL_WIRE_COMPLETE,
            (req_id, src_lane_id, dst_lane_id, kind),
        )

    def _pick_entry_lane(self) -> int:
        if self._prefill_lanes:
            lid = self._prefill_lanes[self._rr_prefill % len(self._prefill_lanes)]
            self._rr_prefill += 1
            return lid
        lid = self._coloc_lanes[self._rr_coloc % len(self._coloc_lanes)]
        self._rr_coloc += 1
        return lid

    def _pick_decode_lane(self) -> int:
        lid = self._decode_lanes[self._rr_decode % len(self._decode_lanes)]
        self._rr_decode += 1
        return lid

    def _submit_vllm_request(
        self,
        lr: _LaneRuntime,
        req_id: str,
        prompt_token_ids: List[int],
        max_tokens: int,
        arrival_s: float,
        *,
        ignore_eos: bool = True,
        kv_transfer_params: Optional[Dict[str, Any]] = None,
        target_output_len: Optional[int] = None,
    ) -> None:
        from vllm.sampling_params import SamplingParams
        from vllm.v1.request import Request

        extra_args = (
            {"kv_transfer_params": kv_transfer_params}
            if kv_transfer_params is not None
            else None
        )
        sp = SamplingParams(
            max_tokens=max(1, int(max_tokens)),
            ignore_eos=ignore_eos,
            temperature=0.0,
            extra_args=extra_args,
        )
        eng = lr.engine
        req = Request(
            request_id=req_id,
            prompt_token_ids=prompt_token_ids,
            sampling_params=sp,
            pooling_params=None,
            arrival_time=arrival_s,
            block_hasher=eng.request_block_hasher,
        )
        lr.executor.ghost_realizer.register_request(
            req_id,
            target_output_len=target_output_len if target_output_len is not None else max_tokens,
            prompt_len=len(prompt_token_ids),
            ignore_eos=ignore_eos,
        )
        eng.add_request(req)
        self._dirty_groups.add(lr.group_id)

    def _handle_arrival(self, wr: WorkloadRequest) -> None:
        lid = self._pick_entry_lane()
        lr = self._lanes[lid]
        p_ids = (
            list(wr.prompt_token_ids)
            if wr.prompt_token_ids is not None
            else _deterministic_prompt_tokens(
                self.crn, wr.request_id, wr.prompt_tokens, lr.executor._vocab_size,
                unique_per_req=bool(lr.engine.vllm_config.cache_config.enable_prefix_caching),
            )
        )
        tr = _TrackedRequest(
            spec=wr,
            original_arrival_s=wr.arrival_s,
            prefill_lane_id=lid if lr.role == "prefill" else None,
        )
        self._tracked[wr.request_id] = tr

        if lr.role == "prefill":
            # Prefill lane computes prompt + 1st token, then hands off KV to decode lane.
            self._submit_vllm_request(
                lr,
                wr.request_id,
                p_ids,
                max_tokens=1,
                arrival_s=wr.arrival_s,
                ignore_eos=True,
                kv_transfer_params=wr.kv_transfer_params,
                target_output_len=1,
            )
        else:
            self._submit_vllm_request(
                lr,
                wr.request_id,
                p_ids,
                max_tokens=wr.output_tokens,
                arrival_s=wr.arrival_s,
                ignore_eos=wr.ignore_eos,
                kv_transfer_params=wr.kv_transfer_params,
                target_output_len=wr.output_tokens,
            )

    def _handle_nixl_complete(self, payload: Tuple[str, Optional[int], Optional[int], str]) -> None:
        req_id, src_lid, dst_lid, kind = payload
        # Deposit into worker connector's step-boundary completion buffer (NOT immediate!).
        if src_lid is not None and src_lid in self._lanes:
            src_lr = self._lanes[src_lid]
            src_conn = src_lr.executor.kv_connector
            if src_conn is not None:
                src_conn.mark_transfer_complete(req_id, "send")
            self._dirty_groups.add(src_lr.group_id)
        if dst_lid is not None and dst_lid in self._lanes:
            dst_lr = self._lanes[dst_lid]
            dst_conn = dst_lr.executor.kv_connector
            if dst_conn is not None:
                dst_conn.mark_transfer_complete(req_id, "recv")
            self._dirty_groups.add(dst_lr.group_id)

    def _handle_step_complete(self, gid: int) -> None:
        self._group_busy[gid] = False
        now_ms = self._now_ms
        if self._group_folded[gid]:
            self._group_folded[gid] = False
            any_req = False
            for lid in self._dp_groups[gid]:
                lr = self._lanes[lid]
                lr.vtime_ms = max(lr.vtime_ms, now_ms)
                lr.inflight_step = None
                if lr.engine.scheduler.has_requests():
                    any_req = True
            if any_req:
                self._dirty_groups.add(gid)
            return
        now_s = now_ms * 1e-3
        host_timer = self.host_timer

        for lid in self._dp_groups[gid]:
            lr = self._lanes[lid]
            inflight = lr.inflight_step
            lr.inflight_step = None
            lr.vtime_ms = max(lr.vtime_ms, now_ms)
            if inflight is None:
                continue
            sched_out, model_out = inflight
            eng = lr.engine
            _t0 = host_timer.begin_step("update_from_output")
            eco_dict = eng.scheduler.update_from_output(sched_out, model_out)
            upd_cpu_ms = host_timer.end_step(_t0, "update_from_output")
            if not self.async_host_overlap:
                lr.vtime_ms += upd_cpu_ms
            eng.post_step(sched_out.total_num_scheduled_tokens > 0)

            # Harvest newly generated tokens & completion timestamps
            if eco_dict:
                for eco in eco_dict.values():
                    for out in eco.outputs:
                        rid = out.request_id
                        tr = self._tracked.get(rid)
                        if tr is None:
                            continue
                        if out.new_token_ids:
                            if tr.first_token_s is None:
                                tr.first_token_s = now_s
                            tr.output_token_ids.extend(out.new_token_ids)
                        if out.finished:
                            req_obj = eng.scheduler.requests.get(rid)
                            if req_obj is not None:
                                tr.num_preemptions = max(tr.num_preemptions, int(getattr(req_obj, "num_preemptions", 0)))
                            if lr.role == "prefill" and not tr.pd_handoff_done:
                                tr.pd_handoff_done = True
                                rem_out = max(0, tr.spec.output_tokens - 1)
                                if rem_out <= 0:
                                    self._finalize_request(tr, now_s, lid)
                                else:
                                    dlid = self._pick_decode_lane()
                                    dlr = self._lanes[dlid]
                                    tr.decode_lane_id = dlid
                                    p_ids = (
                                        list(tr.spec.prompt_token_ids)
                                        if tr.spec.prompt_token_ids is not None
                                        else _deterministic_prompt_tokens(
                                            self.crn,
                                            tr.spec.request_id,
                                            tr.spec.prompt_tokens,
                                            dlr.executor._vocab_size,
                                        )
                                    )
                                    kv_params = dict(out.kv_transfer_params or {})
                                    kv_params.setdefault("remote_lane_id", lid)
                                    kv_params.setdefault("remote_kv_tokens", len(p_ids))
                                    kv_params.setdefault(
                                        "remote_kv_bytes",
                                        dlr.executor._kv_pricing.compute_kv_bytes(len(p_ids)),
                                    )
                                    # If GhostKVConnector is not attached on decode lane, schedule wire directly
                                    if dlr.executor.kv_connector is None:
                                        wire_ms = dlr.executor._kv_pricing.price_nixl_ms(
                                            kv_params["remote_kv_bytes"]
                                        )
                                        self._submit_vllm_request(
                                            dlr,
                                            rid,
                                            p_ids,
                                            max_tokens=rem_out,
                                            arrival_s=now_s + wire_ms * 1e-3,
                                            ignore_eos=tr.spec.ignore_eos,
                                            target_output_len=rem_out,
                                        )
                                        # Delay arrival via heap event if non-zero wire time
                                        if wire_ms > 0.0:
                                            dlr.engine.scheduler.finish_requests(
                                                [rid],
                                                __import__("vllm.v1.request", fromlist=["RequestStatus"]).RequestStatus.FINISHED_ABORTED,
                                            )
                                            self._push(
                                                now_ms + wire_ms,
                                                _EVT_REQUEST_ARRIVAL,
                                                WorkloadRequest(
                                                    request_id=rid,
                                                    arrival_s=now_s + wire_ms * 1e-3,
                                                    prompt_tokens=len(p_ids),
                                                    output_tokens=rem_out,
                                                    prompt_token_ids=p_ids,
                                                    ignore_eos=tr.spec.ignore_eos,
                                                ),
                                            )
                                            tr.pd_handoff_done = True
                                    else:
                                        self._submit_vllm_request(
                                            dlr,
                                            rid,
                                            p_ids,
                                            max_tokens=rem_out,
                                            arrival_s=tr.original_arrival_s,
                                            ignore_eos=tr.spec.ignore_eos,
                                            kv_transfer_params=kv_params,
                                            target_output_len=rem_out,
                                        )
                            else:
                                self._finalize_request(tr, now_s, lid)

            # Only re-wake immediately if work progressed, KV completions landed,
            # or requests are actively running; otherwise suspend until NixlWireComplete.
            kv_out = getattr(model_out, "kv_connector_output", None)
            has_kv_done = kv_out is not None and not kv_out.is_empty()
            has_running = bool(getattr(eng.scheduler, "running", ()))
            if eng.scheduler.has_requests() and (
                sched_out.total_num_scheduled_tokens > 0 or has_kv_done or has_running
            ):
                self._dirty_groups.add(gid)

    def _finalize_request(self, tr: _TrackedRequest, completion_s: float, lane_id: int) -> None:
        rid = tr.spec.request_id
        if rid in self._results:
            return
        arr_s = tr.original_arrival_s
        first_s = tr.first_token_s if tr.first_token_s is not None else completion_s
        e2e_ms = max(0.0, (completion_s - arr_s) * 1000.0)
        ttft_ms = max(0.0, min(e2e_ms, (first_s - arr_s) * 1000.0))
        out_len = max(1, len(tr.output_token_ids))
        tpot_ms = (e2e_ms - ttft_ms) / (out_len - 1) if out_len > 1 else 0.0
        self._results[rid] = RequestMetrics(
            request_id=rid,
            arrival_s=arr_s,
            first_token_s=first_s,
            completion_s=completion_s,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            request_e2e_time_ms=e2e_ms,
            request_num_prefill_tokens=tr.spec.prompt_tokens,
            request_num_decode_tokens=len(tr.output_token_ids),
            output_token_ids=list(tr.output_token_ids),
            num_preemptions=tr.num_preemptions,
            lane_id=lane_id,
        )

    def _try_launch_group(self, gid: int) -> None:
        if self._group_busy[gid]:
            return
        group_lids = self._dp_groups[gid]
        any_work = False
        for lid in group_lids:
            if self._lanes[lid].engine.scheduler.has_requests():
                any_work = True
                break
        if not any_work:
            return

        if self.enable_wave_folding and self.max_fold_k >= 2:
            from frontier.flash.wave_folding import step_fast_forward

            k_folded = step_fast_forward(
                self,
                gid,
                max_k=self.max_fold_k,
                next_ext_ms=self._next_external_event_ms(gid),
                context_bucket_boundaries=self.context_bucket_boundaries,
            )
            if k_folded >= 2:
                return

        now_ms = self._now_ms
        host_timer = self.host_timer
        max_gpu_ms = 0.0
        max_host_ms = 0.0
        launch_time_ms = now_ms
        scheduled_any = False
        is_multi_dp = len(group_lids) > 1

        for lid in group_lids:
            lr = self._lanes[lid]
            lr.vtime_ms = max(lr.vtime_ms, now_ms)
            ex = lr.executor
            ex.set_virtual_time_ms(lr.vtime_ms)
            sched = lr.engine.scheduler
            if sched.has_requests():
                _t0 = host_timer.begin_step("schedule")
                sched_out = sched.schedule(False)
                sched_cpu_ms = host_timer.end_step(_t0, "schedule")
                if not self.async_host_overlap:
                    lr.vtime_ms += sched_cpu_ms
                ex.set_virtual_time_ms(lr.vtime_ms)
                if sched_out.preempted_req_ids:
                    for prid in sched_out.preempted_req_ids:
                        ptr = self._tracked.get(prid)
                        if ptr is not None:
                            ptr.num_preemptions += 1
                model_out = ex.execute_model(sched_out, non_block=False)
                lr.inflight_step = (sched_out, model_out)
                timing = ex.last_step_timing
                step_ms = (
                    (timing.gpu_step_ms + timing.kv_transfer_ms)
                    if timing is not None
                    else 0.0
                )
                if step_ms > max_gpu_ms:
                    max_gpu_ms = step_ms
                host_ms = sched_cpu_ms + (timing.worker_host_ms if timing is not None else 0.0)
                if host_ms > max_host_ms:
                    max_host_ms = host_ms
                if lr.vtime_ms > launch_time_ms:
                    launch_time_ms = lr.vtime_ms
                scheduled_any = True
            elif is_multi_dp:
                # Sibling idle DP lane executes a dummy forward to match MoE collectives
                ex.execute_dummy_batch()
                timing = ex.last_step_timing
                step_ms = timing.gpu_step_ms if timing is not None else 0.0
                if step_ms > max_gpu_ms:
                    max_gpu_ms = step_ms

        if not scheduled_any:
            return

        # Compute causal GPU completion timestamp (respecting host-device overlap)
        prev_gpu_end = max(self._lanes[lid].gpu_busy_until_ms for lid in group_lids)
        if self.async_host_overlap:
            # Overlap host prep/schedule with GPU step; host stalls > GPU still dominate virtual time
            eff_ms = max(max_gpu_ms, max_host_ms)
            t_gpu_end = max(now_ms, prev_gpu_end) + eff_ms
        else:
            t_gpu_end = max(launch_time_ms, prev_gpu_end) + max_gpu_ms
        for lid in group_lids:
            self._lanes[lid].gpu_busy_until_ms = t_gpu_end
        self._group_step_idx[gid] += 1
        self._group_busy[gid] = True
        self._push(t_gpu_end, _EVT_GPU_STEP_COMPLETE, gid)

    def run(self, requests: Sequence[WorkloadRequest]) -> SimulationResult:
        """Execute workload to completion in deterministic virtual time."""
        t_wall_start = time.perf_counter()
        self._heap.clear()
        self._results.clear()
        self._tracked.clear()
        self._dirty_groups.clear()
        self._now_ms = 0.0
        self._total_folded_steps = 0
        self._total_wave_jumps = 0
        for gid in range(len(self._dp_groups)):
            self._group_busy[gid] = False
            self._group_step_idx[gid] = 0
            self._group_folded[gid] = False
        for lr in self._lanes.values():
            lr.vtime_ms = 0.0
            lr.gpu_busy_until_ms = 0.0
            lr.inflight_step = None

        for wr in requests:
            # Handle PD handoff re-entry check cleanly
            self._push(wr.arrival_s * 1000.0, _EVT_REQUEST_ARRIVAL, wr)

        heap = self._heap
        with self.host_timer.session():
            while heap:
                tau_star = heap[0][0]
                self._now_ms = tau_star
                # Drain all co-temporal events at tau_star in deterministic seq order
                while heap and heap[0][0] <= tau_star:
                    _, kind, _, payload = heapq.heappop(heap)
                    if kind == _EVT_NIXL_WIRE_COMPLETE:
                        self._handle_nixl_complete(payload)
                    elif kind == _EVT_GPU_STEP_COMPLETE:
                        self._handle_step_complete(payload)
                    elif kind == _EVT_REQUEST_ARRIVAL:
                        wr = payload
                        if wr.request_id in self._tracked and self._tracked[wr.request_id].pd_handoff_done:
                            # Re-queued decode leg after prefill->decode wire delay
                            tr = self._tracked[wr.request_id]
                            dlid = tr.decode_lane_id if tr.decode_lane_id is not None else self._pick_decode_lane()
                            dlr = self._lanes[dlid]
                            self._submit_vllm_request(
                                dlr,
                                wr.request_id,
                                list(wr.prompt_token_ids or []),
                                max_tokens=wr.output_tokens,
                                arrival_s=wr.arrival_s,
                                ignore_eos=wr.ignore_eos,
                                target_output_len=wr.output_tokens,
                            )
                        else:
                            self._handle_arrival(wr)

                if self._dirty_groups:
                    dirty = sorted(self._dirty_groups)
                    self._dirty_groups.clear()
                    for gid in dirty:
                        self._try_launch_group(gid)

        sim_wall_s = time.perf_counter() - t_wall_start
        total_steps = sum(lr.executor.total_steps for lr in self._lanes.values())
        total_dummy = sum(lr.executor.total_dummy_steps for lr in self._lanes.values())
        total_oop_steps = sum(lr.executor.oop_accumulator.out_of_profile_steps for lr in self._lanes.values())
        total_acc_steps = sum(lr.executor.oop_accumulator.total_steps for lr in self._lanes.values())
        oop_frac = (total_oop_steps / total_acc_steps) if total_acc_steps > 0 else 0.0
        peak_blocks = max(
            (
                lr.executor.invariant_checker.peak_live_blocks
                if lr.executor.invariant_checker is not None
                else 0
            )
            for lr in self._lanes.values()
        )
        return SimulationResult(
            requests=dict(self._results),
            total_steps=total_steps,
            total_dummy_steps=total_dummy,
            sim_wallclock_s=sim_wall_s,
            sim_vtime_s=self._now_ms * 1e-3,
            total_host_cpu_ms=self.host_timer.total_host_cpu_ms,
            max_step_cpu_ms=self.host_timer.max_step_cpu_ms,
            out_of_profile_step_fraction=oop_frac,
            kv_peak_blocks=peak_blocks,
            out_of_profile_steps=total_oop_steps,
            total_folded_steps=self._total_folded_steps,
            total_wave_jumps=self._total_wave_jumps,
        )


def load_frontier_trace(
    path: str | Path,
    *,
    max_requests: Optional[int] = None,
    default_qps: float = 2.0,
    ignore_eos: bool = True,
    max_total_tokens: Optional[int] = None,
    prefix_id: str = "req",
) -> List[WorkloadRequest]:
    """Load any processed trace CSV from `~/Frontier/data/processed_traces/`."""
    trace_path = Path(path)
    out: List[WorkloadRequest] = []
    with trace_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if max_requests is not None and len(out) >= max_requests:
                break
            p_tok = int(round(float(row["num_prefill_tokens"])))
            d_tok = int(round(float(row["num_decode_tokens"])))
            if max_total_tokens is not None and (p_tok + d_tok) > max_total_tokens:
                avail = max(1, max_total_tokens - 16)
                if p_tok >= avail:
                    p_tok = avail
                    d_tok = min(d_tok, 16)
                else:
                    d_tok = max(1, max_total_tokens - p_tok)
            if "arrived_at" in row and row["arrived_at"] not in (None, ""):
                arr_s = float(row["arrived_at"])
            else:
                arr_s = i / max(1e-6, default_qps)
            rid = row.get("request_id") or f"{prefix_id}-{i:05d}"
            out.append(
                WorkloadRequest(
                    request_id=str(rid),
                    arrival_s=arr_s,
                    prompt_tokens=max(1, p_tok),
                    output_tokens=max(1, d_tok),
                    ignore_eos=ignore_eos,
                )
            )
    return out
