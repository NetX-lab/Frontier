"""Incremental, simulated-time runtime metrics for Frontier Studio."""

from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path

from frontier.types import ClusterType


def runtime_timeline_enabled() -> bool:
    return os.environ.get("FRONTIER_RUNTIME_TIMELINE", "").strip().lower() in {
        "1", "true", "yes", "on"
    }


def _percentiles(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    ordered = sorted(values)

    def at(q: float) -> float:
        pos = q * (len(ordered) - 1)
        lo, hi = math.floor(pos), math.ceil(pos)
        return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo), 4)

    return at(0.50), at(0.95)


_RESTARTABLE_SCHEDULER_CLASSES = frozenset(
    {"VLLMReplicaScheduler", "SarathiReplicaScheduler"}
)


def _lane_supports_restart(lane) -> bool:
    return any(
        cls.__name__ in _RESTARTABLE_SCHEDULER_CLASSES
        for cls in type(lane).__mro__
    )


@dataclass
class _RequestProgress:
    restarts: int = 0
    prompt: int = 0
    output: int = 0
    output_base: int = 0
    request: object | None = None


@dataclass
class _Window:
    completed: int = 0
    output: int = 0
    prompt: int = 0
    waiting: int = 0
    running: int = 0
    queries: int = 0
    hits: int = 0
    ttft_by_request: dict[int, float] = field(default_factory=dict)
    tpot_ms: list[float] = field(default_factory=list)

    def include(self, other: _Window) -> None:
        self.completed += other.completed
        self.output += other.output
        self.prompt += other.prompt
        self.waiting += other.waiting
        self.running += other.running
        self.queries += other.queries
        self.hits += other.hits
        self.ttft_by_request.update(other.ttft_by_request)
        self.tpot_ms.extend(other.tpot_ms)

    def metrics(self, duration: float) -> dict:
        ttft50, ttft95 = _percentiles(list(self.ttft_by_request.values()))
        tpot50, tpot95 = _percentiles(self.tpot_ms)
        return {
            "waiting_requests": self.waiting,
            "running_requests": self.running,
            "prefix_cache_query_blocks": self.queries,
            "prefix_cache_hit_blocks": self.hits,
            "prefix_cache_hit_rate": round(self.hits / self.queries, 6) if self.queries else None,
            "completed_rps": round(self.completed / duration, 4),
            "output_tokens_per_s": round(self.output / duration, 4),
            "total_tokens_per_s": round((self.prompt + self.output) / duration, 4),
            "ttft_p50_ms": ttft50,
            "ttft_p95_ms": ttft95,
            "tpot_p50_ms": tpot50,
            "tpot_p95_ms": tpot95,
        }


class RuntimeTimelineRecorder:
    """Sample (start, end] windows after all events at the right boundary."""

    def __init__(self, *, output_dir, sys_arch, global_scheduler, window_s=None, pointer_path=None):
        self.timeline_path = Path(output_dir) / "runtime_timeline.jsonl"
        self.timeline_path.parent.mkdir(parents=True, exist_ok=True)
        if window_s is None:
            window_s = os.environ.get("FRONTIER_RUNTIME_TIMELINE_WINDOW_S", "0.5")
        self.window_s = max(0.05, float(window_s))
        if not math.isfinite(self.window_s):
            raise ValueError("Runtime timeline window must be finite")

        self._wall_start = time.monotonic()
        self._sample_count = 0
        self._window_index = 0
        self._arrivals = 0
        self._windows = defaultdict(_Window)
        self._progress: dict[int, _RequestProgress] = {}
        self._prefilled: set[int] = set()
        self._ttft_recorded: set[int] = set()
        self._completed: set[int] = set()
        self._cache_counts = {}
        self._ffn_stages = defaultdict(dict)
        self._clusters = global_scheduler._cluster_schedulers
        self._lanes = {}
        self._role_is_restartable: dict[ClusterType, bool] = {}
        for role, cluster in self._clusters.items():
            lanes = dict(cluster._replica_schedulers)
            # Other roles alias the full-stage scheduler to an existing lane.
            if role == ClusterType.DECODE_FFN:
                for rid, scheduler in cluster._full_stage_replica_schedulers.items():
                    lanes[rid, None] = scheduler
            self._lanes[role] = lanes
            self._role_is_restartable[role] = role != ClusterType.PREFILL and any(
                _lane_supports_restart(lane) for lane in lanes.values()
            )

        self._prefix_cache_enabled = any(
            getattr(lane._config, "enable_prefix_caching", False)
            for lanes in self._lanes.values() for lane in lanes.values()
        )
        self._fh = self.timeline_path.open("w", encoding="utf-8")
        self._write_line({
            "type": "meta",
            "schema_version": 1,
            "sys_arch": str(sys_arch),
            "window_s": self.window_s,
            "prefix_cache_enabled": self._prefix_cache_enabled,
            "roles": [role.name for role in self._clusters],
            "replicas": [
                {"cluster_role": role.name, "replica_id": rid}
                for role, lanes in self._lanes.items()
                for rid in sorted({rid for rid, _ in lanes})
            ],
        })
        pointer = pointer_path or os.environ.get("FRONTIER_RUNTIME_TIMELINE_POINTER_PATH")
        if pointer:
            path = Path(pointer)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(str(self.timeline_path.resolve()), encoding="utf-8")

    def _write_line(self, payload: dict) -> None:
        self._fh.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self._fh.flush()

    def on_request_arrival(self) -> None:
        self._arrivals += 1

    def _record_request_progress(
        self,
        request,
        window: _Window,
        cluster_type: ClusterType,
        *,
        allow_completion: bool = True,
    ) -> None:
        rid = request.id
        if rid in self._completed or not request.is_final_thinking_round:
            return
        # Track user-visible progress across chunks, retries and role handoff.
        # Scheduled decode rows may include rejected drafts or omit the first output.
        restarts = int(getattr(request, "num_restarts", 0) or 0)
        state = self._progress.get(rid)
        if state is None:
            state = _RequestProgress(restarts=restarts, request=request)
            self._progress[rid] = state
        else:
            state.request = request
            if restarts != state.restarts:
                # Request restarted (preemption recovery): reset attempt-local progress
                # and prefill completion tracking while preserving cumulative output.
                state.restarts = restarts
                state.output_base = state.output
                self._prefilled.discard(rid)
                self._ttft_recorded.discard(rid)
                for pending_window in self._windows.values():
                    pending_window.ttft_by_request.pop(rid, None)

        # Use num_context_tokens so measured NIXL tail tokens recomputed on DECODE
        # are credited in the DECODE window rather than prematurely at KV handoff (G2-P0-3).
        context_tokens = getattr(request, "num_context_tokens", request.num_processed_tokens)
        prompt = min(request.user_facing_num_prefill_tokens, context_tokens)
        defer_ttft = self._role_is_restartable.get(cluster_type, False)
        if request.is_prefill_complete and rid not in self._prefilled:
            self._prefilled.add(rid)
            if not defer_ttft:
                window.ttft_by_request[rid] = request.ttft * 1000
                self._ttft_recorded.add(rid)
        output = min(
            request.user_facing_num_decode_tokens,
            state.output_base + request.num_emitted_decode_tokens,
        )
        window.prompt += max(0, prompt - state.prompt)
        window.output += max(0, output - state.output)
        state.prompt = max(state.prompt, prompt)
        state.output = max(state.output, output)
        if allow_completion and request.completed:
            if request.is_prefill_complete and rid not in self._ttft_recorded:
                window.ttft_by_request[rid] = request.ttft * 1000
                self._ttft_recorded.add(rid)
            self._completed.add(rid)
            self._progress.pop(rid, None)
            self._prefilled.discard(rid)
            self._ttft_recorded.discard(rid)
            window.completed += 1
            # Match MetricsStore TPOT eligibility (metrics_store.py:3702-3709):
            # exclude 1-token final decode attempts where Request.tpot would be 0.0.
            attempt_decode_tokens = getattr(
                request, "num_decode_tokens", request.user_facing_num_decode_tokens
            )
            first_decode_at = getattr(request, "first_decode_token_completed_at", 1)
            if attempt_decode_tokens > 1 and first_decode_at > 0:
                window.tpot_ms.append(request.tpot * 1000)

    def on_batch_end(self, batch, replica_id: int, cluster_type: ClusterType) -> None:
        if cluster_type == ClusterType.DECODE_FFN:
            return
        window = self._windows[cluster_type, replica_id]
        for request in batch.requests:
            self._record_request_progress(
                request, window, cluster_type, allow_completion=True
            )

    def on_disaggregated_decode_handoff(
        self,
        requests,
        cluster_type: ClusterType,
        replica_id: int | None = None,
    ) -> None:
        if cluster_type == ClusterType.DECODE_FFN:
            return
        window = self._windows[cluster_type, replica_id]
        for request in requests:
            self._record_request_progress(
                request, window, cluster_type, allow_completion=False
            )

    def on_ffn_stage_start(self, replica_id, replica_local_id, stage_id, batch_stage) -> None:
        # Dense and EP stages have different completion paths. Both clear is_busy.
        stage = self._clusters[ClusterType.DECODE_FFN].get_replica_stage_scheduler(
            replica_id, replica_local_id, stage_id
        )
        self._ffn_stages[replica_id][stage] = (
            getattr(batch_stage, "source_request_ids", None) or batch_stage.request_ids
        )

    def _snapshot_lane(self, role: ClusterType, lane, window: _Window) -> None:
        try:
            load = lane.get_request_load()
        except NotImplementedError:
            # Block-based schedulers retain admitted requests across iterations.
            # A continuation can be queued between iterations with its KV still allocated.
            allocated = lane._allocation_map
            window.waiting += len(lane._request_queue) + sum(
                req.id not in allocated for req in getattr(lane, "_preempted_requests", ())
            )
            pending = getattr(lane, "_pending_kv_transfer_requests", ())
            window.running += sum(
                rid not in self._completed
                and rid not in pending
                and not (role == ClusterType.PREFILL and rid in self._prefilled)
                for rid in allocated
            )
        else:
            window.waiting += load.waiting
            window.running += load.running

        if not getattr(lane._config, "enable_prefix_caching", False):
            return
        manager = lane._kv_cache_manager
        if manager is None:
            return
        stats = manager.prefix_cache_stats
        previous, queries, hits = self._cache_counts.get(lane, (None, 0, 0))
        if previous is not stats:
            queries = hits = 0
        window.queries += stats.queries - queries
        window.hits += stats.hits - hits
        self._cache_counts[lane] = stats, stats.queries, stats.hits

    def _snapshot_ffn(self, cluster, lanes) -> None:
        # Requests at the M2N barrier or in an EP group can occur in several
        # queues. Attribute each source request once to its destination replica.
        queued = defaultdict(set)
        rooms = cluster._m2n_waiting_by_layer.values()
        transfers = (
            queue for room in rooms for queue in room["per_lane_queues"].values()
        )
        for group in chain(transfers, cluster._m2n_ready_groups):
            for batch, transfer in group:
                if not batch.is_idle:
                    queued[transfer.target_ffn_replica_id].update(map(str, batch.request_ids))

        for (rid, _), lane in lanes.items():
            stage_queues = (
                stage.get_queue_batches() for stage in lane._replica_stage_schedulers.values()
            )
            for batch in chain(lane._m2n_immediate_batch_queue, *stage_queues):
                for source in getattr(batch, "source_batches", None) or (batch,):
                    queued[rid].update(map(str, source.request_ids))

        for rid in {rid for rid, _ in lanes}:
            running = {
                str(request_id)
                for stage, ids in self._ffn_stages[rid].items() if stage.is_busy
                for request_id in ids
            }
            window = self._windows[ClusterType.DECODE_FFN, rid]
            window.running = len(running)
            window.waiting = len(queued[rid] - running)

    def _prune_restarted_ttft(self) -> None:
        """Drop stale pre-restart TTFT observations before flushing a window (G2-P0-2)."""
        for window in self._windows.values():
            for rid in list(window.ttft_by_request.keys()):
                state = self._progress.get(rid)
                req = state.request if state is not None else None
                if req is None:
                    continue
                cur_restarts = int(getattr(req, "num_restarts", 0) or 0)
                if cur_restarts != state.restarts or not getattr(req, "is_prefill_complete", True):
                    window.ttft_by_request.pop(rid, None)
                    self._prefilled.discard(rid)
                    self._ttft_recorded.discard(rid)

    def _emit_window(self, end: float, *, final_time: float | None = None) -> None:
        self._prune_restarted_ttft()
        start = self._window_index * self.window_s
        duration = end - start
        total = _Window()
        by_replica, by_role = [], []
        for role, cluster in self._clusters.items():
            # Unassigned requests contribute to the role, never to replica zero.
            aggregate = _Window(
                waiting=len(cluster._request_queue)
                + len(getattr(cluster, "_initial_allocation_buffer", ()))
            )
            role_unassigned = self._windows.get((role, None))
            if role_unassigned is not None:
                aggregate.include(role_unassigned)
            lanes = self._lanes[role]
            if role == ClusterType.DECODE_FFN:
                self._snapshot_ffn(cluster, lanes)
            else:
                for (rid, _), lane in lanes.items():
                    self._snapshot_lane(role, lane, self._windows[role, rid])
            for rid in sorted({rid for rid, _ in lanes}):
                window = self._windows[role, rid]
                aggregate.include(window)
                by_replica.append({
                    "cluster_role": role.name, "replica_id": rid, **window.metrics(duration)
                })
            by_role.append({"cluster_role": role.name, **aggregate.metrics(duration)})
            # FFN executes requests already counted as admitted by DECODE_ATTN.
            if role != ClusterType.DECODE_FFN:
                total.include(aggregate)

        self._write_line({
            "type": "sample",
            "index": self._sample_count,
            "sim_time_s": end if final_time is None else final_time,
            "window_start_s": start,
            "window_end_s": end,
            "window_duration_s": duration,
            "wall_time_s": round(time.monotonic() - self._wall_start, 4),
            "final": final_time is not None,
            "arrival_rate_rps": round(self._arrivals / duration, 4),
            "arrivals_count": self._arrivals,
            "prefix_cache_enabled": self._prefix_cache_enabled,
            "completed_count": total.completed,
            **total.metrics(duration),
            "by_replica": by_replica,
            "by_role": by_role,
        })
        self._sample_count += 1
        self._arrivals = 0
        self._windows.clear()

    def before_event(self, sim_time_s: float) -> None:
        # A boundary belongs to the earlier window. Flush only when the clock
        # moves past it, before the next event mutates scheduler state.
        end = (self._window_index + 1) * self.window_s
        if sim_time_s <= end + 1e-9:
            return
        self._emit_window(end)
        self._window_index += 1

        # Emit the first zero-rate point promptly. Collapse any remaining
        # event-free interval without changing the scheduler snapshot.
        last_boundary = math.ceil((sim_time_s - 1e-9) / self.window_s) - 1
        if last_boundary > self._window_index + 1:
            self._emit_window((self._window_index + 1) * self.window_s)
            self._window_index += 1
        if last_boundary > self._window_index:
            self._emit_window(last_boundary * self.window_s)
            self._window_index = last_boundary

    def finalize(self, sim_time_s: float) -> None:
        # Charge the last observations to a whole sampling interval even
        # when the run stops just after a boundary. Keep the actual stop time.
        if sim_time_s > self._window_index * self.window_s or self._arrivals or self._windows:
            end = (self._window_index + 1) * self.window_s
            self._emit_window(end, final_time=sim_time_s)
        self.close()

    def close(self) -> None:
        self._fh.close()
