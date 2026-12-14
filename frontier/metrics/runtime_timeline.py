"""Opt-in incremental simulated-time runtime timeline recorder for Frontier Studio.

Activated only when ``FRONTIER_RUNTIME_TIMELINE=1`` (set automatically by
Frontier Studio's ``SimulationRunner`` or explicitly by CLI users). When
disabled, Frontier v1.0 execution and output directories are completely
untouched.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


_TRUTHY = frozenset({"1", "true", "yes", "on"})


def runtime_timeline_enabled() -> bool:
    return os.environ.get("FRONTIER_RUNTIME_TIMELINE", "").strip().lower() in _TRUTHY


def _percentile(values: List[float], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    n = len(ordered)
    if n == 1:
        return float(ordered[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(ordered[lo])
    frac = pos - lo
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * frac)


def _round_opt(val: Optional[float], digits: int = 4) -> Optional[float]:
    if val is None or math.isnan(val) or math.isinf(val):
        return None
    return round(float(val), digits)


@dataclass
class _ReplicaWindowAcc:
    arrivals: int = 0
    completed_requests: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    ttft_ms: List[float] = field(default_factory=list)
    tpot_ms: List[float] = field(default_factory=list)


class RuntimeTimelineRecorder:
    """Streams per-window simulated-time metrics & scheduler state to JSONL."""

    def __init__(
        self,
        *,
        output_dir: str | Path,
        sys_arch: str,
        cluster_configs: Dict[Any, Any],
        window_s: Optional[float] = None,
        pointer_path: Optional[str | Path] = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.timeline_path = self.output_dir / "runtime_timeline.jsonl"
        self.sys_arch = str(sys_arch)

        raw_win = window_s
        if raw_win is None:
            try:
                raw_win = float(os.environ.get("FRONTIER_RUNTIME_TIMELINE_WINDOW_S", "0.5"))
            except ValueError:
                raw_win = 0.5
        self.window_s = max(0.05, float(raw_win))

        self._wall_start = time.monotonic()
        self._window_start_s = 0.0
        self._next_window_end_s = self.window_s
        self._last_sim_time_s = 0.0
        self._sample_count = 0
        self._closed = False

        # Global window accumulators
        self._arrivals = 0
        self._completed_requests = 0
        self._output_tokens = 0
        self._total_tokens = 0
        self._ttft_ms: List[float] = []
        self._tpot_ms: List[float] = []
        self._by_replica_acc: Dict[Tuple[str, int], _ReplicaWindowAcc] = {}

        # Deduplication sets
        self._seen_prefill_ids: set[int] = set()
        self._seen_completed_ids: set[int] = set()

        # Prefix-cache cumulative baselines keyed by (role, replica_id, local_id)
        self._prev_pc_queries: Dict[Tuple[str, int, int], int] = {}
        self._prev_pc_hits: Dict[Tuple[str, int, int], int] = {}

        # Metadata derived from cluster_configs
        self._roles: List[str] = []
        self._replicas: List[Dict[str, Any]] = []
        self._prefix_cache_enabled = False
        for cluster_type, cfg in cluster_configs.items():
            role = getattr(cluster_type, "name", str(cluster_type))
            if role not in self._roles:
                self._roles.append(role)
            num_rep = int(getattr(cfg, "num_replicas", 1) or 1)
            for rid in range(num_rep):
                self._replicas.append({"cluster_role": role, "replica_id": rid})
            sched_cfg = getattr(cfg, "replica_scheduler_config", None)
            if sched_cfg is not None and bool(
                getattr(sched_cfg, "enable_prefix_caching", False)
            ):
                self._prefix_cache_enabled = True

        self._fh = self.timeline_path.open("w", encoding="utf-8")
        self._write_line(
            {
                "type": "meta",
                "schema_version": 1,
                "sys_arch": self.sys_arch,
                "window_s": self.window_s,
                "prefix_cache_enabled": self._prefix_cache_enabled,
                "roles": self._roles,
                "replicas": self._replicas,
            }
        )

        ptr = pointer_path or os.environ.get("FRONTIER_RUNTIME_TIMELINE_POINTER_PATH")
        if ptr:
            try:
                ptr_path = Path(ptr)
                ptr_path.parent.mkdir(parents=True, exist_ok=True)
                ptr_path.write_text(str(self.timeline_path.resolve()), encoding="utf-8")
            except OSError:
                pass

    def _write_line(self, payload: Dict[str, Any]) -> None:
        if self._closed:
            return
        self._fh.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self._fh.flush()

    def _rep_acc(self, role: str, replica_id: int) -> _ReplicaWindowAcc:
        key = (role, int(replica_id))
        acc = self._by_replica_acc.get(key)
        if acc is None:
            acc = _ReplicaWindowAcc()
            self._by_replica_acc[key] = acc
        return acc

    def on_request_arrival(self, sim_time_s: float, request: Any, cluster_type: Any) -> None:
        if self._closed:
            return
        t = max(float(sim_time_s), self._last_sim_time_s)
        self._last_sim_time_s = t
        self._arrivals += 1
        role = getattr(cluster_type, "name", str(cluster_type))
        self._rep_acc(role, 0).arrivals += 1

    def on_batch_end(
        self,
        sim_time_s: float,
        batch: Any,
        replica_id: int,
        cluster_type: Any,
    ) -> None:
        if self._closed:
            return
        t = max(float(sim_time_s), self._last_sim_time_s)
        self._last_sim_time_s = t
        role = getattr(cluster_type, "name", str(cluster_type))
        rep_id = int(replica_id)

        # Avoid double-counting decode tokens across DECODE_ATTN and DECODE_FFN in PD-AF
        prefill_toks = (
            int(getattr(batch, "num_prefill_tokens", 0) or 0)
            if role in {"MONOLITHIC", "PREFILL"}
            else 0
        )
        decode_toks = (
            int(getattr(batch, "num_decode_tokens", 0) or 0)
            if role in {"MONOLITHIC", "DECODE", "DECODE_ATTN"}
            else 0
        )
        tot_toks = prefill_toks + decode_toks
        if decode_toks > 0 or tot_toks > 0:
            self._output_tokens += decode_toks
            self._total_tokens += tot_toks
            acc = self._rep_acc(role, rep_id)
            acc.output_tokens += decode_toks
            acc.total_tokens += tot_toks

        # Record TTFT as soon as prefill completes so latency appears in real time
        for req in getattr(batch, "requests", ()):
            req_id = getattr(req, "id", None)
            if req_id is None or req_id in self._seen_prefill_ids:
                continue
            if getattr(req, "is_prefill_complete", False):
                self._seen_prefill_ids.add(req_id)
                ttft_s = float(getattr(req, "ttft", 0.0) or 0.0)
                if ttft_s >= 0.0:
                    ttft_ms = ttft_s * 1000.0
                    self._ttft_ms.append(ttft_ms)
                    self._rep_acc(role, rep_id).ttft_ms.append(ttft_ms)

        # Record request completions & TPOT on the completing role/replica
        for req in getattr(batch, "completed_requests", ()):
            self.on_request_end(t, req, replica_id=rep_id, cluster_type=cluster_type)

    def on_request_end(
        self,
        sim_time_s: float,
        request: Any,
        *,
        replica_id: int = 0,
        cluster_type: Any = None,
    ) -> None:
        if self._closed:
            return
        req_id = getattr(request, "id", None)
        if req_id is not None:
            if req_id in self._seen_completed_ids:
                return
            self._seen_completed_ids.add(req_id)

        t = max(float(sim_time_s), self._last_sim_time_s)
        self._last_sim_time_s = t
        role = getattr(cluster_type, "name", str(cluster_type)) if cluster_type is not None else "MONOLITHIC"
        rep_id = int(replica_id)
        acc = self._rep_acc(role, rep_id)

        self._completed_requests += 1
        acc.completed_requests += 1

        if req_id is not None and req_id not in self._seen_prefill_ids and getattr(request, "is_prefill_complete", False):
            self._seen_prefill_ids.add(req_id)
            ttft_ms = float(getattr(request, "ttft", 0.0) or 0.0) * 1000.0
            self._ttft_ms.append(ttft_ms)
            acc.ttft_ms.append(ttft_ms)

        num_decode = int(getattr(request, "num_decode_tokens", 0) or 0)
        tpot_s = float(getattr(request, "tpot", 0.0) or 0.0)
        if num_decode > 1 and tpot_s > 0.0:
            tpot_ms = tpot_s * 1000.0
            self._tpot_ms.append(tpot_ms)
            acc.tpot_ms.append(tpot_ms)

    def _snapshot_scheduler_and_cache(
        self, global_scheduler: Any
    ) -> Tuple[int, int, int, int, List[Dict[str, Any]]]:
        """Collect current waiting/running counts & prefix-cache deltas per (role, replica_id)."""
        cluster_schedulers = getattr(global_scheduler, "_cluster_schedulers", {}) or {}
        per_rep: Dict[Tuple[str, int], Dict[str, int]] = {}

        for cluster_type, cs in cluster_schedulers.items():
            role = getattr(cluster_type, "name", str(cluster_type))
            rep_scheds = getattr(cs, "_replica_schedulers", {}) or {}
            cluster_queue_len = len(getattr(cs, "_request_queue", ()) or ())

            # Normalize global replica_id -> 0-based cluster-relative replica_id if needed
            seen_rep_ids: List[int] = []
            for key, rs in rep_scheds.items():
                if isinstance(key, tuple):
                    raw_rid, local_id = int(key[0]), int(key[1])
                else:
                    raw_rid, local_id = int(key), 0
                if raw_rid not in seen_rep_ids:
                    seen_rep_ids.append(raw_rid)

                try:
                    load = rs.get_request_load()
                    waiting = int(load.waiting)
                    running = int(load.running)
                except Exception:
                    waiting = len(getattr(rs, "_request_queue", ()) or ())
                    running = len(getattr(rs, "_running_requests", ()) or ())

                pc_q_delta = 0
                pc_h_delta = 0
                kv_mgr = getattr(rs, "_kv_cache_manager", None)
                pc_enabled = bool(
                    getattr(getattr(rs, "_config", None), "enable_prefix_caching", False)
                )
                if pc_enabled and kv_mgr is not None:
                    self._prefix_cache_enabled = True
                    stats = getattr(kv_mgr, "prefix_cache_stats", None)
                    if stats is not None:
                        pc_key = (role, raw_rid, local_id)
                        cur_q = int(getattr(stats, "queries", 0) or 0)
                        cur_h = int(getattr(stats, "hits", 0) or 0)
                        prev_q = self._prev_pc_queries.get(pc_key, 0)
                        prev_h = self._prev_pc_hits.get(pc_key, 0)
                        pc_q_delta = max(0, cur_q - prev_q)
                        pc_h_delta = max(0, min(cur_h - prev_h, pc_q_delta))
                        self._prev_pc_queries[pc_key] = cur_q
                        self._prev_pc_hits[pc_key] = cur_h

                bucket = per_rep.setdefault(
                    (role, raw_rid),
                    {"waiting": 0, "running": 0, "pc_queries": 0, "pc_hits": 0},
                )
                bucket["waiting"] += waiting
                bucket["running"] += running
                bucket["pc_queries"] += pc_q_delta
                bucket["pc_hits"] += pc_h_delta

            if cluster_queue_len > 0:
                target_rid = seen_rep_ids[0] if seen_rep_ids else 0
                bucket = per_rep.setdefault(
                    (role, target_rid),
                    {"waiting": 0, "running": 0, "pc_queries": 0, "pc_hits": 0},
                )
                bucket["waiting"] += cluster_queue_len

        total_waiting = 0
        total_running = 0
        total_pc_queries = 0
        total_pc_hits = 0
        rows: List[Dict[str, Any]] = []

        all_keys = sorted(set(per_rep.keys()) | set(self._by_replica_acc.keys()))
        for role, rid in all_keys:
            snap = per_rep.get((role, rid), {"waiting": 0, "running": 0, "pc_queries": 0, "pc_hits": 0})
            total_waiting += snap["waiting"]
            total_running += snap["running"]
            total_pc_queries += snap["pc_queries"]
            total_pc_hits += snap["pc_hits"]
            rows.append(
                {
                    "cluster_role": role,
                    "replica_id": rid,
                    "waiting_requests": snap["waiting"],
                    "running_requests": snap["running"],
                    "prefix_cache_query_blocks": snap["pc_queries"],
                    "prefix_cache_hit_blocks": snap["pc_hits"],
                }
            )

        return total_waiting, total_running, total_pc_queries, total_pc_hits, rows

    def _emit_window(
        self,
        window_end_s: float,
        global_scheduler: Any,
        *,
        final: bool = False,
    ) -> None:
        win_start = self._window_start_s
        win_end = max(float(window_end_s), win_start)
        dt = max(win_end - win_start, 1e-6)

        (
            total_waiting,
            total_running,
            total_pc_queries,
            total_pc_hits,
            rep_rows,
        ) = self._snapshot_scheduler_and_cache(global_scheduler)

        pc_hit_rate: Optional[float] = None
        if self._prefix_cache_enabled and total_pc_queries > 0:
            pc_hit_rate = round(total_pc_hits / total_pc_queries, 6)

        by_replica_out: List[Dict[str, Any]] = []
        for row in rep_rows:
            role = row["cluster_role"]
            rid = row["replica_id"]
            acc = self._by_replica_acc.get((role, rid))
            q_blk = row["prefix_cache_query_blocks"]
            h_blk = row["prefix_cache_hit_blocks"]
            rep_pc_rate = (
                round(h_blk / q_blk, 6)
                if (self._prefix_cache_enabled and q_blk > 0)
                else None
            )
            by_replica_out.append(
                {
                    "cluster_role": role,
                    "replica_id": rid,
                    "waiting_requests": row["waiting_requests"],
                    "running_requests": row["running_requests"],
                    "prefix_cache_query_blocks": q_blk,
                    "prefix_cache_hit_blocks": h_blk,
                    "prefix_cache_hit_rate": rep_pc_rate,
                    "completed_rps": round((acc.completed_requests if acc else 0) / dt, 4),
                    "output_tokens_per_s": round((acc.output_tokens if acc else 0) / dt, 4),
                    "total_tokens_per_s": round((acc.total_tokens if acc else 0) / dt, 4),
                    "ttft_p50_ms": _round_opt(_percentile(acc.ttft_ms, 0.50) if acc else None),
                    "ttft_p95_ms": _round_opt(_percentile(acc.ttft_ms, 0.95) if acc else None),
                    "tpot_p50_ms": _round_opt(_percentile(acc.tpot_ms, 0.50) if acc else None),
                    "tpot_p95_ms": _round_opt(_percentile(acc.tpot_ms, 0.95) if acc else None),
                }
            )

        sample = {
            "type": "sample",
            "index": self._sample_count,
            "sim_time_s": round(win_end, 6),
            "window_start_s": round(win_start, 6),
            "window_end_s": round(win_end, 6),
            "window_duration_s": round(dt, 6),
            "wall_time_s": round(time.monotonic() - self._wall_start, 4),
            "final": final,
            "arrival_rate_rps": round(self._arrivals / dt, 4),
            "arrivals_count": self._arrivals,
            "waiting_requests": total_waiting,
            "running_requests": total_running,
            "prefix_cache_enabled": self._prefix_cache_enabled,
            "prefix_cache_query_blocks": total_pc_queries,
            "prefix_cache_hit_blocks": total_pc_hits,
            "prefix_cache_hit_rate": pc_hit_rate,
            "ttft_p50_ms": _round_opt(_percentile(self._ttft_ms, 0.50)),
            "ttft_p95_ms": _round_opt(_percentile(self._ttft_ms, 0.95)),
            "tpot_p50_ms": _round_opt(_percentile(self._tpot_ms, 0.50)),
            "tpot_p95_ms": _round_opt(_percentile(self._tpot_ms, 0.95)),
            "completed_rps": round(self._completed_requests / dt, 4),
            "completed_count": self._completed_requests,
            "output_tokens_per_s": round(self._output_tokens / dt, 4),
            "total_tokens_per_s": round(self._total_tokens / dt, 4),
            "by_replica": by_replica_out,
        }
        self._write_line(sample)
        self._sample_count += 1

        # Reset per-window accumulators
        self._arrivals = 0
        self._completed_requests = 0
        self._output_tokens = 0
        self._total_tokens = 0
        self._ttft_ms.clear()
        self._tpot_ms.clear()
        self._by_replica_acc.clear()

        self._window_start_s = win_end
        self._next_window_end_s = win_end + self.window_s

    def maybe_sample(self, sim_time_s: float, global_scheduler: Any) -> None:
        if self._closed:
            return
        t = float(sim_time_s)
        if t < self._next_window_end_s:
            return
        self._last_sim_time_s = max(self._last_sim_time_s, t)
        self._emit_window(t, global_scheduler, final=False)

    def finalize(self, sim_time_s: float, global_scheduler: Any) -> None:
        if self._closed:
            return
        t = max(float(sim_time_s), self._last_sim_time_s)
        has_pending = (
            self._sample_count == 0
            or t > self._window_start_s + 1e-9
            or self._arrivals > 0
            or self._completed_requests > 0
            or self._total_tokens > 0
            or bool(self._ttft_ms)
            or bool(self._tpot_ms)
        )
        if has_pending:
            self._emit_window(t, global_scheduler, final=True)
        try:
            self._fh.flush()
            self._fh.close()
        finally:
            self._closed = True
