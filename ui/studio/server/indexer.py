"""Prometheus-style label-indexed scanner over Frontier outputs/ directories."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ui.studio.server.lttb import lttb_downsample

_UTIL_FILE_RE = re.compile(
    r"^replica_(?P<replica>\d+)_(?:local_(?P<local>\d+)|full_stage_world)"
    r"(?:_stage_(?P<stage>\d+))?_(?P<metric>memory_usage|busy_time_percent|mfu)\.csv$"
)
_BATCH_CSV_RE = re.compile(r"^(?P<role>[a-z0-9_]+)_batch_metrics\.csv$")
_SLUG_RE = re.compile(r"[^a-zA-Z0-9._-]+")

_TTFT_BREAKDOWN_COLS = (
    "request_first_scheduling_delay",
    "ttft_prefill_only",
)
_TPOT_BREAKDOWN_COLS = (
    "tpot_computation",
    "tpot_transfer",
)


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def _slugify(raw: str) -> str:
    cleaned = _SLUG_RE.sub("_", raw.strip()).strip("_")
    return cleaned or "run"


def _compute_total_gpus(cluster_configs: dict[str, Any], shared_dp: int) -> int:
    total = 0
    for role, cfg in cluster_configs.items():
        if not isinstance(cfg, dict):
            continue
        replicas = int(cfg.get("num_replicas") or 1)
        pp_params = cfg.get("parallel_parameters") or {}
        pp = int(pp_params.get("PP") or 1)
        attn_tp = int(pp_params.get("ATTN_TP") or 1)
        attn_dp = int(pp_params.get("ATTN_DP") or shared_dp)
        moe_tp = int(pp_params.get("MOE_TP") or 1)
        moe_ep = int(pp_params.get("MOE_EP") or 1)
        per_replica = pp * (moe_tp * moe_ep if role == "DECODE_FFN" else attn_tp * attn_dp)
        total += replicas * per_replica
    return max(total, 1) if cluster_configs else 1


def _flatten_dict(obj: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict):
                out.update(_flatten_dict(v, key))
            else:
                out[key] = v
    return out


@dataclass
class _IndexedRun:
    run_id: str
    path: Path
    relative_path: str
    mtime: float
    summary: dict[str, Any]
    system_metrics: dict[str, Any]
    config: dict[str, Any]


class RunIndexer:
    """Zero-database telemetry indexer over a Frontier outputs directory."""

    def __init__(self, outputs_dir: Path) -> None:
        self.outputs_dir = Path(outputs_dir).resolve()
        self._runs: dict[str, _IndexedRun] = {}
        self.refresh()

    def refresh(self) -> list[dict[str, Any]]:
        # Build a local map and publish it in one assignment so concurrent
        # readers never observe a cleared index mid-scan.
        new_runs: dict[str, _IndexedRun] = {}
        if self.outputs_dir.exists():
            candidate_dirs: set[Path] = set()
            for pattern in ("system_metrics.json", "request_metrics.csv", "config.json"):
                for fp in self.outputs_dir.rglob(pattern):
                    if fp.is_file():
                        candidate_dirs.add(fp.parent.resolve())

            # Resolve unique URL-safe run_ids
            ordered_dirs = sorted(candidate_dirs, key=lambda p: str(p))
            base_counts: dict[str, int] = {}
            for d in ordered_dirs:
                base = _slugify(d.name)
                base_counts[base] = base_counts.get(base, 0) + 1

            for run_dir in ordered_dirs:
                # Guard against symlink escape outside outputs_dir
                try:
                    rel = run_dir.relative_to(self.outputs_dir)
                except ValueError:
                    continue

                base = _slugify(run_dir.name)
                if base_counts[base] > 1:
                    digest = hashlib.sha1(str(rel).encode("utf-8")).hexdigest()[:6]
                    run_id = f"{base}__{digest}"
                else:
                    run_id = base

                indexed = self._load_run(run_id, run_dir, str(rel))
                if indexed is not None:
                    new_runs[run_id] = indexed

        self._runs = new_runs
        return self.list_runs()

    def _load_run(self, run_id: str, run_dir: Path, rel_path: str) -> _IndexedRun | None:
        sys_metrics: dict[str, Any] = {}
        sys_path = run_dir / "system_metrics.json"
        if sys_path.is_file():
            try:
                sys_metrics = json.loads(sys_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                sys_metrics = {}

        config: dict[str, Any] = {}
        cfg_path = run_dir / "config.json"
        if cfg_path.is_file():
            try:
                config = json.loads(cfg_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                config = {}

        if not sys_metrics and not config and not (run_dir / "request_metrics.csv").is_file():
            return None

        arch_info = sys_metrics.get("system_architecture_info") or {}
        cluster_cfgs = arch_info.get("cluster_configurations") or {}
        sys_arch = (
            arch_info.get("system_architecture")
            or (sys_metrics.get("simulation_metadata") or {}).get("system_architecture")
            or config.get("sys_arch")
            or "unknown"
        )
        cluster_roles = sorted(cluster_cfgs.keys()) if cluster_cfgs else ["MONOLITHIC"]

        model_name = "unknown"
        device_type = "unknown"
        for cfg in cluster_cfgs.values():
            if isinstance(cfg, dict):
                if cfg.get("model_name"):
                    model_name = str(cfg["model_name"])
                if cfg.get("device_type"):
                    device_type = str(cfg["device_type"])
                break
        if model_name == "unknown":
            model_name = str(
                (config.get("cluster_config") or {})
                .get("replica_config", {})
                .get("model_name", "unknown")
            )

        ttft = sys_metrics.get("ttft_statistics") or {}
        tpot = sys_metrics.get("tpot_statistics") or {}
        e2e = sys_metrics.get("request_e2e_time_statistics") or {}
        tput = sys_metrics.get("throughput_metrics") or {}
        meta = sys_metrics.get("simulation_metadata") or {}
        # The metrics writer may omit ATTN_DP from the per-role parameters.
        replica = (config.get("cluster_config") or {}).get("replica_config") or {}
        total_gpus = _compute_total_gpus(cluster_cfgs, int(replica.get("attn_dp") or 1))
        tok_s = _safe_float(tput.get("tokens_per_second"))
        req_s = _safe_float(tput.get("requests_per_second"))
        mtime = max(
            (p.stat().st_mtime for p in run_dir.iterdir() if p.is_file()),
            default=run_dir.stat().st_mtime,
        )

        available_series = self._discover_series_names(run_dir)
        # Saved configs contain the concrete predictor name, independent of Studio presets.
        predictor = (config.get("cluster_config") or {}).get("execution_time_predictor_config") or {}
        summary = {
            "run_id": run_id,
            "relative_path": rel_path,
            "mtime": mtime,
            "sys_arch": sys_arch,
            "simulation_mode": str(config.get("simulation_mode") or "online"),
            "compute_predictor": "dummy" if predictor.get("enable_dummy_mode") else predictor.get("name"),
            "model": model_name,
            "device": device_type,
            "cluster_roles": cluster_roles,
            "total_gpus": total_gpus,
            "total_requests": int(meta.get("total_requests") or 0),
            "completed_requests": int(meta.get("completed_requests") or 0),
            "ttft_p50_ms": _safe_float(ttft.get("p50")),
            "ttft_p95_ms": _safe_float(ttft.get("p95")),
            "ttft_p99_ms": _safe_float(ttft.get("p99")),
            "tpot_p50_ms": _safe_float(tpot.get("p50")),
            "tpot_p95_ms": _safe_float(tpot.get("p95")),
            "tpot_p99_ms": _safe_float(tpot.get("p99")),
            "e2e_p50_ms": _safe_float(e2e.get("p50")),
            "requests_per_second": req_s,
            "tokens_per_second": tok_s,
            "tokens_per_second_per_gpu": (tok_s / total_gpus) if tok_s is not None else None,
            "memory_utilization_percent": sys_metrics.get("memory_utilization_percent") or {},
            "has_request_metrics": (run_dir / "request_metrics.csv").is_file(),
            "has_chrome_trace": (run_dir / "chrome_trace.json").is_file(),
            "has_runtime_timeline": (run_dir / "runtime_timeline.jsonl").is_file(),
            "available_series": available_series,
        }
        return _IndexedRun(
            run_id=run_id,
            path=run_dir,
            relative_path=rel_path,
            mtime=mtime,
            summary=summary,
            system_metrics=sys_metrics,
            config=config,
        )

    def _discover_series_names(self, run_dir: Path) -> list[str]:
        metrics: set[str] = set()
        if (run_dir / "frontier_stage_batch_ledger.jsonl").is_file():
            metrics.update(
                {
                    "batch_tokens",
                    "batch_prefill_tokens",
                    "batch_decode_tokens",
                    "batch_size",
                    "stage_execution_time_ms",
                    "stage_model_time_ms",
                }
            )
        for fp in run_dir.glob("*_batch_metrics.csv"):
            if _BATCH_CSV_RE.match(fp.name):
                metrics.update({"batch_tokens", "stage_execution_time_ms"})
        plots_dir = run_dir / "plots"
        if plots_dir.is_dir():
            for fp in plots_dir.rglob("*.csv"):
                m = _UTIL_FILE_RE.match(fp.name)
                if m:
                    name = m.group("metric")
                    if name == "memory_usage":
                        metrics.add("memory_usage_percent")
                    else:
                        metrics.add(name)
        if (run_dir / "request_metrics.csv").is_file():
            metrics.update({"request_ttft_ms", "request_tpot_ms"})
        return sorted(metrics)

    def _get(self, run_id: str) -> _IndexedRun:
        if run_id not in self._runs:
            raise KeyError(f"Unknown run_id: {run_id}")
        return self._runs[run_id]

    def list_runs(
        self,
        *,
        sys_arch: str | None = None,
        model: str | None = None,
        cluster_role: str | None = None,
        search: str | None = None,
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        q = (search or "").strip().lower()
        for entry in sorted(self._runs.values(), key=lambda r: r.mtime, reverse=True):
            s = entry.summary
            if sys_arch and sys_arch != "ALL" and s["sys_arch"] != sys_arch:
                continue
            if model and model != "ALL" and s["model"] != model:
                continue
            if cluster_role and cluster_role != "ALL" and cluster_role not in s["cluster_roles"]:
                continue
            if q and q not in s["run_id"].lower() and q not in s["model"].lower() and q not in s["relative_path"].lower():
                continue
            results.append(s)
        return results

    def get_run_summary(self, run_id: str) -> dict[str, Any]:
        run = self._get(run_id)
        return {
            **run.summary,
            "system_metrics": run.system_metrics,
            "config": run.config,
        }

    def get_cdf(self, run_id: str, metrics: list[str] | None = None) -> dict[str, Any]:
        run = self._get(run_id)
        csv_path = run.path / "request_metrics.csv"
        if not csv_path.is_file():
            return {"run_id": run_id, "cdfs": {}, "stats": {}, "breakdown": {}, "available_columns": []}

        try:
            df = pd.read_csv(csv_path)
        except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError, ValueError):
            return {"run_id": run_id, "cdfs": {}, "stats": {}, "breakdown": {}, "available_columns": []}
        numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        target_metrics = metrics or ["ttft", "client_ttft", "tpot", "request_e2e_time"]

        cdfs: dict[str, list[list[float]]] = {}
        stats: dict[str, dict[str, float | None]] = {}
        quantiles = np.linspace(0.0, 1.0, 101)

        for col in target_metrics:
            if col not in df.columns:
                continue
            vals = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
            if vals.size == 0:
                continue
            qs = np.quantile(vals, quantiles)
            cdfs[col] = [[round(float(x), 4), round(float(p * 100.0), 2)] for x, p in zip(qs, quantiles)]
            stats[col] = {
                "count": int(vals.size),
                "mean": float(vals.mean()),
                "min": float(vals.min()),
                "p50": float(np.quantile(vals, 0.50)),
                "p90": float(np.quantile(vals, 0.90)),
                "p95": float(np.quantile(vals, 0.95)),
                "p99": float(np.quantile(vals, 0.99)),
                "max": float(vals.max()),
            }

        def mean_of(cols: tuple[str, ...]) -> dict[str, float]:
            res: dict[str, float] = {}
            for c in cols:
                if c in df.columns:
                    vals = pd.to_numeric(df[c], errors="coerce").dropna()
                    if len(vals) > 0:
                        res[c] = round(float(vals.mean()), 4)
            return res

        # Frontier defines `ttft` as arrival -> prefill completion:
        #   ttft == request_first_scheduling_delay + ttft_prefill_only (+ any residual).
        # KV cache transfer occurs AFTER prefill completion and belongs to `client_ttft`
        # (arrival -> first emitted decode token), never stacked into `ttft`.
        ttft_breakdown: dict[str, float] = {}
        if "ttft" in df.columns:
            ttft_s = pd.to_numeric(df["ttft"], errors="coerce")
            valid_ttft = ttft_s.notna()
            if valid_ttft.any():
                total_ttft = ttft_s[valid_ttft].clip(lower=0.0)
                if "request_first_scheduling_delay" in df.columns:
                    sched_raw = pd.to_numeric(
                        df.loc[valid_ttft, "request_first_scheduling_delay"],
                        errors="coerce",
                    ).fillna(0.0).clip(lower=0.0)
                else:
                    sched_raw = pd.Series(0.0, index=total_ttft.index)
                if "ttft_prefill_only" in df.columns:
                    prefill_raw = pd.to_numeric(
                        df.loc[valid_ttft, "ttft_prefill_only"],
                        errors="coerce",
                    ).fillna(0.0).clip(lower=0.0)
                else:
                    prefill_raw = pd.Series(0.0, index=total_ttft.index)

                sched_part = np.minimum(sched_raw, total_ttft)
                prefill_part = np.minimum(prefill_raw, (total_ttft - sched_part).clip(lower=0.0))
                other_part = (total_ttft - sched_part - prefill_part).clip(lower=0.0)

                ttft_breakdown = {
                    "request_first_scheduling_delay": round(float(sched_part.mean()), 4),
                    "ttft_prefill_only": round(float(prefill_part.mean()), 4),
                }
                other_mean = round(float(other_part.mean()), 4)
                if other_mean > 0.0:
                    ttft_breakdown["ttft_other"] = other_mean
        else:
            ttft_breakdown = mean_of(_TTFT_BREAKDOWN_COLS)

        # Separate non-overlapping breakdown for `client_ttft` (PD arrival -> 1st decode token)
        client_ttft_breakdown: dict[str, float] = {}
        if "client_ttft" in df.columns:
            client_s = pd.to_numeric(df["client_ttft"], errors="coerce")
            valid_client = client_s.notna()
            if valid_client.any():
                total_client = client_s[valid_client].clip(lower=0.0)
                if "ttft" in df.columns:
                    ttft_raw = pd.to_numeric(
                        df.loc[valid_client, "ttft"], errors="coerce"
                    ).fillna(0.0).clip(lower=0.0)
                else:
                    ttft_raw = pd.Series(0.0, index=total_client.index)
                if "ttft_kv_transfer" in df.columns:
                    kv_raw = pd.to_numeric(
                        df.loc[valid_client, "ttft_kv_transfer"], errors="coerce"
                    ).fillna(0.0).clip(lower=0.0)
                else:
                    kv_raw = pd.Series(0.0, index=total_client.index)

                ttft_part = np.minimum(ttft_raw, total_client)
                kv_part = np.minimum(kv_raw, (total_client - ttft_part).clip(lower=0.0))
                decode_handoff = (total_client - ttft_part - kv_part).clip(lower=0.0)

                client_ttft_breakdown = {
                    "ttft": round(float(ttft_part.mean()), 4),
                    "ttft_kv_transfer": round(float(kv_part.mean()), 4),
                    "client_ttft_decode_handoff": round(float(decode_handoff.mean()), 4),
                }

        return {
            "run_id": run_id,
            "cdfs": cdfs,
            "stats": stats,
            "breakdown": {
                "ttft": ttft_breakdown,
                "client_ttft": client_ttft_breakdown,
                "tpot": mean_of(_TPOT_BREAKDOWN_COLS),
            },
            "available_columns": numeric_cols,
        }

    def get_requests(
        self,
        run_id: str,
        *,
        page: int = 1,
        page_size: int = 50,
        sort_by: str = "Request Id",
        order: str = "asc",
    ) -> dict[str, Any]:
        run = self._get(run_id)
        csv_path = run.path / "request_metrics.csv"
        if not csv_path.is_file():
            return {"run_id": run_id, "total": 0, "page": page, "page_size": page_size, "columns": [], "rows": []}

        try:
            df = pd.read_csv(csv_path)
        except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError, ValueError):
            return {"run_id": run_id, "total": 0, "page": page, "page_size": page_size, "columns": [], "rows": []}
        if sort_by in df.columns:
            df = df.sort_values(by=sort_by, ascending=(order.lower() != "desc"), kind="mergesort")

        total = len(df)
        safe_page = max(page, 1)
        safe_size = max(1, min(page_size, 500))
        start = (safe_page - 1) * safe_size
        chunk = df.iloc[start : start + safe_size].replace([np.nan, np.inf, -np.inf], None)
        return {
            "run_id": run_id,
            "total": total,
            "page": safe_page,
            "page_size": safe_size,
            "columns": list(df.columns),
            "rows": chunk.to_dict(orient="records"),
        }

    def query_series(
        self,
        *,
        run_ids: list[str],
        metric: str,
        cluster_role: str | None = None,
        replica_id: str | None = None,
        stage_id: str | None = None,
        max_points: int = 500,
    ) -> dict[str, Any]:
        clamped_max = max(50, min(max_points, 5000))
        all_series: list[dict[str, Any]] = []

        for run_id in run_ids:
            if run_id not in self._runs:
                continue
            run = self._runs[run_id]
            raw_series = self._extract_series_for_run(run, metric)
            for labels, pts, x_label, y_unit in raw_series:
                if cluster_role and cluster_role != "ALL" and labels.get("cluster_role") != cluster_role:
                    continue
                if replica_id and replica_id != "ALL" and str(labels.get("replica_id")) != str(replica_id):
                    continue
                if stage_id and stage_id != "ALL" and str(labels.get("stage_id")) != str(stage_id):
                    continue
                pts_sorted = sorted(pts, key=lambda pair: pair[0])
                sampled = lttb_downsample(pts_sorted, clamped_max)
                all_series.append(
                    {
                        "metric": metric,
                        "labels": labels,
                        "x_label": x_label,
                        "y_unit": y_unit,
                        "raw_points": len(pts_sorted),
                        "points": [[round(x, 4), round(y, 4)] for x, y in sampled],
                    }
                )

        return {"metric": metric, "max_points": clamped_max, "series": all_series}

    def _extract_series_for_run(
        self, run: _IndexedRun, metric: str
    ) -> list[tuple[dict[str, str], list[tuple[float, float]], str, str]]:
        # 1. Utilization CSVs in plots/<cluster>/
        if metric in {"memory_usage_percent", "busy_time_percent", "mfu"}:
            csv_metric = "memory_usage" if metric == "memory_usage_percent" else metric
            plots_dir = run.path / "plots"
            out: list[tuple[dict[str, str], list[tuple[float, float]], str, str]] = []
            if plots_dir.is_dir():
                for fp in sorted(plots_dir.rglob("*.csv")):
                    m = _UTIL_FILE_RE.match(fp.name)
                    if not m or m.group("metric") != csv_metric:
                        continue
                    role = fp.parent.name.upper()
                    try:
                        df = pd.read_csv(fp)
                    except Exception:
                        continue
                    if df.shape[1] < 2:
                        continue
                    xs = pd.to_numeric(df.iloc[:, 0], errors="coerce")
                    ys = pd.to_numeric(df.iloc[:, 1], errors="coerce")
                    valid = ~(xs.isna() | ys.isna())
                    pts = list(zip(xs[valid].tolist(), ys[valid].tolist()))
                    lane = f"local_{m.group('local')}" if m.group("local") is not None else "full_stage_world"
                    labels = {
                        "run_id": run.run_id,
                        "model": run.summary["model"],
                        "sys_arch": run.summary["sys_arch"],
                        "cluster_role": role,
                        "replica_id": m.group("replica") or "0",
                        "stage_id": m.group("stage") or "0",
                        "lane": lane,
                    }
                    unit = "%" if metric != "mfu" else "MFU"
                    out.append((labels, pts, "sim_time_s", unit))
            return out

        # 2. Request-level index series
        if metric in {"request_ttft_ms", "request_tpot_ms"}:
            col = "ttft" if metric == "request_ttft_ms" else "tpot"
            csv_path = run.path / "request_metrics.csv"
            if not csv_path.is_file():
                return []
            try:
                df = pd.read_csv(csv_path)
            except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError, ValueError):
                return []
            if col not in df.columns:
                return []
            ys = pd.to_numeric(df[col], errors="coerce").dropna()
            pts = [(float(i), float(v)) for i, v in enumerate(ys.tolist())]
            labels = {
                "run_id": run.run_id,
                "model": run.summary["model"],
                "sys_arch": run.summary["sys_arch"],
                "cluster_role": run.summary["cluster_roles"][0] if run.summary["cluster_roles"] else "MONOLITHIC",
                "replica_id": "0",
                "stage_id": "0",
            }
            return [(labels, pts, "request_index", "ms")]

        # 3. Stage batch ledger (preferred default time series)
        ledger_path = run.path / "frontier_stage_batch_ledger.jsonl"
        if ledger_path.is_file():
            grouped: dict[tuple[str, str, str, str, str], list[tuple[float, float]]] = {}
            with ledger_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    role = str(rec.get("cluster_type") or "MONOLITHIC")
                    rep = str(rec.get("replica_id", 0))
                    stg = str(rec.get("stage_id", 0))
                    lane = str(rec.get("replica_local_id", 0))
                    scope = str(rec.get("execution_scope") or "")
                    ts = _safe_float(rec.get("stage_start_ts"))
                    if ts is None:
                        continue

                    val: float | None = None
                    if metric == "batch_tokens":
                        val = float(sum(rec.get("request_num_tokens") or []))
                    elif metric == "batch_prefill_tokens":
                        val = float(sum(rec.get("request_num_prefill_tokens") or []))
                    elif metric == "batch_decode_tokens":
                        tot = sum(rec.get("request_num_tokens") or [])
                        pre = sum(rec.get("request_num_prefill_tokens") or [])
                        val = float(max(tot - pre, 0))
                    elif metric == "batch_size":
                        val = float(len(rec.get("request_ids") or []))
                    elif metric == "stage_execution_time_ms":
                        val = _safe_float((rec.get("execution_time") or {}).get("total_time_ms"))
                    elif metric == "stage_model_time_ms":
                        val = _safe_float((rec.get("execution_time") or {}).get("model_time_ms"))

                    if val is not None:
                        grouped.setdefault((role, rep, stg, lane, scope), []).append((ts, val))

            if grouped:
                unit = "ms" if metric.endswith("_ms") else ("reqs" if metric == "batch_size" else "tokens")
                distinct_lanes = {(r, rep, stg): set() for r, rep, stg, _, _ in grouped}
                distinct_scopes = {(r, rep, stg): set() for r, rep, stg, _, _ in grouped}
                for r, rep, stg, lane, scope in grouped:
                    distinct_lanes[(r, rep, stg)].add(lane)
                    if scope:
                        distinct_scopes[(r, rep, stg)].add(scope)
                result_series: list[tuple[dict[str, str], list[tuple[float, float]], str, str]] = []
                for (role, rep, stg, lane, scope), pts in sorted(grouped.items()):
                    labels_dict: dict[str, str] = {
                        "run_id": run.run_id,
                        "model": run.summary["model"],
                        "sys_arch": run.summary["sys_arch"],
                        "cluster_role": role,
                        "replica_id": rep,
                        "stage_id": stg,
                    }
                    if len(distinct_lanes[(role, rep, stg)]) > 1:
                        labels_dict["lane"] = f"local_{lane}"
                    if len(distinct_scopes[(role, rep, stg)]) > 1 and scope:
                        labels_dict["scope"] = scope
                    result_series.append((labels_dict, pts, "sim_time_s", unit))
                return result_series

        # 4. Fallback to <cluster>_batch_metrics.csv
        out_batch: list[tuple[dict[str, str], list[tuple[float, float]], str, str]] = []
        col_map = {
            "batch_tokens": ("batch_num_tokens", "tokens"),
            "stage_execution_time_ms": ("batch_execution_time", "ms"),
        }
        if metric in col_map:
            col_name, unit = col_map[metric]
            for fp in sorted(run.path.glob("*_batch_metrics.csv")):
                m = _BATCH_CSV_RE.match(fp.name)
                if not m:
                    continue
                role = m.group("role").upper()
                try:
                    df = pd.read_csv(fp)
                except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError, ValueError):
                    continue
                if col_name not in df.columns:
                    continue
                ys = pd.to_numeric(df[col_name], errors="coerce").dropna()
                # batch_execution_time is recorded in seconds (TIME_STR = "Time (sec)");
                # stage_execution_time_ms is milliseconds.
                if col_name == "batch_execution_time":
                    ys = ys * 1000.0
                pts = [(float(i), float(v)) for i, v in enumerate(ys.tolist())]
                out_batch.append(
                    (
                        {
                            "run_id": run.run_id,
                            "model": run.summary["model"],
                            "sys_arch": run.summary["sys_arch"],
                            "cluster_role": role,
                            "replica_id": "0",
                            "stage_id": "0",
                        },
                        pts,
                        "batch_id",
                        unit,
                    )
                )
        return out_batch

    def get_pareto(
        self,
        *,
        run_ids: list[str] | None = None,
        x_metric: str = "tokens_per_second_per_gpu",
        y_metric: str = "ttft_p50",
        gpu_hour_cost: float = 4.0,
    ) -> dict[str, Any]:
        candidates = (
            [self._runs[rid] for rid in run_ids if rid in self._runs]
            if run_ids
            else list(self._runs.values())
        )
        y_field_map = {
            "ttft_p50": "ttft_p50_ms",
            "ttft_p95": "ttft_p95_ms",
            "ttft_p99": "ttft_p99_ms",
            "tpot_p50": "tpot_p50_ms",
            "tpot_p95": "tpot_p95_ms",
            "tpot_p99": "tpot_p99_ms",
            "e2e_p50": "e2e_p50_ms",
        }
        y_key = y_field_map.get(y_metric, "ttft_p50_ms")

        points: list[dict[str, Any]] = []
        for r in candidates:
            s = r.summary
            y_val = s.get(y_key)
            tok_per_gpu = s.get("tokens_per_second_per_gpu")
            tok_s = s.get("tokens_per_second")
            if y_val is None or tok_s is None or tok_s <= 0:
                continue

            if x_metric == "cost_per_million_tokens":
                # USD per 1M tokens = (total_gpus * gpu_hour_cost / 3600) / tok_s * 1e6
                x_val = (s["total_gpus"] * gpu_hour_cost / 3600.0) / tok_s * 1_000_000.0
                higher_x_better = False
            elif x_metric == "tokens_per_second":
                x_val = tok_s
                higher_x_better = True
            else:
                x_val = tok_per_gpu if tok_per_gpu is not None else tok_s
                higher_x_better = True

            points.append(
                {
                    "run_id": s["run_id"],
                    "model": s["model"],
                    "sys_arch": s["sys_arch"],
                    "total_gpus": s["total_gpus"],
                    "x": round(float(x_val), 4),
                    "y": round(float(y_val), 4),
                    "higher_x_better": higher_x_better,
                    "is_pareto_optimal": False,
                }
            )

        # Compute non-dominated Pareto frontier (minimize y; maximize or minimize x)
        for idx, p in enumerate(points):
            dominated = False
            for jdx, q in enumerate(points):
                if idx == jdx:
                    continue
                x_better = q["x"] >= p["x"] if p["higher_x_better"] else q["x"] <= p["x"]
                y_better = q["y"] <= p["y"]
                strictly = (
                    (q["x"] > p["x"] if p["higher_x_better"] else q["x"] < p["x"])
                    or q["y"] < p["y"]
                )
                if x_better and y_better and strictly:
                    dominated = True
                    break
            p["is_pareto_optimal"] = not dominated

        points.sort(key=lambda p: p["x"])
        return {
            "x_metric": x_metric,
            "y_metric": y_metric,
            "gpu_hour_cost": gpu_hour_cost,
            "points": points,
        }

    def diff_runs(self, base_id: str, head_id: str) -> dict[str, Any]:
        base = self._get(base_id)
        head = self._get(head_id)
        bf = _flatten_dict(base.config)
        hf = _flatten_dict(head.config)
        diffs: list[dict[str, Any]] = []
        for k in sorted(set(bf.keys()) | set(hf.keys())):
            bv = bf.get(k)
            hv = hf.get(k)
            if bv != hv:
                diffs.append({"key": k, "base": bv, "head": hv})

        metric_keys = [
            "ttft_p50_ms",
            "ttft_p99_ms",
            "tpot_p50_ms",
            "tpot_p99_ms",
            "tokens_per_second",
            "requests_per_second",
            "total_gpus",
        ]
        metric_diffs = [
            {"metric": k, "base": base.summary.get(k), "head": head.summary.get(k)}
            for k in metric_keys
        ]
        return {
            "base_id": base_id,
            "head_id": head_id,
            "config_diffs": diffs,
            "metric_diffs": metric_diffs,
        }

    def resolve_trace_path(self, run_id: str) -> Path | None:
        run = self._get(run_id)
        trace = (run.path / "chrome_trace.json").resolve()
        if not trace.is_file():
            return None
        try:
            trace.relative_to(self.outputs_dir)
        except ValueError:
            return None
        return trace

    def resolve_requests_csv_path(self, run_id: str) -> Path | None:
        run = self._get(run_id)
        csv_path = (run.path / "request_metrics.csv").resolve()
        if not csv_path.is_file():
            return None
        try:
            csv_path.relative_to(self.outputs_dir)
        except ValueError:
            return None
        return csv_path

    def resolve_run_dir(self, run_id: str) -> Path:
        run = self._get(run_id)
        resolved = run.path.resolve()
        resolved.relative_to(self.outputs_dir)
        return resolved
