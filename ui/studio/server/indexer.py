"""Prometheus-style label-indexed scanner over Frontier outputs/ directories."""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ui.studio.server.lttb import lttb_downsample
from ui.studio.server.path_safety import resolve_contained_dir, resolve_contained_file

_UTIL_FILE_RE = re.compile(
    r"^replica_(?P<replica>\d+)_(?:local_(?P<local>\d+)|full_stage_world)"
    r"(?:_stage_(?P<stage>\d+))?_(?P<metric>memory_usage|busy_time_percent|mfu)\.json$"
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
_ARCH_TO_ROLES: dict[str, tuple[tuple[str | None, str], ...]] = {
    "co-location": ((None, "MONOLITHIC"),),
    "pd-disaggregation": (("prefill", "PREFILL"), ("decode", "DECODE")),
    "pd-af-disaggregation": (
        ("prefill", "PREFILL"),
        ("decode_attn", "DECODE_ATTN"),
        ("decode_ffn", "DECODE_FFN"),
    ),
}


def _as_dict(val: Any) -> dict[str, Any]:
    return val if isinstance(val, dict) else {}


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError, OverflowError):
        return None


def _safe_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _safe_int_sum(val: Any) -> float | None:
    if not isinstance(val, list):
        return None
    total = 0.0
    for item in val:
        num = _safe_float(item)
        if num is None:
            return None
        total += num
    return total


def _slugify(raw: str) -> str:
    cleaned = _SLUG_RE.sub("_", raw.strip()).strip("_")
    return cleaned or "run"


def _read_json_dict(path: Path) -> dict[str, Any]:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _compute_total_gpus(
    cluster_configs: dict[str, Any],
    shared_dp: int | None,
    *,
    expected_roles: Sequence[str] | None = None,
) -> int | None:
    if not cluster_configs:
        return None
    if expected_roles:
        for role_name in expected_roles:
            if role_name not in cluster_configs:
                return None
    total = 0
    counted = 0
    for role, cfg in cluster_configs.items():
        if not isinstance(cfg, dict):
            return None
        replicas = _safe_int(cfg.get("num_replicas"))
        if replicas is None or replicas <= 0:
            return None
        raw_pp = cfg.get("parallel_parameters")
        if not isinstance(raw_pp, dict) or not raw_pp:
            return None
        pp = _safe_int(raw_pp.get("PP"))
        if pp is None or pp <= 0:
            return None
        if role == "DECODE_FFN":
            moe_tp = _safe_int(raw_pp.get("MOE_TP"))
            moe_ep = _safe_int(raw_pp.get("MOE_EP"))
            if moe_tp is None or moe_tp <= 0 or moe_ep is None or moe_ep <= 0:
                return None
            per_replica = pp * moe_tp * moe_ep
        else:
            attn_tp = _safe_int(raw_pp.get("ATTN_TP"))
            if attn_tp is None or attn_tp <= 0:
                return None
            raw_dp = raw_pp.get("ATTN_DP")
            if raw_dp is not None:
                attn_dp = _safe_int(raw_dp)
                if attn_dp is None or attn_dp <= 0:
                    return None
            elif shared_dp is not None and shared_dp > 0:
                attn_dp = shared_dp
            else:
                return None
            per_replica = pp * attn_tp * attn_dp
        total += replicas * per_replica
        counted += 1
    return total if counted > 0 and total > 0 else None


def _infer_effective_arch(
    sys_arch: str,
    cluster_cfgs: dict[str, Any],
    config: dict[str, Any],
) -> str:
    """Resolve canonical architecture from explicit sys_arch, metrics roles, or config keys."""
    arch = sys_arch.strip().lower()
    if arch in _ARCH_TO_ROLES:
        return arch
    cluster_cfg = _as_dict(config.get("cluster_config"))
    base_replica = _as_dict(cluster_cfg.get("replica_config"))
    role_keys = {str(k).strip().upper() for k in cluster_cfgs.keys()}
    if (
        {"DECODE_ATTN", "DECODE_FFN"} & role_keys
        or cluster_cfg.get("decode_attn_cluster_num_replicas") is not None
        or cluster_cfg.get("decode_ffn_cluster_num_replicas") is not None
    ):
        return "pd-af-disaggregation"
    if (
        {"PREFILL", "DECODE"} & role_keys
        or cluster_cfg.get("prefill_cluster_num_replicas") is not None
        or cluster_cfg.get("decode_cluster_num_replicas") is not None
    ):
        return "pd-disaggregation"
    if "MONOLITHIC" in role_keys or base_replica or cluster_cfg.get("num_replicas") is not None:
        return "co-location"
    return arch


def _build_config_cluster_map(
    config: dict[str, Any], sys_arch: str
) -> tuple[list[str], str, str, dict[str, dict[str, Any]]]:
    """Reconstruct per-role topology dicts from config.json."""
    arch = _infer_effective_arch(sys_arch, {}, config)
    role_specs = _ARCH_TO_ROLES.get(arch)
    cluster_cfg = _as_dict(config.get("cluster_config"))
    base_replica = _as_dict(cluster_cfg.get("replica_config"))

    if not role_specs:
        return [], "unknown", "unknown", {}

    raw_shared_dp = _safe_int(base_replica.get("attn_dp"))
    shared_dp = raw_shared_dp if (raw_shared_dp is not None and raw_shared_dp > 0) else None
    model_name = str(base_replica.get("model_name") or "").strip() or "unknown"
    device_type = str(base_replica.get("device") or "").strip() or "unknown"

    reconstructed: dict[str, dict[str, Any]] = {}
    for role_key, role_name in role_specs:
        if role_key is None:
            num_replicas = _safe_int(cluster_cfg.get("num_replicas"))
            role_replica = base_replica
            flat_prefix = ""
        else:
            num_replicas = _safe_int(cluster_cfg.get(f"{role_key}_cluster_num_replicas"))
            role_replica = _as_dict(cluster_cfg.get(f"{role_key}_replica_config"))
            flat_prefix = f"{role_key}_replica_config_"

        def _pick(field_name: str, default: Any = None) -> Any:
            if field_name in role_replica and role_replica[field_name] is not None:
                return role_replica[field_name]
            if flat_prefix:
                flat_val = cluster_cfg.get(f"{flat_prefix}{field_name}")
                if flat_val is not None:
                    return flat_val
            if field_name in base_replica and base_replica[field_name] is not None:
                return base_replica[field_name]
            return default

        if model_name == "unknown":
            cand_model = str(_pick("model_name") or "").strip()
            if cand_model:
                model_name = cand_model
        if device_type == "unknown":
            cand_dev = str(_pick("device") or "").strip()
            if cand_dev:
                device_type = cand_dev

        pp_params: dict[str, int] = {}
        for param_key, field_name in (
            ("PP", "num_pipeline_stages"),
            ("ATTN_TP", "attn_tensor_parallel_size"),
            ("ATTN_DP", "attn_dp"),
            ("MOE_TP", "moe_tensor_parallel_size"),
            ("MOE_EP", "moe_expert_parallel_size"),
        ):
            val = _safe_int(_pick(field_name))
            if val is not None and val > 0:
                pp_params[param_key] = val
        if "ATTN_DP" not in pp_params and shared_dp is not None:
            pp_params["ATTN_DP"] = shared_dp

        entry: dict[str, Any] = {}
        if num_replicas is not None and num_replicas > 0:
            entry["num_replicas"] = num_replicas
        if pp_params:
            entry["parallel_parameters"] = pp_params
        if entry:
            reconstructed[role_name] = entry

    cluster_roles = sorted(role_name for _, role_name in role_specs)
    return cluster_roles, model_name, device_type, reconstructed


def _reconstruct_from_config(
    config: dict[str, Any], sys_arch: str
) -> tuple[list[str], str, str, int | None]:
    """Reconstruct roles, model, device, and total GPUs from config.json when metrics lack them."""
    cluster_roles, model_name, device_type, reconstructed = _build_config_cluster_map(
        config, sys_arch
    )
    if not cluster_roles:
        return [], model_name, device_type, None
    cluster_cfg = _as_dict(config.get("cluster_config"))
    base_replica = _as_dict(cluster_cfg.get("replica_config"))
    raw_shared_dp = _safe_int(base_replica.get("attn_dp"))
    shared_dp = raw_shared_dp if (raw_shared_dp is not None and raw_shared_dp > 0) else None
    total_gpus = _compute_total_gpus(reconstructed, shared_dp, expected_roles=cluster_roles)
    return cluster_roles, model_name, device_type, total_gpus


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


def _extract_util_series_points(data: dict[str, Any]) -> list[tuple[float, float]]:
    raw_ts = data.get("time_series")
    if not isinstance(raw_ts, list):
        return []
    pts: list[tuple[float, float]] = []
    for item in raw_ts:
        if not isinstance(item, dict):
            continue
        x = _safe_float(item.get("time"))
        y = _safe_float(item.get("value"))
        if x is not None and y is not None:
            pts.append((x, y))
    return pts


def _extract_util_summary(stem: str, data: dict[str, Any]) -> dict[str, float | None]:
    return {
        "min": _safe_float(data.get(f"{stem}_min")),
        "max": _safe_float(data.get(f"{stem}_max")),
        "weighted_mean": _safe_float(data.get(f"{stem}_weighted_mean")),
    }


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
        self._refresh_lock = threading.Lock()
        self._runs: dict[str, _IndexedRun] = {}
        self.refresh()

    def _safe_file(self, path: Path) -> Path | None:
        return resolve_contained_file(path, self.outputs_dir)

    def _safe_dir(self, path: Path) -> Path | None:
        return resolve_contained_dir(path, self.outputs_dir)

    def refresh(self) -> list[dict[str, Any]]:
        # Serialize refreshes so a slower earlier scan can never overwrite a
        # newer scan (P1-7), and swap self._runs atomically for lock-free reads.
        with self._refresh_lock:
            new_runs: dict[str, _IndexedRun] = {}
            if self.outputs_dir.exists():
                candidate_dirs: set[Path] = set()
                for pattern in ("system_metrics.json", "request_metrics.csv", "config.json"):
                    for fp in self.outputs_dir.rglob(pattern):
                        if self._safe_file(fp) is not None:
                            parent = self._safe_dir(fp.parent)
                            if parent is not None:
                                candidate_dirs.add(parent)

                # Resolve unique URL-safe run_ids
                ordered_dirs = sorted(candidate_dirs, key=lambda p: str(p))
                base_counts: dict[str, int] = {}
                for d in ordered_dirs:
                    base = _slugify(d.name)
                    base_counts[base] = base_counts.get(base, 0) + 1

                for run_dir in ordered_dirs:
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

                    try:
                        indexed = self._load_run(run_id, run_dir, str(rel))
                    except Exception:
                        indexed = None
                    if indexed is not None:
                        new_runs[run_id] = indexed

            self._runs = new_runs
            return self.list_runs()

    def _load_run(self, run_id: str, run_dir: Path, rel_path: str) -> _IndexedRun | None:
        sys_metrics: dict[str, Any] = {}
        sys_path = self._safe_file(run_dir / "system_metrics.json")
        if sys_path is not None:
            sys_metrics = _read_json_dict(sys_path)

        config: dict[str, Any] = {}
        cfg_path = self._safe_file(run_dir / "config.json")
        if cfg_path is not None:
            config = _read_json_dict(cfg_path)

        req_csv_path = self._safe_file(run_dir / "request_metrics.csv")
        if not sys_metrics and not config and req_csv_path is None:
            return None

        arch_info = _as_dict(sys_metrics.get("system_architecture_info"))
        cluster_cfgs = _as_dict(arch_info.get("cluster_configurations"))
        meta = _as_dict(sys_metrics.get("simulation_metadata"))
        sys_arch = str(
            arch_info.get("system_architecture")
            or meta.get("system_architecture")
            or config.get("sys_arch")
            or "unknown"
        )

        cluster_cfg = _as_dict(config.get("cluster_config"))
        replica = _as_dict(cluster_cfg.get("replica_config"))
        raw_shared_dp = _safe_int(replica.get("attn_dp"))
        shared_dp = raw_shared_dp if (raw_shared_dp is not None and raw_shared_dp > 0) else None

        if cluster_cfgs:
            cluster_roles = sorted(str(k) for k in cluster_cfgs.keys())
            model_name = "unknown"
            device_type = "unknown"
            for cfg in cluster_cfgs.values():
                if isinstance(cfg, dict):
                    if model_name == "unknown" and cfg.get("model_name"):
                        model_name = str(cfg["model_name"])
                    if device_type == "unknown" and cfg.get("device_type"):
                        device_type = str(cfg["device_type"])
                    if model_name != "unknown" and device_type != "unknown":
                        break
            if model_name == "unknown":
                model_name = str(replica.get("model_name") or "unknown")
            if device_type == "unknown":
                device_type = str(replica.get("device") or "unknown")
            effective_arch = _infer_effective_arch(sys_arch, cluster_cfgs, config)
            arch_role_specs = _ARCH_TO_ROLES.get(effective_arch)
            expected_roles = [r for _, r in arch_role_specs] if arch_role_specs else None
            cfg_roles: list[str] = []
            cfg_cluster_map: dict[str, dict[str, Any]] = {}
            if config:
                cfg_roles, cfg_model, cfg_device, cfg_cluster_map = _build_config_cluster_map(
                    config, effective_arch
                )
                if model_name == "unknown" and cfg_model != "unknown":
                    model_name = cfg_model
                if device_type == "unknown" and cfg_device != "unknown":
                    device_type = cfg_device
            if expected_roles is None and cfg_roles:
                expected_roles = cfg_roles
            if expected_roles:
                cluster_roles = sorted(set(cluster_roles) | set(expected_roles))
            total_gpus = _compute_total_gpus(
                cluster_cfgs, shared_dp, expected_roles=expected_roles
            )
            if total_gpus is None and cfg_cluster_map:
                merged_cfgs: dict[str, Any] = {}
                for role_name in set(cluster_cfgs.keys()) | set(cfg_cluster_map.keys()):
                    metrics_entry = _as_dict(cluster_cfgs.get(role_name))
                    cfg_entry = _as_dict(cfg_cluster_map.get(role_name))
                    merged_replicas = _safe_int(metrics_entry.get("num_replicas"))
                    if merged_replicas is None or merged_replicas <= 0:
                        merged_replicas = _safe_int(cfg_entry.get("num_replicas"))
                    merged_pp: dict[str, Any] = dict(_as_dict(cfg_entry.get("parallel_parameters")))
                    for param_key, param_val in _as_dict(
                        metrics_entry.get("parallel_parameters")
                    ).items():
                        parsed_val = _safe_int(param_val)
                        if parsed_val is not None and parsed_val > 0:
                            merged_pp[param_key] = parsed_val
                    merged_cfgs[role_name] = {
                        "num_replicas": merged_replicas,
                        "parallel_parameters": merged_pp,
                    }
                total_gpus = _compute_total_gpus(
                    merged_cfgs, shared_dp, expected_roles=expected_roles
                )
        else:
            cluster_roles, model_name, device_type, total_gpus = _reconstruct_from_config(
                config, sys_arch
            )

        ttft = _as_dict(sys_metrics.get("ttft_statistics"))
        tpot = _as_dict(sys_metrics.get("tpot_statistics"))
        e2e = _as_dict(sys_metrics.get("request_e2e_time_statistics"))
        tput = _as_dict(sys_metrics.get("throughput_metrics"))

        tok_s = _safe_float(tput.get("tokens_per_second"))
        req_s = _safe_float(tput.get("requests_per_second"))

        mtimes: list[float] = []
        try:
            for p in run_dir.iterdir():
                safe_p = self._safe_file(p)
                if safe_p is not None:
                    try:
                        mtimes.append(safe_p.stat().st_mtime)
                    except OSError:
                        pass
            mtime = max(mtimes) if mtimes else run_dir.stat().st_mtime
        except OSError:
            mtime = 0.0

        available_series, util_summaries = self._discover_series_and_util_summaries(run_dir)
        # Saved configs contain the concrete predictor name, independent of Studio presets.
        predictor = _as_dict(cluster_cfg.get("execution_time_predictor_config"))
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
            "total_requests": _safe_int(meta.get("total_requests")) or 0,
            "completed_requests": _safe_int(meta.get("completed_requests")) or 0,
            "ttft_p50_ms": _safe_float(ttft.get("p50")),
            "ttft_p95_ms": _safe_float(ttft.get("p95")),
            "ttft_p99_ms": _safe_float(ttft.get("p99")),
            "tpot_p50_ms": _safe_float(tpot.get("p50")),
            "tpot_p95_ms": _safe_float(tpot.get("p95")),
            "tpot_p99_ms": _safe_float(tpot.get("p99")),
            "e2e_p50_ms": _safe_float(e2e.get("p50")),
            "requests_per_second": req_s,
            "tokens_per_second": tok_s,
            "tokens_per_second_per_gpu": (
                (tok_s / total_gpus) if (tok_s is not None and total_gpus is not None and total_gpus > 0) else None
            ),
            "memory_utilization_percent": _as_dict(sys_metrics.get("memory_utilization_percent")),
            "utilization_summaries": util_summaries,
            "has_request_metrics": req_csv_path is not None,
            "has_chrome_trace": self._safe_file(run_dir / "chrome_trace.json") is not None,
            "has_runtime_timeline": self._safe_file(run_dir / "runtime_timeline.jsonl") is not None,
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

    def _discover_series_and_util_summaries(
        self, run_dir: Path
    ) -> tuple[list[str], dict[str, list[dict[str, Any]]]]:
        metrics: set[str] = set()
        util_summaries: dict[str, list[dict[str, Any]]] = {}

        if self._safe_file(run_dir / "frontier_stage_batch_ledger.jsonl") is not None:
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
            if _BATCH_CSV_RE.match(fp.name) and self._safe_file(fp) is not None:
                metrics.update({"batch_tokens", "stage_execution_time_ms"})

        plots_dir = self._safe_dir(run_dir / "plots")
        if plots_dir is not None:
            for fp in sorted(plots_dir.rglob("*.json")):
                m = _UTIL_FILE_RE.match(fp.name)
                if not m:
                    continue
                safe_fp = self._safe_file(fp)
                if safe_fp is None:
                    continue
                data = _read_json_dict(safe_fp)
                if not data:
                    continue
                raw_metric = m.group("metric")
                metric_name = "memory_usage_percent" if raw_metric == "memory_usage" else raw_metric
                pts = _extract_util_series_points(data)
                if pts:
                    metrics.add(metric_name)
                lane = (
                    f"local_{m.group('local')}"
                    if m.group("local") is not None
                    else "full_stage_world"
                )
                util_summaries.setdefault(metric_name, []).append(
                    {
                        "cluster_role": fp.parent.name.upper(),
                        "replica_id": m.group("replica") or "0",
                        "stage_id": m.group("stage") or "0",
                        "lane": lane,
                        "has_time_series": bool(pts),
                        **_extract_util_summary(fp.stem, data),
                    }
                )

        if self._safe_file(run_dir / "request_metrics.csv") is not None:
            metrics.update({"request_ttft_ms", "request_tpot_ms"})
        return sorted(metrics), util_summaries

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
        csv_path = self._safe_file(run.path / "request_metrics.csv")
        if csv_path is None:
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
            raw_vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            vals = raw_vals[np.isfinite(raw_vals)]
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

        def _finite_series(series: pd.Series) -> pd.Series:
            nums = pd.to_numeric(series, errors="coerce")
            return nums.where(np.isfinite(nums))

        def mean_of(cols: tuple[str, ...]) -> dict[str, float]:
            res: dict[str, float] = {}
            for c in cols:
                if c in df.columns:
                    vals = _finite_series(df[c]).dropna()
                    if len(vals) > 0:
                        res[c] = round(float(vals.mean()), 4)
            return res

        # Frontier defines `ttft` as arrival -> prefill completion:
        #   ttft == request_first_scheduling_delay + ttft_prefill_only (+ any residual).
        # KV cache transfer occurs AFTER prefill completion and belongs to `client_ttft`
        # (arrival -> first emitted decode token), never stacked into `ttft`.
        ttft_breakdown: dict[str, float] = {}
        if "ttft" in df.columns:
            ttft_s = _finite_series(df["ttft"])
            valid_ttft = ttft_s.notna()
            if valid_ttft.any():
                total_ttft = ttft_s[valid_ttft].clip(lower=0.0)
                if "request_first_scheduling_delay" in df.columns:
                    sched_raw = _finite_series(
                        df.loc[valid_ttft, "request_first_scheduling_delay"]
                    ).fillna(0.0).clip(lower=0.0)
                else:
                    sched_raw = pd.Series(0.0, index=total_ttft.index)
                if "ttft_prefill_only" in df.columns:
                    prefill_raw = _finite_series(
                        df.loc[valid_ttft, "ttft_prefill_only"]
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
            client_s = _finite_series(df["client_ttft"])
            valid_client = client_s.notna()
            if valid_client.any():
                total_client = client_s[valid_client].clip(lower=0.0)
                if "ttft" in df.columns:
                    ttft_raw = _finite_series(
                        df.loc[valid_client, "ttft"]
                    ).fillna(0.0).clip(lower=0.0)
                else:
                    ttft_raw = pd.Series(0.0, index=total_client.index)
                if "ttft_kv_transfer" in df.columns:
                    kv_raw = _finite_series(
                        df.loc[valid_client, "ttft_kv_transfer"]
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
        csv_path = self._safe_file(run.path / "request_metrics.csv")
        if csv_path is None:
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
        # 1. Utilization JSONs in plots/<cluster>/ emitted by SeriesAverageMeter (P1-12)
        if metric in {"memory_usage_percent", "busy_time_percent", "mfu"}:
            json_metric = "memory_usage" if metric == "memory_usage_percent" else metric
            plots_dir = self._safe_dir(run.path / "plots")
            out: list[tuple[dict[str, str], list[tuple[float, float]], str, str]] = []
            if plots_dir is not None:
                for fp in sorted(plots_dir.rglob("*.json")):
                    m = _UTIL_FILE_RE.match(fp.name)
                    if not m or m.group("metric") != json_metric:
                        continue
                    safe_fp = self._safe_file(fp)
                    if safe_fp is None:
                        continue
                    data = _read_json_dict(safe_fp)
                    pts = _extract_util_series_points(data)
                    if not pts:
                        # Summary-only SeriesAverageMeter JSON (e.g. busy_time_percent / mfu)
                        continue
                    role = fp.parent.name.upper()
                    lane = (
                        f"local_{m.group('local')}"
                        if m.group("local") is not None
                        else "full_stage_world"
                    )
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

        # 2. Request-level index series (run-scoped; never fabricate topology labels, P1-13)
        if metric in {"request_ttft_ms", "request_tpot_ms"}:
            col = "ttft" if metric == "request_ttft_ms" else "tpot"
            csv_path = self._safe_file(run.path / "request_metrics.csv")
            if csv_path is None:
                return []
            try:
                df = pd.read_csv(csv_path)
            except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError, ValueError):
                return []
            if col not in df.columns:
                return []
            raw_ys = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
            pts = [
                (float(i), float(v))
                for i, v in enumerate(raw_ys.tolist())
                if math.isfinite(v)
            ]
            if not pts:
                return []
            labels = {
                "run_id": run.run_id,
                "model": run.summary["model"],
                "sys_arch": run.summary["sys_arch"],
                "scope": "run",
            }
            return [(labels, pts, "request_index", "ms")]

        # 3. Stage batch ledger (preferred default time series)
        ledger_path = self._safe_file(run.path / "frontier_stage_batch_ledger.jsonl")
        if ledger_path is not None:
            grouped: dict[tuple[str, str, str, str, str], list[tuple[float, float]]] = {}
            try:
                with ledger_path.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(rec, dict):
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
                            val = _safe_int_sum(rec.get("request_num_tokens"))
                        elif metric == "batch_prefill_tokens":
                            val = _safe_int_sum(rec.get("request_num_prefill_tokens"))
                        elif metric == "batch_decode_tokens":
                            tot = _safe_int_sum(rec.get("request_num_tokens"))
                            pre = _safe_int_sum(rec.get("request_num_prefill_tokens"))
                            if tot is not None and pre is not None:
                                val = max(tot - pre, 0.0)
                        elif metric == "batch_size":
                            req_ids = rec.get("request_ids")
                            if isinstance(req_ids, list):
                                val = float(len(req_ids))
                        elif metric == "stage_execution_time_ms":
                            val = _safe_float(_as_dict(rec.get("execution_time")).get("total_time_ms"))
                        elif metric == "stage_model_time_ms":
                            val = _safe_float(_as_dict(rec.get("execution_time")).get("model_time_ms"))

                        if val is not None:
                            grouped.setdefault((role, rep, stg, lane, scope), []).append((ts, val))
            except OSError:
                grouped = {}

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
                safe_fp = self._safe_file(fp)
                if safe_fp is None:
                    continue
                role = m.group("role").upper()
                try:
                    df = pd.read_csv(safe_fp)
                except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError, ValueError):
                    continue
                if col_name not in df.columns:
                    continue
                raw_ys = pd.to_numeric(df[col_name], errors="coerce").to_numpy(dtype=np.float64)
                # batch_execution_time is recorded in seconds (TIME_STR = "Time (sec)");
                # stage_execution_time_ms is milliseconds.
                scale = 1000.0 if col_name == "batch_execution_time" else 1.0
                pts = [
                    (float(i), float(v * scale))
                    for i, v in enumerate(raw_ys.tolist())
                    if math.isfinite(v)
                ]
                if not pts:
                    continue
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
            total_gpus = s.get("total_gpus")
            if y_val is None or tok_s is None or tok_s <= 0:
                continue

            if x_metric == "cost_per_million_tokens":
                if total_gpus is None or total_gpus <= 0:
                    continue
                # USD per 1M tokens = (total_gpus * gpu_hour_cost / 3600) / tok_s * 1e6
                x_val = (total_gpus * gpu_hour_cost / 3600.0) / tok_s * 1_000_000.0
                higher_x_better = False
            elif x_metric == "tokens_per_second":
                x_val = tok_s
                higher_x_better = True
            else:
                if tok_per_gpu is None:
                    continue
                x_val = tok_per_gpu
                higher_x_better = True

            points.append(
                {
                    "run_id": s["run_id"],
                    "model": s["model"],
                    "sys_arch": s["sys_arch"],
                    "total_gpus": total_gpus,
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
        return self._safe_file(run.path / "chrome_trace.json")

    def resolve_requests_csv_path(self, run_id: str) -> Path | None:
        run = self._get(run_id)
        return self._safe_file(run.path / "request_metrics.csv")

    def resolve_run_dir(self, run_id: str) -> Path:
        run = self._get(run_id)
        resolved = self._safe_dir(run.path)
        if resolved is None:
            raise KeyError(f"Run directory escapes outputs_dir: {run_id}")
        return resolved
