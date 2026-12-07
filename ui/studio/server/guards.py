"""Pre-launch release_guards.py invariant validator and profiling CSV auto-resolution check."""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any

from frontier.config.release_guards import (
    AICONFIGURATOR_BACKEND_RELEASE_ERROR,
    PD_AF_DISAGGREGATION_PARALLEL_CLUSTER_RELEASE_ERROR,
    PD_AF_PREFIX_CACHING_RELEASE_ERROR,
    PD_AF_TRACE_REPLAY_DEFERRED_ERROR,
    PD_DISAGGREGATION_PARALLEL_CLUSTER_RELEASE_ERROR,
)
from frontier.utils.output_paths import validate_run_id
from ui.studio.server.presets import build_cli_args
from ui.studio.server.schema import get_studio_schema

_CC_BACKEND_KEYS = (
    "cc_backend_config_type",
    "cluster_config_cc_backend_config_type",
    "cluster_config_prefill_cc_backend_config_type",
    "cluster_config_decode_cc_backend_config_type",
    "cluster_config_decode_attn_cc_backend_config_type",
    "cluster_config_decode_ffn_cc_backend_config_type",
)

_PD_AF_DEFERRED_TRACE_SUFFIXES = (
    "moe_routing_trace_path",
    "decode_attn_initial_lane_trace_path",
    "decode_attn_steady_state_snapshot_path",
    "decode_attn_steady_state_measurement_report_path",
)

_PD_AF_REPLICA_PREFIXES = (
    "replica_config_",
    "cluster_config_replica_config_",
    "cluster_config_prefill_replica_config_",
    "cluster_config_decode_replica_config_",
    "cluster_config_decode_attn_replica_config_",
    "cluster_config_decode_ffn_replica_config_",
)

# Monolithic keys win. Empty or unset values fall through to disaggregated clusters.
_PROFILING_MODEL_KEYS = (
    "replica_config_model_name",
    "cluster_config_prefill_replica_config_model_name",
    "cluster_config_decode_replica_config_model_name",
    "cluster_config_decode_attn_replica_config_model_name",
    "cluster_config_decode_ffn_replica_config_model_name",
)
_PROFILING_DEVICE_KEYS = (
    "replica_config_device",
    "cluster_config_prefill_replica_config_device",
    "cluster_config_decode_replica_config_device",
    "cluster_config_decode_attn_replica_config_device",
    "cluster_config_decode_ffn_replica_config_device",
)


def _as_bool(val: Any, default: bool = False) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in {"1", "true", "yes", "on"}
    return bool(val)


def _as_int(val: Any, default: int) -> int:
    if val is None or val == "":
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _first_nonempty(params: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        raw = params.get(key)
        if raw is None:
            continue
        text = str(raw).strip()
        if text:
            return text
    return ""


def _check_profiling_files(params: dict[str, Any], repo_root: Path) -> list[dict[str, Any]]:
    dummy_mode = _as_bool(
        params.get("random_forrest_execution_time_predictor_config_enable_dummy_mode"),
        default=False,
    )
    device = (_first_nonempty(params, _PROFILING_DEVICE_KEYS) or "a100").lower()
    model_raw = _first_nonempty(params, _PROFILING_MODEL_KEYS)
    model_slug = model_raw.split("/")[-1] if model_raw else ""

    profiling_root = repo_root / "data" / "profiling"
    compute_dir = profiling_root / "compute" / device
    checks: list[dict[str, Any]] = []

    if dummy_mode:
        checks.append(
            {
                "kind": "dummy_mode",
                "path": "analytical / dummy predictor",
                "exists": True,
                "note": "Dummy execution-time mode active; measured profiling CSVs are not required.",
            }
        )
        return checks

    # Check compute profiling directory for device/model (supports both flat and org/model nesting)
    matched_model_dir: Path | None = None
    if compute_dir.is_dir() and model_raw:
        direct_candidate = compute_dir / model_raw
        if direct_candidate.is_dir():
            matched_model_dir = direct_candidate
        else:
            model_raw_low = model_raw.lower()
            model_slug_low = model_slug.lower()
            # Scan depth-1 and depth-2 directories (e.g. a100/meta-llama/Llama-2-7b-hf)
            candidates: list[Path] = []
            for d1 in sorted(compute_dir.iterdir()):
                if not d1.is_dir():
                    continue
                candidates.append(d1)
                for d2 in sorted(d1.iterdir()):
                    if d2.is_dir():
                        candidates.append(d2)
            for candidate in candidates:
                rel_low = str(candidate.relative_to(compute_dir)).replace("\\", "/").lower()
                if (
                    rel_low == model_raw_low
                    or candidate.name.lower() == model_slug_low
                    or model_slug_low in candidate.name.lower()
                ):
                    matched_model_dir = candidate
                    break

    for fname in ("mlp.csv", "attention.csv", "linear_op.csv", "moe.csv"):
        if matched_model_dir is not None:
            fp = matched_model_dir / fname
            if fp.is_file():
                checks.append(
                    {
                        "kind": "compute",
                        "path": str(fp.relative_to(repo_root)),
                        "exists": True,
                        "note": "Found measured profiling CSV",
                    }
                )

    if not checks:
        expected_rel = f"data/profiling/compute/{device}/{model_slug or '<model>'}/"
        checks.append(
            {
                "kind": "compute",
                "path": expected_rel,
                "exists": False,
                "note": "No matching compute profiling CSVs found; enable Dummy Mode or collect profiles.",
            }
        )

    net_dir = profiling_root / "network" / device
    checks.append(
        {
            "kind": "network",
            "path": f"data/profiling/network/{device}",
            "exists": net_dir.is_dir(),
            "note": "Network profiling directory present" if net_dir.is_dir() else "Using analytical fallback",
        }
    )
    return checks


def validate_config(params: dict[str, Any], repo_root: Path) -> dict[str, Any]:
    """Validate Studio config against release_guards.py and Frontier CLI invariants."""
    errors: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    locks: dict[str, dict[str, Any]] = {}

    sys_arch = str(params.get("sys_arch") or "co-location").strip()
    parallel_clusters = _as_bool(params.get("enable_parallel_clusters"), default=False)
    prefix_caching = _as_bool(
        params.get("vllm_v1_scheduler_config_enable_prefix_caching"), default=False
    )
    chunked_prefill = _as_bool(
        params.get("vllm_v1_scheduler_config_enable_chunked_prefill"), default=True
    )
    long_prefill_threshold = _as_int(
        params.get("vllm_v1_scheduler_config_long_prefill_token_threshold"), 0
    )
    spec_enabled = _as_bool(params.get("speculative_decoding_config_enabled"), default=False)
    cuda_graph_mode = str(params.get("decode_cuda_graph_mode") or "none").strip().lower()
    use_cuda_graph = _as_bool(params.get("use_cuda_graph"), default=False)
    allow_spec_cg = _as_bool(
        params.get("allow_spec_decode_cuda_graph_diagnostic"), default=False
    )

    # 1. Sequential PDD lock
    if sys_arch == "pd-disaggregation":
        locks["enable_parallel_clusters"] = {
            "value": False,
            "reason": "Sequential PDD enforced in pre-release-v0.4 (--no-enable_parallel_clusters).",
        }
        if parallel_clusters:
            errors.append(
                {
                    "code": "PD_DISAGGREGATION_PARALLEL_CLUSTER",
                    "field": "enable_parallel_clusters",
                    "message": PD_DISAGGREGATION_PARALLEL_CLUSTER_RELEASE_ERROR,
                }
            )

    # 2. Sequential PD-AF lock + prefix caching exclusion
    if sys_arch == "pd-af-disaggregation":
        locks["enable_parallel_clusters"] = {
            "value": False,
            "reason": "Sequential PD-AF enforced in pre-release-v0.4 (--no-enable_parallel_clusters).",
        }
        locks["vllm_v1_scheduler_config_enable_prefix_caching"] = {
            "value": False,
            "reason": "Prefix caching is excluded for pd-af-disaggregation in v0.4.",
        }
        locks["decode_cuda_graph_mode"] = {
            "value": "none",
            "reason": (
                "decode_cuda_graph_mode is only supported in co-location and "
                "pd-disaggregation; use use_cuda_graph for PD-AF."
            ),
        }
        if parallel_clusters:
            errors.append(
                {
                    "code": "PD_AF_DISAGGREGATION_PARALLEL_CLUSTER",
                    "field": "enable_parallel_clusters",
                    "message": PD_AF_DISAGGREGATION_PARALLEL_CLUSTER_RELEASE_ERROR,
                }
            )
        if prefix_caching:
            errors.append(
                {
                    "code": "PD_AF_PREFIX_CACHING",
                    "field": "vllm_v1_scheduler_config_enable_prefix_caching",
                    "message": PD_AF_PREFIX_CACHING_RELEASE_ERROR,
                }
            )
        attn_mb = _as_int(
            params.get("cluster_config_decode_attn_af_pipeline_num_micro_batch"), 0
        )
        ffn_mb = _as_int(
            params.get("cluster_config_decode_ffn_af_pipeline_num_micro_batch"), 0
        )
        if attn_mb <= 0 or ffn_mb <= 0:
            errors.append(
                {
                    "code": "PD_AF_PIPELINE_MICRO_BATCH_REQUIRED",
                    "field": "cluster_config_decode_attn_af_pipeline_num_micro_batch",
                    "message": (
                        "PD-AF disaggregation requires both "
                        "cluster_config_decode_attn_af_pipeline_num_micro_batch and "
                        "cluster_config_decode_ffn_af_pipeline_num_micro_batch to be positive integers."
                    ),
                }
            )
        # PD-AF deferred trace-replay guard (frontier/config/config.py)
        deferred_fields: list[str] = []
        first_deferred_key = ""
        for prefix in _PD_AF_REPLICA_PREFIXES:
            for suffix in _PD_AF_DEFERRED_TRACE_SUFFIXES:
                key = f"{prefix}{suffix}"
                val = params.get(key)
                if val is not None and str(val).strip():
                    if not first_deferred_key:
                        first_deferred_key = key
                    if suffix not in deferred_fields:
                        deferred_fields.append(suffix)
        if deferred_fields:
            errors.append(
                {
                    "code": "PD_AF_TRACE_REPLAY_DEFERRED",
                    "field": first_deferred_key,
                    "message": (
                        f"{PD_AF_TRACE_REPLAY_DEFERRED_ERROR} "
                        f"Configured fields: {', '.join(sorted(deferred_fields))}."
                    ),
                }
            )

    # 3. aiconfigurator cc backend exclusion (matches frontier/main.py)
    aiconfig_field: str | None = None
    for cc_key in _CC_BACKEND_KEYS:
        if str(params.get(cc_key) or "").strip().lower() == "aiconfigurator":
            aiconfig_field = cc_key
            break
    if aiconfig_field is None:
        for key, val in params.items():
            if key.startswith("aiconfigurator_cc_backend_config_") and val is not None and str(val).strip() != "":
                aiconfig_field = key
                break
    if aiconfig_field is not None:
        errors.append(
            {
                "code": "AICONFIGURATOR_BACKEND",
                "field": aiconfig_field,
                "message": AICONFIGURATOR_BACKEND_RELEASE_ERROR,
            }
        )

    # 4. Shared-domain MoE invariant: ATTN_TP * ATTN_DP == MOE_TP * MOE_EP
    def _check_moe_domain(prefix: str, role_label: str) -> None:
        total_experts = _as_int(
            params.get(f"{prefix}total_expert_num")
            if f"{prefix}total_expert_num" in params
            else params.get("replica_config_total_expert_num"),
            1,
        )
        if total_experts <= 1:
            return
        attn_tp = _as_int(
            params.get(f"{prefix}attn_tensor_parallel_size")
            if f"{prefix}attn_tensor_parallel_size" in params
            else params.get("replica_config_attn_tensor_parallel_size"),
            1,
        )
        attn_dp = _as_int(
            params.get(f"{prefix}attn_dp")
            if f"{prefix}attn_dp" in params
            else params.get("replica_config_attn_dp"),
            1,
        )
        moe_tp = _as_int(
            params.get(f"{prefix}moe_tensor_parallel_size")
            if f"{prefix}moe_tensor_parallel_size" in params
            else params.get("replica_config_moe_tensor_parallel_size"),
            1,
        )
        moe_ep = _as_int(
            params.get(f"{prefix}moe_expert_parallel_size")
            if f"{prefix}moe_expert_parallel_size" in params
            else params.get("replica_config_moe_expert_parallel_size"),
            1,
        )
        if attn_tp * attn_dp != moe_tp * moe_ep:
            errors.append(
                {
                    "code": "MOE_SHARED_DOMAIN_INVARIANT",
                    "field": f"{prefix}attn_tensor_parallel_size",
                    "message": (
                        f"Shared-domain MoE ({role_label}) requires ATTN_TP * ATTN_DP == MOE_TP * MOE_EP "
                        f"(got ATTN_TP={attn_tp}, ATTN_DP={attn_dp}, MOE_TP={moe_tp}, MOE_EP={moe_ep})."
                    ),
                }
            )

    if sys_arch == "co-location":
        _check_moe_domain("replica_config_", "co-location")
    elif sys_arch == "pd-disaggregation":
        _check_moe_domain("cluster_config_prefill_replica_config_", "prefill")
        _check_moe_domain("cluster_config_decode_replica_config_", "decode")
    elif sys_arch == "pd-af-disaggregation":
        _check_moe_domain("cluster_config_prefill_replica_config_", "prefill")

    # 5. Chunked prefill threshold invariant (global + prefill cluster scheduler)
    if not chunked_prefill and long_prefill_threshold != 0:
        errors.append(
            {
                "code": "CHUNKED_PREFILL_THRESHOLD",
                "field": "vllm_v1_scheduler_config_long_prefill_token_threshold",
                "message": (
                    "long_prefill_token_threshold must be 0 when enable_chunked_prefill is disabled."
                ),
            }
        )
    prefill_chunked_key = "cluster_config_prefill_replica_scheduler_config_enable_chunked_prefill"
    prefill_thresh_key = "cluster_config_prefill_replica_scheduler_config_long_prefill_token_threshold"
    if prefill_chunked_key in params and not _as_bool(params.get(prefill_chunked_key), True):
        if _as_int(params.get(prefill_thresh_key), 0) != 0:
            errors.append(
                {
                    "code": "CHUNKED_PREFILL_THRESHOLD",
                    "field": prefill_thresh_key,
                    "message": (
                        "Prefill long_prefill_token_threshold must be 0 when prefill enable_chunked_prefill is disabled."
                    ),
                }
            )

    # 6. SpecDec + decode CUDA Graph conflict
    if spec_enabled and cuda_graph_mode != "none" and not allow_spec_cg:
        errors.append(
            {
                "code": "SPEC_DECODE_CUDA_GRAPH_CONFLICT",
                "field": "decode_cuda_graph_mode",
                "message": (
                    "Speculative decoding conflicts with decode CUDA Graph modeling "
                    f"(decode_cuda_graph_mode={cuda_graph_mode}). Set decode_cuda_graph_mode=none "
                    "or disable speculative decoding."
                ),
            }
        )

    # 7. CUDA Graph flag split (frontier/config/config.py)
    if use_cuda_graph and cuda_graph_mode != "none":
        errors.append(
            {
                "code": "CUDA_GRAPH_MODE_CONFLICT",
                "field": "decode_cuda_graph_mode",
                "message": (
                    "decode_cuda_graph_mode cannot be combined with use_cuda_graph=True. "
                    "Use pd-af use_cuda_graph for AFD CUDA Graph simulation, or "
                    "decode_cuda_graph_mode for VLLM V1 co-location / PD decode modeling."
                ),
            }
        )
    if use_cuda_graph and sys_arch != "pd-af-disaggregation":
        errors.append(
            {
                "code": "CUDA_GRAPH_ARCH_UNSUPPORTED",
                "field": "use_cuda_graph",
                "message": (
                    "use_cuda_graph=True is only supported in pd-af-disaggregation. "
                    f"Got sys_arch='{sys_arch}' with use_cuda_graph=True."
                ),
            }
        )
    if cuda_graph_mode != "none" and sys_arch not in {"co-location", "pd-disaggregation"}:
        errors.append(
            {
                "code": "DECODE_CUDA_GRAPH_ARCH_UNSUPPORTED",
                "field": "decode_cuda_graph_mode",
                "message": (
                    "decode_cuda_graph_mode is supported only in co-location and "
                    "pd-disaggregation. "
                    f"Got sys_arch='{sys_arch}' with decode_cuda_graph_mode={cuda_graph_mode!r}."
                ),
            }
        )

    # 8. Validate metrics_config_run_id using Frontier's canonical output path guard
    raw_run_id = params.get("metrics_config_run_id")
    if raw_run_id is not None and str(raw_run_id).strip() != "":
        try:
            validate_run_id(str(raw_run_id))
        except ValueError as exc:
            errors.append(
                {
                    "code": "INVALID_RUN_ID",
                    "field": "metrics_config_run_id",
                    "message": str(exc),
                }
            )

    # 9. collective_sim binary warning
    if any(str(params.get(k) or "").strip().lower() == "collective_sim" for k in _CC_BACKEND_KEYS):
        htsim_bin = (
            repo_root
            / "frontier"
            / "cc_backend"
            / "backends"
            / "collective-sim"
            / "sim"
            / "datacenter"
            / "htsim_ndp"
        )
        if not htsim_bin.is_file():
            warnings.append(
                {
                    "code": "COLLECTIVE_SIM_BINARY_MISSING",
                    "field": "cc_backend_config_type",
                    "message": "collective_sim selected but htsim_ndp binary is not built locally.",
                }
            )

    profiling_files = _check_profiling_files(params, repo_root)
    if any(not f["exists"] and f["kind"] == "compute" for f in profiling_files):
        warnings.append(
            {
                "code": "MISSING_COMPUTE_PROFILES",
                "field": "random_forrest_execution_time_predictor_config_enable_dummy_mode",
                "message": "Matching compute profiling CSVs were not found locally; enable Dummy Mode for quick smoke runs.",
            }
        )

    schema_fields = get_studio_schema()["fields"]
    for key in sorted(params.keys()):
        if key not in schema_fields:
            errors.append(
                {
                    "code": "UNKNOWN_CONFIG_FIELD",
                    "field": key,
                    "message": f"Unknown Frontier configuration field: '{key}'.",
                }
            )

    known_params = {k: v for k, v in params.items() if k in schema_fields}
    cli_args = build_cli_args(known_params, schema_fields)
    cli_command = "python -m frontier.main " + " ".join(shlex.quote(a) for a in cli_args)

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "locks": locks,
        "profiling_files": profiling_files,
        "cli_args": cli_args,
        "cli_command": cli_command,
    }
