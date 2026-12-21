"""Pre-launch release_guards.py invariant validator and profiling CSV auto-resolution check."""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any

from frontier.config.device_sku_config import BaseDeviceSKUConfig
from frontier.config.execution_time_predictor_config import TrainedPredictorConfig
from frontier.config.release_guards import (
    AICONFIGURATOR_BACKEND_RELEASE_ERROR,
    PD_AF_DISAGGREGATION_PARALLEL_CLUSTER_RELEASE_ERROR,
    PD_AF_PREFIX_CACHING_RELEASE_ERROR,
    PD_AF_TRACE_REPLAY_DEFERRED_ERROR,
    PD_DISAGGREGATION_PARALLEL_CLUSTER_RELEASE_ERROR,
)
from frontier.config.vllm_versions import (
    DEFAULT_VLLM_VERSION,
    get_vllm_simulator_spec,
)
from frontier.execution_time_predictor.measurement_input_paths import (
    resolve_measurement_input_paths,
    substitute_input_path,
)
from frontier.types import ClusterType, MeasurementType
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

_ACTIVE_ROLES_BY_ARCH: dict[str, tuple[tuple[str | None, ClusterType], ...]] = {
    "co-location": ((None, ClusterType.MONOLITHIC),),
    "pd-disaggregation": (
        ("prefill", ClusterType.PREFILL),
        ("decode", ClusterType.DECODE),
    ),
    "pd-af-disaggregation": (
        ("prefill", ClusterType.PREFILL),
        ("decode_attn", ClusterType.DECODE_ATTN),
        ("decode_ffn", ClusterType.DECODE_FFN),
    ),
}
_DEFAULT_MODEL_NAME = "meta-llama/Llama-2-7b-hf"
_DEFAULT_DEVICE = "a100"
_DEFAULT_NETWORK_DEVICE = "a100_pairwise_nvlink"
_PREDICTOR_PATH_ATTRS = (
    "linear_op_input_file",
    "mlp_input_file",
    "atten_input_file",
    "moe_input_file",
    "linear_op_kernel_only_input_file",
    "atten_kernel_only_input_file",
    "moe_kernel_only_input_file",
    "all_reduce_input_file",
    "send_recv_input_file",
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


def _resolve_repo_path(raw_path: str, repo_root: Path) -> tuple[Path, str]:
    p = Path(raw_path)
    resolved = p if p.is_absolute() else (repo_root / p).resolve()
    try:
        display = str(resolved.relative_to(repo_root.resolve()))
    except ValueError:
        display = str(p)
    return resolved, display


def _is_moe_model(model_name: str, experts: str = "") -> bool:
    if _as_int(experts, 1) > 1:
        return True
    if model_name:
        try:
            from frontier.config.model_config import BaseModelConfig

            cfg = BaseModelConfig.create_from_name(model_name)
            return bool(getattr(cfg, "is_moe", False))
        except Exception:
            pass
    return False


def effective_predictor(params: dict[str, Any]) -> str:
    """Resolve the actual predictor after applying the selected algorithm's dummy flag."""
    key = "execution_time_predictor_config_type"
    name = str(params.get(key) or get_studio_schema()["fields"][key]["default"]).strip().lower()
    dummy_key = f"{name}_execution_time_predictor_config_enable_dummy_mode"
    if name != "roofline" and _as_bool(params.get(dummy_key)):
        return "dummy"
    return name


def _check_profiling_files(
    params: dict[str, Any],
    repo_root: Path,
    *,
    vllm_spec: Any = None,
) -> list[dict[str, Any]]:
    predictor_type = effective_predictor(params)

    sys_arch = str(params.get("sys_arch") or "co-location").strip().lower()
    roles = _ACTIVE_ROLES_BY_ARCH.get(sys_arch, _ACTIVE_ROLES_BY_ARCH["co-location"])

    def replica_field(role: str | None, name: str, default: str = "") -> str:
        prefixes = (
            _PD_AF_REPLICA_PREFIXES if role is None
            else (f"cluster_config_{role}_replica_config_", "replica_config_")
        )
        return _first_nonempty(params, tuple(p + name for p in prefixes)) or default

    if predictor_type == "roofline":
        checks = []
        devices = {replica_field(role, "device", _DEFAULT_DEVICE).lower() for role, _ in roles}
        for device in sorted(devices):
            try:
                sku = BaseDeviceSKUConfig.create_from_type_string(device)
                available = bool(sku.peak_arithmetic_tflops and sku.memory_bandwidth_gb_per_s)
            except ValueError:
                available = False
            checks.append({
                "kind": "roofline",
                "path": f"{device} device peak rates",
                "exists": available,
                "note": (
                    "Roofline uses device peak rates without compute profiling tables."
                    if available else f"Roofline needs peak compute rates and memory bandwidth for {device}."
                ),
            })
        return checks

    if predictor_type == "dummy":
        return [
            {
                "kind": "dummy_mode",
                "path": "dummy execution-time predictor",
                "exists": True,
                "note": "Dummy execution-time mode active; measured profiling CSVs are not required.",
            }
        ]

    if vllm_spec is None:
        return []

    prefix = f"{predictor_type}_execution_time_predictor_config_"
    pred_kwargs: dict[str, Any] = {}
    for attr in _PREDICTOR_PATH_ATTRS:
        val = params.get(f"{prefix}{attr}")
        if val is not None and str(val).strip():
            pred_kwargs[attr] = str(val).strip()
    pred_cfg = TrainedPredictorConfig(**pred_kwargs)

    use_kernel_only = (
        _as_bool(params.get("use_cuda_graph"), default=False)
        or str(params.get("decode_cuda_graph_mode") or "none").strip().lower() != "none"
    )
    measurement_types = (
        (MeasurementType.CUDA_EVENT, MeasurementType.KERNEL_ONLY)
        if use_kernel_only
        else (MeasurementType.CUDA_EVENT,)
    )

    default_network_dir = f"{vllm_spec.profiling_data_root}/network"
    vidur_dir = _first_nonempty(params, ("vidur_cc_backend_config_profiling_data_dir",))
    vidur_all_reduce = _first_nonempty(params, ("vidur_cc_backend_config_all_reduce_input_file",))
    vidur_send_recv = _first_nonempty(params, ("vidur_cc_backend_config_send_recv_input_file",))
    measured_dir = (
        _first_nonempty(params, ("measured_cc_backend_config_profiling_data_dir",))
        or default_network_dir
    )
    measured_summary = (
        _first_nonempty(params, ("measured_cc_backend_config_summary_csv_path",))
        or "{profiling_data_dir}/{NETWORK_DEVICE}/summary.csv"
    )

    checks: list[dict[str, Any]] = []
    seen_checks: set[tuple[str, str]] = set()

    def _add_check(kind: str, raw_path: str, label: str) -> None:
        if not raw_path:
            return
        resolved, display = _resolve_repo_path(raw_path, repo_root)
        check_key = (kind, display)
        if check_key in seen_checks:
            return
        seen_checks.add(check_key)
        exists = resolved.is_file()
        checks.append(
            {
                "kind": kind,
                "path": display,
                "exists": exists,
                "note": f"Found {label} ({vllm_spec.label})" if exists else f"Missing {label} ({vllm_spec.label})",
            }
        )

    for role, cluster_type in roles:
        if role is None:
            cc_keys = ("cc_backend_config_type", "cluster_config_cc_backend_config_type")
        else:
            cc_keys = (
                f"cluster_config_{role}_cc_backend_config_type",
                "cc_backend_config_type",
                "cluster_config_cc_backend_config_type",
            )

        model = replica_field(role, "model_name", _DEFAULT_MODEL_NAME)
        role_args = dict(
            device=replica_field(role, "device", _DEFAULT_DEVICE).lower(),
            model=model,
            network_device=replica_field(role, "network_device", _DEFAULT_NETWORK_DEVICE).lower(),
            cluster_type=cluster_type,
            vllm_spec=vllm_spec,
        )
        is_moe = cluster_type != ClusterType.DECODE_ATTN and _is_moe_model(
            model, replica_field(role, "total_expert_num")
        )
        for mt in measurement_types:
            paths = resolve_measurement_input_paths(pred_cfg, mt, **role_args)
            suffix_label = mt.value.lower()
            _add_check("compute", paths.compute, f"compute linear_op table [{suffix_label}]")
            if cluster_type != ClusterType.DECODE_FFN:
                _add_check("compute", paths.attention, f"compute attention table [{suffix_label}]")
            if is_moe:
                _add_check("compute", paths.moe, f"compute MoE table [{suffix_label}]")

        def cc_path(template: str, directory: str) -> str:
            return substitute_input_path(
                template.replace("{profiling_data_dir}", directory), **role_args
            )

        cc_backend = _first_nonempty(params, cc_keys).lower()
        if cc_backend == "vidur":
            net = resolve_measurement_input_paths(pred_cfg, MeasurementType.CUDA_EVENT, **role_args)
            for op, template, configured in (
                ("all_reduce", vidur_all_reduce, net.all_reduce),
                ("send_recv", vidur_send_recv, net.send_recv),
            ):
                path = configured
                if vidur_dir or template:
                    path = cc_path(
                        template or f"{{profiling_data_dir}}/{{NETWORK_DEVICE}}/{op}.csv",
                        vidur_dir or default_network_dir,
                    )
                _add_check("network", path, f"network {op} table")
        elif cc_backend == "measured":
            _add_check("network", cc_path(measured_summary, measured_dir), "measured collective summary table")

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

    roles_for_moe = _ACTIVE_ROLES_BY_ARCH.get(sys_arch, _ACTIVE_ROLES_BY_ARCH["co-location"])
    model_experts = next(
        (
            experts
            for role, cluster_type in roles_for_moe
            if cluster_type != ClusterType.DECODE_ATTN
            for experts in (
                _first_nonempty(
                    params,
                    (
                        *(
                            (f"cluster_config_{role}_replica_config_total_expert_num",)
                            if role
                            else ()
                        ),
                        "replica_config_total_expert_num",
                    ),
                ),
            )
            if _as_int(experts, 1) > 1
        ),
        "",
    )
    model_is_moe = _is_moe_model(
        str(params.get("replica_config_model_name") or _DEFAULT_MODEL_NAME),
        model_experts,
    )
    active_roles = {role for role, _ in _ACTIVE_ROLES_BY_ARCH.get(sys_arch, ())}
    replica_roles = dict.fromkeys(role for roles in _ACTIVE_ROLES_BY_ARCH.values() for role, _ in roles)
    for role in replica_roles:
        key = f"cluster_config_{role}_cluster_num_replicas" if role else "cluster_config_num_replicas"
        if params.get(key) is None:
            continue
        if role not in active_roles:
            if role is not None:
                errors.append({"code": "INACTIVE_ROLE", "field": key,
                               "message": f"{key} cannot be set for {sys_arch}."})
        elif _as_int(params[key], 0) < 1:
            errors.append({"code": "REPLICA_COUNT", "field": key,
                           "message": f"{key} must be a positive integer."})

    def lock_field(key: str, required: int | str, reason: str) -> None:
        locks[key] = {"value": required, "reason": reason}
        if params.get(key) is not None and str(params[key]) != str(required):
            errors.append({"code": "FIXED_TOPOLOGY", "field": key, "message": reason})

    if sys_arch == "pd-disaggregation" and not model_is_moe:
        lock_field("replica_config_attn_dp", 1, "Dense PDD requires Attention DP = 1.")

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
        for role in ("decode_attn", "decode_ffn"):
            lock_field(f"cluster_config_{role}_replica_config_num_pipeline_stages", 1,
                       f"PD-AF requires PP = 1 for {role.upper()}.")
        lock_field("replica_config_attn_dp", 1, "PD-AF requires Attention DP = 1.")
        lock_field("cluster_scheduler_config_type", "round_robin",
                   "PD-AF requires the round_robin cluster scheduler.")
        size_key = "cluster_config_decode_attn_micro_batch_size"
        size = params.get(size_key)
        if size is None:
            size = params.get("cluster_config_decode_attn_replica_scheduler_config_batch_size_cap")
        scheduler = params.get("cluster_config_decode_attn_replica_scheduler_config_type")
        if scheduler is None:
            scheduler = params.get("replica_scheduler_config_type")
        if (scheduler == "vllm_v1" or size is not None) and _as_int(size, 0) < 1:
            errors.append({"code": "DECODE_ATTN_MICRO_BATCH_SIZE", "field": size_key,
                           "message": "Set a positive Decode-Attn microbatch size."})
        if attn_mb != ffn_mb:
            errors.append({"code": "AF_MICRO_BATCH_MISMATCH",
                           "field": "cluster_config_decode_attn_af_pipeline_num_micro_batch",
                           "message": "Decode-Attn and Decode-FFN require equal microbatch counts."})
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
        if total_experts <= 1 and not model_is_moe:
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

    # 10. Validate vllm_version and check versioned profiling files
    raw_vllm_version = str(params.get("vllm_version") or DEFAULT_VLLM_VERSION).strip()
    vllm_spec = None
    try:
        vllm_spec = get_vllm_simulator_spec(raw_vllm_version)
    except ValueError as exc:
        errors.append(
            {
                "code": "INVALID_VLLM_VERSION",
                "field": "vllm_version",
                "message": str(exc),
            }
        )

    profiling_files = _check_profiling_files(params, repo_root, vllm_spec=vllm_spec)
    for check in profiling_files:
        if check["kind"] == "roofline" and not check["exists"]:
            warnings.append({
                "code": "MISSING_ROOFLINE_RATES",
                "field": "execution_time_predictor_config_type",
                "message": check["note"] + " Choose a supported device or a different predictor.",
            })
    if any(not f["exists"] and f["kind"] == "compute" for f in profiling_files):
        warnings.append(
            {
                "code": "MISSING_COMPUTE_PROFILES",
                "field": "execution_time_predictor_config_type",
                "message": "Learned prediction needs matching compute profiles. Collect them or select Roofline or Dummy.",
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
        "model_is_moe": model_is_moe,
        "locks": locks,
        "profiling_files": profiling_files,
        "cli_args": cli_args,
        "cli_command": cli_command,
    }
