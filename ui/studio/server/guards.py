"""Pre-launch release_guards.py invariant validator and profiling CSV auto-resolution check."""

from __future__ import annotations

import math
import os
import re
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
    UNSET,
    get_vllm_simulator_spec,
)
from frontier.execution_time_predictor.measurement_input_paths import (
    resolve_measurement_input_paths,
    substitute_input_path,
)
from frontier.types import ClusterType, MeasurementType
from frontier.utils.output_paths import validate_output_filename, validate_run_id
from ui.studio.server.path_safety import (
    resolve_contained_path,
    validate_safe_filename_token,
)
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

FORBIDDEN_OVERRIDE_FIELDS: frozenset[str] = frozenset(
    {
        "enable_sequential_checkpoint_observer",
        "sequential_checkpoint_raw_snapshot_path",
        "sequential_checkpoint_expected_session_ids_file",
        "cluster_event_log_dir",
        "metrics_config_cache_dir",
        "collective_sim_cc_backend_config_runner_out_dir",
        "collective_sim_cc_backend_config_runner_build",
    }
)

_FORBIDDEN_OVERRIDE_SUFFIXES = (
    "_cache_dir",
    "_repo_root",
    "_runner_out_dir",
    "_runner_build",
    "_binary_path",
    "_script_path",
    "_executable",
    "_binary",
)

_OUTPUT_FILENAME_FIELDS: frozenset[str] = frozenset(
    {
        "performance_profiling_output_file",
        "metrics_config_trace_output_file",
        "metrics_config_metrics_ground_truth_trace_file",
    }
)

_INPUT_PATH_SUFFIXES = (
    "_input_file",
    "_trace_file",
    "_profile_file",
    "_nixl_read_profile",
    "_calibration_file",
    "_config_file",
    "_profiling_data_dir",
    "_summary_csv_path",
    "_trace_path",
    "_snapshot_path",
    "_report_path",
    "_runtime_path",
    "_output_dir",
)

_TEMPLATE_VAR_RE = re.compile(r"\{[A-Za-z0-9_]+\}")
_NIXL_ALLOWED_PLACEHOLDERS = frozenset({"VLLM_VERSION", "NETWORK_DEVICE", "MODEL", "DEVICE"})


def is_forbidden_override_field(key: str) -> bool:
    """Return True if ``key`` is a server-managed write/cache/build/checkpoint field."""
    return key in FORBIDDEN_OVERRIDE_FIELDS or key.endswith(_FORBIDDEN_OVERRIDE_SUFFIXES)


def is_input_path_field(key: str) -> bool:
    """Return True if ``key`` carries a filesystem path that must stay under ``repo_root``."""
    if is_forbidden_override_field(key) or key in _OUTPUT_FILENAME_FIELDS:
        return False
    return key.endswith(_INPUT_PATH_SUFFIXES)


def _is_flag_like_string(val: Any) -> bool:
    return isinstance(val, str) and val.lstrip().startswith("-")


def _as_bool(val: Any, default: bool = False) -> bool:
    if val is None or val == "":
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in {"1", "true", "yes", "on"}
    return bool(val)


def _as_int(val: Any, default: int) -> int:
    if val is None or val == "" or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _first_nonempty(params: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        raw = params.get(key)
        if raw is None or isinstance(raw, (list, tuple, dict, bool)):
            continue
        text = str(raw).strip()
        if text:
            return text
    return ""


def _resolve_repo_path_contained(raw_path: str, repo_root: Path) -> tuple[Path, str]:
    """Resolve ``raw_path`` strictly inside ``repo_root`` without probing outside it."""
    resolved = resolve_contained_path(raw_path, repo_root)
    rel = str(resolved.relative_to(repo_root.resolve()))
    return resolved, rel


def _validate_template_path_contained(raw_path: str, repo_root: Path) -> tuple[Path, str]:
    """Validate a raw path or template path (e.g. ``{VLLM_VERSION}``) stays in ``repo_root``."""
    if "\x00" in raw_path:
        raise ValueError("Path contains NUL byte.")
    substituted = _TEMPLATE_VAR_RE.sub("placeholder", raw_path.strip())
    if any(part == ".." for part in Path(substituted).parts):
        raise ValueError("Path traversal ('..') is not allowed.")
    return _resolve_repo_path_contained(substituted, repo_root)


def _is_moe_model(model_name: str, experts: str = "") -> bool | None:
    """Return True for MoE, False for known dense models, or None if unresolved."""
    if _as_int(experts, 1) > 1:
        return True
    if model_name:
        try:
            from frontier.config.model_config import BaseModelConfig

            cfg = BaseModelConfig.create_from_name(model_name)
            return bool(getattr(cfg, "is_moe", False))
        except Exception:
            return None
    return None


def effective_predictor(params: dict[str, Any]) -> str:
    """Resolve the actual predictor after applying the selected algorithm's dummy flag."""
    key = "execution_time_predictor_config_type"
    raw = params.get(key)
    default_name = get_studio_schema()["fields"][key]["default"]
    name = (
        str(raw).strip().lower()
        if isinstance(raw, str) and raw.strip()
        else str(default_name).strip().lower()
    )
    dummy_key = f"{name}_execution_time_predictor_config_enable_dummy_mode"
    if name != "roofline" and _as_bool(params.get(dummy_key)):
        return "dummy"
    return name


def _get_model_architecture_profile_id(model_name: str) -> str | None:
    if not model_name:
        return None
    try:
        from frontier.config.model_config import BaseModelConfig

        cfg = BaseModelConfig.create_from_name(model_name)
        return cfg.get_model_architecture_profile().profile_id
    except Exception:
        return None


def _check_profiling_and_cc_preflight(
    params: dict[str, Any],
    repo_root: Path,
    *,
    vllm_spec: Any = None,
    resolved_cuda_graph_mode: str = "none",
) -> tuple[list[dict[str, Any]], list[dict[str, str]], list[dict[str, str]]]:
    """Run compute profiling checks and CC backend preflight independently."""
    predictor_type = effective_predictor(params)
    raw_arch = params.get("sys_arch")
    sys_arch = (
        raw_arch.strip().lower()
        if isinstance(raw_arch, str) and raw_arch.strip()
        else "co-location"
    )
    roles = _ACTIVE_ROLES_BY_ARCH.get(sys_arch, _ACTIVE_ROLES_BY_ARCH["co-location"])

    def replica_field(role: str | None, name: str, default: str = "") -> str:
        prefixes = (
            _PD_AF_REPLICA_PREFIXES
            if role is None
            else (f"cluster_config_{role}_replica_config_", "replica_config_")
        )
        return _first_nonempty(params, tuple(p + name for p in prefixes)) or default

    checks: list[dict[str, Any]] = []
    extra_errors: list[dict[str, str]] = []
    extra_warnings: list[dict[str, str]] = []
    seen_checks: set[tuple[str, str]] = set()
    seen_warn_codes: set[tuple[str, str]] = set()
    seen_err_keys: set[tuple[str, str, str]] = set()

    def _add_error(code: str, field: str, message: str) -> None:
        key = (code, field, message)
        if key not in seen_err_keys:
            seen_err_keys.add(key)
            extra_errors.append({"code": code, "field": field, "message": message})

    def _add_warning(code: str, field: str, message: str) -> None:
        key = (code, field)
        if key not in seen_warn_codes:
            seen_warn_codes.add(key)
            extra_warnings.append({"code": code, "field": field, "message": message})

    def _add_file_check(kind: str, raw_path: str, label: str, field: str) -> bool:
        if not raw_path:
            return True
        try:
            resolved, display = _resolve_repo_path_contained(raw_path, repo_root)
        except ValueError as exc:
            _add_error("PATH_OUTSIDE_REPO", field, f"{label}: {exc}")
            return False
        check_key = (kind, display)
        if check_key in seen_checks:
            return True
        seen_checks.add(check_key)
        try:
            exists = resolved.is_file()
        except OSError as exc:
            _add_error("INVALID_PATH", field, f"{label}: {exc.strerror or exc}")
            return False
        version_suffix = f" ({vllm_spec.label})" if vllm_spec is not None else ""
        checks.append(
            {
                "kind": kind,
                "path": display,
                "exists": exists,
                "note": f"Found {label}{version_suffix}" if exists else f"Missing {label}{version_suffix}",
            }
        )
        return exists

    # --- Compute predictor checks ---
    if predictor_type == "roofline":
        devices = {replica_field(role, "device", _DEFAULT_DEVICE).lower() for role, _ in roles}
        for device in sorted(devices):
            try:
                sku = BaseDeviceSKUConfig.create_from_type_string(device)
                available = bool(sku.peak_arithmetic_tflops and sku.memory_bandwidth_gb_per_s)
            except ValueError:
                available = False
            checks.append(
                {
                    "kind": "roofline",
                    "path": f"{device} device peak rates",
                    "exists": available,
                    "note": (
                        "Roofline uses device peak rates without compute profiling tables."
                        if available
                        else f"Roofline needs peak compute rates and memory bandwidth for {device}."
                    ),
                }
            )
    elif predictor_type == "dummy":
        checks.append(
            {
                "kind": "dummy_mode",
                "path": "dummy execution-time predictor",
                "exists": True,
                "note": "Dummy execution-time mode active; measured profiling CSVs are not required.",
            }
        )
    elif vllm_spec is not None:
        prefix = f"{predictor_type}_execution_time_predictor_config_"
        pred_kwargs: dict[str, Any] = {}
        for attr in _PREDICTOR_PATH_ATTRS:
            val = params.get(f"{prefix}{attr}")
            if isinstance(val, str) and val.strip():
                pred_kwargs[attr] = val.strip()
        pred_cfg = TrainedPredictorConfig(**pred_kwargs)

        use_kernel_only = (
            _as_bool(params.get("use_cuda_graph"), default=False)
            or resolved_cuda_graph_mode != "none"
        )
        measurement_types = (
            (MeasurementType.CUDA_EVENT, MeasurementType.KERNEL_ONLY)
            if use_kernel_only
            else (MeasurementType.CUDA_EVENT,)
        )

        for role, cluster_type in roles:
            model = replica_field(role, "model_name", _DEFAULT_MODEL_NAME)
            role_args = dict(
                device=replica_field(role, "device", _DEFAULT_DEVICE).lower(),
                model=model,
                network_device=replica_field(role, "network_device", _DEFAULT_NETWORK_DEVICE).lower(),
                cluster_type=cluster_type,
                vllm_spec=vllm_spec,
            )
            is_moe = cluster_type != ClusterType.DECODE_ATTN and (
                _is_moe_model(model, replica_field(role, "total_expert_num")) is True
            )
            field_ref = (
                f"cluster_config_{role}_replica_config_model_name"
                if role
                else "replica_config_model_name"
            )
            for mt in measurement_types:
                try:
                    paths = resolve_measurement_input_paths(pred_cfg, mt, **role_args)
                except ValueError as exc:
                    _add_error("INVALID_PATH", field_ref, str(exc))
                    continue
                suffix_label = mt.value.lower()
                _add_file_check("compute", paths.compute, f"compute linear_op table [{suffix_label}]", field_ref)
                if cluster_type != ClusterType.DECODE_FFN:
                    _add_file_check("compute", paths.attention, f"compute attention table [{suffix_label}]", field_ref)
                if is_moe:
                    _add_file_check("compute", paths.moe, f"compute MoE table [{suffix_label}]", field_ref)

    # --- Communication backend preflight (runs independently of dummy/roofline compute mode) ---
    schema_fields = get_studio_schema()["fields"]
    default_network_dir = (
        f"{vllm_spec.profiling_data_root}/network"
        if vllm_spec is not None
        else "data/profiling/vllm/v0.10.2/network"
    )
    default_cc_backend = str(
        schema_fields["cc_backend_config_type"]["default"] or "astra_sim_analytical"
    ).strip().lower()
    # Mirror frontier/config/cluster_role_config.py:_shared_cc_backend_fields:
    # every role CC backend inherits profiling_data_dir from the active base CC backend.
    base_cc_backend = (
        _first_nonempty(params, ("cc_backend_config_type", "cluster_config_cc_backend_config_type"))
        or default_cc_backend
    ).lower()
    base_explicit_profiling_dir = _first_nonempty(
        params, (f"{base_cc_backend}_cc_backend_config_profiling_data_dir",)
    )
    inherited_profiling_dir = base_explicit_profiling_dir or default_network_dir

    vidur_all_reduce = _first_nonempty(params, ("vidur_cc_backend_config_all_reduce_input_file",))
    vidur_send_recv = _first_nonempty(params, ("vidur_cc_backend_config_send_recv_input_file",))
    measured_summary = (
        _first_nonempty(params, ("measured_cc_backend_config_summary_csv_path",))
        or "{profiling_data_dir}/{NETWORK_DEVICE}/summary.csv"
    )
    csim_price_source = (
        _first_nonempty(params, ("collective_sim_cc_backend_config_single_server_price_source",))
        or str(
            schema_fields.get(
                "collective_sim_cc_backend_config_single_server_price_source", {}
            ).get("default")
            or "htsim"
        )
    ).strip().lower()
    csim_summary = (
        _first_nonempty(params, ("collective_sim_cc_backend_config_summary_csv_path",))
        or str(
            schema_fields.get(
                "collective_sim_cc_backend_config_summary_csv_path", {}
            ).get("default")
            or "{profiling_data_dir}/{NETWORK_DEVICE}/summary.csv"
        )
    )

    for role, cluster_type in roles:
        if role is None:
            cc_keys = ("cc_backend_config_type", "cluster_config_cc_backend_config_type")
            cc_field = "cc_backend_config_type"
        else:
            cc_keys = (
                f"cluster_config_{role}_cc_backend_config_type",
                "cc_backend_config_type",
                "cluster_config_cc_backend_config_type",
            )
            cc_field = (
                f"cluster_config_{role}_cc_backend_config_type"
                if _first_nonempty(params, (f"cluster_config_{role}_cc_backend_config_type",))
                else "cc_backend_config_type"
            )

        cc_backend = (_first_nonempty(params, cc_keys) or default_cc_backend).lower()
        device = replica_field(role, "device", _DEFAULT_DEVICE).lower()
        network_device = replica_field(role, "network_device", _DEFAULT_NETWORK_DEVICE).lower()
        model = replica_field(role, "model_name", _DEFAULT_MODEL_NAME)
        role_label = role or "co-location"

        role_args = dict(
            device=device,
            model=model,
            network_device=network_device,
            cluster_type=cluster_type,
            vllm_spec=vllm_spec,
        )

        def cc_path(
            template: str,
            directory: str,
            field: str,
            _role_args: dict[str, Any] = role_args,
        ) -> str | None:
            try:
                return substitute_input_path(
                    template.replace("{profiling_data_dir}", directory), **_role_args
                )
            except ValueError as exc:
                _add_error("INVALID_PATH", field, str(exc))
                return None

        if cc_backend == "collective_sim":
            htsim_rel = "frontier/cc_backend/backends/collective-sim/sim/datacenter/htsim_ndp"
            htsim_exists = _add_file_check(
                "network", htsim_rel, "collective_sim htsim_ndp binary", cc_field
            )
            if not htsim_exists:
                _add_warning(
                    "COLLECTIVE_SIM_BINARY_MISSING",
                    cc_field,
                    "collective_sim selected but htsim_ndp binary is not built locally.",
                )
            # CollectiveSim inherits single_server_price_source/summary_csv_path from base
            # CollectiveSimCCBackendConfig when base_cc_backend == "collective_sim".
            if (
                base_cc_backend == "collective_sim"
                and csim_price_source == "measured"
                and vllm_spec is not None
            ):
                resolved_csim_summary = cc_path(
                    csim_summary,
                    inherited_profiling_dir,
                    "collective_sim_cc_backend_config_summary_csv_path",
                )
                if resolved_csim_summary is not None and not _add_file_check(
                    "network",
                    resolved_csim_summary,
                    "collective_sim measured single-server summary table",
                    "collective_sim_cc_backend_config_summary_csv_path",
                ):
                    _add_warning(
                        "MISSING_NETWORK_PROFILES",
                        "collective_sim_cc_backend_config_summary_csv_path",
                        f"Missing collective_sim measured summary table for {role_label} ({network_device}).",
                    )
        elif cc_backend == "simai":
            if device != "h800" or network_device != "h800_dgx":
                _add_error(
                    "SIMAI_HARDWARE_UNSUPPORTED",
                    cc_field,
                    f"SimAI ({role_label}) requires device='h800' and network_device='h800_dgx' "
                    f"(got device={device!r}, network_device={network_device!r}).",
                )
            pp = _as_int(replica_field(role, "num_pipeline_stages"), 1)
            attn_tp = _as_int(replica_field(role, "attn_tensor_parallel_size"), 1)
            attn_dp = _as_int(replica_field(role, "attn_dp"), 1)
            moe_tp = _as_int(replica_field(role, "moe_tensor_parallel_size"), 1)
            moe_ep = _as_int(replica_field(role, "moe_expert_parallel_size"), 1)
            per_replica_gpus = pp * (
                moe_tp * moe_ep if cluster_type == ClusterType.DECODE_FFN else max(attn_tp * attn_dp, moe_tp * moe_ep)
            )
            if per_replica_gpus > 8:
                _add_error(
                    "SIMAI_HARDWARE_UNSUPPORTED",
                    cc_field,
                    f"SimAI ({role_label}) requires at most 8 GPUs per replica (single H800 node), "
                    f"got {per_replica_gpus}.",
                )
            simai_rel = "frontier/cc_backend/backends/simai/bin/SimAI_simulator"
            simai_bin = repo_root / simai_rel
            simai_ok = False
            try:
                resolved_simai, display_simai = _resolve_repo_path_contained(simai_rel, repo_root)
                simai_ok = resolved_simai.is_file() and os.access(resolved_simai, os.X_OK)
                check_key = ("network", display_simai)
                if check_key not in seen_checks:
                    seen_checks.add(check_key)
                    checks.append(
                        {
                            "kind": "network",
                            "path": display_simai,
                            "exists": simai_ok,
                            "note": (
                                "Found executable SimAI_simulator binary"
                                if simai_ok
                                else "Missing executable SimAI_simulator binary (build frontier/cc_backend/backends/simai)."
                            ),
                        }
                    )
            except (ValueError, OSError):
                simai_ok = False
            if not simai_ok:
                _add_warning(
                    "SIMAI_BINARY_MISSING",
                    cc_field,
                    f"simai selected for {role_label} but executable SimAI_simulator binary is missing at {simai_bin.relative_to(repo_root)}.",
                )
        elif cc_backend in {"vidur", "measured"} and vllm_spec is not None:
            if cc_backend == "vidur":
                pred_cfg = TrainedPredictorConfig()
                try:
                    net = resolve_measurement_input_paths(pred_cfg, MeasurementType.CUDA_EVENT, **role_args)
                except ValueError as exc:
                    _add_error("INVALID_PATH", cc_field, str(exc))
                    continue
                use_base_vidur = base_cc_backend == "vidur"
                for op, template, configured in (
                    ("all_reduce", vidur_all_reduce if use_base_vidur else "", net.all_reduce),
                    ("send_recv", vidur_send_recv if use_base_vidur else "", net.send_recv),
                ):
                    path: str | None = configured
                    if base_explicit_profiling_dir or template:
                        path = cc_path(
                            template or f"{{profiling_data_dir}}/{{NETWORK_DEVICE}}/{op}.csv",
                            inherited_profiling_dir,
                            cc_field,
                        )
                    if path is not None and not _add_file_check("network", path, f"network {op} table", cc_field):
                        _add_warning(
                            "MISSING_NETWORK_PROFILES",
                            cc_field,
                            f"Missing vidur network {op} table for {role_label} ({network_device}).",
                        )
            elif cc_backend == "measured":
                effective_summary = (
                    measured_summary
                    if base_cc_backend == "measured"
                    else "{profiling_data_dir}/{NETWORK_DEVICE}/summary.csv"
                )
                resolved_measured = cc_path(effective_summary, inherited_profiling_dir, cc_field)
                if resolved_measured is not None and not _add_file_check(
                    "network",
                    resolved_measured,
                    "measured collective summary table",
                    cc_field,
                ):
                    _add_warning(
                        "MISSING_NETWORK_PROFILES",
                        cc_field,
                        f"Missing measured collective summary table for {role_label} ({network_device}).",
                    )

    # --- Measured NIXL KV cache transfer profile preflight (disaggregated modes) ---
    if sys_arch != "co-location" and vllm_spec is not None:
        kv_transfer_type = (
            _first_nonempty(params, ("kv_cache_transfer_config_type",))
            or str(schema_fields.get("kv_cache_transfer_config_type", {}).get("default") or "analytical")
        ).strip().lower()
        if kv_transfer_type == "measured":
            nixl_field = "measured_kv_cache_transfer_config_nixl_read_profile"
            nixl_tmpl = _first_nonempty(params, (nixl_field,)) or str(
                schema_fields.get(nixl_field, {}).get("default") or ""
            )
            if nixl_tmpl:
                unsupported = sorted(
                    {
                        m.strip("{}")
                        for m in _TEMPLATE_VAR_RE.findall(nixl_tmpl)
                        if m.strip("{}") not in _NIXL_ALLOWED_PLACEHOLDERS
                    }
                )
                if unsupported:
                    _add_error(
                        "INVALID_PATH",
                        nixl_field,
                        f"Unsupported template placeholder(s) in {nixl_field}: {', '.join(unsupported)}; "
                        f"allowed: {', '.join(sorted(_NIXL_ALLOWED_PLACEHOLDERS))}.",
                    )
                else:
                    prefill_device = replica_field("prefill", "device", _DEFAULT_DEVICE).lower()
                    prefill_model = replica_field("prefill", "model_name", _DEFAULT_MODEL_NAME)
                    prefill_net = replica_field("prefill", "network_device", _DEFAULT_NETWORK_DEVICE).lower()
                    try:
                        nixl_path = substitute_input_path(
                            nixl_tmpl,
                            device=prefill_device,
                            model=prefill_model,
                            network_device=prefill_net,
                            vllm_spec=vllm_spec,
                        )
                    except ValueError as exc:
                        _add_error("INVALID_PATH", nixl_field, str(exc))
                        nixl_path = ""
                    if nixl_path and not _add_file_check(
                        "network", nixl_path, "measured NIXL KV read profile", nixl_field
                    ):
                        _add_warning(
                            "MISSING_NETWORK_PROFILES",
                            nixl_field,
                            f"Missing measured NIXL KV read profile for {prefill_model} ({prefill_net}).",
                        )

    return checks, extra_errors, extra_warnings


def validate_config(params: dict[str, Any], repo_root: Path) -> dict[str, Any]:
    """Validate Studio config against release_guards.py and Frontier CLI invariants."""
    errors: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    locks: dict[str, dict[str, Any]] = {}

    schema_fields = get_studio_schema()["fields"]

    # 0. Schema field existence, forbidden override checks, strict type/choice checks, and path containment
    safe_params: dict[str, Any] = {}
    for key in sorted(params.keys()):
        val = params[key]
        if key not in schema_fields:
            errors.append(
                {
                    "code": "UNKNOWN_CONFIG_FIELD",
                    "field": key,
                    "message": f"Unknown Frontier configuration field: '{key}'.",
                }
            )
            continue

        meta = schema_fields[key]
        field_type = meta.get("type")

        # Forbidden server-managed write/cache/build/checkpoint/repo/binary fields (P0-1)
        if is_forbidden_override_field(key):
            if field_type == "boolean":
                if val not in (None, "", False):
                    errors.append(
                        {
                            "code": "FORBIDDEN_CONFIG_OVERRIDE",
                            "field": key,
                            "message": f"HTTP override of server-managed field '{key}' is not allowed.",
                        }
                    )
                    continue
            elif val not in (None, ""):
                errors.append(
                    {
                        "code": "FORBIDDEN_CONFIG_OVERRIDE",
                        "field": key,
                        "message": f"HTTP override of server-managed field '{key}' is not allowed.",
                    }
                )
                continue

        if val is None or val == "":
            continue

        # Strict type validation (P0-2 & P1-9(g))
        type_ok = True
        if field_type == "boolean":
            if not isinstance(val, bool):
                type_ok = False
                errors.append(
                    {
                        "code": "INVALID_CONFIG_TYPE",
                        "field": key,
                        "message": f"Field '{key}' expects a boolean, got {type(val).__name__}.",
                    }
                )
        elif field_type == "integer":
            if isinstance(val, bool) or not isinstance(val, int):
                type_ok = False
                errors.append(
                    {
                        "code": "INVALID_CONFIG_TYPE",
                        "field": key,
                        "message": f"Field '{key}' expects an integer, got {type(val).__name__}.",
                    }
                )
        elif field_type == "number":
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                type_ok = False
                errors.append(
                    {
                        "code": "INVALID_CONFIG_TYPE",
                        "field": key,
                        "message": f"Field '{key}' expects a finite number, got {val!r}.",
                    }
                )
        elif field_type == "array":
            if not isinstance(val, (list, tuple)):
                type_ok = False
                errors.append(
                    {
                        "code": "INVALID_CONFIG_TYPE",
                        "field": key,
                        "message": f"Field '{key}' expects an array, got {type(val).__name__}.",
                    }
                )
            else:
                item_type = meta.get("item_type")
                for item in val:
                    if isinstance(item, (list, tuple, dict)) or item is None:
                        type_ok = False
                        errors.append(
                            {
                                "code": "INVALID_CONFIG_VALUE",
                                "field": key,
                                "message": f"Field '{key}' contains invalid array item {item!r}.",
                            }
                        )
                        break
                    if item_type == "boolean" and not isinstance(item, bool):
                        type_ok = False
                        errors.append(
                            {
                                "code": "INVALID_CONFIG_TYPE",
                                "field": key,
                                "message": f"Field '{key}' expects boolean array items, got {item!r}.",
                            }
                        )
                        break
                    if item_type == "integer" and (isinstance(item, bool) or not isinstance(item, int)):
                        type_ok = False
                        errors.append(
                            {
                                "code": "INVALID_CONFIG_TYPE",
                                "field": key,
                                "message": f"Field '{key}' expects integer array items, got {item!r}.",
                            }
                        )
                        break
                    if item_type == "number" and (
                        isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item)
                    ):
                        type_ok = False
                        errors.append(
                            {
                                "code": "INVALID_CONFIG_TYPE",
                                "field": key,
                                "message": f"Field '{key}' expects finite numeric array items, got {item!r}.",
                            }
                        )
                        break
                    if item_type == "string" and not isinstance(item, str):
                        type_ok = False
                        errors.append(
                            {
                                "code": "INVALID_CONFIG_TYPE",
                                "field": key,
                                "message": f"Field '{key}' expects string array items, got {item!r}.",
                            }
                        )
                        break
                    if _is_flag_like_string(item):
                        type_ok = False
                        errors.append(
                            {
                                "code": "INVALID_CONFIG_VALUE",
                                "field": key,
                                "message": f"Field '{key}' cannot contain flag-like operand {item!r}.",
                            }
                        )
                        break
        elif field_type == "object":
            if not isinstance(val, dict):
                type_ok = False
                errors.append(
                    {
                        "code": "INVALID_CONFIG_TYPE",
                        "field": key,
                        "message": f"Field '{key}' expects a JSON object, got {type(val).__name__}.",
                    }
                )
            else:
                value_type = meta.get("value_type")
                for obj_k, obj_v in val.items():
                    if not isinstance(obj_k, str):
                        type_ok = False
                        errors.append(
                            {
                                "code": "INVALID_CONFIG_TYPE",
                                "field": key,
                                "message": f"Field '{key}' expects string object keys, got {obj_k!r}.",
                            }
                        )
                        break
                    if value_type == "boolean" and not isinstance(obj_v, bool):
                        type_ok = False
                        errors.append(
                            {
                                "code": "INVALID_CONFIG_TYPE",
                                "field": key,
                                "message": f"Field '{key}' expects boolean object values, got {obj_v!r}.",
                            }
                        )
                        break
                    if value_type == "integer" and (isinstance(obj_v, bool) or not isinstance(obj_v, int)):
                        type_ok = False
                        errors.append(
                            {
                                "code": "INVALID_CONFIG_TYPE",
                                "field": key,
                                "message": f"Field '{key}' expects integer object values, got {obj_v!r}.",
                            }
                        )
                        break
                    if value_type == "number" and (
                        isinstance(obj_v, bool) or not isinstance(obj_v, (int, float)) or not math.isfinite(obj_v)
                    ):
                        type_ok = False
                        errors.append(
                            {
                                "code": "INVALID_CONFIG_TYPE",
                                "field": key,
                                "message": f"Field '{key}' expects finite numeric object values, got {obj_v!r}.",
                            }
                        )
                        break
                    if value_type == "string" and not isinstance(obj_v, str):
                        type_ok = False
                        errors.append(
                            {
                                "code": "INVALID_CONFIG_TYPE",
                                "field": key,
                                "message": f"Field '{key}' expects string object values, got {obj_v!r}.",
                            }
                        )
                        break
                    if value_type is None and (
                        isinstance(obj_v, (list, tuple, dict))
                        or (isinstance(obj_v, float) and not math.isfinite(obj_v))
                    ):
                        type_ok = False
                        errors.append(
                            {
                                "code": "INVALID_CONFIG_VALUE",
                                "field": key,
                                "message": f"Field '{key}' contains invalid object value {obj_v!r}.",
                            }
                        )
                        break
        else:
            if not isinstance(val, str):
                type_ok = False
                errors.append(
                    {
                        "code": "INVALID_CONFIG_TYPE",
                        "field": key,
                        "message": f"Field '{key}' expects a string, got {type(val).__name__}.",
                    }
                )
            elif _is_flag_like_string(val):
                type_ok = False
                errors.append(
                    {
                        "code": "INVALID_CONFIG_VALUE",
                        "field": key,
                        "message": f"Field '{key}' cannot start with '-' ({val!r}).",
                    }
                )

        if not type_ok:
            continue

        # Choice validation (aiconfigurator gets its dedicated release guard below)
        choices = meta.get("choices")
        if choices:
            is_aiconfig = key in _CC_BACKEND_KEYS and str(val).strip().lower() == "aiconfigurator"
            if not is_aiconfig and str(val) not in {str(c) for c in choices}:
                errors.append(
                    {
                        "code": "INVALID_CHOICE",
                        "field": key,
                        "message": f"Invalid value {val!r} for '{key}'; allowed: {list(choices)}.",
                    }
                )
                continue

        # Output filename validation (basename only + NUL/255-byte checks)
        if key in _OUTPUT_FILENAME_FIELDS and isinstance(val, str):
            try:
                validate_safe_filename_token(val, key)
                validate_output_filename(val, key)
            except ValueError as exc:
                errors.append(
                    {
                        "code": "INVALID_OUTPUT_FILENAME",
                        "field": key,
                        "message": str(exc),
                    }
                )
                continue

        # Reject traversal or absolute path segments in model/device identifiers used in path templates
        if (
            key.endswith(("_model_name", "_device", "_network_device"))
            and isinstance(val, str)
            and val.strip()
        ):
            raw_id = val.strip()
            if "\x00" in raw_id or raw_id.startswith(("/", "\\")) or ".." in Path(raw_id.replace("\\", "/")).parts:
                errors.append(
                    {
                        "code": "PATH_OUTSIDE_REPO",
                        "field": key,
                        "message": f"Field '{key}' cannot contain path traversal or absolute paths.",
                    }
                )
                continue

        # Input path containment under repo_root (P0-1 & P1-1)
        if is_input_path_field(key) and isinstance(val, str) and val.strip():
            try:
                _validate_template_path_contained(val, repo_root)
            except ValueError as exc:
                errors.append(
                    {
                        "code": "PATH_OUTSIDE_REPO",
                        "field": key,
                        "message": f"Field '{key}': {exc}",
                    }
                )
                continue

        safe_params[key] = val

    raw_arch = safe_params.get("sys_arch")
    sys_arch = raw_arch.strip() if isinstance(raw_arch, str) and raw_arch.strip() else "co-location"

    # Frontier SimulationConfig defaults enable_parallel_clusters=True (P1-9(a))
    parallel_clusters = _as_bool(safe_params.get("enable_parallel_clusters"), default=True)
    vllm_v1_prefix_caching = _as_bool(
        safe_params.get("vllm_v1_scheduler_config_enable_prefix_caching"), default=False
    )
    sglang_prefix_caching = _as_bool(
        safe_params.get("sglang_scheduler_config_enable_prefix_caching"), default=False
    )
    prefix_caching = vllm_v1_prefix_caching or sglang_prefix_caching
    chunked_prefill = _as_bool(
        safe_params.get("vllm_v1_scheduler_config_enable_chunked_prefill"), default=True
    )
    long_prefill_threshold = _as_int(
        safe_params.get("vllm_v1_scheduler_config_long_prefill_token_threshold"), 0
    )
    spec_enabled = _as_bool(safe_params.get("speculative_decoding_config_enabled"), default=False)
    use_cuda_graph = _as_bool(safe_params.get("use_cuda_graph"), default=False)
    allow_spec_cg = _as_bool(
        safe_params.get("allow_spec_decode_cuda_graph_diagnostic"), default=False
    )

    # Resolve vllm_version early so version-dependent defaults (like decode_cuda_graph_mode) are exact
    raw_vllm_version = str(safe_params.get("vllm_version") or DEFAULT_VLLM_VERSION).strip()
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

    raw_cg_mode = safe_params.get("decode_cuda_graph_mode")
    explicit_cg_mode = (
        raw_cg_mode.strip().lower()
        if isinstance(raw_cg_mode, str) and raw_cg_mode.strip()
        else None
    )
    resolved_cg_mode = explicit_cg_mode or "none"
    if vllm_spec is not None:
        cg_active = not (use_cuda_graph or sys_arch == "pd-af-disaggregation")
        try:
            resolved_cg_mode = str(
                vllm_spec.resolve_setting(
                    "decode_cuda_graph_mode",
                    UNSET if explicit_cg_mode is None else explicit_cg_mode,
                    active=cg_active,
                    inactive_value="none",
                )
            )
        except ValueError as exc:
            errors.append(
                {
                    "code": "DECODE_CUDA_GRAPH_MODE_INVALID",
                    "field": "decode_cuda_graph_mode",
                    "message": str(exc),
                }
            )
            resolved_cg_mode = explicit_cg_mode or "none"

    # KV transfer connector validation (mirrors frontier/config/config.py & kv_cache_transfer_config.py)
    # MeasuredKVCacheTransferConfig.__post_init__ runs unconditionally during flat_dataclass
    # reconstruction, so an explicit non-'nixl' value on measured_kv_cache_transfer_config_kv_connector
    # is always invalid even when kv_cache_transfer_config_type == 'analytical'.
    explicit_measured_connector = _first_nonempty(
        params, ("measured_kv_cache_transfer_config_kv_connector",)
    )
    if explicit_measured_connector and explicit_measured_connector.strip().lower() != "nixl":
        errors.append(
            {
                "code": "KV_CONNECTOR_UNSUPPORTED",
                "field": "measured_kv_cache_transfer_config_kv_connector",
                "message": (
                    "Measured KV cache transfer requires kv_connector='nixl' "
                    f"(got {explicit_measured_connector!r})."
                ),
            }
        )

    kv_transfer_type = (
        _first_nonempty(safe_params, ("kv_cache_transfer_config_type",))
        or str(schema_fields["kv_cache_transfer_config_type"]["default"] or "analytical")
    ).strip().lower()
    if kv_transfer_type == "measured":
        kv_connector_field = "measured_kv_cache_transfer_config_kv_connector"
        kv_connector = (
            _first_nonempty(safe_params, (kv_connector_field,))
            or str(schema_fields[kv_connector_field]["default"] or "nixl")
        ).strip().lower()
    else:
        kv_connector_field = "analytical_kv_cache_transfer_config_kv_connector"
        kv_connector = (
            _first_nonempty(safe_params, (kv_connector_field,))
            or str(schema_fields[kv_connector_field]["default"] or "none")
        ).strip().lower()
    if kv_connector != "none" and sys_arch != "pd-disaggregation":
        errors.append(
            {
                "code": "KV_CONNECTOR_UNSUPPORTED",
                "field": kv_connector_field,
                "message": (
                    f"kv_connector={kv_connector!r} prices the KV extract of PDD prefill steps; "
                    f"sys_arch={sys_arch!r} has none."
                ),
            }
        )
    if vllm_spec is not None:
        try:
            vllm_spec.check_setting("kv_connector", kv_connector)
        except ValueError as exc:
            errors.append(
                {
                    "code": "KV_CONNECTOR_UNSUPPORTED",
                    "field": kv_connector_field,
                    "message": str(exc),
                }
            )

    roles_for_moe = _ACTIVE_ROLES_BY_ARCH.get(sys_arch, _ACTIVE_ROLES_BY_ARCH["co-location"])
    model_experts = next(
        (
            experts
            for role, cluster_type in roles_for_moe
            if cluster_type != ClusterType.DECODE_ATTN
            for experts in (
                _first_nonempty(
                    safe_params,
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
    active_model_keys = (
        "replica_config_model_name",
        *(
            f"cluster_config_{role}_replica_config_model_name"
            for role, _ in roles_for_moe
            if role is not None
        ),
    )
    nonempty_model_name = _first_nonempty(safe_params, active_model_keys)
    first_blank_model_key = next(
        (
            k
            for k in active_model_keys
            if isinstance(params.get(k), str) and params.get(k).strip() == ""
        ),
        None,
    )
    if not nonempty_model_name and first_blank_model_key is not None:
        effective_model_name = ""
        model_is_moe: bool | None = True if _as_int(model_experts, 1) > 1 else None
        errors.append(
            {
                "code": "MODEL_NAME_REQUIRED",
                "field": first_blank_model_key,
                "message": "Model name must not be empty.",
            }
        )
    else:
        effective_model_name = nonempty_model_name or _DEFAULT_MODEL_NAME
        model_is_moe = _is_moe_model(effective_model_name, model_experts)

    # Replica counts: reject inactive roles, require positive active-role counts in disaggregated modes (P1-9(b))
    active_roles = {role for role, _ in _ACTIVE_ROLES_BY_ARCH.get(sys_arch, ())}
    replica_roles = dict.fromkeys(role for roles in _ACTIVE_ROLES_BY_ARCH.values() for role, _ in roles)
    for role in replica_roles:
        key = f"cluster_config_{role}_cluster_num_replicas" if role else "cluster_config_num_replicas"
        raw_count = safe_params.get(key)
        if raw_count is None:
            if role in active_roles and role is not None:
                errors.append(
                    {
                        "code": "REPLICA_COUNT",
                        "field": key,
                        "message": f"{key} is required for {sys_arch} and must be a positive integer.",
                    }
                )
            continue
        if role not in active_roles:
            if role is not None:
                errors.append(
                    {
                        "code": "INACTIVE_ROLE",
                        "field": key,
                        "message": f"{key} cannot be set for {sys_arch}.",
                    }
                )
        elif _as_int(raw_count, 0) < 1:
            errors.append(
                {
                    "code": "REPLICA_COUNT",
                    "field": key,
                    "message": f"{key} must be a positive integer.",
                }
            )

    def lock_field(key: str, required: int | str, reason: str) -> None:
        locks[key] = {"value": required, "reason": reason}
        raw_val = params.get(key)
        if raw_val is not None and raw_val != "" and str(raw_val) != str(required):
            errors.append({"code": "FIXED_TOPOLOGY", "field": key, "message": reason})

    if sys_arch == "pd-disaggregation" and model_is_moe is False:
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
        locks["enable_thinking_mode"] = {
            "value": False,
            "reason": "Thinking Mode is not supported for pd-af-disaggregation in pre-release-v0.4.",
        }
        if _as_bool(safe_params.get("enable_thinking_mode"), default=False):
            errors.append(
                {
                    "code": "PD_AF_THINKING_MODE_UNSUPPORTED",
                    "field": "enable_thinking_mode",
                    "message": "Thinking Mode is not supported for pd-af-disaggregation in pre-release-v0.4.",
                }
            )
        if parallel_clusters:
            errors.append(
                {
                    "code": "PD_AF_DISAGGREGATION_PARALLEL_CLUSTER",
                    "field": "enable_parallel_clusters",
                    "message": PD_AF_DISAGGREGATION_PARALLEL_CLUSTER_RELEASE_ERROR,
                }
            )
        if prefix_caching:
            pc_field = (
                "vllm_v1_scheduler_config_enable_prefix_caching"
                if vllm_v1_prefix_caching
                else "sglang_scheduler_config_enable_prefix_caching"
            )
            errors.append(
                {
                    "code": "PD_AF_PREFIX_CACHING",
                    "field": pc_field,
                    "message": PD_AF_PREFIX_CACHING_RELEASE_ERROR,
                }
            )
        attn_mb = _as_int(
            safe_params.get("cluster_config_decode_attn_af_pipeline_num_micro_batch"), 0
        )
        ffn_mb = _as_int(
            safe_params.get("cluster_config_decode_ffn_af_pipeline_num_micro_batch"), 0
        )
        for role in ("decode_attn", "decode_ffn"):
            lock_field(
                f"cluster_config_{role}_replica_config_num_pipeline_stages",
                1,
                f"PD-AF requires PP = 1 for {role.upper()}.",
            )
        lock_field("replica_config_attn_dp", 1, "PD-AF requires Attention DP = 1.")
        lock_field(
            "cluster_scheduler_config_type",
            "round_robin",
            "PD-AF requires the round_robin cluster scheduler.",
        )
        size_key = "cluster_config_decode_attn_micro_batch_size"
        size = safe_params.get(size_key)
        if size is None:
            size = safe_params.get("cluster_config_decode_attn_replica_scheduler_config_batch_size_cap")
        scheduler = safe_params.get("cluster_config_decode_attn_replica_scheduler_config_type")
        if scheduler is None:
            scheduler = safe_params.get("replica_scheduler_config_type")
        if (scheduler == "vllm_v1" or size is not None) and _as_int(size, 0) < 1:
            errors.append(
                {
                    "code": "DECODE_ATTN_MICRO_BATCH_SIZE",
                    "field": size_key,
                    "message": "Set a positive Decode-Attn microbatch size.",
                }
            )
        if attn_mb != ffn_mb:
            errors.append(
                {
                    "code": "AF_MICRO_BATCH_MISMATCH",
                    "field": "cluster_config_decode_attn_af_pipeline_num_micro_batch",
                    "message": "Decode-Attn and Decode-FFN require equal microbatch counts.",
                }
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
                if val is not None and not isinstance(val, (list, tuple, dict, bool)) and str(val).strip():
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
        if str(safe_params.get(cc_key) or "").strip().lower() == "aiconfigurator":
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

    # 4. Shared-domain MoE invariant: ATTN_TP * ATTN_DP == MOE_TP * MOE_EP (P1-14: explicit-None fallback)
    def _check_moe_domain(prefix: str, role_label: str) -> None:
        total_experts = _as_int(
            _first_nonempty(safe_params, (f"{prefix}total_expert_num", "replica_config_total_expert_num")),
            1,
        )
        if total_experts <= 1 and model_is_moe is not True:
            return
        attn_tp = _as_int(
            _first_nonempty(
                safe_params,
                (f"{prefix}attn_tensor_parallel_size", "replica_config_attn_tensor_parallel_size"),
            ),
            1,
        )
        attn_dp = _as_int(
            _first_nonempty(safe_params, (f"{prefix}attn_dp", "replica_config_attn_dp")),
            1,
        )
        moe_tp = _as_int(
            _first_nonempty(
                safe_params,
                (f"{prefix}moe_tensor_parallel_size", "replica_config_moe_tensor_parallel_size"),
            ),
            1,
        )
        moe_ep = _as_int(
            _first_nonempty(
                safe_params,
                (f"{prefix}moe_expert_parallel_size", "replica_config_moe_expert_parallel_size"),
            ),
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

    # 5. Scheduler invariants: LightLLM (block_size==1, PP==1), SGLang (co-location only),
    #    prefix caching + synthetic (requires trace with block_hash_ids) (P1-9(d)(e))
    default_sched = str(schema_fields["replica_scheduler_config_type"]["default"] or "sarathi").strip().lower()
    default_req_gen = str(schema_fields["request_generator_config_type"]["default"] or "synthetic").strip().lower()
    req_gen = (_first_nonempty(safe_params, ("request_generator_config_type",)) or default_req_gen).lower()
    default_lightllm_bs = _as_int(schema_fields["lightllm_scheduler_config_block_size"]["default"], 16)

    seen_sched_errors: set[tuple[str, str]] = set()

    def _add_sched_error(code: str, field: str, message: str) -> None:
        if (code, field) not in seen_sched_errors:
            seen_sched_errors.add((code, field))
            errors.append({"code": code, "field": field, "message": message})

    for role, _ in roles_for_moe:
        role_sched_key = (
            f"cluster_config_{role}_replica_scheduler_config_type"
            if role is not None
            else "replica_scheduler_config_type"
        )
        sched = (
            _first_nonempty(safe_params, (role_sched_key, "replica_scheduler_config_type"))
            or default_sched
        ).lower()
        sched_field = role_sched_key if _first_nonempty(safe_params, (role_sched_key,)) else "replica_scheduler_config_type"

        if sched == "sglang" and sys_arch != "co-location":
            _add_sched_error(
                "SGLANG_ARCH_UNSUPPORTED",
                sched_field,
                f"sglang replica scheduler is only supported for co-location (got sys_arch={sys_arch!r}).",
            )

        if sched == "lightllm":
            bs_keys = (
                (f"cluster_config_{role}_replica_scheduler_config_block_size", "lightllm_scheduler_config_block_size")
                if role is not None
                else ("lightllm_scheduler_config_block_size",)
            )
            block_size = _as_int(_first_nonempty(safe_params, bs_keys), default_lightllm_bs)
            if block_size != 1:
                _add_sched_error(
                    "LIGHTLLM_BLOCK_SIZE",
                    bs_keys[0] if _first_nonempty(safe_params, (bs_keys[0],)) else "lightllm_scheduler_config_block_size",
                    f"LightLLM scheduler only supports block_size == 1 (got {block_size}).",
                )
            pp_keys = (
                (f"cluster_config_{role}_replica_config_num_pipeline_stages", "replica_config_num_pipeline_stages")
                if role is not None
                else ("replica_config_num_pipeline_stages",)
            )
            pp = _as_int(_first_nonempty(safe_params, pp_keys), 1)
            if pp != 1:
                _add_sched_error(
                    "LIGHTLLM_PIPELINE_PARALLEL",
                    pp_keys[0] if _first_nonempty(safe_params, (pp_keys[0],)) else "replica_config_num_pipeline_stages",
                    f"LightLLM scheduler does not support pipeline parallelism (requires PP == 1, got {pp}).",
                )

        if req_gen == "synthetic":
            if sched == "vllm_v1" and vllm_v1_prefix_caching:
                _add_sched_error(
                    "PREFIX_CACHING_REQUIRES_TRACE",
                    "vllm_v1_scheduler_config_enable_prefix_caching",
                    "Prefix caching requires trace_replay requests with block_hash_ids; synthetic workloads do not provide block hashes.",
                )
            elif sched == "sglang" and sglang_prefix_caching:
                _add_sched_error(
                    "PREFIX_CACHING_REQUIRES_TRACE",
                    "sglang_scheduler_config_enable_prefix_caching",
                    "Prefix caching requires trace_replay requests with block_hash_ids; synthetic workloads do not provide block hashes.",
                )

    # 6. Chunked prefill threshold invariant (global + prefill cluster scheduler)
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
    if prefill_chunked_key in safe_params and not _as_bool(safe_params.get(prefill_chunked_key), True):
        if _as_int(safe_params.get(prefill_thresh_key), 0) != 0:
            errors.append(
                {
                    "code": "CHUNKED_PREFILL_THRESHOLD",
                    "field": prefill_thresh_key,
                    "message": (
                        "Prefill long_prefill_token_threshold must be 0 when prefill enable_chunked_prefill is disabled."
                    ),
                }
            )

    # 7. SpecDec + decode CUDA Graph conflict (uses vllm_version-resolved decode_cuda_graph_mode, P1-9(c))
    v4_full_and_piecewise = (
        resolved_cg_mode == "full_and_piecewise"
        and _get_model_architecture_profile_id(effective_model_name) == "deepseek_v4"
    )
    if spec_enabled and v4_full_and_piecewise:
        errors.append(
            {
                "code": "SPEC_DECODE_CUDA_GRAPH_CONFLICT",
                "field": "decode_cuda_graph_mode",
                "message": (
                    "DeepSeek V4 decode_cuda_graph_mode='full_and_piecewise' does not support "
                    "speculative decoding. Set decode_cuda_graph_mode='none' or disable speculative decoding."
                ),
            }
        )
    elif spec_enabled and resolved_cg_mode != "none" and not allow_spec_cg:
        errors.append(
            {
                "code": "SPEC_DECODE_CUDA_GRAPH_CONFLICT",
                "field": "decode_cuda_graph_mode",
                "message": (
                    "Speculative decoding conflicts with decode CUDA Graph modeling "
                    f"(resolved decode_cuda_graph_mode={resolved_cg_mode} for {raw_vllm_version}). "
                    "Set decode_cuda_graph_mode=none or disable speculative decoding."
                ),
            }
        )

    # 8. CUDA Graph flag split + capture sizes guard (frontier/config/config.py, P1-9(f))
    effective_explicit_cg = explicit_cg_mode if explicit_cg_mode is not None else "none"
    if use_cuda_graph and effective_explicit_cg != "none":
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
    if effective_explicit_cg != "none" and sys_arch not in {"co-location", "pd-disaggregation"}:
        errors.append(
            {
                "code": "DECODE_CUDA_GRAPH_ARCH_UNSUPPORTED",
                "field": "decode_cuda_graph_mode",
                "message": (
                    "decode_cuda_graph_mode is supported only in co-location and "
                    "pd-disaggregation. "
                    f"Got sys_arch='{sys_arch}' with decode_cuda_graph_mode={effective_explicit_cg!r}."
                ),
            }
        )
    capture_sizes = safe_params.get("cudagraph_capture_sizes")
    if (
        isinstance(capture_sizes, (list, tuple))
        and len(capture_sizes) > 0
        and not use_cuda_graph
        and resolved_cg_mode == "none"
    ):
        errors.append(
            {
                "code": "CUDA_GRAPH_CAPTURE_SIZES_WITHOUT_GRAPH",
                "field": "cudagraph_capture_sizes",
                "message": (
                    "cudagraph_capture_sizes requires either use_cuda_graph=True or "
                    "decode_cuda_graph_mode != 'none'."
                ),
            }
        )
    if _as_bool(safe_params.get("cluster_config_decode_attn_use_cuda_graph"), default=False):
        errors.append(
            {
                "code": "DEPRECATED_CUDA_GRAPH_FIELD",
                "field": "cluster_config_decode_attn_use_cuda_graph",
                "message": "cluster_config_decode_attn_use_cuda_graph is deprecated; use use_cuda_graph.",
            }
        )
    deprecated_sizes = safe_params.get("cluster_config_decode_attn_cudagraph_capture_sizes")
    if isinstance(deprecated_sizes, (list, tuple)) and len(deprecated_sizes) > 0:
        errors.append(
            {
                "code": "DEPRECATED_CUDA_GRAPH_FIELD",
                "field": "cluster_config_decode_attn_cudagraph_capture_sizes",
                "message": "cluster_config_decode_attn_cudagraph_capture_sizes is deprecated; use cudagraph_capture_sizes.",
            }
        )

    # 9. Validate metrics_config_run_id using Frontier's canonical output path guard
    raw_run_id = safe_params.get("metrics_config_run_id")
    if raw_run_id is not None and str(raw_run_id).strip() != "":
        try:
            validate_safe_filename_token(str(raw_run_id), "metrics_config_run_id")
            validate_run_id(str(raw_run_id))
        except ValueError as exc:
            errors.append(
                {
                    "code": "INVALID_RUN_ID",
                    "field": "metrics_config_run_id",
                    "message": str(exc),
                }
            )

    # 10. Compute profiling & communication backend preflight checks (P1-10)
    # Include string role model_name hints for profiling display lookup even when
    # not registered in flat_dataclass (containment is still enforced before any probe).
    profiling_params = dict(safe_params)
    for k, v in params.items():
        if (
            k not in profiling_params
            and k.endswith("_replica_config_model_name")
            and isinstance(v, str)
            and v.strip()
        ):
            profiling_params[k] = v
    profiling_files, preflight_errors, preflight_warnings = _check_profiling_and_cc_preflight(
        profiling_params,
        repo_root,
        vllm_spec=vllm_spec,
        resolved_cuda_graph_mode=resolved_cg_mode,
    )
    errors.extend(preflight_errors)
    warnings.extend(preflight_warnings)
    for check in profiling_files:
        if check["kind"] == "roofline" and not check["exists"]:
            warnings.append(
                {
                    "code": "MISSING_ROOFLINE_RATES",
                    "field": "execution_time_predictor_config_type",
                    "message": check["note"] + " Choose a supported device or a different predictor.",
                }
            )
    if any(not f["exists"] and f["kind"] == "compute" for f in profiling_files):
        warnings.append(
            {
                "code": "MISSING_COMPUTE_PROFILES",
                "field": "execution_time_predictor_config_type",
                "message": "Learned prediction needs matching compute profiles. Collect them or select Roofline or Dummy.",
            }
        )

    cli_args = build_cli_args(safe_params, schema_fields)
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
