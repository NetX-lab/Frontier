"""Canonical profiling input-path resolution for predictor families."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any
from collections.abc import Mapping

import pandas as pd

from frontier.config import global_vars
from frontier.profiling.cpu_overhead.schema import (
    CPU_OVERHEAD_FORWARD_LAUNCH_COLUMNS,
    CPU_OVERHEAD_PIPELINE_STAGE_COLUMN,
)
from frontier.profiling.cpu_overhead.validation import select_cpu_overhead_rows
from frontier.provenance.admission import (
    AdmissionPolicy,
    RunAdmissionSnapshot,
    has_admitted_or_present_input,
)
from frontier.types import ClusterType, MeasurementType
from frontier.utils.admitted_io import read_admitted_csv


ENGINE_STEP_TABLE_STEMS = (
    "kv_cache_blocks_kernel_only", "input_preparation_kernel_only", "sampling_kernel_only",
)


@dataclass(frozen=True)
class MeasurementInputPaths:
    """Resolved paths shared by model-manager and predictor entry points."""

    compute: str
    attention: str
    all_reduce: str
    send_recv: str
    cpu_overhead: str
    moe: str


def _derive_device_event_path(config: Any, field_name: str, fallback: str) -> str:
    configured = getattr(config, f"{field_name}_device_event_input_file", None)
    if configured is not None:
        return str(configured)
    if not fallback:
        return ""
    root, extension = os.path.splitext(str(fallback))
    return f"{root}_device_event{extension}"


def _resolve_vllm_version(
    *,
    vllm_version: str | None = None,
    vllm_spec: Any = None,
    config: Any = None,
) -> str:
    if vllm_version is not None and vllm_spec is not None and str(vllm_version) != vllm_spec.label:
        raise ValueError(
            f"Conflicting vLLM version arguments: vllm_version={vllm_version!r} vs vllm_spec={vllm_spec.label!r}"
        )
    if vllm_version is not None:
        return str(vllm_version)
    if vllm_spec is not None:
        return vllm_spec.label
    config_spec = getattr(config, "_vllm_spec", None)
    if config_spec is not None:
        return config_spec.label
    return global_vars.get_vllm_version()


def substitute_input_path(
    path: str, *, device: str, model: str, network_device: str | None = None,
    cluster_type: ClusterType | None = None,
    vllm_version: str | None = None,
    vllm_spec: Any = None,
) -> str:
    """Bind the version and device/model placeholders and explicitly supplied network/role values."""
    if not path:
        return ""
    resolved_version = _resolve_vllm_version(vllm_version=vllm_version, vllm_spec=vllm_spec)
    resolved = (
        str(path)
        .replace("{VLLM_VERSION}", resolved_version)
        .replace("{DEVICE}", str(device))
        .replace("{MODEL}", str(model))
    )
    if network_device is not None:
        resolved = resolved.replace("{NETWORK_DEVICE}", str(network_device))
    if "{CLUSTER_TYPE}" in resolved:
        if cluster_type is None:
            raise ValueError("Profiling path contains {CLUSTER_TYPE} but no cluster_type was supplied")
        resolved = resolved.replace("{CLUSTER_TYPE}", str(cluster_type))
    return resolved


def resolve_common_input_path(
    config, name, *, device, model, network_device, cluster_type=None, overrides=None,
    vllm_version: str | None = None, vllm_spec: Any = None,
):
    """Resolve a configured table whose name does not vary by measurement family."""
    resolved_version = _resolve_vllm_version(
        vllm_version=vllm_version, vllm_spec=vllm_spec, config=config,
    )
    key = f"{name}_input_file"
    value = (overrides or {}).get(key, getattr(config, key, ""))
    return substitute_input_path(
        value, device=device, model=model, network_device=network_device,
        cluster_type=cluster_type, vllm_version=resolved_version,
    )


def resolve_measurement_input_paths(
    config: Any,
    measurement_type: MeasurementType,
    *,
    device: str,
    model: str,
    network_device: str,
    cluster_type: ClusterType | None = None,
    overrides: Mapping[str, str] | None = None,
    vllm_version: str | None = None,
    vllm_spec: Any = None,
) -> MeasurementInputPaths:
    """Resolve one canonical set of profiling paths.

    Empty configured/fallback paths remain empty so required-input validation
    can report the missing artifact.  DEVICE_EVENT paths derive from the
    corresponding CUDA-family path only when that path is present.
    """

    linear_file = getattr(config, "linear_op_input_file", "") or getattr(
        config, "mlp_input_file", ""
    )
    attention_file = getattr(config, "atten_input_file", "")
    moe_file = getattr(config, "moe_input_file", "")
    cpu_overhead_file = getattr(config, "cpu_overhead_input_file", "")

    if measurement_type == MeasurementType.CUDA_EVENT:
        compute = linear_file
        attention = attention_file
        moe = moe_file
    elif measurement_type == MeasurementType.DEVICE_EVENT:
        compute = _derive_device_event_path(config, "linear_op", linear_file)
        attention = _derive_device_event_path(config, "atten", attention_file)
        moe = _derive_device_event_path(config, "moe", moe_file)
    elif measurement_type == MeasurementType.KERNEL_ONLY:
        compute = getattr(config, "linear_op_kernel_only_input_file", "")
        attention = getattr(config, "atten_kernel_only_input_file", "")
        moe = getattr(config, "moe_kernel_only_input_file", "")
        kernel_cpu = getattr(config, "cpu_overhead_kernel_only_input_file", None)
        if kernel_cpu is not None:
            cpu_overhead_file = kernel_cpu
    else:
        raise ValueError(f"Unsupported measurement_type={measurement_type!r}")

    suffix = {
        MeasurementType.CUDA_EVENT: "",
        MeasurementType.DEVICE_EVENT: "_device_event",
        MeasurementType.KERNEL_ONLY: "_kernel_only",
    }[measurement_type]
    explicit = overrides if overrides is not None else {}
    resolved_version = _resolve_vllm_version(
        vllm_version=vllm_version, vllm_spec=vllm_spec, config=config,
    )

    def selected(name: str, configured: str) -> str:
        key = f"{name}{suffix}_input_file"
        alias = f"{name}_input_file{suffix}"
        if key in explicit:
            configured = explicit[key]
        elif alias in explicit:
            configured = explicit[alias]
        return substitute_input_path(
            configured, device=device, model=model, network_device=network_device,
            cluster_type=cluster_type, vllm_version=resolved_version,
        )

    def common(name: str) -> str:
        return resolve_common_input_path(
            config, name, device=device, model=model, network_device=network_device,
            cluster_type=cluster_type, overrides=explicit, vllm_version=resolved_version,
        )

    return MeasurementInputPaths(
        compute=selected("compute", compute),
        attention=selected("attention", attention),
        moe=selected("moe", moe),
        all_reduce=common("all_reduce"),
        send_recv=common("send_recv"),
        cpu_overhead=selected("cpu_overhead", cpu_overhead_file),
    )


def resolve_training_file_paths(
    config: Any, *, device: str, model: str, network_device: str,
    cluster_type: ClusterType | None = None,
    overrides: Mapping[str, str] | None = None,
    vllm_version: str | None = None,
    vllm_spec: Any = None,
) -> dict[str, str]:
    """Project canonical family paths into the established public dictionary."""
    resolved_version = _resolve_vllm_version(
        vllm_version=vllm_version, vllm_spec=vllm_spec, config=config,
    )
    resolved = {}
    for measurement_type, suffix in (
        (MeasurementType.CUDA_EVENT, ""),
        (MeasurementType.DEVICE_EVENT, "_device_event"),
        (MeasurementType.KERNEL_ONLY, "_kernel_only"),
    ):
        paths = resolve_measurement_input_paths(
            config, measurement_type, device=device, model=model,
            network_device=network_device, overrides=overrides,
            cluster_type=cluster_type, vllm_version=resolved_version,
        )
        for name in ("compute", "attention", "moe"):
            resolved[f"{name}{suffix}_input_file"] = getattr(paths, name)
        if measurement_type == MeasurementType.CUDA_EVENT:
            resolved.update(all_reduce_input_file=paths.all_reduce,
                            send_recv_input_file=paths.send_recv,
                            cpu_overhead_input_file=paths.cpu_overhead)
        elif measurement_type == MeasurementType.KERNEL_ONLY:
            resolved["cpu_overhead_kernel_only_input_file"] = paths.cpu_overhead
    for name in ("pp_stage_boundary", "pp_receiver_head", "pp_producer_send_path", "pp_prefill_consumer_active",
                 "kernel_gap", *ENGINE_STEP_TABLE_STEMS):
        resolved[f"{name}_input_file"] = resolve_common_input_path(
            config, name, device=device, model=model, network_device=network_device,
            cluster_type=cluster_type, overrides=overrides, vllm_version=resolved_version,
        )
    return resolved


def uses_two_stream_eager_pricing(
    config: Any,
    cpu_overhead_input_file: str,
    *,
    sys_arch: str,
    replica_config: Any,
    admission_policy: AdmissionPolicy | None = None,
    admission_snapshot: RunAdmissionSnapshot | None = None,
) -> bool:
    """Whether eager forward steps are priced as the slower of two streams.

    An eager step's host launches the forward's kernels while the device runs
    them. When the eager CPU-overhead table carries forward_launch, the device
    stream is priced from kernel-only operator tables, the host stream from
    forward_launch, and the step pays the launch time the device cannot hide.
    Each pipeline stage launches its own forward, so the replica's model and
    attention TP degree need rows keyed by pipeline_stage_id for every stage of
    the replica, stage 0 alone for a single-stage replica.
    """
    if config.enable_dummy_mode or config.skip_cpu_overhead_modeling:
        return False
    snapshot = (
        admission_snapshot
        if admission_snapshot is not None
        else getattr(config, "_admission_snapshot", None)
        or getattr(replica_config, "_admission_snapshot", None)
    )
    config_spec = getattr(config, "_vllm_spec", None) or getattr(
        replica_config, "_vllm_spec", None
    )
    policy = (
        admission_policy
        if admission_policy is not None
        else getattr(config, "_admission_policy", None)
        or getattr(replica_config, "_admission_policy", None)
        or (
            snapshot.policy
            if snapshot is not None
            else AdmissionPolicy.strict(
                expected_vllm_version=(config_spec.label if config_spec is not None else None)
            )
        )
    )
    present, _ = has_admitted_or_present_input(
        cpu_overhead_input_file,
        policy=policy,
        snapshot=snapshot,
        producer_family="cpu_overhead",
    )
    if not present:
        return False
    cpu_df = read_admitted_csv(
        cpu_overhead_input_file,
        policy=policy,
        snapshot=snapshot,
        producer_family="cpu_overhead",
    )
    columns = cpu_df.columns
    if not any(column in columns for column in CPU_OVERHEAD_FORWARD_LAUNCH_COLUMNS):
        return False
    model_name = replica_config.model_config.get_name()
    tensor_parallel_degree = replica_config.attn_tensor_parallel_size
    num_pipeline_stages = replica_config.num_pipeline_stages
    rows = select_cpu_overhead_rows(
        cpu_df, model_name=model_name,
        tensor_parallel_degree=tensor_parallel_degree, sys_arch=sys_arch,
        file_path=cpu_overhead_input_file,
    )
    if sys_arch == "pd-af-disaggregation":
        raise ValueError(
            f"{cpu_overhead_input_file} carries forward_launch, but PD-AF does not "
            "price eager steps in two streams; use a CPU-overhead table without it."
        )
    if CPU_OVERHEAD_PIPELINE_STAGE_COLUMN not in columns:
        raise ValueError(
            f"{cpu_overhead_input_file} carries forward_launch without {CPU_OVERHEAD_PIPELINE_STAGE_COLUMN}; "
            "republish it from the CPU-probe logs with frontier.profiling.cpu_overhead.vllm_cpu_probe."
        )
    stages = set(rows[CPU_OVERHEAD_PIPELINE_STAGE_COLUMN])
    if stages != set(range(num_pipeline_stages)):
        raise ValueError(
            f"{cpu_overhead_input_file} has rows for model_name={model_name!r}, "
            f"tensor_parallel_degree={tensor_parallel_degree} at pipeline stages {sorted(stages)}; "
            f"num_pipeline_stages={num_pipeline_stages} needs stages 0..{num_pipeline_stages - 1}."
        )
    return True


def resolve_event_measurement_type(replica_config: Any) -> MeasurementType:
    """Resolve a supplied device; malformed metadata never selects a fallback."""
    from frontier.config.device_sku_config import BaseDeviceSKUConfig

    device_config = getattr(replica_config, "device_config", None)
    if device_config is None:
        device_config = BaseDeviceSKUConfig.create_from_type_string(replica_config.device)
    platform = device_config.gpu_platform
    families = {"cuda": MeasurementType.CUDA_EVENT, "rocm": MeasurementType.DEVICE_EVENT}
    if platform not in families:
        raise ValueError(f"Unsupported configured GPU platform: {platform!r}")
    return families[platform]
