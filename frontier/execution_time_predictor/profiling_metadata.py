"""Shared file-level admission for profiling metadata identities."""

from __future__ import annotations

from typing import Any
import json

import pandas as pd
from frontier.config.precision_type import PrecisionType


# File-level precision describes activations, not necessarily measured GEMMs.
LINEAR_BACKEND_PRECISIONS = {
    "FlashInferFp8DeepGEMMDynamicBlockScaledKernel": PrecisionType.FP8,
}
MOE_QUANTIZATION_PRECISIONS = {
    "bf16": PrecisionType.BF16,
    "fp8": PrecisionType.FP8,
    "mxfp4": PrecisionType.FP4,
}

# Qualified checkpoint-expert identities emitted by the MoE profiling producer.
# Kept torch-free beside the linear backend registry for CPU consumer admission.
CHECKPOINT_MXFP4_BACKEND_IDENTITIES = {
    "vllm_marlin_mxfp4": {
        "moe_quantization_mode": "mxfp4",
        "moe_native_backend": "MARLIN",
    },
}


def operation_profiling_precisions(frame: pd.DataFrame) -> dict[str, PrecisionType]:
    """Read operation precision from the producer's existing backend metadata."""
    precisions = {}
    if "linear_backends" in frame:
        for raw in frame["linear_backends"].dropna().unique():
            for operation, backends in json.loads(raw).items():
                values = {LINEAR_BACKEND_PRECISIONS[backend] for backend in backends
                          if backend in LINEAR_BACKEND_PRECISIONS}
                if len(values) > 1:
                    raise ValueError(f"Conflicting measured precisions for {operation}: {values}")
                if values:
                    precisions[operation] = values.pop()
    # A producer that labels its rows with routed layer groups measures each
    # group with that group's own expert precision, so such a file has no
    # model-wide MoE mode; those rows carry their routed precision into
    # training themselves.
    if "moe_quantization_mode" in frame and "moe_layer_ids" not in frame:
        modes = frame["moe_quantization_mode"].dropna().unique()
        if len(modes) != 1:
            raise ValueError(f"Expected one measured MoE quantization mode, got {modes}")
        mode = str(modes[0])
        if mode not in MOE_QUANTIZATION_PRECISIONS:
            raise ValueError(f"Unclassified measured MoE quantization mode: {mode}")
        precisions["moe_grouped_gemm"] = MOE_QUANTIZATION_PRECISIONS[mode]
    return precisions


def validate_model_architecture_profile(
    frame: pd.DataFrame,
    *,
    file_path: str,
    expected_profile: str,
) -> str:
    """Validate the CSV-level architecture profile against runtime identity."""

    column = "model_architecture_profile"
    if column not in frame.columns:
        raise ValueError(
            f"{column} column is missing from '{file_path}'. "
            "Run the profiling metadata migration before loading this file."
        )
    values = frame[column].dropna().unique().tolist()
    if not values:
        raise ValueError(f"{column} column is empty in '{file_path}'")
    if len(values) > 1:
        raise ValueError(
            f"Multiple {column} values found in '{file_path}': {values}. "
            "Profiling data should have consistent architecture profile."
        )
    actual_profile = str(values[0])
    if actual_profile != str(expected_profile):
        raise ValueError(
            f"{column} mismatch: expected '{expected_profile}' but profiling data has "
            f"'{actual_profile}'. File: '{file_path}'"
        )
    return actual_profile


def infer_single_runtime_profile(manager: Any) -> str | None:
    """Return a manager-wide profile only when its cluster configs agree."""

    cluster_configs = getattr(manager, "_cluster_configs", None)
    if not isinstance(cluster_configs, dict):
        return None
    profiles = set()
    for cluster_config in cluster_configs.values():
        replica_config = getattr(cluster_config, "replica_config", None)
        model_config = getattr(replica_config, "model_config", None)
        getter = getattr(model_config, "get_model_architecture_profile", None)
        if callable(getter):
            profiles.add(str(getter().profile_id))
    if len(profiles) == 1:
        return next(iter(profiles))
    return None


def infer_single_runtime_model_config(manager: Any) -> Any | None:
    """Return a representative model config when all clusters share one profile."""

    cluster_configs = getattr(manager, "_cluster_configs", None)
    if not isinstance(cluster_configs, dict):
        return None
    configs = []
    for cluster_config in cluster_configs.values():
        replica_config = getattr(cluster_config, "replica_config", None)
        model_config = getattr(replica_config, "model_config", None)
        if model_config is not None:
            configs.append(model_config)
    if configs:
        profile_ids = set()
        for config in configs:
            getter = getattr(config, "get_model_architecture_profile", None)
            if not callable(getter):
                return None
            profile_ids.add(str(getter().profile_id))
        if len(profile_ids) == 1:
            return configs[0]
    return None


__all__ = [
    "infer_single_runtime_model_config",
    "infer_single_runtime_profile",
    "validate_model_architecture_profile",
]
