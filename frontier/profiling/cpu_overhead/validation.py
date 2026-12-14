"""Validation helpers for CPU overhead profiling outputs."""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from frontier.logger import init_logger
from frontier.profiling.cpu_overhead.schema import (
    CPU_OVERHEAD_ENGINE_IDLE_COLUMN,
    CPU_OVERHEAD_FORWARD_DRAIN_COLUMNS,
    CPU_OVERHEAD_FORWARD_LAUNCH_COLUMNS,
    CPU_OVERHEAD_IDENTITY_COLUMNS,
    CPU_OVERHEAD_NUMERIC_COLUMNS,
    CPU_OVERHEAD_OPTIONAL_TERMS,
    CPU_OVERHEAD_PIPELINE_STAGE_COLUMN,
    CPU_OVERHEAD_REQUIRED_COLUMNS,
    CPU_OVERHEAD_STEP_FEATURE_COLUMNS,
    CPU_OVERHEAD_SYS_ARCH_COLUMN,
    CPU_OVERHEAD_TERMS,
    DEFAULT_NUM_DECODE_TOKENS_AMPLIFICATION_FACTOR,
    DEFAULT_NUM_PREFILL_TOKENS,
    DEFAULT_SCHEDULING_MODE,
    VALID_SCHEDULING_MODES,
    SYS_ARCH_CHOICES,
)

logger = init_logger(__name__)


def _key_columns(df: pd.DataFrame) -> list[str]:
    return [column for column in (CPU_OVERHEAD_PIPELINE_STAGE_COLUMN, CPU_OVERHEAD_ENGINE_IDLE_COLUMN)
            if column in df.columns]


def cpu_overhead_feature_columns(df: pd.DataFrame) -> list[str]:
    """Features of the CPU-overhead models trained from ``df``."""
    return [*CPU_OVERHEAD_STEP_FEATURE_COLUMNS, *_key_columns(df)]


def cpu_overhead_model_names(df: pd.DataFrame) -> list[str]:
    """The terms ``df`` prices, one model each."""
    return [term for term in CPU_OVERHEAD_TERMS
            if term not in CPU_OVERHEAD_OPTIONAL_TERMS or f"{term}_median" in df.columns]


def _default_warn_fn(message: str) -> None:
    logger.warning(message)


def _legacy_decode_tokens_from_batch_size(df: pd.DataFrame) -> pd.Series:
    if "batch_size" not in df.columns:
        return pd.Series(index=df.index, dtype=float)
    batch_size = pd.to_numeric(df["batch_size"], errors="coerce")
    return batch_size * DEFAULT_NUM_DECODE_TOKENS_AMPLIFICATION_FACTOR


def apply_cpu_overhead_schema_v2_defaults(
    df: pd.DataFrame,
    *,
    warn_fn: Callable[[str], None] | None = None,
    context: str | None = None,
) -> pd.DataFrame:
    """Apply schema-v2 compatibility defaults for legacy schema-v1 CSV rows."""
    normalized = df.copy()
    applied_defaults: list[str] = []

    if "num_prefill_tokens" not in normalized.columns:
        normalized["num_prefill_tokens"] = DEFAULT_NUM_PREFILL_TOKENS
        applied_defaults.append("num_prefill_tokens")
    else:
        missing_prefill = normalized["num_prefill_tokens"].isna()
        if missing_prefill.any():
            normalized.loc[missing_prefill, "num_prefill_tokens"] = (
                DEFAULT_NUM_PREFILL_TOKENS
            )
            applied_defaults.append("num_prefill_tokens")

    if "num_decode_tokens" not in normalized.columns:
        normalized["num_decode_tokens"] = _legacy_decode_tokens_from_batch_size(normalized)
        applied_defaults.append("num_decode_tokens")
    else:
        decode_series = normalized["num_decode_tokens"]
        missing_decode = decode_series.isna()
        if decode_series.dtype == object:
            missing_decode = missing_decode | decode_series.astype(str).str.strip().eq("")
        if missing_decode.any():
            normalized.loc[missing_decode, "num_decode_tokens"] = (
                _legacy_decode_tokens_from_batch_size(normalized).loc[missing_decode]
            )
            applied_defaults.append("num_decode_tokens")

    if "scheduling_mode" not in normalized.columns:
        normalized["scheduling_mode"] = DEFAULT_SCHEDULING_MODE
        applied_defaults.append("scheduling_mode")
    else:
        scheduling = normalized["scheduling_mode"].astype(str).str.strip()
        missing_mode = scheduling.eq("") | normalized["scheduling_mode"].isna()
        if missing_mode.any():
            normalized.loc[missing_mode, "scheduling_mode"] = DEFAULT_SCHEDULING_MODE
            applied_defaults.append("scheduling_mode")

    if applied_defaults:
        emit_warning = warn_fn or _default_warn_fn
        context_suffix = f" ({context})" if context else ""
        emit_warning(
            "Applying schema v1 compatibility defaults for CPU overhead dataframe"
            f"{context_suffix}: "
            f"num_prefill_tokens={DEFAULT_NUM_PREFILL_TOKENS}, "
            "num_decode_tokens=batch_size*"
            f"{DEFAULT_NUM_DECODE_TOKENS_AMPLIFICATION_FACTOR}, "
            f"scheduling_mode={DEFAULT_SCHEDULING_MODE}."
        )

    return normalized


def validate_cpu_overhead_dataframe(
    df: pd.DataFrame, expected_precision: str | None = None
) -> pd.DataFrame:
    """Validate CPU overhead profiling dataframe and return normalized copy."""
    if df.empty:
        raise ValueError("CPU overhead profiling dataframe must not be empty.")

    validated = apply_cpu_overhead_schema_v2_defaults(df)

    missing_columns = [
        column for column in CPU_OVERHEAD_REQUIRED_COLUMNS if column not in validated.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Missing required CPU overhead columns: {missing_columns}. "
            f"Required columns: {list(CPU_OVERHEAD_REQUIRED_COLUMNS)}"
        )

    forward_launch_columns = [
        column for column in CPU_OVERHEAD_FORWARD_LAUNCH_COLUMNS if column in validated.columns
    ]
    if forward_launch_columns and len(forward_launch_columns) != len(
        CPU_OVERHEAD_FORWARD_LAUNCH_COLUMNS
    ):
        raise ValueError(
            f"CPU overhead columns {list(CPU_OVERHEAD_FORWARD_LAUNCH_COLUMNS)} must appear "
            f"together, got {forward_launch_columns}"
        )
    forward_drain_columns = [
        column for column in CPU_OVERHEAD_FORWARD_DRAIN_COLUMNS if column in validated.columns
    ]
    if forward_drain_columns and (
        len(forward_drain_columns) != len(CPU_OVERHEAD_FORWARD_DRAIN_COLUMNS) or not forward_launch_columns
    ):
        raise ValueError(
            f"CPU overhead columns {list(CPU_OVERHEAD_FORWARD_DRAIN_COLUMNS)} must appear together "
            f"and with {list(CPU_OVERHEAD_FORWARD_LAUNCH_COLUMNS)}, got {forward_drain_columns}"
        )
    key_columns = _key_columns(validated)
    stage_columns = [column for column in key_columns if column == CPU_OVERHEAD_PIPELINE_STAGE_COLUMN]
    numeric_columns = [
        *CPU_OVERHEAD_NUMERIC_COLUMNS, *forward_launch_columns, *forward_drain_columns, *key_columns
    ]

    numeric_frame = validated.loc[:, numeric_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    invalid_numeric_columns = [
        column for column in numeric_columns if numeric_frame[column].isna().any()
    ]
    if invalid_numeric_columns:
        raise ValueError(
            "CPU overhead profiling dataframe has non-numeric values in columns: "
            f"{invalid_numeric_columns}"
        )

    if not np.isfinite(numeric_frame.to_numpy(dtype=float)).all():
        raise ValueError("CPU overhead profiling dataframe contains non-finite numeric values.")

    validated.loc[:, numeric_columns] = numeric_frame

    if (validated["batch_size"] <= 0).any():
        raise ValueError("batch_size must be positive for all CPU overhead rows.")
    if (validated["tensor_parallel_degree"] <= 0).any():
        raise ValueError(
            "tensor_parallel_degree must be positive for all CPU overhead rows."
        )

    # A step's idle time takes the largest bucket edge at or below it, so the
    # buckets must cover every idle time from 0.
    if CPU_OVERHEAD_ENGINE_IDLE_COLUMN in key_columns and validated[CPU_OVERHEAD_ENGINE_IDLE_COLUMN].min() != 0:
        raise ValueError(f"the lowest {CPU_OVERHEAD_ENGINE_IDLE_COLUMN} bucket edge must be 0.")

    if (validated["num_prefill_tokens"] < 0).any():
        raise ValueError("num_prefill_tokens must be non-negative for all CPU overhead rows.")
    if (validated["num_decode_tokens"] < 0).any():
        raise ValueError("num_decode_tokens must be non-negative for all CPU overhead rows.")
    if ((validated["num_prefill_tokens"] + validated["num_decode_tokens"]) <= 0).any():
        raise ValueError(
            "num_prefill_tokens + num_decode_tokens must be > 0 for all CPU overhead rows."
        )

    int_columns = (
        "batch_size",
        "tensor_parallel_degree",
        "num_prefill_tokens",
        "num_decode_tokens",
        *stage_columns,
    )
    for column in int_columns:
        if not (validated[column] == validated[column].astype(int)).all():
            raise ValueError(f"{column} must be an integer for all CPU overhead rows.")
        validated[column] = validated[column].astype(int)

    model_name_series = validated["model_name"].astype(str).str.strip()
    if model_name_series.eq("").any():
        raise ValueError("model_name must be non-empty for all CPU overhead rows.")
    validated["model_name"] = model_name_series

    scheduling_mode_series = validated["scheduling_mode"].astype(str).str.strip().str.lower()
    if scheduling_mode_series.eq("").any():
        raise ValueError("scheduling_mode must be non-empty for all CPU overhead rows.")
    if not scheduling_mode_series.isin(VALID_SCHEDULING_MODES).all():
        invalid_modes = sorted(
            set(scheduling_mode_series[~scheduling_mode_series.isin(VALID_SCHEDULING_MODES)].tolist())
        )
        raise ValueError(
            f"scheduling_mode must be one of {VALID_SCHEDULING_MODES}, got {invalid_modes}."
        )
    validated["scheduling_mode"] = scheduling_mode_series

    precision_series = validated["profiling_precision"].astype(str).str.strip().str.upper()
    if precision_series.eq("").any():
        raise ValueError("profiling_precision must be non-empty for all CPU overhead rows.")

    unique_precisions = precision_series.unique().tolist()
    if len(unique_precisions) != 1:
        raise ValueError(
            "profiling_precision mismatch inside dataframe: "
            f"found multiple values {unique_precisions}"
        )

    actual_precision = unique_precisions[0]
    if expected_precision is not None and actual_precision != expected_precision.upper():
        raise ValueError(
            f"profiling_precision mismatch: expected {expected_precision.upper()} "
            f"but got {actual_precision}"
        )
    validated["profiling_precision"] = actual_precision

    _validate_sys_arch_values(validated)
    layout_columns = [CPU_OVERHEAD_SYS_ARCH_COLUMN] if CPU_OVERHEAD_SYS_ARCH_COLUMN in validated else []
    identity_columns = [*CPU_OVERHEAD_IDENTITY_COLUMNS, *key_columns, *layout_columns]
    duplicate_rows = validated.duplicated(subset=identity_columns, keep=False)
    if duplicate_rows.any():
        duplicated_entries = validated.loc[duplicate_rows, identity_columns].to_dict("records")
        raise ValueError(
            "Duplicate CPU overhead rows found for identity columns "
            f"{tuple(identity_columns)}: {duplicated_entries}"
        )

    return validated


def _validate_sys_arch_values(df: pd.DataFrame) -> None:
    if CPU_OVERHEAD_SYS_ARCH_COLUMN in df:
        invalid = ~df[CPU_OVERHEAD_SYS_ARCH_COLUMN].isin(SYS_ARCH_CHOICES)
        if invalid.any():
            raise ValueError(
                f"{CPU_OVERHEAD_SYS_ARCH_COLUMN} must be one of {SYS_ARCH_CHOICES} for every "
                f"CPU overhead row, got {df.loc[invalid, CPU_OVERHEAD_SYS_ARCH_COLUMN].tolist()}."
            )


def select_cpu_overhead_rows(
    df: pd.DataFrame, *, model_name: str, tensor_parallel_degree: int,
    sys_arch: str, file_path: str,
) -> pd.DataFrame:
    """Select a run's rows in source order, without the layout key or source index."""
    _validate_sys_arch_values(df)
    selected = (df["model_name"] == model_name) & (df["tensor_parallel_degree"] == tensor_parallel_degree)
    keyed = CPU_OVERHEAD_SYS_ARCH_COLUMN in df
    if keyed:
        selected &= df[CPU_OVERHEAD_SYS_ARCH_COLUMN] == sys_arch
    if not selected.any():
        keys = ["model_name", "tensor_parallel_degree"]
        if keyed:
            keys.append(CPU_OVERHEAD_SYS_ARCH_COLUMN)
        groups = df[keys].drop_duplicates().to_dict("records")
        if not keyed:
            groups = [dict(group, sys_arch="<unkeyed>") for group in groups]
        raise ValueError(
            f"CPU overhead table '{file_path}' has no rows for model_name={model_name!r}, "
            f"tensor_parallel_degree={tensor_parallel_degree}, sys_arch={sys_arch!r}. "
            f"Available (model_name, tensor_parallel_degree, sys_arch) groups: {groups}. "
            "Profile that layout, or pass "
            "--random_forrest_execution_time_predictor_config_skip_cpu_overhead_modeling."
        )
    return df.loc[selected].drop(columns=[CPU_OVERHEAD_SYS_ARCH_COLUMN], errors="ignore").reset_index(drop=True)
