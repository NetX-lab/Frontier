"""Exact measured grouped-GEMM launches for a globally empty routed layer."""

from dataclasses import dataclass
import hashlib
import json
import math

import pandas as pd

DURATION_COLUMN = "time_stats.moe_grouped_gemm.median"
KERNEL_COLUMN = "time_stats.moe_grouped_gemm.kernel_count"
PAIRED_KERNEL_COLUMN = "moe_empty_launch_kernel_count"
IDENTITY_COLUMNS = (
    "num_experts_per_device", "expert_parallel_size", "moe_layer_ids",
    "moe_routed_precision", "moe_native_experts_class", "profiling_precision",
    "measurement_type",
)


@dataclass
class EmptyLaunchTable:
    identity: dict
    rows: dict

    def cache_identity(self):
        return hashlib.md5(json.dumps(
            [self.identity, sorted(self.rows.items())], sort_keys=True,
        ).encode()).hexdigest()

    def read(self, gathered_rows, lane, measurement_type):
        identity = dict(self.identity)
        requested = dict(num_experts_per_device=lane.local_expert_width,
                         expert_parallel_size=lane.moe_expert_parallel_size,
                         measurement_type=measurement_type.value)
        mismatches = {name: (identity[name], value) for name, value in requested.items()
                      if name in identity and identity[name] != value}
        if mismatches or gathered_rows not in self.rows:
            raise ValueError(
                "moe_skip_padding=True requires an exact measured zero-assignment "
                f"moe_grouped_gemm row: gathered_rows={gathered_rows}, "
                f"selected_identity={identity}, requested_identity={requested}, "
                f"available_gathered_rows={sorted(self.rows)}; no extrapolation is allowed"
            )
        return self.rows[gathered_rows]


def split_empty_launch_rows(frame):
    """Keep zero-load measurements out of both regression and load-key lookup.

    Repeated measurements at one physical key use the arithmetic mean, like
    Frontier's existing exact-row lookup; their actual kernel count must agree.
    CUDA_EVENT producers without counts may carry the count of the same launch
    from their paired KERNEL_ONLY table in moe_empty_launch_kernel_count.
    """
    if "total_routed_tokens" not in frame:
        raise ValueError("moe_skip_padding=True requires grouped GEMM total_routed_tokens metadata")
    zero_mask = frame["total_routed_tokens"].eq(0)
    zero = frame.loc[zero_mask].copy()
    table = EmptyLaunchTable({}, {})
    if zero.empty:
        return frame, table
    if not {"num_tokens", "measurement_type"}.issubset(zero.columns) or not any(
            name in zero for name in ("num_experts_per_device", "expert_parallel_size")):
        raise ValueError("moe_skip_padding=True empty launches require gathered rows, EP/local experts and measurement type")
    for name in IDENTITY_COLUMNS:
        if name not in frame or frame[name].isna().all():
            continue
        values = frame[name].drop_duplicates().tolist()
        if len(values) != 1 or frame[name].isna().any():
            raise ValueError(f"moe_skip_padding=True selected empty-launch model mixes {name}")
        table.identity[name] = values[0]
    counts = zero[KERNEL_COLUMN] if KERNEL_COLUMN in zero else pd.Series(float("nan"), index=zero.index)
    if PAIRED_KERNEL_COLUMN in zero:
        counts = counts.fillna(zero[PAIRED_KERNEL_COLUMN])
    zero[KERNEL_COLUMN] = counts
    for name, integral in (("num_tokens", True), (DURATION_COLUMN, False), (KERNEL_COLUMN, True)):
        values = pd.to_numeric(zero[name], errors="coerce") if name in zero else ()
        if len(values) != len(zero) or not all(math.isfinite(value) and value > 0
                and (not integral or value == int(value)) for value in values):
            raise ValueError(f"moe_skip_padding=True empty launches require positive measured {name}")
    for gathered_rows, rows in zero.groupby("num_tokens", sort=True):
        if rows[KERNEL_COLUMN].nunique() != 1:
            raise ValueError("moe_skip_padding=True empty-launch key has conflicting measured kernel counts")
        table.rows[int(gathered_rows)] = (float(rows[DURATION_COLUMN].mean()), int(rows[KERNEL_COLUMN].iloc[0]))
    return frame.loc[~zero_mask].copy(), table


def empty_grouped_gemm_time(predictor, lane, batch):
    """Read the selected model and record the same cost/count ledger as live work."""
    metadata = getattr(predictor, "_step5_measured_layer_metadata", None)
    if metadata is not None:
        model, precision = predictor._step5_ffn_model("moe_grouped_gemm")
    else:
        model = predictor._models["moe_grouped_gemm"]
    table = getattr(model, "_frontier_moe_empty_launch_table", None)
    if table is None:
        raise ValueError("moe_skip_padding=True selected moe_grouped_gemm model has no measured zero-assignment table; retrain with this input")
    shape = getattr(batch, "dp_forward_shape", None)
    gathered_rows = (sum(shape.num_tokens_across_dp) if shape is not None else
                     predictor._get_moe_pre_routing_token_count(batch))
    duration, kernels = table.read(gathered_rows, lane, predictor._active_measurement_type)
    if getattr(predictor, "_kernel_count_scopes", ()):
        predictor._kernel_count_scopes[-1].operators["moe_grouped_gemm"] = float(kernels)
    if metadata is not None:
        from frontier.execution_time_predictor.prediction_model_registry import PredictionModelRegistry
        count_model = getattr(model, "_frontier_kernel_count_model", None)
        predictor._step5_ffn_costs["moe_grouped_gemm"] = dict(
            duration_ms=duration, kernel_count=kernels, precision=precision.name,
            measurement_type=predictor._active_measurement_type.value,
            global_layer_id=metadata.attention_spec.global_layer_id,
            duration_model_hash=model._frontier_model_hash,
            kernel_count_model_hash=None if count_model is None else count_model._frontier_model_hash,
            evidence_kind=PredictionModelRegistry._measurement_identity(model).get("evidence_kind"),
            exact_lookup=True, empty_launch_kind="zero_assignment", gathered_rows=gathered_rows,
        )
    return duration
