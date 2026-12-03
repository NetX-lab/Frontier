"""Measured DSA attention: isolated input schema, fitting and covered lookup.

Projection/norm/rope work stays in the linear-op path. The two measured scopes
already own sparse cache writes and indexer internals; no dense/MLA child
operator is added to them. CUDA-event pure decode rows are not admitted: the
verified decode measurements are the kernel-only table.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
import pandas as pd

from frontier.attention.dsa_features import (
    DSA_FEATURE_COLUMNS, DSA_ROW_SCHEMA_VERSION, DSA_WORKLOAD_PATHS, DSABatchFeatures, DSACoverageError,
    build_dsa_features, dsa_decode_query_limit,
)
from frontier.attention.model_binding import bind_layer_attention
from frontier.attention.string_coercion import coerce_truthy_bool
from frontier.config import global_vars
from frontier.entities.batch import DummyForwardBatch
from frontier.entities.time_components import AttentionOperatorTimes
from frontier.provenance.admission import (
    AdmissionPolicy,
    RunAdmissionSnapshot,
    has_admitted_or_present_input,
)
from frontier.types import MeasurementType
from frontier.utils.admitted_io import read_admitted_csv


_VARIANTS = ("full_index", "shared_index")
_GEOMETRY_COLUMNS = (
    "num_sequences", "min_query_len", "max_query_len",
    "min_context_len", "max_context_len", "max_key_len",
)


def dsa_input_path(attention_file: str) -> str:
    """Keep DSA tables out of the legacy attention reader's filenames."""
    path = Path(attention_file)
    suffixes = {"attention.csv": "dsa_attention.csv",
                "attention_kernel_only.csv": "dsa_attention_kernel_only.csv"}
    if path.name in suffixes:
        return str(path.with_name(suffixes[path.name]))
    if path.name not in suffixes.values():
        raise ValueError(f"DSA input must use an isolated dsa_attention filename: {path}")
    return str(path)


def _row_features(row: pd.Series) -> DSABatchFeatures:
    queries = json.loads(row["prefill_seq_lens"])
    contexts = json.loads(row["prefill_kv_cache_sizes"])
    decode_contexts = json.loads(row["decode_kv_cache_sizes"])
    if queries and decode_contexts:
        raise DSACoverageError("DSA coverage missing for mixed serving batches")
    features = build_dsa_features(
        queries or [1] * len(decode_contexts), contexts or decode_contexts, int(row["index_topk"]),
        decode_query_limit=dsa_decode_query_limit(int(row["n_q_head_per_rank"])),
    )
    if features.values["max_key_len"] != row["max_key_len"]:
        raise ValueError("DSA max_key_len disagrees with scheduled queries and cached contexts")
    return features


def load_dsa_dataframe(
    attention_file: str, model_config, tensor_parallel_size: int,
    block_size: int, measurement_type: MeasurementType,
    *, replica_config=None, scheduler_config=None, vllm_spec=None,
    admission_policy: AdmissionPolicy | None = None,
    admission_snapshot: RunAdmissionSnapshot | None = None,
) -> pd.DataFrame:
    if measurement_type not in (MeasurementType.CUDA_EVENT, MeasurementType.KERNEL_ONLY):
        raise ValueError(f"Unsupported DSA measurement type: {measurement_type}")
    policy = (
        admission_policy
        if admission_policy is not None
        else getattr(scheduler_config, "_admission_policy", None)
        or getattr(replica_config, "_admission_policy", None)
    )
    snapshot = (
        admission_snapshot
        if admission_snapshot is not None
        else getattr(scheduler_config, "_admission_snapshot", None)
        or getattr(replica_config, "_admission_snapshot", None)
    )
    path = dsa_input_path(attention_file)
    present, _ = has_admitted_or_present_input(
        path,
        policy=policy,
        snapshot=snapshot,
        producer_family="dsa_attention",
    )
    if not present:
        raise FileNotFoundError(f"DSA attention input file not found: {path}")
    df = read_admitted_csv(
        path,
        policy=policy,
        snapshot=snapshot,
        producer_family="dsa_attention",
    )
    expected = {
        "schema_version": DSA_ROW_SCHEMA_VERSION,
        "measurement_type": measurement_type.value,
        "model_architecture_profile": model_config.get_model_architecture_profile().profile_id,
        "quant_signature": model_config.get_quant_signature(),
        "profiling_precision": model_config.get_default_precision().name,
        "attention_family": "dsa_attention",
        "attention_backend": "FLASH_ATTN_MLA_SPARSE",
        "attention_impl": "FlashAttnMLASparseImpl",
    }
    for name, value in expected.items():
        if name not in df or df[name].isna().any() or set(df[name]) != {value}:
            raise ValueError(f"DSA profiling {name} mismatch in {path}: expected {value!r}")
    shape = {
        "n_embd": model_config.embedding_dim, "n_q_head": model_config.num_q_heads,
        "n_q_head_per_rank": model_config.num_q_heads // tensor_parallel_size,
        "num_tensor_parallel_workers": tensor_parallel_size, "block_size": block_size,
        **{name: getattr(model_config, name) for name in (
            "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim",
            "v_head_dim", "index_topk", "index_n_heads", "index_head_dim",
        )},
    }
    for name, value in shape.items():
        if name not in df:
            raise ValueError(f"DSA profiling column {name!r} missing in {path}")
        df = df[df[name] == value]
    if df.empty:
        raise ValueError(f"No DSA profiling rows match the model, TP and block size in {path}")
    df = df.copy()
    if not set(df["attention_variant"]) <= set(_VARIANTS):
        raise ValueError(f"Unknown DSA attention variant in {path}")
    if measurement_type is MeasurementType.CUDA_EVENT:
        # The eager pure-decode table includes a known host-stall outlier;
        # decoding is supported from kernel-only measurements, not those rows.
        df = df[coerce_truthy_bool(df["is_prefill"])].copy()
    if df.empty:
        raise ValueError(f"No supported DSA workload rows in {path}")
    features = [_row_features(row) for _, row in df.iterrows()]
    df["dsa_path"] = [feature.path for feature in features]
    df["dsa_workload"] = [feature.workload for feature in features]
    for name in features[0].values:
        df[name] = [feature.values[name] for feature in features]
    full_dummy = Path(path).with_name("dsa_full_dummy.json")
    if measurement_type is MeasurementType.KERNEL_ONLY and global_vars.get_decode_cuda_graph_mode() == "full_decode_only":
        try:
            full_dummy_present, _ = has_admitted_or_present_input(
                full_dummy,
                policy=policy,
                snapshot=snapshot,
                expected_artifact_kind="dsa_full_dummy",
            )
        except ValueError as error:
            raise DSACoverageError(f"DSA FULL dummy coverage missing in {full_dummy}: {error}") from error
        if full_dummy_present:
            from frontier.execution_time_predictor.dsa_full_dummy_input import load_full_dummy_rows

            spec = (
                vllm_spec
                if vllm_spec is not None
                else getattr(scheduler_config, "_vllm_spec", None)
                or getattr(replica_config, "_vllm_spec", None)
            )
            df.attrs["full_dummy"] = load_full_dummy_rows(
                full_dummy, model_config, tensor_parallel_size, block_size, replica_config, scheduler_config, df,
                vllm_spec=spec,
                admission_policy=policy,
                admission_snapshot=snapshot,
            )
    return df


def _model_name(operator: str, variant: str, workload: str) -> str:
    return f"{operator}_{variant}_{workload}"


def train_dsa_models(df: pd.DataFrame, train: Callable) -> dict:
    """Partition native paths/variants, reusing the caller's fitting and cache."""
    models = {}
    for (variant, workload), rows in df.groupby(["attention_variant", "dsa_workload"]):
        path = DSA_WORKLOAD_PATHS[workload]
        for operator, columns_by_path in DSA_FEATURE_COLUMNS.items():
            if operator == "attn_dsa_indexer" and variant == "shared_index":
                continue
            columns = columns_by_path[path]
            target = f"time_stats.{operator}.median"
            if target not in rows or not np.isfinite(rows[target]).all() or (rows[target] <= 0).any():
                raise ValueError(f"DSA requires finite positive measured {target} on {variant} rows")
            name = _model_name(operator, variant, workload)
            model = train(model_name=name, df=rows, feature_cols=list(columns), target_col=target)
            model._frontier_dsa_bounds = {
                column: (float(rows[column].min()), float(rows[column].max()))
                for column in (*columns, *_GEOMETRY_COLUMNS)
            }
            models[name] = model
    full_dummy = df.attrs.get("full_dummy")
    if full_dummy is not None:
        for (variant, operator), rows in pd.DataFrame(full_dummy).groupby(["attention_variant", "scope"]):
            rows = rows.rename(columns={"time_ms": f"time_stats.{operator}.median",
                                        "kernel_count": f"time_stats.{operator}.kernel_count"})
            name = _model_name(operator, variant, "full_dummy")
            models[name] = train(model_name=name, df=rows, feature_cols=["capture_width"],
                                 target_col=f"time_stats.{operator}.median")
    return models


class DSAPredictor:
    """Exact measured lookup, then fitted interpolation inside measured coverage."""

    def __init__(self, models: Mapping) -> None:
        self._models = {name: model for name, model in models.items() if name.startswith("attn_dsa_")}
        if not self._models:
            raise ValueError("Measured DSA attention requires trained profiling data")

    def operator_times(
        self, features: DSABatchFeatures, variant: str, *, record_kernel_count: Callable | None = None,
        dummy_capture_width: int | None = None,
    ) -> AttentionOperatorTimes:
        if dummy_capture_width is not None:
            times = {}
            for operator in DSA_FEATURE_COLUMNS:
                if operator == "attn_dsa_indexer" and variant == "shared_index":
                    times[operator] = 0.0
                    continue
                name = _model_name(operator, variant, "full_dummy")
                model = self._models.get(name)
                key = (float(dummy_capture_width),)
                if model is None or key not in model._frontier_exact_lookup:
                    raise DSACoverageError(
                        "DSA coverage missing for native FULL DP dummy attention "
                        f"at capture width {dummy_capture_width}: requires measured replay "
                        "scopes with invalid KV slots and padded attention metadata; "
                        "regular serving rows do not qualify"
                    )
                times[operator] = float(model._frontier_exact_lookup[key])
                if record_kernel_count is not None:
                    record_kernel_count(name, model, key, ("capture_width",))
            return AttentionOperatorTimes(times)
        times = {}
        for operator, columns_by_path in DSA_FEATURE_COLUMNS.items():
            if operator == "attn_dsa_indexer" and variant == "shared_index":
                times[operator] = 0.0
                continue
            name = _model_name(operator, variant, features.workload)
            if name not in self._models:
                raise DSACoverageError(f"DSA coverage missing for {name}; profile this workload first")
            model = self._models[name]
            columns = columns_by_path[features.path]
            if tuple(model._frontier_feature_names) != columns:
                raise ValueError(f"DSA predictor feature schema mismatch for {name}")
            for column, (lower, upper) in model._frontier_dsa_bounds.items():
                value = features.values[column]
                if not lower <= value <= upper:
                    raise DSACoverageError(f"DSA coverage missing for {name}: {column}={value} outside [{lower}, {upper}]")
            key = tuple(float(features.values[column]) for column in columns)
            exact = model._frontier_exact_lookup
            value = float(exact[key]) if key in exact else float(model.predict(pd.DataFrame([key], columns=list(columns)))[0])
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"Invalid DSA prediction for {name}: {value}")
            times[operator] = value
            if record_kernel_count is not None:
                record_kernel_count(name, model, key, columns)
        return AttentionOperatorTimes(times)

    def batch_operator_times(self, batch, layer_id, model_config, replica_config, record_kernel_count):
        if any(batch.request_is_decoding) and not all(batch.request_is_decoding):
            raise DSACoverageError("DSA coverage missing for mixed serving batches")
        spec = bind_layer_attention(model_config, layer_id)
        variant = "full_index" if spec.index_producer_layer_id == layer_id else "shared_index"
        if isinstance(batch, DummyForwardBatch):
            # Native attention-DP dummy passes have no attention metadata:
            # projections/norms execute, but sparse scopes and KV writes do not.
            return AttentionOperatorTimes(dict.fromkeys(DSA_FEATURE_COLUMNS, 0.0))
        features = build_dsa_features(
            batch.num_tokens, batch.num_context_tokens, model_config.index_topk,
            decode_query_limit=dsa_decode_query_limit(
                model_config.num_q_heads // replica_config.attn_tensor_parallel_size,
            ),
        )
        return self.operator_times(features, variant, record_kernel_count=record_kernel_count)
