"""Admission and training of the MoE profiling dataset.

The dataset contract decides which profiling rows a given replica may train
on, at its tensor- and expert-parallel sizes and its routing runtime.  The
trainer then fits one model per MoE operator from the admitted rows.
"""

import hashlib
import json
from dataclasses import replace
import numpy as np
import pandas as pd

from frontier.execution_time_predictor.prediction_model_identity import (
    _get_moe_family_model_names,
    _get_prefill_hot_moe_gating_model_names,
    _is_moe_gating_family_model_name,
)
from frontier.logger import init_logger
from frontier.moe_gating_runtime import (
    DEFAULT_MOE_GATING_RUNTIME_CONTEXT,
    PREFILL_HOT_MOE_GATING_RUNTIME_CONTEXT,
    PrefillHotRowsUnavailableError,
    filter_moe_gating_rows_by_runtime_context,
    get_moe_gating_base_model_name,
    has_prefill_hot_moe_gating_rows,
    should_enable_prefill_hot_moe_gating_contract,
)
from frontier.moe_load_imbalance import (
    MOE_GROUPED_GEMM_PADDED_FEATURES,
    MOE_LOAD_IMBALANCE_FEATURES,
    MOE_SHUFFLING_FEATURES,
    MOE_SHUFFLING_WORK_COUNT,
    MOE_SOURCE_LOCAL_FEATURES,
    block_size_m_for_tokens,
    moe_grouped_gemm_schema,
    moe_operator_curve_features,
    moe_shuffling_smallest_calls,
)
from frontier.moe_routing_policy import resolve_routing_count_policy
from frontier.moe_routing_runtime import filter_moe_gating_routing_topk_rows, moe_permutation_is_fused
from frontier.operator_work.grouped_gemm import (
    BLOCK_SIZE_M_COLUMN, NUM_TOKENS_POST_PADDED_COLUMN,
    domain_routed_rows_of_profiling_rows, grouped_gemm_lane_work_of_profiling_rows, grouped_gemm_smallest_calls,
    grouped_gemm_work_counts_to_fit, local_padded_rows_known,
)
from frontier.operators.families import MOE_FAMILY, get_family_profiling_names
from frontier.operators.typed_contracts import (
    TYPED_OPERATOR_CONTRACTS_COLUMN,
    validate_typed_operator_contracts,
)
from frontier.provenance.admission import has_admitted_or_present_input
from frontier.utils.admitted_io import read_admitted_csv
from sklearn.base import BaseEstimator
from typing import Any, Dict, List, Optional


logger = init_logger(__name__)

BLOCK_SIZE_M_RANGES_COLUMN = "time_stats.moe_grouped_gemm.block_size_m_ranges"


def position_moe_operator_facts(frame, replica_config):
    """Bind producer contexts and source groups before any legacy family helpers."""
    from frontier.operators.families import get_moe_profiling_operators
    from frontier.operators.binding import bind_operator_query
    from frontier.measurement_contracts.routed_layer_groups import resolve_routed_layer_groups
    from frontier.moe_load_imbalance import MOE_OPERATOR_CURVE_FEATURES, moe_native_binding_context
    from frontier.config import PrecisionType
    from frontier.moe_gating_runtime import get_moe_gating_prediction_model_name
    from frontier.moe_routing_runtime import validate_moe_prediction_coverage_rows
    validate_moe_prediction_coverage_rows(frame)
    if "moe_prediction_coverage" not in frame:
        raise ValueError("Source MoE measurements require declared operator_curves coverage")
    model = replica_config.model_config
    groups = {group.layer_range: group for group in resolve_routed_layer_groups(model)}
    if frame[["moe_layer_ids", "native_binding", "native_context"]].isna().any().any() or set(frame.moe_layer_ids) != set(groups):
        raise ValueError("Position MoE rows require every actual routed group/native binding")
    bound = []
    partitions = ["moe_layer_ids", "native_binding", "gathered_physical_rows"]
    for (group_name, native_binding, width), rows in frame.groupby(partitions, sort=False, dropna=False):
        row_metadata = dict(moe_layer_ids=group_name, native_binding=native_binding,
            moe_prediction_coverage="operator_curves", gathered_physical_rows=int(width))
        group = groups[group_name]
        expected = dict(num_experts=model.num_experts,router_topk=model.num_experts_per_tok,
            hidden_dim=model.embedding_dim,expert_hidden_dim=model.get_model_architecture_profile().resolve_layer_contract(
                model,layer_id=group.layer_ids[0],operator_name="moe_grouped_gemm",moe_tp_size=replica_config.moe_tensor_parallel_size,
                expert_parallel_size=replica_config.moe_expert_parallel_size).effective_ffn_width,
            **group.row_metadata())
        if any(name not in rows or rows[name].ne(value).any() for name,value in expected.items()):
            raise ValueError("Position MoE rows differ from actual model/routed-group dimensions")
        context = json.loads(native_binding)
        if any(moe_native_binding_context(json.loads(value)) != context for value in rows["native_context"]):
            raise ValueError("MoE row context differs from its native binding")
        facts = {}
        for spec in get_moe_profiling_operators(context):
            contract = model.get_model_architecture_profile().resolve_layer_contract(model,
                layer_id=group.layer_ids[0], operator_name=spec.name,
                moe_tp_size=replica_config.moe_tensor_parallel_size,
                expert_parallel_size=replica_config.moe_expert_parallel_size)
            contexts = rows.loc[rows.moe_frame_scope.eq("source_local"), "gating_runtime_context"].unique() if spec.precision_name() == "moe_gating" else [None]
            for gating_context in contexts:
                name = get_moe_gating_prediction_model_name(spec.name, requested_context=gating_context) if gating_context else spec.name
                precision = PrecisionType.FP32 if spec.precision_name() == "moe_gating" else PrecisionType.FP8 if spec.name == "moe_input_quantize" else group.precision
                features = MOE_SOURCE_LOCAL_FEATURES[spec.name] if spec.ep_agnostic else MOE_OPERATOR_CURVE_FEATURES
                facts[name] = dict(model_name=name,spec=spec,binding=bind_operator_query(spec.name),
                    layer_contract=contract,precision=precision,native_context=context,
                    frame_scope="source_local" if spec.ep_agnostic else "dp_gathered",
                    row_metadata=dict(row_metadata),
                    gating_runtime_context=gating_context,feature_columns=features)
        bound.append(facts)
    if not bound:
        raise ValueError("Position MoE data contains no selected native bindings")
    return bound


def recorded_grouped_gemm_padding(rows: pd.DataFrame) -> pd.Series:
    padded = rows[NUM_TOKENS_POST_PADDED_COLUMN]
    unpadded_rows = int(padded.isna().sum())
    if unpadded_rows:
        raise ValueError(
            f"{unpadded_rows} of {len(rows)} MoE rows lack {NUM_TOKENS_POST_PADDED_COLUMN}; "
            "the grouped GEMM needs it on every row or on none"
        )
    return padded


def select_moe_operator_features(
    model_name: str, op_df: pd.DataFrame, *, operator_facts=None,
) -> tuple[pd.DataFrame, List[str]]:
    """Return the training rows and feature columns of one MoE operator model.

    With the padded counter, the grouped GEMM uses the lane work counts the
    slice can separate when they are known throughout it, else the legacy
    routed and padded counts. Without
    the counter it uses the full load-imbalance set or ``num_tokens``;
    a partial load-imbalance set is an inconsistent table. With the full
    load-imbalance set, shuffling uses the routed rows of the domain and that
    set. Every other operator uses ``num_tokens``.
    """
    if operator_facts is not None:
        if model_name != operator_facts["model_name"]:
            raise ValueError("MoE feature selection conflicts with bound model context")
        features = list(operator_facts["feature_columns"])
        if not operator_facts["spec"].ep_agnostic:
            moe_grouped_gemm_schema(features, native_context=operator_facts["native_context"])
            if "native_binding" in op_df:
                from frontier.execution_time_predictor.step5_cost import step5_native_expert_features
                for _, row in op_df.iterrows():
                    expected = step5_native_expert_features(json.loads(row.native_context),
                        physical_rows=int(row.num_tokens), live_assignments=int(row.total_routed_tokens))
                    if any(row[name] != value for name, value in expected.items()):
                        raise ValueError("MoE features differ from actual native padding/capacity receipt")
                    values = moe_operator_curve_features(physical_rows=int(row.num_tokens),
                        expert_token_counts=json.loads(row.expert_token_counts), hidden_dim=int(row.hidden_dim),
                        expert_hidden_dim=int(row.expert_hidden_dim), router_topk=int(row.router_topk))
                    if any(name not in row or not np.isclose(row[name], value, rtol=1e-12, atol=1e-12)
                           for name, value in values.items()):
                        raise ValueError("MoE curve features differ from supplied ordered expert counts")
        if not features or set(features) - set(op_df.columns) or op_df[features].isna().any().any():
            raise ValueError("MoE selected native feature schema lacks complete physical coverage")
        return op_df, features
    load_features = [name for name in MOE_LOAD_IMBALANCE_FEATURES if name in op_df.columns]
    has_load_features = len(load_features) == len(MOE_LOAD_IMBALANCE_FEATURES)
    if model_name == "moe_grouped_gemm":
        if NUM_TOKENS_POST_PADDED_COLUMN in op_df.columns:
            padded = recorded_grouped_gemm_padding(op_df)
            if local_padded_rows_known(op_df).all():
                work = grouped_gemm_lane_work_of_profiling_rows(op_df)
                schema = moe_grouped_gemm_schema(grouped_gemm_work_counts_to_fit(work))
                if "active_local_experts" not in schema.features:
                    logger.info(
                        "%s omits active_local_experts: a call is priced by its routed and padded rows "
                        "whatever the number of experts that hold them",
                        model_name,
                    )
                return op_df.assign(**{name: work[name] for name in schema.features}), list(schema.features)
            padded_df = op_df.assign(num_tokens_post_padded=padded)
            return padded_df, list(moe_grouped_gemm_schema(MOE_GROUPED_GEMM_PADDED_FEATURES).features)
        if load_features and not has_load_features:
            missing = [name for name in MOE_LOAD_IMBALANCE_FEATURES if name not in op_df.columns]
            raise ValueError(
                f"Partial load imbalance features found ({len(load_features)}/"
                f"{len(MOE_LOAD_IMBALANCE_FEATURES)}) for {model_name}. Missing: {missing}."
            )
    if model_name == "moe_shuffling" and has_load_features:
        domain_routed_rows = domain_routed_rows_of_profiling_rows(op_df)
        return op_df.assign(**{MOE_SHUFFLING_WORK_COUNT: domain_routed_rows}), list(MOE_SHUFFLING_FEATURES)
    if model_name == "moe_grouped_gemm" and has_load_features:
        return op_df, load_features
    return op_df, ["num_tokens"]


def block_size_m_ranges(op_df: pd.DataFrame) -> tuple[tuple[int, int, int], ...]:
    """vLLM's BLOCK_SIZE_M ranges up to the largest ``num_tokens`` of a padded grouped-GEMM table.

    Every row records the ``(first_num_tokens, last_num_tokens, block_size_m)``
    ranges of the kernel config up to its own ``num_tokens``. The largest row's
    ranges cover the table, and every row's ``block_size_m`` must agree with them.
    """
    if BLOCK_SIZE_M_RANGES_COLUMN not in op_df.columns:
        raise ValueError(
            f"the padded grouped-GEMM table lacks {BLOCK_SIZE_M_RANGES_COLUMN}; re-profile the MoE table "
            "so the simulator can select vLLM's BLOCK_SIZE_M between profiled num_tokens"
        )
    rows_without_ranges = int(op_df[BLOCK_SIZE_M_RANGES_COLUMN].isna().sum())
    if rows_without_ranges:
        raise ValueError(
            f"{rows_without_ranges} of {len(op_df)} MoE rows lack {BLOCK_SIZE_M_RANGES_COLUMN}; "
            "the padded grouped GEMM needs it on every row"
        )
    largest_row = op_df.loc[op_df["num_tokens"].idxmax()]
    ranges = tuple(
        (int(first), int(last), int(block_size))
        for first, last, block_size in json.loads(largest_row[BLOCK_SIZE_M_RANGES_COLUMN])
    )
    disagreeing = sorted(
        {
            (int(num_tokens), int(block_size))
            for num_tokens, block_size in op_df[["num_tokens", BLOCK_SIZE_M_COLUMN]].itertuples(index=False)
            if block_size_m_for_tokens(ranges, int(num_tokens)) != block_size
        }
    )
    if disagreeing:
        raise ValueError(
            f"MoE rows (num_tokens, {BLOCK_SIZE_M_COLUMN}) {disagreeing} disagree with the "
            f"{BLOCK_SIZE_M_RANGES_COLUMN} of the {int(largest_row['num_tokens'])}-token row {list(ranges)}"
        )
    return ranges


def train_moe_operator(
    train, *, model_name, df, feature_cols, target_col, permutation_fused,
    native_context=None, resolve_layer_contract=None, input_file=None, **kwargs,
):
    """Fit the selected schema and bind the profiled block sizes on cache hits and misses."""
    schema = moe_grouped_gemm_schema(feature_cols, native_context=native_context)
    ranges = block_size_m_ranges(df) if schema and schema.uses_block_size_m_ranges else None
    per_unit_time_fit = {}
    if schema and schema.per_unit_time_fit:
        per_unit_time_fit["smallest_calls"] = grouped_gemm_smallest_calls(
            int(df.router_topk.iloc[0]), int(df.expert_parallel_size.iloc[0]), block_size_m_for_tokens(ranges, 1),
        )
    elif tuple(feature_cols) == MOE_SHUFFLING_FEATURES:
        per_unit_time_fit["smallest_calls"] = moe_shuffling_smallest_calls(int(df.router_topk.iloc[0]))
        per_unit_time_fit["ratio_only_columns"] = len(MOE_LOAD_IMBALANCE_FEATURES)
    if per_unit_time_fit:
        kwargs.update(per_unit_time_fit)
        if resolve_layer_contract is not None:
            kwargs["layer_contract"] = resolve_layer_contract(model_name)
        if input_file is not None:
            kwargs["input_file"] = input_file
    model = train(model_name=model_name, df=df, feature_cols=feature_cols, target_col=target_col, **kwargs)
    if ranges is not None:
        model._frontier_block_size_m_ranges = ranges
    if model_name == "moe_grouped_gemm" and permutation_fused:
        model._frontier_moe_permutation_fused = True
    return model


def _validate_moe_columns(moe_df: pd.DataFrame) -> None:
    """
    Validate that MoE DataFrame contains required split gating columns.

    This function enforces fail-fast behavior by rejecting legacy moe_gating
    column format and requiring the split columns (moe_gating_linear and
    moe_gating_routing_topk).

    Args:
        moe_df: DataFrame containing MoE profiling data

    Raises:
        ValueError: If required split columns are missing or if legacy
                   moe_gating column is present without split columns
    """
    required_columns = [
        f"time_stats.{operator_name}.median"
        for operator_name in get_family_profiling_names(MOE_FAMILY)
    ]

    missing_columns = [col for col in required_columns if col not in moe_df.columns]

    if missing_columns:
        # Check if legacy moe_gating column exists (for better error message)
        legacy_col = "time_stats.moe_gating.median"
        if legacy_col in moe_df.columns:
            raise ValueError(
                f"Missing required MoE columns: {missing_columns}. "
                f"Found legacy '{legacy_col}' column which is no longer supported. "
                f"Re-run MoE profiling with split gating scopes enabled to generate "
                f"'moe_gating_linear' and 'moe_gating_routing_topk' columns."
            )
        else:
            raise ValueError(
                f"Missing required MoE columns: {missing_columns}. "
                f"Re-run MoE profiling with split gating scopes enabled."
            )


class MoeDatasetTraining:
    """MoE profiling dataset admission and per-operator training."""

    def _train_model(self, model_name, df, feature_cols, target_col, persist_exact_lookup=True, **fit_arguments):
        input_file = fit_arguments.get("input_file")
        prev_input_file = getattr(self, "_active_training_input_file", None)
        if input_file is not None:
            self._active_training_input_file = input_file
        try:
            if (model_name != "moe_grouped_gemm"
                    or not getattr(getattr(self, "_replica_config", None), "moe_skip_padding", False)):
                return super()._train_model(model_name, df, feature_cols, target_col, persist_exact_lookup, **fit_arguments)
            from frontier.execution_time_predictor.moe_empty_launch import split_empty_launch_rows
            loaded, table = split_empty_launch_rows(df)
            self._moe_empty_training_table = table
            try:
                model = super()._train_model(
                    model_name, loaded, feature_cols, target_col, persist_exact_lookup, **fit_arguments)
            finally:
                self._moe_empty_training_table = None
            model._frontier_moe_empty_launch_table = table
            self._store_model_in_cache(model_name, model._frontier_model_hash, model)
            return model
        finally:
            if input_file is not None:
                self._active_training_input_file = prev_input_file

    def _get_model_hash(self, model_name, df=None):
        model_hash = super()._get_model_hash(model_name, df)
        table = getattr(self, "_moe_empty_training_table", None)
        if table is not None and model_name in ("moe_grouped_gemm", "moe_grouped_gemm_kernel_count"):
            model_hash = hashlib.md5(f"{model_hash}_moe_skip_padding_{table.cache_identity()}".encode()).hexdigest()[:8]
        return model_hash

    def _validate_moe_dataset_contract(
        self,
        moe_df: pd.DataFrame,
        moe_input_file: str,
        model_names: List[str],
        moe_tp_size: int,
        moe_ep_size: int,
    ) -> pd.DataFrame:
        """Validate independent-training rows before selecting operator inputs."""
        _validate_moe_columns(moe_df)
        required_columns = [
            "num_experts",
            "router_topk",
            "hidden_dim",
            "expert_hidden_dim",
            "num_tensor_parallel_workers",
            "expert_parallel_size",
        ]
        missing_columns = [col for col in required_columns if col not in moe_df.columns]
        if missing_columns:
            raise ValueError(
                f"MoE dataset contract validation failed for {moe_input_file}: "
                f"missing required columns {missing_columns}."
            )

        model_config = self._model_config
        base_df = moe_df[
            (moe_df["num_experts"] == model_config.num_experts)
            & (moe_df["router_topk"] == model_config.num_experts_per_tok)
            & (moe_df["hidden_dim"] == model_config.embedding_dim)
            & (moe_df["expert_hidden_dim"] == model_config.mlp_hidden_dim)
        ].copy()

        if len(base_df) == 0:
            raise ValueError(
                "MoE dataset contract validation failed: no rows match model configuration in "
                f"{moe_input_file}. Required: num_experts={model_config.num_experts}, "
                f"router_topk={model_config.num_experts_per_tok}, hidden_dim={model_config.embedding_dim}, "
                f"expert_hidden_dim={model_config.mlp_hidden_dim}."
            )

        available_pairs = sorted(
            {
                (int(tp), int(ep))
                for tp, ep in base_df[
                    ["num_tensor_parallel_workers", "expert_parallel_size"]
                ].drop_duplicates().itertuples(index=False, name=None)
            }
        )
        requested_routing_runtime_path = (
            self._get_requested_moe_gating_routing_runtime_path()
        )

        missing_requirements: List[str] = []
        for model_name in model_names:
            base_model_name = get_moe_gating_base_model_name(model_name)
            if base_model_name == "moe_shuffling" and moe_permutation_is_fused(base_df):
                continue
            tp_key = self._get_moe_op_tp_key(
                base_model_name,
                moe_tp_size,
                cluster_type=getattr(self, "_cluster_type", None),
            )
            requirement_parts = [f"TP={tp_key}"]
            if self._is_moe_op_ep_agnostic(base_model_name):
                op_df = base_df[base_df["num_tensor_parallel_workers"] == tp_key]
                requirement_parts.append("EP=ANY")
            else:
                op_df = base_df[
                    (base_df["num_tensor_parallel_workers"] == tp_key)
                    & (base_df["expert_parallel_size"] == moe_ep_size)
                ]
                requirement_parts.append(f"EP={moe_ep_size}")
            if base_model_name == "moe_gating_routing_topk":
                op_df = filter_moe_gating_routing_topk_rows(
                    op_df,
                    requested_runtime_path=requested_routing_runtime_path,
                    source_name=moe_input_file,
                )
                requirement_parts.append(
                    f"routing_runtime_path={requested_routing_runtime_path}"
                )
            if _is_moe_gating_family_model_name(base_model_name):
                op_df = filter_moe_gating_rows_by_runtime_context(
                    op_df,
                    requested_context=DEFAULT_MOE_GATING_RUNTIME_CONTEXT,
                    source_name=moe_input_file,
                )
                requirement_parts.append(
                    "gating_runtime_context="
                    f"{DEFAULT_MOE_GATING_RUNTIME_CONTEXT}"
                )
            requirement = ", ".join(requirement_parts)
            if len(op_df) == 0:
                missing_requirements.append(f"{model_name} requires {requirement}")
                continue
            target_col = f"time_stats.{base_model_name}.median"
            if op_df[target_col].dropna().empty:
                missing_requirements.append(
                    f"{model_name} requires {requirement}, target={target_col} "
                    "to contain at least one non-NaN row"
                )

        if missing_requirements:
            requirement_text = "\n  - ".join(missing_requirements)
            raise ValueError(
                "MoE dataset contract validation failed before training.\n"
                f"File: {moe_input_file}\n"
                "Missing op-level key coverage:\n"
                f"  - {requirement_text}\n"
                f"Available (TP, EP) pairs for matched model rows: {available_pairs}"
            )

        return base_df

    def _train_moe_models(self) -> Dict[str, BaseEstimator]:
        """Train MoE-specific models (gating, shuffling, grouped_gemm) for independent training mode.

        Features per operator follow select_moe_operator_features.
        """
        models = {}
        moe_input_file = getattr(self, "_moe_input_file", "/synthetic/moe.csv")
        policy = getattr(self, "_admission_policy", None)
        snapshot = getattr(self, "_admission_snapshot", None)

        present, _ = has_admitted_or_present_input(
            moe_input_file,
            policy=policy,
            snapshot=snapshot,
            producer_family="moe",
        )
        if not present:
            logger.warning(f"MoE input file does not exist: {moe_input_file}")
            return models

        moe_df = read_admitted_csv(
            moe_input_file,
            policy=policy,
            snapshot=snapshot,
            producer_family="moe",
        )
        from frontier.moe_routing_runtime import validate_moe_prediction_coverage_rows
        validate_moe_prediction_coverage_rows(moe_df)
        if "moe_prediction_coverage" in moe_df or resolve_routing_count_policy(
                getattr(self, "_moe_routing_distribution_type", "balanced")).requires_source:
            raise ValueError("MoE operator_curves require the shared ExecutionTimePredictionModelManager")
        if TYPED_OPERATOR_CONTRACTS_COLUMN in moe_df.columns:
            # Validate every row before scalar or TP/EP filtering can hide a
            # malformed typed contract.
            moe_df[TYPED_OPERATOR_CONTRACTS_COLUMN].map(
                lambda raw_contracts: validate_typed_operator_contracts(
                    raw_contracts,
                    model_config=self._model_config,
                )
            )

        metadata = self._get_profiling_metadata(moe_df, moe_input_file)
        self._validate_active_measurement_type(metadata, moe_input_file)

        tp_col = "num_tensor_parallel_workers"
        ep_col = "expert_parallel_size"
        moe_tp_size = self._replica_config.moe_tensor_parallel_size
        moe_ep_size = self._replica_config.moe_expert_parallel_size

        if tp_col not in moe_df.columns:
            raise ValueError(
                f"Required column '{tp_col}' is missing in {moe_input_file}. "
                "Re-run MoE profiling with TP metadata enabled."
            )
        if ep_col not in moe_df.columns:
            raise ValueError(
                f"Required column '{ep_col}' is missing in {moe_input_file}. "
                "Re-run MoE profiling with EP metadata enabled."
            )

        base_model_names = _get_moe_family_model_names()
        model_names = list(base_model_names)
        model_filtered_df = self._validate_moe_dataset_contract(
            moe_df,
            moe_input_file,
            base_model_names,
            moe_tp_size,
            moe_ep_size,
        )
        if should_enable_prefill_hot_moe_gating_contract(
            model_config=self._model_config,
        ):
            if has_prefill_hot_moe_gating_rows(model_filtered_df):
                model_names.extend(_get_prefill_hot_moe_gating_model_names())
            else:
                logger.warning(
                    "Prefill-hot gating contract is enabled for model=%s, but "
                    "dataset %s has no usable prefill_hot rows; skipping "
                    "__prefill_hot pseudo-model training.",
                    self._replica_config.model_name,
                    moe_input_file,
                )

        self._register_profiling_metadata_for_ops(
            model_names, metadata, moe_input_file
        )

        requested_routing_runtime_path = (
            self._get_requested_moe_gating_routing_runtime_path()
        )
        moe_df_cache: Dict[
            tuple[int, Optional[int], Optional[str], Optional[str]], pd.DataFrame
        ] = {}

        def _get_moe_df_for_op(
            model_name: str,
        ) -> tuple[pd.DataFrame, int, Optional[int]]:
            base_model_name = get_moe_gating_base_model_name(model_name)
            tp_key = self._get_moe_op_tp_key(
                base_model_name,
                moe_tp_size,
                cluster_type=getattr(self, "_cluster_type", None),
            )
            ep_key: Optional[int]
            if self._is_moe_op_ep_agnostic(base_model_name):
                ep_key = None
            else:
                ep_key = moe_ep_size
            runtime_path_key: Optional[str] = None
            if base_model_name == "moe_gating_routing_topk":
                runtime_path_key = requested_routing_runtime_path
            gating_context_key: Optional[str] = None
            if _is_moe_gating_family_model_name(base_model_name):
                gating_context_key = DEFAULT_MOE_GATING_RUNTIME_CONTEXT
                if model_name.endswith("__prefill_hot"):
                    gating_context_key = PREFILL_HOT_MOE_GATING_RUNTIME_CONTEXT
            cache_key = (tp_key, ep_key, runtime_path_key, gating_context_key)
            if cache_key not in moe_df_cache:
                filtered_df = model_filtered_df[
                    model_filtered_df[tp_col] == tp_key
                ].copy()
                if ep_key is not None:
                    filtered_df = filtered_df[
                        filtered_df[ep_col] == ep_key
                    ].copy()
                if runtime_path_key is not None:
                    filtered_df = filter_moe_gating_routing_topk_rows(
                        filtered_df,
                        requested_runtime_path=runtime_path_key,
                        source_name=moe_input_file,
                    )
                if gating_context_key is not None:
                    filtered_df = filter_moe_gating_rows_by_runtime_context(
                        filtered_df,
                        requested_context=gating_context_key,
                        source_name=moe_input_file,
                    )
                if len(filtered_df) == 0:
                    ep_desc = "ANY" if ep_key is None else str(ep_key)
                    raise ValueError(
                        f"No MoE data after filtering for TP={tp_key}, EP={ep_desc}. "
                        f"Requested by op-level TP mapping in {moe_input_file}."
                    )
                filtered_df["num_tokens_rounded"] = filtered_df["num_tokens"].apply(
                    lambda x: max(1, round(x / 8) * 8)
                )
                moe_df_cache[cache_key] = filtered_df
            return moe_df_cache[cache_key], tp_key, ep_key

        for model_name in model_names:
            try:
                op_df, moe_tp_key, moe_ep_key = _get_moe_df_for_op(model_name)
            except PrefillHotRowsUnavailableError as exc:
                logger.warning(
                    "Skipping %s because prefill-hot gating rows are unavailable "
                    "for the requested TP/EP slice (%s).",
                    model_name,
                    exc,
                )
                continue
            target_op_name = get_moe_gating_base_model_name(model_name)
            permutation_fused = moe_permutation_is_fused(op_df)
            if model_name == "moe_shuffling" and permutation_fused:
                continue
            target_col = f"time_stats.{target_op_name}.median"
            if target_col not in op_df.columns:
                ep_desc = "ANY" if moe_ep_key is None else str(moe_ep_key)
                raise ValueError(
                    f"Column '{target_col}' not found in MoE dataframe for TP={moe_tp_key}, EP={ep_desc}. "
                    "Re-run MoE profiling with split gating columns."
                )

            op_df, feature_cols = select_moe_operator_features(model_name, op_df)
            logger.info(f"  {model_name}: features {feature_cols} (TP={moe_tp_key})")

            models[model_name] = train_moe_operator(
                self._train_model, model_name=model_name, df=op_df, feature_cols=feature_cols,
                target_col=target_col, permutation_fused=permutation_fused,
                resolve_layer_contract=self._resolve_typed_linear_contract, input_file=self._moe_input_file,
            )
            logger.info(f"Trained MoE model: {model_name}")

        return models

    def _register_additional_profiling_metadata_from_files(self) -> None:
        moe_input_file = self._moe_input_file
        policy = getattr(self, "_admission_policy", None)
        snapshot = getattr(self, "_admission_snapshot", None)
        if resolve_routing_count_policy(getattr(self, "_moe_routing_distribution_type", "balanced")).requires_source:
            from frontier.moe_routing_runtime import filter_moe_operator_rows

            rows = read_admitted_csv(
                moe_input_file,
                policy=policy,
                snapshot=snapshot,
                producer_family="moe",
            )
            for group in position_moe_operator_facts(rows, self._replica_config):
                for name, facts in group.items():
                    selected = filter_moe_operator_rows(rows, operator_facts=facts,
                        requested_runtime_path=facts["native_context"]["routing_runtime_path"], source_name=moe_input_file)
                    metadata = self._get_profiling_metadata(selected, moe_input_file)
                    self._register_profiling_metadata_for_ops([name], replace(metadata, profiling_precision=facts["precision"]), moe_input_file)
            return
        model_names = _get_moe_family_model_names()
        if should_enable_prefill_hot_moe_gating_contract(
            model_config=self._model_config,
        ):
            include_prefill_hot_models = False
            present, _ = has_admitted_or_present_input(
                moe_input_file,
                policy=policy,
                snapshot=snapshot,
                producer_family="moe",
            )
            moe_df = (
                read_admitted_csv(
                    moe_input_file,
                    policy=policy,
                    snapshot=snapshot,
                    producer_family="moe",
                )
                if present
                else None
            )
            if moe_df is not None:
                if TYPED_OPERATOR_CONTRACTS_COLUMN in moe_df.columns:
                    moe_df[TYPED_OPERATOR_CONTRACTS_COLUMN].map(
                        lambda raw_contracts: validate_typed_operator_contracts(
                            raw_contracts,
                            model_config=self._model_config,
                        )
                    )
                include_prefill_hot_models = has_prefill_hot_moe_gating_rows(moe_df)
            if include_prefill_hot_models:
                model_names.extend(_get_prefill_hot_moe_gating_model_names())
        self._register_profiling_metadata_from_file(moe_input_file, model_names)

    def _train_models(self) -> Dict[str, BaseEstimator]:
        """Override to include MoE model training for independent training mode."""
        models = super()._train_models()

        if self._get_attention_family().family_id == "deepseek_v4_attention":
            return models
        if self._model_manager is None:
            moe_models = self._train_moe_models()
            models.update(moe_models)
            logger.info(f"Trained MoE models independently: {list(moe_models.keys())}")
        else:
            logger.info("MoE models loaded from ExecutionTimePredictionModelManager.")

        return models

    def _predict_for_compute_models(self) -> Dict[str, Any]:
        predictions = super()._predict_for_compute_models()
        extra_model_names = _get_prefill_hot_moe_gating_model_names()
        num_token_range = np.arange(1, self._max_tokens + 1)
        X = pd.DataFrame({"num_tokens": num_token_range})
        for model_name in extra_model_names:
            if model_name not in self._models:
                continue
            model = self._models[model_name]
            predictions[model_name] = self._get_model_prediction(
                model_name, model, X
            )
        if getattr(self._models.get("moe_grouped_gemm"), "_frontier_moe_permutation_fused", False):
            predictions["moe_shuffling"] = {"_permutation_fused": True}
        return predictions
