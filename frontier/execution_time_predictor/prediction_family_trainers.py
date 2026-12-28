"""Per-family training of the execution-time prediction models.

One method per operator family: dense FFN and MoE, dense MLP, attention,
latent MLA attention, residual, pipeline- and tensor-parallel communication,
and CPU overhead.  Each selects the rows its family owns, builds the feature
frame, and hands one model at a time to the shared fitting routine.
"""

import functools
import json
import os
import numpy as np
import pandas as pd

from frontier.attention.families import (
    DENSE_ATTENTION_FAMILY,
    DENSE_ATTENTION_KV_CACHE_EXTRACT,
    LATENT_MLA_ATTENTION_FAMILY,
)
from frontier.attention.model_binding import resolve_runtime_attention_family
from frontier.attention.ops import AttentionMemoryLayout, AttentionOperatorRole
from frontier.attention.profiling_mapping import (
    get_enabled_predictor_median_columns,
    get_enabled_predictor_metric_name_by_role,
    get_enabled_predictor_metric_names,
    get_enabled_shared_predictor_feature_columns,
    validate_attention_profiling_dataframe,
)
from frontier.attention.string_coercion import coerce_truthy_int
from frontier.config import global_vars
from frontier.execution_time_predictor.cache_io import resolve_provenance_cache_identity_for_inputs
from frontier.execution_time_predictor.kernel_gap import KernelCountTraining
from frontier.execution_time_predictor.moe_dataset_training import (
    train_moe_operator,
    select_moe_operator_features,
)
from frontier.execution_time_predictor.per_unit_times import (
    EstimatorUndefined,
    PerUnitTimeRegressor,
    SmallestCalls,
    work_counts_of_calls,
)
from frontier.execution_time_predictor.profiling_dataframe_loaders import (
    dense_attention_rows,
    load_cpu_overhead_dataframe,
)
from frontier.execution_time_predictor.prediction_model_identity import (
    _add_layer_contract_to_training_context,
    _build_exact_feature_lookup,
    _get_contract_hash,
    _get_moe_family_model_names,
    _get_prefill_hot_moe_gating_model_names,
    _is_moe_gating_family_model_name,
    _layer_contract_kwargs,
    _normalize_layer_contract_context,
    _resolve_model_architecture_profile,
    _resolve_model_architecture_profile_id,
    _serialize_selected_layer_cache_identity,
)
from frontier.operator_work.attention import (
    attention_smallest_calls,
    attention_work_of_profiling_rows,
    decode_work_counts_to_fit,
    prefill_work_counts_to_fit,
)
from frontier.logger import init_logger
from frontier.model_architectures import ResolvedLayerContract
from frontier.moe_gating_runtime import (
    DEFAULT_MOE_GATING_RUNTIME_CONTEXT,
    PREFILL_HOT_MOE_GATING_RUNTIME_CONTEXT,
    PrefillHotRowsUnavailableError,
    filter_moe_gating_rows_by_runtime_context,
    get_moe_gating_base_model_name,
    has_prefill_hot_moe_gating_rows,
    should_enable_prefill_hot_moe_gating_contract,
)
from frontier.moe_routing_policy import resolve_routing_count_policy
from frontier.moe_routing_runtime import (
    filter_moe_gating_routing_topk_rows,
    resolve_moe_gating_routing_runtime_path,
)
from frontier.operators.families import (
    FFN_FAMILY,
    SHARE_EXPERT_FAMILY,
    STEP5_FFN_FAMILY,
    get_family_profiling_names,
)
from frontier.profiling.cpu_overhead.validation import cpu_overhead_feature_columns, cpu_overhead_model_names
from frontier.provenance.admission import has_admitted_or_present_input
from frontier.spec_decode.runtime import is_target_embedded_mtp_enabled
from frontier.types import ClusterType, MeasurementType
from frontier.utils.admitted_io import read_admitted_csv
from sklearn.base import BaseEstimator
from sklearn.model_selection import GridSearchCV
from typing import Any, Dict, List, Optional, Sequence, Tuple


logger = init_logger(__name__)


def operator_training_rows(
    model_name: str, df: pd.DataFrame, feature_cols: List[str], target_col: str,
    smallest_calls: Optional[SmallestCalls],
) -> pd.DataFrame:
    """The rows a model is trained on: those without a missing feature or measured time.

    A per-unit fit keeps a row without a measured time: it refuses to train on one instead of leaving it out.
    """
    required_cols = feature_cols + ([target_col] if smallest_calls is None else [])
    nan_row_mask = df[required_cols].isna().any(axis=1)
    nan_row_count = int(nan_row_mask.sum())
    if nan_row_count > 0:
        logger.warning(
            "Dropping %d/%d rows with NaN feature/target values before training %s "
            "(target=%s).",
            nan_row_count,
            len(df),
            model_name,
            target_col,
        )
        df = df.loc[~nan_row_mask].copy()
    if len(df) == 0:
        raise ValueError(
            f"Training data for model {model_name} is empty after dropping NaN rows "
            f"(target={target_col})."
        )
    return df


def fit_operator_model(
    model_name: str, features: pd.DataFrame, target: pd.Series, model_hash: str,
    estimator_and_params: Tuple[BaseEstimator, Dict[str, Any]], get_scorer,
    k_fold_cv_splits: int, num_training_job_threads: int,
    *, smallest_calls: Optional[SmallestCalls] = None, ratio_only_columns: int = 0,
    input_file: Optional[str] = None,
) -> BaseEstimator:
    """Fit the predictor type's regressor to an operator's measured time.

    With ``smallest_calls`` the features are work counts, but for the last
    ``ratio_only_columns``, and the model is a ``PerUnitTimeRegressor``: the
    regressor is fitted to the ratio of the measured time to the time the
    per-unit times give, and a table the per-unit times are undefined on stops
    the training.
    """
    estimator, grid_search_params = estimator_and_params

    def fit_regressor(rows, values):
        if len(rows) == 1:
            # Cross-validation needs two rows, and every grid candidate fitted on one row predicts that row's value.
            fitted = estimator.fit(rows, values)
            logger.info(f"✓ Trained model {model_name} on its single row")
            return fitted
        grid_search = GridSearchCV(
            estimator=estimator, param_grid=grid_search_params, scoring=get_scorer(),
            cv=min(k_fold_cv_splits, len(rows)), n_jobs=num_training_job_threads,
        )
        grid_search.fit(rows, values)
        logger.info(f"✓ Trained model {model_name} with MAPE {-grid_search.score(rows, values)}%")
        return grid_search.best_estimator_

    if smallest_calls is None:
        model = fit_regressor(features, target)
    else:
        measured_time = target.to_numpy(dtype=float)
        work_counts = features.columns[: len(features.columns) - ratio_only_columns]
        calls = work_counts_of_calls(smallest_calls, work_counts)
        try:
            model = PerUnitTimeRegressor.from_work_counts(
                features, measured_time, calls, fit_regressor, model_name, ratio_only_columns,
            )
        except EstimatorUndefined as undefined:
            raise EstimatorUndefined(f"{model_name} ({input_file}): {undefined}") from undefined
        model.per_unit_times.log_best_fits(model_name, features[work_counts], measured_time, work_counts)
    # Persist feature metadata for runtime on-demand prediction (e.g., moe_grouped_gemm load imbalance mode).
    model._frontier_feature_names = list(features.columns)
    model._frontier_target_col = target.name
    # Tie the trained estimator to its cache hash so prediction caches can include model identity.
    model._frontier_model_hash = model_hash
    return model


def dense_attention_kernel_fits(rows: pd.DataFrame, measurement_type: MeasurementType):
    """Yield each kernel's measured rows, counts and smallest calls in table order."""
    mixed = rows["is_true_mixed_batch"]
    prefill = ~mixed & rows["is_prefill"]
    decode = ~mixed & ~rows["is_prefill"]
    event = measurement_type in (MeasurementType.CUDA_EVENT, MeasurementType.DEVICE_EVENT)
    if not event and measurement_type != MeasurementType.KERNEL_ONLY:
        raise ValueError(f"Unsupported measurement_type={measurement_type!r}")
    standard_prefill = prefill & (rows["prefill_chunk_size"] > 0)
    if (event or prefill.any()) and not standard_prefill.any():
        raise ValueError("No standard prefill rows (prefill_chunk_size > 0) found in attention profiling data.")
    if not event and not decode.any():
        raise ValueError("No standard decode rows found in kernel-only attention profiling data.")
    multi_prefill = prefill & (rows["is_mixed_batch"] | (rows["batch_size"] > 1))
    for role, selected in (
        (AttentionOperatorRole.PREFILL_KERNEL, standard_prefill | multi_prefill | mixed),
        (AttentionOperatorRole.DECODE_KERNEL, decode | mixed),
    ):
        is_prefill = role is AttentionOperatorRole.PREFILL_KERNEL
        if not selected.any() or (is_prefill and not standard_prefill.any()):
            continue
        name = get_enabled_predictor_metric_name_by_role(DENSE_ATTENTION_FAMILY, role)
        target = f"time_stats.{name}.median"
        if not is_prefill and event and target not in rows:
            continue
        measured = rows.loc[selected].dropna(subset=[target])
        if measured.empty:
            raise ValueError(f"No measured {name} times in the selected attention rows (target={target}).")
        work = attention_work_of_profiling_rows(measured)
        columns = list((prefill_work_counts_to_fit if is_prefill else decode_work_counts_to_fit)(work))
        if is_prefill:
            for count, consequence in (
                ("prefill_requests", "a call has one fixed time whatever its number of requests"),
                ("key_tokens", "cached context is priced through query_key_pairs alone"),
            ):
                if count not in columns:
                    logger.info("%s omits %s: %s", name, count, consequence)
        elif "longest_decode_context_tokens" not in columns:
            logger.info(
                "%s omits longest_decode_context_tokens: a call is priced by its summed context "
                "whatever the lengths of its requests",
                name,
            )
        yield dict(
            model_name=name,
            df=measured.assign(**{c: work[c] for c in columns}),
            feature_cols=columns,
            target_col=target,
            smallest_calls=attention_smallest_calls(work, columns),
        )


class PredictionFamilyTrainers(KernelCountTraining):
    """Per-family model training for the execution-time predictor."""

    def _signature_provenance_suffix(
        self,
        replica_config: Any,
        paths: Sequence[Optional[str]],
        *,
        producer_family: Optional[Any] = None,
        domain: str = "compute",
    ) -> str:
        normalized_paths = tuple(os.path.abspath(os.fspath(p)) for p in paths if p)
        snapshot = getattr(self, "_admission_snapshot", None)
        has_explicit = self.__dict__.get("_has_explicit_admission_policy")
        if has_explicit is None:
            has_explicit = self.__dict__.get("_admission_policy") is not None
        prov_id = resolve_provenance_cache_identity_for_inputs(
            snapshot=snapshot,
            policy=getattr(self, "_admission_policy", None),
            has_explicit_policy=bool(has_explicit),
            paths=normalized_paths,
            producer_family=producer_family,
            compute_sku=getattr(replica_config, "device", None) if domain == "compute" else None,
            network_sku=getattr(replica_config, "network_device", None),
            uniformity_digest=getattr(self, "_uniformity_digest", None),
        )
        return json.dumps(
            {
                "paths": list(normalized_paths),
                "provenance": prov_id,
            },
            sort_keys=True,
        )

    def _train_step5_input_layernorm_for_cluster(
        self, cluster_type, replica_config, execution_time_predictor_config,
        linear_ops_file: str, trained_model_signatures: set,
    ) -> Dict[str, BaseEstimator]:
        """Fit the outside-root norm and explicitly measured optional stage scopes."""
        config = replica_config.model_config
        if _resolve_model_architecture_profile_id(config) != "step5":
            raise ValueError("Step input normalization requires the Step architecture profile")
        tp_size = self._get_linear_op_tp_key("input_layernorm", cluster_type, replica_config, config.is_moe)
        prov_suffix = self._signature_provenance_suffix(
            replica_config, (linear_ops_file,), producer_family="linear_op"
        )
        signature = ("step5_input_layernorm", replica_config.device, config.get_quant_signature(),
                     self._active_measurement_type, linear_ops_file, tp_size, prov_suffix)
        if signature in trained_model_signatures:
            self._replay_signature_cluster_bindings(cluster_type, signature)
            return {}
        frame = self._load_linear_op_df(
            linear_ops_file, tp_size, required_columns=["time_stats.input_layernorm.median"],
        )
        context = {
            "cluster_type": str(cluster_type), "raw_cluster_type": cluster_type,
            "device": replica_config.device,
            "network_device": getattr(replica_config, "network_device", None),
            "model_name": replica_config.model_name, "model_architecture_profile": "step5",
            "input_file": linear_ops_file, "tensor_parallel_size": tp_size,
            "step5_generic_compute": config,
        }
        from frontier.execution_time_predictor.step5 import (
            STEP5_STAGE_BOUNDARY_NAMES, step5_operator_training_rows,
        )

        names = ["input_layernorm", *(name for name in STEP5_STAGE_BOUNDARY_NAMES
                                     if f"time_stats.{name}.median" in frame)]
        # Validate optional explicit targets before publishing any part of this fit.
        for name in names:
            step5_operator_training_rows(name, frame, context, self._active_measurement_type)
        with self._cluster_training_scope(cluster_type, signature):
            models = {
                name: self._train_single_model(
                    name, frame, ["num_tokens"], f"time_stats.{name}.median",
                    execution_time_predictor_config, training_context=context,
                ) for name in names
            }
        trained_model_signatures.add(signature)
        return models

    def _train_ffn_models_for_cluster(self, cluster_type: ClusterType, replica_config, execution_time_predictor_config,
                                         linear_ops_file: str, moe_file: str,
                                         is_moe_model: bool, trained_model_signatures: set, *, operator_facts=None) -> Dict[str, BaseEstimator]:
        """
        Train FFN/MoE models for a specific cluster.

        This function handles FFN-related operations in the Transformer layer:
        - FFN core operations (from linear_op.csv): mlp_up_proj, mlp_down_proj, mlp_act
        - MoE core operations (from moe.csv): moe_gating_linear, moe_gating_routing_topk, moe_shuffling, moe_grouped_gemm
        - Pre-FFN normalization (from linear_op.csv): post_attention_layernorm

        Transformer layer context:
            ... → Attention → add → [post_attention_layernorm] → [FFN/MoE] → add → ...
        """
        models = {}

        if operator_facts is None and is_moe_model and resolve_routing_count_policy(getattr(replica_config, "moe_routing_distribution_type", "balanced")).requires_source:
            from frontier.execution_time_predictor.moe_dataset_training import position_moe_operator_facts
            moe_df = read_admitted_csv(
                moe_file,
                policy=getattr(self, "_admission_policy", None),
                snapshot=getattr(self, "_admission_snapshot", None),
                producer_family="moe",
            )
            for facts in position_moe_operator_facts(moe_df, replica_config):
                models.update(self._train_ffn_models_for_cluster(cluster_type, replica_config,
                    execution_time_predictor_config, linear_ops_file, moe_file, is_moe_model,
                    trained_model_signatures, operator_facts=facts))
            return models

        ffn_tp_key = self._get_ffn_tp_key(cluster_type, replica_config, is_moe_model)
        tp_size = ffn_tp_key

        # Create a signature for this FFN model configuration.
        model_config = replica_config.model_config
        model_arch = model_config.get_model_arch() if model_config is not None else "generic"
        architecture_profile_id = _resolve_model_architecture_profile_id(model_config)
        primary_contract = next(iter(operator_facts.values()))["layer_contract"] if operator_facts else self._resolve_typed_layer_contract(
            "moe_grouped_gemm" if is_moe_model else "mlp_up_proj",
            cluster_type,
            replica_config,
            is_moe_model=is_moe_model,
        )
        typed_contract_hash = tuple((name, _serialize_selected_layer_cache_identity(facts["layer_contract"]))
                                    for name, facts in operator_facts.items()) if operator_facts else self._get_ffn_contract_signature(
            cluster_type,
            replica_config,
            is_moe_model,
        )
        active_measurement_type = getattr(
            self, "_active_measurement_type", MeasurementType.CUDA_EVENT
        )
        ffn_prov_paths = (moe_file, linear_ops_file) if is_moe_model else (linear_ops_file,)
        ffn_prov_family = ("moe", "linear_op") if is_moe_model else "linear_op"
        ffn_prov_suffix = self._signature_provenance_suffix(
            replica_config, ffn_prov_paths, producer_family=ffn_prov_family
        )
        ffn_signature = (
            f"ffn_{replica_config.device}_{replica_config.model_name}_{tp_size}"
            f"_moe{is_moe_model}_arch_profile{architecture_profile_id}"
            f"_layer_contracts{typed_contract_hash}"
            f"_family{self._measurement_family_name(active_measurement_type)}"
            f"_prov{ffn_prov_suffix}"
        )
        selected_path = getattr(replica_config, "moe_gating_routing_runtime_path", None)
        if is_moe_model and selected_path is not None:
            ffn_signature += "_routing" + resolve_moe_gating_routing_runtime_path(
                getattr(replica_config, "moe_routing_distribution_type", "balanced"),
                selected_path,
            )
        if is_moe_model and getattr(replica_config, "moe_skip_padding", False):
            ffn_signature += "_moe_skip_padding"
        if operator_facts:
            ffn_signature += str(cluster_type)
            ffn_signature += json.dumps({name: dict(native_context=dict(facts["native_context"]),
                frame_scope=facts["frame_scope"], precision=facts["precision"].name,
                row_metadata=dict(facts["row_metadata"]), features=list(facts["feature_columns"]),
                gating_context=facts.get("gating_runtime_context")) for name, facts in operator_facts.items()}, sort_keys=True)

        if ffn_signature in trained_model_signatures:
            self._replay_signature_cluster_bindings(cluster_type, ffn_signature)
            logger.info(f"Skipping FFN models training for {cluster_type} - already trained with signature {ffn_signature}")
            return models

        # Build training context for error messages
        training_context = {
            'cluster_type': str(cluster_type),
            'raw_cluster_type': cluster_type,
            'device': replica_config.device,
            'network_device': getattr(replica_config, 'network_device', None),
            'model_name': replica_config.model_name,
            'tensor_parallel_size': tp_size,
            'is_moe_model': is_moe_model,
            'model_arch': model_arch,
            'model_architecture_profile': architecture_profile_id,
            'use_qk_norm': bool(getattr(model_config, 'use_qk_norm', False)),
            'moe_skip_padding': getattr(replica_config, 'moe_skip_padding', False),
        }
        if architecture_profile_id == "step5":
            training_context["step5_generic_compute"] = model_config

        # Choose input file based on model type
        if is_moe_model:
            moe_input_file = moe_file
            policy = getattr(self, "_admission_policy", None)
            snapshot = getattr(self, "_admission_snapshot", None)
            present, _ = has_admitted_or_present_input(
                moe_input_file,
                policy=policy,
                snapshot=snapshot,
                producer_family="moe",
            )
            if not present:
                raise FileNotFoundError(f"MoE input file {moe_input_file} not found")
            logger.info(f"Loading MoE data for {cluster_type} from: {moe_input_file}")
            training_context['input_file'] = moe_input_file

            # MoE core operations with per-operation feature selection
            # Split gating into moe_gating_linear and moe_gating_routing_topk (Step 1.6)
            # Aligned with frontier/training/moe_trainer.py _get_feature_cols() method
            position = resolve_routing_count_policy(getattr(replica_config, "moe_routing_distribution_type", "balanced")).requires_source
            if position and not operator_facts:
                raise ValueError("Position MoE training requires committed native row bindings before legacy enumeration")
            base_moe_model_names = list(operator_facts) if position else _get_moe_family_model_names()
            moe_model_names = list(base_moe_model_names)
            if not position and should_enable_prefill_hot_moe_gating_contract(
                model_config=model_config,
                model_arch=model_arch,
                model_name=replica_config.model_name,
            ):
                prefill_hot_probe_df = read_admitted_csv(
                    moe_input_file,
                    policy=policy,
                    snapshot=snapshot,
                    producer_family="moe",
                )
                include_prefill_hot_models = has_prefill_hot_moe_gating_rows(
                    prefill_hot_probe_df
                )

                if include_prefill_hot_models:
                    moe_model_names.extend(_get_prefill_hot_moe_gating_model_names())
                else:
                    logger.warning(
                        "Prefill-hot gating contract enabled for model=%s, but "
                        "dataset %s has no usable prefill_hot rows; skipping "
                        "__prefill_hot pseudo-models in shared-manager training.",
                        replica_config.model_name,
                        moe_input_file,
                    )
            self._validate_moe_dataset_contract(
                moe_input_file,
                replica_config,
                base_moe_model_names,
                cluster_type,
                **_layer_contract_kwargs(primary_contract),
                **({"operator_facts": operator_facts} if position else {}),
            )
            requested_routing_runtime_path = resolve_moe_gating_routing_runtime_path(
                getattr(replica_config, "moe_routing_distribution_type", "balanced"),
                selected_path,
            )

            moe_df_cache: Dict[
                Tuple[
                    int,
                    Optional[int],
                    Optional[str],
                    Optional[str],
                    Optional[str],
                ],
                pd.DataFrame,
            ] = {}

            def _get_moe_df_for_op(
                model_name: str,
            ) -> Tuple[
                pd.DataFrame,
                int,
                Optional[int],
                Optional[ResolvedLayerContract],
            ]:
                if position:
                    facts = operator_facts[model_name]
                    contract = facts["layer_contract"]
                    tp, ep = contract.tensor_parallel_size, contract.expert_parallel_size
                    op_df = self._load_moe_df(moe_input_file, replica_config, load_imbalance=False,
                        tensor_parallel_size=tp, expert_parallel_size=ep, operator_facts=facts,
                        **_layer_contract_kwargs(contract, operator_name=facts["spec"].name))
                    return op_df, tp, ep, contract
                base_model_name = get_moe_gating_base_model_name(model_name)
                op_layer_contract = self._resolve_typed_layer_contract(
                    base_model_name,
                    cluster_type,
                    replica_config,
                    is_moe_model=True,
                )
                tp_key = self._get_moe_op_tp_key(
                    base_model_name,
                    replica_config,
                    cluster_type,
                )
                if tp_key <= 0:
                    raise ValueError(
                        f"Invalid TP key for MoE training: {tp_key} (op={model_name})"
                    )

                ep_key: Optional[int]
                if self._is_moe_op_ep_agnostic(base_model_name):
                    ep_key = None
                else:
                    ep_key = replica_config.moe_expert_parallel_size

                runtime_path_key: Optional[str] = None
                if base_model_name == "moe_gating_routing_topk":
                    runtime_path_key = requested_routing_runtime_path

                gating_context_key: Optional[str] = None
                if _is_moe_gating_family_model_name(base_model_name):
                    gating_context_key = DEFAULT_MOE_GATING_RUNTIME_CONTEXT
                    if model_name.endswith("__prefill_hot"):
                        gating_context_key = PREFILL_HOT_MOE_GATING_RUNTIME_CONTEXT

                contract_identity = _serialize_selected_layer_cache_identity(
                    op_layer_contract
                )
                cache_key = (
                    tp_key,
                    ep_key,
                    runtime_path_key,
                    gating_context_key,
                    contract_identity,
                )
                if cache_key not in moe_df_cache:
                    op_df = self._load_moe_df(
                        moe_input_file,
                        replica_config,
                        load_imbalance=False,
                        tensor_parallel_size=tp_key,
                        expert_parallel_size=ep_key,
                        **_layer_contract_kwargs(
                            op_layer_contract,
                            operator_name=base_model_name,
                        ),
                    )
                    if runtime_path_key is not None:
                        op_df = filter_moe_gating_routing_topk_rows(
                            op_df,
                            requested_runtime_path=runtime_path_key,
                            source_name=moe_input_file,
                        )
                    if gating_context_key is not None:
                        op_df = filter_moe_gating_rows_by_runtime_context(
                            op_df,
                            requested_context=gating_context_key,
                            source_name=moe_input_file,
                        )
                    moe_df_cache[cache_key] = op_df
                    ep_desc = "ANY" if ep_key is None else str(ep_key)
                    logger.info(
                        f"Loaded {len(moe_df_cache[cache_key])} rows for MoE training "
                        f"(op={model_name}, tp_key={tp_key}, ep_key={ep_desc}, "
                        f"routing_runtime_path={runtime_path_key or 'ANY'}, "
                        f"gating_runtime_context={gating_context_key or 'ANY'}, "
                        "auto feature mode)"
                    )
                return moe_df_cache[cache_key], tp_key, ep_key, op_layer_contract

            for model_name in moe_model_names:
                model_signature = f"{model_name}_{ffn_signature}"
                if model_signature in trained_model_signatures:
                    self._replay_signature_cluster_bindings(cluster_type, model_signature)
                else:
                    try:
                        (
                            op_moe_df,
                            moe_tp_key,
                            moe_ep_key,
                            op_layer_contract,
                        ) = _get_moe_df_for_op(model_name)
                    except PrefillHotRowsUnavailableError as exc:
                        logger.warning(
                            "Skipping %s because prefill-hot gating rows are unavailable "
                            "for the requested TP/EP slice (%s).",
                            model_name,
                            exc,
                        )
                        continue
                    op_training_context = _add_layer_contract_to_training_context(
                        training_context,
                        op_layer_contract,
                    )
                    op_training_context['tensor_parallel_size'] = moe_tp_key
                    op_training_context['expert_parallel_size'] = (
                        "ANY" if moe_ep_key is None else moe_ep_key
                    )

                    from frontier.moe_routing_runtime import moe_permutation_is_fused

                    permutation_fused = moe_permutation_is_fused(op_moe_df)
                    if model_name == "moe_shuffling" and permutation_fused:
                        continue
                    op_moe_df, op_feature_cols = select_moe_operator_features(
                        model_name, op_moe_df, operator_facts=operator_facts[model_name] if position else None,
                    )
                    logger.info(
                        f"  {model_name}: features {op_feature_cols} (TP={moe_tp_key})"
                    )

                    # Store feature_cols in training_context for this specific operation
                    op_training_context['feature_cols'] = op_feature_cols

                    if position:
                        op_training_context["operator_facts"] = operator_facts[model_name]
                    target_op_name = operator_facts[model_name]["spec"].profiling_name() if position else get_moe_gating_base_model_name(model_name)
                    train_kwargs: Dict[str, Any] = dict(
                        model_name=model_name,
                        df=op_moe_df,
                        feature_cols=op_feature_cols,
                        target_col=f"time_stats.{target_op_name}.median",
                        execution_time_predictor_config=execution_time_predictor_config,
                        training_context=op_training_context,
                    )
                    train_kwargs.update(_layer_contract_kwargs(op_layer_contract))
                    with self._cluster_training_scope(cluster_type, ffn_signature), self._cluster_training_scope(cluster_type, model_signature):
                        models[model_name] = train_moe_operator(
                            self._train_single_model, **train_kwargs, permutation_fused=permutation_fused,
                            native_context=operator_facts[model_name]["native_context"]
                            if position and not operator_facts[model_name]["spec"].ep_agnostic else None,
                        )
                    trained_model_signatures.add(model_signature)
                    logger.info(f"Trained {model_name} for {cluster_type} with features: {op_feature_cols}")

            # Step2Mini/Step3 share_expert operations (forward_3: shared expert alongside routed experts)
            model_config = replica_config.model_config
            if model_config is not None and model_config.supports_share_expert():
                # share_expert operations are trained from linear_op.csv (not moe.csv)
                present, _ = has_admitted_or_present_input(
                    linear_ops_file,
                    policy=policy,
                    snapshot=snapshot,
                    producer_family="linear_op",
                )
                if not present:
                    raise FileNotFoundError(
                        f"Linear ops input file {linear_ops_file} not found for share_expert"
                    )

                step2mini_share_expert_model_names = list(
                    get_family_profiling_names(SHARE_EXPERT_FAMILY)
                )
                if not step2mini_share_expert_model_names:
                    raise ValueError("Shared-expert operator family has no profiling names")
                share_expert_tp_key = self._get_linear_op_tp_key(
                    step2mini_share_expert_model_names[0],
                    cluster_type,
                    replica_config,
                    is_moe_model,
                )
                shared_layer_contract = self._resolve_typed_layer_contract(
                    step2mini_share_expert_model_names[0],
                    cluster_type,
                    replica_config,
                    is_moe_model=True,
                )
                if (
                    shared_layer_contract is None
                    and _resolve_model_architecture_profile(model_config) is not None
                ):
                    raise ValueError(
                        "Missing shared layer contract for share-expert training"
                    )
                share_expert_linear_ops_df = self._load_linear_op_df(
                    linear_ops_file,
                    share_expert_tp_key,
                    **_layer_contract_kwargs(
                        shared_layer_contract,
                        operator_name=step2mini_share_expert_model_names[0],
                    ),
                )
                logger.info(f"Loaded {len(share_expert_linear_ops_df)} rows for share_expert training")

                for model_name in step2mini_share_expert_model_names:
                    model_signature = f"{model_name}_{ffn_signature}"
                    if model_signature in trained_model_signatures:
                        self._replay_signature_cluster_bindings(cluster_type, model_signature)
                    else:
                        # Update training context to reflect linear_op.csv source.
                        shared_training_context = _add_layer_contract_to_training_context(
                            training_context,
                            shared_layer_contract,
                        )
                        shared_training_context['input_file'] = linear_ops_file
                        shared_training_context['tensor_parallel_size'] = share_expert_tp_key
                        target_col = f"time_stats.{model_name}.median"
                        if target_col not in share_expert_linear_ops_df.columns:
                            raise ValueError(
                                f"share_expert operation '{model_name}' column '{target_col}' not found in profiling data. "
                                f"Ensure profiling was run with a model architecture that includes share_expert. "
                                f"Available columns: {list(share_expert_linear_ops_df.columns)}"
                            )
                        train_kwargs: Dict[str, Any] = dict(
                            model_name=model_name,
                            df=share_expert_linear_ops_df,
                            feature_cols=["num_tokens"],
                            target_col=target_col,
                            execution_time_predictor_config=execution_time_predictor_config,
                            training_context=shared_training_context,
                        )
                        train_kwargs.update(
                            _layer_contract_kwargs(shared_layer_contract)
                        )
                        with self._cluster_training_scope(cluster_type, ffn_signature), self._cluster_training_scope(cluster_type, model_signature):
                            models[model_name] = self._train_single_model(
                                **train_kwargs,
                            )
                        trained_model_signatures.add(model_signature)
                        logger.info(f"Trained {model_name} for {cluster_type}")

            # Mixed-layer MoE models (for example step-moe-noquant) also have
            # dense boundary layers.  Train these additions after the legacy
            # MoE/share-expert families so RandomForest training order remains
            # compatible with the historical predictor artifact contract.
            if self._is_mixed_layer_moe_model(model_config, is_moe_model):
                dense_ffn_tp_key = self._get_ffn_tp_key(
                    cluster_type, replica_config, is_moe_model=False
                )
                dense_layer_contract = self._resolve_typed_layer_contract(
                    "mlp_up_proj",
                    cluster_type,
                    replica_config,
                    is_moe_model=False,
                )
                dense_prov_suffix = self._signature_provenance_suffix(
                    replica_config, (linear_ops_file,), producer_family="linear_op"
                )
                dense_ffn_signature = (
                    f"ffn_{replica_config.device}_{replica_config.model_name}_{dense_ffn_tp_key}"
                    f"_moeFalse_arch_profile{architecture_profile_id}"
                    f"_layer_contracts{_get_contract_hash(dense_layer_contract)}"
                    f"_family{self._measurement_family_name(active_measurement_type)}"
                    f"_prov{dense_prov_suffix}"
                )
                dense_training_context = dict(training_context)
                dense_training_context["is_moe_model"] = False
                dense_training_context["tensor_parallel_size"] = dense_ffn_tp_key
                dense_training_context = _add_layer_contract_to_training_context(
                    dense_training_context,
                    dense_layer_contract,
                )
                self._train_dense_mlp_models_for_cluster(
                    cluster_type=cluster_type,
                    replica_config=replica_config,
                    execution_time_predictor_config=execution_time_predictor_config,
                    linear_ops_file=linear_ops_file,
                    ffn_signature=dense_ffn_signature,
                    ffn_tp_key=dense_ffn_tp_key,
                    training_context=dense_training_context,
                    trained_model_signatures=trained_model_signatures,
                    models=models,
                    layer_contract=dense_layer_contract,
                )
        else:
            self._train_dense_mlp_models_for_cluster(
                cluster_type=cluster_type,
                replica_config=replica_config,
                execution_time_predictor_config=execution_time_predictor_config,
                linear_ops_file=linear_ops_file,
                ffn_signature=ffn_signature,
                ffn_tp_key=ffn_tp_key,
                training_context=training_context,
                trained_model_signatures=trained_model_signatures,
                models=models,
                layer_contract=primary_contract,
            )

        # Pre-FFN normalization (post_attention_layernorm) - always from linear_op.csv
        present, _ = has_admitted_or_present_input(
            linear_ops_file,
            policy=getattr(self, "_admission_policy", None),
            snapshot=getattr(self, "_admission_snapshot", None),
            producer_family="linear_op",
        )
        if not present:
            raise FileNotFoundError(f"Linear ops input file {linear_ops_file} not found for post_attention_layernorm")
        layernorm_tp_key = self._get_linear_op_tp_key(
            "post_attention_layernorm",
            cluster_type,
            replica_config,
            is_moe_model,
        )
        linear_ops_df = self._load_linear_op_df(linear_ops_file, layernorm_tp_key)
        layernorm_context = dict(training_context)
        layernorm_context["input_file"] = linear_ops_file
        layernorm_context["tensor_parallel_size"] = layernorm_tp_key

        layernorm_model_name = "post_attention_layernorm"
        layernorm_signature = f"{layernorm_model_name}_{ffn_signature}"
        if layernorm_signature in trained_model_signatures:
            self._replay_signature_cluster_bindings(cluster_type, layernorm_signature)
        else:
            with self._cluster_training_scope(cluster_type, ffn_signature), self._cluster_training_scope(cluster_type, layernorm_signature):
                models[layernorm_model_name] = self._train_single_model(
                    model_name=layernorm_model_name,
                    df=linear_ops_df,
                    feature_cols=["num_tokens"],
                    target_col=f"time_stats.{layernorm_model_name}.median",
                    execution_time_predictor_config=execution_time_predictor_config,
                    training_context=layernorm_context,
                )
            trained_model_signatures.add(layernorm_signature)
            logger.info(f"Trained {layernorm_model_name} for {cluster_type}")

        if architecture_profile_id == "step5":
            for name in get_family_profiling_names(STEP5_FFN_FAMILY):
                signature = f"{name}_{ffn_signature}"
                if signature in trained_model_signatures:
                    self._replay_signature_cluster_bindings(cluster_type, signature)
                    continue
                with self._cluster_training_scope(cluster_type, ffn_signature), self._cluster_training_scope(cluster_type, signature):
                    models[name] = self._train_single_model(
                        name, linear_ops_df, ["num_tokens"], f"time_stats.{name}.median",
                        execution_time_predictor_config, training_context=layernorm_context,
                    )
                trained_model_signatures.add(signature)

        # Mark this FFN configuration as trained
        trained_model_signatures.add(ffn_signature)
        return models

    def _train_dense_mlp_models_for_cluster(
        self,
        *,
        cluster_type: ClusterType,
        replica_config,
        execution_time_predictor_config,
        linear_ops_file: str,
        ffn_signature: str,
        ffn_tp_key: int,
        training_context: Dict[str, Any],
        trained_model_signatures: set,
        models: Dict[str, BaseEstimator],
        layer_contract: Optional[ResolvedLayerContract] = None,
    ) -> None:
        """Materialize dense MLP predictors from the linear-op profile."""
        present, _ = has_admitted_or_present_input(
            linear_ops_file,
            policy=getattr(self, "_admission_policy", None),
            snapshot=getattr(self, "_admission_snapshot", None),
            producer_family="linear_op",
        )
        if not present:
            raise FileNotFoundError(f"Linear ops input file {linear_ops_file} not found")
        if (
            layer_contract is None
            and _resolve_model_architecture_profile(
                getattr(replica_config, "model_config", None)
            )
            is not None
        ):
            layer_contract = self._resolve_typed_layer_contract(
                "mlp_up_proj",
                cluster_type,
                replica_config,
                is_moe_model=False,
            )
        if (
            layer_contract is not None
            and layer_contract.tensor_parallel_size is not None
            and layer_contract.tensor_parallel_size != ffn_tp_key
        ):
            raise ValueError(
                "Dense FFN training TP conflicts with its typed layer contract: "
                f"ffn_tp_key={ffn_tp_key}, "
                f"contract_tp={layer_contract.tensor_parallel_size}"
            )
        logger.info(f"Loading MLP data for {cluster_type} from: {linear_ops_file}")
        dense_model_names = tuple(get_family_profiling_names(FFN_FAMILY))
        if not dense_model_names:
            raise ValueError("FFN operator family has no profiling names")
        linear_ops_df = self._load_linear_op_df(
            linear_ops_file,
            ffn_tp_key,
            **_layer_contract_kwargs(
                layer_contract,
                operator_name=dense_model_names[0],
            ),
        )
        logger.info(f"Loaded {len(linear_ops_df)} rows for MLP training")
        dense_training_context = _add_layer_contract_to_training_context(
            training_context,
            layer_contract,
        )
        dense_training_context["input_file"] = linear_ops_file
        dense_training_context["tensor_parallel_size"] = ffn_tp_key

        missing_standard_columns = [
            f"time_stats.{model_name}.median"
            for model_name in dense_model_names
            if f"time_stats.{model_name}.median" not in linear_ops_df.columns
        ]
        if missing_standard_columns:
            model_config = getattr(replica_config, "model_config", None)
            supports_share_expert = bool(
                model_config is not None
                and model_config.supports_share_expert()
            )
            if supports_share_expert:
                logger.info(
                    "Skipping standard dense MLP training for %s: profile provides "
                    "shared-expert operations instead; missing columns=%s",
                    cluster_type,
                    missing_standard_columns,
                )
                return
            raise ValueError(
                "Dense MLP profiling data is incomplete; missing columns: "
                + ", ".join(missing_standard_columns)
            )

        for model_name in dense_model_names:
            model_signature = f"{model_name}_{ffn_signature}"
            if model_signature in trained_model_signatures:
                self._replay_signature_cluster_bindings(cluster_type, model_signature)
                continue
            train_kwargs: Dict[str, Any] = dict(
                model_name=model_name,
                df=linear_ops_df,
                feature_cols=["num_tokens"],
                target_col=f"time_stats.{model_name}.median",
                execution_time_predictor_config=execution_time_predictor_config,
                training_context=dense_training_context,
            )
            train_kwargs.update(_layer_contract_kwargs(layer_contract))
            with self._cluster_training_scope(cluster_type, ffn_signature), self._cluster_training_scope(cluster_type, model_signature):
                models[model_name] = self._train_single_model(**train_kwargs)
            trained_model_signatures.add(model_signature)
            logger.info(f"Trained {model_name} for {cluster_type}")

    def _train_attention_projections(self, cluster_type, replica_config, execution_time_predictor_config,
                                     linear_ops_file, training_context, attention_signature, trained_model_signatures):
        """Projection and norm models need linear inputs; core attention can train alone."""
        models = {}
        model_config = replica_config.model_config
        present, _ = has_admitted_or_present_input(
            linear_ops_file,
            policy=getattr(self, "_admission_policy", None),
            snapshot=getattr(self, "_admission_snapshot", None),
            producer_family="linear_op",
        )
        if not present:
            raise FileNotFoundError(f"Linear ops input file {linear_ops_file} not found")

        logger.info(f"Loading sharded attention linear-op data from: {linear_ops_file}")
        attn_tp_key = self._get_linear_op_tp_key(
            "attn_pre_proj",
            cluster_type,
            replica_config,
            is_moe_model=False,
        )
        required_columns = self._get_required_attn_linear_op_columns(model_config)
        attn_linear_ops_df = self._load_linear_op_df(
            linear_ops_file,
            attn_tp_key,
            required_columns=required_columns,
            training_context=training_context,
        )
        logger.info(
            f"Loaded {len(attn_linear_ops_df)} rows for sharded attention ops training"
        )

        # Pre-attention normalization: input_layernorm
        input_layernorm_tp_key = self._get_linear_op_tp_key(
            "input_layernorm",
            cluster_type,
            replica_config,
            is_moe_model=False,
        )
        input_layernorm_df = self._load_linear_op_df(
            linear_ops_file,
            input_layernorm_tp_key,
            required_columns=["time_stats.input_layernorm.median"],
            training_context=training_context,
        )
        input_layernorm_context = dict(training_context)
        input_layernorm_context["input_file"] = linear_ops_file
        input_layernorm_context["tensor_parallel_size"] = input_layernorm_tp_key

        layernorm_model_name = "input_layernorm"
        layernorm_signature = f"{layernorm_model_name}_{attention_signature}"
        if layernorm_signature in trained_model_signatures:
            self._replay_signature_cluster_bindings(cluster_type, layernorm_signature)
        else:
            with self._cluster_training_scope(cluster_type, attention_signature), self._cluster_training_scope(cluster_type, layernorm_signature):
                models[layernorm_model_name] = self._train_single_model(
                    model_name=layernorm_model_name,
                    df=input_layernorm_df,
                    feature_cols=["num_tokens"],
                    target_col=f"time_stats.{layernorm_model_name}.median",
                    execution_time_predictor_config=execution_time_predictor_config,
                    training_context=input_layernorm_context,
                )
            trained_model_signatures.add(layernorm_signature)
            logger.info(f"Trained {layernorm_model_name} for {cluster_type}")

        # Attention projections: attn_pre_proj, attn_post_proj, attn_rope
        attn_proj_context = dict(training_context)
        attn_proj_context["input_file"] = linear_ops_file
        attn_proj_context["tensor_parallel_size"] = attn_tp_key
        attn_proj_model_names = ["attn_pre_proj", "attn_post_proj", "attn_rope"]
        for model_name in attn_proj_model_names:
            model_signature = f"{model_name}_{attention_signature}"
            if model_signature in trained_model_signatures:
                self._replay_signature_cluster_bindings(cluster_type, model_signature)
            else:
                with self._cluster_training_scope(cluster_type, attention_signature), self._cluster_training_scope(cluster_type, model_signature):
                    models[model_name] = self._train_single_model(
                        model_name=model_name,
                        df=attn_linear_ops_df,
                        feature_cols=["num_tokens"],
                        target_col=f"time_stats.{model_name}.median",
                        execution_time_predictor_config=execution_time_predictor_config,
                        training_context=attn_proj_context,
                    )
                trained_model_signatures.add(model_signature)
                logger.info(f"Trained {model_name} for {cluster_type}")

        if is_target_embedded_mtp_enabled(
            getattr(replica_config, "speculative_decoding_config", None)
        ):
            required_mtp_columns = (
                self._get_required_target_embedded_mtp_linear_op_columns()
            )
            missing_mtp_columns = [
                col for col in required_mtp_columns if col not in attn_linear_ops_df.columns
            ]
            all_nan_mtp_columns = [
                col
                for col in required_mtp_columns
                if col in attn_linear_ops_df.columns
                and attn_linear_ops_df[col].isna().all()
            ]
            if missing_mtp_columns or all_nan_mtp_columns:
                raise ValueError(
                    "target-embedded MTP compute profiling columns are missing or all-NaN in "
                    f"{linear_ops_file}. "
                    f"Missing columns: {missing_mtp_columns}. "
                    f"All-NaN columns: {all_nan_mtp_columns}. "
                    "Re-run linear-op profiling with --include_target_embedded_mtp."
                )
            for model_name in ["mtp_fusion_proj", "lm_head_linear"]:
                model_signature = f"{model_name}_{attention_signature}"
                if model_signature in trained_model_signatures:
                    self._replay_signature_cluster_bindings(cluster_type, model_signature)
                else:
                    with self._cluster_training_scope(cluster_type, attention_signature), self._cluster_training_scope(cluster_type, model_signature):
                        models[model_name] = self._train_single_model(
                            model_name=model_name,
                            df=attn_linear_ops_df,
                            feature_cols=["num_tokens"],
                            target_col=f"time_stats.{model_name}.median",
                            execution_time_predictor_config=execution_time_predictor_config,
                            training_context=attn_proj_context,
                        )
                    trained_model_signatures.add(model_signature)
                    logger.info(
                        "Trained %s for %s (target-embedded MTP)",
                        model_name,
                        cluster_type,
                    )

        model_config = replica_config.model_config
        architecture_profile = _resolve_model_architecture_profile(model_config)
        predictor_attention_extra_ops = (
            architecture_profile.predictor_attention_extra_ops
            if architecture_profile is not None
            else ()
        )
        for model_name in predictor_attention_extra_ops:
                model_signature = f"{model_name}_{attention_signature}"
                if model_signature in trained_model_signatures:
                    self._replay_signature_cluster_bindings(cluster_type, model_signature)
                else:
                    target_col = f"time_stats.{model_name}.median"
                    if target_col not in attn_linear_ops_df.columns:
                        raise ValueError(
                            f"Architecture-profile operation '{model_name}' column '{target_col}' not found in profiling data. "
                            f"Ensure profiling was run with the selected model architecture profile. "
                            f"Available columns: {list(attn_linear_ops_df.columns)}"
                        )
                    with self._cluster_training_scope(cluster_type, attention_signature), self._cluster_training_scope(cluster_type, model_signature):
                        models[model_name] = self._train_single_model(
                            model_name=model_name,
                            df=attn_linear_ops_df,
                            feature_cols=["num_tokens"],
                            target_col=target_col,
                            execution_time_predictor_config=execution_time_predictor_config,
                            training_context=attn_proj_context,
                        )
                    trained_model_signatures.add(model_signature)
                    logger.info("Trained architecture-profile %s for %s", model_name, cluster_type)

        return models

    def _train_attn_models_for_cluster(self, cluster_type: ClusterType, replica_config, execution_time_predictor_config, replica_scheduler_config, linear_ops_file: Optional[str], attn_file: str, trained_model_signatures: set) -> Dict[str, BaseEstimator]:
        """
        Train attention-related models for a cluster.

        This function handles Attention-related operations in the Transformer layer:
        - Pre-attention normalization (from linear_op.csv): input_layernorm
        - Attention projections (from linear_op.csv): attn_pre_proj, attn_post_proj, attn_rope
        - Attention core operations (from attention.csv): attn_kv_cache_save, attn_prefill, attn_decode

        Transformer layer context:
            Input → [input_layernorm] → [attn_pre_proj → attn_rope → attn_prefill/decode → attn_kv_cache_save → attn_post_proj] → add → ...
        """
        models = {}
        tp_size = replica_config.attn_tensor_parallel_size

        model_config = replica_config.model_config
        if model_config is not None:
            resolve_runtime_attention_family(model_config).require_enabled_for_execution()
        model_arch = model_config.get_model_arch() if model_config is not None else "generic"
        architecture_profile_id = _resolve_model_architecture_profile_id(model_config)
        base_attention_signature = (
            f"attention_{replica_config.device}_{replica_config.model_name}_{tp_size}"
            f"_{replica_scheduler_config.block_size}_arch_profile{architecture_profile_id}"
            f"_family{self._measurement_family_name(self._active_measurement_type)}"
        )

        is_step5 = (model_config is not None
                    and resolve_runtime_attention_family(model_config).family_id == "step5_attention")

        # Build training context for error messages
        training_context = {
            'cluster_type': str(cluster_type),
            'raw_cluster_type': cluster_type,
            'device': replica_config.device,
            'network_device': getattr(replica_config, 'network_device', None),
            'model_name': replica_config.model_name,
            'tensor_parallel_size': tp_size,
            'block_size': replica_scheduler_config.block_size,
            'model_arch': model_arch,
            'model_architecture_profile': architecture_profile_id,
            'use_qk_norm': bool(getattr(model_config, 'use_qk_norm', False)),
        }

        if is_step5:
            from frontier.execution_time_predictor.step5 import (
                load_step5_attention_input_union, step5_attention_input_hash, train_step5_attention_models,
            )

            attention_df, fit_config = load_step5_attention_input_union(
                self, cluster_type, replica_config, replica_scheduler_config,
                execution_time_predictor_config, attn_file, self._active_measurement_type,
            )
            union_hash = step5_attention_input_hash(self, attention_df, fit_config, self._active_measurement_type)
            attention_signature = f"{base_attention_signature}_inputs{union_hash}"
            if attention_signature in trained_model_signatures:
                self._replay_signature_cluster_bindings(cluster_type, attention_signature)
                return models
            inputs = attention_df.attrs["measurement_identity"].get("attention_inputs")
            training_context["input_file"] = [source["path"] for source in inputs] if inputs else attn_file
            with self._cluster_training_scope(cluster_type, attention_signature):
                models = train_step5_attention_models(
                    self, attention_df, fit_config, training_context,
                )
            trained_model_signatures.add(attention_signature)
            return models

        if linear_ops_file is not None:
            proj_prov_suffix = self._signature_provenance_suffix(
                replica_config,
                (linear_ops_file,),
                producer_family="linear_op",
            )
            attention_proj_signature = f"{base_attention_signature}_proj_prov{proj_prov_suffix}"
            if attention_proj_signature in trained_model_signatures:
                self._replay_signature_cluster_bindings(cluster_type, attention_proj_signature)
                logger.info(f"Skipping attention projections training for {cluster_type} - already trained")
            else:
                models.update(self._train_attention_projections(
                    cluster_type, replica_config, execution_time_predictor_config, linear_ops_file,
                    training_context, attention_proj_signature, trained_model_signatures,
                ))
                trained_model_signatures.add(attention_proj_signature)

        # ========== Part 2: Attention core operations from attention.csv ==========
        core_prov_suffix = self._signature_provenance_suffix(
            replica_config,
            (attn_file,),
            producer_family=("attention", "dsv4_attention", "dsa_attention"),
        )
        attention_signature = f"{base_attention_signature}_core_prov{core_prov_suffix}"
        if attention_signature in trained_model_signatures:
            self._replay_signature_cluster_bindings(cluster_type, attention_signature)
            logger.info(f"Skipping core attention models training for {cluster_type} - already trained")
            return models
        if resolve_runtime_attention_family(model_config).memory_layout is AttentionMemoryLayout.DSA:
            from frontier.execution_time_predictor.dsa_predictor import train_dsa_models

            attention_df = self._load_attention_df(attn_file, replica_config, replica_scheduler_config)
            training_context["input_file"] = attn_file
            fit = functools.partial(
                self._train_single_model,
                execution_time_predictor_config=execution_time_predictor_config,
                training_context=training_context,
            )
            with self._cluster_training_scope(cluster_type, attention_signature):
                models.update(train_dsa_models(attention_df, fit))
            trained_model_signatures.add(attention_signature)
            return models
        present, _ = has_admitted_or_present_input(
            attn_file,
            policy=getattr(self, "_admission_policy", None),
            snapshot=getattr(self, "_admission_snapshot", None),
            producer_family=("attention", "dsv4_attention", "dsa_attention"),
        )
        if not present:
            raise FileNotFoundError(f"Attention input file {attn_file} not found")

        logger.info(f"Loading attention data from: {attn_file}")
        attention_df = self._load_attention_df(
            attn_file,
            replica_config,
            replica_scheduler_config,
            cluster_type=cluster_type,
        )
        training_context['input_file'] = attn_file

        # Family-aware attention-core training. Latent-MLA profiles carry six
        # ``attn_mla_*`` operators with a structural layout the dense block cannot
        # consume; route them through the MLA branch before the dense derive (which
        # assumes dense feature columns such as ``prefill_chunk_size``).
        if self._is_mla_family(replica_config.model_config):
            attention_df = self._get_mla_attention_df_with_derived_features(
                attention_df
            )
            logger.info(
                f"Loaded {len(attention_df)} rows for latent-MLA attention core training"
            )
            with self._cluster_training_scope(cluster_type, attention_signature):
                models.update(
                    self._train_mla_attention_core_models(
                        attention_df=attention_df,
                        attention_signature=attention_signature,
                        cluster_type=cluster_type,
                        execution_time_predictor_config=execution_time_predictor_config,
                        training_context=training_context,
                        trained_model_signatures=trained_model_signatures,
                    )
                )
            trained_model_signatures.add(attention_signature)
            return models

        attention_df = dense_attention_rows(attention_df)
        logger.info(f"Loaded {len(attention_df)} rows for attention core training")
        measurement_type = self._active_measurement_type
        dense_attention_model_names = get_enabled_predictor_metric_names(
            DENSE_ATTENTION_FAMILY
        )
        dense_attention_target_columns = dict(
            zip(
                dense_attention_model_names,
                get_enabled_predictor_median_columns(DENSE_ATTENTION_FAMILY),
            )
        )
        dense_attention_feature_columns = get_enabled_shared_predictor_feature_columns(
            DENSE_ATTENTION_FAMILY
        )

        # Train kv_cache_save model
        kv_cache_model_name = get_enabled_predictor_metric_name_by_role(
            DENSE_ATTENTION_FAMILY,
            AttentionOperatorRole.CACHE_WRITE,
        )
        kv_cache_model_signature = f"{kv_cache_model_name}_{attention_signature}"
        if kv_cache_model_signature in trained_model_signatures:
            self._replay_signature_cluster_bindings(cluster_type, kv_cache_model_signature)
        else:
            kv_cache_feature_cols = list(
                dense_attention_feature_columns[kv_cache_model_name]
            )
            missing_cols = [
                col for col in kv_cache_feature_cols if col not in attention_df.columns
            ]
            if missing_cols:
                raise ValueError(
                    f"Missing columns for {kv_cache_model_name} training: {missing_cols}. "
                    "Re-run attention profiling with mixed-batch metadata."
                )
            with self._cluster_training_scope(cluster_type, attention_signature), self._cluster_training_scope(cluster_type, kv_cache_model_signature):
                models[kv_cache_model_name] = self._train_single_model(
                    model_name=kv_cache_model_name,
                    df=attention_df,
                    feature_cols=kv_cache_feature_cols,
                    target_col=dense_attention_target_columns[kv_cache_model_name],
                    execution_time_predictor_config=execution_time_predictor_config,
                    training_context=training_context,
                    persist_exact_lookup=True,
                )
            trained_model_signatures.add(kv_cache_model_signature)
            logger.info(f"Trained {kv_cache_model_name} for {cluster_type}")

        for fit in dense_attention_kernel_fits(attention_df, measurement_type):
            name = fit["model_name"]
            kern_sig = f"{name}_{attention_signature}"
            with self._cluster_training_scope(cluster_type, attention_signature), self._cluster_training_scope(cluster_type, kern_sig):
                models[name] = self._train_single_model(
                    **fit, execution_time_predictor_config=execution_time_predictor_config, training_context=training_context,
                )
            trained_model_signatures.add(kern_sig)

        if global_vars.get_kv_connector() == "p2p_nccl":
            standard_prefill = attention_df[
                attention_df.is_prefill & ~attention_df.is_true_mixed_batch & (attention_df.prefill_chunk_size > 0)
            ]
            if not standard_prefill.empty:
                with self._cluster_training_scope(cluster_type, attention_signature):
                    models.update(self._train_kv_cache_extract_model(
                        standard_prefill, replica_scheduler_config.block_size, execution_time_predictor_config,
                        training_context,
                    ))

        trained_model_signatures.add(attention_signature)
        return models

    def _train_kv_cache_extract_model(
        self,
        standard_prefill_df: pd.DataFrame,
        block_size: int,
        execution_time_predictor_config,
        training_context: Dict[str, Any],
    ) -> Dict[str, BaseEstimator]:
        """Train the KV extract of one request's prompt blocks, when the table times it.

        A one-request prefill row times the gather of all the blocks its
        prompt occupies, the work P2pNcclConnector.save_kv_layer launches per
        request and layer.
        """
        model_name = DENSE_ATTENTION_KV_CACHE_EXTRACT.name
        target_col = f"time_stats.{model_name}.median"
        if target_col not in standard_prefill_df.columns:
            return {}
        extract_df = standard_prefill_df[
            (standard_prefill_df["batch_size"] == 1) & standard_prefill_df[target_col].notna()
        ].copy()
        if extract_df.empty:
            return {}
        extract_df["num_blocks"] = np.ceil(
            (extract_df["kv_cache_size"] + extract_df["prefill_chunk_size"]) / block_size
        )
        model = self._train_single_model(
            model_name=model_name,
            df=extract_df,
            feature_cols=["num_blocks"],
            target_col=target_col,
            execution_time_predictor_config=execution_time_predictor_config,
            training_context=training_context,
        )
        logger.info(
            "Trained %s %s on %d one-request prefill rows",
            self._measurement_family_name(self._active_measurement_type),
            model_name,
            len(extract_df),
        )
        return {model_name: model}

    @staticmethod
    def _is_mla_family(model_config) -> bool:
        """Return True when the model binds to the latent-MLA attention family."""
        if model_config is None:
            return False
        return (
            resolve_runtime_attention_family(model_config).family_id
            == LATENT_MLA_ATTENTION_FAMILY.family_id
        )

    def _get_mla_attention_df_with_derived_features(
        self, df: pd.DataFrame
    ) -> pd.DataFrame:
        """Derive latent-MLA attention features (normalize ``is_prefill`` to int).

        Mirrors the monolithic ``SklearnExecutionTimePredictor`` MLA early-return:
        latent-MLA training keys on the imported structural columns directly and must
        NOT add the dense ``num_tokens`` / ``prefill_chunk_size`` derived features.
        """
        df_with_derived_features = df.copy()
        if "is_prefill" in df_with_derived_features.columns:
            df_with_derived_features["is_prefill"] = coerce_truthy_int(
                df_with_derived_features["is_prefill"]
            )
        return df_with_derived_features

    def _filter_mla_attention_df(
        self,
        df: pd.DataFrame,
        file_path: str,
        replica_config,
        replica_scheduler_config,
    ) -> pd.DataFrame:
        """Filter an imported latent-MLA profile to the requested structural layout.

        Verbatim port of the monolithic ``_filter_mla_attention_df`` (adapted to the
        shared-manager's per-cluster ``replica_config`` / ``replica_scheduler_config``
        instead of instance state). Fail-fast on missing structural columns or an empty
        post-filter frame per §7 (no silent fallback).
        """
        validate_attention_profiling_dataframe(
            df,
            LATENT_MLA_ATTENTION_FAMILY,
            measurement_type=self._active_measurement_type,
        )

        model_config = replica_config.model_config
        expected_values = {
            "n_q_head": int(getattr(model_config, "num_q_heads")),
            "n_kv_head": int(
                model_config.get_runtime_num_kv_heads()
                if hasattr(model_config, "get_runtime_num_kv_heads")
                else 1
            ),
            "head_size": int(
                model_config.get_runtime_head_size()
                if hasattr(model_config, "get_runtime_head_size")
                else int(getattr(model_config, "kv_lora_rank"))
                + int(getattr(model_config, "qk_rope_head_dim"))
            ),
            "qk_nope_head_dim": int(getattr(model_config, "qk_nope_head_dim")),
            "qk_rope_head_dim": int(getattr(model_config, "qk_rope_head_dim")),
            "qk_head_dim": int(model_config.get_qk_head_dim()),
            "kv_lora_rank": int(getattr(model_config, "kv_lora_rank")),
            "v_head_dim": int(getattr(model_config, "v_head_dim")),
            "block_size": int(replica_scheduler_config.block_size),
            "num_tensor_parallel_workers": int(
                replica_config.attn_tensor_parallel_size
            ),
        }
        missing_columns = [
            column for column in expected_values if column not in df.columns
        ]
        if missing_columns:
            raise ValueError(
                "MLA attention profiling data is missing structural columns: "
                f"{missing_columns}. file={file_path}"
            )

        filtered = df.copy()
        for column, expected_value in expected_values.items():
            filtered = filtered[filtered[column].astype(int) == expected_value]

        if filtered.empty:
            raise ValueError(
                "No MLA attention profiling rows remain after structural filtering. "
                f"file={file_path}, expected={expected_values}"
            )
        return filtered

    def _train_mla_attention_core_models(
        self,
        attention_df: pd.DataFrame,
        attention_signature: str,
        cluster_type: ClusterType,
        execution_time_predictor_config,
        training_context: Dict[str, Any],
        trained_model_signatures: set,
    ) -> Dict[str, BaseEstimator]:
        """Train the six latent-MLA attention-core operators (training-only A2 fix).

        Mirrors the monolithic ``_train_mla_attention_layer_models`` (sparse-by-target
        row filtering + exact-row memoization). The on-demand consumer pairs each
        estimator's ``_frontier_exact_lookup`` with the same module-level builder, so
        the disaggregation prediction path works unchanged once these models exist.
        """
        model_names = list(
            get_enabled_predictor_metric_names(LATENT_MLA_ATTENTION_FAMILY)
        )
        target_columns = dict(
            zip(
                model_names,
                get_enabled_predictor_median_columns(LATENT_MLA_ATTENTION_FAMILY),
            )
        )
        feature_columns = get_enabled_shared_predictor_feature_columns(
            LATENT_MLA_ATTENTION_FAMILY
        )

        models: Dict[str, BaseEstimator] = {}
        for model_name in model_names:
            model_signature = f"{model_name}_{attention_signature}"
            if model_signature in trained_model_signatures:
                continue

            feature_cols = list(feature_columns[model_name])
            target_col = target_columns[model_name]
            required_columns = [*feature_cols, target_col]
            missing_columns = [
                column
                for column in required_columns
                if column not in attention_df.columns
            ]
            all_nan_columns = [
                column
                for column in required_columns
                if column in attention_df.columns
                and attention_df[column].isna().all()
            ]
            if missing_columns or all_nan_columns:
                raise ValueError(
                    "MLA attention profiling data cannot train "
                    f"{model_name}."
                    f"\nMissing columns: {missing_columns}"
                    f"\nAll-NaN columns: {all_nan_columns}"
                )

            op_attention_df = attention_df.dropna(subset=[target_col]).copy()
            if op_attention_df.empty:
                raise ValueError(
                    "MLA attention profiling data cannot train "
                    f"{model_name}: target column {target_col!r} has no "
                    "observed timing rows."
                )
            nan_feature_columns = [
                column
                for column in feature_cols
                if op_attention_df[column].isna().any()
            ]
            if nan_feature_columns:
                raise ValueError(
                    "MLA attention profiling data cannot train "
                    f"{model_name}: feature columns contain NaN after "
                    f"target filtering: {nan_feature_columns}"
                )

            model = self._train_single_model(
                model_name=model_name,
                df=op_attention_df,
                feature_cols=feature_cols,
                target_col=target_col,
                execution_time_predictor_config=execution_time_predictor_config,
                training_context=training_context,
                persist_exact_lookup=True,
            )
            if not hasattr(model, "_frontier_exact_lookup"):
                model._frontier_exact_lookup = _build_exact_feature_lookup(
                    op_attention_df,
                    feature_cols,
                    target_col,
                )
            models[model_name] = model
            trained_model_signatures.add(model_signature)
            logger.info(f"Trained {model_name} for {cluster_type}")

        return models

    def _train_residual_models_for_cluster(self, cluster_type: ClusterType, replica_config, execution_time_predictor_config,
                                           linear_ops_file: str, trained_model_signatures: set) -> Dict[str, BaseEstimator]:
        """
        Train residual connection models for a cluster.

        This function handles residual connection operations in the Transformer layer:
        - Residual add operation (from linear_op.csv): add

        Transformer layer context:
            ... → Attention → [add] → LayerNorm → FFN/MoE → [add] → ...

        The residual add operation is used after both Attention and FFN blocks,
        making it a common operation that serves both sub-layers.
        """
        models = {}

        model_config = replica_config.model_config

        # RMSNorm: add is fused into layernorm, no separate add model needed
        if model_config is not None and model_config.uses_fused_add_norm:
            logger.info(f"Skipping residual add model training for {cluster_type} "
                        f"— model uses fused add+norm (RMSNorm)")
            return models

        is_moe_model = model_config is not None and model_config.is_moe
        tp_size = self._get_linear_op_tp_key(
            "add",
            cluster_type,
            replica_config,
            is_moe_model,
        )

        # Create a signature for this residual model configuration
        residual_prov_suffix = self._signature_provenance_suffix(
            replica_config, (linear_ops_file,), producer_family="linear_op"
        )
        residual_signature = (
            f"residual_{replica_config.device}_{replica_config.model_name}_{tp_size}"
            f"_family{self._measurement_family_name(self._active_measurement_type)}_prov{residual_prov_suffix}"
        )

        if residual_signature in trained_model_signatures:
            self._replay_signature_cluster_bindings(cluster_type, residual_signature)
            logger.info(f"Skipping residual models training for {cluster_type} - already trained with signature {residual_signature}")
            return models

        present, _ = has_admitted_or_present_input(
            linear_ops_file,
            policy=getattr(self, "_admission_policy", None),
            snapshot=getattr(self, "_admission_snapshot", None),
            producer_family="linear_op",
        )
        if not present:
            raise FileNotFoundError(f"Linear ops input file {linear_ops_file} not found for residual models")

        logger.info(f"Loading linear ops data for residual models from: {linear_ops_file}")
        linear_ops_df = self._load_linear_op_df(linear_ops_file, tp_size)
        logger.info(f"Loaded {len(linear_ops_df)} rows for residual training")

        # Build training context for error messages
        training_context = {
            'cluster_type': str(cluster_type),
            'raw_cluster_type': cluster_type,
            'device': replica_config.device,
            'network_device': getattr(replica_config, 'network_device', None),
            'model_name': replica_config.model_name,
            'tensor_parallel_size': tp_size,
            'input_file': linear_ops_file,
        }

        # Train the residual add model
        add_model_name = "add"
        add_signature = f"{add_model_name}_{residual_signature}"
        if add_signature in trained_model_signatures:
            self._replay_signature_cluster_bindings(cluster_type, add_signature)
        else:
            with self._cluster_training_scope(cluster_type, residual_signature), self._cluster_training_scope(cluster_type, add_signature):
                models[add_model_name] = self._train_single_model(
                    model_name=add_model_name,
                    df=linear_ops_df,
                    feature_cols=["num_tokens"],
                    target_col=f"time_stats.{add_model_name}.median",
                    execution_time_predictor_config=execution_time_predictor_config,
                    training_context=training_context,
                )
            trained_model_signatures.add(add_signature)
            logger.info(f"Trained {add_model_name} for {cluster_type}")

        # Mark this residual configuration as trained
        trained_model_signatures.add(residual_signature)
        return models

    def _train_pipeline_parallel_models_for_cluster(self, cluster_type: ClusterType, replica_config, execution_time_predictor_config, trained_model_signatures: set) -> Dict[str, BaseEstimator]:
        """Train pipeline parallel communication models for a cluster."""
        models = {}

        _, _, _, send_recv_input_file, _, _ = self._get_input_files_for_config(
            replica_config, execution_time_predictor_config, cluster_type=cluster_type,
        )
        
        pp_prov_suffix = self._signature_provenance_suffix(
            replica_config, (send_recv_input_file,), producer_family="collectives", domain="network"
        )
        pp_signature = (
            f"send_recv_{replica_config.network_device}_{replica_config.num_pipeline_stages}"
            f"_{replica_config.attn_tensor_parallel_size}_family{self._measurement_family_name(self._active_measurement_type)}_prov{pp_prov_suffix}"
        )
        
        if pp_signature in trained_model_signatures:
            self._replay_signature_cluster_bindings(cluster_type, pp_signature)
            logger.info(f"Skipping send_recv model training for {cluster_type} - already trained")
            return models
        
        send_recv_df = self._load_send_recv_df(send_recv_input_file, replica_config)
        send_recv_df = self._get_send_recv_df_with_derived_features(send_recv_df, replica_config)

        # Build training context for error messages
        training_context = {
            'cluster_type': str(cluster_type),
            'raw_cluster_type': cluster_type,
            'device': replica_config.device,
            'model_name': replica_config.model_name,
            'pipeline_stages': replica_config.num_pipeline_stages,
            'tensor_parallel_size': replica_config.attn_tensor_parallel_size,
            'network_device': replica_config.network_device,
            'input_file': send_recv_input_file,
        }

        with self._cluster_training_scope(cluster_type, pp_signature):
            models["send_recv"] = self._train_single_model(
                model_name="send_recv",
                df=send_recv_df,
                feature_cols=["num_tokens"],
                target_col="time_stats.send_recv.median",
                execution_time_predictor_config=execution_time_predictor_config,
                training_context=training_context,
                count_kernels=False,
            )

        trained_model_signatures.add(pp_signature)
        return models

    def _train_tensor_parallel_models_for_cluster(self, cluster_type: ClusterType, replica_config, execution_time_predictor_config, use_attn_tp: bool, trained_model_signatures: set) -> Dict[str, BaseEstimator]:
        """Train tensor parallel communication models for a cluster."""
        models = {}

        _, _, all_reduce_input_file, _, _, _ = self._get_input_files_for_config(
            replica_config, execution_time_predictor_config, cluster_type=cluster_type,
        )
        
        # Use different tensor parallel size based on cluster type
        tp_size = replica_config.attn_tensor_parallel_size if use_attn_tp else replica_config.moe_tensor_parallel_size
        
        tp_prov_suffix = self._signature_provenance_suffix(
            replica_config, (all_reduce_input_file,), producer_family="collectives", domain="network"
        )
        tp_signature = (
            f"all_reduce_{replica_config.network_device}_{tp_size}"
            f"_family{self._measurement_family_name(self._active_measurement_type)}_prov{tp_prov_suffix}"
        )
        
        if tp_signature in trained_model_signatures:
            self._replay_signature_cluster_bindings(cluster_type, tp_signature)
            logger.info(f"Skipping all_reduce model training for {cluster_type} - already trained")
            return models
        
        # 添加详细的上下文信息
        training_context = {
            'cluster_type': cluster_type,
            'raw_cluster_type': cluster_type,
            'device': replica_config.device,
            'model_name': replica_config.model_name,
            'tensor_parallel_size': tp_size,
            'network_device': replica_config.network_device,
            'input_file': all_reduce_input_file,
            'use_attn_tp': use_attn_tp
        }
        
        logger.info(f"Loading all_reduce data for {cluster_type}: file={all_reduce_input_file}, tp_size={tp_size}")
        
        all_reduce_df = self._load_all_reduce_df(all_reduce_input_file, replica_config, tp_size)
        logger.info(f"Loaded {len(all_reduce_df)} rows for all_reduce training")
        
        all_reduce_df = self._get_all_reduce_df_with_derived_features(all_reduce_df, replica_config)
        logger.info(f"After feature engineering: {len(all_reduce_df)} rows")
        
        with self._cluster_training_scope(cluster_type, tp_signature):
            models["all_reduce"] = self._train_single_model(
                model_name="all_reduce",
                df=all_reduce_df,
                feature_cols=["num_tokens"],
                target_col="time_stats.all_reduce.median",
                execution_time_predictor_config=execution_time_predictor_config,
                training_context=training_context,
                count_kernels=False,
            )
        
        trained_model_signatures.add(tp_signature)
        return models

    def _train_cpu_overhead_models_for_cluster(self, cluster_type: ClusterType, replica_config, execution_time_predictor_config, trained_model_signatures: set) -> Dict[str, BaseEstimator]:
        """Train CPU overhead models for a cluster."""
        models = {}

        if execution_time_predictor_config.skip_cpu_overhead_modeling:
            return models

        _, _, _, _, cpu_overhead_input_file, _ = self._get_input_files_for_config(
            replica_config, execution_time_predictor_config, cluster_type=cluster_type,
        )
        
        cpu_prov_suffix = self._signature_provenance_suffix(
            replica_config, (cpu_overhead_input_file,), producer_family="cpu_overhead"
        )
        cpu_signature = (
            f"cpu_overhead_{replica_config.network_device}_{replica_config.model_name}_{replica_config.attn_tensor_parallel_size}"
            f"_family{self._measurement_family_name(self._active_measurement_type)}_prov{cpu_prov_suffix}"
        )
        
        if cpu_signature in trained_model_signatures:
            self._replay_signature_cluster_bindings(cluster_type, cpu_signature)
            logger.info(f"Skipping CPU overhead models training for {cluster_type} - already trained")
            return models
        
        cpu_overhead_df = load_cpu_overhead_dataframe(
            cpu_overhead_input_file,
            replica_config,
            sys_arch=global_vars.get_sys_arch(),
            admission_policy=getattr(self, "_admission_policy", None),
            admission_snapshot=getattr(self, "_admission_snapshot", None),
        )
        if cpu_overhead_df.empty:
            trained_model_signatures.add(cpu_signature)
            return models

        # Build training context for error messages
        training_context = {
            'cluster_type': str(cluster_type),
            'raw_cluster_type': cluster_type,
            'device': replica_config.device,
            'model_name': replica_config.model_name,
            'tensor_parallel_size': replica_config.attn_tensor_parallel_size,
            'network_device': replica_config.network_device,
            'input_file': cpu_overhead_input_file,
        }

        feature_cols = cpu_overhead_feature_columns(cpu_overhead_df)

        for model_name in cpu_overhead_model_names(cpu_overhead_df):
            target_col = "ray_comm_time_mean" if model_name == "ray_comm_time" else f"{model_name}_median"

            model_signature = f"{model_name}_{cpu_signature}"
            if model_signature in trained_model_signatures:
                self._replay_signature_cluster_bindings(cluster_type, model_signature)
            else:
                with self._cluster_training_scope(cluster_type, cpu_signature), self._cluster_training_scope(cluster_type, model_signature):
                    models[model_name] = self._train_single_model(
                        model_name=model_name,
                        df=cpu_overhead_df,
                        feature_cols=feature_cols,
                        target_col=target_col,
                        execution_time_predictor_config=execution_time_predictor_config,
                        training_context=training_context,
                        persist_exact_lookup=True,
                    )
                trained_model_signatures.add(model_signature)

        trained_model_signatures.add(cpu_signature)
        return models

    def _train_single_model(
        self,
        model_name: str,
        df: pd.DataFrame,
        feature_cols: List[str],
        target_col: str,
        execution_time_predictor_config,
        training_context: Optional[Dict[str, Any]] = None,
        persist_exact_lookup: bool = True,
        layer_contract: Optional[ResolvedLayerContract] = None,
        count_kernels: bool = True,
        smallest_calls: Optional[SmallestCalls] = None,
        ratio_only_columns: int = 0,
    ) -> BaseEstimator:
        """Train a single model and register it under the active measurement family.

        A collective's model passes ``count_kernels=False``: a collective launches
        the kernels of its operator spec, so it has no kernel-count model.
        """
        layer_contract, training_context = _normalize_layer_contract_context(
            training_context,
            explicit_layer_contract=layer_contract,
        )
        frames = [(df, training_context)]
        step5_compute = training_context.get("step5_generic_compute")
        operator_facts = training_context.get("operator_facts")
        if operator_facts is not None and (layer_contract != operator_facts["layer_contract"]
                or feature_cols != list(operator_facts["feature_columns"])):
            raise ValueError("MoE fit must use the bound selected layer contract and feature schema")
        if operator_facts is not None or step5_compute is not None:
            from frontier.execution_time_predictor.step5 import step5_operator_training_rows

            frames = step5_operator_training_rows(
                model_name, df, training_context, self._active_measurement_type,
            )
        for frame, context in frames:
            bound_facts = context.get("operator_facts")
            if operator_facts is not None:
                feature_cols = list(bound_facts["feature_columns"])
                statistic = context["measurement_identity"].get("duration_statistic", "median")
                target_col = f"time_stats.{bound_facts['spec'].profiling_name()}.{statistic}"
                from frontier.execution_time_predictor.moe_operator_curves import validate_moe_curve_feature_counts
                validate_moe_curve_feature_counts(frame, bound_facts)
            fit = functools.partial(
                self._fit_single_model,
                execution_time_predictor_config=execution_time_predictor_config,
                training_context=context,
                persist_exact_lookup=persist_exact_lookup,
                layer_contract=layer_contract,
            )
            model, profiling_precision = fit(
                model_name, frame, feature_cols, target_col,
                smallest_calls=smallest_calls, ratio_only_columns=ratio_only_columns,
            )
            self._store_model_precision(
                model_name, profiling_precision, model, **_layer_contract_kwargs(layer_contract),
            )
            if not count_kernels:
                continue
            if operator_facts is not None or (step5_compute is not None and (self._active_measurement_type is MeasurementType.KERNEL_ONLY
                                              or f"time_stats.{model_name}.kernel_count" in frame)):
                count_name = f"{model_name}_kernel_count"
                count_target = f"time_stats.{operator_facts['spec'].profiling_name() if operator_facts else model_name}.kernel_count"
                count_model, count_precision = fit(count_name, frame, feature_cols, count_target)
                self._store_model_precision(
                    count_name, count_precision, count_model, **_layer_contract_kwargs(layer_contract),
                )
                count_model._frontier_operator_name = operator_facts["spec"].profiling_name() if operator_facts else model_name
                model._frontier_kernel_count_model = count_model
                if operator_facts is not None:
                    if set(model._frontier_exact_lookup) != set(count_model._frontier_exact_lookup):
                        raise ValueError("MoE physical duration/count exact feature keys differ")
                    if "native_binding" in frame:
                        from frontier.moe_load_imbalance import moe_physical_row_receipts
                        for fitted in (model, count_model):
                            fitted._frontier_moe_physical_rows = moe_physical_row_receipts(frame)
                    from frontier.execution_time_predictor.moe_operator_curves import attach_moe_curve_support
                    attach_moe_curve_support(model, count_model, frame, bound_facts)
                    self._store_model_in_cache(model_name, model._frontier_model_hash, model)
            elif step5_compute is None:
                model = self._paired_with_kernel_count_model(
                    model, model_name, frame, feature_cols, target_col,
                    train=lambda *count_model_args: fit(*count_model_args)[0],
                )
        return model

    def _fit_single_model(
        self,
        model_name: str,
        df: pd.DataFrame,
        feature_cols: List[str],
        target_col: str,
        execution_time_predictor_config,
        training_context: Optional[Dict[str, Any]],
        persist_exact_lookup: bool,
        layer_contract: Optional[ResolvedLayerContract],
        smallest_calls: Optional[SmallestCalls] = None,
        ratio_only_columns: int = 0,
    ) -> Tuple[BaseEstimator, str]:
        """Load or fit one model; return it with its profiling precision."""
        empty_launch_table = None
        if (training_context and training_context.get("moe_skip_padding")
                and model_name in ("moe_grouped_gemm", "moe_grouped_gemm_kernel_count")
                and not training_context.get("operator_facts")):
            from frontier.execution_time_predictor.moe_empty_launch import split_empty_launch_rows
            df, empty_launch_table = split_empty_launch_rows(df)
        if len(df) == 0:
            # 提供详细的错误信息，以便调试
            context_info = ""
            if training_context:
                context_info = f"""
                Training Context:
                - Cluster Type: {training_context.get('cluster_type', 'Unknown')}
                - Device: {training_context.get('device', 'Unknown')}
                - Model Name: {training_context.get('model_name', 'Unknown')}
                - Pipeline Stages: {training_context.get('pipeline_stages', 'Unknown')}
                - Network Device: {training_context.get('network_device', 'Unknown')}
                - Tensor Parallel Size: {training_context.get('tensor_parallel_size', 'Unknown')}
                - Input File: {training_context.get('input_file', 'Unknown')}
                - Block Size: {training_context.get('block_size', 'Unknown')}
                - Feature Columns: {feature_cols}
                - Target Column: {target_col}
                """

            raise Exception(f"Training data for model {model_name} is empty.{context_info}")

        df = operator_training_rows(model_name, df, feature_cols, target_col, smallest_calls)
        profiling_precision = self._get_profiling_precision_from_df(df)
        measurement_type = self._validate_active_measurement_type(df)
        measured_scope = training_context and (
            training_context.get("operator_facts")
            or "moe_native_experts_class" in training_context.get("measurement_identity", {})
        )
        curve_count_fit = (training_context and training_context.get("operator_facts")
                           and target_col.endswith(".kernel_count"))
        hash_name = model_name
        if measured_scope:
            hash_parts = [model_name, training_context["measurement_identity"]]
            if curve_count_fit:
                hash_parts.append({"fit_rows": "active_launches"})
            hash_name = json.dumps(hash_parts, sort_keys=True)
        if empty_launch_table is not None:
            hash_name = json.dumps([hash_name, "moe_skip_padding", empty_launch_table.cache_identity()])
        hash_args = (
            hash_name,
            df,
            execution_time_predictor_config,
            profiling_precision,
            measurement_type,
        )
        hash_kwargs = _layer_contract_kwargs(layer_contract)
        if smallest_calls is not None:
            hash_kwargs["per_unit_time_fit"] = (feature_cols, target_col, smallest_calls, ratio_only_columns)
        prov_fn = getattr(self, "_provenance_cache_identity_for_context", None)
        prov_id = prov_fn(training_context) if callable(prov_fn) else None
        if prov_id is not None:
            hash_kwargs["provenance_cache_identity"] = prov_id
        model_hash = self._get_model_hash(*hash_args, **hash_kwargs)
        cached_model = self._load_model_from_cache(model_name, model_hash)
        if cached_model is not None:
            if empty_launch_table is not None:
                cached_model._frontier_moe_empty_launch_table = empty_launch_table
            if training_context and "measurement_identity" in training_context:
                self._validate_cached_measurement_identity(
                    model_name=model_name, model=cached_model,
                    requested_identity=training_context["measurement_identity"],
                )
                cached_model._frontier_cache_model_name = model_name
            if layer_contract is not None:
                requested_identity = _serialize_selected_layer_cache_identity(
                    layer_contract
                )
                if requested_identity is None:
                    raise ValueError(
                        "resolved layer contract did not produce a cache identity"
                    )
                self._validate_cached_layer_cache_identity(
                    model_name=model_name,
                    model=cached_model,
                    requested_identity=requested_identity,
                )
            if persist_exact_lookup:
                self._ensure_exact_lookup_metadata(
                    model_name=model_name,
                    model_hash=model_hash,
                    model=cached_model,
                    df=df,
                    feature_cols=feature_cols,
                    target_col=target_col,
                )
            return cached_model, profiling_precision

        # ============================================================
        # CACHE MISS: Model not found in cache
        # ============================================================
        # When running in production mode (non-dummy mode), we expect all models
        # to be pre-trained using the standalone training module and cached.
        # If a model is not found in cache, it indicates a configuration mismatch
        # or missing profiling/training step.
        #
        # To train models, use the standalone training workflow:
        # 1. Run profiling: tests/test_pd_af_profiling.sh
        # 2. Run training: tests/test_pd_af_training.sh
        # 3. Run simulation: tests/test_small_scale_pd_af_disaggregation_cluster_parallel.sh
        # ============================================================

        error_msg = f"""
        ❌ MODEL CACHE MISS ERROR ❌

        Model '{model_name}' with hash '{model_hash}' not found in cache directory: {self._cache_dir}

        Configuration Details:
        - Model Name: {model_name}
        - Cache Hash: {model_hash}
        - Cache Directory: {self._cache_dir}
        - Expected Cache File: {self._cache_dir}/{model_name}_{model_hash}.pkl
        """

        if training_context:
            error_msg += f"""
        Training Context:
        - Cluster Type: {training_context.get('cluster_type', 'Unknown')}
        - Device: {training_context.get('device', 'Unknown')}
        - Model Name: {training_context.get('model_name', 'Unknown')}
        - Tensor Parallel Size: {training_context.get('tensor_parallel_size', 'Unknown')}
        - Expert Parallel Size: {training_context.get('moe_expert_parallel_size', 'N/A')}
        - Input File: {training_context.get('input_file', 'Unknown')}
        - Feature Columns: {feature_cols}
        - Target Column: {target_col}
        """

        error_msg += f"""

        ⚠️  REQUIRED ACTION ⚠️

        This error indicates that the required model has not been pre-trained.
        Please follow the complete workflow:

        ============================================================

        NOTE: Real-time training is TEMPORARILY ENABLED for cache generation.
        """

        logger.warning(error_msg)
        logger.info(f"CACHE MISS: Training model '{model_name}' with hash '{model_hash}' in real-time...")

        # ============================================================
        # TEMPORARILY ENABLED: Real-time training code
        # ============================================================
        # This code performs real-time model training during simulation
        # initialization to generate missing cache files.
        # ============================================================

        fit_frame = df
        if curve_count_fit:
            from frontier.execution_time_predictor.moe_operator_curves import moe_curve_active_rows
            active = moe_curve_active_rows(df, training_context["operator_facts"])
            if not active.empty:
                fit_frame = active
        X, y = fit_frame[feature_cols], fit_frame[target_col]

        best_estimator = fit_operator_model(
            model_name, X, y, model_hash, self._create_estimator_and_params(execution_time_predictor_config),
            self._get_scorer, execution_time_predictor_config.k_fold_cv_splits,
            execution_time_predictor_config.num_training_job_threads,
            smallest_calls=smallest_calls, ratio_only_columns=ratio_only_columns,
            input_file=(training_context or {}).get("input_file"),
        )
        if empty_launch_table is not None:
            best_estimator._frontier_moe_empty_launch_table = empty_launch_table
        if layer_contract is not None:
            self._model_contract_identity(best_estimator, layer_contract)

        if training_context and "measurement_identity" in training_context:
            self._set_measurement_identity(best_estimator, training_context["measurement_identity"])
            best_estimator._frontier_cache_model_name = model_name
        if training_context and training_context.get("step5_training"):
            from frontier.execution_time_predictor.step5 import set_step5_model_coverage

            set_step5_model_coverage(best_estimator, df)
        if training_context and (training_context.get("step5_stage_boundary") or training_context.get("operator_facts")):
            best_estimator._frontier_feature_bounds = {
                name: (float(df[name].min()), float(df[name].max())) for name in feature_cols
            }

        if persist_exact_lookup:
            setattr(
                best_estimator,
                "_frontier_exact_lookup",
                _build_exact_feature_lookup(df, feature_cols, target_col),
            )

        self._store_model_in_cache(model_name, model_hash, best_estimator)
        return best_estimator, profiling_precision
