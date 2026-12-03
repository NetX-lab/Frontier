"""The trained-model registry, its cache keys and the persistent cache.

A trained estimator is identified by the configuration that produced it, the
profiling rows it saw, its precision and measurement family, and the layer
contract it covers.  These methods compute that identity, store and look up
estimators under it, and read and write the on-disk cache.
"""

from contextlib import contextmanager
import hashlib
import json
import math
import os
import pandas as pd
import pickle

from fasteners import InterProcessReaderWriterLock
from frontier.execution_time_predictor.cache_io import (
    atomic_pickle_dump,
    resolve_provenance_cache_identity_for_inputs,
)
from frontier.execution_time_predictor.prediction_model_identity import (
    MIGRATION_HELP_COMMAND,
    _build_exact_feature_lookup,
    _resolve_model_architecture_profile,
    _resolve_profile_typed_family_for_query,
    _serialize_selected_layer_cache_identity,
)
from frontier.execution_time_predictor.per_unit_times import SmallestCalls, work_counts_of_calls
from frontier.logger import init_logger
from frontier.model_architectures import LayerKind, ResolvedLayerContract
from frontier.moe_gating_runtime import get_moe_gating_base_model_name
from frontier.operators.binding import bind_operator_query
from frontier.operators.spec import TensorParallelMode
from frontier.measurement_contracts.runtime_identity import canonical_json
from frontier.types import ClusterType, MeasurementType
from sklearn.base import BaseEstimator
from typing import Any, Dict, List, Mapping, Optional, Tuple


logger = init_logger(__name__)


def _estimator_config(config):
    params = {}
    if hasattr(config, 'num_estimators'):  # Random Forest
        params['num_estimators'] = config.num_estimators
        params['max_depth'] = config.max_depth
        params['min_samples_split'] = config.min_samples_split
    elif hasattr(config, 'polynomial_degree'):  # Linear Regression
        params['polynomial_degree'] = config.polynomial_degree
        params['polynomial_include_bias'] = config.polynomial_include_bias
        params['polynomial_interaction_only'] = config.polynomial_interaction_only
        params['fit_intercept'] = config.fit_intercept
    return params


class PredictionModelRegistry:
    """Trained-model identity, in-memory registry and persistent cache."""

    @staticmethod
    def _get_hash_relevant_config(config) -> Dict[str, Any]:
        """
        Extract only the configuration parameters that affect model performance.

        Parameters that should be included:
        - Profiling data paths (determine input data source)
        - Prediction range parameters (determine prediction cache scope)
        - Performance adjustment parameters (affect predicted values)
        - ML hyperparameters (affect model structure)

        Parameters that should be excluded:
        - Training process parameters (k_fold_cv_splits, num_training_job_threads)
        - Runtime configuration (no_cache, skip_cpu_overhead_modeling, enable_dummy_mode, dummy_execution_time_ms)
        """
        hash_relevant_params = {
            # Category 1: Profiling data paths
            'linear_op_input_file': config.linear_op_input_file,
            'atten_input_file': config.atten_input_file,
            'all_reduce_input_file': config.all_reduce_input_file,
            'send_recv_input_file': config.send_recv_input_file,
            'moe_input_file': config.moe_input_file,
            'linear_op_kernel_only_input_file': config.linear_op_kernel_only_input_file,
            'atten_kernel_only_input_file': config.atten_kernel_only_input_file,
            'moe_kernel_only_input_file': config.moe_kernel_only_input_file,
            'cpu_overhead_input_file': config.cpu_overhead_input_file,
            'cpu_overhead_kernel_only_input_file': getattr(
                config,
                'cpu_overhead_kernel_only_input_file',
                config.cpu_overhead_input_file,
            ),

            # Category 2: Prediction range parameters
            'kv_cache_prediction_granularity': config.kv_cache_prediction_granularity,
            'prediction_max_prefill_chunk_size': config.prediction_max_prefill_chunk_size,
            'prediction_max_batch_size': config.prediction_max_batch_size,
            'prediction_max_tokens_per_request': config.prediction_max_tokens_per_request,

            # Category 3: Performance adjustment parameters
            'attn_pre_proj_calibration_scale': config.attn_pre_proj_calibration_scale,
            'prefill_phase_attn_pre_proj_calibration_scale': config.prefill_phase_attn_pre_proj_calibration_scale,
            'attn_post_proj_calibration_scale': config.attn_post_proj_calibration_scale,
            'prefill_phase_attn_post_proj_calibration_scale': config.prefill_phase_attn_post_proj_calibration_scale,
            'attn_decode_calibration_scale': config.attn_decode_calibration_scale,
            'late_decode_attn_decode_calibration_scale': config.late_decode_attn_decode_calibration_scale,
            'attn_kv_cache_save_calibration_scale': config.attn_kv_cache_save_calibration_scale,
            'prefill_phase_attn_kv_cache_save_calibration_scale': config.prefill_phase_attn_kv_cache_save_calibration_scale,
            'mlp_up_proj_calibration_scale': config.mlp_up_proj_calibration_scale,
            'prefill_phase_mlp_up_proj_calibration_scale': config.prefill_phase_mlp_up_proj_calibration_scale,
            'mlp_down_proj_calibration_scale': config.mlp_down_proj_calibration_scale,
            'decode_phase_mlp_down_proj_calibration_scale': config.decode_phase_mlp_down_proj_calibration_scale,
            'nccl_cpu_launch_overhead_ms': config.nccl_cpu_launch_overhead_ms,
            'nccl_cpu_skew_overhead_per_device_ms': config.nccl_cpu_skew_overhead_per_device_ms,
        }

        hash_relevant_params.update(_estimator_config(config))
        return hash_relevant_params

    @classmethod
    def _get_model_hash(
        cls,
        model_name: str,
        df: pd.DataFrame,
        execution_time_predictor_config,
        profiling_precision: str,
        measurement_type: MeasurementType,
        layer_contract: Optional[ResolvedLayerContract] = None,
        *,
        per_unit_time_fit: Optional[Tuple[List[str], str, SmallestCalls, int]] = None,
        provenance_cache_identity: Optional[str] = None,
    ) -> str:
        """
        Calculate hash for model caching based on configuration and data.

        Hash is calculated from:
        1. Hash-relevant configuration parameters (excluding runtime/training process params)
        2. Model name
        3. DataFrame content hash

        This ensures that only changes to parameters that affect model performance
        will invalidate the cache.
        """
        if per_unit_time_fit is not None:
            feature_cols, target_col, smallest_calls, ratio_only_columns = per_unit_time_fit
            calls = work_counts_of_calls(smallest_calls, feature_cols[: len(feature_cols) - ratio_only_columns])
            # Keep row order and every target bit; auxiliary columns and the frame index do not train the fit.
            rows = df[[*feature_cols, target_col]].to_numpy(dtype="<f8").tobytes()
            identity = ["per_unit_times_with_ratio", model_name, _estimator_config(execution_time_predictor_config),
                        execution_time_predictor_config.k_fold_cv_splits, profiling_precision, measurement_type.value,
                        _serialize_selected_layer_cache_identity(layer_contract), feature_cols, target_col,
                        {kind: counts.tolist() for kind, counts in calls.items()}, hashlib.md5(rows).hexdigest()]
            if provenance_cache_identity is not None:
                identity.append({"provenance_cache_identity": provenance_cache_identity})
            # Legacy keys have eight digits; the two forms cannot read each other's pickles.
            return hashlib.md5(json.dumps(identity, sort_keys=True).encode()).hexdigest()

        # Extract only hash-relevant parameters
        hash_relevant_config = cls._get_hash_relevant_config(execution_time_predictor_config)
        config_str = str(sorted(hash_relevant_config.items()))  # Sort for deterministic ordering

        # Calculate DataFrame hash
        df_hash_str = hashlib.md5(df.to_json().encode("utf-8")).hexdigest()

        selected_identity = _serialize_selected_layer_cache_identity(layer_contract)
        contract_component = (
            f"_{selected_identity}" if selected_identity is not None else ""
        )
        provenance_component = (
            f"_prov_{provenance_cache_identity}"
            if provenance_cache_identity is not None
            else ""
        )

        # Combine all components.  The selected semantic domain is part of a
        # typed key; physical layer occurrence is intentionally absent.
        combined_str = (
            f"{config_str}_{model_name}_{df_hash_str}_{profiling_precision}_"
            f"{measurement_type.value}{contract_component}{provenance_component}"
        )
        hash_value = hashlib.md5(combined_str.encode("utf-8")).hexdigest()[:8]

        # Debug output for hash calculation
        if model_name == "attn_pre_proj":
            logger.info(f"[DEBUG] Hash calculation for {model_name}:")
            logger.info(f"  - DataFrame shape: {df.shape}")
            logger.info(f"  - DataFrame hash: {df_hash_str[:16]}...")
            logger.info(f"  - Hash-relevant config keys: {sorted(hash_relevant_config.keys())}")
            logger.info(f"  - Final hash: {hash_value}")

        return hash_value

    @staticmethod
    def _get_profiling_precision_from_df(df: pd.DataFrame) -> str:
        """Extract profiling precision from DataFrame.

        FAIL-FAST: Raises ValueError if profiling_precision column is missing or invalid.
        This enforces strict metadata requirements and prevents silent fallbacks.
        """
        if "profiling_precision" not in df.columns:
            raise ValueError(
                "profiling_precision column is missing from profiling data. "
                f"Run '{MIGRATION_HELP_COMMAND}' to add required metadata columns to legacy CSV files."
            )

        precision_values = df["profiling_precision"].dropna().unique().tolist()
        if not precision_values:
            raise ValueError("profiling_precision column is empty")
        if len(precision_values) > 1:
            raise ValueError(
                f"Multiple profiling_precision values found: {precision_values}"
            )
        return str(precision_values[0]).upper()

    def _get_measurement_type_from_df(self, df: pd.DataFrame) -> MeasurementType:
        if "measurement_type" not in df.columns:
            raise ValueError(
                "measurement_type column is missing from profiling data. "
                f"Run '{MIGRATION_HELP_COMMAND}' to add required metadata columns to legacy CSV files."
            )

        measurement_values = df["measurement_type"].dropna().unique().tolist()
        if not measurement_values:
            raise ValueError("measurement_type column is empty")
        if len(measurement_values) > 1:
            raise ValueError(
                f"Multiple measurement_type values found: {measurement_values}"
            )
        return MeasurementType.from_string(str(measurement_values[0]))

    def _validate_active_measurement_type(self, df: pd.DataFrame) -> MeasurementType:
        measurement_type = self._get_measurement_type_from_df(df)
        if measurement_type != self._active_measurement_type:
            raise ValueError(
                f"measurement_type mismatch: expected {self._active_measurement_type.value} "
                f"but found {measurement_type.value}."
            )
        return measurement_type

    @staticmethod

    def _validate_cached_layer_cache_identity(
        *,
        model_name: str,
        model: BaseEstimator,
        requested_identity: str,
    ) -> None:
        """Reject a typed cache entry whose selected domain does not match."""

        cached_identity = getattr(model, "_frontier_layer_cache_identity", None)
        if cached_identity is None:
            raise ValueError(
                f"Cached model {model_name!r} is missing selected layer cache identity"
            )
        if not isinstance(cached_identity, str):
            raise ValueError(
                f"Cached model {model_name!r} has an invalid selected layer cache "
                f"identity of type {type(cached_identity).__name__}"
            )
        if cached_identity != requested_identity:
            raise ValueError(
                f"Cached model {model_name!r} selected layer cache identity mismatch: "
                f"cached={cached_identity!r}, requested={requested_identity!r}"
            )

    @staticmethod

    def _model_contract_identity(
        model: BaseEstimator,
        layer_contract: Optional[ResolvedLayerContract],
    ) -> Optional[str]:
        """Attach and return the selected semantic identity for a model."""

        requested_identity = _serialize_selected_layer_cache_identity(layer_contract)
        attached_identity = getattr(model, "_frontier_layer_cache_identity", None)
        if attached_identity is not None and not isinstance(attached_identity, str):
            raise TypeError(
                "_frontier_layer_cache_identity must be a string when present"
            )
        if (
            requested_identity is not None
            and attached_identity is not None
            and requested_identity != attached_identity
        ):
            raise ValueError(
                "model selected layer cache identity conflicts with the requested "
                "contract"
            )
        identity = requested_identity or attached_identity
        if identity is not None:
            setattr(model, "_frontier_layer_cache_identity", identity)
        return identity

    def _contract_model_registry(
        self, family_name: str
    ) -> Dict[Tuple[str, Any], BaseEstimator]:
        registry_attr = {
            "eager": "_trained_models_eager_by_contract",
            "device_event": "_trained_models_device_event_by_contract",
            "kernel_only": "_trained_models_kernel_only_by_contract",
        }.get(family_name)
        if registry_attr is None:
            raise ValueError(f"Unsupported family_name={family_name!r}")
        return getattr(self, registry_attr)

    def _contract_precision_registry(
        self, family_name: str
    ) -> Dict[str, Dict[Tuple[str, Any], BaseEstimator]]:
        registry_attr = {
            "eager": "_models_by_precision_eager_by_contract",
            "device_event": "_models_by_precision_device_event_by_contract",
            "kernel_only": "_models_by_precision_kernel_only_by_contract",
        }.get(family_name)
        if registry_attr is None:
            raise ValueError(f"Unsupported family_name={family_name!r}")
        return getattr(self, registry_attr)

    def _legacy_model_registry(self, family_name: str) -> Dict[str, BaseEstimator]:
        registry_attr = {
            "eager": "_trained_models_eager",
            "device_event": "_trained_models_device_event",
            "kernel_only": "_trained_models_kernel_only",
        }.get(family_name)
        if registry_attr is None:
            raise ValueError(f"Unsupported family_name={family_name!r}")
        return getattr(self, registry_attr)

    def _legacy_precision_registry(
        self, family_name: str
    ) -> Dict[str, Dict[str, BaseEstimator]]:
        registry_attr = {
            "eager": "_models_by_precision_eager",
            "device_event": "_models_by_precision_device_event",
            "kernel_only": "_models_by_precision_kernel_only",
        }.get(family_name)
        if registry_attr is None:
            raise ValueError(f"Unsupported family_name={family_name!r}")
        return getattr(self, registry_attr)

    def _legacy_precision_bucket(
        self, family_name: str, precision_key: str
    ) -> Dict[str, BaseEstimator]:
        if not isinstance(precision_key, str) or not precision_key:
            raise ValueError(
                f"precision_key must be a non-empty string, got {precision_key!r}"
            )
        registry = self._legacy_precision_registry(family_name)
        canonical_key = precision_key.upper()
        bucket = registry.get(canonical_key)
        if bucket is not None:
            return bucket
        for stored_key, stored_bucket in registry.items():
            if str(stored_key).upper() == canonical_key:
                return stored_bucket
        return {}

    def _cluster_models_store(self) -> Dict[Tuple[str, ClusterType], Dict[Tuple[str, Optional[Any]], BaseEstimator]]:
        return self.__dict__.setdefault("_cluster_models_by_family", {})

    def _cluster_precision_store(self) -> Dict[Tuple[str, ClusterType, str], Dict[Tuple[str, Optional[Any]], BaseEstimator]]:
        return self.__dict__.setdefault("_cluster_precision_models_by_family", {})

    def _has_isolated_cluster_views(self, family_name: str) -> bool:
        return (
            len(
                {
                    ct
                    for fam, ct in self._cluster_models_store()
                    if fam == family_name
                }
            )
            > 1
        )

    def _signature_bindings_store(self) -> Dict[str, List[Tuple[str, str, Optional[Any], str, BaseEstimator]]]:
        return self.__dict__.setdefault("_signature_model_bindings", {})

    @contextmanager
    def _cluster_training_scope(
        self,
        cluster_type: Optional[ClusterType],
        signature: Optional[str] = None,
    ):
        prev_cluster = self.__dict__.get("_active_training_cluster_type", None)
        prev_sigs = self.__dict__.get("_active_training_signatures", ())
        if cluster_type is not None:
            self.__dict__["_active_training_cluster_type"] = cluster_type
        if signature is not None:
            self.__dict__["_active_training_signatures"] = (*prev_sigs, signature)
        try:
            yield
        finally:
            self.__dict__["_active_training_cluster_type"] = prev_cluster
            self.__dict__["_active_training_signatures"] = prev_sigs

    def _replay_signature_cluster_bindings(
        self,
        cluster_type: Optional[ClusterType],
        signature: Optional[str],
    ) -> None:
        if cluster_type is None or signature is None:
            return
        recorded = self._signature_bindings_store().get(signature)
        if not recorded:
            return
        store = self._cluster_models_store()
        prec_store = self._cluster_precision_store()
        for family_name, model_name, identity, precision_key, model in recorded:
            store.setdefault((family_name, cluster_type), {})[(model_name, identity)] = model
            prec_store.setdefault((family_name, cluster_type, precision_key), {})[(model_name, identity)] = model

    def _provenance_cache_identity_for_context(
        self,
        training_context: Optional[Mapping[str, Any]],
    ) -> Optional[str]:
        snapshot = getattr(self, "_admission_snapshot", None)
        policy = getattr(self, "_admission_policy", None)
        has_explicit_policy = bool(getattr(self, "_has_explicit_admission_policy", False))
        uniformity_digest = getattr(self, "_uniformity_digest", None)
        if training_context is None:
            return resolve_provenance_cache_identity_for_inputs(
                snapshot=snapshot,
                policy=policy,
                has_explicit_policy=has_explicit_policy,
                uniformity_digest=uniformity_digest,
            )

        raw_input_file = training_context.get("input_file")
        is_step5_union = bool(training_context.get("step5_training")) or isinstance(
            raw_input_file, (list, tuple)
        )
        paths: list[str] = []
        if isinstance(raw_input_file, (list, tuple)):
            paths.extend(str(item) for item in raw_input_file if item)
        elif raw_input_file:
            paths.append(str(raw_input_file))

        cluster_type = (
            None
            if is_step5_union
            else training_context.get("raw_cluster_type") or training_context.get("cluster_type")
        )
        return resolve_provenance_cache_identity_for_inputs(
            snapshot=snapshot,
            policy=policy,
            has_explicit_policy=has_explicit_policy,
            paths=paths,
            cluster_type=cluster_type,
            compute_sku=training_context.get("device"),
            network_sku=training_context.get("network_device") or training_context.get("device"),
            uniformity_digest=uniformity_digest,
            include_manifest_identity=(not is_step5_union or snapshot is not None),
        )

    def _store_model_precision(
        self,
        model_name: str,
        precision: str,
        model: BaseEstimator,
        layer_contract: Optional[ResolvedLayerContract] = None,
    ) -> None:
        if not isinstance(precision, str) or not precision.strip():
            raise ValueError(f"precision must be a non-empty string, got {precision!r}")
        precision_key = precision.upper()
        family_name = self._measurement_family_name(self._active_measurement_type)
        identity = self._model_contract_identity(model, layer_contract)
        binding = (self._native_measurement_binding(self._measurement_identity(model))
                   if hasattr(model, "_frontier_measurement_identity") else None)
        if binding is not None:
            identity = (identity, precision_key, canonical_json(binding))

        active_cluster = self.__dict__.get("_active_training_cluster_type", None)
        if active_cluster is not None:
            self._cluster_models_store().setdefault((family_name, active_cluster), {})[
                (model_name, identity)
            ] = model
            self._cluster_precision_store().setdefault((family_name, active_cluster, precision_key), {})[
                (model_name, identity)
            ] = model
        for active_sig in self.__dict__.get("_active_training_signatures", ()):
            self._signature_bindings_store().setdefault(active_sig, []).append(
                (family_name, model_name, identity, precision_key, model)
            )

        if identity is None:
            self._legacy_model_registry(family_name)[model_name] = model
            self._legacy_precision_registry(family_name).setdefault(
                precision_key, {}
            )[model_name] = model
            return

        model_key = (model_name, identity)
        self._contract_model_registry(family_name)[model_key] = model
        self._contract_precision_registry(family_name).setdefault(
            precision_key, {}
        )[model_key] = model

    def _get_family_model(
        self,
        family_name: str,
        model_name: str,
        *,
        precision_key: Optional[str] = None,
        requested_identity: Optional[str] = None,
        native_binding: Optional[Mapping[str, Any]] = None,
        include_native: bool = True,
        cluster_type: Optional[ClusterType] = None,
    ) -> Optional[BaseEstimator]:
        if cluster_type is not None and self._has_isolated_cluster_views(family_name):
            cluster_source = (
                self._cluster_precision_store().get((family_name, cluster_type, precision_key.upper()), {})
                if precision_key is not None
                else self._cluster_models_store().get((family_name, cluster_type), {})
            )
            if cluster_source:
                typed_cands = {
                    identity: cand
                    for (cand_name, identity), cand in cluster_source.items()
                    if cand_name == model_name
                    and identity is not None
                    and (include_native or not isinstance(identity, tuple))
                }
                if requested_identity is not None:
                    typed_cands = {
                        key: model
                        for key, model in typed_cands.items()
                        if (key[0] if isinstance(key, tuple) else key) == requested_identity
                    }
                if native_binding is not None:
                    requested = self._native_measurement_binding(native_binding)
                    if requested is None:
                        raise ValueError("native binding query requires native_context")
                    typed_cands = {
                        key: model
                        for key, model in typed_cands.items()
                        if isinstance(key, tuple)
                        and all(json.loads(key[2]).get(field) == value for field, value in requested.items())
                    }
                legacy_cand = cluster_source.get((model_name, None))
                legacy_id = getattr(legacy_cand, "_frontier_layer_cache_identity", None) if legacy_cand is not None else None
                if requested_identity is not None:
                    if len(typed_cands) == 1:
                        return next(iter(typed_cands.values()))
                    if not typed_cands and native_binding is None and legacy_cand is not None and legacy_id == requested_identity:
                        return legacy_cand
                    if not typed_cands:
                        return None
                if len(typed_cands) == 1 and (native_binding is not None or legacy_cand is None or legacy_id == next(iter(typed_cands))):
                    return next(iter(typed_cands.values()))
                if not typed_cands and native_binding is None and legacy_cand is not None:
                    return legacy_cand

        if precision_key is not None:
            precision_key = precision_key.upper()
            source = self._contract_precision_registry(family_name).get(
                precision_key, {}
            )
        else:
            source = self._contract_model_registry(family_name)

        typed_candidates = {
            identity: candidate
            for (candidate_name, identity), candidate in source.items()
            if candidate_name == model_name
            and (include_native or not isinstance(identity, tuple))
        }
        if requested_identity is not None:
            typed_candidates = {
                key: model for key, model in typed_candidates.items()
                if (key[0] if isinstance(key, tuple) else key) == requested_identity
            }
        if native_binding is not None:
            requested = self._native_measurement_binding(native_binding)
            if requested is None:
                raise ValueError("native binding query requires native_context")
            typed_candidates = {
                key: model for key, model in typed_candidates.items()
                if isinstance(key, tuple) and all(
                    json.loads(key[2]).get(field) == value for field, value in requested.items()
                )
            }
        legacy = (
            self._legacy_precision_bucket(family_name, precision_key).get(model_name)
            if precision_key is not None
            else self._legacy_model_registry(family_name).get(model_name)
        )
        legacy_identity = (
            getattr(legacy, "_frontier_layer_cache_identity", None)
            if legacy is not None
            else None
        )

        if requested_identity is not None:
            if len(typed_candidates) == 1:
                return next(iter(typed_candidates.values()))
            if (not typed_candidates and native_binding is None
                    and legacy is not None and legacy_identity == requested_identity):
                return legacy
            if not typed_candidates:
                return None

        if len(typed_candidates) > 1:
            if any(isinstance(key, tuple) for key in typed_candidates):
                raise ValueError(
                    f"Model '{model_name}' has ambiguous native bindings; "
                    "provide the native binding for the selected group and width"
                )
            identities = sorted(
                "<legacy>" if identity is None else identity
                for identity in typed_candidates
            )
            raise ValueError(
                f"Model '{model_name}' has multiple layer contracts; provide "
                f"layer_contract. Available identities: {identities}"
            )
        if len(typed_candidates) == 1:
            typed_identity = next(iter(typed_candidates))
            if native_binding is None and legacy is not None and legacy_identity != typed_identity:
                raise ValueError(
                    f"Model '{model_name}' has multiple layer contracts; provide "
                    f"layer_contract. Available identities: "
                    f"[{typed_identity!r}, {legacy_identity or '<legacy>'!r}]"
                )
            return next(iter(typed_candidates.values()))
        return legacy if native_binding is None else None

    def _resolve_cluster_model_contract(
        self,
        cluster_type: Optional[ClusterType],
        model_name: str,
    ) -> Optional[ResolvedLayerContract]:
        """Resolve the typed domain requested by one cluster view."""

        if cluster_type is None:
            return None
        cluster_configs = getattr(self, "_cluster_configs", None) or {}
        cluster_config = cluster_configs.get(cluster_type)
        if cluster_config is None:
            return None
        replica_config = getattr(cluster_config, "replica_config", None)
        model_config = getattr(replica_config, "model_config", None)
        if replica_config is None or model_config is None:
            return None
        architecture_profile = _resolve_model_architecture_profile(model_config)
        if architecture_profile is None:
            return None
        base_name = get_moe_gating_base_model_name(model_name)
        typed_family = _resolve_profile_typed_family_for_query(
            architecture_profile, base_name
        )
        if typed_family is None:
            return None
        family_id, layer_kind = typed_family
        binding = bind_operator_query(base_name, family_id=family_id)
        if binding.tp_mode is TensorParallelMode.REPLICATED:
            return None
        return self._resolve_typed_layer_contract(
            base_name,
            cluster_type,
            replica_config,
            is_moe_model=layer_kind is not LayerKind.DENSE,
        )

    def _is_ffn_typed_model_for_cluster(
        self,
        cluster_type: Optional[ClusterType],
        model_name: str,
    ) -> bool:
        """Return whether a model belongs to an FFN domain excluded by a view."""

        if cluster_type != ClusterType.DECODE_ATTN:
            return False
        cluster_config = self._cluster_configs.get(cluster_type)
        replica_config = getattr(cluster_config, "replica_config", None)
        model_config = getattr(replica_config, "model_config", None)
        architecture_profile = _resolve_model_architecture_profile(model_config)
        if architecture_profile is None:
            return False
        base_name = get_moe_gating_base_model_name(model_name)
        return _resolve_profile_typed_family_for_query(
            architecture_profile, base_name
        ) is not None

    def _models_view_for_family(
        self,
        family_name: str,
        cluster_type: Optional[ClusterType] = None,
        *, model_name: Optional[str] = None,
    ) -> Dict[str, BaseEstimator]:
        """Project legacy names and native hash labels, optionally for one registry name."""

        cluster_bucket = (
            self._cluster_models_store().get((family_name, cluster_type))
            if cluster_type is not None
            else None
        )
        if cluster_bucket:
            models: Dict[str, BaseEstimator] = {}
            names = {
                name
                for (name, identity) in cluster_bucket
                if not isinstance(identity, tuple) and (model_name is None or name == model_name)
            }
            for (name, identity), model in cluster_bucket.items():
                if model_name is not None and name != model_name:
                    continue
                if isinstance(identity, tuple) and not self._is_ffn_typed_model_for_cluster(cluster_type, name):
                    label = f"{name}:{model._frontier_model_hash}"
                    if (
                        label in models
                        and models[label]._frontier_measurement_identity != model._frontier_measurement_identity
                    ):
                        raise ValueError(f"Conflicting native model artifacts for {label!r}")
                    models[label] = model
            for target_name in sorted(names):
                if self._is_ffn_typed_model_for_cluster(cluster_type, target_name):
                    continue
                contract = self._resolve_cluster_model_contract(cluster_type, target_name)
                req_identity = _serialize_selected_layer_cache_identity(contract)
                candidates = {
                    identity: m
                    for (cand_name, identity), m in cluster_bucket.items()
                    if cand_name == target_name and not isinstance(identity, tuple)
                }
                if req_identity is not None:
                    matched = candidates.get(req_identity)
                    if matched is None:
                        fallback = candidates.get(None)
                        if fallback is not None and getattr(fallback, "_frontier_layer_cache_identity", None) == req_identity:
                            matched = fallback
                    if matched is None:
                        raise ValueError(
                            f"No trained model for {target_name!r} matches the typed contract "
                            f"requested by cluster {cluster_type!r}: {req_identity}"
                        )
                    models[target_name] = matched
                elif None in candidates and len(candidates) == 1:
                    models[target_name] = candidates[None]
                elif len(candidates) == 1:
                    models[target_name] = next(iter(candidates.values()))
                elif candidates:
                    raise ValueError(
                        f"Model '{target_name}' has multiple layer contracts for cluster {cluster_type!r}"
                    )
            return models

        names = {name for name in self._legacy_model_registry(family_name)
                 if model_name is None or name == model_name}
        names.update(
            name
            for name, identity in self._contract_model_registry(family_name)
            if not isinstance(identity, tuple) and (model_name is None or name == model_name)
        )
        models: Dict[str, BaseEstimator] = {}
        for (name, identity), model in self._contract_model_registry(family_name).items():
            if model_name is not None and name != model_name:
                continue
            if isinstance(identity, tuple) and not self._is_ffn_typed_model_for_cluster(cluster_type, name):
                label = f"{name}:{model._frontier_model_hash}"
                if (label in models
                        and models[label]._frontier_measurement_identity != model._frontier_measurement_identity):
                    raise ValueError(f"Conflicting native model artifacts for {label!r}")
                models[label] = model
        for model_name in sorted(names):
            if self._is_ffn_typed_model_for_cluster(cluster_type, model_name):
                continue
            contract = self._resolve_cluster_model_contract(cluster_type, model_name)
            identity = _serialize_selected_layer_cache_identity(contract)
            model = self._get_family_model(
                family_name,
                model_name,
                requested_identity=identity,
                include_native=False,
            )
            if identity is not None and model is None:
                raise ValueError(
                    f"No trained model for {model_name!r} matches the typed contract "
                    f"requested by cluster {cluster_type!r}: {identity}"
                )
            if model is not None:
                models[model_name] = model
        return models

    def get_model(
        self,
        model_name: str,
        precision: Optional[str] = None,
        layer_contract: Optional[ResolvedLayerContract] = None,
        *, native_binding: Optional[Mapping[str, Any]] = None,
    ) -> Optional[BaseEstimator]:
        """Get a model by name, precision, and optional typed contract."""

        if self._all_dummy_mode:
            return None
        requested_identity = _serialize_selected_layer_cache_identity(layer_contract)
        precision_key = precision.upper() if precision else None
        for family_name in ("eager", "device_event", "kernel_only"):
            model = self._get_family_model(
                family_name,
                model_name,
                precision_key=precision_key,
                requested_identity=requested_identity,
                native_binding=native_binding,
            )
            if model is not None:
                return model

        if precision_key is not None:
            available_precisions = sorted(
                {
                    str(value).upper()
                    for value in self._contract_precision_registry("eager")
                }
                | {
                    str(value).upper()
                    for value in self._contract_precision_registry("device_event")
                }
                | {
                    str(value).upper()
                    for value in self._contract_precision_registry("kernel_only")
                }
                | {
                    str(value).upper()
                    for value in self._legacy_precision_registry("eager")
                }
                | {
                    str(value).upper()
                    for value in self._legacy_precision_registry("device_event")
                }
                | {
                    str(value).upper()
                    for value in self._legacy_precision_registry("kernel_only")
                }
            )
            raise ValueError(
                f"Model '{model_name}' not available for precision '{precision_key}'. "
                f"Available precisions: {available_precisions}. "
                "Ensure profiling data matches the requested precision."
            )
        return None

    def _load_model_from_cache(self, model_name: str, model_hash: str) -> BaseEstimator:
        with InterProcessReaderWriterLock(f"{self._cache_dir}/{model_hash}_model_lock.file").read_lock():
            cache_file = f"{self._cache_dir}/{model_name}_{model_hash}.pkl"
            if not os.path.exists(cache_file):
                return None
            logger.info(f"✓ Loaded pre-trained model '{model_name}' from cache (hash: {model_hash})")
            logger.info(f"  Cache file: {cache_file}")
            with open(cache_file, "rb") as stream:
                return pickle.load(stream)

    def _store_model_in_cache(self, model_name: str, model_hash: str, model: BaseEstimator) -> None:
        with InterProcessReaderWriterLock(f"{self._cache_dir}/{model_hash}_model_lock.file").write_lock():
            cache_file = f"{self._cache_dir}/{model_name}_{model_hash}.pkl"
            atomic_pickle_dump(model, cache_file)
            logger.info(f"✓ Saved trained model '{model_name}' to cache (hash: {model_hash})")
            logger.info(f"  Cache file: {cache_file}")

    def _ensure_exact_lookup_metadata(
        self,
        *,
        model_name: str,
        model_hash: str,
        model: BaseEstimator,
        df: pd.DataFrame,
        feature_cols: List[str],
        target_col: str,
    ) -> None:
        """Migrate missing lookup metadata once; a warm hit never republishes it."""
        if hasattr(model, "_frontier_exact_lookup"):
            exact_lookup = getattr(model, "_frontier_exact_lookup")
            if not isinstance(exact_lookup, Mapping):
                raise ValueError(
                    f"Exact lookup metadata for {model_name} must be a mapping"
                )
            return

        setattr(
            model,
            "_frontier_exact_lookup",
            _build_exact_feature_lookup(df, feature_cols, target_col),
        )
        self._store_model_in_cache(model_name, model_hash, model)

    @staticmethod
    def _native_measurement_binding(identity: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        """Normalize explicit native selectors; point layouts remain row evidence."""
        if "native_context" not in identity:
            return None
        from frontier.moe_load_imbalance import moe_native_binding_context
        binding = {
            field: json.loads(identity[field]) if isinstance(identity[field], str) else identity[field]
            for field in ("native_context", "selected_native_metadata")
            if field in identity
        }
        if any(not isinstance(value, Mapping) or not value for value in binding.values()):
            raise ValueError("native binding fields must be explicit nonempty mappings")
        binding["native_context"] = moe_native_binding_context(binding["native_context"])
        if "selected_native_metadata" in binding:
            selected = dict(binding["selected_native_metadata"])
            if "native_binding" in selected:
                value = selected["native_binding"]
                selected["native_binding"] = moe_native_binding_context(
                    json.loads(value) if isinstance(value, str) else value
                )
            binding["selected_native_metadata"] = selected
        return json.loads(canonical_json(binding))

    @staticmethod
    def _canonical_measurement_identity(identity: Mapping[str, Any]) -> str:
        """Serialize explicit provenance without defaults or JSON coercions."""

        if not isinstance(identity, Mapping) or not identity:
            raise ValueError("measurement identity must be a nonempty mapping")
        if any(value is None or isinstance(value, (str, Mapping, list, tuple)) and not value
               for value in identity.values()):
            raise ValueError("measurement identity fields must be explicit and nonempty")

        def normalize(value, field):
            if field in ("identity.native_context", "identity.selected_native_metadata") and isinstance(value, Mapping):
                return json.loads(canonical_json(value))
            if isinstance(value, Mapping):
                result = {}
                for key, item in value.items():
                    if not isinstance(key, str) or not key.strip():
                        raise ValueError(f"measurement identity {field} requires nonempty string keys")
                    result[key] = normalize(item, f"{field}.{key}")
                return result
            if isinstance(value, (list, tuple)):
                return [normalize(item, f"{field}[{index}]") for index, item in enumerate(value)]
            if isinstance(value, str):
                if not value.strip():
                    raise ValueError(f"measurement identity {field} must be nonempty")
            elif type(value) is float:
                if not math.isfinite(value):
                    raise ValueError(f"measurement identity {field} must be finite JSON")
            elif type(value) not in (int, bool):
                raise ValueError(f"measurement identity {field} must be nonempty finite JSON")
            return value

        return json.dumps(
            normalize(identity, "identity"), sort_keys=True, separators=(",", ":"),
            ensure_ascii=True, allow_nan=False,
        )

    @staticmethod
    def _measurement_identity(model: BaseEstimator) -> Dict[str, Any]:
        """Read fixed provenance; the selected estimator's current marker wins."""
        marker = model._frontier_measurement_identity
        cached = getattr(model, "_frontier_parsed_measurement_identity", None)
        if cached is None or cached[0] != marker:
            if not isinstance(marker, str):
                raise ValueError("model measurement identity marker must be a string")
            identity = json.loads(marker)
            PredictionModelRegistry._canonical_measurement_identity(identity)
            cached = model._frontier_parsed_measurement_identity = (marker, identity)
        return cached[1]

    @staticmethod
    def _set_measurement_identity(model: BaseEstimator, identity: Mapping[str, Any]) -> str:
        """Attach the canonical measurement identity before atomic cache storage."""

        canonical = PredictionModelRegistry._canonical_measurement_identity(identity)
        attached = getattr(model, "_frontier_measurement_identity", None)
        if attached is not None and attached != canonical:
            raise ValueError("model measurement identity conflicts with the requested identity")
        model._frontier_measurement_identity = canonical
        PredictionModelRegistry._measurement_identity(model)
        return canonical

    @staticmethod
    def _validate_cached_measurement_identity(
        *, model_name: str, model: BaseEstimator, requested_identity: Mapping[str, Any],
    ) -> None:
        """Reject missing or mismatched provenance only on an explicit request."""

        requested = PredictionModelRegistry._canonical_measurement_identity(requested_identity)
        attached = getattr(model, "_frontier_measurement_identity", None)
        if attached is None:
            raise ValueError(f"Cached model {model_name!r} is missing measurement identity marker")
        if not isinstance(attached, str) or attached != requested:
            raise ValueError(f"Cached model {model_name!r} measurement identity mismatch")
        PredictionModelRegistry._measurement_identity(model)
