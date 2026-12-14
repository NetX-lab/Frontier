"""Sources of raw operator times, before predictor calibration and composition."""

from abc import ABC, abstractmethod
from bisect import bisect_right
from collections import defaultdict
from contextlib import contextmanager
import math
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from frontier.execution_time_predictor.random_forest_prediction import predict_regressor
from frontier.moe_ep_workload import EPLaneWorkload, resolve_ep_lane_workload
from frontier.moe_load_imbalance import (
    MOE_LOAD_IMBALANCE_FEATURES, MOE_SHUFFLING_WORK_COUNT, MoELoadImbalanceInput,
    block_size_m_for_tokens, moe_grouped_gemm_schema, moe_operator_curve_features,
)
from frontier.operator_work.attention import AttentionWork, KVCacheSaveWork
from frontier.operator_work.grouped_gemm import (
    RoutedExpertWork, grouped_gemm_lane_work_of_ep_lane, num_tokens_post_padded,
)
from frontier.types import MeasurementType


def measurement_family_name(measurement_type: MeasurementType) -> str:
    if measurement_type == MeasurementType.CUDA_EVENT:
        return "eager"
    if measurement_type == MeasurementType.DEVICE_EVENT:
        return "device_event"
    if measurement_type == MeasurementType.KERNEL_ONLY:
        return "kernel_only"
    raise ValueError(f"Unsupported measurement_type={measurement_type!r}")


class OperatorCostSource(ABC):
    @abstractmethod
    def has_operator(self, operator_name: str) -> bool:
        """Whether the active source can price the operator."""

    @abstractmethod
    def reads_lane_loads(self, operator_name: str) -> bool:
        """Whether pricing this operator needs the expert loads of its lane."""

    @abstractmethod
    def use_measurement_type(self, measurement_type: MeasurementType) -> None:
        """Select the measurements for subsequent queries."""

    @abstractmethod
    def time_ms(self, operator_name: str, work: int | AttentionWork | KVCacheSaveWork | RoutedExpertWork) -> float:
        """Return the raw operator time in milliseconds for the specified work."""


_PREDICTION_FEATURE_DEFAULT_BOUNDS: Dict[str, Tuple[float | None, float | None]] = {
    "batch_composition_ratio": (0.0, 1.0),
    "is_decode": (0.0, 1.0),
    "is_prefill": (0.0, 1.0),
}

# Equivalent float64 computations of one feature differ by a few ulps; for
# example, the load CV of the same expert counts in another order or scale.
# A value within this many ulps of a declared bound is that bound.
_PREDICTION_BOUND_ROUNDING_ULPS = 16


def _as_prediction_feature_names(
    model_name: str,
    raw_feature_names: Any,
) -> Tuple[str, ...]:
    if isinstance(raw_feature_names, (str, bytes)):
        raise ValueError(
            f"On-demand prediction feature schema for {model_name} must be a sequence"
        )
    try:
        feature_names = tuple(str(name) for name in raw_feature_names)
    except TypeError as exc:
        raise ValueError(
            f"On-demand prediction feature schema for {model_name} is invalid"
        ) from exc
    if not feature_names or any(not name for name in feature_names):
        raise ValueError(
            f"On-demand prediction feature schema for {model_name} must be non-empty"
        )
    if len(set(feature_names)) != len(feature_names):
        raise ValueError(
            f"On-demand prediction feature schema for {model_name} contains duplicates: "
            f"{feature_names!r}"
        )
    return feature_names


def _coerce_finite_prediction_feature(model_name: str, feature_name: str, value: Any) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(
            f"On-demand prediction feature {feature_name!r} for {model_name} must be numeric"
        )
    try:
        numeric_value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"On-demand prediction feature {feature_name!r} for {model_name} is not numeric: "
            f"{value!r}"
        ) from exc
    if not math.isfinite(numeric_value):
        raise ValueError(
            f"On-demand prediction feature {feature_name!r} for {model_name} must be finite; "
            f"got {value!r}"
        )
    if numeric_value < 0.0:
        raise ValueError(
            f"On-demand prediction feature {feature_name!r} for {model_name} must be "
            f"non-negative; got {numeric_value}"
        )
    return numeric_value


def _parse_prediction_bounds(
    model_name: str,
    feature_name: str,
    raw_bounds: Any,
) -> Tuple[float | None, float | None]:
    if isinstance(raw_bounds, Mapping):
        lower = raw_bounds.get("min", raw_bounds.get("lower"))
        upper = raw_bounds.get("max", raw_bounds.get("upper"))
    elif isinstance(raw_bounds, (tuple, list)) and len(raw_bounds) == 2:
        lower, upper = raw_bounds
    else:
        raise ValueError(
            f"On-demand prediction bounds for {model_name}/{feature_name} must be "
            "a two-item sequence or mapping"
        )

    parsed: list[float | None] = []
    for bound_name, bound in (("minimum", lower), ("maximum", upper)):
        if bound is None:
            parsed.append(None)
            continue
        try:
            numeric_bound = float(bound)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"On-demand prediction {bound_name} bound for {model_name}/{feature_name} "
                f"is not numeric: {bound!r}"
            ) from exc
        if not math.isfinite(numeric_bound):
            raise ValueError(
                f"On-demand prediction {bound_name} bound for {model_name}/{feature_name} "
                f"must be finite: {bound!r}"
            )
        parsed.append(numeric_bound)

    minimum, maximum = parsed
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError(
            f"On-demand prediction bounds for {model_name}/{feature_name} are inverted: "
            f"{minimum} > {maximum}"
        )
    return minimum, maximum


def _validate_prediction_constraints(
    model_name: str,
    features: Mapping[str, float],
    raw_constraints: Any,
) -> None:
    if raw_constraints is None:
        return
    if not isinstance(raw_constraints, (tuple, list)):
        raise ValueError(
            f"On-demand prediction relational constraints for {model_name} must be a sequence"
        )
    for constraint in raw_constraints:
        if not isinstance(constraint, Mapping):
            raise ValueError(
                f"On-demand prediction relational constraint for {model_name} is invalid"
            )
        constraint_type = constraint.get("type")
        if constraint_type != "linear_lte":
            raise ValueError(
                f"Unsupported on-demand prediction relational constraint for {model_name}: "
                f"{constraint_type!r}"
            )
        terms = constraint.get("terms")
        if not isinstance(terms, Mapping) or not terms:
            raise ValueError(
                f"On-demand prediction relational constraint for {model_name} requires terms"
            )
        unknown_features = sorted(set(terms) - set(features))
        if unknown_features:
            raise ValueError(
                f"On-demand prediction relational constraint for {model_name} references "
                f"unknown features: {unknown_features!r}"
            )
        try:
            maximum = float(constraint["max"])
            value = sum(float(coefficient) * features[name] for name, coefficient in terms.items())
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"On-demand prediction relational constraint for {model_name} is malformed"
            ) from exc
        if not math.isfinite(maximum) or not math.isfinite(value):
            raise ValueError(
                f"On-demand prediction relational constraint for {model_name} must be finite"
            )
        if value > maximum and not math.isclose(value, maximum, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(
                f"On-demand prediction relational constraint violated for {model_name}: "
                f"value={value}, max={maximum}"
            )


class TrainedOperatorCosts(OperatorCostSource):
    """Price operators from measured rows, materialized tables and fitted models."""

    def __init__(self, record_kernel_count, *, replica_config=None, model_config=None,
                 block_size=None, predictor_config=None):
        self._step5_ranges = {}
        self._step5_ffn_operators = ()
        self._step5_ffn_price = None
        self._record_kernel_count = record_kernel_count
        self._replica_config = replica_config
        self._model_config = model_config
        self._block_size = block_size
        self._predictor_config = predictor_config
        self._tables = {method: {} for method in MeasurementType}
        self._family_models = {method: {} for method in MeasurementType}
        self._runtime_cache = defaultdict(lambda: defaultdict(dict))
        self.use_measurement_type(MeasurementType.CUDA_EVENT)

    def set_family(self, measurement_type: MeasurementType, models: Mapping, predictions: dict) -> None:
        self._family_models[measurement_type] = models
        self._tables[measurement_type] = predictions
        if measurement_type == self._active_measurement_type:
            self.use_measurement_type(measurement_type)

    def has_measurements(self, measurement_type: MeasurementType) -> bool:
        try:
            return bool(self._tables[measurement_type])
        except KeyError as exc:
            raise ValueError(f"Unsupported measurement_type={measurement_type!r}") from exc

    def use_measurement_type(self, measurement_type: MeasurementType) -> None:
        self._family_name = measurement_family_name(measurement_type)
        self._active_measurement_type = measurement_type
        self._predictions = self._tables[measurement_type]
        self._models = self._family_models[measurement_type]

    def has_operator(self, operator_name: str) -> bool:
        return operator_name in self._predictions

    def reads_lane_loads(self, operator_name: str) -> bool:
        if operator_name not in ("moe_shuffling", "moe_grouped_gemm"):
            return False
        record = self._predictions.get(operator_name)
        return isinstance(record, dict) and bool(record.get("_on_demand_prediction"))

    @contextmanager
    def step5_layer_prices(self, operator_names, price):
        previous = self._step5_ffn_operators, self._step5_ffn_price
        self._step5_ffn_operators, self._step5_ffn_price = operator_names, price
        try:
            yield
        finally:
            self._step5_ffn_operators, self._step5_ffn_price = previous

    def time_ms(self, operator_name: str, work: int | AttentionWork | KVCacheSaveWork | RoutedExpertWork) -> float:
        if isinstance(work, AttentionWork):
            columns = self._predictions[operator_name]["_feature_names"]
            return self._time_for_features(operator_name, {c: getattr(work, c) for c in columns})
        if isinstance(work, KVCacheSaveWork):
            record = self._predictions[operator_name]
            tokens = work.tokens_written
            if isinstance(record, dict) and record.get("_on_demand_prediction", False):
                requests = work.request_count
                context = self._round_cache_write_context(work.mean_decode_context)
                return self._time_for_features(operator_name, {
                    "total_tokens": tokens, "kv_cache_size": context, "batch_size": requests,
                })
            work = tokens
        elif isinstance(work, RoutedExpertWork):
            return self._routed_expert_time(operator_name, work)
        elif operator_name == "attn_kv_cache_extract":
            return self._time_for_features(operator_name, {"num_blocks": math.ceil(work / self._block_size)})
        return self._token_time(operator_name, work)

    def _round_cache_write_context(self, context: int) -> int:
        granularity = self._predictor_config.kv_cache_prediction_granularity
        return ((context + granularity - 1) // granularity) * granularity

    def _token_time(self, operator_name, work):
        if operator_name in self._step5_ffn_operators:
            return self._step5_ffn_price(operator_name, {"num_tokens": work})
        return self._get_prediction_for_features(
            operator_name, {"num_tokens": work}, feature_names=("num_tokens",)
        )

    def _routed_expert_time(self, name, work):
        record = self._predictions[name]
        shuffling = name == "moe_shuffling"
        if shuffling and isinstance(record, dict) and record.get("_permutation_fused", False):
            return 0.0
        if isinstance(record, dict) and record.get("_on_demand_prediction"):
            lane = work.lane
            if lane is None:
                if shuffling:
                    resolve_ep_lane_workload(lane, required=True)
                raise ValueError("moe_grouped_gemm is in load-imbalance (on-demand) mode and "
                                 "requires an EPLaneWorkload descriptor")
            if shuffling:
                if not lane.routed_token_count:
                    return 0.0
                features = {MOE_SHUFFLING_WORK_COUNT: sum(lane.global_token_counts),
                            **self._build_moe_load_imbalance_features(lane, work)}
            else:
                if not lane.routed_token_count:
                    schema = moe_grouped_gemm_schema(record["_feature_names"])
                    if not (schema and schema.per_unit_time_fit and any(lane.global_token_counts)):
                        return 0.0
                features = self._grouped_gemm_features(record, lane, work)
            return self._time_for_features(name, features)
        tokens = work.active_step_tokens()
        if tokens is None:
            return 0.0
        return self._token_time(name, tokens)

    def _build_moe_load_imbalance_features(
        self,
        lane_workload: EPLaneWorkload,
        work: RoutedExpertWork,
    ) -> Dict[str, float]:
        lane_workload = resolve_ep_lane_workload(lane_workload, required=True)
        assert lane_workload is not None

        expert_token_counts = [int(v) for v in lane_workload.local_token_counts]

        if lane_workload.router_topk <= 0:
            raise ValueError(f"Invalid router_topk={lane_workload.router_topk}")

        source_num_tokens = work.step_tokens

        load_input = MoELoadImbalanceInput(
            num_tokens=source_num_tokens,
            num_experts_per_device=lane_workload.local_expert_width,
            hidden_dim=int(self._model_config.embedding_dim),
            expert_hidden_dim=int(self._model_config.mlp_hidden_dim),
            router_topk=int(lane_workload.router_topk),
            expert_token_counts=expert_token_counts,
            load_distribution="runtime",
        )
        features = load_input.to_features_dict()
        features.pop("load_distribution", None)
        features.pop("seed", None)
        missing_features = [
            name
            for name in MOE_LOAD_IMBALANCE_FEATURES
            if name not in features
        ]
        if missing_features:
            raise ValueError(
                "MoE load-imbalance feature construction is missing canonical "
                f"features: {missing_features}"
            )
        unexpected_features = sorted(
            set(features) - set(MOE_LOAD_IMBALANCE_FEATURES)
        )
        if unexpected_features:
            raise ValueError(
                "MoE load-imbalance feature construction produced unexpected "
                f"features: {unexpected_features}"
            )
        return {
            name: features[name]
            for name in MOE_LOAD_IMBALANCE_FEATURES
        }

    def _grouped_gemm_features(self, model_info, lane_workload, work):
        if lane_workload.routing_source is not None:
            raise ValueError("Position expert features require the actual selected native context")
        schema = moe_grouped_gemm_schema(model_info["_feature_names"])
        if schema is None:
            return self._build_moe_load_imbalance_features(lane_workload, work)
        block_size_m = block_size_m_for_tokens(
            model_info["_model"]._frontier_block_size_m_ranges,
            work.step_tokens,
        )
        if schema.per_unit_time_fit:
            work = grouped_gemm_lane_work_of_ep_lane(lane_workload, block_size_m)
            return {name: getattr(work, name) for name in schema.features}
        return {
            "total_routed_tokens": lane_workload.routed_token_count,
            "num_tokens_post_padded": num_tokens_post_padded(
                lane_workload.global_token_counts, block_size_m
            ),
        }

    def cpu_overhead_time(self, metric_name, batch, stage_id, required, input_file,
                          batch_features, stage_column, idle_column) -> float | None:
        """Return a CPU term's price, or None for an unavailable optional term."""
        metric_predictions = self._predictions.get(metric_name)
        if metric_predictions is None:
            if required:
                raise ValueError(
                    f"CPU-overhead term {metric_name!r} has no trained model for "
                    f"model_name={self._model_config.get_name()!r}, "
                    f"tensor_parallel_degree={self._replica_config.attn_tensor_parallel_size} "
                    f"in {input_file}."
                )
            return None

        if isinstance(metric_predictions, dict) and metric_predictions.get(
            "_on_demand_prediction"
        ):
            feature_names = metric_predictions["_feature_names"]
            features = batch_features(batch)
            # A table from a PP>1 probe keys rows by the stage that runs the interval.
            if stage_column in feature_names:
                features[stage_column] = stage_id
            # A table with engine-idle buckets keys rows by the largest bucket
            # edge at or below the engine's idle time before the step.
            if idle_column in feature_names:
                edges = metric_predictions["_engine_idle_edges_ms"]
                features[idle_column] = edges[
                    bisect_right(edges, batch.engine_idle_time * 1e3) - 1
                ]
            feature_key = tuple(float(features[name]) for name in feature_names)
            exact_lookup = metric_predictions.get("_exact_lookup") or {}
            if feature_key in exact_lookup:
                return float(exact_lookup[feature_key])
            try:
                return self._time_for_features(metric_name, features)
            except Exception:
                if required:
                    raise
                return None

        batch_size_key = (int(getattr(batch, "size", 0)),)
        if batch_size_key in metric_predictions:
            return float(metric_predictions[batch_size_key])

        if required:
            raise ValueError(
                f"CPU-overhead term {metric_name!r} has no prediction for batch size {batch_size_key[0]}."
            )
        return None

    def mla_operator_time(self, op_name, features, columns) -> float:
        model_info = self._predictions.get(op_name)
        if not isinstance(model_info, dict) or not model_info.get(
            "_on_demand_prediction"
        ):
            raise ValueError(
                "MLA predictor requires imported-row on-demand metadata for "
                f"{op_name}"
            )
        feature_names = list(model_info.get("_feature_names", ()))
        expected_feature_names = list(columns)
        if feature_names != expected_feature_names:
            raise ValueError(
                "MLA predictor feature schema mismatch for "
                f"{op_name}: expected {expected_feature_names}, got "
                f"{feature_names}"
            )
        exact_key = tuple(float(features[name]) for name in feature_names)
        exact_lookup = model_info.get("_exact_lookup") or {}
        if exact_key in exact_lookup:
            time = float(exact_lookup[exact_key])
            self._record_kernel_count(op_name, model_info.get("_model"), exact_key, feature_names)
            return time

        model = model_info.get("_model")
        if model is None or getattr(model, "_frontier_model_hash", None) is None:
            raise ValueError(
                f"No exact MLA profiling row for {op_name}: "
                f"features={dict(zip(feature_names, exact_key))}. "
                "No trained MLA prediction model is available for exact-miss "
                "prediction."
            )
        return self._time_for_features(op_name, features)

    def kernel_count(self, model_name, count_model, feature_key, feature_names) -> float:
        count = count_model._frontier_exact_lookup.get(feature_key)
        if count is None:
            predicted = self._cached_answers(f"{model_name}_kernel_count")
            if feature_key not in predicted:
                features = pd.DataFrame([feature_key], columns=list(feature_names))
                predicted[feature_key] = float(predict_regressor(count_model, features)[0])
            count = predicted[feature_key]
        return float(count)

    def dsa_batch_times(self, batch, layer_id):
        return self._predictions["dsa_attention"].batch_operator_times(
            batch, layer_id, self._model_config, self._replica_config, self._record_kernel_count,
        )

    def dsa_operator_times(self, features, variant, *, dummy_capture_width=None):
        return self._predictions["dsa_attention"].operator_times(
            features, variant, record_kernel_count=self._record_kernel_count, dummy_capture_width=dummy_capture_width,
        )

    def dsv4_attention_times(self, features, *, variant, graph_runtime_mode, plans_tile_schedule, scopes):
        return self._predictions["dsv4_attention"].scope_times(
            features, variant=variant, graph_runtime_mode=graph_runtime_mode,
            plans_tile_schedule=plans_tile_schedule, scopes=scopes,
        )

    def dsv4_multi_stream_threshold(self):
        return self._predictions["dsv4_attention"].multi_stream_gemm_token_threshold

    def dsv4_operator(self, name, rows, tp):
        return self._predictions["dsv4_operators"].operator(name, rows, tp)

    def dsv4_gate(self, name, local_rows):
        return self._predictions["dsv4_operators"].gate(name, local_rows)

    def dsv4_grouped_gemm(self, lane):
        return self._predictions["dsv4_operators"].grouped_gemm(lane)

    def dsv4_engine_step(self, name, coordinate):
        return self._predictions["dsv4_operators"].engine_step(name, coordinate)

    def dsv4_block_table_writes(self, writes):
        return self._predictions["dsv4_operators"].block_table_writes(writes)

    def step5_attention_layers(self, names):
        missing = [name for name in names if name not in self._predictions]
        if missing:
            raise ValueError(f"Step measured attention model coverage is unavailable: {missing}")
        duration, _ = [self._predictions[name]["_model"] for name in names]
        return tuple(int(layer) for layer in duration._frontier_step5_domains["global_layer_id"])

    def step5_attention_range(self, name, query_category, columns, category_columns):
        model = self._predictions[name]["_model"]
        coverage = model._frontier_step5_coverage
        entry = self._step5_ranges.get(id(model))
        if entry is None or entry[1] is not coverage:
            positions = [columns.index(name) for name in category_columns]
            ranges = {}
            for key in coverage:
                category = tuple(key[index] for index in positions)
                low, high = ranges.get(category, (key, key))
                ranges[category] = (tuple(map(min, low, key)), tuple(map(max, high, key)))
            entry = self._step5_ranges[id(model)] = (model, coverage, ranges)
        return entry[2].get(query_category)

    def step5_attention_identity(self, names, measurement_identity):
        duration = self._predictions[names[0]]["_model"]
        count = self._predictions[names[1]]["_model"]
        if duration._frontier_measurement_identity != count._frontier_measurement_identity:
            raise ValueError("Step duration and kernel-count measurement identities differ")
        return measurement_identity(duration)

    def step5_attention_cost(self, names, targets, priced, key, measurement, identity, cost_type):
        duration_model = self._predictions[names[0]]["_model"]
        count_model = self._predictions[names[1]]["_model"]
        if (duration_model._frontier_target_col, count_model._frontier_target_col) != targets:
            raise ValueError("Step measurement target policy conflicts with fitted model")
        duration = self._time_for_features(names[0], priced)
        count = self._time_for_features(names[1], priced)
        return cost_type(duration, count, measurement, duration_model._frontier_model_hash,
                         count_model._frontier_model_hash, identity.get("evidence_kind"),
                         key in duration_model._frontier_exact_lookup and key in count_model._frontier_exact_lookup)

    def step5_grouped_gemm_features(self, model, lane_workload, native_context, layer_id):
        moe_grouped_gemm_schema(model._frontier_feature_names, native_context=native_context)
        contract = self._model_config.get_model_architecture_profile().resolve_layer_contract(
            self._model_config, layer_id=layer_id,
            operator_name="moe_grouped_gemm", moe_tp_size=self._replica_config.moe_tensor_parallel_size,
            expert_parallel_size=self._replica_config.moe_expert_parallel_size)
        return moe_operator_curve_features(physical_rows=lane_workload.routing_source.gathered_physical_rows,
            expert_token_counts=lane_workload.local_token_counts, hidden_dim=self._model_config.embedding_dim,
            expert_hidden_dim=contract.effective_ffn_width, router_topk=self._replica_config.router_topk)

    def _cached_answers(self, model_name: str) -> dict:
        return self._runtime_cache[self._family_name][model_name]

    def step5_ffn_times(self, model_name, model, count_model, names, bounds, exact,
                        prediction_features, empty_kind):
        alias = f"{model_name}:{model._frontier_model_hash}"
        if empty_kind is not None:
            alias += f":{empty_kind}"
        predictions = self._predictions
        self._predictions = dict(predictions)
        self._predictions[alias] = {
            "_on_demand_prediction": True, "_model": model, "_feature_names": names,
            "_feature_bounds": bounds, "_exact_lookup": exact,
        }
        try:
            value = self._time_for_features(alias, prediction_features)
            count = None
            if count_model is not None:
                count_alias = f"{alias}_kernel_count"
                self._predictions[count_alias] = {
                    "_on_demand_prediction": True, "_model": count_model,
                    "_feature_names": names, "_feature_bounds": bounds,
                    "_exact_lookup": count_model._frontier_exact_lookup,
                }
                count = self._time_for_features(count_alias, prediction_features)
                if not math.isfinite(count) or count <= 0:
                    raise ValueError(f"Step {model_name} has invalid measured kernel-count coverage")
        finally:
            self._predictions = predictions
        return value, count

    def _get_prediction_for_features(
        self,
        model_name: str,
        features: Mapping[str, Any],
        *,
        feature_names: Optional[Tuple[str, ...]] = None,
    ) -> float:
        """Resolve an exact row, runtime result, or trained model prediction.

        Finite prediction tables are materialized for the common runtime domain,
        while the trained model remains the authoritative fallback for a legal
        combination that was not materialized.  The runtime cache stores only
        validated model results; measured rows remain read-only.
        """
        model_info = self._predictions.get(model_name)
        if model_info is None:
            raise ValueError(f"Model {model_name} not found in predictions")

        if isinstance(model_info, Mapping) and model_info.get(
            "_on_demand_prediction"
        ) is True:
            if not isinstance(features, Mapping):
                raise ValueError(
                    f"Prediction features for {model_name} must be a mapping"
                )
            return self._time_for_features(model_name, features)

        if not isinstance(model_info, Mapping):
            raise ValueError(
                f"Prediction table for {model_name} must be a mapping"
            )
        if not isinstance(features, Mapping):
            raise ValueError(
                f"Prediction features for {model_name} must be a mapping"
            )

        model = self._models.get(model_name)
        if model is None:
            model = model_info.get("_model")

        if feature_names is None:
            model_feature_names = getattr(model, "_frontier_feature_names", None)
            if model_feature_names is None:
                model_feature_names = getattr(model, "feature_names_in_", None)
            if model_feature_names is None:
                raise ValueError(
                    f"Finite prediction model {model_name} has no feature schema"
                )
            normalized_feature_names = _as_prediction_feature_names(
                model_name, model_feature_names
            )
        else:
            normalized_feature_names = _as_prediction_feature_names(
                model_name, feature_names
            )

        missing = [name for name in normalized_feature_names if name not in features]
        if missing:
            raise ValueError(
                f"Prediction missing required features for {model_name}: {missing}"
            )
        unexpected = sorted(set(features) - set(normalized_feature_names))
        if unexpected:
            raise ValueError(
                f"Prediction has unexpected features for {model_name}: {unexpected}"
            )

        normalized_features = {
            name: _coerce_finite_prediction_feature(model_name, name, features[name])
            for name in normalized_feature_names
        }
        feature_key = tuple(normalized_features[name] for name in normalized_feature_names)

        model_feature_names = getattr(model, "_frontier_feature_names", None)
        if model_feature_names is None:
            model_feature_names = getattr(model, "feature_names_in_", None)
        if model_feature_names is not None:
            normalized_model_feature_names = _as_prediction_feature_names(
                model_name, model_feature_names
            )
            if normalized_model_feature_names != normalized_feature_names:
                raise ValueError(
                    f"Prediction feature schema mismatch for {model_name}: "
                    f"record={normalized_feature_names!r}, "
                    f"model={normalized_model_feature_names!r}"
                )
        model_feature_count = getattr(model, "n_features_in_", None)
        if model_feature_count is not None and int(model_feature_count) != len(
            normalized_feature_names
        ):
            raise ValueError(
                f"Prediction feature schema mismatch for {model_name}: "
                f"record has {len(normalized_feature_names)} features, "
                f"model has {model_feature_count}"
            )

        self._record_kernel_count(model_name, model, feature_key, normalized_feature_names)
        # A persisted measured row is authoritative when the producer attached
        # exact metadata to the estimator.  Finite prediction tables remain
        # compatible with older artifacts that do not carry this optional map.
        exact_lookup = getattr(model, "_frontier_exact_lookup", None)
        if exact_lookup is not None and not isinstance(exact_lookup, Mapping):
            raise ValueError(
                f"Prediction exact lookup metadata for {model_name} must be a mapping"
            )

        missing_value = object()
        exact_value = (
            exact_lookup.get(feature_key, missing_value)
            if exact_lookup is not None
            else missing_value
        )
        if exact_value is missing_value:
            exact_value = model_info.get(feature_key, missing_value)
        if exact_value is not missing_value:
            if isinstance(exact_value, (bool, np.bool_)):
                raise ValueError(
                    f"Prediction exact lookup value for {model_name} must be numeric"
                )
            try:
                normalized_exact_value = float(exact_value)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Prediction exact lookup value for {model_name} is not numeric: "
                    f"{exact_value!r}"
                ) from exc
            if not math.isfinite(normalized_exact_value) or normalized_exact_value < 0.0:
                raise ValueError(
                    f"Prediction exact lookup value for {model_name} must be finite "
                    "and non-negative"
                )
            return normalized_exact_value

        runtime_cache = self._cached_answers(model_name)
        if feature_key in runtime_cache:
            cached_value = runtime_cache[feature_key]
            if isinstance(cached_value, (bool, np.bool_)):
                raise ValueError(
                    f"Prediction runtime cache value for {model_name} must be numeric"
                )
            try:
                normalized_cached_value = float(cached_value)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Prediction runtime cache value for {model_name} is not numeric: "
                    f"{cached_value!r}"
                ) from exc
            if not math.isfinite(normalized_cached_value) or normalized_cached_value < 0.0:
                raise ValueError(
                    f"Prediction runtime cache value for {model_name} must be finite "
                    "and non-negative"
                )
            return normalized_cached_value

        if model is None:
            raise ValueError(
                f"Prediction key {feature_key} for {model_name} is not materialized and "
                "no trained model is available for fallback"
            )

        feature_vector = pd.DataFrame(
            [[normalized_features[name] for name in normalized_feature_names]],
            columns=normalized_feature_names,
        )
        try:
            raw_prediction = predict_regressor(model, feature_vector)
        except Exception as exc:
            raise ValueError(f"Prediction failed for {model_name}: {exc}") from exc
        try:
            prediction_values = list(raw_prediction)
        except TypeError as exc:
            raise ValueError(
                f"Prediction output for {model_name} must contain exactly one value"
            ) from exc
        if len(prediction_values) != 1:
            raise ValueError(
                f"Prediction model {model_name} returned {len(prediction_values)} values; "
                "expected exactly one"
            )
        try:
            prediction = float(prediction_values[0])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Prediction output for {model_name} is not numeric: "
                f"{prediction_values[0]!r}"
            ) from exc
        if not math.isfinite(prediction) or prediction < 0.0:
            raise ValueError(
                f"Prediction output for {model_name} must be finite and non-negative; "
                f"got {prediction!r}"
            )

        runtime_cache[feature_key] = prediction
        return prediction

    def _time_for_features(
        self, model_name: str, features: Mapping[str, float]
    ) -> float:
        """Resolve a measured row or cache the estimator's answer for this query."""
        if model_name in self._step5_ffn_operators:
            return self._step5_ffn_price(model_name, features)
        family_name = self._family_name
        model_info = self._predictions.get(model_name)
        if model_info is None:
            raise ValueError(f"Model {model_name} not found in predictions")

        if not isinstance(model_info, Mapping) or model_info.get(
            "_on_demand_prediction"
        ) is not True:
            raise ValueError(
                f"Model {model_name} is not configured for on-demand prediction"
            )

        model = model_info.get("_model")
        feature_names = _as_prediction_feature_names(
            model_name,
            model_info.get("_feature_names", ()),
        )
        if model is None:
            raise ValueError(f"Model {model_name} has no trained model available")

        model_feature_names = getattr(model, "_frontier_feature_names", None)
        if model_feature_names is None:
            model_feature_names = getattr(model, "feature_names_in_", None)
        if model_feature_names is not None:
            normalized_model_feature_names = _as_prediction_feature_names(
                model_name,
                model_feature_names,
            )
            if normalized_model_feature_names != feature_names:
                raise ValueError(
                    f"On-demand prediction feature schema mismatch for {model_name}: "
                    f"record={feature_names!r}, model={normalized_model_feature_names!r}"
                )
        model_feature_count = getattr(model, "n_features_in_", None)
        if model_feature_count is not None and int(model_feature_count) != len(feature_names):
            raise ValueError(
                f"On-demand prediction feature schema mismatch for {model_name}: "
                f"record has {len(feature_names)} features, model has {model_feature_count}"
            )

        if not isinstance(features, Mapping):
            raise ValueError(
                f"On-demand prediction features for {model_name} must be a mapping"
            )
        missing = [name for name in feature_names if name not in features]
        if missing:
            raise ValueError(
                f"On-demand prediction missing required features for {model_name}: {missing}. "
                f"Provided keys: {sorted(list(features.keys()))}"
            )
        unexpected = sorted(set(features) - set(feature_names))
        if unexpected:
            raise ValueError(
                f"On-demand prediction has unexpected features for {model_name}: {unexpected}"
            )

        normalized_features = {
            name: _coerce_finite_prediction_feature(model_name, name, features[name])
            for name in feature_names
        }

        domain = model_info.get("_feature_domain")
        if domain is None:
            domain = getattr(model, "_frontier_feature_domain", None)
        if domain is not None and not isinstance(domain, Mapping):
            raise ValueError(
                f"On-demand prediction feature domain for {model_name} must be a mapping"
            )

        raw_bounds = model_info.get("_feature_bounds")
        if raw_bounds is None and isinstance(domain, Mapping):
            raw_bounds = domain.get("bounds", domain.get("physical_bounds"))
        if raw_bounds is not None:
            if not isinstance(raw_bounds, Mapping):
                raise ValueError(
                    f"On-demand prediction feature bounds for {model_name} must be a mapping"
                )
            bounds_by_feature = dict(raw_bounds)
        else:
            bounds_by_feature = {}
        for feature_name, default_bounds in _PREDICTION_FEATURE_DEFAULT_BOUNDS.items():
            if feature_name in feature_names and feature_name not in bounds_by_feature:
                bounds_by_feature[feature_name] = default_bounds
        for feature_name, raw_bound in bounds_by_feature.items():
            if feature_name not in normalized_features:
                raise ValueError(
                    f"On-demand prediction bounds for {model_name} reference unknown feature "
                    f"{feature_name!r}"
                )
            minimum, maximum = _parse_prediction_bounds(
                model_name,
                feature_name,
                raw_bound,
            )
            value = normalized_features[feature_name]
            if minimum is not None and value < minimum - _PREDICTION_BOUND_ROUNDING_ULPS * math.ulp(minimum):
                raise ValueError(
                    f"On-demand prediction feature {feature_name!r} for {model_name} is below "
                    f"declared minimum {minimum}: {value}"
                )
            if maximum is not None and value > maximum + _PREDICTION_BOUND_ROUNDING_ULPS * math.ulp(maximum):
                raise ValueError(
                    f"On-demand prediction feature {feature_name!r} for {model_name} is above "
                    f"declared maximum {maximum}: {value}"
                )

        raw_constraints = model_info.get("_feature_constraints")
        if raw_constraints is None and isinstance(domain, Mapping):
            raw_constraints = domain.get("constraints")
        _validate_prediction_constraints(model_name, normalized_features, raw_constraints)

        declared_identity = model_info.get("_identity")
        if declared_identity is None:
            declared_identity = model_info.get("_model_identity")
        if declared_identity is not None:
            if not isinstance(declared_identity, Mapping):
                raise ValueError(f"On-demand prediction identity for {model_name} is invalid")
            runtime_identity = getattr(self, "_prediction_identity", None)
            if runtime_identity is None:
                runtime_identity = {}
                model_hash = getattr(model, "_frontier_model_hash", None)
                if model_hash is not None:
                    runtime_identity["model_hash"] = model_hash
                replica_config = self._replica_config
                model_config = self._model_config
                get_name = getattr(model_config, "get_name", None)
                if callable(get_name):
                    runtime_identity["model_name"] = get_name()
                elif replica_config is not None:
                    runtime_identity["model_name"] = getattr(
                        replica_config, "model_name", None
                    )
                if replica_config is not None:
                    for identity_name in (
                        "device",
                        "network_device",
                        "attn_tensor_parallel_size",
                        "moe_tensor_parallel_size",
                        "moe_expert_parallel_size",
                        "expert_parallel_size",
                    ):
                        value = getattr(replica_config, identity_name, None)
                        if value is not None:
                            runtime_identity[identity_name] = value
                runtime_identity["measurement_family"] = family_name
            if not isinstance(runtime_identity, Mapping):
                raise ValueError(
                    f"On-demand prediction runtime identity for {model_name} is invalid"
                )
            identity_mismatches = {
                key: (declared_value, runtime_identity.get(key))
                for key, declared_value in declared_identity.items()
                if key not in runtime_identity or runtime_identity.get(key) != declared_value
            }
            if identity_mismatches:
                raise ValueError(
                    f"On-demand prediction identity mismatch for {model_name}: "
                    f"{identity_mismatches!r}"
                )

        feature_key = tuple(normalized_features[name] for name in feature_names)
        self._record_kernel_count(model_name, model, feature_key, feature_names)
        exact_lookup = model_info.get("_exact_lookup", {})
        if exact_lookup is None:
            exact_lookup = {}
        if not isinstance(exact_lookup, Mapping):
            raise ValueError(
                f"On-demand prediction exact lookup metadata for {model_name} is invalid"
            )
        missing_exact_value = object()
        exact_value = exact_lookup.get(feature_key, missing_exact_value)
        if exact_value is not missing_exact_value:
            if isinstance(exact_value, (bool, np.bool_)):
                raise ValueError(
                    f"On-demand prediction exact lookup value for {model_name} must be numeric"
                )
            try:
                normalized_exact_value = float(exact_value)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"On-demand prediction exact lookup value for {model_name} is not numeric: "
                    f"{exact_value!r}"
                ) from exc
            if normalized_exact_value < 0.0 or not math.isfinite(normalized_exact_value):
                raise ValueError(
                    f"On-demand prediction exact lookup value for {model_name} must be finite "
                    "and non-negative"
                )
            return normalized_exact_value

        runtime_cache = self._cached_answers(model_name)
        if feature_key in runtime_cache:
            cached_value = runtime_cache[feature_key]
            if isinstance(cached_value, (bool, np.bool_)):
                raise ValueError(
                    f"On-demand prediction runtime cache value for {model_name} must be numeric"
                )
            try:
                cached_prediction = float(cached_value)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"On-demand prediction runtime cache value for {model_name} is not numeric: "
                    f"{cached_value!r}"
                ) from exc
            if not math.isfinite(cached_prediction) or cached_prediction < 0.0:
                raise ValueError(
                    f"On-demand prediction runtime cache value for {model_name} must be finite "
                    "and non-negative"
                )
            return cached_prediction

        feature_vector = pd.DataFrame(
            [[normalized_features[name] for name in feature_names]],
            columns=feature_names,
        )

        try:
            raw_prediction = predict_regressor(model, feature_vector)
            if len(raw_prediction) != 1:
                raise ValueError(
                    f"model returned {len(raw_prediction)} values; expected exactly one"
                )
            prediction = float(raw_prediction[0])
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"On-demand prediction failed for {model_name}: {exc}") from exc

        if not math.isfinite(prediction) or prediction < 0.0:
            raise ValueError(
                f"On-demand prediction output for {model_name} must be finite and non-negative; "
                f"got {prediction!r}"
            )

        runtime_cache[feature_key] = prediction

        return prediction
