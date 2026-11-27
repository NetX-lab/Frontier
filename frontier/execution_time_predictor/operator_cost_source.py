"""Sources of raw operator times, before predictor calibration and composition."""

from abc import ABC, abstractmethod
from collections import defaultdict
from contextlib import contextmanager
import math
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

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
    def time_ms(self, operator_name: str, work: int) -> float:
        """Return the raw operator time in milliseconds for the specified work."""


_MISSING = object()


_PREDICTION_FEATURE_DEFAULT_BOUNDS: Dict[str, Tuple[float | None, float | None]] = {
    "batch_composition_ratio": (0.0, 1.0),
    "is_decode": (0.0, 1.0),
    "is_prefill": (0.0, 1.0),
}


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

    def __init__(self, record_kernel_count, *, replica_config=None, model_config=None):
        self._step5_ffn_operators = ()
        self._step5_ffn_price = None
        self._record_kernel_count = record_kernel_count
        self._replica_config = replica_config
        self._model_config = model_config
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

    def time_ms(self, operator_name: str, work: int) -> float:
        if operator_name in self._step5_ffn_operators:
            return self._step5_ffn_price(operator_name, {"num_tokens": work})
        return self._get_prediction_for_features(
            operator_name, {"num_tokens": work}, feature_names=("num_tokens",)
        )

    def model_record(self, operator_name: str, default=_MISSING):
        """Return an operator's record from the active measurement family."""
        if default is _MISSING:
            return self._predictions[operator_name]
        return self._predictions.get(operator_name, default)

    def cached_answers(self, model_name: str) -> dict:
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
            value = self.time_for_features(alias, prediction_features)
            count = None
            if count_model is not None:
                count_alias = f"{alias}_kernel_count"
                self._predictions[count_alias] = {
                    "_on_demand_prediction": True, "_model": count_model,
                    "_feature_names": names, "_feature_bounds": bounds,
                    "_exact_lookup": count_model._frontier_exact_lookup,
                }
                count = self.time_for_features(count_alias, prediction_features)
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
            return self.time_for_features(model_name, features)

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

        runtime_cache = self.cached_answers(model_name)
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
            raw_prediction = model.predict(feature_vector)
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

    def time_for_features(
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
            if minimum is not None and value < minimum:
                raise ValueError(
                    f"On-demand prediction feature {feature_name!r} for {model_name} is below "
                    f"declared minimum {minimum}: {value}"
                )
            if maximum is not None and value > maximum:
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

        runtime_cache = self.cached_answers(model_name)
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
            raw_prediction = model.predict(feature_vector)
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
