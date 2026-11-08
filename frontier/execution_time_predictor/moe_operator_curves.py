"""Measured operator support in ordered expert counts, independent of RF features."""

from __future__ import annotations

import json
from copy import copy
import numpy as np

from frontier.moe_load_imbalance import moe_operator_curve_features, moe_prediction_coverage


class MoECountDomain:
    """Joint support of ordered local expert counts from admitted observations."""

    # SciPy HiGHS' documented default, shared by solve and residual validation.
    feasibility_tolerance = 1e-7

    def __init__(self, observations):
        points = tuple(dict.fromkeys(tuple(point) for point in observations))
        if (not points or not points[0] or any(len(point) != len(points[0])
                or any(type(value) is not int or value < 0 for value in point)
                for point in points)):
            raise ValueError("MoE count support requires complete ordered nonnegative integer observations")
        self.observations = points
        matrix = np.asarray(points, dtype=float)
        self._minimum = matrix.min(axis=0)
        self._span = matrix.max(axis=0) - self._minimum
        self._scale = np.maximum(self._span, 1.0)
        self._equalities = np.vstack((np.ones(len(points)),
            ((matrix - self._minimum) / self._scale).T))

    def contains(self, counts):
        """Check every coordinate and validate the solver's feasibility witness."""
        from scipy.optimize import linprog

        counts = tuple(counts)
        if (len(counts) != len(self.observations[0])
                or any(type(value) is not int or value < 0 for value in counts)):
            raise ValueError("MoE count query requires the complete ordered nonnegative integer vector")
        query = np.asarray(counts, dtype=float)
        constant = self._span == 0
        if np.any(query[constant] != self._minimum[constant]):
            return False
        if counts in self.observations:
            return True
        target = np.r_[1.0, (query - self._minimum) / self._scale]
        result = linprog(np.zeros(len(self.observations)), A_eq=self._equalities,
            b_eq=target, bounds=(0, None), method="highs", options={
                "primal_feasibility_tolerance": self.feasibility_tolerance,
                "dual_feasibility_tolerance": self.feasibility_tolerance,
            })
        if not result.success:
            return False
        weights = np.asarray(result.x)
        return bool(weights.shape == (len(self.observations),)
            and np.isfinite(weights).all()
            and np.min(weights) >= -self.feasibility_tolerance
            and np.max(np.abs(self._equalities @ weights - target))
                <= self.feasibility_tolerance)


def moe_curve_active_rows(frame, facts):
    """Keep measured active launches distinct from exact empty-launch queries."""
    column = "live_routing_token_count" if facts["spec"].ep_agnostic else "total_routed_tokens"
    return frame.loc[frame[column] > 0]


def moe_curve_empty_rows(frame, facts):
    """Separate the two measured empty launches without changing RF features."""
    if facts["spec"].ep_agnostic:
        return {}
    empty = frame.loc[frame.total_routed_tokens == 0]
    kinds = empty.routing_input.map(lambda raw: not any(
        sum(source["query_lens"]) for source in json.loads(raw)["source_frames"]))
    return {kind: empty.loc[kinds == kind] for kind in (False, True) if (kinds == kind).any()}


def validate_moe_curve_feature_counts(frame, facts):
    """One active count, plus exact counts within each distinct empty kind."""
    validate_moe_curve_counts(frame, facts)
    target = f"time_stats.{facts['spec'].profiling_name()}.kernel_count"
    parts = [moe_curve_active_rows(frame, facts), *moe_curve_empty_rows(frame, facts).values()]
    if facts["spec"].ep_agnostic:
        parts = [frame]
    for part in parts:
        if part.groupby(list(facts["feature_columns"]))[target].nunique().gt(1).any():
            raise ValueError("MoE curve exact launch key has conflicting measured kernel counts")


def validate_moe_curve_counts(frame, facts):
    """Active observations must measure one integral count in a native partition."""
    target = f"time_stats.{facts['spec'].profiling_name()}.kernel_count"
    counts = frame[target].to_numpy(dtype=float)
    if (not np.isfinite(counts).all() or np.any(counts <= 0)
            or np.any(counts != np.floor(counts))):
        raise ValueError("MoE operator curves require positive integral measured kernel counts")
    active = moe_curve_active_rows(frame, facts)
    if active[target].nunique() > 1:
        raise ValueError("MoE active operator curve has nonconstant measured kernel counts")


class MoEOperatorCurveSupport:
    """Admission for one selected measured model before exact, RF or cache lookup."""

    def __init__(self, model, frame, facts):
        self.model_hash = model._frontier_model_hash
        self.measurement_identity = model._frontier_measurement_identity
        self.gathered_width = facts["row_metadata"]["gathered_physical_rows"]
        self.source_local = facts["spec"].ep_agnostic
        self._membership = {}
        self._domain = None
        self._empty_exact = {}
        self._dimensions = {}
        if self.source_local:
            return
        for name in ("hidden_dim", "expert_hidden_dim", "router_topk", "num_experts_per_device"):
            if frame[name].nunique() != 1:
                raise ValueError(f"MoE operator curve mixes model dimension {name}")
            self._dimensions[name] = int(frame[name].iloc[0])
        counts = tuple(tuple(json.loads(value)) for value in frame.expert_token_counts)
        self._domain = MoECountDomain(counts)
        if len(counts[0]) != self._dimensions["num_experts_per_device"]:
            raise ValueError("MoE curve count support differs from its expert dimension")
        from frontier.execution_time_predictor.prediction_model_identity import _build_exact_feature_lookup
        names = list(model._frontier_feature_names)
        operator = facts["spec"].profiling_name()
        self._empty_exact = {kind: (
            _build_exact_feature_lookup(rows, names, f"time_stats.{operator}.median"),
            _build_exact_feature_lookup(rows, names, f"time_stats.{operator}.kernel_count"),
        ) for kind, rows in moe_curve_empty_rows(frame, facts).items()}

    def empty_query_model(self, model, all_dummy):
        """Overlay exact prices on the same estimators for the count-recording owner."""
        duration, counts = self._empty_exact[all_dummy]
        selected, count_model = copy(model), copy(model._frontier_kernel_count_model)
        selected._frontier_exact_lookup = duration
        count_model._frontier_exact_lookup = counts
        selected._frontier_kernel_count_model = count_model
        return selected

    def validate(self, model, features, *, gathered_width, ordered_counts=None, all_dummy=None):
        """Return valid physical bounds only after complete partition admission."""
        if (model._frontier_model_hash != self.model_hash
                or model._frontier_measurement_identity != self.measurement_identity
                or gathered_width != self.gathered_width):
            raise ValueError("MoE curve query differs from the selected model/physical partition")
        names = tuple(model._frontier_feature_names)
        key = tuple(float(features[name]) for name in names)
        if self.source_local:
            if key not in model._frontier_exact_lookup:
                raise ValueError("MoE source-local curve requires an exact physical/live measured key")
            return {name: (value, value) for name, value in zip(names, key)}
        if ordered_counts is None or type(all_dummy) is not bool:
            raise ValueError("MoE gathered curve requires ordered counts and actual empty-launch kind")
        counts = tuple(ordered_counts)
        dimensions = self._dimensions
        expected = moe_operator_curve_features(physical_rows=gathered_width,
            expert_token_counts=counts, hidden_dim=dimensions["hidden_dim"],
            expert_hidden_dim=dimensions["expert_hidden_dim"], router_topk=dimensions["router_topk"])
        if (len(counts) != dimensions["num_experts_per_device"] or set(features) != set(expected)
                or any(not np.isclose(features[name], value, rtol=1e-12, atol=1e-12)
                       for name, value in expected.items())):
            raise ValueError("MoE curve features differ from the actual ordered-count query")
        if not any(counts):
            if all_dummy not in self._empty_exact or key not in self._empty_exact[all_dummy][0]:
                raise ValueError("MoE empty curve requires its exact measured launch kind and feature key")
        elif all_dummy:
            raise ValueError("An all-dummy source cannot have active expert assignments")
        membership_key = (self.model_hash, gathered_width, counts)
        if membership_key not in self._membership:
            self._membership[membership_key] = self._domain.contains(counts)
        if not self._membership[membership_key]:
            raise ValueError("MoE expert query is outside the measured ordered-count domain")
        # Nonlinear statistics may leave their observed extrema inside the count hull.
        return {"num_tokens": (gathered_width, gathered_width), **{
            name: (value, value) for name, value in dimensions.items()}}


def attach_moe_curve_support(model, count_model, frame, facts):
    """Bind both estimators to the same admitted observations and count domain."""
    if not moe_prediction_coverage(facts["row_metadata"].get("moe_prediction_coverage")).uses_count_domain:
        return
    validate_moe_curve_counts(frame, facts)
    model._frontier_moe_curve_support = MoEOperatorCurveSupport(model, frame, facts)
    count_model._frontier_moe_curve_support = model._frontier_moe_curve_support
