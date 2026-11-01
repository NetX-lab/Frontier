"""Select source-local Step MoE prices without changing measurement families."""

import math
from numbers import Real

from frontier.types import ClusterType, MeasurementType


def step5_moe_role_bound(native_context, coverage, measurement_type):
    """Keep native position event prices distinct across configured cluster roles."""
    from frontier.moe_load_imbalance import moe_prediction_coverage
    from frontier.operators.families import is_step5_position_context
    return (moe_prediction_coverage(coverage).uses_count_domain
        or is_step5_position_context(native_context) and measurement_type is MeasurementType.CUDA_EVENT)


def step5_moe_duration_statistic(cluster_type, measurement_type, spec, live_rows):
    """Idle PREFILL event scopes price their paired device activity, including copies."""
    return ("device_activity_median" if str(cluster_type) == str(ClusterType.PREFILL)
        and measurement_type is MeasurementType.CUDA_EVENT and spec.ep_agnostic
        and live_rows == 0 else "median")


def step5_moe_pricing_rows(frame, facts, cluster_type, measurement_type):
    """Materialize one declared fit target while retaining the raw event statistics."""
    spec = facts["spec"]
    statistics = frame.live_routing_token_count.map(lambda live:
        step5_moe_duration_statistic(cluster_type, measurement_type, spec, live))
    if statistics.eq("median").all():
        return frame, facts, {}
    selected = frame.copy()
    target = f"time_stats.{spec.profiling_name()}.source_pricing_median"
    for statistic in statistics.unique():
        column = f"time_stats.{spec.profiling_name()}.{statistic}"
        rows = statistics.eq(statistic)
        values = selected.loc[rows, column] if column in selected else ()
        if len(values) != int(rows.sum()) or not all(isinstance(value, Real)
                and not isinstance(value, bool) and math.isfinite(value) and value > 0
                for value in values):
            raise ValueError(f"Step source pricing requires positive finite paired coverage: {column}")
        selected.loc[rows, target] = values
    features = tuple(dict.fromkeys((*facts["feature_columns"], "live_routing_token_count")))
    identity = dict(duration_statistic="source_pricing_median",
        source_duration_statistics={"idle": "device_activity_median", "live": "median"},
        feature_columns=list(features))
    return selected, {**facts, "feature_columns": features}, identity
