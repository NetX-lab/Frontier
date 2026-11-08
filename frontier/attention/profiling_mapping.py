from __future__ import annotations

from dataclasses import dataclass
from functools import cache

from frontier.attention.families import (
    LATENT_MLA_ATTENTION_FAMILY,
    STEP5_ATTENTION_FAMILY,
    get_attention_family,
    iter_execution_enabled_families,
)
from frontier.attention.gdn.features import GDN_FEATURE_COLUMNS
from frontier.attention.ops import (
    AttentionFamilySpec,
    AttentionMemoryLayout,
    AttentionOperatorRole,
)
from frontier.types import MeasurementType


_TIME_STAT_SUFFIXES = ("min", "max", "mean", "median", "std", "count")

STEP5_NUMERIC_COLUMNS = {
    "global_layer_id": 0, "num_tensor_parallel_workers": 1,
    "n_q_head": 1, "n_kv_head": 1, "head_size": 1,
    "local_q_heads": 1, "local_kv_heads": 1, "kv_replication": 1,
    "local_provider_groups": 0, "provider_replication": 0,
    "local_index_q_heads": 0, "local_index_k_heads": 0, "index_k_replication": 0,
    "proxy_dim": 0, "region_block_size": 1, "topk_regions": 1,
    "sliding_window": 1, "rope_theta": 0, "rotary_dim": 1, "block_size": 1,
    "batch_size": 1, "batch_num_tokens": 1,
    "batch_num_prefill_tokens": 0, "batch_num_decode_tokens": 0,
    "valid_tokens": 1, "padded_tokens": 0, "max_model_len": 1,
    "block_table_columns": 0, "score_regions": 0, "has_attention_metadata": 0,
}
STEP5_FEATURE_COLUMNS = (
    *STEP5_NUMERIC_COLUMNS,
    "attention_variant_code", "phase_code", "graph_mode_code", "native_workload_code",
    "min_query_len", "max_query_len", "query_len_cv",
    "min_context_len", "max_context_len", "mean_context_len", "max_sequence_len",
)


@dataclass(frozen=True)
class AttentionProfilingFeatureSchema:
    """Feature-column schema for one attention family and measurement source.

    CUDA-event and kernel-only profiling currently share the same required
    columns; measurement_type records the validated timing source.
    """

    family_id: str
    memory_layout: AttentionMemoryLayout
    measurement_type: MeasurementType
    required_columns: tuple[str, ...]
    predictor_feature_columns: tuple[str, ...] | None = None


def _normalize_measurement_type(
    measurement_type: str | MeasurementType,
) -> MeasurementType:
    if isinstance(measurement_type, MeasurementType):
        return measurement_type
    return MeasurementType.from_string(measurement_type)


def get_imported_mla_predictor_feature_columns() -> tuple[str, ...]:
    excluded = set(
        LATENT_MLA_ATTENTION_FAMILY.imported_predictor_excluded_feature_columns
    )
    return tuple(
        column
        for column in LATENT_MLA_ATTENTION_FAMILY.required_profiling_feature_columns
        if column not in excluded
    )


def get_attention_profiling_feature_schema(
    family: AttentionFamilySpec,
    *,
    measurement_type: str | MeasurementType = MeasurementType.CUDA_EVENT,
) -> AttentionProfilingFeatureSchema:
    family.require_enabled_for_execution()
    normalized_measurement_type = _normalize_measurement_type(measurement_type)
    required_columns = family.required_profiling_feature_columns
    predictor_feature_columns = (
        STEP5_FEATURE_COLUMNS if family.family_id == STEP5_ATTENTION_FAMILY.family_id
        else get_imported_mla_predictor_feature_columns()
        if family.memory_layout is AttentionMemoryLayout.LATENT_MLA
        else get_enabled_predictor_required_feature_columns(family)
        if family.memory_layout is AttentionMemoryLayout.DSA
        else None
    )
    return AttentionProfilingFeatureSchema(
        family_id=family.family_id,
        memory_layout=family.memory_layout,
        measurement_type=normalized_measurement_type,
        required_columns=required_columns,
        predictor_feature_columns=predictor_feature_columns,
    )


def get_profiling_metric_names(
    family: AttentionFamilySpec,
) -> tuple[str, ...]:
    return tuple(operator.name for operator in family.profiling_ops())


def get_profiling_metric_name_by_role(
    family: AttentionFamilySpec,
    role: AttentionOperatorRole,
) -> str:
    family.require_enabled_for_execution()
    matches = tuple(
        operator.name for operator in family.profiling_ops() if operator.role is role
    )
    if len(matches) != 1:
        raise ValueError(
            "Expected exactly one profiling operator for role "
            f"{role.value!r} in attention family {family.family_id!r}; "
            f"found {len(matches)}: {list(matches)}"
        )
    return matches[0]


def get_profiling_time_stat_columns(
    family: AttentionFamilySpec,
) -> tuple[str, ...]:
    family.require_enabled_for_execution()
    return tuple(
        f"time_stats.{operator_name}.{suffix}"
        for operator_name in get_profiling_metric_names(family)
        for suffix in _TIME_STAT_SUFFIXES
    )


def get_required_profiling_feature_columns(
    family: AttentionFamilySpec,
    *,
    measurement_type: str | MeasurementType = MeasurementType.CUDA_EVENT,
) -> tuple[str, ...]:
    return get_attention_profiling_feature_schema(
        family,
        measurement_type=measurement_type,
    ).required_columns


def get_required_profiling_columns(
    family: AttentionFamilySpec,
    *,
    measurement_type: str | MeasurementType = MeasurementType.CUDA_EVENT,
) -> tuple[str, ...]:
    return (
        *get_required_profiling_feature_columns(
            family,
            measurement_type=measurement_type,
        ),
        *get_profiling_time_stat_columns(family),
    )


def validate_attention_profiling_dataframe(
    df,
    family: AttentionFamilySpec,
    *,
    measurement_type: str | MeasurementType | None = None,
    identity_columns: tuple[str, ...] = (),
) -> None:
    family.require_enabled_for_execution()
    required_columns = get_required_profiling_columns(
        family,
        measurement_type=(
            measurement_type
            if measurement_type is not None
            else MeasurementType.CUDA_EVENT
        ),
    )
    missing_columns = [column for column in required_columns if column not in df.columns]
    if missing_columns:
        raise ValueError(
            "Attention profiling dataframe is missing required attention "
            f"profiling columns for {family.family_id!r}: {missing_columns}"
        )
    if "measurement_type" not in df.columns:
        raise ValueError("Attention profiling dataframe is missing measurement_type")

    observed_measurement_types = {
        MeasurementType.from_string(value).value for value in df["measurement_type"]
    }
    if measurement_type is not None:
        expected = (
            measurement_type
            if isinstance(measurement_type, MeasurementType)
            else MeasurementType.from_string(measurement_type)
        )
        if observed_measurement_types != {expected.value}:
            raise ValueError(
                "Attention profiling dataframe measurement_type mismatch: "
                f"expected {expected.value}, got {sorted(observed_measurement_types)}"
            )

    for column in identity_columns:
        values = df[column]
        if values.isna().any() or values.astype(str).str.strip().eq("").any():
            raise ValueError(f"Attention profiling selected identity has missing {column}")
        if values.nunique(dropna=False) != 1:
            raise ValueError(
                f"Attention profiling selected identity mixes incompatible {column} values"
            )


def get_e2e_metric_names(
    family: AttentionFamilySpec,
) -> tuple[str, ...]:
    return tuple(operator.name for operator in family.e2e_trace_ops())


def get_enabled_predictor_metric_names(
    family: AttentionFamilySpec,
) -> tuple[str, ...]:
    family.require_enabled_for_execution()
    return tuple(operator.name for operator in family.predictor_ops())


def _resolve_enabled_predictor_metric_name_by_role(
    family: AttentionFamilySpec,
    role: AttentionOperatorRole,
) -> str:
    family.require_enabled_for_execution()
    matches = tuple(
        operator.name for operator in family.predictor_ops() if operator.role is role
    )
    if len(matches) != 1:
        raise ValueError(
            "Expected exactly one predictor operator for role "
            f"{role.value!r} in attention family {family.family_id!r}; "
            f"found {len(matches)}: {list(matches)}"
        )
    return matches[0]


@cache
def _get_registered_enabled_predictor_metric_name_by_role(
    family_id: str,
    role: AttentionOperatorRole,
) -> str:
    return _resolve_enabled_predictor_metric_name_by_role(
        get_attention_family(family_id),
        role,
    )


def get_enabled_predictor_metric_name_by_role(
    family: AttentionFamilySpec,
    role: AttentionOperatorRole,
) -> str:
    try:
        registered_family = get_attention_family(family.family_id)
    except ValueError:
        registered_family = None
    if registered_family is not family:
        return _resolve_enabled_predictor_metric_name_by_role(family, role)
    return _get_registered_enabled_predictor_metric_name_by_role(
        family.family_id,
        role,
    )


def get_enabled_predictor_median_column_by_role(
    family: AttentionFamilySpec,
    role: AttentionOperatorRole,
) -> str:
    operator_name = get_enabled_predictor_metric_name_by_role(family, role)
    return f"time_stats.{operator_name}.median"


def get_enabled_predictor_median_columns(
    family: AttentionFamilySpec,
) -> tuple[str, ...]:
    return tuple(
        f"time_stats.{name}.median"
        for name in get_enabled_predictor_metric_names(family)
    )


def get_enabled_predictor_feature_columns(
    family: AttentionFamilySpec,
) -> dict[str, tuple[str, ...]]:
    family.require_enabled_for_execution()
    if family.family_id == STEP5_ATTENTION_FAMILY.family_id:
        feature_columns = {operator.name: STEP5_FEATURE_COLUMNS for operator in family.predictor_ops()}
    elif family.memory_layout is AttentionMemoryLayout.DENSE_KV:
        feature_columns_by_role = {
            AttentionOperatorRole.CACHE_WRITE: ("num_tokens",),
            AttentionOperatorRole.PREFILL_KERNEL: (
                "kv_cache_size",
                "prefill_chunk_size_squared",
            ),
            AttentionOperatorRole.DECODE_KERNEL: ("batch_size", "kv_cache_size"),
        }
        feature_columns = {
            operator.name: feature_columns_by_role[operator.role]
            for operator in family.predictor_ops()
            if operator.role in feature_columns_by_role
        }
    elif family.memory_layout is AttentionMemoryLayout.LATENT_MLA:
        imported_predictor_feature_columns = get_imported_mla_predictor_feature_columns()
        feature_columns = {
            operator.name: imported_predictor_feature_columns
            for operator in family.predictor_ops()
        }
    elif family.memory_layout is AttentionMemoryLayout.DSA:
        from frontier.attention.dsa_features import dsa_predictor_feature_columns

        feature_columns = dsa_predictor_feature_columns()
    elif family.memory_layout is AttentionMemoryLayout.FIXED_STATE:
        # GDN recurrent work is driven by the physical batch and query shape;
        # history length is deliberately absent because state size is fixed.
        feature_columns = {
            operator.name: GDN_FEATURE_COLUMNS
            for operator in family.predictor_ops()
        }
    else:
        raise ValueError(
            f"Unsupported attention predictor memory layout: "
            f"{family.memory_layout.value}"
        )
    predictor_names = get_enabled_predictor_metric_names(family)
    missing_features = sorted(set(predictor_names) - feature_columns.keys())
    if missing_features:
        raise ValueError(
            "Predictor feature columns are missing attention operators: "
            f"{missing_features}"
        )
    return {name: feature_columns[name] for name in predictor_names}


def get_enabled_shared_predictor_feature_columns(
    family: AttentionFamilySpec,
) -> dict[str, tuple[str, ...]]:
    family.require_enabled_for_execution()
    if family.family_id == STEP5_ATTENTION_FAMILY.family_id:
        feature_columns = {operator.name: STEP5_FEATURE_COLUMNS for operator in family.predictor_ops()}
    elif family.memory_layout is AttentionMemoryLayout.DENSE_KV:
        feature_columns_by_role = {
            AttentionOperatorRole.CACHE_WRITE: (
                "total_tokens",
                "kv_cache_size",
                "batch_size",
            ),
            AttentionOperatorRole.PREFILL_KERNEL: (
                "kv_cache_size",
                "prefill_chunk_size_squared",
            ),
            AttentionOperatorRole.DECODE_KERNEL: ("batch_size", "kv_cache_size"),
        }
        feature_columns = {
            operator.name: feature_columns_by_role[operator.role]
            for operator in family.predictor_ops()
            if operator.role in feature_columns_by_role
        }
    elif family.memory_layout is AttentionMemoryLayout.LATENT_MLA:
        imported_predictor_feature_columns = get_imported_mla_predictor_feature_columns()
        feature_columns = {
            operator.name: imported_predictor_feature_columns
            for operator in family.predictor_ops()
        }
    elif family.memory_layout is AttentionMemoryLayout.DSA:
        from frontier.attention.dsa_features import dsa_predictor_feature_columns

        feature_columns = dsa_predictor_feature_columns()
    elif family.memory_layout is AttentionMemoryLayout.FIXED_STATE:
        feature_columns = {
            operator.name: GDN_FEATURE_COLUMNS
            for operator in family.predictor_ops()
        }
    else:
        raise ValueError(
            f"Unsupported shared attention predictor memory layout: "
            f"{family.memory_layout.value}"
        )
    predictor_names = get_enabled_predictor_metric_names(family)
    missing_features = sorted(set(predictor_names) - feature_columns.keys())
    if missing_features:
        raise ValueError(
            "Shared predictor feature columns are missing attention operators: "
            f"{missing_features}"
        )
    return {name: feature_columns[name] for name in predictor_names}


def get_enabled_predictor_required_feature_columns(
    family: AttentionFamilySpec,
) -> tuple[str, ...]:
    feature_columns = get_enabled_predictor_feature_columns(family)
    required_columns: dict[str, None] = {}
    for columns in feature_columns.values():
        for column in columns:
            required_columns.setdefault(column, None)
    return tuple(required_columns)


def get_enabled_shared_predictor_required_feature_columns(
    family: AttentionFamilySpec,
) -> tuple[str, ...]:
    feature_columns = get_enabled_shared_predictor_feature_columns(family)
    required_columns: dict[str, None] = {}
    for columns in feature_columns.values():
        for column in columns:
            required_columns.setdefault(column, None)
    return tuple(required_columns)


def validate_attention_catalog_alignment(
    *,
    profiling_metric_values: set[str],
    e2e_metric_values: set[str],
) -> None:
    """Validate that existing metric enums cover all enabled family operators."""
    profiling_required: set[str] = set()
    e2e_required: set[str] = set()
    for family in iter_execution_enabled_families():
        profiling_required.update(get_profiling_metric_names(family))
        e2e_required.update(get_e2e_metric_names(family))

    missing_profiling = sorted(profiling_required - profiling_metric_values)
    if missing_profiling:
        raise ValueError(
            "Profiling metrics catalog is missing attention operators: "
            f"{missing_profiling}"
        )

    missing_e2e = sorted(e2e_required - e2e_metric_values)
    if missing_e2e:
        raise ValueError(
            "E2E metrics catalog is missing attention operators: "
            f"{missing_e2e}"
        )
