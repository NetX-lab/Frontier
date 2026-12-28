"""Pure timing and request-selection helpers for collective completion handlers."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import FunctionType
from typing import Any, Iterable

from frontier.entities.stage_execution_time import StageExecutionTime


_STAGE_ATTENTION_TIMINGS_ATTR = "_stage_attention_layer_timings_by_stage"


@dataclass(frozen=True)
class PrefillFinalTiming:
    pipeline_time: float
    cpu_overhead: float
    forward_launch_stall_time: float
    explicit_model_time: float
    total_time: float
    completion_time: float
    actual_execution_time: float


@dataclass(frozen=True)
class DecodeFinalTiming:
    pipeline_time: float
    cpu_overhead: float
    forward_launch_stall_time: float
    draft_proposer_time: float
    mtp_terminal_overshoot_time: float
    total_time: float


def attention_delay_seconds(execution_time: Any) -> float:
    """Convert a single-layer attention duration from milliseconds to seconds."""

    return execution_time.get_single_layer_attention_scope_time() * 1e-3


def validate_decode_layer_advance(requests: Iterable[Any], total_layers: int) -> None:
    """Reject requests whose layer counter cannot advance by one layer."""

    for request in requests:
        if request.completed_layer_count >= total_layers:
            raise ValueError(
                "Decode post_moe layer counter cannot advance: "
                f"request_id={request.id}, "
                f"completed_layer_count={request.completed_layer_count}, "
                f"total_layers={total_layers}, "
                "current_decode_token_index="
                f"{request.current_decode_token_index}, "
                "spec_last_committed_tokens="
                f"{getattr(request, '_spec_last_committed_tokens', None)}; "
                "possible missing prior decode-step reset"
            )


def advance_decode_layer(requests: Iterable[Any], total_layers: int) -> None:
    """Credit one completed layer to each request, validating the whole set first.

    Every layer-completion path owes each decoding request exactly one credit
    per executed layer; the caller selects which requests are decoding.
    Validation runs over the full selection before any counter moves, so a
    request that cannot advance leaves its peers untouched.
    """

    requests = list(requests)
    validate_decode_layer_advance(requests, total_layers)
    for request in requests:
        request.mb_on_step_layer_count_increment(num_layers_completed=1)


def prepare_prefill_final_timing(
    execution_time: Any,
    component_times_ms: Iterable[float],
    sync_time: float,
    original_start_time: float,
    launch_start_time: float,
) -> PrefillFinalTiming:
    """Prepare PREFILL final-stage timing values without scheduler mutation.

    The layer events simulated the stage's device work up to ``sync_time``.
    From the forward's launch start, with the pipeline send, it is the device
    span that hides the forward's launch.
    """

    elapsed_stage_wall_time = sync_time - original_start_time
    if elapsed_stage_wall_time < 0:
        raise ValueError(
            "Prefill sync completion time is earlier than the recorded stage start "
            f"time: sync_time={sync_time}, original_start_time={original_start_time}, "
            f"elapsed_stage_wall_time={elapsed_stage_wall_time}"
        )

    final_residual_time = (
        execution_time.final_residual_time + execution_time.final_residual_kernel_gap_time
    ) * 1e-3
    explicit_model_time = math.fsum(component_times_ms) * 1e-3 + final_residual_time
    pipeline_time = execution_time.pipeline_time * 1e-3
    cpu_overhead = execution_time.total_time - execution_time.model_time
    if cpu_overhead < 0:
        raise ValueError(
            "Prefill stage CPU overhead cannot be negative: "
            f"total_time={execution_time.total_time}, "
            f"model_time={execution_time.model_time}, "
            f"stage_cpu_overhead={cpu_overhead}"
        )
    # The forward's preparation ran before its first layer.
    cpu_overhead = max(cpu_overhead - execution_time.forward_preparation_time * 1e-3, 0.0)
    forward_launch_stall_time = execution_time.forward_launch_stall_time(
        sync_time - launch_start_time + final_residual_time + pipeline_time
    )
    total_time = final_residual_time + pipeline_time + cpu_overhead + forward_launch_stall_time
    return PrefillFinalTiming(
        pipeline_time=pipeline_time,
        cpu_overhead=cpu_overhead,
        forward_launch_stall_time=forward_launch_stall_time,
        explicit_model_time=explicit_model_time,
        total_time=total_time,
        completion_time=sync_time + total_time,
        actual_execution_time=sync_time + total_time - original_start_time,
    )


def prepare_decode_final_timing(
    execution_time: Any, launched_device_span: float
) -> DecodeFinalTiming:
    """Prepare DECODE final-stage timing values without scheduler mutation.

    ``launched_device_span`` is the device work the layer events simulated
    since the forward's launch start; with the pipeline send it is the device
    span that hides the forward's launch.
    """

    pipeline_time = execution_time.pipeline_time * 1e-3
    final_residual_time = (
        execution_time.final_residual_time + execution_time.final_residual_kernel_gap_time
    ) * 1e-3
    # The forward's preparation ran before its first layer.
    cpu_overhead = max(
        execution_time.total_time
        - execution_time.model_time
        - execution_time.forward_preparation_time * 1e-3,
        0.0,
    )
    forward_launch_stall_time = execution_time.forward_launch_stall_time(
        launched_device_span + final_residual_time + pipeline_time
    )
    draft_proposer_time = execution_time.decode_draft_proposer_time * 1e-3
    mtp_terminal_overshoot_time = (
        float(getattr(execution_time, "mtp_terminal_overshoot_time", 0.0)) * 1e-3
    )
    return DecodeFinalTiming(
        pipeline_time=pipeline_time,
        cpu_overhead=cpu_overhead,
        forward_launch_stall_time=forward_launch_stall_time,
        draft_proposer_time=draft_proposer_time,
        mtp_terminal_overshoot_time=mtp_terminal_overshoot_time,
        total_time=(
            final_residual_time + pipeline_time + cpu_overhead + forward_launch_stall_time + draft_proposer_time
        ),
    )


_RETENTION_CHECKED_METHODS = (
    "predict_stage_execution_time",
    "predict_stage_attention_layer_execution_time",
    "assemble_stage_attention_execution_time",
    "terminal_stage_attention_execution_time",
)
_RETENTION_DISALLOWED_INSTANCE_ATTRS = (
    *_RETENTION_CHECKED_METHODS,
    "supports_retained_stage_attention",
)
_RETENTION_DISALLOWED_SUBCLASS_ATTRS = (
    *_RETENTION_DISALLOWED_INSTANCE_ATTRS,
    "__getattribute__",
    "__getattr__",
)


def _can_retain_stage_attention(predictor: Any, batch: Any) -> bool:
    """Return whether ``predictor`` holds an unmodified canonical stage-attention contract.

    Batches carrying ``spec_decode_metadata`` bypass retention so stage-owned
    MTP replay allocates the exact baseline sequence of synthetic ``Batch`` IDs
    and ``[OP-TRACE][SPEC_DECODE]`` records. Predictors participate only when
    their class MRO and active bound methods match the exact import-time
    ``(owner_cls, method_name) -> (function, code, defaults, closure)`` snapshot
    recorded on ``BaseExecutionTimePredictor``, keeping ``unittest.mock.Mock``
    instances, ``functools.wraps`` wrappers, cross-class canonical method swaps,
    instance- or class-level monkey-patches, and custom subclasses on the
    original ``predict_stage_execution_time`` path.
    """

    if getattr(batch, "spec_decode_metadata", None) is not None:
        return False
    if isinstance(predictor, type):
        return False
    mro = type(predictor).__mro__
    snapshots = None
    for cls in mro:
        if "_CANONICAL_RETENTION_CLASS_SNAPSHOTS" in cls.__dict__:
            snapshots = cls.__dict__["_CANONICAL_RETENTION_CLASS_SNAPSHOTS"]
            break
    if not isinstance(snapshots, Mapping):
        return False
    owner_index = -1
    owner_cls = None
    for idx, cls in enumerate(mro):
        if cls in snapshots:
            owner_index = idx
            owner_cls = cls
            break
    if owner_cls is None:
        return False
    for above_cls in mro[:owner_index]:
        above_dict = above_cls.__dict__
        if any(attr in above_dict for attr in _RETENTION_DISALLOWED_SUBCLASS_ATTRS):
            return False
    snap = snapshots[owner_cls]
    if owner_cls.__mro__ != snap["mro_tail"]:
        return False
    for checked_cls in snap["owner_chain"]:
        checked_snap = snapshots.get(checked_cls)
        if checked_snap is None:
            return False
        checked_dict = checked_cls.__dict__
        for attr, expected_present, expected_raw in checked_snap["own_dict"]:
            if (attr in checked_dict) != expected_present:
                return False
            if expected_present and checked_dict[attr] is not expected_raw:
                return False
    try:
        predictor_dict = object.__getattribute__(predictor, "__dict__")
    except AttributeError:
        predictor_dict = None
    if isinstance(predictor_dict, dict) and any(
        attr in predictor_dict for attr in _RETENTION_DISALLOWED_INSTANCE_ATTRS
    ):
        return False
    if getattr(predictor, "supports_retained_stage_attention", False) is not True:
        return False
    for (
        name,
        expected_fn,
        expected_code,
        expected_defaults,
        expected_kwdefaults,
        expected_closure,
    ) in snap["resolved_methods"]:
        if (
            not isinstance(expected_fn, FunctionType)
            or expected_fn.__code__ is not expected_code
            or expected_fn.__defaults__ != expected_defaults
            or expected_fn.__kwdefaults__ != expected_kwdefaults
            or expected_fn.__closure__ != expected_closure
        ):
            return False
        bound = getattr(predictor, name, None)
        if (
            getattr(bound, "__self__", None) is not predictor
            or getattr(bound, "__func__", None) is not expected_fn
        ):
            return False
    return True


def _invoke_stage_execution_time_fallback(
    predictor: Any,
    batch: Any,
    stage_id: int,
    cluster_type: Any,
    *,
    num_layers: int,
    layer_id: int,
    cluster_type_as_keyword: bool,
) -> Any:
    if cluster_type_as_keyword:
        return predictor.predict_stage_execution_time(
            batch,
            stage_id,
            cluster_type=cluster_type,
            num_layers=num_layers,
            layer_id=layer_id,
            include_ffn=False,
        )
    return predictor.predict_stage_execution_time(
        batch,
        stage_id,
        cluster_type,
        num_layers=num_layers,
        layer_id=layer_id,
        include_ffn=False,
    )


def clear_stage_attention_timings(batch: Any, stage_id: int) -> None:
    """Drop any retained per-layer attention timings for ``stage_id`` on ``batch``."""

    by_stage = getattr(batch, _STAGE_ATTENTION_TIMINGS_ATTR, None)
    if isinstance(by_stage, dict):
        by_stage.pop(stage_id, None)


def predict_and_record_stage_attention_layer(
    predictor: Any,
    batch: Any,
    stage_id: int,
    cluster_type: Any,
    *,
    layer_id: int,
    stage_layer_start: int,
    stage_num_layers: int,
    cluster_type_as_keyword: bool = False,
) -> Any:
    """Predict one layer's attention scope and retain it when supported."""

    if not _can_retain_stage_attention(predictor, batch):
        clear_stage_attention_timings(batch, stage_id)
        return _invoke_stage_execution_time_fallback(
            predictor,
            batch,
            stage_id,
            cluster_type,
            num_layers=1,
            layer_id=layer_id,
            cluster_type_as_keyword=cluster_type_as_keyword,
        )

    execution_time = predictor.predict_stage_attention_layer_execution_time(
        batch,
        stage_id,
        cluster_type,
        layer_id=layer_id,
        stage_layer_start=stage_layer_start,
        stage_num_layers=stage_num_layers,
    )

    by_stage = getattr(batch, _STAGE_ATTENTION_TIMINGS_ATTR, None)
    if not isinstance(by_stage, dict):
        by_stage = {}
        setattr(batch, _STAGE_ATTENTION_TIMINGS_ATTR, by_stage)
    if layer_id == stage_layer_start or not isinstance(by_stage.get(stage_id), dict):
        stage_map = {}
        by_stage[stage_id] = stage_map
    else:
        stage_map = by_stage[stage_id]
    stage_map[layer_id] = execution_time
    return execution_time


def pop_stage_attention_timings(
    batch: Any,
    stage_id: int,
    *,
    stage_layer_start: int,
    stage_num_layers: int,
) -> list[StageExecutionTime] | None:
    """Pop retained single-layer attention timings when the full stage was recorded."""

    by_stage = getattr(batch, _STAGE_ATTENTION_TIMINGS_ATTR, None)
    if not isinstance(by_stage, dict):
        return None
    stage_map = by_stage.pop(stage_id, None)
    if not by_stage:
        try:
            delattr(batch, _STAGE_ATTENTION_TIMINGS_ATTR)
        except AttributeError:
            pass
    if not isinstance(stage_map, dict) or len(stage_map) != stage_num_layers:
        return None
    ordered: list[StageExecutionTime] = []
    for offset in range(stage_num_layers):
        entry = stage_map.get(stage_layer_start + offset)
        if not isinstance(entry, StageExecutionTime) or entry.num_layers != 1:
            return None
        ordered.append(entry)
    return ordered


def resolve_terminal_stage_attention_timing(
    predictor: Any,
    batch: Any,
    stage_id: int,
    cluster_type: Any,
    *,
    stage_layer_start: int,
    stage_num_layers: int,
    retained_layers: list[StageExecutionTime] | None,
    cluster_type_as_keyword: bool = False,
) -> Any:
    """Resolve the terminal single-layer completion view without re-predicting layers."""

    if retained_layers is not None and _can_retain_stage_attention(predictor, batch):
        return predictor.terminal_stage_attention_execution_time(
            batch,
            stage_id,
            cluster_type,
            stage_layer_start=stage_layer_start,
            stage_num_layers=stage_num_layers,
            layer_stages=retained_layers,
        )
    return _invoke_stage_execution_time_fallback(
        predictor,
        batch,
        stage_id,
        cluster_type,
        num_layers=1,
        layer_id=stage_layer_start + stage_num_layers - 1,
        cluster_type_as_keyword=cluster_type_as_keyword,
    )


def resolve_full_stage_attention_timing(
    predictor: Any,
    batch: Any,
    stage_id: int,
    cluster_type: Any,
    *,
    stage_layer_start: int,
    stage_num_layers: int,
    retained_layers: list[StageExecutionTime] | None,
    cluster_type_as_keyword: bool = False,
) -> Any:
    """Assemble full-stage attention timing from retained layers or fall back cleanly."""

    if retained_layers is not None and _can_retain_stage_attention(predictor, batch):
        return predictor.assemble_stage_attention_execution_time(
            batch,
            stage_id,
            cluster_type,
            stage_layer_start=stage_layer_start,
            stage_num_layers=stage_num_layers,
            layer_stages=retained_layers,
        )
    return _invoke_stage_execution_time_fallback(
        predictor,
        batch,
        stage_id,
        cluster_type,
        num_layers=stage_num_layers,
        layer_id=stage_layer_start,
        cluster_type_as_keyword=cluster_type_as_keyword,
    )
