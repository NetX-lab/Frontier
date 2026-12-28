"""DECODE collective completion orchestration."""

from __future__ import annotations

from typing import Any, Optional

from frontier.entities import Batch, DummyForwardBatch
from frontier.scheduler.replica_stage_scheduler.stage_execution_context import FULL_STAGE_WORLD
from frontier.scheduler.utils.collective_timing import (
    attention_delay_seconds,
    pop_stage_attention_timings,
    predict_and_record_stage_attention_layer,
    prepare_decode_final_timing,
    advance_decode_layer,
    resolve_full_stage_attention_timing,
)
from frontier.scheduler.utils.dp_dummy_forward import advance_dummy_forward
from frontier.scheduler.utils.request_selection import collect_active_requests


def handle_decode_sync_collective(
    scheduler: Any,
    time: float,
    replica_id: int,
    stage_id: int,
    batch_global_id: int,
    sync_stage: str,
    layer_id: int,
    metrics_store: Any,
    *,
    direct_batch: Optional[Batch] = None,
    owners_restored: Optional[bool] = None,
    layer_advance_done: bool = False,
):
    """Complete one DECODE layer and schedule the next stage transition.

    `owners_restored` and `layer_advance_done` name work a wider cohort already
    did. A shared monolithic forward advances its decode-phase requests once and
    restores full-stage owners once for all its lanes, then enters this helper
    per source; repeating either here would credit a layer twice and hand out a
    second ticket for the same lane.
    """

    from frontier.logger import get_cluster_logger
    from frontier.events.batch_stage_end_event import BatchStageEndEvent
    from frontier.events.decode_sync_event import DecodeSyncEvent

    logger = get_cluster_logger(__name__, scheduler._cluster_type.name)
    if sync_stage != "post_moe":
        raise ValueError(
            "DECODE collective completion accepts only post_moe; the canonical "
            "EP_WAVE enters this method at post_moe"
        )

    if direct_batch is not None:
        dp_batches = {None: direct_batch}
    else:
        replica_rooms = scheduler._sync_waiting_room.get(replica_id)
        stage_rooms = replica_rooms.get(stage_id) if replica_rooms is not None else None
        step_rooms = stage_rooms.get(batch_global_id) if stage_rooms is not None else None
        layer_rooms = step_rooms.get(layer_id) if step_rooms is not None else None
        if layer_rooms is None or sync_stage not in layer_rooms:
            raise RuntimeError(
                "DECODE collective event has no matching waiting room: "
                f"replica={replica_id}, stage={stage_id}, batch_global_id={batch_global_id}, "
                f"layer={layer_id}, sync_stage={sync_stage}"
            )
        dp_batches = layer_rooms.pop(sync_stage)["batches"]

    logger.info(
        "[DECODE_SYNC][COLLECTIVE] ENTER: t=%.6fs, replica=%s, stage=%s, "
        "layer=%s, sync_stage=%s, batch_global_id=%s, dp_keys=%s",
        time, replica_id, stage_id, layer_id, sync_stage, batch_global_id,
        list(dp_batches),
    )
    sample_batch = next(iter(dp_batches.values()))
    canonical_ep_wave = hasattr(sample_batch, "_decode_ep_wave_lane_times_ms")
    if direct_batch is None and not canonical_ep_wave:
        raise RuntimeError(
            "Legacy DECODE aggregate synchronization is removed; collective "
            "completion requires a canonical EP_WAVE or dense full-stage handoff"
        )
    stage_identity = getattr(sample_batch, "_stage_owner_replica_local_id", None)
    stage_scheduler = scheduler.get_replica_stage_scheduler(replica_id, stage_identity, stage_id)
    predictor = stage_scheduler._execution_time_predictor
    active_requests = collect_active_requests(dp_batches.values())
    if not layer_advance_done:
        advance_decode_layer(
            active_requests, scheduler._config.replica_config.model_config.num_layers
        )

    num_layers = predictor._num_layers_per_pipeline_stage
    bounds_getter = getattr(scheduler, "get_pipeline_stage_layer_bounds", None)
    if callable(bounds_getter):
        stage_layer_start, stage_layer_end = bounds_getter(stage_id, num_layers)
    else:
        # Lightweight scheduler fixtures call the Base static helper directly;
        # preserve the same half-open stage bound when that method is absent.
        if type(stage_id) is not int or stage_id < 0:
            raise ValueError("pipeline stage_id must be an exact non-negative int")
        if type(num_layers) is not int or num_layers <= 0:
            raise ValueError(
                "num_layers_per_pipeline_stage must be an exact positive int"
            )
        stage_layer_end = (stage_id + 1) * num_layers
        stage_layer_start = stage_layer_end - num_layers
    next_layer_id = layer_id + 1
    if owners_restored is None:
        restored_full_stage_owners = scheduler._restore_forward_step_full_stage_owners(
            source_batches=dp_batches,
            replica_id=replica_id,
            stage_id=stage_id,
            layer_id=next_layer_id,
            cohort_id=batch_global_id,
            operation_kind="attention" if next_layer_id < stage_layer_end else "final",
        )
    else:
        restored_full_stage_owners = owners_restored

    if next_layer_id < stage_layer_end:
        events = []
        last_attention_time = None
        for batch in dp_batches.values():
            if isinstance(batch, DummyForwardBatch):
                events.extend(advance_dummy_forward(
                    scheduler, time=time, replica_id=replica_id, stage_id=stage_id,
                    dummy_forward=batch, next_layer_id=next_layer_id,
                    stage_layer_end=stage_layer_end,
                    owners_restored=restored_full_stage_owners,
                ))
                continue
            # Each lane's next attention is predicted from its own batch: its own
            # context lengths and token count, not a peer's.
            next_execution = predict_and_record_stage_attention_layer(
                predictor,
                batch,
                stage_id,
                scheduler._cluster_type,
                layer_id=next_layer_id,
                stage_layer_start=stage_layer_start,
                stage_num_layers=num_layers,
            )
            attention_time = attention_delay_seconds(next_execution)
            last_attention_time = attention_time
            transition_identity = getattr(batch, "_stage_owner_replica_local_id", None)
            if not restored_full_stage_owners:
                scheduler.transition_stage_admission_for_layer(
                    batch, stage_id=stage_id, layer_id=next_layer_id,
                    operation_kind="attention", scope=FULL_STAGE_WORLD,
                )
            events.append(
                DecodeSyncEvent(
                    time + attention_time, replica_id, stage_id, batch,
                    transition_identity, "pre_moe", next_layer_id,
                    attention_time, cluster_type=scheduler._cluster_type,
                )
            )
        logger.info(
            "[DECODE_SYNC][COLLECTIVE] post_moe completed, incremented layer count "
            "for %s unique requests, scheduled next layer pre_moe sync at t=%.6fs",
            len(active_requests),
            time + last_attention_time if last_attention_time is not None else time,
        )
        return events

    events = []
    last_completion_time = time
    for batch in dp_batches.values():
        if isinstance(batch, DummyForwardBatch):
            events.extend(advance_dummy_forward(
                scheduler, time=time, replica_id=replica_id, stage_id=stage_id,
                dummy_forward=batch, next_layer_id=next_layer_id,
                stage_layer_end=stage_layer_end,
                owners_restored=restored_full_stage_owners,
            ))
            continue
        retained_layers = pop_stage_attention_timings(
            batch,
            stage_id,
            stage_layer_start=stage_layer_start,
            stage_num_layers=num_layers,
        )
        full_execution = resolve_full_stage_attention_timing(
            predictor,
            batch,
            stage_id,
            scheduler._cluster_type,
            stage_layer_start=stage_layer_start,
            stage_num_layers=num_layers,
            retained_layers=retained_layers,
        )
        original_start = getattr(batch, "_decode_stage_start_time", None)
        if original_start is None:
            raise RuntimeError(
                "DECODE collective completion requires _decode_stage_start_time: "
                f"batch={batch.id}, replica={replica_id}, stage={stage_id}, "
                f"layer={layer_id}"
            )
        final_timing = prepare_decode_final_timing(
            full_execution, time - batch._forward_launch_start_time
        )
        last_completion_time = time + final_timing.total_time
        scheduler._record_mtp_terminal_completion_delay(
            batch, final_timing.mtp_terminal_overshoot_time
        )
        transition_identity = getattr(batch, "_stage_owner_replica_local_id", None)
        stage_scheduler = scheduler.get_replica_stage_scheduler(
            replica_id, transition_identity, stage_id
        )
        batch_stage, _ = stage_scheduler.predict_and_create_stage(
            batch, skip_get_execution_time=True
        )
        batch_stage.on_schedule(original_start)
        actual_execution = time + final_timing.total_time - original_start
        batch_stage.override_execution_time(actual_execution)
        batch_stage.override_model_execution_time(full_execution.model_time)
        corrected = scheduler._create_prefill_corrected_execution_time_for_metrics(
            batch, stage_id, full_execution
        )
        metrics_store.on_replica_stage_schedule(
            original_start, replica_id, stage_id, batch_stage,
            corrected, scheduler._cluster_type, transition_identity,
        )
        events.append(
            BatchStageEndEvent(
                time + final_timing.total_time,
                replica_id, stage_id, stage_scheduler.is_last_stage,
                batch, batch_stage, scheduler._cluster_type, transition_identity,
            )
        )
    logger.info(
        "[DECODE_SYNC][COLLECTIVE] Last layer completed, scheduled batch stage end at t=%.6fs",
        last_completion_time,
    )
    return events
