"""PREFILL collective completion orchestration helpers."""

from typing import Any, Optional

from frontier.entities import Batch, DummyForwardBatch
from frontier.logger import get_cluster_logger
from frontier.scheduler.replica_stage_scheduler.stage_execution_context import (
    FULL_STAGE_WORLD,
)
from frontier.scheduler.utils.collective_timing import (
    attention_delay_seconds,
    pop_stage_attention_timings,
    predict_and_record_stage_attention_layer,
    prepare_prefill_final_timing,
    resolve_full_stage_attention_timing,
    resolve_terminal_stage_attention_timing,
)
from frontier.scheduler.utils.dp_dummy_forward import advance_dummy_forward


def handle_prefill_sync_collective(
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
):
    """Handle completion of a canonical layer-local PREFILL EP wave.

    `owners_restored` carries the result of a full-stage restoration the caller
    already performed for a wider cohort. A shared monolithic forward restores
    once for all its lanes and then enters this helper per source, so restoring
    again here would hand out a second ticket for the same lane. `None` keeps
    the standalone behavior: this call owns the restoration.
    """

    # Event modules import scheduler registries, so load them after the
    # scheduler package has finished initialization.
    from frontier.events.batch_stage_end_event import BatchStageEndEvent
    from frontier.events.prefill_sync_event import PrefillSyncEvent

    logger = get_cluster_logger(__name__, scheduler._cluster_type.name)
    if sync_stage != "post_moe":
        raise ValueError(
            "PREFILL collective completion accepts only post_moe for the "
            "canonical per-layer EP protocol"
        )

    if direct_batch is not None:
        sync_wait_room = {
            "batches": {None: direct_batch},
            "arrival_times": {None: time},
        }
        participant_batches = sync_wait_room["batches"]
    else:
        replica_rooms = scheduler._sync_waiting_room.get(replica_id)
        stage_rooms = replica_rooms.get(stage_id) if replica_rooms is not None else None
        step_rooms = stage_rooms.get(batch_global_id) if stage_rooms is not None else None
        layer_rooms = step_rooms.get(layer_id) if step_rooms is not None else None
        if layer_rooms is None or sync_stage not in layer_rooms:
            raise RuntimeError(
                "PREFILL collective event has no matching waiting room: "
                f"replica={replica_id}, stage={stage_id}, batch_global_id={batch_global_id}, "
                f"layer={layer_id}, sync_stage={sync_stage}"
            )
        sync_wait_room = layer_rooms.pop(sync_stage)
        participant_batches = sync_wait_room["batches"]

    participant_keys = list(participant_batches.keys())
    logger.info(
        f"[PREFILL_SYNC][COLLECTIVE] ENTER: t={time:.6f}s, replica={replica_id}, stage={stage_id}, "
        f"layer={layer_id}, sync_stage={sync_stage}, batch_global_id={batch_global_id}, "
        f"participant_keys={participant_keys}, "
        f"participant_batches_type={type(participant_batches).__name__}"
    )

    events = []
    num_layers = scheduler._predictor._num_layers_per_pipeline_stage
    stage_layer_start, stage_layer_end = scheduler.get_pipeline_stage_layer_bounds(
        stage_id,
        num_layers,
    )
    next_layer_id = layer_id + 1
    if owners_restored is None:
        restored_full_stage_owners = scheduler._restore_forward_step_full_stage_owners(
            source_batches=participant_batches,
            replica_id=replica_id,
            stage_id=stage_id,
            layer_id=next_layer_id,
            cohort_id=batch_global_id,
            operation_kind=(
                "attention" if next_layer_id < stage_layer_end else "final"
            ),
        )
    else:
        restored_full_stage_owners = owners_restored

    if layer_id < stage_layer_end - 1:
        for replica_local_id, batch in participant_batches.items():
            if isinstance(batch, DummyForwardBatch):
                events.extend(advance_dummy_forward(
                    scheduler, time=time, replica_id=replica_id, stage_id=stage_id,
                    dummy_forward=batch, next_layer_id=next_layer_id,
                    stage_layer_end=stage_layer_end,
                    owners_restored=restored_full_stage_owners,
                ))
                continue
            # Each lane continues on its own inputs: its own context lengths and
            # its own token count give its own next-attention time. Borrowing one
            # lane's prediction for the others is what made a mixed cohort
            # advance on a batch it does not contain.
            next_layer_execution_time = predict_and_record_stage_attention_layer(
                scheduler._predictor,
                batch,
                stage_id,
                scheduler._cluster_type,
                layer_id=next_layer_id,
                stage_layer_start=stage_layer_start,
                stage_num_layers=num_layers,
                cluster_type_as_keyword=True,
            )
            attention_time_ms = next_layer_execution_time.get_single_layer_attention_scope_time()
            total_time_to_next_sync = attention_delay_seconds(next_layer_execution_time)
            component_ledger = getattr(
                batch,
                "_prefill_model_execution_components_ms_by_stage",
                None,
            )
            if (
                not isinstance(component_ledger, dict)
                or stage_id not in component_ledger
                or not isinstance(component_ledger[stage_id], list)
            ):
                raise ValueError(
                    "missing PREFILL model-execution component ledger: "
                    f"replica={replica_id}, replica_local_id={replica_local_id}, "
                    f"stage={stage_id}, layer={layer_id}, "
                    f"batch_global_id={batch_global_id}, batch_id={batch.id}"
                )
            component_ledger[stage_id].append(attention_time_ms)
            if not restored_full_stage_owners:
                scheduler.transition_stage_admission_for_layer(
                    batch,
                    stage_id=stage_id,
                    layer_id=next_layer_id,
                    operation_kind="attention",
                    scope=FULL_STAGE_WORLD,
                )
            events.append(
                PrefillSyncEvent(
                    time + total_time_to_next_sync,
                    replica_id,
                    stage_id,
                    batch,
                    getattr(
                        batch,
                        "_stage_owner_replica_local_id",
                        None,
                    ),
                    "pre_moe",
                    next_layer_id,
                    total_time_to_next_sync,
                    cluster_type=scheduler._cluster_type,
                )
            )
    else:
        for replica_local_id, batch in participant_batches.items():
            if isinstance(batch, DummyForwardBatch):
                events.extend(advance_dummy_forward(
                    scheduler, time=time, replica_id=replica_id, stage_id=stage_id,
                    dummy_forward=batch, next_layer_id=next_layer_id,
                    stage_layer_end=stage_layer_end,
                    owners_restored=restored_full_stage_owners,
                ))
                continue

            stage_identity = getattr(
                batch,
                "_stage_owner_replica_local_id",
                None,
            )
            stage_scheduler = scheduler.get_replica_stage_scheduler(
                replica_id, stage_identity, stage_id
            )
            is_last_stage = stage_scheduler.is_last_stage
            retained_layers = pop_stage_attention_timings(
                batch,
                stage_id,
                stage_layer_start=stage_layer_start,
                stage_num_layers=num_layers,
            )
            execution_time = resolve_terminal_stage_attention_timing(
                scheduler._predictor,
                batch,
                stage_id,
                scheduler._cluster_type,
                stage_layer_start=stage_layer_start,
                stage_num_layers=num_layers,
                retained_layers=retained_layers,
                cluster_type_as_keyword=True,
            )
            if not hasattr(batch, "_prefill_stage_start_time"):
                raise ValueError(
                    "missing PREFILL stage start time: "
                    f"replica={replica_id}, replica_local_id={replica_local_id}, "
                    f"stage={stage_id}, layer={layer_id}, "
                    f"batch_global_id={batch_global_id}, batch_id={batch.id}"
                )
            original_start_time = batch._prefill_stage_start_time
            component_ledger = getattr(
                batch,
                "_prefill_model_execution_components_ms_by_stage",
                None,
            )
            if (
                not isinstance(component_ledger, dict)
                or stage_id not in component_ledger
                or not isinstance(component_ledger[stage_id], list)
                or not component_ledger[stage_id]
            ):
                raise ValueError(
                    "missing PREFILL model-execution component ledger: "
                    f"replica={replica_id}, replica_local_id={replica_local_id}, "
                    f"stage={stage_id}, layer={layer_id}, "
                    f"batch_global_id={batch_global_id}, batch_id={batch.id}"
                )
            final_timing = prepare_prefill_final_timing(
                execution_time,
                component_ledger[stage_id],
                time,
                original_start_time,
                batch._forward_launch_start_time,
            )
            actual_model_execution_time = (
                final_timing.explicit_model_time + final_timing.pipeline_time
            )
            batch_stage, _ = stage_scheduler.predict_and_create_stage(
                batch, skip_get_execution_time=True
            )
            batch_stage.on_schedule(original_start_time)
            batch_stage.override_execution_time(final_timing.actual_execution_time)
            batch_stage.override_model_execution_time(actual_model_execution_time)

            corrected_execution_time = None
            if metrics_store.stage_execution_reporting_enabled:
                # The completion predictor above describes the last layer only.
                # Reporting needs the complete stage attention scope; EP lane work
                # remains owned by its separate wave records.
                metrics_execution_time = resolve_full_stage_attention_timing(
                    scheduler._predictor,
                    batch,
                    stage_id,
                    scheduler._cluster_type,
                    stage_layer_start=stage_layer_start,
                    stage_num_layers=num_layers,
                    retained_layers=retained_layers,
                    cluster_type_as_keyword=True,
                )
                corrected_execution_time = scheduler._create_prefill_corrected_execution_time_for_metrics(
                    batch,
                    stage_id,
                    metrics_execution_time,
                )
            metrics_store.on_replica_stage_schedule(
                original_start_time,
                replica_id,
                stage_id,
                batch_stage,
                corrected_execution_time,
                scheduler._cluster_type,
                stage_identity,
            )
            events.append(
                BatchStageEndEvent(
                    final_timing.completion_time,
                    replica_id,
                    stage_id,
                    is_last_stage,
                    batch,
                    batch_stage,
                    scheduler._cluster_type,
                    stage_identity,
                )
            )
            if scheduler._should_trigger_kv_transfer(batch):
                events.extend(
                    scheduler._create_kv_transfer_events(
                        final_timing.completion_time,
                        batch,
                        replica_id,
                        stage_identity,
                    )
                )

    return events
