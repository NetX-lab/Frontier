"""One pipeline stage's part of vLLM's attention-DP dummy forward, and the
first-layer pricing that waits for a forward's DP peers.

The dummy part walks the stage's layers through the same pre_moe rooms as a
real forward, so every MoE layer of the other lanes finds this lane's partner.
Its stage can appear in a trace, but it earns no request or layer credit.

A lane with DP peers enters the first pre_moe room at its stage start and is
priced there once the room is full. That room is the forward's DP rendezvous:
modern V1 exchanges locally padded counts, V2 exchanges raw counts, and the
legacy runner retains its dummy-only binding. All lanes price after agreement.
"""

from dataclasses import replace
from typing import Any

from frontier.scheduler.utils.forward_start_agreement import bind_forward_start
from frontier.entities import BatchStage, DummyForwardBatch
from frontier.scheduler.replica_stage_scheduler.stage_execution_context import (
    FULL_STAGE_WORLD,
)
from frontier.scheduler.utils.collective_timing import (
    attention_delay_seconds,
    clear_stage_attention_timings,
    pop_stage_attention_timings,
    predict_and_record_stage_attention_layer,
    resolve_terminal_stage_attention_timing,
)
from frontier.scheduler.utils.ep_wave_schedule import _source_mode
from frontier.types import ClusterType


def launch_forward_connector(cluster, replica_id, lane_id, stage_id, batch, entry, span):
    if stage_id == 0 and getattr(batch, "has_connector_output", False):
        cluster.get_replica_scheduler(replica_id, lane_id).on_connector_forward(batch, entry, span)


def runs_dp_rendezvous(scheduler: Any) -> bool:
    """Every MoE lane with DP peers waits in the first layer room."""
    return scheduler._replica_dp_size > 1


def _stage_attention_bounds(
    scheduler: Any, stage_id: int
) -> tuple[int, int] | None:
    num_layers = getattr(
        scheduler._predictor, "_num_layers_per_pipeline_stage", None
    )
    bounds_getter = getattr(scheduler, "get_pipeline_stage_layer_bounds", None)
    if type(num_layers) is int and num_layers > 0 and callable(bounds_getter):
        stage_layer_start, _ = bounds_getter(stage_id, num_layers)
        return stage_layer_start, num_layers
    return None


def _predict_layer(
    scheduler: Any, stage_id: int, dummy_forward: DummyForwardBatch, layer_id: int
) -> Any:
    bounds = _stage_attention_bounds(scheduler, stage_id)
    if bounds is None:
        return scheduler._predictor.predict_stage_execution_time(
            dummy_forward,
            stage_id,
            scheduler._cluster_type,
            num_layers=1,
            layer_id=layer_id,
            include_ffn=False,
        )
    stage_layer_start, num_layers = bounds
    return predict_and_record_stage_attention_layer(
        scheduler._predictor,
        dummy_forward,
        stage_id,
        scheduler._cluster_type,
        layer_id=layer_id,
        stage_layer_start=stage_layer_start,
        stage_num_layers=num_layers,
    )


def _enter_layer(
    scheduler: Any,
    time: float,
    replica_id: int,
    stage_id: int,
    dummy_forward: DummyForwardBatch,
    layer_id: int,
    execution_time: Any,
) -> list:
    """Run the layer's attention-free projections, then enter its pre_moe room."""

    from frontier.events.decode_sync_event import DecodeSyncEvent
    from frontier.events.prefill_sync_event import PrefillSyncEvent

    delay = attention_delay_seconds(execution_time)
    # A PREFILL cluster admits lanes to its rooms through the prefill entry.
    event_cls = (
        PrefillSyncEvent
        if scheduler._cluster_type == ClusterType.PREFILL
        else DecodeSyncEvent
    )
    return [
        event_cls(
            time + delay,
            replica_id,
            stage_id,
            dummy_forward,
            dummy_forward._stage_owner_replica_local_id,
            "pre_moe",
            layer_id,
            delay,
            cluster_type=scheduler._cluster_type,
        )
    ]


def defer_first_layer(
    scheduler: Any,
    time: float,
    replica_id: int,
    stage_id: int,
    batch: Any,
    replica_local_id: int | None,
    *,
    prefill: bool,
) -> list:
    """Enter the first pre_moe room at stage start; the room prices the layer.

    `prefill` selects the room's prefill entry. The first pre_moe room already
    collects exactly this forward's lanes, so the layer is priced there once
    its peers' descriptors are known (resolve_first_layer_inputs).
    """

    from frontier.events.decode_sync_event import DecodeSyncEvent
    from frontier.events.prefill_sync_event import PrefillSyncEvent

    num_layers = scheduler._predictor._num_layers_per_pipeline_stage
    first_layer_id, _ = scheduler.get_pipeline_stage_layer_bounds(stage_id, num_layers)
    clear_stage_attention_timings(batch, stage_id)
    batch._first_layer_pricing_deferred = True
    batch._forward_launch_start_time = time
    batch._forward_launch_time = 0.0
    event_cls = PrefillSyncEvent if prefill else DecodeSyncEvent
    return [event_cls(
        time, replica_id, stage_id, batch, replica_local_id,
        "pre_moe", first_layer_id, 0.0, cluster_type=scheduler._cluster_type,
    )]


def start_dummy_forward(
    scheduler: Any,
    time: float,
    replica_id: int,
    stage_id: int,
    dummy_forward: DummyForwardBatch,
) -> list:
    """Start the part on its stage's first layer."""

    num_layers = scheduler._predictor._num_layers_per_pipeline_stage
    first_layer_id, _ = scheduler.get_pipeline_stage_layer_bounds(stage_id, num_layers)
    dummy_forward.stage_start_time = time
    if runs_dp_rendezvous(scheduler):
        return defer_first_layer(
            scheduler, time, replica_id, stage_id, dummy_forward,
            dummy_forward._stage_owner_replica_local_id,
            prefill=scheduler._cluster_type == ClusterType.PREFILL,
        )
    execution_time = _predict_layer(scheduler, stage_id, dummy_forward, first_layer_id)
    dummy_forward._forward_launch_start_time = time
    dummy_forward._forward_launch_time = execution_time.forward_launch_time * 1e-3
    return _enter_layer(
        scheduler, time, replica_id, stage_id, dummy_forward, first_layer_id,
        execution_time,
    )


def _resolve_scheduler_vllm_spec(scheduler: Any):
    config = getattr(scheduler, "_config", None)
    replica_cfg = getattr(config, "replica_config", None)
    predictor = getattr(scheduler, "_predictor", None)
    return (
        getattr(scheduler, "_vllm_spec", None)
        or getattr(config, "_vllm_spec", None)
        or getattr(replica_cfg, "_vllm_spec", None)
        or getattr(predictor, "_vllm_spec", None)
    )


def _rendezvous_runner_name(scheduler: Any, batches: dict) -> str:
    for batch in batches.values():
        dispatch = getattr(batch, "forward_dispatch", None)
        if dispatch is not None:
            return dispatch.runner.name
    config = getattr(scheduler, "_config", None)
    replica_cfg = getattr(config, "replica_config", None)
    model_runner = getattr(replica_cfg, "model_runner", None)
    if model_runner is not None:
        return model_runner.name
    vllm_spec = _resolve_scheduler_vllm_spec(scheduler)
    if (
        vllm_spec is not None
        and replica_cfg is not None
        and hasattr(replica_cfg, "device_config")
        and hasattr(replica_cfg, "model_config")
    ):
        from frontier.config.vllm_versions import resolve_model_runner

        return resolve_model_runner(vllm_spec, replica_cfg).name
    return "V1"


def resolve_first_layer_inputs(
    scheduler: Any, replica_id: int, stage_id: int, layer_id: int, room: dict
) -> None:
    """Price the first layers deferred to this full room."""

    batches = room["batches"]
    if not any(getattr(batch, "_first_layer_pricing_deferred", False)
               for batch in batches.values()):
        return
    if any(getattr(b, "forward_dispatch", None) is not None for b in batches.values()):
        bind_forward_start(
            batches.values(),
            group_id=room["provisional_cohort_id"],
            vllm_spec=_resolve_scheduler_vllm_spec(scheduler),
        )
    else:
        _bind_dummy_descriptors(scheduler, batches)
    _price_dp_rendezvous(scheduler, replica_id, stage_id, layer_id, room)


def _price_dp_rendezvous(scheduler: Any, replica_id: int, stage_id: int, layer_id: int, room: dict) -> None:
    """Place every lane's first layer on the DP rendezvous timeline.

    A lane entered at its stage start, where its pre-DP device work
    (cache-block zeroing) begins; device work does not delay the host DP
    rendezvous. On V2, lanes meet at the latest entry and prepare inputs
    afterwards (``launch_start = max(entry) + prep``). On V1 (both ``< 0.13.0``
    and ``>= 0.13.0`` fallback), each lane prepares inputs before the DP
    all-reduce (``rendezvous = max(entry + prep)``, ``launch_start = rendezvous``).
    """

    entry_times = dict(room["arrival_times"])
    executions = {
        lane_id: _predict_layer(scheduler, stage_id, batch, layer_id)
        for lane_id, batch in room["batches"].items()
    }
    if _rendezvous_runner_name(scheduler, room["batches"]) == "V2":
        rendezvous_time = max(entry_times.values())
        launch_starts = {
            lane_id: rendezvous_time + executions[lane_id].forward_preparation_time * 1e-3
            for lane_id in room["batches"]
        }
    else:
        rendezvous_time = max(
            entry_times[lane_id] + executions[lane_id].forward_preparation_time * 1e-3
            for lane_id in room["batches"]
        )
        launch_starts = {lane_id: rendezvous_time for lane_id in room["batches"]}

    for lane_id, batch in room["batches"].items():
        execution_time = executions[lane_id]
        pre_dp_time_ms = execution_time.get_single_layer_pre_dp_time()
        attention_time_ms = execution_time.get_single_layer_attention_scope_time()
        launch_start_time = launch_starts[lane_id]
        device_start_time = max(
            launch_start_time, entry_times[lane_id] + pre_dp_time_ms * 1e-3
        )
        batch._forward_launch_start_time = launch_start_time
        batch._forward_launch_time = execution_time.forward_launch_time * 1e-3
        if not isinstance(batch, DummyForwardBatch):
            launch_forward_connector(
                scheduler,
                replica_id,
                lane_id,
                stage_id,
                batch,
                launch_start_time,
                batch._forward_launch_time,
            )
        if _source_mode(scheduler._sync_kind, batch) == "prefill":
            batch._prefill_model_execution_components_ms_by_stage[stage_id].extend(
                (pre_dp_time_ms, attention_time_ms)
            )
        room["arrival_times"][lane_id] = device_start_time + attention_time_ms * 1e-3
        batch._first_layer_pricing_deferred = False


def _bind_dummy_descriptors(scheduler: Any, batches: dict) -> None:
    """Give every dummy lane vLLM's DP-min graph mode and DP-max width."""
    modes = [batch.get_decode_cuda_graph_runtime_mode() for batch in batches.values()]
    graph_mode = "NONE" if "NONE" in modes else (
        "PIECEWISE" if "PIECEWISE" in modes else "FULL"
    )
    width = max(batch.get_effective_total_tokens_for_compute(scheduler._cluster_type)
                for batch in batches.values())
    for dummy in batches.values():
        if not isinstance(dummy, DummyForwardBatch):
            continue
        if graph_mode == "NONE":
            dummy.decode_cuda_graph_metadata = None
        else:
            dummy.decode_cuda_graph_metadata = replace(
                dummy.decode_cuda_graph_metadata,
                runtime_mode=graph_mode, padded_total_tokens=width,
                padded_decode_batch_size=width,
            )


def advance_dummy_forward(
    scheduler: Any,
    *,
    time: float,
    replica_id: int,
    stage_id: int,
    dummy_forward: DummyForwardBatch,
    next_layer_id: int,
    stage_layer_end: int,
    owners_restored: bool,
) -> list:
    """Continue the part after a layer, or end it after the stage's last layer."""

    from frontier.events.batch_stage_end_event import BatchStageEndEvent

    if next_layer_id < stage_layer_end:
        if not owners_restored:
            scheduler.transition_stage_admission_for_layer(
                dummy_forward,
                stage_id=stage_id,
                layer_id=next_layer_id,
                operation_kind="attention",
                scope=FULL_STAGE_WORLD,
            )
        return _enter_layer(
            scheduler, time, replica_id, stage_id, dummy_forward, next_layer_id,
            _predict_layer(scheduler, stage_id, dummy_forward, next_layer_id),
        )

    bounds = _stage_attention_bounds(scheduler, stage_id)
    if bounds is None:
        execution_time = _predict_layer(
            scheduler, stage_id, dummy_forward, stage_layer_end - 1
        )
    else:
        stage_layer_start, num_layers = bounds
        retained_layers = pop_stage_attention_timings(
            dummy_forward,
            stage_id,
            stage_layer_start=stage_layer_start,
            stage_num_layers=num_layers,
        )
        execution_time = resolve_terminal_stage_attention_timing(
            scheduler._predictor,
            dummy_forward,
            stage_id,
            scheduler._cluster_type,
            stage_layer_start=stage_layer_start,
            stage_num_layers=num_layers,
            retained_layers=retained_layers,
        )
    completion_time = time + (
        execution_time.final_residual_time + execution_time.final_residual_kernel_gap_time
    ) * 1e-3
    start_time = dummy_forward.stage_start_time
    # A dummy run samples nothing and sends nothing to the next rank. Its last
    # layer's room opened only once every lane had launched the whole stage
    # (sync_entry), so only its final device boundary remains.
    lane_id = dummy_forward._stage_owner_replica_local_id
    stage_scheduler = scheduler.get_replica_stage_scheduler(replica_id, lane_id, stage_id)
    batch_stage = BatchStage(
        dummy_forward.id,
        replica_id,
        stage_id,
        completion_time - start_time,
        completion_time - start_time,
        dummy_forward.requests,
        dummy_forward.num_tokens,
        dummy_forward.request_is_decoding,
        scheduler._cluster_type,
    )
    batch_stage.on_schedule(start_time)
    return [
        BatchStageEndEvent(
            completion_time,
            replica_id,
            stage_id,
            stage_scheduler.is_last_stage,
            dummy_forward,
            batch_stage,
            scheduler._cluster_type,
            lane_id,
        )
    ]
