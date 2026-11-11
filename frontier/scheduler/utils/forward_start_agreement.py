"""Bind admitted DP lanes before their first predictor call; timing stays in events."""

from dataclasses import dataclass

from frontier.attention.step5_inputs import MRv2DummyDescriptor
from frontier.config import global_vars
from frontier.config.graph_policy import GRAPH_MODE_ORDER, graph_policy
from frontier.entities.batch import DecodeCudaGraphMetadata, DummyForwardBatch


@dataclass(frozen=True)
class ForwardStartDescriptor:
    group_id: int
    graph_mode: str
    num_tokens: int
    num_reqs: int | None
    uniform_token_count: int | None
    max_query_len: int | None


def bind_forward_start(batches, *, group_id, request_capacity, capture_sizes):
    """Apply native min-mode/local-eager-or-shared-capture semantics to a group."""
    policy_name = global_vars.get_decode_cuda_graph_mode()
    policy = graph_policy(policy_name)
    sizes = capture_sizes
    if policy_name != "none" and not sizes:
        raise ValueError(
            "The DP forward-start agreement needs CUDA graph capture sizes, and vLLM "
            f"{global_vars.get_vllm_version()} builds none for this engine; set "
            "cudagraph_capture_sizes with at least one size within max_tokens_in_batch"
        )
    local = []
    for batch in batches:
        dummy = isinstance(batch, DummyForwardBatch)
        queries = (1,) if dummy else tuple(batch.num_tokens)
        uniform = 1 if dummy or all(
            query == 1 and (decoding or context > 0)
            for query, decoding, context in zip(
                queries, batch.request_is_decoding, batch.num_context_tokens,
            )
        ) else None
        tokens = sum(queries)
        mode, _ = policy.resolve_capture(
            tokens, sizes, uniform_decode=uniform == 1, request_capacity=request_capacity,
        )
        local.append((batch, tokens, len(queries), mode))
    mode = min((row[-1] for row in local), key=GRAPH_MODE_ORDER.__getitem__)
    width = max(row[1] for row in local)
    if mode != "NONE":
        mode, width = policy.resolve_capture(
            width, sizes, uniform_decode=mode == "FULL", request_capacity=request_capacity,
        )
        if mode == "NONE":
            raise ValueError("DP-agreed graph width has no capture bucket")
    bindings = []
    for batch, tokens, requests, _ in local:
        physical_tokens = tokens if mode == "NONE" else width
        physical_requests = (
            physical_tokens if mode == "FULL" else requests if mode == "NONE" else None
        )
        # No-MTP uniform FULL captures carry uniform_token_count=1 and raw
        # max_query_len=None; PIECEWISE captures constrain neither field.
        # gpu/cudagraph_utils.py:328-333 and dp_utils.py:155-210.
        descriptor = ForwardStartDescriptor(
            group_id, mode, physical_tokens, physical_requests,
            1 if mode == "FULL" else None, None,
        )
        dummy = None
        if isinstance(batch, DummyForwardBatch):
            dummy = MRv2DummyDescriptor(
                physical_tokens, physical_requests, mode.lower(), descriptor.max_query_len,
                "MRv2 gpu/dp_utils.py:155-210; gpu/model_runner.py execute_dummy_batch InputBatch",
                descriptor.uniform_token_count,
            )
        bindings.append((batch, descriptor, dummy, tokens, requests))
    # Validate every split before changing any lane's runtime input.
    for batch, descriptor, dummy, tokens, requests in bindings:
        batch.forward_start_descriptor = descriptor
        if dummy is not None:
            batch.mrv2_dummy_descriptor = dummy
        batch.decode_cuda_graph_metadata = DecodeCudaGraphMetadata(
            policy_name, mode, mode != "FULL", tokens,
            descriptor.num_tokens, requests, descriptor.num_reqs or requests,
        )


def hold_forward_start(scheduler, stage, batch, *, time, replica_id, stage_id):
    """Hold one admitted batch and resume all lanes through existing stage events."""
    from frontier.events.replica_schedule_event import ReplicaScheduleEvent
    from frontier.events.replica_stage_schedule_event import ReplicaStageScheduleEvent

    context = scheduler.get_stage_execution_context(replica_id, stage_id)
    if context.full_stage_capacity != scheduler._replica_dp_size:
        raise ValueError("Step forward agreement requires full-stage capacity equal to attention DP")
    lane_id = stage._replica_local_id
    lane_id = 0 if lane_id is None else lane_id
    stage.hold_forward_start(batch)
    batch._forward_start_arrival_time = time
    ready = context.arrive_forward_start(batch._stage_admission_ticket, lane_id)
    stages = [
        scheduler.get_replica_stage_scheduler(replica_id, lane, stage_id)
        for lane in range(context.full_stage_capacity)
    ]
    if ready:
        batches = [lane.held_forward_start_batch for lane in stages]
        group = batch._forward_cohort_provisional_id
        if any(
            lane_batch is None or lane_batch._forward_cohort_provisional_id != group
            for lane_batch in batches
        ):
            raise ValueError("forward start lanes must hold the same admitted group")
        lane_scheduler = scheduler.get_replica_scheduler(replica_id, lane_id)
        bind_forward_start(
            batches, group_id=group,
            request_capacity=lane_scheduler._config.batch_size_cap,
            capture_sizes=lane_scheduler._cudagraph_capture_sizes,
        )
        # A lane's KV side-storage reset runs on its host before the DP collective,
        # so every lane launches once the slowest arrival plus reset has passed.
        host_ready = max(
            lane_batch._forward_start_arrival_time
            + lane._execution_time_predictor.get_kv_block_zeroing_host_time_ms(lane_batch) * 1e-3
            for lane, lane_batch in zip(stages, batches)
        )
        for lane_batch in batches:
            lane_batch._forward_start_host_delay = host_ready - time
        context.resolve_forward_start()
        return [
            ReplicaStageScheduleEvent(
                time, replica_id, stage_id, scheduler._cluster_type, lane._replica_local_id,
            ) for lane in stages
        ]
    events = []
    for lane_id, lane in enumerate(stages):
        if lane.is_busy:
            continue
        if not lane.is_empty():
            if context.claim_forward_start_wakeup(lane_id):
                events.append(ReplicaStageScheduleEvent(
                    time, replica_id, stage_id, scheduler._cluster_type, lane._replica_local_id,
                ))
        elif scheduler.get_replica_scheduler(replica_id, lane_id).engine_loop_idle:
            if context.claim_forward_start_wakeup(lane_id):
                events.append(ReplicaScheduleEvent(
                    time, replica_id, scheduler._cluster_type, lane_id,
                ))
    return events
