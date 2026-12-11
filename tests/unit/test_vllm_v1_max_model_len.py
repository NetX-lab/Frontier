"""The vLLM V1 schedulers take max_model_len from the model, as vLLM does.

``max_model_len`` defaults to the model's ``max_position_embeddings``; the
workload's length bound does not limit a request. A request, or a thinking
round when it is requeued, that does not fit is rejected on arrival with
vLLM's OpenAI-server rule: prompt < max_model_len and prompt + output <=
max_model_len.
"""

import pytest
from types import SimpleNamespace

from frontier.config import (
    FixedRequestLengthGeneratorConfig,
    PoissonRequestIntervalGeneratorConfig,
    ReplicaConfig,
    SglangSchedulerConfig,
    Sj2qBoundedCarryoverSchedulerConfig,
    Sj2qFastserveLiteSchedulerConfig,
    Sj2qPenaltyOnlySchedulerConfig,
    SyntheticRequestGeneratorConfig,
    SpeculativeDecodingConfig,
    VllmV1SchedulerConfig,
    global_vars,
)
from frontier.entities import Replica, Request
from frontier.entities.request import RequestRoundPlan
from frontier.scheduler.replica_scheduler.sglang_style_replica_scheduler import (
    SGLangStyleReplicaScheduler,
)
from frontier.scheduler.replica_scheduler.sj2q_bounded_carryover_replica_scheduler import (
    SJ2QBoundedCarryoverReplicaScheduler,
)
from frontier.scheduler.replica_scheduler.sj2q_fastserve_lite_replica_scheduler import (
    SJ2QFastServeLiteReplicaScheduler,
)
from frontier.scheduler.replica_scheduler.sj2q_penalty_only_replica_scheduler import (
    SJ2QPenaltyOnlyReplicaScheduler,
)
from frontier.scheduler.replica_scheduler.vllm_v1_engine_replica_scheduler import (
    VLLMv1EngineReplicaScheduler,
)
from frontier.scheduler.replica_stage_scheduler.stage_execution_context import (
    StageExecutionContext,
)
from frontier.types import ClusterType

MAX_MODEL_LEN = 64
WORKLOAD_MAX_TOKENS = 64

SCHEDULERS = [
    (VLLMv1EngineReplicaScheduler, VllmV1SchedulerConfig),
    (SGLangStyleReplicaScheduler, SglangSchedulerConfig),
    (SJ2QFastServeLiteReplicaScheduler, Sj2qFastserveLiteSchedulerConfig),
    (SJ2QPenaltyOnlyReplicaScheduler, Sj2qPenaltyOnlySchedulerConfig),
    (SJ2QBoundedCarryoverReplicaScheduler, Sj2qBoundedCarryoverSchedulerConfig),
]


class _ClusterScheduler:
    def __init__(self, replica_id: int, num_stages: int) -> None:
        self._config = SimpleNamespace(decode_attn_micro_batch_size=4)
        self._contexts = {
            (replica_id, stage_id): StageExecutionContext(
                replica_id=replica_id, stage_id=stage_id, ep_size=1
            )
            for stage_id in range(num_stages)
        }

    def on_replica_batch_scheduled(self, time, replica_id, lane_id, batch):
        assert batch.scheduled_at == time

    def get_stage_execution_context(self, replica_id: int, stage_id: int):
        return self._contexts[(replica_id, stage_id)]


def _build_scheduler(
    scheduler_class=VLLMv1EngineReplicaScheduler,
    config_class=VllmV1SchedulerConfig,
    cluster_type=ClusterType.PREFILL,
    replica_fields=None,
    num_blocks=100,
    **config_fields,
):
    replica_options = dict(
        model_name="meta-llama/Llama-2-7b-hf",
        device="a100",
        network_device="a100_pairwise_nvlink",
    )
    replica_options.update(replica_fields or {})
    replica_config = ReplicaConfig(**replica_options)
    request_generator_config = SyntheticRequestGeneratorConfig(
        num_requests=1,
        length_generator_config=FixedRequestLengthGeneratorConfig(
            prefill_tokens=16, decode_tokens=1, max_tokens=WORKLOAD_MAX_TOKENS
        ),
        interval_generator_config=PoissonRequestIntervalGeneratorConfig(qps=1.0),
    )
    replica = Replica(replica_config, request_generator_config, cluster_type)
    return scheduler_class(
        replica_config=replica_config,
        replica_scheduler_config=config_class(
            num_blocks=num_blocks,
            block_size=16,
            batch_size_cap=4,
            max_tokens_in_batch=256,
            **{"enable_chunked_prefill": True, **config_fields},
        ),
        request_generator_config=request_generator_config,
        replica=replica,
        predictor=object(),
        cluster_scheduler=_ClusterScheduler(replica.id, replica.num_pipeline_stages),
        cluster_type=cluster_type,
    )


# Unified DECODE accepts async scheduling (test_decode_output_placeholders.py).
@pytest.mark.parametrize("cluster_type", [
    ClusterType.DECODE_ATTN, ClusterType.DECODE_FFN,
])
def test_async_scheduling_rejects_disaggregated_roles(cluster_type):
    with pytest.raises(NotImplementedError, match="Async scheduling requires"):
        _build_scheduler(cluster_type=cluster_type, async_scheduling=True)


def test_async_prefill_scheduling_rejects_chunked_prefill():
    with pytest.raises(NotImplementedError, match="Async scheduling on PREFILL requires"):
        _build_scheduler(async_scheduling=True)


def test_async_prefill_scheduling_accepts_whole_prompts():
    scheduler = _build_scheduler(async_scheduling=True, enable_chunked_prefill=False)
    assert scheduler._max_concurrent_batches == 2
    assert not scheduler._uses_output_placeholders


@pytest.mark.parametrize("scheduler_class,config_class,replica_fields,config_fields", [
    (VLLMv1EngineReplicaScheduler, VllmV1SchedulerConfig, {"num_pipeline_stages": 2}, {}),
    (VLLMv1EngineReplicaScheduler, VllmV1SchedulerConfig, {}, {"scheduling_policy": "priority"}),
    (VLLMv1EngineReplicaScheduler, VllmV1SchedulerConfig, {}, {"enable_prefix_caching": True}),
    (
        VLLMv1EngineReplicaScheduler, VllmV1SchedulerConfig,
        {"speculative_decoding_config": SpeculativeDecodingConfig(enabled=True)}, {},
    ),
    (
        VLLMv1EngineReplicaScheduler, VllmV1SchedulerConfig,
        {"model_name": "Qwen3.8-2.4T-A95B-Quark-MXFP4"}, {},
    ),
    (SJ2QFastServeLiteReplicaScheduler, Sj2qFastserveLiteSchedulerConfig, {}, {}),
])
def test_async_prefill_scheduling_rejects_unsupported_scopes(
    scheduler_class, config_class, replica_fields, config_fields
):
    with pytest.raises(NotImplementedError, match="Async scheduling on PREFILL requires"):
        _build_scheduler(
            scheduler_class, config_class, ClusterType.PREFILL,
            replica_fields=replica_fields,
            async_scheduling=True,
            **{"enable_chunked_prefill": False, **config_fields},
        )


@pytest.fixture
def h800_monolithic_lane(monkeypatch):
    # The eight-H800 replay has four independent Qwen TP2/EP2 engines.
    monkeypatch.setattr(global_vars, "VLLM_VERSION", "v0.28.0")
    monkeypatch.setattr(global_vars, "DECODE_CUDA_GRAPH_MODE", "full_and_piecewise")

    def build(*, async_scheduling=True, **fields):
        return _build_scheduler(
            cluster_type=ClusterType.MONOLITHIC,
            replica_fields=dict(
                model_name="qwen3-a3b-30b-moe", device="h800", network_device="h800_dgx",
                num_pipeline_stages=1, attn_dp=1, attn_tensor_parallel_size=2,
                moe_tensor_parallel_size=1, moe_expert_parallel_size=2,
            ),
            async_scheduling=async_scheduling, scheduling_policy="fcfs",
            num_blocks_mode="explicit", **fields,
        )

    return build


def _end_monolithic(lane, batch, time):
    batch.apply_preempted_step_samples(time, ClusterType.MONOLITHIC)
    batch.on_batch_end(time, ClusterType.MONOLITHIC)
    lane.on_batch_end(batch)


def test_async_monolithic_scheduling_accepts_ordinary_cache_pp1_dp1(h800_monolithic_lane):
    scheduler = h800_monolithic_lane()
    assert scheduler._max_concurrent_batches == 2
    assert scheduler._uses_output_placeholders


@pytest.mark.parametrize("outputs", [1, 2, 3])
def test_async_monolithic_partial_prefill_promises_no_output(h800_monolithic_lane, outputs):
    lane = h800_monolithic_lane()
    request = Request(0.0, 257, outputs)  # Token budget 256: the final prompt chunk is one token.
    lane.add_request(request)
    partial, final_prompt = lane.on_schedule(1.0)
    assert (partial.num_prefill_tokens, partial.num_context_tokens) == (256, [0])
    assert (final_prompt.num_prefill_tokens, final_prompt.num_context_tokens) == (1, [256])
    assert not final_prompt.is_pure_decode_batch

    _end_monolithic(lane, partial, 2.0)
    assert request.num_processed_tokens == 256
    assert request.num_emitted_decode_tokens == 0
    queued = lane.on_schedule(2.0)
    if outputs == 1:
        assert queued == []  # The final prompt already promises the only output.
    else:
        assert len(queued) == 1, "first decode must queue before the final prompt callback"
        first_decode = queued[0]
        assert not request.is_prefill_complete
        assert first_decode.request_is_decoding == [True]
        assert first_decode.is_pure_decode_batch
        assert (first_decode.num_tokens, first_decode.num_context_tokens) == ([1], [257])
        assert first_decode.get_decode_cuda_graph_runtime_mode() == "FULL"

    _end_monolithic(lane, final_prompt, 3.0)
    assert request.num_emitted_decode_tokens == 1
    assert request.first_decode_token_completed_at == 3.0
    if outputs == 3:
        # The first decode is still in flight; its output can feed the next decode.
        [next_decode] = lane.on_schedule(3.0)
        assert next_decode.request_is_decoding == [True]
        assert (next_decode.num_tokens, next_decode.num_context_tokens) == ([1], [258])
        queued.append(next_decode)
    else:
        assert lane.on_schedule(3.0) == []
    for emitted, batch in enumerate(queued, start=2):
        time = emitted + 2.0
        _end_monolithic(lane, batch, time)
        assert request.num_emitted_decode_tokens == emitted
        assert lane.on_schedule(time) == []  # No batch beyond the last promised output.
    assert request.completed and request.num_processed_tokens == 257 + outputs
    assert not lane.has_unfinished_requests


def test_sync_monolithic_waits_for_each_output(h800_monolithic_lane):
    lane = h800_monolithic_lane(async_scheduling=False)
    request = Request(0.0, 16, 3)
    lane.add_request(request)
    for emitted, context in enumerate((0, 16, 17)):
        time = 1.0 + emitted
        [batch] = lane.on_schedule(time)
        assert batch.request_is_decoding == [emitted > 0]
        assert batch.num_context_tokens == [context]
        assert lane.on_schedule(time) == []
        _end_monolithic(lane, batch, time + 1.0)
        assert request.num_emitted_decode_tokens == emitted + 1
    assert request.completed and lane.on_schedule(4.0) == []


def test_async_monolithic_preempted_prompt_callback_samples_once(h800_monolithic_lane):
    lane = h800_monolithic_lane(num_blocks=3, enable_preemption=True)
    head, tail = (Request(0.0, 16, 3) for _ in range(2))
    lane.add_request(head)
    lane.add_request(tail)
    # Two full prompt blocks fit. Only the FCFS head can grow a second block.
    batches = lane.on_schedule(1.0)
    assert len(batches) == 2, "decode must be admitted while both prompts are in flight"
    prompts, decode = batches
    assert prompts.requests == [head, tail] and decode.requests == [head]
    assert tail.get_preemption_count(ClusterType.MONOLITHIC) == 1
    # The in-flight prompt still supplies its sample. The normal callback from
    # that same batch belongs to the old epoch and must not advance recompute.
    prompts.apply_preempted_step_samples(2.0, ClusterType.MONOLITHIC)
    assert tail.is_recomputing and tail.num_processed_tokens == 17
    prompts.on_batch_end(2.0, ClusterType.MONOLITHIC)
    lane.on_batch_end(prompts)
    assert head.num_emitted_decode_tokens == 1
    assert tail.num_processed_tokens == 17 and tail.num_context_tokens == 0


@pytest.mark.parametrize("stages", [1, 2])
def test_queue_depth_without_async_scheduling_is_the_pipeline_depth(stages):
    scheduler = _build_scheduler(
        cluster_type=ClusterType.MONOLITHIC, replica_fields={"num_pipeline_stages": stages}
    )
    assert scheduler._max_concurrent_batches == stages


@pytest.mark.parametrize("scheduler_class,config_class", SCHEDULERS[1:])
def test_async_scheduling_rejects_scheduler_subclasses(
    scheduler_class, config_class
):
    with pytest.raises(NotImplementedError, match="Async scheduling requires"):
        _build_scheduler(
            scheduler_class, config_class, ClusterType.MONOLITHIC,
            async_scheduling=True,
        )


@pytest.mark.parametrize("replica_fields,config_fields", [
    ({"num_pipeline_stages": 2}, {}),
    ({"attn_dp": 2}, {}),
    ({}, {"enable_prefix_caching": True}),
    ({"speculative_decoding_config": SpeculativeDecodingConfig(enabled=True)}, {}),
    ({"model_name": "Qwen3.8-2.4T-A95B-Quark-MXFP4"}, {}),
])
def test_async_scheduling_rejects_unsupported_runtime_scopes(
    replica_fields, config_fields
):
    with pytest.raises(NotImplementedError, match="Async scheduling requires"):
        _build_scheduler(
            cluster_type=ClusterType.MONOLITHIC,
            replica_fields=replica_fields,
            async_scheduling=True,
            **config_fields,
        )


def test_a_prompt_beyond_the_workload_bound_is_scheduled_whole() -> None:
    # Llama-2-7B's max_position_embeddings (4096) is the default max_model_len.
    scheduler = _build_scheduler()
    request = Request(0.0, 2 * WORKLOAD_MAX_TOKENS, 1)
    scheduler.add_request(request)

    batch = scheduler._schedule_prefill_only()

    assert dict(zip(batch.requests, batch.num_tokens)) == {request: 2 * WORKLOAD_MAX_TOKENS}


def test_decode_admits_a_prompt_beyond_the_workload_bound() -> None:
    scheduler = _build_scheduler(cluster_type=ClusterType.DECODE)
    request = Request(0.0, 2 * WORKLOAD_MAX_TOKENS, 4)
    # Prefill on the PREFILL role, then the KV arrival hands the request over.
    request.on_batch_schedule(0.0, ClusterType.PREFILL)
    request.on_batch_end(1.0, 2 * WORKLOAD_MAX_TOKENS, ClusterType.PREFILL)
    request.on_arrival(1.0, ClusterType.DECODE)
    scheduler.add_request(request)

    batch = scheduler._schedule_decode_only()

    assert dict(zip(batch.requests, batch.num_tokens)) == {request: 1}


@pytest.mark.parametrize("scheduler_class, config_class", SCHEDULERS)
@pytest.mark.parametrize(
    "round_plans",
    [
        # Only the prompt rule rejects a round without output tokens.
        [RequestRoundPlan(MAX_MODEL_LEN, 0), RequestRoundPlan(16, 4)],
        [RequestRoundPlan(MAX_MODEL_LEN - 8, 9)],
    ],
    ids=["prompt_reaches_max_model_len", "prompt_plus_output_exceeds_max_model_len"],
)
def test_a_request_that_does_not_fit_is_rejected_on_arrival(
    scheduler_class, config_class, round_plans
) -> None:
    scheduler = _build_scheduler(
        scheduler_class, config_class, max_model_len=MAX_MODEL_LEN
    )
    final_round = round_plans[-1]
    request = Request(
        0.0,
        final_round.num_prefill_tokens,
        final_round.num_decode_tokens,
        thinking_depth=len(round_plans),
        thinking_round_plans=round_plans,
    )

    with pytest.raises(ValueError, match=f"do not fit max_model_len={MAX_MODEL_LEN}"):
        scheduler.add_request(request)


def test_a_request_that_fills_max_model_len_exactly_is_accepted() -> None:
    scheduler = _build_scheduler(max_model_len=MAX_MODEL_LEN)
    request = Request(0.0, MAX_MODEL_LEN - 8, 8)

    scheduler.add_request(request)

    assert scheduler._request_queue == [request]


def test_a_requeued_thinking_round_that_does_not_fit_is_rejected() -> None:
    scheduler = _build_scheduler(max_model_len=MAX_MODEL_LEN)
    request = Request(
        0.0,
        MAX_MODEL_LEN - 4,
        8,
        thinking_depth=2,
        thinking_round_plans=[
            RequestRoundPlan(16, 4),
            RequestRoundPlan(MAX_MODEL_LEN - 4, 8),
        ],
    )
    scheduler.add_request(request)
    scheduler._request_queue.clear()

    # The requeue installs the next round's lengths, then adds the request again.
    request.advance_thinking_round()
    with pytest.raises(ValueError, match=r"\(round index 1\)"):
        scheduler.add_request(request)


def test_max_model_len_must_be_positive() -> None:
    with pytest.raises(ValueError, match="max_model_len must be > 0"):
        VllmV1SchedulerConfig(max_model_len=0)
