"""Predictor-only expert rows must retain the initial batch state and ID sequence."""

from functools import partial

import pytest

from frontier.entities import Batch, EPBatchGroup, Request
from frontier.moe_ep_workload import materialize_layer_ep_workload
from frontier.scheduler.utils.batch_builders import build_ep_lane_batch
from frontier.types import ClusterType


@pytest.mark.parametrize("ep_id", [0, 1])
def test_ep_lane_matches_full_request_snapshots(monkeypatch, ep_id):
    source = Batch(3, [Request(0.0, 4, 2)], [4], is_moe=True)
    workload = materialize_layer_ep_workload(
        routing_ratios={0: 0.75, 1: 0.25, 2: 0.0, 3: 0.0},
        target_replica_id=3,
        global_layer_id=5,
        routing_token_count=4,
        router_topk=1,
        total_expert_num=4,
        moe_expert_parallel_size=2,
        expert_to_ep={0: 0, 1: 0, 2: 1, 3: 1},
    )
    counts = list(workload.lane(ep_id).local_token_counts)
    assert counts == ([3, 1] if ep_id == 0 else [0, 0])
    start = Request._id
    reference = Batch(3, [Request(0.0, 0, n) for n in counts], counts, is_moe=True)
    monkeypatch.setattr(Request, "_id", start)
    lane = build_ep_lane_batch(
        source_batch=source,
        layer_id=5,
        ep_id=ep_id,
        layer_workload=workload,
        create_batch_group=partial(EPBatchGroup, cluster_type=ClusterType.PREFILL, is_moe=True),
        cluster_type=ClusterType.PREFILL,
    )
    assert lane.request_ids == reference.request_ids
    assert Request(1.0, 2, 1).id == reference.request_ids[-1] + 1
    assert lane.moe_pre_routing_effective_total_tokens == 4
    assert lane.num_tokens == counts
    assert lane.num_context_tokens == reference.num_context_tokens
    assert lane.request_is_decoding == reference.request_is_decoding
    assert lane.request_runtime_epochs == reference.request_runtime_epochs
    assert lane.request_execution_signatures == reference.request_execution_signatures
    assert lane.request_mutation_signatures == reference.request_mutation_signatures
    assert lane.thinking_round_start_times == reference.thinking_round_start_times
    for row, request in zip(lane.requests, reference.requests):
        assert not isinstance(row, Request)
        assert row.num_prefill_tokens == request.num_prefill_tokens
        assert row.num_decode_tokens == request.num_decode_tokens
        assert row.num_processed_tokens == request.num_processed_tokens
        assert row.completed_layer_count == request.completed_layer_count
