"""DP dummy forwards on the general predictor path, for every role that runs them.

A dummy forward carries the graph metadata its lane stamps at issue, and the
device prices that mode. The Step PREFILL path, which agrees the mode at the
forward start, is covered in `test_step5_dp_dummy_pacing.py`.
"""

import pytest

from frontier.config import VllmV1SchedulerConfig, global_vars
from frontier.entities import Request
from frontier.scheduler.replica_scheduler.vllm_v1_engine_replica_scheduler import (
    VLLMv1EngineReplicaScheduler,
)
from frontier.types import ClusterType
from tests.unit import test_step5_dp_dummy_pacing as pacing
from tests.unit.test_step5_structural_pd import simulation_globals
from tests.unit.test_vllm_dp_load_balancer import _policy_scheduler

TIMES = (0, .005, .009, .009)


def monolithic_lanes(monkeypatch, policy, capture_sizes, *, num_pipeline_stages=1, **scheduler_fields):
    """Four MONOLITHIC lanes of a MoE model outside the Step family."""
    source = _policy_scheduler(
        monkeypatch, attn_dp=4, moe_ep=4, num_pipeline_stages=num_pipeline_stages,
        replica_scheduler_config=VllmV1SchedulerConfig(**{
            "num_blocks": 64, "block_size": 16, "batch_size_cap": 4, "max_tokens_in_batch": 16,
            "enable_chunked_prefill": True, **scheduler_fields,
        }),
    )
    monkeypatch.setattr(global_vars, "DECODE_CUDA_GRAPH_MODE", policy)
    monkeypatch.setattr(global_vars, "CUDAGRAPH_CAPTURE_SIZES", capture_sizes)
    return [source.get_replica_scheduler(source._serving_replica_id, lane) for lane in range(4)]


def decode_lanes(monkeypatch, policy, capture_sizes):
    """Four Step DECODE lanes whose predictor does not agree the mode at the forward start."""
    engines = pacing.lanes(pacing.cluster(monkeypatch, ClusterType.DECODE, policy=policy))
    monkeypatch.setattr(global_vars, "CUDAGRAPH_CAPTURE_SIZES", capture_sizes)
    return engines


def issue_dummy_passes(engines, times=TIMES):
    for engine in engines:
        engine._dp_wave_running = True
    return [engine.on_schedule(time) for engine, time in zip(engines, times)]


@pytest.mark.parametrize("lanes_for", [decode_lanes, monolithic_lanes], ids=["decode", "monolithic"])
@pytest.mark.parametrize("capture_sizes", [[1, 2, 4, 8], None], ids=["explicit", "default"])
@pytest.mark.parametrize(("policy", "mode"), [
    ("full_decode_only", "FULL"), ("full_and_piecewise", "FULL"),
    ("piecewise", "PIECEWISE"), ("none", "NONE"),
])
def test_dummy_forward_mode_decides_the_host_release(monkeypatch, lanes_for, capture_sizes, policy, mode):
    # T6: the device prices the mode stamped at issue, and only FULL releases the host.
    engines = lanes_for(monkeypatch, policy, capture_sizes)
    passes = issue_dummy_passes(engines)
    for engine, [dummy] in zip(engines, passes):
        assert dummy.forward_index == 0 and dummy.issued_with_empty_batch_queue
        assert dummy.get_decode_cuda_graph_runtime_mode() == mode
        assert engine._forward_issues == {}
        if mode == "FULL":
            assert engine._host_returns_at == .009 and engine._released_dummy_parts == {0: 1}
            assert engine._dummy_forwards_in_flight == 0
        else:
            assert engine._host_returns_at is None and engine._released_dummy_parts == {}
            assert engine._dummy_forwards_in_flight == 1
    for engine, [dummy] in zip(engines, passes):
        if mode == "FULL":
            before = pacing.host_state(engine)
            assert engine.consume_released_dummy_part(dummy)
            assert pacing.host_state(engine) == before
        else:
            assert not engine.consume_released_dummy_part(dummy)
            assert engine.on_dummy_forward_end(.03) and engine._last_iteration_end == .03


def test_both_parts_of_a_released_pipeline_pass_drain_without_ending_an_iteration(monkeypatch):
    # T6: each pipeline stage runs one part of the released pass.
    engines = monolithic_lanes(monkeypatch, "full_and_piecewise", [1, 2, 4, 8], num_pipeline_stages=2)
    passes = issue_dummy_passes(engines)
    for engine, parts in zip(engines, passes):
        assert [(part.forward_index, part.pipeline_stage_id) for part in parts] == [(0, 0), (0, 1)]
        assert engine._released_dummy_parts == {0: 2} and engine._host_returns_at == .009
    for engine, parts in zip(engines, passes):
        before = pacing.host_state(engine)
        for remaining, part in zip(({0: 1}, {}), parts):
            assert engine.consume_released_dummy_part(part)
            assert engine._released_dummy_parts == remaining
            assert pacing.host_state(engine) == before
    with pytest.raises(ValueError, match="Unknown DP dummy pass"):
        engines[0].on_dummy_forward_end(.01)


def test_host_cohorts_and_device_groups_follow_the_forward_index_when_cohorts_overlap(monkeypatch):
    # T6: lane 0 fills its two pipeline stages before its peers issue their
    # first dummy pass, so cohorts 0 and 1 are open together.
    engines = monolithic_lanes(monkeypatch, "full_and_piecewise", [1, 2, 4, 8], num_pipeline_stages=2,
                               max_tokens_in_batch=8)
    owner, peers = engines[0], engines[1:]
    owner.add_request(Request(0, 8, 4))
    owner.add_request(Request(0, 8, 4))
    first, second = owner.on_schedule(0)
    assert (first.forward_index, second.forward_index) == (0, 1)
    assert sorted(owner._forward_issues) == [0, 1]
    dummies = []
    for count, peer in enumerate(peers, 1):
        parts = peer.on_schedule(.001)
        dummies.append(parts)
        assert [part.forward_index for part in parts] == [0, 0]
        # The cohort is decided when the last lane records the ordinal.
        assert sorted(owner._forward_issues) == ([0, 1] if count < 3 else [1])
    assert all(peer._forward_issues == {} and peer._released_dummy_parts == {} for peer in peers)
    # Device group k joins the forwards with forward_index k.
    for batch in [first] + [part for parts in dummies for part in parts]:
        assert batch._forward_cohort_provisional_id == batch.forward_index == 0
    assert second._forward_cohort_provisional_id == 1
    for peer in peers:
        assert not peer.on_dummy_forward_end(.01) and peer.on_dummy_forward_end(.02)
    for count, peer in enumerate(peers, 1):
        assert [part.forward_index for part in peer.on_schedule(.02)] == [1, 1]
        assert sorted(owner._forward_issues) == ([1] if count < 3 else [])
    assert all(peer._released_dummy_parts == {} and peer._dummy_forwards_in_flight == 2 for peer in peers)


@pytest.fixture
def suspensions(monkeypatch):
    """Record every zero-time suspension: time, lane and the forward index it did not issue."""
    rows = []
    original = VLLMv1EngineReplicaScheduler._suspends_at_zero_time

    def suspends(self, time):
        suspended = original(self, time)
        if suspended:
            rows.append((time, self._replica_local_id, self._batch_creation_counter))
        return suspended

    monkeypatch.setattr(VLLMv1EngineReplicaScheduler, "_suspends_at_zero_time", suspends)
    return rows


def test_zero_price_pipeline_lanes_waiting_on_batches_and_peer_forwards_finish(monkeypatch, suspensions):
    # T9: two pipeline stages at zero prices. Lane 0 waits on its own batches
    # in flight, and its peers wait on lane 0's next forward; none waits on a READ.
    role = ClusterType.MONOLITHIC
    source = _policy_scheduler(
        monkeypatch, attn_dp=4, moe_ep=4, num_pipeline_stages=2, stage_costs=pacing._ZeroCosts,
        replica_scheduler_config=VllmV1SchedulerConfig(
            num_blocks=64, block_size=16, batch_size_cap=4, max_tokens_in_batch=8,
            enable_chunked_prefill=True,
        ),
    )
    monkeypatch.setattr(global_vars, "SYS_ARCH", "co-location")
    monkeypatch.setattr(global_vars, "DECODE_CUDA_GRAPH_MODE", "full_and_piecewise")
    monkeypatch.setattr(global_vars, "CUDAGRAPH_CAPTURE_SIZES", [1, 2, 4, 8])
    execution = pacing.Trace(source)
    requests = [execution.arrival(prompt=8, decode_tokens=4) for _ in range(2)]
    execution.finish()
    assert all(request.completed for request in requests)
    assert execution.time == 0.0
    assert {index for _, index, dummy in execution.issues(role, 0) if not dummy} == set(range(8))
    # The wave ends at the first DP sync point after both requests finish.
    for lane in range(4):
        assert sorted({index for _, index, _ in execution.issues(role, lane)}) == list(range(32))
    # Lane 0 issues each of forwards 1 to 7 before its peers reach it. Before
    # forward 8 it waits on its last batch, so each peer suspends once.
    assert suspensions == [(0.0, lane, 8) for lane in (1, 2, 3)]
    for time, lane, index in suspensions:
        # The suspended lane issues that forward only after a peer lane issued it.
        rows = [(owner, row_index) for _, row_role, owner, row_index, _, _ in execution.formations
                if row_role == role and row_index == index]
        assert rows[0][0] != lane and (lane, index) in rows
