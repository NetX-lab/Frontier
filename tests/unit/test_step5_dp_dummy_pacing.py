"""PREFILL queue and blocking DP dummy-forward lifecycle.

Controlled CPU costs exercise the existing Step PD event lifecycle harness.
"""

import heapq
import logging
import sys
from types import SimpleNamespace

import pytest

from frontier.config import VllmV1SchedulerConfig, global_vars
from frontier.entities import DummyForwardBatch, Request
from frontier.events.batch_stage_end_event import BatchStageEndEvent
from frontier.events.replica_schedule_event import ReplicaScheduleEvent
from frontier.scheduler.utils.replica_config import resolve_replica_scheduler_config
from frontier.types import ClusterType
from tests.unit import test_step5_pd_placement as pd
from tests.unit.test_step5_structural_pd import _GlobalScheduler, simulation_globals
from tests.unit.test_vllm_v1_max_model_len import _build_scheduler

@pytest.fixture(autouse=True)
def quiet_lifecycle_logs():
    previous = logging.root.manager.disable
    logging.disable(logging.INFO)
    yield
    logging.disable(previous)


def cluster(monkeypatch, *, capacity=2, agreement=False):
    config_class = VllmV1SchedulerConfig
    with monkeypatch.context() as patch:
        patch.setattr(pd, "VllmV1SchedulerConfig", lambda **kwargs: config_class(**{
            **kwargs, "enable_chunked_prefill": False, "max_concurrent_batches": capacity,
        }))
        source = pd._scheduler(ClusterType.PREFILL)
    if agreement:
        predictor = next(iter(source._replica_schedulers.values()))._predictor
        predictor.requires_forward_start_agreement = True
        predictor.get_kv_block_zeroing_host_time_ms = lambda _: 0.0
        monkeypatch.setattr(global_vars, "DECODE_CUDA_GRAPH_MODE", "full_and_piecewise")
        monkeypatch.setattr(global_vars, "CUDAGRAPH_CAPTURE_SIZES", [1, 2, 4, 8, 16, 32])
    return source


def lanes(source):
    return [source.get_replica_scheduler(source._serving_replica_id, lane) for lane in range(4)]


class Trace(pd._PDExecution):
    """Retain engine formations and device drain ownership from real DES events."""

    def __init__(self, source):
        super().__init__(_GlobalScheduler(source, pd._scheduler()))
        self.formations, self.device_ends, self.wave_ends = [], [], []
        self.steps = 0
        self.source = source

    def step(self):
        assert self.queue, "event queue drained with unfinished engine/stage work"
        self.steps += 1
        assert self.steps < 100000, "engine/stage lifecycle failed to drain"
        _, event = heapq.heappop(self.queue)
        self.time = event.time
        lane = None
        if getattr(event, "_cluster_type", None) == ClusterType.PREFILL and isinstance(event, (ReplicaScheduleEvent, BatchStageEndEvent)):
            lane = self.source.get_replica_scheduler(event._replica_id, event._replica_local_id)
        wave_before = lane._dp_wave_running if lane else False
        children = event.handle_event(self.scheduler, self.metrics)
        self.add(children)
        if isinstance(event, ReplicaScheduleEvent) and lane:
            self.formations.extend((event.time, event._replica_local_id, batch._forward_cohort_id,
                                    isinstance(batch, DummyForwardBatch), batch)
                                   for batch in event._batches)
            if wave_before and not lane._dp_wave_running:
                self.wave_ends.append(event.time)
        if isinstance(event, BatchStageEndEvent) and isinstance(event._batch, DummyForwardBatch) and lane:
            self.device_ends.append((event.time, lane._replica_local_id, event._batch.forward_index))
        assert all(engine._dummy_forwards_in_flight >= 0 for engine in lanes(self.source))
        return event, children

    def until(self, condition):
        while not condition():
            self.step()

    def arrival(self, lane_id=0, prompt=32):
        request = Request(self.time, prompt, 2)
        lane = lanes(self.source)[lane_id]
        lane.add_request(request)
        self.add([ReplicaScheduleEvent(self.time, self.source._serving_replica_id, ClusterType.PREFILL, lane_id)])
        return request

    def finish(self):
        self.until(lambda: not self.queue)
        assert all(engine.engine_loop_idle and not engine._dp_wave_running
                   for engine in lanes(self.source))


def test_prefill_cli_override_reaches_role_scheduler_config(monkeypatch, tmp_path):
    from frontier.config import SimulationConfig

    monkeypatch.setattr(sys, "argv", ["frontier", "--sys_arch", "pd-disaggregation",
        "--no-enable_parallel_clusters", "--replica_scheduler_config_type", "vllm_v1",
        "--cluster_config_prefill_cluster_num_replicas", "1",
        "--cluster_config_decode_cluster_num_replicas", "1",
        "--cluster_config_prefill_replica_scheduler_config_max_concurrent_batches", "2",
        "--metrics_config_output_dir", str(tmp_path / "metrics"),
        "--metrics_config_cache_dir", str(tmp_path / "cache")])
    config = SimulationConfig.create_from_cli_args()
    assert config.cluster_config.prefill_replica_scheduler_config_max_concurrent_batches == 2
    roles = config.get_clusters()
    assert resolve_replica_scheduler_config(roles[ClusterType.PREFILL], ClusterType.PREFILL).max_concurrent_batches == 2
    assert resolve_replica_scheduler_config(roles[ClusterType.DECODE], ClusterType.DECODE).max_concurrent_batches is None


@pytest.mark.parametrize("fields", [
    {"enable_chunked_prefill": True}, {"scheduling_policy": "priority"},
    {"enable_prefix_caching": True},
])
def test_prefill_queue_conditions(fields):
    with pytest.raises(NotImplementedError, match="Explicit PREFILL queue capacity requires"):
        _build_scheduler(max_concurrent_batches=2, **{"enable_chunked_prefill": False, **fields})


def test_grouped_prefill_queue_accepts_two_whole_prompts(monkeypatch):
    engines = lanes(cluster(monkeypatch))
    engine = engines[0]
    assert engine._is_grouped_kv_allocation() and engine._max_concurrent_batches == 2
    assert not engine._uses_output_placeholders
    engine._max_num_running_reqs = engine._config.batch_size_cap = 2
    engine._max_num_scheduled_tokens = engine._config.max_tokens_in_batch = 32
    engine.add_request(Request(0, 32, 2))
    engine.add_request(Request(0, 32, 2))
    [first] = engine.on_schedule(0)
    for peer in engines[1:]:
        peer.on_schedule(0)
        peer.on_dummy_forward_end(.01)
        peer.on_schedule(.01)
    [second] = engine.on_schedule(.01)
    assert first.requests != second.requests
    assert first.num_tokens == second.num_tokens == [32]
    assert list(engine._in_flight_batch_ids) == [first.id, second.id]


def test_mixed_cohort_dummy_hosts_block_until_device_end(monkeypatch):
    engines = lanes(cluster(monkeypatch))
    engines[0].add_request(Request(0, 32, 2))
    [real] = engines[0].on_schedule(0)
    assert not isinstance(real, DummyForwardBatch)
    for peer in engines[1:]:
        [dummy] = peer.on_schedule(0)
        assert dummy.forward_index == real._forward_cohort_id
    for peer in engines[1:]:
        assert peer._dummy_forwards_in_flight == 1
        assert peer.on_schedule(.01) == []
        assert peer.on_dummy_forward_end(.03)
        assert peer._last_iteration_end == .03 and peer._dummy_forwards_in_flight == 0


def test_no_profile_matches_original_busy_loop_times(monkeypatch):
    # At the V2 rendezvous, the real lane wakes every peer at time 0 before
    # any attention work. The 1 ms attention of every lane ends at .001;
    # the old order started dummies there and ended their attention at .002.
    # Four dense layers cost 2 ms each and 88 routed layers cost 4 ms each:
    # every forward lasts 360 ms. NIXL posts in the step from .36 to .72
    # and reports in the step from .72 to 1.08. Two decode outputs then
    # complete at 1.44 and 1.80. Exact floats retain the DES addition order.
    source = cluster(monkeypatch, capacity=None)
    execution = Trace(source)
    request = execution.arrival()
    execution.finish()
    assert [(time, lane, ordinal, dummy) for time, lane, ordinal, dummy, _ in execution.formations] == [
        (0.0, 0, 0, False), (0.0, 1, 0, True), (0.0, 2, 0, True), (0.0, 3, 0, True),
    ]
    assert execution.device_ends == [
        (0.36000000000000026, 1, 0), (0.36000000000000026, 2, 0),
        (0.36000000000000026, 3, 0),
    ]
    assert request.prefill_completed_at == 0.36000000000000026
    assert [(time, role, lane) for time, _, role, lane in execution.metrics.outputs] == [
        (0.36000000000000026, ClusterType.PREFILL, 0),
        (1.4399999999999762, ClusterType.DECODE, 0),
        (1.799999999999956, ClusterType.DECODE, 0),
    ]
    assert request.completed and request.completed_at == 1.799999999999956
