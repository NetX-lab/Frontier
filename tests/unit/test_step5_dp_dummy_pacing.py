"""Host release and device drain of native attention-DP dummy forwards.

Costs here are controlled CPU fixtures, not native timing qualification. Event
tests use the existing Step PD lifecycle harness.
"""

import heapq
import logging
import sys
from types import SimpleNamespace

import pytest

from frontier.config import VllmV1SchedulerConfig, global_vars
from frontier.entities import DummyForwardBatch, Request
from frontier.events import kv_cache_transfer_end_event
from frontier.events.batch_stage_end_event import BatchStageEndEvent
from frontier.events.kv_cache_transfer_end_event import KVCacheTransferEndEvent
from frontier.events.replica_schedule_event import ReplicaScheduleEvent
from frontier.scheduler.replica_scheduler.vllm_v1_engine_replica_scheduler import (
    VLLMv1EngineReplicaScheduler,
)
from frontier.scheduler.utils.forward_start_agreement import bind_forward_start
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


CAPTURE_SIZES = [1, 2, 4, 8, 16, 32]


class _ZeroCosts(pd._StageCosts):
    operator_time_ms = 0.0


def cluster(monkeypatch, role=ClusterType.PREFILL, *, async_scheduling=True, agreement=False,
            policy="none", zero_prices=False, role_fields=None, replica=None,
            **scheduler_fields):
    """One Step role cluster of four DP lanes on the PD lifecycle fixture.

    `agreement` selects measured Step role pricing. Both policies enter the room.
    """
    monkeypatch.setattr(global_vars, "DECODE_CUDA_GRAPH_MODE", policy)
    monkeypatch.setattr(global_vars, "CUDAGRAPH_CAPTURE_SIZES", CAPTURE_SIZES)
    config_class = VllmV1SchedulerConfig
    with monkeypatch.context() as patch:
        patch.setattr(pd, "VllmV1SchedulerConfig", lambda **kwargs: config_class(**{
            **kwargs, "enable_chunked_prefill": False, "async_scheduling": async_scheduling,
            **scheduler_fields,
        }))
        if zero_prices:
            patch.setattr(pd, "_StageCosts", _ZeroCosts)
        source = pd._scheduler(role, role_fields=role_fields or {}, replica=replica)
    if agreement:
        predictor = next(iter(source._replica_schedulers.values()))._predictor
        predictor.uses_step5_role_measurement_families = True
    return source


def lanes(source):
    return [source.get_replica_scheduler(source._serving_replica_id, lane) for lane in range(4)]


def host_state(lane):
    return (lane._last_iteration_end, lane._dp_wave_steps, lane._iteration_open,
            lane._host_returns_at, lane._dummy_forwards_in_flight)


def bind(dummies, lane):
    """Agree the graph mode of one cohort's dummy forwards, as their forward start does."""
    bind_forward_start(dummies, group_id=dummies[0].forward_index,
                       request_capacity=lane._config.batch_size_cap,
                       capture_sizes=CAPTURE_SIZES)


class Trace(pd._PDExecution):
    """Run real DES events of one PD pair, or of one MONOLITHIC cluster, and retain host issues and device drains."""

    def __init__(self, source, decode=None):
        self.source = source
        if source._cluster_type == ClusterType.MONOLITHIC:
            self.clusters = {ClusterType.MONOLITHIC: source}
            super().__init__(SimpleNamespace(get_cluster_scheduler=self.clusters.__getitem__))
        else:
            decode = decode or pd._scheduler()
            self.clusters = {ClusterType.PREFILL: source, ClusterType.DECODE: decode}
            super().__init__(_GlobalScheduler(source, decode))
        self.formations, self.device_ends, self.wave_ends = [], [], []
        self.device_starts = {}
        self.steps = 0

    def lanes(self, role=ClusterType.PREFILL):
        return lanes(self.clusters[role])

    def _lane(self, event):
        role = getattr(event, "_cluster_type", None)
        if role in self.clusters and isinstance(event, (ReplicaScheduleEvent, BatchStageEndEvent)):
            return self.clusters[role].get_replica_scheduler(event._replica_id, event._replica_local_id)
        return None

    def step(self):
        assert self.queue, "event queue drained with unfinished engine/stage work"
        self.steps += 1
        assert self.steps < 100000, "engine/stage lifecycle failed to drain"
        _, event = heapq.heappop(self.queue)
        assert event.time >= self.time, "an event was scheduled in the past"
        self.time = event.time
        lane = self._lane(event)
        role = getattr(event, "_cluster_type", None)
        wave_before = lane._dp_wave_running if lane else False
        dummy_end = isinstance(event, BatchStageEndEvent) and isinstance(event._batch, DummyForwardBatch)
        if dummy_end:
            index = event._batch.forward_index
            released = index in lane._released_dummy_parts
            before = host_state(lane)
        children = event.handle_event(self.scheduler, self.metrics)
        self.add(children)
        if isinstance(event, ReplicaScheduleEvent) and lane:
            self.formations.extend(
                (event.time, role, event._replica_local_id, batch.forward_index,
                 isinstance(batch, DummyForwardBatch), batch)
                for batch in event._batches)
            if wave_before and not lane._dp_wave_running:
                self.wave_ends.append((event.time, role))
        if isinstance(event, BatchStageEndEvent) and lane:
            self.device_starts[role, lane._replica_local_id, event._batch.forward_index] = (
                event._batch_stage.scheduled_at)
        if dummy_end:
            self.device_ends.append((event.time, role, lane._replica_local_id, index, released))
            if released:
                # A released part ends no host iteration.
                assert host_state(lane) == before
                assert not any(isinstance(child, ReplicaScheduleEvent) for child in children)
        return event, children

    def until(self, condition):
        while not condition():
            self.step()

    def arrival(self, lane_id=0, prompt=32, decode_tokens=2):
        request = Request(self.time, prompt, decode_tokens)
        source = self.source
        source.get_replica_scheduler(source._serving_replica_id, lane_id).add_request(request)
        self.add([ReplicaScheduleEvent(self.time, source._serving_replica_id, source._cluster_type, lane_id)])
        return request

    def issues(self, role, lane_id):
        return [(time, index, dummy) for time, owner_role, owner, index, dummy, _ in self.formations
                if owner_role == role and owner == lane_id]

    def ends(self, role, lane_id):
        return [(time, index, released) for time, owner_role, owner, index, released in self.device_ends
                if owner_role == role and owner == lane_id]

    def finish(self):
        self.until(lambda: not self.queue)
        for role in self.clusters:
            for engine in self.lanes(role):
                assert engine.engine_loop_idle and not engine._dp_wave_running
                assert engine._forward_issues == {} and engine._released_dummy_parts == {}
                assert engine._dp_dispatch_host_ticks == []
                assert not engine._has_nixl_reads


def read(request_id, transfer_time_ms):
    """A NIXL READ in a lane's lists; tests that use it record its report instead of running it."""
    return SimpleNamespace(batch=SimpleNamespace(requests=[SimpleNamespace(id=request_id)]),
                           transfer_time_ms=transfer_time_ms)


def request_ids(transfer_infos):
    return [request.id for info in transfer_infos for request in info.batch.requests]


def released_cohort(monkeypatch, times=(0, .005, .009, .009)):
    """Four lanes of a running wave issue all-dummy forwards with empty batch queues."""
    engines = lanes(cluster(monkeypatch, agreement=True, policy="full_and_piecewise"))
    for engine in engines:
        engine._dp_wave_running = True
    dummies = []
    for engine, time in zip(engines, times):
        [dummy] = engine.on_schedule(time)
        dummies.append(dummy)
    return engines, dummies


def test_prefill_cli_override_reaches_role_scheduler_config(monkeypatch, tmp_path):
    from frontier.config import SimulationConfig

    monkeypatch.setattr(sys, "argv", ["frontier", "--sys_arch", "pd-disaggregation",
        "--no-enable_parallel_clusters", "--replica_scheduler_config_type", "vllm_v1",
        "--cluster_config_prefill_cluster_num_replicas", "1",
        "--cluster_config_decode_cluster_num_replicas", "1",
        "--cluster_config_prefill_replica_scheduler_config_async_scheduling",
        "--metrics_config_output_dir", str(tmp_path / "metrics"),
        "--metrics_config_cache_dir", str(tmp_path / "cache")])
    config = SimulationConfig.create_from_cli_args()
    assert config.cluster_config.prefill_replica_scheduler_config_async_scheduling is True
    roles = config.get_clusters()
    assert resolve_replica_scheduler_config(roles[ClusterType.PREFILL], ClusterType.PREFILL).async_scheduling is True
    assert resolve_replica_scheduler_config(roles[ClusterType.DECODE], ClusterType.DECODE).async_scheduling is False


@pytest.mark.parametrize("role", [ClusterType.PREFILL, ClusterType.DECODE])
@pytest.mark.parametrize(("base", "role_fields", "expected"), [
    (False, {}, {ClusterType.PREFILL: False, ClusterType.DECODE: False}),
    (True, {}, {ClusterType.PREFILL: True, ClusterType.DECODE: True}),
    (False, {"prefill_replica_scheduler_config_async_scheduling": True},
     {ClusterType.PREFILL: True, ClusterType.DECODE: False}),
    (True, {"decode_replica_scheduler_config_async_scheduling": False},
     {ClusterType.PREFILL: True, ClusterType.DECODE: False}),
])
def test_async_scheduling_reaches_each_role_scheduler(monkeypatch, role, base, role_fields, expected):
    source = cluster(monkeypatch, role, async_scheduling=base, role_fields=role_fields)
    for engine in lanes(source):
        assert engine._max_concurrent_batches == (2 if expected[role] else 1)
        assert engine._uses_output_placeholders == (expected[role] and role == ClusterType.DECODE)


@pytest.mark.parametrize("fields", [
    {"enable_chunked_prefill": True}, {"scheduling_policy": "priority"},
    {"enable_prefix_caching": True},
])
def test_prefill_queue_conditions(fields):
    with pytest.raises(NotImplementedError, match="Async scheduling on PREFILL requires"):
        _build_scheduler(async_scheduling=True, **{"enable_chunked_prefill": False, **fields})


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


@pytest.mark.parametrize("device_end_first", [True, False])
def test_all_dummy_full_cohort_continues_every_host_at_the_latest_issue(monkeypatch, device_end_first):
    # T1 and T3: lanes issue at 0, 5 and 9 ms and every lane continues at 9 ms.
    engines, dummies = released_cohort(monkeypatch)
    assert all(dummy.forward_index == 0 and dummy.issued_with_empty_batch_queue for dummy in dummies)
    for engine in engines:
        assert engine._host_returns_at == .009 and engine._released_dummy_parts == {0: 1}
        assert engine._dummy_forwards_in_flight == 0 and engine._forward_issues == {}
    assert engines[-1].consume_dp_dispatch_host_ticks() == [(lane, .009) for lane in range(4)]
    assert all(engine.consume_dp_dispatch_host_ticks() == [] for engine in engines)
    assert engines[0].on_schedule(.0089) == [] and engines[0]._host_returns_at == .009

    def drain():
        bind(dummies, engines[0])
        before = [host_state(engine) for engine in engines]
        for engine, dummy in zip(engines, dummies):
            assert engine.consume_released_dummy_part(dummy)
            assert not engine.consume_released_dummy_part(dummy)
        assert [host_state(engine) for engine in engines] == before

    if device_end_first:
        drain()
    # The continuation ends the iteration at the wave's first finish check,
    # where no lane is unfinished.
    for engine in engines:
        assert engine.on_schedule(.009) == [] and engine._last_iteration_end == .009
    if not device_end_first:
        drain()
    for engine in engines:
        assert not engine._dp_wave_running and engine._dp_wave_steps == 0
        assert engine.engine_loop_idle and engine._released_dummy_parts == {}
    with pytest.raises(ValueError, match="Unknown DP dummy pass"):
        engines[0].on_dummy_forward_end(.01)


def test_released_dummy_that_ran_without_a_full_graph_stops_the_run(monkeypatch):
    engines, dummies = released_cohort(monkeypatch)
    monkeypatch.setattr(global_vars, "DECODE_CUDA_GRAPH_MODE", "piecewise")
    bind(dummies, engines[0])
    with pytest.raises(ValueError, match="ran in graph mode PIECEWISE"):
        engines[0].consume_released_dummy_part(dummies[0])


@pytest.mark.parametrize("policy", ["piecewise", "none"])
def test_all_dummy_cohort_without_a_full_graph_holds_every_host(monkeypatch, policy):
    # T2.
    engines = lanes(cluster(monkeypatch, agreement=True, policy=policy))
    for engine in engines:
        engine._dp_wave_running = True
        engine.on_schedule(0)
    for engine in engines:
        assert engine._host_returns_at is None and engine._released_dummy_parts == {}
        assert engine._dummy_forwards_in_flight == 1
        assert engine.on_schedule(.01) == []
        assert engine.on_dummy_forward_end(.03) and engine._last_iteration_end == .03


def test_cohort_with_a_real_batch_holds_its_dummy_lanes(monkeypatch):
    # T2.
    engines = lanes(cluster(monkeypatch, agreement=True, policy="full_and_piecewise"))
    engines[0].add_request(Request(0, 32, 2))
    [real] = engines[0].on_schedule(0)
    assert not isinstance(real, DummyForwardBatch) and real.forward_index == 0
    for peer in engines[1:]:
        [dummy] = peer.on_schedule(0)
        assert dummy.forward_index == 0 and dummy.issued_with_empty_batch_queue
    assert all(engine._host_returns_at is None and engine._released_dummy_parts == {} for engine in engines)
    for peer in engines[1:]:
        assert peer.on_schedule(.01) == []
        assert peer.on_dummy_forward_end(.03) and peer._last_iteration_end == .03


def test_dummy_issued_behind_a_real_batch_blocks_without_a_connector_step(monkeypatch):
    # T2 and R3.
    engines = lanes(cluster(monkeypatch, agreement=True, policy="full_and_piecewise"))
    for engine in engines:
        engine.register_nixl_read(read(engine._replica_local_id, 2.0))
    engines[0]._in_flight_batch_ids.append(-1)  # A real batch of the lane is still in flight.
    [behind] = engines[0]._issue_dummy_pass(0)
    assert not behind.issued_with_empty_batch_queue
    assert engines[0]._forward_issues[0].dummy_graph_mode is None
    assert len(engines[0]._nixl_reads_requested) == 1 and engines[0]._nixl_reads_posted == []
    for peer in engines[1:]:
        [dummy] = peer._issue_dummy_pass(0)
        assert dummy.issued_with_empty_batch_queue
        assert len(peer._nixl_reads_requested) == 1 and peer.next_nixl_read_end is None
    assert all(engine._host_returns_at is None and engine._released_dummy_parts == {} for engine in engines)


def test_finish_check_reads_unfinished_requests_at_a_blocking_dummy_issue(monkeypatch):
    # T4, blocking dummy forwards.
    engines = lanes(cluster(monkeypatch, agreement=True))
    for engine in engines:
        engine._dp_wave_running = True
        engine.on_schedule(0)
    request = Request(.001, 32, 2)
    engines[0].add_request(request)
    for engine in engines:
        assert engine._dummy_unfinished_snapshot is False
        assert engine.on_dummy_forward_end(.03) and engine.on_schedule(.03) == []
    assert all(not engine._dp_wave_running and engine._dummy_unfinished_snapshot is None for engine in engines)
    [real] = engines[0].on_schedule(.03)
    assert real.requests == [request] and real.forward_index == 1
    assert all(engine._dp_wave_running for engine in engines)


def test_finish_check_reads_unfinished_requests_at_a_released_dummy_issue(monkeypatch):
    # T4, released dummy forwards: the host returns at 2 ms, after the arrival.
    engines, _ = released_cohort(monkeypatch, times=(0, 0, 0, .002))
    request = Request(.001, 32, 2)
    engines[0].add_request(request)
    for engine in engines:
        assert engine.on_schedule(.002) == []
    assert engines[0].has_unfinished_requests and not engines[0]._unfinished_at_dp_sync
    assert all(not engine._dp_wave_running for engine in engines)
    [real] = engines[0].on_schedule(.002)
    assert real.requests == [request] and real.forward_index == 1
    assert engines[0]._released_dummy_parts == {0: 1}


def test_isolated_prefill_issues_its_wave_tail_before_the_device_runs_it(monkeypatch):
    # T5: queue depth two and a finish check at step 1 and every 16 steps.
    execution = Trace(cluster(monkeypatch, agreement=True, policy="full_and_piecewise"))
    request = execution.arrival()
    execution.finish()
    end = request.prefill_completed_at
    for lane in range(4):
        issues = execution.issues(ClusterType.PREFILL, lane)
        assert issues[0][:2] == (0.0, 0) and issues[0][2] == (lane != 0)
        assert issues[1:] == [(end, index, True) for index in range(1, 16)]
        tail = execution.ends(ClusterType.PREFILL, lane)[-15:]
        assert [index for _, index, _ in tail] == list(range(1, 16))
        assert all(released for _, _, released in tail) and tail[0][0] > end
    assert [time for time, role in execution.wave_ends if role == ClusterType.PREFILL] == [end]


def test_zero_price_prefill_waiting_on_a_kv_transfer_suspends_until_its_release(monkeypatch):
    # T7: the pool of lane 0 holds one prompt; the second waits for the first's KV transfer.
    source = cluster(monkeypatch, agreement=True, policy="full_and_piecewise", zero_prices=True)
    pool = lanes(source)[0]._kv_cache_manager.block_pool
    pool.get_new_blocks(pool.get_num_free_blocks() - 8)
    execution = Trace(source)
    first, second = execution.arrival(), execution.arrival()
    execution.finish()
    assert first.completed and second.completed
    release = first.kv_cache_transfer_end_time
    assert release > 0
    assert execution.issues(ClusterType.PREFILL, 0) == [(0.0, 0, False), (0.0, 1, True), (release, 2, False)] + [
        (release, index, True) for index in range(3, 16)]
    for lane in range(1, 4):
        assert execution.issues(ClusterType.PREFILL, lane) == [(0.0, 0, True), (0.0, 1, True)] + [
            (release, index, True) for index in range(2, 16)]
    [formed] = [row for row in execution.formations
                if row[1] == ClusterType.PREFILL and row[5].requests == [second]]
    assert formed[0] == release


@pytest.mark.parametrize("version", ["v0.28.0", "step-5-preview"])
@pytest.mark.parametrize("depth", [1, 2])
def test_first_zero_output_pop_relative_to_blocking_dummy(monkeypatch, version, depth):
    monkeypatch.setattr(global_vars, "VLLM_VERSION", version)
    lane, *peers = lanes(cluster(monkeypatch, ClusterType.DECODE, async_scheduling=depth == 2))
    transfer = read(91, 0)
    lane.register_nixl_read(transfer)
    [dummy] = lane.on_schedule(1.)
    assert dummy.issued_with_empty_batch_queue and lane._dummy_forwards_in_flight == 1
    if depth == 1:
        assert not lane._engine_batch_queue and lane.consume_found_nixl_reads() == [transfer]
        return
    [finder] = lane._engine_batch_queue
    assert finder.found == [transfer] and not finder.consumed
    assert lane.on_schedule(1.001) == [] and lane.consume_found_nixl_reads() == []
    for peer in peers:
        peer.on_schedule(1.)
        peer.on_dummy_forward_end(1.002)
        peer.on_schedule(1.002)
    lane.on_dummy_forward_end(1.002)
    lane.on_schedule(1.002)
    assert finder.consumed and lane.consume_found_nixl_reads() == [transfer]


def test_zero_span_read_reports_on_the_next_ordinary_output(monkeypatch):
    # With graph mode none no dummy forward is released. The real lane wakes
    # every peer at time 0, before any attention work. Four dense layers cost
    # 2 ms each and 88 routed layers cost 4 ms each: every forward lasts
    # 360 ms. A zero-token worker call submits at .36 and the next polls
    # at .72. The synthetic forward already issued at that instant still drains.
    execution = Trace(cluster(monkeypatch, async_scheduling=False))
    request = execution.arrival()
    execution.finish()
    assert execution.issues(ClusterType.PREFILL, 0) == [(0.0, 0, False)]
    assert [execution.issues(ClusterType.PREFILL, lane) for lane in range(1, 4)] == [[(0.0, 0, True)]] * 3
    assert [execution.ends(ClusterType.PREFILL, lane) for lane in range(1, 4)] == [
        [(.36000000000000026, 0, False)]] * 3
    assert request.prefill_completed_at == .36000000000000026
    assert request.kv_cache_transfer_end_time == pytest.approx(.72)
    assert [(time, role, lane) for time, _, role, lane in execution.metrics.outputs] == [
        (.36000000000000026, ClusterType.PREFILL, 0),
        (1.4399999999999762, ClusterType.DECODE, 0),
        (1.799999999999956, ClusterType.DECODE, 0),
    ]
    assert request.completed and request.completed_at == 1.799999999999956
    assert not any(released for *_, released in execution.device_ends)


@pytest.fixture
def connector_steps(monkeypatch):
    """Record every connector step: time, role, lane, forward index, READs found, and READs posted with their wire ends.

    A connector-only step has no forward index.
    """
    rows = []
    indices, submissions = {}, {}
    cls = VLLMv1EngineReplicaScheduler
    issue, post, poll = cls._issue_connector_outputs, cls._post_nixl_reads, cls._poll_nixl_reads

    def issue_outputs(self, batches, time, *, zero_output):
        indices.update({b.id: b.forward_index for b in batches})
        issue(self, batches, time, zero_output=zero_output)

    def submit(self, output, time):
        submissions[id(output)] = [(rid, time + read.transfer_time_ms * .001)
            for read in output.claimed for rid in request_ids([read])]
        post(self, output, time)

    def find(self, output, time):
        poll(self, output, time)
        rows.append((time, self._cluster_type, self._replica_local_id,
                     indices.get(output.batch_id), request_ids(output.found), submissions.pop(id(output))))

    monkeypatch.setattr(cls, "_issue_connector_outputs", issue_outputs)
    monkeypatch.setattr(cls, "_post_nixl_reads", submit)
    monkeypatch.setattr(cls, "_poll_nixl_reads", find)
    return rows


@pytest.fixture
def reports(monkeypatch):
    """Record the READs each step output reports, instead of completing their transfers."""
    rows = []

    def report_nixl_reads(scheduler, metrics_store, lane, time):
        rows.extend((time, lane._replica_local_id, request_id)
                    for request_id in request_ids(lane.consume_found_nixl_reads()))
        return []

    monkeypatch.setattr(kv_cache_transfer_end_event, "report_nixl_reads", report_nixl_reads)
    return rows


def test_read_whose_wire_ends_during_the_peer_hold_is_found_by_the_next_issue(
        monkeypatch, connector_steps, reports):
    # T8: lane 0 issues at 5 ms. Its peers' hosts are busy until 10 ms, so the
    # forward start holds lane 0's dummy forward until they issue. The READ's
    # wire time ends at 8 ms, during the hold. Both creation orders of the
    # 10 ms passes give one find and one report.
    results = []
    for late_lanes in ((1, 2, 3), (3, 2, 1)):
        del connector_steps[:], reports[:]
        decode = cluster(monkeypatch, ClusterType.DECODE, agreement=True,
                         policy="full_and_piecewise", zero_prices=True)
        execution = Trace(pd._scheduler(ClusterType.PREFILL), decode)
        engines = execution.lanes(ClusterType.DECODE)
        for engine in engines:
            engine._dp_wave_running = True
        engines[0]._nixl_reads_posted = [(.008, read(7, 3.0))]
        for peer in engines[1:]:
            peer._host_returns_at = .010
        replica = decode._serving_replica_id
        execution.add([ReplicaScheduleEvent(.005, replica, ClusterType.DECODE, 0)] + [
            ReplicaScheduleEvent(.010, replica, ClusterType.DECODE, lane) for lane in late_lanes])
        execution.finish()
        finds = [(time, lane, index) for time, role, lane, index, found, _ in connector_steps if found]
        assert finds == [(.010, 0, None)]
        assert reports == [(.010, 0, 7)]
        issues = [execution.issues(ClusterType.DECODE, lane) for lane in range(4)]
        assert issues[0][:2] == [(.005, 0, True), (.010, 1, True)]
        assert all([index for _, index, _ in lane_issues] == list(range(16)) for lane_issues in issues)
        assert [role for _, role in execution.wave_ends] == [ClusterType.DECODE]
        # Equal-time ends of different lanes run in creation order.
        results.append((issues, sorted(execution.device_ends, key=lambda row: (row[2], row[3]))))
    assert results[0] == results[1]


@pytest.fixture
def transfer_ends(monkeypatch):
    """Record the time and requests of every KV transfer end, then run it."""
    rows = []
    original = KVCacheTransferEndEvent.handle_event

    def handle_event(self, scheduler, metrics_store):
        rows.append((self.time, request_ids([self._transfer_info])))
        return original(self, scheduler, metrics_store)

    monkeypatch.setattr(KVCacheTransferEndEvent, "handle_event", handle_event)
    return rows


@pytest.mark.parametrize("zero_prices", [False, True])
def test_read_registered_while_released_decode_dummies_queue_completes_once(
        monkeypatch, connector_steps, transfer_ends, zero_prices):
    # PD/NIXL acceptance: the second request's READ registers after the DECODE
    # wave released its tail, is posted at the lane's next issue, and is found
    # and reported once.
    prefill = cluster(monkeypatch, async_scheduling=False, zero_prices=zero_prices)
    decode = cluster(monkeypatch, ClusterType.DECODE, async_scheduling=False,
                     policy="full_and_piecewise", zero_prices=zero_prices)
    execution = Trace(prefill, decode)
    engines = execution.lanes(ClusterType.DECODE)
    registrations = []
    original = VLLMv1EngineReplicaScheduler.register_nixl_read

    def register_nixl_read(self, transfer_info):
        backlog = any(engine._released_dummy_parts for engine in engines)
        registrations.append((execution.time, self._replica_local_id, request_ids([transfer_info]), backlog))
        original(self, transfer_info)

    monkeypatch.setattr(VLLMv1EngineReplicaScheduler, "register_nixl_read", register_nixl_read)
    first = execution.arrival()
    execution.until(lambda: any(role == ClusterType.DECODE for _, role in execution.wave_ends))
    assert any(engine._released_dummy_parts for engine in engines)
    second = execution.arrival()
    execution.finish()
    assert first.completed and second.completed
    [(registered_at, lane, _, backlog)] = [row for row in registrations if row[2] == [second.id]]
    if not zero_prices:
        # At zero prices the released parts end at the registration instant.
        assert backlog
    steps = [row for row in connector_steps if row[1] == ClusterType.DECODE and row[2] == lane]
    [(post_time, post_index, [(_, wire_end)])] = [
        (time, index, posted) for time, _, _, index, _, posted in steps
        if second.id in dict(posted)]
    # The lane's next issue posts the READ, at its registration.
    assert post_time == registered_at
    assert post_index is None
    [(find_time, find_index)] = [(time, index) for time, _, _, index, found, _ in steps
                                 if second.id in found]
    # The lane's first connector step at or after the wire end finds it.
    assert find_time == min(time for time, *_ in steps if time >= wire_end)
    [transfer_end] = [time for time, ids in transfer_ends if ids == [second.id]]
    assert find_index is None and transfer_end == find_time
    assert any(role == ClusterType.DECODE and not dummy and second in batch.requests and time >= transfer_end
               for time, role, _, _, dummy, batch in execution.formations)
    assert max(time for time, role in execution.wave_ends if role == ClusterType.DECODE) >= transfer_end
    for engine in engines:
        assert not engine._kv_transfer_receiving_request_ids
        assert not engine._kv_transfer_ready_request_ids
        assert not engine._pending_kv_transfer_start_events


def advance(execution, time):
    """Run every event before `time`, then move the harness clock to it."""
    while execution.queue and execution.queue[0][1].time < time:
        execution.step()
    execution.time = max(execution.time, time)


def check_nixl_step_order(execution, requests, claims, connector_steps, reports, transfer_ends, batch_ends):
    """Check the owner and time of every READ claim, post, find and report; return what occurred."""
    decode = ClusterType.DECODE
    issued = {(lane, index): (time, dummy) for time, role, lane, index, dummy, _ in execution.formations
              if role == decode}
    steps = {lane: [(position, row) for position, row in enumerate(connector_steps)
                    if row[1] == decode and row[2] == lane] for lane in range(4)}
    for lane, rows in steps.items():
        times = [row[0] for _, row in rows]
        assert times == sorted(times)
        # Each ordinary forward runs one connector step, in issue order.
        assert [row[3] for _, row in rows if row[3] is not None] == sorted(
            index for (owner, index), (_, dummy) in issued.items() if owner == lane and not dummy)
    seen = set()
    for request in requests:
        [(position, lane, owner, in_flight)] = [
            (position, lane, owner, in_flight) for position, lane, owner, ids, in_flight in claims
            if request.id in ids]
        rows = [row for _, row in steps[lane]]
        positions = [row_position for row_position, _ in steps[lane]]
        [post] = [k for k, row in enumerate(rows) if request.id in dict(row[5])]
        if owner is None:
            assert rows[post][3] is None and positions[post] >= position
            seen.add("empty pass with a batch in flight" if in_flight else "empty pass")
        else:
            assert rows[post][3] == owner
            if rows[post][0] > issued[lane, owner][0]:
                seen.add("batch held before its step")
        wire_end = dict(rows[post][5])[request.id]
        [find] = [k for k, row in enumerate(rows) if request.id in row[4]]
        assert find >= post and rows[find][0] >= wire_end
        assert all(row[0] < wire_end for row in rows[post + 1:find])
        finder = rows[find][3]
        [(report_time, report_lane)] = [(time, lane) for time, lane, request_id in reports
                                        if request_id == request.id]
        assert report_lane == lane
        if finder is None:
            assert report_time >= rows[find][0]
            seen.add("found by a connector-only step")
        elif issued[lane, finder][1]:
            pytest.fail("a synthetic dummy cannot find a READ")
        else:
            assert report_time >= max(time for time, owner, index in batch_ends
                                      if (owner, index) == (lane, finder))
            seen.add("found by a batch")
        assert [time for time, ids in transfer_ends if ids == [request.id]] == [report_time]
    return seen


@pytest.mark.parametrize("first_lane", [0, 1])
def test_nixl_reads_follow_each_lane_step_order(monkeypatch, connector_steps, transfer_ends, first_lane):
    # T10: DECODE lanes on the measured Step path, with a batch queue of two,
    # receive READs while older batches wait at the forward start. Every READ is posted by the step that owns
    # it, found by the lane's first step after its wire end, and reported
    # once by that step's output.
    prefill = cluster(monkeypatch)
    decode = cluster(monkeypatch, ClusterType.DECODE, agreement=True, policy="full_and_piecewise")
    execution = Trace(prefill, decode)
    claims, reports, batch_ends = [], [], []
    claim = VLLMv1EngineReplicaScheduler._issue_connector_outputs

    def claim_nixl_reads(self, batches, time, *, zero_output):
        if self._cluster_type == ClusterType.DECODE and self._nixl_reads_requested:
            claims.append((len(connector_steps), self._replica_local_id,
                           batches[0].forward_index if batches else None,
                           request_ids(self._nixl_reads_requested), bool(self._in_flight_batch_ids)))
        claim(self, batches, time, zero_output=zero_output)

    report = kv_cache_transfer_end_event.report_nixl_reads

    def report_nixl_reads(scheduler, metrics_store, lane, time):
        reports.extend((time, lane._replica_local_id, request_id)
                       for request_id in request_ids(lane._nixl_reads_reported))
        return report(scheduler, metrics_store, lane, time)

    stage_end = BatchStageEndEvent.handle_event

    def handle_event(self, scheduler, metrics_store):
        if self._cluster_type == ClusterType.DECODE:
            batch_ends.append((self.time, self._replica_local_id, self._batch.forward_index))
        return stage_end(self, scheduler, metrics_store)

    monkeypatch.setattr(VLLMv1EngineReplicaScheduler, "_issue_connector_outputs", claim_nixl_reads)
    monkeypatch.setattr(kv_cache_transfer_end_event, "report_nixl_reads", report_nixl_reads)
    monkeypatch.setattr(BatchStageEndEvent, "handle_event", handle_event)
    requests = []
    for time, prefill_lanes, decode_tokens in (
            (0.0, (first_lane, 1 - first_lane), 6), (.4, (2,), 4), (.5, (3,), 5), (.9, (0, 1), 3),
            (2.0, (2, 3), 4), (2.6, (0, 1), 3), (3.2, (2, 3), 5)):
        advance(execution, time)
        requests.extend(execution.arrival(lane, decode_tokens=decode_tokens) for lane in prefill_lanes)
    execution.finish()
    assert all(request.completed for request in requests)
    for engine in execution.lanes(ClusterType.DECODE):
        assert not engine._kv_transfer_receiving_request_ids
        assert not engine._kv_transfer_ready_request_ids
        assert not engine._pending_kv_transfer_start_events
    seen = check_nixl_step_order(execution, requests, claims, connector_steps, reports,
                                 transfer_ends, batch_ends)
    # The staggered trace has both forwarding and zero-token finders. The
    # queued zero-token claim behind an outstanding batch is forced separately
    # in test_worker_submits_polls_and_reports_in_issue_order.
    assert seen >= {"batch held before its step", "found by a batch", "found by a connector-only step"}


def test_decode_preemption_behind_a_released_dummy_tail_drains(monkeypatch):
    # T11: the DECODE lanes released their wave tail, so their devices still
    # run those dummy forwards when the next prefills hand two requests at
    # once to lane 1, whose pool holds both prompts but not their next token.
    # A NIXL READ completes through the lane's engine steps, which the device
    # runs behind the released tail. The lane therefore preempts once the
    # tail has drained; every request finishes, and no batch is ever dropped
    # as stale.
    prefill = cluster(monkeypatch, batch_size_cap=2)
    decode = cluster(monkeypatch, ClusterType.DECODE, policy="full_and_piecewise", batch_size_cap=2)
    execution = Trace(prefill, decode)
    engines = execution.lanes(ClusterType.DECODE)
    preemptions = []
    preempt = VLLMv1EngineReplicaScheduler._preempt_request

    def preempt_request(self, victim, preempted_requests):
        preemptions.append((self._replica_local_id, bool(self._released_dummy_parts)))
        preempt(self, victim, preempted_requests)

    def on_stale_batch_drop(self, batch, time=None):
        raise AssertionError(f"batch {batch.id} dropped as stale")

    monkeypatch.setattr(VLLMv1EngineReplicaScheduler, "_preempt_request", preempt_request)
    monkeypatch.setattr(VLLMv1EngineReplicaScheduler, "on_stale_batch_drop", on_stale_batch_drop)
    requests = [execution.arrival()]
    execution.until(lambda: any(role == ClusterType.DECODE for _, role in execution.wave_ends))
    assert all(engine._released_dummy_parts for engine in engines)
    # Admission checks a request's full length. One block short of two full
    # lengths admits both prompts, and the second request's first new block
    # does not fit.
    full_length = engines[1]._get_grouped_admission_blocks(Request(0.0, 32, 12))
    for engine in engines:
        pool = engine._kv_cache_manager.block_pool
        pool.get_new_blocks(pool.get_num_free_blocks() - (2 * full_length - 1))
    # With equal loads the DECODE load balancer rotates its choice, so lane 1
    # receives the first and the last of these.
    requests.extend(execution.arrival(lane, decode_tokens=12) for lane in (0, 0, 1, 2, 3))
    execution.finish()
    assert all(request.completed for request in requests)
    assert preemptions == [(1, False)]
    for engine in engines:
        assert not engine._running_requests and not engine._waiting_requests
        assert not engine._kv_transfer_receiving_request_ids
        assert not engine._kv_transfer_ready_request_ids
        assert not engine._pending_kv_transfer_start_events


def test_read_reported_at_dummy_issue_joins_after_that_dummy_drains(monkeypatch):
    # T12, limit 1: a DECODE lane decodes one request with lookahead, so its
    # peers issue dummy forwards into mixed FULL cohorts, which keep their
    # hosts waiting for the device end. An ordinary zero-token output polls for the second
    # request. The engine has already issued a dummy by the time the transfer
    # end is applied, so the request joins at that dummy's device end.
    decode_role = ClusterType.DECODE
    prefill = cluster(monkeypatch)
    decode = cluster(monkeypatch, decode_role, agreement=True, policy="full_and_piecewise")
    execution = Trace(prefill, decode)
    first = execution.arrival(decode_tokens=24)
    advance(execution, 6.0)
    assert all(engine.engine_loop_idle and not engine._dp_wave_running for engine in execution.lanes())
    second = execution.arrival(lane_id=1, decode_tokens=2)
    execution.finish()
    rows = [row for row in execution.formations if row[1] == decode_role]
    [real_lane] = {lane for _, _, lane, _, _, batch in rows if first in batch.requests}
    joins = [(time, lane, index) for time, _, lane, index, _, batch in rows if second in batch.requests]
    lane = joins[0][1]
    assert lane != real_lane
    arrived = second.kv_cache_transfer_end_time
    [(index, end)] = [(index, end) for end, index, released in execution.ends(decode_role, lane)
                      if execution.device_starts[decode_role, lane, index] < arrived == end and not released]
    cohort = {owner: batch for _, _, owner, row_index, _, batch in rows if row_index == index}
    assert not isinstance(cohort[real_lane], DummyForwardBatch)
    assert {batch.get_decode_cuda_graph_runtime_mode() for batch in cohort.values()} == {"FULL"}
    assert (end, index + 1, True) in execution.issues(decode_role, lane)
    [(dummy_end, _, _)] = [r for r in execution.ends(decode_role, lane) if r[1] == index + 1]
    assert joins[0] == (dummy_end, lane, index + 2)
    # The real lane issued that ordinal before the transfer ended.
    [(lookahead, _, _)] = [row for row in execution.issues(decode_role, real_lane) if row[1] == index + 1]
    assert lookahead < arrived
    assert {execution.device_starts[decode_role, owner, index + 1] for owner in range(4)} == {end}
    assert first.completed and second.completed


def test_arrival_before_the_device_side_wave_wake_joins_the_first_cohort(monkeypatch):
    # T12, limit 4: the PREFILL lanes released their wave tail and went idle.
    # A request on lane 0 starts the next wave while the tail still runs on
    # the device. Its peers wake only at device-side events: a per-layer sync
    # room of the tail wakes the idle lanes missing from it, so a lane that
    # entered the room first sleeps until a later room or forward-start hold.
    # A request that reaches a sleeping peer is that lane's first forward of
    # the wave. Natively the coordinator wakes every lane at the wave start,
    # and that request waits for the next forward.
    role = ClusterType.PREFILL
    source = cluster(monkeypatch, agreement=True, policy="full_and_piecewise")
    execution = Trace(source)
    engines = execution.lanes()
    execution.arrival()
    execution.until(lambda: any(row_role == role for _, row_role in execution.wave_ends))
    started = execution.time + .1
    advance(execution, started)
    assert all(engine.engine_loop_idle and engine._released_dummy_parts for engine in engines)
    index = engines[0]._batch_creation_counter
    starter = execution.arrival()

    def first_issues():
        return {lane: row for lane in range(4) for row in execution.issues(role, lane) if row[1] == index}

    execution.until(lambda: len(first_issues()) == 3)
    [sleeping] = set(range(4)) - set(first_issues())
    late_arrival = execution.time
    late = execution.arrival(lane_id=sleeping)
    execution.finish()
    issues = first_issues()
    assert issues.pop(0) == (started, index, False)
    assert issues.pop(sleeping) == (late_arrival, index, False)
    assert all(time > started and dummy for time, _, dummy in issues.values())
    assert len({execution.device_starts[role, lane, index] for lane in range(4)}) == 1
    assert starter.is_prefill_complete and late.is_prefill_complete
