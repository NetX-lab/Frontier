"""NIXL READ completion at DECODE engine steps (the engine_step read completion)."""

import logging
from collections import deque
from types import SimpleNamespace

import pytest

from frontier.config import global_vars
from frontier.config.vllm_versions import variant
from frontier.entities.batch import DummyForwardBatch
from frontier.events import replica_stage_schedule_event
from frontier.events.kv_cache_transfer_end_event import KVCacheTransferEndEvent
from frontier.events.kv_cache_transfer_start_event import KVCacheTransferStartEvent
from frontier.events.replica_schedule_event import ReplicaScheduleEvent
from frontier.events.replica_stage_schedule_event import ReplicaStageScheduleEvent
from frontier.scheduler.replica_scheduler.base_replica_scheduler import BaseReplicaScheduler
from frontier.scheduler.replica_scheduler.vllm_v1_dp_dispatch import ForwardIssue
from frontier.scheduler.replica_scheduler.vllm_v1_engine_replica_scheduler import (
    VLLMv1EngineReplicaScheduler,
)
from frontier.scheduler.utils.dp_dummy_forward import launch_forward_connector
from frontier.types import ClusterType


@pytest.fixture(autouse=True)
def nixl_version(monkeypatch):
    monkeypatch.setattr(global_vars, "VLLM_VERSION", "v0.28.0")
    monkeypatch.setattr(global_vars, "KV_CONNECTOR", "nixl")


def _lane(*, depth: int = 1) -> VLLMv1EngineReplicaScheduler:
    """A DECODE lane without DP whose engine has nothing in flight."""
    lane = object.__new__(VLLMv1EngineReplicaScheduler)
    lane._replica_id = 0
    lane._replica_local_id = None
    lane._cluster_type = ClusterType.DECODE
    lane._max_concurrent_batches = depth
    lane._running_requests = []
    lane._request_queue = []
    lane._preempted_requests = []
    lane._waiting_requests = []
    lane._init_nixl_reads()
    lane._uses_output_placeholders = False
    lane._has_engine_batch_queue = True
    lane._runs_dp_dummy_passes = False
    lane._blocking_batch_id = None
    lane._dummy_forwards_in_flight = 0
    lane._waits_at_dp_sync = False
    lane._in_flight_batch_ids = deque()
    lane._engine_batch_queue = deque()
    lane._held_batch_outputs = {}
    lane._num_running_batches = 0
    lane._last_iteration_end = None
    lane._dp_sync_released_lane_ids = []
    lane._popped_output_events = []
    lane._preemption_followup_poll_pending = False
    lane._initialize_dp_dispatch()
    return lane


def _read(request_id: int, transfer_time_ms: float) -> SimpleNamespace:
    return SimpleNamespace(request_id=request_id, transfer_time_ms=transfer_time_ms)


def _batch(batch_id: int) -> SimpleNamespace:
    return SimpleNamespace(id=batch_id)


class _Cluster:
    def __init__(self, lane) -> None:
        self.lane = lane

    def get_replica_scheduler(self, replica_id, replica_local_id):
        assert (replica_id, replica_local_id) == (0, None)
        return self.lane


class _Global:
    def __init__(self, lane) -> None:
        self.cluster = _Cluster(lane)

    def get_cluster_scheduler(self, cluster_type):
        assert cluster_type == ClusterType.DECODE
        return self.cluster


@pytest.fixture
def reported(monkeypatch):
    """Record the transfer ends that the READ reports run, instead of running them."""
    ends = []

    def handle_event(self, scheduler, metrics_store):
        ends.append((self.time, self._transfer_info))
        return [f"arrival-{self._transfer_info.request_id}"]

    monkeypatch.setattr(KVCacheTransferEndEvent, "handle_event", handle_event)
    # The engine forms no batch, so each pass is a connector-only step.
    monkeypatch.setattr(BaseReplicaScheduler, "on_schedule", lambda self, time=0.0: [])
    return ends


def _schedule(lane, time):
    return ReplicaScheduleEvent(time, 0, ClusterType.DECODE, None).handle_event(_Global(lane), None)


def test_only_the_versions_that_have_nixl_report_reads_at_engine_steps():
    assert variant("v0.28.0", "nixl_read_completion") == "engine_step"
    assert variant("step-5-preview", "nixl_read_completion") == "engine_step"
    # v0.10.2 has no NIXL connector, so it names no read completion behavior.
    with pytest.raises(ValueError, match="has no nixl_read_completion behavior"):
        variant("v0.10.2", "nixl_read_completion")


@pytest.mark.parametrize("kv_connector", ["none", "p2p_nccl"])
def test_transfer_of_another_connector_ends_on_the_wire(monkeypatch, kv_connector):
    """The read completion variant acts only with NIXL, which has the READ."""
    monkeypatch.setattr(global_vars, "VLLM_VERSION", "step-5-preview")
    start = KVCacheTransferStartEvent(
        time=1.0,
        source_replica_id=0,
        source_replica_local_id=0,
        target_cluster_type=ClusterType.DECODE,
        batch=SimpleNamespace(id=14, global_id=104, requests=[]),
        source_batch_stage_id=0,
        kv_cache_size_bytes=1024,
        transfer_time_ms=0.5,
        kv_connector=kv_connector,
    )

    [end] = start.handle_event(
        None, SimpleNamespace(on_kv_cache_transfer_start=lambda *_args: None)
    )

    assert isinstance(end, KVCacheTransferEndEvent)
    assert end.time == pytest.approx(1.0005)


@pytest.mark.parametrize("version", ["v0.28.0", "step-5-preview"])
@pytest.mark.parametrize("span_ms", [0, 3])
@pytest.mark.parametrize("wire_ms", [0, 2])
@pytest.mark.parametrize("waits_for_peer", [False, True])
def test_worker_submits_polls_and_reports_in_issue_order(
    monkeypatch, version, span_ms, wire_ms, waits_for_peer,
):
    from frontier.scheduler.utils.dp_dummy_forward import _price_dp_rendezvous
    from tests.unit.test_dsv4_dp_sync import decode_lane

    monkeypatch.setattr(global_vars, "VLLM_VERSION", version)
    lane = _lane(depth=2)
    first, own, later = _read(1, 0), _read(2, wire_ms), _read(3, 0)
    lane._nixl_reads_posted = [(0.104, first)]
    batch = decode_lane(1)
    lane.register_nixl_read(own)
    lane._issue_connector_outputs([batch], .090, zero_output=False)
    lane.register_nixl_read(later)
    lane._issue_connector_outputs([], .095, zero_output=True)
    assert lane.next_nixl_read_end == .104
    output_a, output_b = lane._connector_outputs
    instants = []
    post, poll = lane._post_nixl_reads, lane._poll_nixl_reads
    def submit(output, time):
        instants.append((output.batch_id, 'submit', time))
        post(output, time)
    def find(output, time):
        instants.append((output.batch_id, 'poll', time))
        poll(output, time)
    lane._post_nixl_reads, lane._poll_nixl_reads = submit, find
    cluster = SimpleNamespace(get_replica_scheduler=lambda *_: lane, _sync_kind='decode',
        _cluster_type=ClusterType.DECODE)
    prediction = SimpleNamespace(get_single_layer_pre_dp_time=lambda: 0,
        get_single_layer_attention_scope_time=lambda: 0, forward_preparation_time=2,
        forward_launch_time=span_ms)
    cluster._predictor = SimpleNamespace(predict_stage_execution_time=lambda *_a, **_kw: prediction)
    launch_forward_connector(cluster, 0, 0, 1, batch, .09, 0.)  # later PP ranks do not participate
    assert not instants
    if waits_for_peer:
        room = {'arrival_times': {0: .09, 1: .100}, 'batches': {0: batch, 1: decode_lane(1)}}
        _price_dp_rendezvous(cluster, 0, 0, 0, room)
    else:
        cluster._replica_dp_size = 1
        cluster.get_replica = lambda _: SimpleNamespace(is_moe=True)
        cluster._predictor._num_layers_per_pipeline_stage = 1
        stage = SimpleNamespace(_execution_time_predictor=cluster._predictor)
        ReplicaStageScheduleEvent(.100, 0, 0, ClusterType.DECODE, 0)._schedule_popped_batch(
            None, batch, stage, cluster, 0, None, logging.getLogger(__name__))
    end = .102 + span_ms * .001
    start = .102 if version == 'v0.28.0' else end
    assert [(i, phase) for i, phase, _ in instants] == [
        (batch.id, 'submit'), (batch.id, 'poll'), (None, 'submit'), (None, 'poll')]
    assert [time for _, _, time in instants] == pytest.approx([start, end, end, end])
    assert output_a.entry == pytest.approx(.102)
    expected = ([first] if span_ms else []) + ([own] if wire_ms == 0 or (span_ms and version == 'v0.28.0') else [])
    assert output_a.found == expected and output_b.found == [later]
    if own not in expected:
        assert dict((read.request_id, time) for time, read in lane._nixl_reads_posted)[2] == pytest.approx(start + wire_ms * .001)
    assert lane.consume_found_nixl_reads() == []
    lane._report_nixl_reads_of_batch(batch)
    assert lane.consume_found_nixl_reads() == expected
    assert not output_b.consumed and list(lane._engine_batch_queue) == [output_b]
    assert lane._take_oldest_output(.110)
    assert output_b.consumed and lane.consume_found_nixl_reads() == [later]
    lane._issue_connector_outputs([], .2, zero_output=True)
    if lane._engine_batch_queue:
        assert lane._take_oldest_output(.2)
    assert lane.consume_found_nixl_reads() == [r for r in (first, own) if r not in expected]
    assert not lane.has_unfinished_requests


def test_idle_lane_posts_at_once_and_reports_when_its_wake_up_finds_the_read(reported):
    lane = _lane()
    read = _read(3, 2.5)
    lane.register_nixl_read(read)

    events = _schedule(lane, 4.0)
    assert [(type(event), event.time) for event in events] == [(ReplicaScheduleEvent, 4.0 + 2.5e-3)]
    assert reported == []

    events = _schedule(lane, events[0].time)
    assert events == ["arrival-3"]
    assert reported == [(4.0 + 2.5e-3, read)]
    assert not lane.has_unfinished_requests


def test_lane_waiting_on_a_batch_leaves_the_read_to_its_next_step(reported):
    lane = _lane()
    lane._in_flight_batch_ids.append(9)
    lane._blocking_batch_id = 9
    lane.register_nixl_read(_read(4, 2.0))

    assert _schedule(lane, 4.0) == []
    assert reported == []
    assert lane._nixl_reads_posted == []


def _admit_dummy_forward(lane, time, *, issued_with_empty_batch_queue):
    """Admit one dummy forward to the lane's stage; its device start is recorded, not run."""
    batch = object.__new__(DummyForwardBatch)
    batch.issued_with_empty_batch_queue = issued_with_empty_batch_queue
    return ReplicaStageScheduleEvent(time, 0, 0, ClusterType.DECODE, None)._schedule_popped_batch(
        None, batch, None, _Cluster(lane), 0, None,
        logging.getLogger(__name__),
    )


@pytest.mark.parametrize("empty_queue", [False, True])
def test_dummy_admission_neither_claims_nor_polls(monkeypatch, empty_queue):
    lane = _lane()
    read = _read(6, 0)
    lane.register_nixl_read(read)
    monkeypatch.setattr(replica_stage_schedule_event, "start_dummy_forward", lambda *_: ["dummy-start"])
    assert _admit_dummy_forward(lane, 2., issued_with_empty_batch_queue=empty_queue) == ["dummy-start"]
    assert lane._nixl_reads_requested == [read] and not lane._connector_worker
    assert not lane.consume_found_nixl_reads()


class _Group:
    def __init__(self, lanes) -> None:
        self.lanes = lanes

    def get_replica_scheduler(self, replica_id, replica_local_id):
        return self.lanes[replica_local_id]


def _dp_group(size: int = 2) -> list:
    """DP lanes of one Replica, each just past a dummy pass issued at 1.0.

    The latest cohort waited for unfinished work, and no lane has issued the
    next forward yet.
    """
    lanes = [_lane() for _ in range(size)]
    group = _Group(lanes)
    for lane_id, lane in enumerate(lanes):
        lane._replica_local_id = lane_id
        lane._runs_dp_dummy_passes = True
        lane._replica_config = SimpleNamespace(attn_dp=size)
        lane._cluster_scheduler = group
        lane._dummy_pass_start = 1.0
        lane._latest_cohort_unfinished = True
        lane._batch_creation_counter = 1
    return lanes


def test_dp_group_waiting_only_on_wire_time_suspends_at_the_same_instant():
    first, second = _dp_group()
    first._nixl_reads_posted = [(1.006, _read(1, 6.0))]
    second._nixl_reads_posted = [(1.004, _read(2, 4.0))]
    # A dummy forward that took no time changed nothing the next one could see.
    assert first._suspends_at_zero_time(1.0)
    assert second._suspends_at_zero_time(1.0)
    # One that took time runs the loop on.
    assert not first._suspends_at_zero_time(1.002)
    # A wire time that has ended gives the next connector step a READ to find.
    second._nixl_reads_posted = [(1.0, _read(2, 0.0))]
    assert not second._suspends_at_zero_time(1.0)


def test_dp_group_with_work_for_its_next_forward_does_not_suspend():
    first, second = _dp_group()
    first._nixl_reads_posted = [(1.006, _read(1, 6.0))]
    # The next connector step posts a waiting READ.
    first._nixl_reads_requested = [_read(2, 4.0)]
    assert not first._suspends_at_zero_time(1.0)
    first._nixl_reads_requested = []
    # A peer that already issued the next forward waits for this lane.
    second._forward_issues[1] = ForwardIssue(1.0, None, True)
    assert not first._suspends_at_zero_time(1.0)
    del second._forward_issues[1]
    assert first._suspends_at_zero_time(1.0)
    # A latest cohort with no unfinished lane is released, not waited on.
    first._latest_cohort_unfinished = False
    assert not first._suspends_at_zero_time(1.0)


def test_dp_group_whose_unfinished_work_finished_at_the_same_instant_does_not_suspend():
    # The latest cohort waited for a request that finished at this instant.
    # Nothing would wake a suspended lane, so it issues and reaches the
    # finish check that ends the wave.
    first, second = _dp_group()
    assert not first.has_unfinished_requests and not second.has_unfinished_requests
    assert not first._suspends_at_zero_time(1.0)
    second._waiting_requests = [object()]
    assert first._suspends_at_zero_time(1.0)


@pytest.mark.parametrize('stage_zero_executed',[False,True])
@pytest.mark.parametrize('queued', [False, True])
def test_stale_output_keeps_worker_and_read_order(stage_zero_executed, queued):
    engine = _lane(depth=2)
    a,b = _batch(1),_batch(2)
    read = _read(7,0)
    engine.register_nixl_read(read)
    engine._issue_connector_outputs([a,b],0,zero_output=False)
    if queued:
        engine._in_flight_batch_ids.extend([1,2])
        engine._engine_batch_queue.extend([1,2])
    engine._num_running_batches, engine._blocking_batch_id = 2,1
    if stage_zero_executed:
        engine.on_connector_forward(a,.100,0)
    engine.on_stale_batch_drop(a)
    assert engine._blocking_batch_id is None
    assert list(engine._engine_batch_queue) == list(engine._in_flight_batch_ids) == ([2] if queued else [])
    assert engine.consume_found_nixl_reads() == ([read] if stage_zero_executed else [])
    engine.on_connector_forward(b,.102,0)
    engine._report_nixl_reads_of_batch(b)
    assert engine.consume_found_nixl_reads() == ([] if stage_zero_executed else [read])
    assert not engine._has_nixl_reads


@pytest.mark.parametrize("version", ["v0.28.0", "step-5-preview"])
def test_held_batch_and_later_zero_report_at_separate_engine_pops(monkeypatch, version):
    monkeypatch.setattr(global_vars, "VLLM_VERSION", version)
    lane = _lane(depth=2)
    batch = _batch(7)
    batch.current_execution_requests = []
    lane._num_running_batches = 1
    lane._queue_batch_outputs([batch], .09, zero_output=False)
    read = _read(42, 0)
    lane.register_nixl_read(read)
    lane._queue_batch_outputs([], .095, zero_output=True)
    _, zero = lane._connector_outputs
    assert list(lane._engine_batch_queue) == [batch.id, zero]
    assert list(lane._in_flight_batch_ids) == [batch.id]
    lane.on_connector_forward(batch, .102, .003)
    assert zero.found == [read] and lane._connector_step_has_work(.105)

    def apply(time):
        lane._pop_batch_output(batch)
        return [time]

    lane._waits_at_dp_sync = True
    assert lane.hold_batch_output(apply)
    assert list(lane._unpopped_outputs) == [apply]
    lane._waits_at_dp_sync = False
    assert lane._take_oldest_output(.11)
    assert lane.consume_popped_output_events() == [.11]
    assert not lane._unpopped_outputs and not lane._in_flight_batch_ids
    assert list(lane._engine_batch_queue) == [zero] and not zero.consumed
    assert lane.consume_found_nixl_reads() == []
    assert lane._take_oldest_output(.12)
    assert zero.consumed and lane.consume_found_nixl_reads() == [read]
    assert not lane._connector_step_has_work(.12)


@pytest.mark.parametrize("queued", [False, True])
@pytest.mark.parametrize("stale", [False, True])
def test_real_batch_cleanup_without_a_connector_output(queued, stale):
    lane = _lane()
    batch = _batch(7)
    batch.current_execution_requests = []
    lane._num_running_batches = 1
    lane._blocking_batch_id = batch.id
    if queued:
        lane._engine_batch_queue.append(batch.id)
        lane._in_flight_batch_ids.append(batch.id)
    if stale:
        lane.on_stale_batch_drop(batch)
    else:
        lane._pop_batch_output(batch)
    assert not lane._engine_batch_queue and not lane._in_flight_batch_ids
    assert lane._blocking_batch_id is None and lane._num_running_batches == 0


def test_non_dp_real_admission_uses_only_slots_left_by_zero_futures(monkeypatch):
    lane = _lane(depth=2)
    read = _read(1, 0)
    lane.register_nixl_read(read)
    lane._issue_connector_outputs([], 1., zero_output=True)
    [zero] = lane._engine_batch_queue
    real = _batch(10)
    real.current_execution_requests = []

    def form(scheduler, time):
        assert scheduler._iteration_running_limit == 1
        scheduler._num_running_batches += 1
        return [real]

    monkeypatch.setattr(BaseReplicaScheduler, "on_schedule", form)
    assert lane.on_schedule(1.1) == [real]
    assert zero.consumed and lane.consume_found_nixl_reads() == [read]
    assert list(lane._engine_batch_queue) == list(lane._in_flight_batch_ids) == [real.id]
    lane.on_connector_forward(real, 1.2, 0)

    def apply(time):
        lane._pop_batch_output(real)
        return [time]

    # The device finishes before the next host step after reporting the READ.
    assert lane.hold_batch_output(apply) and not lane._waits_at_dp_sync
    monkeypatch.setattr(BaseReplicaScheduler, "on_schedule", lambda *_: [])
    assert lane.on_schedule(1.3) == []
    assert lane.consume_popped_output_events() == [1.3]
    assert not lane._engine_batch_queue and not lane._unpopped_outputs


def test_stale_drop_floors_worker_time_at_drop_event_only_when_head(monkeypatch):
    """F03 / P2-2: dropping head stale batch floors queued zero-output at drop timestamp; non-head drop does not clamp."""
    monkeypatch.setattr(global_vars, "VLLM_VERSION", "v0.28.0")
    lane = _lane(depth=2)
    stale_batch = _batch(11)
    read = _read(77, 10.0)
    lane.register_nixl_read(read)
    lane._num_running_batches = 1
    lane._queue_batch_outputs([stale_batch], 0.090, zero_output=False)
    lane._queue_batch_outputs([], 0.095, zero_output=True)
    assert lane.next_nixl_read_end is None

    # Drive drop through ReplicaStageScheduleEvent at t = 120 ms.
    stage_scheduler = SimpleNamespace(
        get_queue_batches=lambda: [],
        pop_batch_if_not_busy=lambda: None,
        consume_last_stale_drops=lambda: [stale_batch],
        is_busy=False,
        is_empty=lambda: True,
    )
    lane._replica_stage_schedulers = {0: stage_scheduler}
    lane._allocation_map = {}
    lane._request_queue = []
    cluster_scheduler = SimpleNamespace(
        get_replica_stage_scheduler=lambda *_a: stage_scheduler,
        get_replica_scheduler=lambda *_a: lane,
        on_replica_batch_end=lambda *_a: None,
    )
    global_scheduler = SimpleNamespace(
        get_cluster_scheduler=lambda _role: cluster_scheduler,
    )
    ReplicaStageScheduleEvent(0.120, 0, 0, ClusterType.DECODE, 0).handle_event(
        global_scheduler, None
    )
    # Queued zero-output at 95 ms must execute at max(120 ms, 95 ms) = 120 ms -> wire end 130 ms (not 105 ms).
    assert lane._worker_available == pytest.approx(0.120)
    assert lane.next_nixl_read_end == pytest.approx(0.130)

    # Non-head stale drop (index == 1 behind un-entered index == 0) must not clamp _worker_available.
    lane2 = _lane(depth=3)
    head_batch, tail_batch = _batch(21), _batch(22)
    lane2._num_running_batches = 2
    lane2._queue_batch_outputs([head_batch, tail_batch], 0.090, zero_output=False)
    lane2.on_stale_batch_drop(tail_batch, time=0.120)
    assert lane2._worker_available == pytest.approx(0.0)
    lane2.on_connector_forward(head_batch, 0.100, 0.002)
    assert lane2._worker_available == pytest.approx(0.102)
