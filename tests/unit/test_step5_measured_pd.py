"""CPU PD contract checks; fixture timings are not native qualification."""

from dataclasses import asdict
import json

import pytest

from frontier.config import (
    ClusterConfig, MetricsConfig, SyntheticRequestGeneratorConfig,
    VllmLoadBalancingClusterSchedulerConfig, VllmV1SchedulerConfig,
)
from frontier.config.kv_cache_transfer_config import MeasuredKVCacheTransferConfig
from frontier.entities import Cluster, Request
from frontier.entities.kv_cache_transfer_info import ReplicaTopology
from frontier.kv_cache_transfer import MeasuredKVCacheTransferPredictor
from frontier.kv_cache_transfer.nixl_read_cost import NixlReadCost
from frontier.model_architectures import get_model_architecture_profile
from frontier.scheduler.cluster_scheduler.vllm_load_balancing_cluster_scheduler import (
    VllmLoadBalancingClusterScheduler,
)
from frontier.types import ClusterType
from tests.unit.nixl_handoff import published_transfer, transfer_end_event
from tests.unit.test_step5_pd_placement import _PDExecution, _StageCosts, _scheduler
from tests.unit.test_step5_structural_pd import (
    _GlobalScheduler,
    _Metrics,
    _harness,
    _payload,
    _request_owned_by_prefill,
    _replica_config,
    _start_event,
    capacity,
    simulation_globals,
    step_config,
)


@pytest.mark.parametrize("mode", ["offline", "online"])
def test_step_nixl_cost_shape_uses_computed_frontier_without_changing_outputs(
    monkeypatch, mode,
):
    from frontier.config import global_vars

    monkeypatch.setattr(global_vars, "SIMULATION_MODE", mode)
    source, _, old_scheduler, _ = _harness()
    target_cluster = _scheduler()
    scheduler = _GlobalScheduler(
        old_scheduler.get_cluster_scheduler(ClusterType.PREFILL), target_cluster,
    )
    request = _request_owned_by_prefill(source, 4105)
    execution = _PDExecution(scheduler)
    execution.add(_start_event(request, source).handle_event(scheduler, execution.metrics))
    info = published_transfer(execution.metrics)
    target = target_cluster.get_replica_scheduler(
        info.target_replica_id, info.target_replica_local_id,
    )
    execution.until(lambda: len(execution.metrics.ends) == 1)

    contexts = []
    for step in range(9):
        execution.until(lambda: request.num_emitted_decode_tokens == step + 1)
        _, tokens, context = execution.batches[step]
        contexts.extend(context)
        assert tokens == [1]
        assert request.num_emitted_decode_tokens == step + 1
    execution.drain(ClusterType.DECODE)

    assert contexts == list(range(4104, 4113))
    assert request.completed
    assert request.num_processed_tokens == 4114
    assert info.kv_cache_size_bytes == 103_687_956
    assert source._allocation_map == target._allocation_map == {}
    assert target._scheduled_num_computed_tokens_by_request == {}


NIXL_READ_TABLE = "nixl_read_cost.json"
# A 4105-token prompt whose P computes the 4080-token prefix.
COVERED_READ = {(4105, 4080): 3.5}


def _nixl_read_entry(replica_config, capacity, rows):
    """One schema-2 table entry with `replica_config` on both sides of the READ.

    `rows` maps a prompt length and its computed prefix to an explicit CPU
    contract time in ms, not fitted or native evidence. The bytes are the
    attention family's payload of the prefix.
    """
    topology = asdict(ReplicaTopology.of_replica(replica_config))
    return {
        "model_architecture_profile": get_model_architecture_profile(replica_config.model_config).profile_id,
        "profile_identity": "CPU_CONTRACT_FIXTURE_NOT_NATIVE",
        "source_device": replica_config.device, "target_device": replica_config.device,
        "source_topology": topology, "target_topology": dict(topology),
        "duration_scope": "read_to_gpu_ready",
        "cache_capacity": asdict(capacity),
        "measurements": [{
            "num_prefill_tokens": prompt, "num_computed_tokens": computed,
            "transfer_bytes_per_rank": _payload(replica_config, capacity, computed).transfer_bytes_per_rank,
            "time_ms": time_ms,
        } for (prompt, computed), time_ms in rows.items()],
    }


def _write_nixl_read_table(path, *entries):
    path.write_text(json.dumps({"schema": "nixl_read_cost.v2", "entries": list(entries)}))
    return path


def _measured_predictor(path):
    return MeasuredKVCacheTransferPredictor(MeasuredKVCacheTransferConfig(nixl_read_profile=str(path)))


def _pd_cluster(role, transfer_predictor, *, max_tokens=8192, attn_dp=4):
    generator = SyntheticRequestGeneratorConfig()
    replica_config = _replica_config()
    replica_config.attn_dp = attn_dp
    replica_config.moe_expert_parallel_size = replica_config.attn_tensor_parallel_size * attn_dp
    config = ClusterConfig(
        cluster_type=role, replica_config=replica_config,
        cluster_scheduler_config=VllmLoadBalancingClusterSchedulerConfig(),
        replica_scheduler_config=VllmV1SchedulerConfig(
            num_blocks=0, num_blocks_mode="memory_planner", block_size=16,
            max_model_len=8192, max_tokens_in_batch=max_tokens, batch_size_cap=1,
            enable_chunked_prefill=False, watermark_blocks_fraction=0,
        ),
    )
    cluster = Cluster(config, MetricsConfig(write_metrics=False), generator)
    return VllmLoadBalancingClusterScheduler(
        config=config, cluster=cluster,
        request_generator_config=generator,
        predictor=_StageCosts(replica_config, cluster.replicas),
        kv_cache_transfer_predictor=transfer_predictor,
        available_clusters={ClusterType.PREFILL, ClusterType.DECODE},
    )


def _cluster_entry(cluster, rows):
    """The table entry with `cluster`'s replicas on both sides of the READ."""
    lane = cluster.get_replica_scheduler(cluster._serving_replica_id, 0)
    return _nixl_read_entry(cluster._config.replica_config, lane._kv_cache_capacity, rows)


def _measured_pd(tmp_path, rows=COVERED_READ, *, attn_dp=4, decode_max_tokens=8192):
    """PREFILL and DECODE clusters that price NIXL READs from a table in `tmp_path`."""
    predictor = _measured_predictor(tmp_path / NIXL_READ_TABLE)
    source_cluster = _pd_cluster(ClusterType.PREFILL, predictor, attn_dp=attn_dp)
    target_cluster = _pd_cluster(
        ClusterType.DECODE, predictor, attn_dp=attn_dp, max_tokens=decode_max_tokens,
    )
    _write_nixl_read_table(tmp_path / NIXL_READ_TABLE, _cluster_entry(source_cluster, rows))
    return source_cluster, target_cluster


def _replace_table(monkeypatch, tmp_path, cluster, entry):
    """Make the measured predictor read `entry` from now on."""
    table = NixlReadCost.from_file(
        _write_nixl_read_table(tmp_path / f"changed_{NIXL_READ_TABLE}", entry)
    )
    monkeypatch.setattr(cluster._kv_cache_transfer_predictor, "_get_table", lambda _: table)


def test_measured_nixl_uses_covered_read_cost_and_prompt_tail_in_existing_owners(tmp_path):
    source_cluster, target_cluster = _measured_pd(tmp_path)
    scheduler = _GlobalScheduler(source_cluster, target_cluster)
    source = source_cluster.get_replica_scheduler(source_cluster._serving_replica_id, 0)
    request = Request(0, 4105, 9)
    source.add_request(request)
    from frontier.events.replica_schedule_event import ReplicaScheduleEvent
    execution = _PDExecution(scheduler)
    execution.add([ReplicaScheduleEvent(0.1, source._replica_id, ClusterType.PREFILL, 0)])
    execution.until(lambda: len(execution.batches) == 1)
    prefill = execution.batches[0][0]
    assert prefill.num_tokens == [4080]
    execution.until(lambda: len(execution.metrics.outputs) == 1)
    assert request.num_emitted_decode_tokens == 0
    metrics = execution.metrics
    execution.until(lambda: len(metrics.starts) == 1)
    info = published_transfer(metrics)
    target = target_cluster.get_replica_scheduler(
        info.target_replica_id, info.target_replica_local_id,
    )

    assert info.transfer_time_ms == 3.5
    # 4080 prefix tokens: 32 live SWA pages and 255 sparse/summary pages.
    assert info.kv_cache_size_bytes == 102_203_904
    assert info.target_reserved_common_blocks == 1020
    assert request.id in source._allocation_map
    assert request.num_emitted_decode_tokens == 0
    execution.until(lambda: len(metrics.ends) == 1)
    # The READ holds the request: only the prefill batch ran on the wire.
    assert len(execution.batches) == 1
    assert info.target_ready_time == info.source_release_time == info.transfer_end_time
    assert source._allocation_map == {}
    _, deferred, widths = target._schedule_decode_waiting_requests(16)
    assert deferred == widths == []
    assert request.id in target._kv_transfer_ready_request_ids
    assert request.num_emitted_decode_tokens == 0

    execution.until(lambda: len(execution.batches) == 2)
    first = execution.batches[1][0]
    assert first.num_tokens == [25]
    assert first.num_context_tokens == [4080]
    assert first.request_is_decoding == [False]
    assert first.get_decode_cuda_graph_runtime_mode() == "NONE"
    # The prompt tail resets only its own two new pages in each of the four groups;
    # the 1020 pages the READ fills are not reset.
    assert len(first.cache_block_zeroing.block_ids) == 8
    execution.until(lambda: request.num_emitted_decode_tokens == 1)
    assert request.num_emitted_decode_tokens == 1
    assert request.first_decode_token_completed_at == execution.metrics.outputs[-1][0]
    assert info.to_dict()["num_computed_tokens"] == 4080
    for step in range(8):
        execution.until(lambda: request.num_emitted_decode_tokens == step + 2)
        _, tokens, context = execution.batches[step + 2]
        assert tokens == [1]
        assert context == [4105 + step]
    execution.drain(ClusterType.DECODE)
    assert request.completed and request.num_emitted_decode_tokens == 9
    assert target._allocation_map == {}
    assert target_cluster._load_balancer.request_owners == {}
    assert len(metrics.starts) == len(metrics.ends) == 1


def test_measured_payload_mismatch_unwinds_reservation_and_frontend_owner(tmp_path):
    source_cluster, target_cluster = _measured_pd(tmp_path)
    entry = _cluster_entry(source_cluster, COVERED_READ)
    entry["measurements"][0]["transfer_bytes_per_rank"] += 1
    _write_nixl_read_table(tmp_path / NIXL_READ_TABLE, entry)
    source = source_cluster.get_replica_scheduler(source_cluster._serving_replica_id, 0)
    request = _request_owned_by_prefill(source, 4105)
    metrics = _Metrics()
    with pytest.raises(ValueError, match="payload does not match the reserved prefix"):
        _start_event(request, source).handle_event(_GlobalScheduler(source_cluster, target_cluster), metrics)
    assert source._kv_transfer_start_claimed_request_ids == set()
    assert request.id in source._allocation_map
    assert target_cluster._load_balancer.request_owners == {}
    for lane in target_cluster._replica_schedulers.values():
        assert lane._allocation_map == {}
        assert lane._scheduled_num_computed_tokens_by_request == {}
        assert lane._kv_transfer_receiving_request_ids == set()
    assert metrics.starts == metrics.ends == []


def test_measured_missing_request_coverage_rejects_before_placement(tmp_path):
    source_cluster, target_cluster = _measured_pd(tmp_path, {(4106, 4080): 3.5})
    source = source_cluster.get_replica_scheduler(source_cluster._serving_replica_id, 0)
    request = _request_owned_by_prefill(source, 4105)
    with pytest.raises(ValueError, match="no row for prompt length 4105"):
        _start_event(request, source).handle_event(_GlobalScheduler(source_cluster, target_cluster), _Metrics())
    assert target_cluster._load_balancer.request_owners == {}
    assert source._kv_transfer_start_claimed_request_ids == set()
    assert all(not lane._allocation_map for lane in target_cluster._replica_schedulers.values())


def test_uncovered_first_d_budget_rejects_before_source_claim_or_placement(tmp_path):
    source_cluster, target_cluster = _measured_pd(tmp_path, decode_max_tokens=16)
    source = source_cluster.get_replica_scheduler(source_cluster._serving_replica_id, 0)
    request = _request_owned_by_prefill(source, 4105)
    with pytest.raises(ValueError, match="D token budget"):
        _start_event(request, source).handle_event(_GlobalScheduler(source_cluster, target_cluster), _Metrics())
    assert source._kv_transfer_start_claimed_request_ids == set()
    assert target_cluster._load_balancer.request_owners == {}
    assert all(not lane._allocation_map for lane in target_cluster._replica_schedulers.values())


def test_remote_prefix_uses_existing_allocation_plan_without_a_query(capacity):
    from frontier.kv_cache.base_kv_cache_manager import KVCacheManager

    manager = KVCacheManager(16, 64, False, "sha256", 0, cache_capacity=capacity)
    request = Request(0, 128, 9)
    before = manager.block_pool.get_num_free_blocks()
    with pytest.raises(ValueError, match="positive"):
        manager.allocate_slots(request, 0)
    with pytest.raises(ValueError, match="positive"):
        manager.allocate_slots(request, 0, scheduler_num_computed_tokens=0)
    with pytest.raises(ValueError, match="positive"):
        manager.allocate_slots(request, False, scheduler_num_computed_tokens=112)
    result = manager.allocate_slots(request, 0, scheduler_num_computed_tokens=112)
    assert result is not None
    assert manager.get_num_blocks_for_request(request) == 28
    assert manager.block_pool.get_num_free_blocks() == before - 28
    assert request.num_processed_tokens == request.num_emitted_decode_tokens == 0
    manager.free(request)
    assert manager.block_pool.get_num_free_blocks() == before


def test_analytical_nixl_keeps_the_full_prompt_contract(monkeypatch):
    from tests.unit.structural_pd_harness import (
        _harness as dsa_harness, _request_owned_by_prefill as dsa_request,
        _start_event as dsa_start, bind_dsa_model_fixture,
    )

    bind_dsa_model_fixture(monkeypatch)
    source, target, scheduler, predictor = dsa_harness(dsa_fixture=True)
    request = dsa_request(source, 128)
    end = transfer_end_event(dsa_start(request, source), scheduler, _Metrics())
    info = end._transfer_info
    assert info.nixl_coverage is None
    assert info.source_prompt_common_blocks == info.target_reserved_common_blocks == 2
    assert info.kv_cache_size_bytes == 2 * source._kv_cache_capacity.resident_bytes_per_common_block
    assert info.transfer_time_ms == predictor.get_transfer_time(
        ClusterType.PREFILL, ClusterType.DECODE, None, info.kv_cache_size_bytes,
    )
    end.handle_event(scheduler, _Metrics())
    for step in range(3):
        now = end.time + (step + 1) * 0.01
        [batch] = target.on_schedule(now)
        assert batch.num_tokens == [1]
        assert batch.num_context_tokens == [127 + step]
        batch.on_batch_end(now + 0.005, ClusterType.DECODE)
        target.on_batch_end(batch)
    assert request.completed and request.num_emitted_decode_tokens == 3
    assert source._allocation_map == target._allocation_map == {}


@pytest.mark.parametrize("changed", [False, True])
def test_capacity_retry_rejects_changed_coverage_and_releases_reserved_owners(
    monkeypatch, tmp_path, changed,
):
    source_cluster, target_cluster = _measured_pd(tmp_path)
    scheduler = _GlobalScheduler(source_cluster, target_cluster)
    source = source_cluster.get_replica_scheduler(source_cluster._serving_replica_id, 0)
    target = target_cluster.get_replica_scheduler(target_cluster._serving_replica_id, 0)
    request = _request_owned_by_prefill(source, 4105)
    execution = _PDExecution(scheduler)
    metrics = execution.metrics
    start = _start_event(request, source)
    allocate = target._can_allocate_request
    monkeypatch.setattr(target, "_can_allocate_request", lambda *args, **kwargs: False)
    [wake] = start.handle_event(scheduler, metrics)
    from frontier.events.replica_schedule_event import ReplicaScheduleEvent

    assert isinstance(wake, ReplicaScheduleEvent)
    execution.add([wake])
    monkeypatch.setattr(target, "_can_allocate_request", allocate)
    target._retry_pending_kv_transfer_starts(2)
    [retry] = target.consume_popped_output_events()
    assert target._allocation_map[request.id] == 1020
    assert target._scheduled_num_computed_tokens_by_request[request.id] == 4080
    if not changed:
        execution.add([retry])
        for step in range(9):
            execution.until(lambda: request.num_emitted_decode_tokens == step + 1)
            assert execution.batches[step][1] == [25 if step == 0 else 1]
        execution.drain(ClusterType.DECODE)
        assert request.completed and request.num_emitted_decode_tokens == 9
        assert source._allocation_map == target._allocation_map == {}
        assert target_cluster._load_balancer.request_owners == {}
        assert len(metrics.starts) == len(metrics.ends) == 1
        return
    entry = _cluster_entry(source_cluster, COVERED_READ)
    entry["profile_identity"] = "ANOTHER_CPU_CONTRACT_FIXTURE"
    _replace_table(monkeypatch, tmp_path, source_cluster, entry)
    with pytest.raises(RuntimeError, match="coverage changed during capacity retry"):
        retry.handle_event(scheduler, metrics)
    assert retry._nixl_coverage.num_computed_tokens == 4080
    assert source._kv_transfer_start_claimed_request_ids == set()
    assert request.id in source._pending_kv_transfer_requests
    assert target_cluster._load_balancer.request_owners == {}
    assert target._allocation_map == target._scheduled_num_computed_tokens_by_request == {}
    assert target._kv_transfer_receiving_request_ids == set()
    assert metrics.starts == metrics.ends == []


@pytest.mark.parametrize("mutation,message", [
    ("changed_time", "READ-to-ready duration changed"),
    ("changed_payload", "payload does not match the reserved prefix"),
    ("changed_coverage", "coverage changed during READ"),
    ("missing_coverage", "no row for prompt length 4105"),
    ("wrong_duration", "READ-to-ready duration changed"),
])
def test_measured_completion_failure_releases_transfer_owners_without_ready(
    monkeypatch, tmp_path, mutation, message,
):
    source_cluster, target_cluster = _measured_pd(tmp_path)
    scheduler = _GlobalScheduler(source_cluster, target_cluster)
    source = source_cluster.get_replica_scheduler(source_cluster._serving_replica_id, 0)
    request = _request_owned_by_prefill(source, 4105)
    metrics = _Metrics()
    end = transfer_end_event(_start_event(request, source), scheduler, metrics)
    info = end._transfer_info
    target = target_cluster.get_replica_scheduler(info.target_replica_id, info.target_replica_local_id)
    rows = {"changed_time": {(4105, 4080): 4.5}, "missing_coverage": {(4106, 4080): 3.5}}
    entry = _cluster_entry(source_cluster, rows.get(mutation, COVERED_READ))
    if mutation == "changed_payload":
        entry["measurements"][0]["transfer_bytes_per_rank"] += 1
    elif mutation == "changed_coverage":
        entry["profile_identity"] = "ANOTHER_CPU_CONTRACT_FIXTURE"
    elif mutation == "wrong_duration":
        info.transfer_time_ms += 1
    _replace_table(monkeypatch, tmp_path, source_cluster, entry)
    with pytest.raises((ValueError, RuntimeError), match=message):
        end.handle_event(scheduler, metrics)
    assert source._kv_transfer_start_claimed_request_ids == set()
    assert request.id in source._pending_kv_transfer_requests
    assert request.id in source._allocation_map
    assert target_cluster._load_balancer.request_owners == {}
    assert target._allocation_map == target._scheduled_num_computed_tokens_by_request == {}
    assert target._kv_transfer_receiving_request_ids == target._kv_transfer_ready_request_ids == set()
    assert info.target_ready_time is info.source_release_time is None
    assert len(metrics.starts) == 1 and metrics.ends == []
    assert request.num_emitted_decode_tokens == 0
