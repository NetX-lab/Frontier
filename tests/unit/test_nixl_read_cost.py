"""File-backed measured NIXL READ tables; all timings here are CPU contract fixtures."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import re
from types import SimpleNamespace

import pytest

from frontier.config.kv_cache_transfer_config import MeasuredKVCacheTransferConfig
from frontier.entities import Request
from frontier.entities.batch import DummyForwardBatch
from frontier.kv_cache_transfer.nixl_read_cost import NixlReadCost
from frontier.types import ClusterType
from tests.helpers.provenance_fixtures import stage_existing_test_files
from tests.unit.nixl_handoff import transfer_end_event
from tests.unit.test_step5_measured_pd import (
    NIXL_READ_TABLE, _measured_pd, _measured_predictor, _nixl_read_entry, _write_nixl_read_table,
)
from tests.unit.test_step5_structural_pd import (
    _GlobalScheduler, _Metrics, _replica_config, _start_event, capacity, simulation_globals, step_config,
)

# A 6144-token prompt whose P computes the 6128-token prefix.
FIXTURE_READ = {(6144, 6128): 3.5}
STEP_H200_TABLE = (Path(__file__).resolve().parents[2] / "data/profiling/vllm/step-5-preview/network/"
                   "h200_dgx/stepfun-ai/Step-5-Preview/nixl_read_cost.json")


@pytest.fixture
def entry(step_config, capacity):
    return _nixl_read_entry(step_config, capacity, FIXTURE_READ)


def _write(tmp_path, *entries):
    return _write_nixl_read_table(tmp_path / NIXL_READ_TABLE, *entries)


def _set(entry, keys, value):
    *parents, key = keys
    for parent in parents:
        entry = entry[parent]
    entry[key] = value


def _coverage(costs, replica_config, capacity, *, prompt=6144):
    return costs.get_coverage(
        request=Request(0, prompt, 1024), source_replica_config=replica_config,
        target_replica_config=replica_config, cache_capacity=capacity,
    )


def _topology(attention_dp, device="h800"):
    replica_config = _replica_config()
    replica_config.attn_dp = attention_dp
    replica_config.moe_expert_parallel_size = replica_config.attn_tensor_parallel_size * attention_dp
    replica_config.device = device
    return replica_config


@pytest.mark.parametrize("mode", ["offline", "online"])
def test_file_backed_cost_runs_fixed_request_pd_lifecycle(tmp_path, monkeypatch, mode):
    from frontier.config import global_vars

    monkeypatch.setattr(global_vars, "SIMULATION_MODE", mode)
    source_cluster, target_cluster = _measured_pd(tmp_path, FIXTURE_READ)
    scheduler = _GlobalScheduler(source_cluster, target_cluster)
    source = source_cluster.get_replica_scheduler(source_cluster._serving_replica_id, 0)
    request = Request(0, 6144, 1024)
    source.add_request(request)
    [batch] = source.on_schedule(0.1)
    batch.on_batch_end(0.2, ClusterType.PREFILL)
    source.on_batch_end(batch)
    metrics = _Metrics()
    end = transfer_end_event(_start_event(request, source), scheduler, metrics)
    info = end._transfer_info
    target = target_cluster.get_replica_scheduler(info.target_replica_id, info.target_replica_local_id)
    assert info.transfer_time_ms == 3.5
    # The 6128-token prefix at attention TP8, as the Step H200 READ tables record it.
    assert info.kv_cache_size_bytes == 139_887_104
    assert target.on_schedule(end.time - 0.001) == []
    end.handle_event(scheduler, metrics)

    def advance_idle_lanes(now):
        for lane in target._dp_group():
            if lane is target:
                continue
            for idle_batch in lane.on_schedule(now):
                assert isinstance(idle_batch, DummyForwardBatch)
                lane.on_dummy_forward_end(now + 0.005)

    for output_index in range(1024):
        now = end.time + 0.01 * (output_index + 1)
        advance_idle_lanes(now)
        batches = target.on_schedule(now)
        if not batches:
            assert target._waits_at_dp_sync
            advance_idle_lanes(now)
            batches = target.on_schedule(now)
        [batch] = batches
        assert batch.num_tokens == [16 if output_index == 0 else 1]
        assert batch.num_context_tokens == [6128 if output_index == 0 else 6143 + output_index]
        batch.on_batch_end(now + 0.005, ClusterType.DECODE)
        target.on_batch_end(batch)
        target_cluster.on_replica_batch_end(now + 0.005, info.target_replica_id, info.target_replica_local_id, batch)
    assert request.completed and request.num_emitted_decode_tokens == 1024
    assert request.num_processed_tokens == 7168
    assert source._allocation_map == target._allocation_map == {}
    assert len(metrics.starts) == len(metrics.ends) == 1


@pytest.mark.parametrize("field,value", [
    ("time_ms", 0), ("time_ms", -1), ("time_ms", float("nan")),
    ("time_ms", float("inf")), ("time_ms", True), ("time_ms", "3.5"),
    ("transfer_bytes_per_rank", 0), ("transfer_bytes_per_rank", 1.5),
    ("num_computed_tokens", 6144), ("num_computed_tokens", 6129),
    ("num_computed_tokens", True),
])
def test_bad_measurement_is_rejected_at_load(tmp_path, entry, field, value):
    entry["measurements"][0][field] = value
    with pytest.raises(ValueError, match="Measured NIXL"):
        NixlReadCost.from_file(_write(tmp_path, entry))


@pytest.mark.parametrize("keys,value,message", [
    (("duration_scope",), "network_only", "READ through GPU readiness"),
    (("profile_identity",), "", "requires profile_identity"),
    (("source_device",), "", "requires source_device"),
    (("source_topology", "attention_tp"), 0, "positive integers"),
    (("target_topology", "moe_ep"), True, "positive integers"),
    (("target_topology", "pipeline_stages"), None, "positive integers"),
    (("measurements",), [], "has no measurement rows"),
])
def test_bad_entry_is_rejected_at_load(tmp_path, entry, keys, value, message):
    _set(entry, keys, value)
    with pytest.raises(ValueError, match=message):
        NixlReadCost.from_file(_write(tmp_path, entry))


def test_table_rejects_another_schema_repeats_and_missing_parts(tmp_path, entry):
    path = _write(tmp_path, entry)
    document = json.loads(path.read_text())
    for change, message in (
        ({"schema": "nixl_read_cost.v1"}, "expected 'nixl_read_cost.v2'"),
        ({"entries": []}, "has no entries"),
        ({"entries": [entry, entry]}, "repeats the entry"),
        ({"entries": [{**entry, "measurements": entry["measurements"] * 2}]}, "repeats prompt length 6144"),
    ):
        path.write_text(json.dumps({**document, **change}))
        stage_existing_test_files([path], producer_family="nixl_kv_read", measurement_family="CUDA_EVENT")
        with pytest.raises(ValueError, match=message):
            NixlReadCost.from_file(path)
    del document["entries"][0]["source_topology"]["moe_ep"]
    path.write_text(json.dumps(document))
    stage_existing_test_files([path], producer_family="nixl_kv_read", measurement_family="CUDA_EVENT")
    with pytest.raises(ValueError, match="Incomplete"):
        NixlReadCost.from_file(path)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        NixlReadCost.from_file(tmp_path / "absent.json")


@pytest.mark.parametrize("keys,value", [
    (("model_architecture_profile",), "another_model"),
    (("source_device",), "h200"), (("target_device",), "h200"),
    (("source_topology", "attention_tp"), 4), (("target_topology", "attention_tp"), 4),
    (("source_topology", "attention_dp"), 2), (("target_topology", "attention_dp"), 2),
    (("source_topology", "moe_ep"), 16), (("target_topology", "pipeline_stages"), 2),
])
def test_lookup_requires_the_exact_measured_entry(tmp_path, entry, step_config, capacity, keys, value):
    _set(entry, keys, value)
    costs = NixlReadCost.from_file(_write(tmp_path, entry))
    with pytest.raises(ValueError, match="No measured NIXL entry covers .*Covered entries: "):
        _coverage(costs, step_config, capacity)


@pytest.mark.parametrize("reverse", [False, True])
def test_each_replica_topology_reads_its_own_entry(tmp_path, entry, capacity, reverse):
    entries = []
    for attention_dp, time_ms in ((2, 3.5), (4, 4.5)):
        topology_entry = deepcopy(entry)
        for side in ("source_topology", "target_topology"):
            topology_entry[side].update(attention_dp=attention_dp, moe_ep=8 * attention_dp)
        topology_entry["measurements"][0]["time_ms"] = time_ms
        entries.append(topology_entry)
    costs = NixlReadCost.from_file(_write(tmp_path, *(entries[::-1] if reverse else entries)))
    payload = SimpleNamespace(transfer_bytes_per_rank=entry["measurements"][0]["transfer_bytes_per_rank"])
    for attention_dp, time_ms in ((2, 3.5), (4, 4.5)):
        coverage = _coverage(costs, _topology(attention_dp), capacity)
        assert costs.get_time_ms(coverage=coverage, payload=payload) == time_ms
    with pytest.raises(ValueError) as error:
        _coverage(costs, _topology(8), capacity)
    assert "covers [step5" in str(error.value) and "TP8 DP8 EP64 PP1" in str(error.value)
    covered = str(error.value).split("Covered entries: ")[1]
    assert "source h800 TP8 DP2 EP16 PP1" in covered and "source h800 TP8 DP4 EP32 PP1" in covered


def test_layout_payload_and_scope_remain_bound(tmp_path, entry, step_config, capacity):
    costs = NixlReadCost.from_file(_write(tmp_path, entry))
    coverage = _coverage(costs, step_config, capacity)
    with pytest.raises(ValueError, match=re.escape("no row for prompt length 6145. Covered prompt lengths: [6144]")):
        _coverage(costs, step_config, capacity, prompt=6145)
    with pytest.raises(ValueError, match="No measured NIXL entry covers"):
        _coverage(costs, step_config, replace(capacity, fixed_bytes_per_request_slot=1))
    size = entry["measurements"][0]["transfer_bytes_per_rank"]
    with pytest.raises(ValueError, match="payload"):
        costs.get_time_ms(coverage=coverage, payload=SimpleNamespace(transfer_bytes_per_rank=size + 1))
    with pytest.raises(ValueError, match="belong"):
        costs.get_time_ms(coverage=replace(coverage, profile_identity="another"), payload=SimpleNamespace(transfer_bytes_per_rank=size))
    assert costs.get_time_ms(coverage=coverage, payload=SimpleNamespace(transfer_bytes_per_rank=size)) == 3.5


def test_predictor_resolves_the_table_from_the_prefill_replica_and_loads_it_once(
    tmp_path, monkeypatch, entry, step_config, capacity,
):
    path = tmp_path / "step-5-preview" / "h800_dgx" / step_config.model_config.get_name() / NIXL_READ_TABLE
    path.parent.mkdir(parents=True)
    _write_nixl_read_table(path, entry)
    predictor = _measured_predictor(
        tmp_path / "{VLLM_VERSION}" / "{NETWORK_DEVICE}" / "{MODEL}" / NIXL_READ_TABLE
    )
    load = NixlReadCost.from_file.__func__
    loads = []
    monkeypatch.setattr(
        NixlReadCost, "from_file", classmethod(lambda cls, table: loads.append(table) or load(cls, table)),
    )
    for _ in range(2):
        coverage = predictor.get_measured_nixl_coverage(
            request=Request(0, 6144, 1024), source_replica_config=step_config,
            target_replica_config=step_config, cache_capacity=capacity,
        )
    assert loads == [str(path)]
    assert coverage.num_computed_tokens == 6128


def test_predictor_names_a_missing_table(tmp_path, step_config, capacity):
    predictor = _measured_predictor(tmp_path / NIXL_READ_TABLE)
    with pytest.raises(FileNotFoundError, match=re.escape(f"{tmp_path / NIXL_READ_TABLE} does not exist")):
        predictor.get_measured_nixl_coverage(
            request=Request(0, 6144, 1024), source_replica_config=step_config,
            target_replica_config=step_config, cache_capacity=capacity,
        )


def test_measured_config_reads_nixl_only():
    with pytest.raises(ValueError, match="requires kv_connector='nixl'"):
        MeasuredKVCacheTransferConfig(kv_connector="p2p_nccl")


@pytest.mark.parametrize("reverse", [False, True])
def test_checked_in_h200_table_prices_each_measured_topology(tmp_path, capacity, reverse):
    document = json.loads(STEP_H200_TABLE.read_text())
    if reverse:
        document["entries"].reverse()
    path = tmp_path / NIXL_READ_TABLE
    path.write_text(json.dumps(document))
    stage_existing_test_files([path], producer_family="nixl_kv_read", measurement_family="CUDA_EVENT")
    costs = NixlReadCost.from_file(path)
    # The 6128-token prefix at attention TP8 on both measured topologies.
    payload = SimpleNamespace(transfer_bytes_per_rank=139_887_104)
    for attention_dp, time_ms in ((2, 51.374646939367565), (4, 56.54669704861111)):
        coverage = _coverage(costs, _topology(attention_dp, "h200"), capacity)
        assert coverage.num_computed_tokens == 6128
        assert costs.get_time_ms(coverage=coverage, payload=payload) == time_ms
    with pytest.raises(ValueError, match="No measured NIXL entry covers .*h200 TP8 DP8 EP64 PP1"):
        _coverage(costs, _topology(8, "h200"), capacity)
    with pytest.raises(ValueError, match="No measured NIXL entry covers .*h800 TP8 DP2 EP16 PP1"):
        _coverage(costs, _topology(2), capacity)


def test_checked_in_h200_table_rejects_a_repeated_topology(tmp_path):
    document = json.loads(STEP_H200_TABLE.read_text())
    repeated = deepcopy(document["entries"][0])
    repeated["profile_identity"] += " remeasured"
    repeated["measurements"][0]["time_ms"] *= 2
    document["entries"].append(repeated)
    path = tmp_path / NIXL_READ_TABLE
    path.write_text(json.dumps(document))
    stage_existing_test_files([path], producer_family="nixl_kv_read", measurement_family="CUDA_EVENT")
    with pytest.raises(ValueError, match="repeats the entry .*source h200 TP8 DP2 EP16 PP1"):
        NixlReadCost.from_file(path)
