"""DeepSeek V4 DP synchronization against the native vLLM V2 runner (A13 a, c, d).

The fixture holds the distinct DP synchronization tuples recorded by rank 0 of
every PREFILL and DECODE node of P2-32, P2-64 and P0: the post-all-reduce
vectors, the recording DP rank's request count, its descriptor and
num_tokens_across_dp (built by build_dp_sync_fixture.py under
task_memory/task_2026-10-15_glm53_dsv4_vllm028_h800/h3o_operator_costs/
evidence/routing/).
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from frontier.config import global_vars
from frontier.config.config import SimulationConfig
from frontier.config.model_config import BaseModelConfig
from frontier.entities import Batch, DummyForwardBatch, Request
from frontier.entities.batch import DecodeCudaGraphMetadata, KVBlockTableWrites
from frontier.execution_time_predictor.deepseek_v4 import source_sp_token_widths
from frontier.scheduler.replica_scheduler.vllm_v1_iteration_policy import (
    IterationSchedulingPolicy,
)
from frontier.scheduler.utils.dp_dummy_forward import (
    defer_first_layer,
    resolve_first_layer_inputs,
)
from frontier.config.vllm_versions import (
    UPSTREAM_V2,
    get_vllm_simulator_spec,
    resolve_model_runner,
)
from frontier.scheduler.utils.forward_start_agreement import ForwardDispatch, bind_forward_start
from frontier.types import ClusterType

FIXTURE = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "dsv4_native_dp_sync_rows.json").read_text()
)
NATIVE_ROWS = [dict(zip(FIXTURE["fields"], row)) for row in FIXTURE["rows"]]
TP = 8


V4_PROFILE = SimpleNamespace(profile_id="deepseek_v4")
V4_MODEL = SimpleNamespace(
    is_moe=True, get_model_architecture_profile=lambda: V4_PROFILE,
)


def v4_config():
    return SimpleNamespace(
        replica_config=SimpleNamespace(model_config=V4_MODEL, model_runner=UPSTREAM_V2)
    )


@pytest.fixture
def native_graphs(monkeypatch):
    monkeypatch.setattr(global_vars, "VLLM_VERSION", "v0.28.0")
    monkeypatch.setattr(global_vars, "DECODE_CUDA_GRAPH_MODE", "full_and_piecewise")


def policy(cluster_type=ClusterType.DECODE):
    owner = IterationSchedulingPolicy()
    owner._cluster_type = cluster_type
    owner._max_num_running_reqs = FIXTURE["max_full_num_reqs"]
    owner._cudagraph_capture_sizes = FIXTURE["capture_sizes"]
    owner._replica_config = SimpleNamespace(model_config=V4_MODEL, model_runner=UPSTREAM_V2)
    return owner


def lane_scheduler(owner):
    return SimpleNamespace(get_replica_scheduler=lambda replica_id, lane_id: owner)


def padded_num_reqs(batch):
    metadata = batch.decode_cuda_graph_metadata
    return metadata.padded_decode_batch_size - metadata.original_decode_batch_size + batch.size


class RecordedLane:
    """A DP lane known only through the native all-reduce vectors."""

    def __init__(self, size, metadata):
        self.forward_dispatch = ForwardDispatch(UPSTREAM_V2, "full_and_piecewise", tuple(FIXTURE["capture_sizes"]), FIXTURE["max_full_num_reqs"])
        self.local_forward_metadata = metadata
        self.size = size
        self.decode_cuda_graph_metadata = metadata

    get_decode_cuda_graph_runtime_mode = Batch.get_decode_cuda_graph_runtime_mode


def recorded_lanes(row):
    lanes = {}
    for lane_id, (tokens, desired, uniform) in enumerate(zip(
        row["local_num_tokens"], row["desired_modes"], row["uniform_token_counts"]
    )):
        if lane_id == row["recording_dp_rank"]:
            size = row["recording_num_reqs"]
        else:
            # Only the recording lane's request count is known. A PIECEWISE
            # or eager lane keeps its own count, which the row does not check.
            size = tokens if uniform == 1 else 1
        decode_rows = size if uniform == 1 else 0
        lanes[lane_id] = RecordedLane(size, DecodeCudaGraphMetadata(
            config_mode="full_and_piecewise",
            runtime_mode=FIXTURE["mode_order"][desired],
            is_mixed_batch=uniform == 0,
            original_total_tokens=tokens,
            padded_total_tokens=tokens,
            original_decode_batch_size=decode_rows,
            padded_decode_batch_size=decode_rows,
        ))
    return lanes


def test_fixture_covers_the_three_cases_and_both_roles():
    assert len(NATIVE_ROWS) == 2080
    assert sum(row["forwards"] for row in NATIVE_ROWS) == 245088
    runs = {name.split("/")[0] for name in FIXTURE["source_names"]}
    assert runs == {
        "dsv4-h200-p2-profile-20261025-01",
        "dsv4-h200-p2-64-profile-20261025-01",
        "dsv4-h800-p0-profile-20261024-04",
    }
    assert {name.split("/", 1)[1] for name in FIXTURE["source_names"]} == {
        "decode/dummy", "decode/serving", "prefill/dummy", "prefill/serving",
    }


def test_synchronization_reproduces_every_recorded_descriptor(native_graphs):
    """A13 (a): every serving and dummy forward of the three cases."""
    owner = lane_scheduler(policy())
    mismatches = []
    for index, row in enumerate(NATIVE_ROWS):
        lanes = recorded_lanes(row)
        uniform_lanes = [
            lane for lane, uniform in zip(lanes.values(), row["uniform_token_counts"])
            if uniform == 1
        ]
        assert all(lane.size == lane.decode_cuda_graph_metadata.original_total_tokens
                   for lane in uniform_lanes)
        bind_forward_start(lanes.values(), group_id=0)
        recorder = lanes[row["recording_dp_rank"]]
        widths = [
            lane.decode_cuda_graph_metadata.get_effective_total_tokens_for_compute()
            for lane in lanes.values()
        ]
        # A PIECEWISE descriptor carries no request count: it pads tokens only.
        expected_reqs = row["descriptor_num_reqs"] or row["recording_num_reqs"]
        observed = (
            [lane.get_decode_cuda_graph_runtime_mode() for lane in lanes.values()],
            widths,
            widths[row["recording_dp_rank"]],
            padded_num_reqs(recorder),
        )
        expected = (
            [row["descriptor_mode"]] * len(lanes),
            row["num_tokens_across_dp"],
            row["descriptor_num_tokens"],
            expected_reqs,
        )
        if observed != expected:
            mismatches.append((index, observed, expected))
    assert mismatches == []


def decode_requests(count, context=512):
    requests = [Request(0.0, context, 64) for _ in range(count)]
    for request in requests:
        request._is_prefill_complete = True
        request._num_processed_tokens = context
    return requests


def decode_lane(num_decodes, *, first_tails=0, context=512):
    """A DECODE lane: steady decodes beside one-token first tails.

    A first tail is the prompt's last token, computed on the decode role after
    the KV transfer of the rest of the prompt.
    """
    tails = [Request(0.0, context + 1, 64) for _ in range(first_tails)]
    for request in tails:
        request._is_prefill_complete = True
        request._num_processed_tokens = request.num_prefill_tokens
    requests = tails + decode_requests(num_decodes, context)
    batch = Batch(
        0, requests, [1] * len(requests), is_moe=True,
        num_context_tokens=[context] * len(requests),
        request_is_decoding=[True] * len(requests),
    )
    batch._cluster_type = ClusterType.DECODE
    # Classification reads new-row IDs; group lengths have their own allocator tests.
    batch.kv_block_table_writes = KVBlockTableWrites(
        continuing_entries=(), new_rows=tuple((request.id, ()) for request in tails),
    )
    return batch


def prefill_lane(tokens):
    return Batch(
        0, [Request(0.0, tokens, 64)], [tokens], is_moe=True,
        num_context_tokens=[0], request_is_decoding=[False],
    )


def dummy_lane():
    return DummyForwardBatch(0, 0, 0)


def native_tuples(lanes):
    """The recorded tuples of the forwards whose lanes had these local inputs."""
    key = (
        [lane.decode_cuda_graph_metadata.original_total_tokens for lane in lanes.values()],
        [FIXTURE["mode_order"].index(lane.get_decode_cuda_graph_runtime_mode())
         for lane in lanes.values()],
        [0 if lane.decode_cuda_graph_metadata.is_mixed_batch else 1
         for lane in lanes.values()],
    )
    return [
        row for row in NATIVE_ROWS
        if (row["local_num_tokens"], row["desired_modes"], row["uniform_token_counts"]) == key
    ]


def synchronized_forward(lanes, cluster_type=ClusterType.DECODE):
    owner = policy(cluster_type)
    for lane in lanes.values():
        lane._cluster_type = cluster_type
        lane.decode_cuda_graph_metadata = owner._build_decode_cuda_graph_metadata(lane)
    native = native_tuples(lanes)
    bind_forward_start(lanes.values(), group_id=0)
    for row in native:
        assert [lane.get_decode_cuda_graph_runtime_mode() for lane in lanes.values()] == (
            [row["descriptor_mode"]] * len(lanes)
        )
        assert [lane.get_effective_total_tokens_for_compute(ClusterType.MONOLITHIC)
                for lane in lanes.values()] == row["num_tokens_across_dp"]
    widths = source_sp_token_widths(
        SimpleNamespace(_replica_config=SimpleNamespace(
            attn_dp=len(lanes), attn_tensor_parallel_size=TP,
        )),
        lanes,
    )
    return {
        "modes": [lane.get_decode_cuda_graph_runtime_mode() for lane in lanes.values()],
        "widths": [lane.get_effective_total_tokens_for_compute(ClusterType.MONOLITHIC)
                   for lane in lanes.values()],
        "requests": [padded_num_reqs(lane) for lane in lanes.values()],
        "routed_rows": widths.gathered_tokens,
        "native_tuples": len(native),
    }


# A13 (c): Frontier batches through the local classifier, the synchronization
# and the routed-row count of the V4 source cohort.
FORWARDS = {
    # The tuple of counter row 428: a first tail on lane 0 makes the forward
    # PIECEWISE, so lane 1's steady decodes pad tokens and not requests.
    "row_428": (
        lambda: {0: decode_lane(11, first_tails=1), 1: decode_lane(8)},
        ClusterType.DECODE,
        {"modes": ["PIECEWISE"] * 2, "widths": [16, 16], "requests": [12, 8],
         "routed_rows": 32},
    ),
    "steady_decodes": (
        lambda: {0: decode_lane(12), 1: decode_lane(8)},
        ClusterType.DECODE,
        {"modes": ["FULL"] * 2, "widths": [16, 16], "requests": [16, 16],
         "routed_rows": 32},
    ),
    "first_tail_alone": (
        lambda: {0: decode_lane(0, first_tails=1), 1: dummy_lane()},
        ClusterType.DECODE,
        {"modes": ["PIECEWISE"] * 2, "widths": [1, 1], "requests": [1, 1],
         "routed_rows": 2 * TP},
    ),
    "first_tail_with_decodes": (
        lambda: {0: decode_lane(3, first_tails=1), 1: decode_lane(5)},
        ClusterType.DECODE,
        {"modes": ["PIECEWISE"] * 2, "widths": [8, 8], "requests": [4, 5],
         "routed_rows": 16},
    ),
    "dummy_beside_decodes": (
        lambda: {0: decode_lane(5), 1: dummy_lane()},
        ClusterType.DECODE,
        {"modes": ["FULL"] * 2, "widths": [8, 8], "requests": [8, 8],
         "routed_rows": 16},
    ),
    "all_dummies": (
        lambda: {0: dummy_lane(), 1: dummy_lane()},
        ClusterType.DECODE,
        {"modes": ["FULL"] * 2, "widths": [1, 1], "requests": [1, 1],
         "routed_rows": 2 * TP},
    ),
    "prefill_chunk_beside_dummy": (
        lambda: {0: prefill_lane(6144), 1: dummy_lane()},
        ClusterType.PREFILL,
        {"modes": ["NONE"] * 2, "widths": [6144, 1], "requests": [1, 1],
         "routed_rows": 6144 + TP},
    ),
    "prefill_dummies": (
        lambda: {0: dummy_lane(), 1: dummy_lane()},
        ClusterType.PREFILL,
        {"modes": ["FULL"] * 2, "widths": [1, 1], "requests": [1, 1],
         "routed_rows": 2 * TP},
    ),
    "short_prefill_beside_dummy": (
        lambda: {0: prefill_lane(100), 1: dummy_lane()},
        ClusterType.PREFILL,
        {"modes": ["PIECEWISE"] * 2, "widths": [104, 104], "requests": [1, 1],
         "routed_rows": 208},
    ),
    "four_lanes_unequal_capture_sizes": (
        lambda: {0: decode_lane(3), 1: decode_lane(17), 2: dummy_lane(), 3: decode_lane(40)},
        ClusterType.DECODE,
        {"modes": ["FULL"] * 4, "widths": [40] * 4, "requests": [40] * 4,
         "routed_rows": 160},
    ),
    "four_prefill_lanes_unequal_capture_sizes": (
        lambda: {0: prefill_lane(100), 1: prefill_lane(30), 2: dummy_lane(), 3: dummy_lane()},
        ClusterType.PREFILL,
        {"modes": ["PIECEWISE"] * 4, "widths": [104] * 4, "requests": [1] * 4,
         "routed_rows": 4 * 104},
    ),
    "four_prefill_lanes_one_eager": (
        lambda: {0: prefill_lane(100), 1: prefill_lane(30), 2: dummy_lane(),
                 3: prefill_lane(6144)},
        ClusterType.PREFILL,
        {"modes": ["NONE"] * 4, "widths": [100, 30, 1, 6144], "requests": [1] * 4,
         "routed_rows": 104 + 32 + TP + 6144},
    ),
}


@pytest.mark.parametrize("name", FORWARDS)
def test_frontier_forward_takes_the_native_descriptor(name, native_graphs):
    build, cluster_type, expected = FORWARDS[name]
    result = synchronized_forward(build(), cluster_type)
    assert {key: result[key] for key in expected} == expected


def test_row_428_and_its_steady_decodes_are_recorded_natively(native_graphs):
    """The two decode forwards above match recorded P2-32 serving tuples."""
    for name in ("row_428", "steady_decodes", "first_tail_alone", "all_dummies"):
        build, cluster_type, _ = FORWARDS[name]
        assert synchronized_forward(build(), cluster_type)["native_tuples"] > 0, name


# A13 (d): the first layer of every lane is placed after the DP rendezvous.
def rendezvous_room(lanes, cluster_type=ClusterType.DECODE):
    """`lanes` maps a lane to (batch, entry s, pre-DP ms, attention ms, preparation ms)."""
    costs = {id(batch): spec for batch, *spec in lanes.values()}

    def predict(batch, *args, **kwargs):
        pre_dp, attention, preparation = costs[id(batch)][1:]
        return SimpleNamespace(
            get_single_layer_pre_dp_time=lambda: pre_dp,
            get_single_layer_attention_scope_time=lambda: attention,
            forward_preparation_time=preparation,
            forward_launch_time=0.5,
        )

    scheduler = SimpleNamespace(
        _cluster_type=cluster_type,
        _sync_kind=cluster_type.name.lower(),
        _config=v4_config(),
        _predictor=SimpleNamespace(
            _num_layers_per_pipeline_stage=4, predict_stage_execution_time=predict,
            uses_step5_role_measurement_families=False,
        ),
        get_pipeline_stage_layer_bounds=lambda stage_id, num_layers: (0, num_layers),
    )
    room = {"batches": {}, "arrival_times": {}}
    for lane_id, (batch, entry, *_) in lanes.items():
        defer_first_layer(scheduler, entry, 0, 0, batch, lane_id,
                          prefill=cluster_type == ClusterType.PREFILL)
        room["batches"][lane_id] = batch
        room["arrival_times"][lane_id] = entry
    resolve_first_layer_inputs(scheduler, 0, 0, 0, room)
    return room


@pytest.mark.parametrize("lanes,arrivals", [
    # F009: an early lane's first layer waits for the late peer.
    pytest.param({0: (0.0, 0.0, 10.0, 0.0), 1: (0.100, 0.0, 10.0, 0.0)},
                 [0.110, 0.110], id="peer_wait"),
    # Each lane prepares its inputs after the rendezvous.
    pytest.param({0: (0.0, 0.0, 10.0, 2.0), 1: (0.100, 0.0, 10.0, 1.0)},
                 [0.112, 0.111], id="preparation"),
    # F017: 30 ms zeroing from stage start is hidden by the wait (110 ms, not 140 ms).
    pytest.param({0: (0.0, 30.0, 10.0, 0.0), 1: (0.100, 0.0, 10.0, 0.0)},
                 [0.110, 0.110], id="zeroing_hidden"),
    # With no peer wait the zeroing is still paid; a lane without new blocks is not.
    pytest.param({0: (0.0, 30.0, 10.0, 0.0), 1: (0.0, 0.0, 10.0, 0.0)},
                 [0.040, 0.010], id="zeroing_paid"),
    # Zeroing partly hidden by the wait.
    pytest.param({0: (0.0, 120.0, 10.0, 0.0), 1: (0.100, 0.0, 10.0, 0.0)},
                 [0.130, 0.110], id="zeroing_partly_hidden"),
])
def test_first_layer_starts_after_the_dp_rendezvous(lanes, arrivals):
    batches = {0: decode_lane(4), 1: decode_lane(2)}
    room = rendezvous_room({
        lane_id: (batches[lane_id], *spec) for lane_id, spec in lanes.items()
    })
    assert [room["arrival_times"][lane_id] for lane_id in (0, 1)] == pytest.approx(arrivals)
    rendezvous = max(entry for entry, *_ in lanes.values())
    for lane_id, (_, _, _, preparation) in lanes.items():
        batch = batches[lane_id]
        assert batch._forward_launch_start_time == pytest.approx(
            rendezvous + preparation * 1e-3
        )
        assert batch._forward_launch_time == pytest.approx(0.5e-3)
        assert not batch._first_layer_pricing_deferred


def test_real_lane_zeroing_beside_dummy_lanes():
    real, dummy, idle = decode_lane(4), dummy_lane(), dummy_lane()
    room = rendezvous_room({
        0: (real, 0.0, 80.0, 10.0, 0.0),
        1: (dummy, 0.050, 0.0, 3.0, 0.0),
        2: (idle, 0.020, 0.0, 3.0, 0.0),
    })
    # The rendezvous is the latest entry, 50 ms; the real lane's zeroing ends at 80 ms.
    assert [room["arrival_times"][lane] for lane in (0, 1, 2)] == pytest.approx(
        [0.090, 0.053, 0.053]
    )
    assert dummy.requests == [] and idle.requests == []


def test_only_real_prefill_lanes_extend_the_prefill_ledger():
    real, dummy = prefill_lane(6144), dummy_lane()
    real._prefill_model_execution_components_ms_by_stage = {0: []}
    rendezvous_room(
        {0: (real, 0.0, 30.0, 40.0, 0.0), 1: (dummy, 0.010, 0.0, 3.0, 0.0)},
        ClusterType.PREFILL,
    )
    # Each first-layer component is charged once: zeroing, then attention.
    assert real._prefill_model_execution_components_ms_by_stage == {0: [30.0, 40.0]}
    assert not hasattr(dummy, "_prefill_model_execution_components_ms_by_stage")


@pytest.mark.parametrize("model_name", [
    "deepseek-ai/DeepSeek-V4-Flash", "stepfun-ai/Step-5-Preview",
])
@pytest.mark.parametrize("version", ["v0.10.2", "v0.28.0", "step-5-preview"])
@pytest.mark.parametrize("preps,launches,attention,layers,v2_end,v1_end", [
    ((2, 1), (4, 0), 10, 4, .112, .111),  # device arrivals bind
    ((0, 2), (10, 1), 0, 1, .110, .112),  # V2 crossed maxima: not .112; V1 syncs at .102
    ((0, 2), (1, 10), 0, 1, .112, .112),  # same lane has both maxima
])
def test_lanes_keep_their_own_launch_start_through_the_room(monkeypatch, model_name, version,
                                                            preps, launches, attention, layers,
                                                            v2_end, v1_end):
    """V2 prepares after the DP rendezvous; V1 prepares before the DP rendezvous (F01)."""
    from frontier.scheduler.cluster_scheduler.round_robin_cluster_scheduler import (
        RoundRobinClusterScheduler,
    )
    from frontier.scheduler.utils.forward_sync_state import ForwardSyncState
    from frontier.scheduler.utils.sync_state import initialize_sync_waiting_rooms

    monkeypatch.setattr(global_vars, "DECODE_CUDA_GRAPH_MODE", "none")
    monkeypatch.setattr(global_vars, "VLLM_VERSION", version)
    vllm_spec = get_vllm_simulator_spec(version)
    real, dummy = decode_lane(4), dummy_lane()
    costs = {id(b): (0., attention, p, duration) for b, p, duration in zip((real, dummy), preps, launches)}

    def predict(batch, *args, **kwargs):
        pre_dp, attention, preparation, launch = costs[id(batch)]
        return SimpleNamespace(
            get_single_layer_pre_dp_time=lambda: pre_dp,
            get_single_layer_attention_scope_time=lambda: attention,
            forward_preparation_time=preparation,
            forward_launch_time=launch,
        )

    scheduler = object.__new__(RoundRobinClusterScheduler)
    scheduler._cluster_type = ClusterType.DECODE
    scheduler._vllm_spec = vllm_spec
    replica = SimpleNamespace(model_config=BaseModelConfig.create_from_name(model_name),
                              device_config=SimpleNamespace(gpu_platform="cuda"), num_pipeline_stages=1)
    runner = resolve_model_runner(vllm_spec, replica)
    replica.model_runner = runner
    scheduler._config = SimpleNamespace(vllm_version=version, replica_config=replica)
    if vllm_spec.uses_forward_start_agreement:
        dispatch = ForwardDispatch(runner, "none", (), 16)
        for batch in (real, dummy):
            batch.decode_cuda_graph_metadata = dispatch.snapshot(batch)
    initialize_sync_waiting_rooms(scheduler)
    scheduler._forward_sync_state = ForwardSyncState()
    scheduler._replica_dp_size = 2
    scheduler._predictor = SimpleNamespace(
        _num_layers_per_pipeline_stage=layers, predict_stage_execution_time=predict,
        uses_step5_role_measurement_families=False,
    )
    scheduler._uses_shared_decode_layer_path = lambda *_: True
    scheduler._replica_schedulers = {
        (0, 0): SimpleNamespace(engine_loop_idle=False),
        (0, 1): SimpleNamespace(engine_loop_idle=False),
    }
    waves = []
    scheduler._on_decode_ep_wave_ready = lambda **kwargs: waves.append(kwargs["time"]) or []
    entries = {0: (real, 0.0), 1: (dummy, 0.100)}
    for lane_id, (batch, entry) in entries.items():
        batch.set_global_id(lane_id)
        batch._forward_cohort_id = 0
        batch._forward_cohort_provisional_id = 0
        (event,) = defer_first_layer(scheduler, entry, 0, 0, batch, lane_id, prefill=False)
        assert event.time == entry
    for lane_id, (batch, entry) in entries.items():
        scheduler.on_decode_sync(entry, 0, 0, batch, lane_id, "pre_moe", 0, 0.0)
    expected_v1_rendezvous = max(0.0 + preps[0] / 1000, 0.1 + preps[1] / 1000)
    for batch, prep in zip((real, dummy), preps):
        assert (batch.forward_start_descriptor is None) == (not vllm_spec.uses_forward_start_agreement)
        if runner.name == "V2":
            assert batch._forward_launch_start_time == pytest.approx(.1 + prep / 1000)
        else:
            assert batch._forward_launch_start_time == pytest.approx(expected_v1_rendezvous)
    assert waves == [pytest.approx(v2_end if runner.name == "V2" else v1_end)]


@pytest.mark.parametrize("runner_name,expected_launch,expected_arrivals", [
    ("V1", [0.020, 0.020], [0.027, 0.023]),
    ("V2", [0.030, 0.011], [0.032, 0.014]),
])
def test_dp_rendezvous_discriminates_v1_pre_vs_v2_post_preparation_with_retention(
    runner_name, expected_launch, expected_arrivals
):
    """P1-1: V1 prepares before rendezvous while V2 prepares after, with single-call retention."""
    from frontier.attention.gdn.config import LayerAttentionSpec
    from frontier.config.vllm_versions import ModelRunner
    from frontier.entities import ExecutionTime
    from frontier.profiling.other_overhead.engine_step_ops.schema import ZERO_SCOPE
    from frontier.scheduler.utils.collective_timing import (
        pop_stage_attention_timings,
        predict_and_record_stage_attention_layer,
    )
    from tests.unit.test_stage_attention_retention import _make_disagg_predictor

    predictor = _make_disagg_predictor("Qwen3-30B-A3B-tiny", role=ClusterType.DECODE, num_pipeline_stages=1)
    predictor._num_layers_per_pipeline_stage = 2
    predictor._model_config.get_layer_attention_spec = lambda lid: LayerAttentionSpec(
        lid, "deepseek_v4_attention", "deepseek_v4_attention"
    )
    calls = []
    lane_specs = {
        0: (25.0, 2.0, 20.0),  # pre_dp_ms, attn_ms, prep_ms
        1: (0.0, 3.0, 1.0),
    }

    def price(_predict, batch, _stage, _role, layer_id, *args, include_stage_owned):
        lane_idx = batch.global_id
        calls.append((lane_idx, layer_id, include_stage_owned))
        pre_dp, attn, prep = lane_specs[lane_idx]
        et = ExecutionTime(
            num_layers_per_pipeline_stage=1,
            attention_rope_execution_time=0.0,
            attention_kv_cache_save_execution_time=0.0,
            attention_decode_execution_time=0.0,
            attention_prefill_execution_time=0.0,
            attention_layer_pre_proj_execution_time=0.0,
            attention_layer_post_proj_execution_time=0.0,
            mlp_layer_up_proj_execution_time=0.0,
            mlp_layer_down_proj_execution_time=0.0,
            mlp_layer_act_execution_time=0.0,
            attn_norm_time=0.0,
            mlp_norm_time=0.0,
            add_time=0.0,
            tensor_parallel_communication_time=0.0,
            pipeline_parallel_communication_time=0.0,
            expert_parallel_communication_time=0.0,
            moe_gating_time=0.0,
            moe_shuffling_time=0.0,
            schedule_time=0.0,
            sampler_e2e_time=0.0,
            prepare_inputs_e2e_time=prep,
            process_model_outputs_time=0.0,
            ray_comm_time=0.0,
            forward_launch_time=0.0,
            is_moe=True,
            global_layer_id=layer_id,
            attention_family_id="deepseek_v4_attention",
            attention_variant_id="deepseek_v4_attention",
            op_times={ZERO_SCOPE: pre_dp},
        )
        et._dsv4_attention_schedule = SimpleNamespace(elapsed_ms=attn)
        return et

    predictor._predict_layer_with_kernel_gap = price
    runner = ModelRunner(runner_name, "no_prefilling_row" if runner_name == "V2" else "query_length")
    scheduler = SimpleNamespace(
        _cluster_type=ClusterType.DECODE,
        _sync_kind="decode",
        _config=SimpleNamespace(
            replica_config=SimpleNamespace(model_config=V4_MODEL, model_runner=runner)
        ),
        _predictor=predictor,
        get_pipeline_stage_layer_bounds=lambda stage_id, num_layers: (0, num_layers),
    )
    batches = {0: decode_lane(4), 1: decode_lane(2)}
    batches[0].set_global_id(0)
    batches[1].set_global_id(1)
    room = {"batches": batches, "arrival_times": {0: 0.0, 1: 0.010}, "provisional_cohort_id": 7}
    for lane_id, entry in ((0, 0.0), (1, 0.010)):
        defer_first_layer(scheduler, entry, 0, 0, batches[lane_id], lane_id, prefill=False)
    resolve_first_layer_inputs(scheduler, 0, 0, 0, room)

    assert [batches[0]._forward_launch_start_time, batches[1]._forward_launch_start_time] == pytest.approx(expected_launch)
    assert [room["arrival_times"][0], room["arrival_times"][1]] == pytest.approx(expected_arrivals)
    # Single prediction per lane at layer 0, retained for stage-end assembly, then completed with layer 1.
    assert calls == [(0, 0, True), (1, 0, True)]
    for lane_id in (0, 1):
        retained_map = getattr(batches[lane_id], "_stage_attention_layer_timings_by_stage", None)
        assert retained_map is not None and 0 in retained_map and 0 in retained_map[0]
        assert retained_map[0][0].global_layer_ids == (0,)
        predict_and_record_stage_attention_layer(
            predictor, batches[lane_id], 0, ClusterType.DECODE,
            layer_id=1, stage_layer_start=0, stage_num_layers=2,
        )
        retained = pop_stage_attention_timings(
            batches[lane_id], 0, stage_layer_start=0, stage_num_layers=2
        )
        assert retained is not None and len(retained) == 2
        assert [layer.global_layer_ids for layer in retained] == [(0,), (1,)]
        assert not hasattr(batches[lane_id], "_stage_attention_layer_timings_by_stage")
    assert calls == [(0, 0, True), (1, 0, True), (0, 1, False), (1, 1, False)]


def validation_owner(model_name, *, spec_decode=False):
    model_config = BaseModelConfig.create_from_name(model_name)
    replica_config = SimpleNamespace(
        speculative_decoding_config=SimpleNamespace(enabled=spec_decode),
    )
    return SimpleNamespace(
        decode_cuda_graph_mode="full_and_piecewise",
        cudagraph_capture_sizes=None,
        allow_spec_decode_cuda_graph_diagnostic=False,
        use_cuda_graph=False,
        sys_arch="pd-disaggregation",
        cluster_config=SimpleNamespace(replica_config=replica_config),
        _get_model_config_for_is_moe=lambda: model_config,
    )


def test_v4_full_and_piecewise_rejects_speculative_decoding():
    with pytest.raises(ValueError, match="speculative decoding is not supported"):
        SimulationConfig._validate_cuda_graph_config(
            validation_owner("deepseek-ai/DeepSeek-V4-Flash", spec_decode=True)
        )


def test_full_and_piecewise_configuration_accepts_v4():
    SimulationConfig._validate_cuda_graph_config(
        validation_owner("deepseek-ai/DeepSeek-V4-Flash")
    )
