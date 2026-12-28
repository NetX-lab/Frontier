"""Section 8 regressions for measured Step PREFILL operator-family selection."""

from functools import partial
from types import SimpleNamespace

import pytest

from tests.unit.predictor_cache_fixtures import trained_costs

from frontier.config import (
    RandomForrestExecutionTimePredictorConfig,
    ReplicaConfig,
    VllmV1SchedulerConfig,
    global_vars,
)
from frontier.entities import Batch, DummyForwardBatch, EPBatchGroup, Request
from frontier.execution_time_predictor.base_execution_time_predictor import (
    BaseExecutionTimePredictor,
)
from frontier.execution_time_predictor.dsv4_measurement import dsv4_measurement_type
from frontier.moe_ep_workload import materialize_layer_ep_workload
from frontier.scheduler.utils.batch_builders import build_ep_lane_batch
from frontier.scheduler.utils.forward_start_agreement import bind_forward_start
from frontier.types import ClusterType, MeasurementType
from test_measurement_family_selector import _make_predictor


@pytest.fixture(autouse=True)
def _runtime_config(monkeypatch):
    for name, value in (
        ("VLLM_VERSION", "step-5-preview"),
        ("SYS_ARCH", "pd-disaggregation"),
        ("SIMULATION_MODE", "online"),
        ("USE_CUDA_GRAPH", False),
        ("DECODE_CUDA_GRAPH_MODE", "full_and_piecewise"),
        ("CUDAGRAPH_CAPTURE_SIZES", [1, 2, 4, 8]),
    ):
        monkeypatch.setattr(global_vars, name, value)


def _predictor(*, role=ClusterType.PREFILL, step=True, synthetic=False,
               two_stream=False):
    # Keep the production capability calculation and graph-mode reader. Training
    # is unnecessary at the existing selector seam, so use the base constructor.
    predictor = _make_predictor(
        role, runtime_mode=None, two_stream_eager_pricing=two_stream,
    )
    replica = ReplicaConfig(
        model_name="stepfun-ai/Step-5-Preview" if step else "meta-llama/Llama-2-7b-hf",
        device="h200", network_device="h200_dgx",
        attn_tensor_parallel_size=8, attn_dp=4 if step else 1,
        moe_tensor_parallel_size=1, moe_expert_parallel_size=32 if step else 1,
        attention_backend="STEP5_DSA" if step else "FLASH_ATTN", kv_cache_dtype="bfloat16",
    )
    BaseExecutionTimePredictor.__init__(
        predictor,
        RandomForrestExecutionTimePredictorConfig(enable_dummy_mode=synthetic),
        replica,
        VllmV1SchedulerConfig(block_size=16, max_model_len=8192, batch_size_cap=4),
        SimpleNamespace(cache_dir="/data/ycfeng/tmp"),
    )
    predictor._dsv4_measurement_type = dsv4_measurement_type(predictor._model_config)
    assert predictor.uses_step5_role_measurement_families is (step and not synthetic)
    return predictor


def _prefill(query_tokens, context_tokens=0):
    request = Request(
        arrived_at=0.0, num_prefill_tokens=query_tokens + context_tokens,
        num_decode_tokens=1, num_processed_tokens=context_tokens,
    )
    return Batch(
        replica_id=0, requests=[request], num_tokens=[query_tokens], is_moe=True,
        request_is_decoding=[False], num_context_tokens=[context_tokens],
    )


def _bound_dummy(real=None):
    batches = [DummyForwardBatch(0, 0, 1) for _ in range(4)]
    dummy = batches[0]
    if real is not None:
        batches[-1] = real
    bind_forward_start(batches, group_id=1, request_capacity=4, capture_sizes=global_vars.get_cudagraph_capture_sizes())
    assert dummy.requests == [] and dummy.num_tokens == [1]
    return dummy


def _ep_query(source, ep_id=0):
    workload = materialize_layer_ep_workload(
        routing_ratios={0: 1.0, 1: 1.0, 2: 0.0, 3: 0.0},
        target_replica_id=0, global_layer_id=3,
        routing_token_count=source.get_effective_total_tokens_for_compute(ClusterType.PREFILL),
        router_topk=2, total_expert_num=4, moe_expert_parallel_size=2,
        expert_to_ep={0: 0, 1: 0, 2: 1, 3: 1},
    )
    lane = build_ep_lane_batch(
        source_batch=source, layer_id=3, ep_id=ep_id, layer_workload=workload,
        create_batch_group=partial(EPBatchGroup, cluster_type=ClusterType.PREFILL, is_moe=True),
        cluster_type=ClusterType.PREFILL,
    )
    assert lane.source_batches == [source]
    assert lane.get_decode_cuda_graph_runtime_mode() == "NONE"
    assert (lane.total_num_tokens == 0) is (ep_id == 1)
    return lane


@pytest.mark.parametrize("policy,mode", [
    ("full_and_piecewise", "FULL"), ("piecewise", "PIECEWISE"),
])
@pytest.mark.parametrize("scope", ["forward", "ep_routed", "ep_empty"])
def test_measured_prefill_dummy_selects_bound_graph_family(monkeypatch, policy, mode, scope):
    monkeypatch.setattr(global_vars, "DECODE_CUDA_GRAPH_MODE", policy)
    predictor = _predictor()
    dummy = _bound_dummy()
    assert dummy.forward_start_descriptor.graph_mode == mode
    assert dummy.forward_start_descriptor.num_tokens == 1
    query = dummy if scope == "forward" else _ep_query(dummy, ep_id=int(scope == "ep_empty"))

    assert predictor._select_measurement_type_for_batch(query) == MeasurementType.KERNEL_ONLY
    _load_family_views(predictor)
    assert predictor._activate_measurement_type_for_batch(query) == MeasurementType.KERNEL_ONLY
    assert predictor._step_measurement_type == MeasurementType.KERNEL_ONLY
    assert predictor._operator_costs._predictions is predictor._operator_costs._tables[MeasurementType.KERNEL_ONLY]


@pytest.mark.parametrize("ep_source", [False, True], ids=["forward", "ep_source"])
def test_mixed_prefill_piecewise_agreement_selects_kernel_only(ep_source):
    predictor = _predictor()
    real = _prefill(8)
    dummy = _bound_dummy(real)
    assert real.forward_start_descriptor.graph_mode == "PIECEWISE"
    assert dummy.forward_start_descriptor.graph_mode == "PIECEWISE"
    assert dummy.forward_start_descriptor.num_tokens == 8
    query = _ep_query(dummy) if ep_source else dummy

    assert predictor._select_measurement_type_for_batch(query) == MeasurementType.KERNEL_ONLY
    _load_family_views(predictor)
    assert predictor._activate_measurement_type_for_batch(query) == MeasurementType.KERNEL_ONLY
    assert predictor._step_measurement_type == MeasurementType.KERNEL_ONLY
    assert predictor._operator_costs._predictions is predictor._operator_costs._tables[MeasurementType.KERNEL_ONLY]
    assert predictor._select_measurement_type_for_batch(real) == MeasurementType.KERNEL_ONLY


def test_prefill_extension_uses_full_family_despite_logical_prefill_tokens():
    predictor = _predictor()
    real = _prefill(1, context_tokens=15)
    _bound_dummy(real)
    assert real.forward_start_descriptor.graph_mode == "FULL"
    assert real.num_prefill_tokens == 1 and real.num_decode_tokens == 0

    assert predictor._select_measurement_type_for_batch(real) == MeasurementType.KERNEL_ONLY


def _load_family_views(predictor):
    """Provide distinct in-memory views for the production activation boundary."""
    predictor._operator_costs = trained_costs(predictor, {})
    for method in MeasurementType:
        family = predictor._measurement_family_name(method)
        setattr(predictor, f"_models_{family}", {})
        predictor._operator_costs.set_family(method, {}, {"fixture": family})
        for scope in ("compute", "attention", "moe", "cpu_overhead"):
            setattr(predictor, f"_{scope}_input_file_{family}", f"{family}/{scope}.csv")


@pytest.mark.parametrize("mixed", [False, True], ids=["none", "mixed_downgraded"])
@pytest.mark.parametrize("two_stream", [False, True], ids=["event_operators", "two_stream"])
@pytest.mark.parametrize("ep_source", [False, True], ids=["forward", "ep_source"])
def test_eager_prefill_keeps_step_and_operator_policy(monkeypatch, mixed, two_stream, ep_source):
    monkeypatch.setattr(global_vars, "DECODE_CUDA_GRAPH_MODE", "full_decode_only" if mixed else "none")
    predictor = _predictor(two_stream=two_stream)
    real = _prefill(8) if mixed else None
    dummy = _bound_dummy(real)
    assert dummy.forward_start_descriptor.graph_mode == "NONE"
    assert dummy.forward_start_descriptor.num_tokens == 1
    query = _ep_query(dummy) if ep_source else dummy
    _load_family_views(predictor)

    assert predictor._select_measurement_type_for_batch(query) == MeasurementType.CUDA_EVENT
    operator_type = MeasurementType.KERNEL_ONLY if two_stream else MeasurementType.CUDA_EVENT
    assert predictor._activate_measurement_type_for_batch(query) == operator_type
    assert predictor._step_measurement_type == MeasurementType.CUDA_EVENT
    assert predictor._active_measurement_type == operator_type
    expected_views = predictor._operator_costs._tables[MeasurementType.KERNEL_ONLY] if two_stream else predictor._operator_costs._tables[MeasurementType.CUDA_EVENT]
    assert predictor._operator_costs._predictions is expected_views
    if real is not None:
        assert real.forward_start_descriptor.graph_mode == "NONE"
        assert predictor._select_measurement_type_for_batch(real) == MeasurementType.CUDA_EVENT


@pytest.mark.parametrize("step,synthetic", [(True, True), (False, False)],
                         ids=["synthetic_step", "default_model"])
@pytest.mark.parametrize("bound", [False, True], ids=["unbound", "bound_full"])
def test_generic_dummy_uses_applied_graph_family(step, synthetic, bound):
    predictor = _predictor(step=step, synthetic=synthetic)
    dummy = _bound_dummy() if bound else DummyForwardBatch(0, 0, 1)

    expected = MeasurementType.KERNEL_ONLY if bound else MeasurementType.CUDA_EVENT
    assert predictor._select_measurement_type_for_batch(dummy) == expected


@pytest.mark.parametrize("role,expected", [
    (ClusterType.PREFILL, MeasurementType.CUDA_EVENT),
    (ClusterType.DECODE, MeasurementType.KERNEL_ONLY),
    (ClusterType.DECODE_ATTN, MeasurementType.KERNEL_ONLY),
    (ClusterType.DECODE_FFN, MeasurementType.KERNEL_ONLY),
])
def test_pd_af_retains_role_policy_before_step_graph_selection(monkeypatch, role, expected):
    monkeypatch.setattr(global_vars, "SYS_ARCH", "pd-af-disaggregation")
    predictor = _predictor(role=role, step=role in (ClusterType.PREFILL, ClusterType.DECODE))
    dummy = _bound_dummy()
    assert dummy.forward_start_descriptor.graph_mode == "FULL"

    assert predictor._select_measurement_type_for_batch(dummy) == expected
    if role == ClusterType.DECODE_ATTN:
        assert predictor._select_measurement_type_for_batch(_prefill(8)) == MeasurementType.CUDA_EVENT


@pytest.mark.parametrize("mixed", [False, True], ids=["full", "none_downgraded"])
def test_measured_decode_retains_role_default(monkeypatch, mixed):
    monkeypatch.setattr(global_vars, "DECODE_CUDA_GRAPH_MODE", "full_decode_only")
    predictor = _predictor(role=ClusterType.DECODE)
    dummy = _bound_dummy(_prefill(8) if mixed else None)
    assert dummy.forward_start_descriptor.graph_mode == ("NONE" if mixed else "FULL")

    assert predictor._select_measurement_type_for_batch(dummy) == MeasurementType.KERNEL_ONLY
