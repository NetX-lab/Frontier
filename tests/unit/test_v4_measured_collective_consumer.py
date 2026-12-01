"""V4 native collective implementation, payload and ordered-width contracts."""

import json
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest

from frontier.attention.deepseek_v4 import compute_rows
from frontier.cc_backend import MeasuredCCBackend, MeasuredCCBackendConfig, MeasuredCCOutOfRangeError
from frontier.config.model_config import BaseModelConfig
from frontier.config.parallel_semantics import sequence_parallel_moe_token_widths
from frontier.entities import Batch, DummyForwardBatch, Request, StageExecutionTime
from frontier.entities.batch import DecodeCudaGraphMetadata
from frontier.execution_time_predictor.deepseek_v4 import source_sp_token_widths
from frontier.model_architectures import ModelArchitectureProfile
from frontier.moe_ep_workload import build_contiguous_expert_ownership, materialize_layer_ep_workload
from frontier.operators.families import get_comm_operator
from frontier.operators.sequence_parallel_moe import ep_widths, ep_workload, measured_collective_time
from frontier.operators.spec import CollectiveImplementation, CommPayloadContext
from frontier.profiling.collectives.vllm_dsv4_forward_collectives import (
    DeepseekV4Shape, dsv4_forward_collectives,
)
from frontier.profiling.collectives.vllm_forward_collectives import (
    ForwardScenario, ServingParallelism, call_bytes, step5_dispatch_row,
)
from frontier.scheduler.utils.ep_wave import prepare_moe_wave_from_inputs
from frontier.scheduler.utils.expert_parallel import _v4_ep_lane_prediction_key, get_ep_phase_times_ms
from frontier.types import ClusterType
from test_dsv4_source_execution import predictor, source_batch

ROOT = Path(__file__).resolve().parents[2]
CALL_OPERATORS = {
    "embedding_all_reduce": "dsv4_embedding_allreduce",
    "sp_attention_all_gather": "dsv4_sp_attention_allgather",
    "sp_attention_reduce_scatter": "dsv4_sp_attention_reduce_scatter",
    "sp_final_mhc_all_gather": "dsv4_sp_final_mhc_allgather",
    "moe_dispatch_all_gatherv": "dsv4_ep_dispatch_allgather",
    "moe_combine_reduce_scatterv": "dsv4_ep_output_reduce_scatter",
    "logits_all_gather": "dsv4_logits_gather",
}


def _h800_sp_model():
    sp_profile = replace(
        ModelArchitectureProfile.generic(),
        replicate_shared_expert_in_sequence_parallel=True,
    )
    model = replace(
        BaseModelConfig.create_from_name("deepseek-v3"),
        embedding_dim=6144,
        num_experts=256,
        num_experts_per_tok=8,
    )
    object.__setattr__(model, "get_model_architecture_profile", lambda: sp_profile)
    return model


class UnadjustedActivations:
    def adjust_tensor_size(self, operation, size, role):
        raise AssertionError("Native BF16 payloads must bypass weight quantization")


def context(lanes=(1, 1), *, selected=None, role=ClusterType.MONOLITHIC, model=None):
    model = model or BaseModelConfig.create_from_name("deepseek-ai/DeepSeek-V4-Flash")
    replica = SimpleNamespace(
        num_pipeline_stages=1, attn_tensor_parallel_size=8, attn_dp=len(lanes),
        moe_tensor_parallel_size=1, moe_expert_parallel_size=8 * len(lanes),
        router_topk=model.num_experts_per_tok,
        moe_all2all_backend="allgather_reducescatter",
    )
    widths = sequence_parallel_moe_token_widths(lanes, 8)
    workload = materialize_layer_ep_workload(
        routing_ratios={i: 1 / model.num_experts for i in range(model.num_experts)},
        target_replica_id=0, global_layer_id=0, routing_token_count=widths.gathered_tokens,
        router_topk=replica.router_topk, total_expert_num=model.num_experts,
        moe_expert_parallel_size=replica.moe_expert_parallel_size,
        expert_to_ep=build_contiguous_expert_ownership(model.num_experts, replica.moe_expert_parallel_size),
    )
    return CommPayloadContext(
        source_batch(max(lanes)), model, replica, role, UnadjustedActivations(),
        sp_token_widths=widths, selected_logits_rows=selected,
    ), workload


@pytest.fixture(scope="module")
def h200():
    return MeasuredCCBackend(
        MeasuredCCBackendConfig(summary_csv_path=str(ROOT / "data/profiling/vllm/v0.28.0/network/h200_dgx/summary.csv")),
        ClusterType.MONOLITHIC, "h200", "h200_dgx", 32,
    )


@pytest.mark.parametrize("name,implementation,curve", [
    ("dsv4_embedding_allreduce", CollectiveImplementation.GROUP_COORDINATOR_DIM0, "all_reduce"),
    ("dsv4_sp_attention_allgather", CollectiveImplementation.VLLM_SEQUENCE_PARALLEL, "sp_all_gather"),
    ("dsv4_sp_attention_reduce_scatter", CollectiveImplementation.VLLM_SEQUENCE_PARALLEL, "sp_reduce_scatter"),
    ("dsv4_sp_final_mhc_allgather", CollectiveImplementation.VLLM_SEQUENCE_PARALLEL, "sp_all_gather"),
    ("dsv4_logits_gather", CollectiveImplementation.GROUP_COORDINATOR_LAST_DIM, "logits_all_gather"),
    ("dsv4_ep_dispatch_allgather", CollectiveImplementation.GROUP_COORDINATOR_DIM0, "all_gatherv"),
    ("dsv4_ep_output_reduce_scatter", CollectiveImplementation.GROUP_COORDINATOR_DIM0, "reduce_scatterv"),
])
def test_v4_spec_resolves_native_curve(h200, name, implementation, curve):
    ctx, _ = context(selected=1)
    operator = get_comm_operator(name)
    assert operator.collective_implementation is implementation
    size = operator.build_payload_bytes(ctx)
    domain = "ep" if operator.comm_domain == "MOE_EP" else "tp"
    key = (curve, domain, operator.num_devices(ctx), False if curve == "all_reduce" else None)
    assert measured_collective_time(operator, ctx, h200, size, cuda_graph=False) == h200._curves[key].predict_us(size) / 1000


def test_sequence_parallel_and_expert_parallel_specs_keep_group_coordinator_default():
    for name in ("sp_moe_attention_reduce_scatter", "sp_moe_layer_input_allgather",
                 "sp_moe_final_allgather", "embedding_allreduce", "logits_allgather",
                 "expert_parallel_alltoall_dispatch", "expert_parallel_alltoall_combine"):
        assert get_comm_operator(name).collective_implementation is CollectiveImplementation.GROUP_COORDINATOR_DIM0


@pytest.mark.parametrize("dp", [2, 4])
@pytest.mark.parametrize("tokens", [1, 2, 4, 8, 16, 24, 32, 6144])
def test_v4_payloads_equal_producer_grid(dp, tokens):
    ctx, _ = context((tokens,) * dp)
    parallel = ServingParallelism.from_engine(dict(tensor_parallel_size=8, data_parallel_size=dp,
                                               pipeline_parallel_size=1, enable_expert_parallel=True,
                                               dtype="bfloat16", async_scheduling=True))
    model = ctx.model_config
    shape = DeepseekV4Shape(model.embedding_dim, model.num_layers, model.num_experts_per_tok,
                           model.vocab_size, model.hc_mult)
    calls = dsv4_forward_collectives(shape, parallel, ForwardScenario("grid", (tokens,) * dp, (0,) * dp, tokens != 6144))
    for call in calls:
        operator = get_comm_operator(CALL_OPERATORS[call.name])
        expected = max(call_bytes(call, parallel, rank)[0] for rank in range(dp * 8))
        assert operator.build_payload_bytes(ctx) == expected


@pytest.mark.parametrize("lanes", [(1, 6144), (6144, 1), *product((1, 6144), repeat=4)])
def test_grouped_dispatch_and_combine_match_ordered_eager_grid(h200, lanes):
    ctx, _ = context(lanes)
    widths = ep_widths(ctx)
    dispatch = get_comm_operator("dsv4_ep_dispatch_allgather")
    combine = get_comm_operator("dsv4_ep_output_reduce_scatter")
    assert dispatch.build_payload_bytes(ctx) == max(widths.local_tokens) * 8264
    size = combine.build_payload_bytes(ctx)
    assert size == widths.gathered_tokens * 8192
    for operator, curve in [(dispatch, "all_gatherv"), (combine, "reduce_scatterv")]:
        size = operator.build_payload_bytes(ctx)
        key = (curve, "ep", len(lanes) * 8, None)
        assert operator.sp_rows_builder(ctx) == widths.local_tokens
        if len(set(widths.local_tokens)) > 1:
            assert h200.uses_exact_sp_rows(key, widths.local_tokens)
            expected = h200._exact_sp_times[(key, widths.local_tokens, size)]
        else:
            expected = h200._curves[key].predict_us(size)
        assert measured_collective_time(operator, ctx, h200, size) == expected / 1000


@pytest.mark.parametrize("b", range(1, 25))
def test_logits_selected_row_grid(b):
    ctx, _ = context(selected=b)
    assert get_comm_operator("dsv4_logits_gather").build_payload_bytes(ctx) == b * 32320


@pytest.mark.parametrize("profile,lanes,name", [
    ("deepseek-ai/DeepSeek-V4-Flash", (1, 6144), "dsv4_ep_output_reduce_scatter"),
    ("deepseek-ai/DeepSeek-V4-Flash", (1, 6144), "dsv4_ep_dispatch_allgather"),
    ("h800_sp", (64, 1, 1, 1), "expert_parallel_alltoall_combine"),
    ("h800_sp", (64, 1, 1, 1), "expert_parallel_alltoall_dispatch"),
])
def test_exact_ep_collective_is_spec_driven_with_renamed_operator(profile, lanes, name, h200):
    model = _h800_sp_model() if profile == "h800_sp" else BaseModelConfig.create_from_name(profile)
    ctx, _ = context(lanes, model=model)
    operator = replace(get_comm_operator(name), name="another_collective_name")
    backend = h200
    if profile == "h800_sp":
        ctx.batch.moe_sequence_parallel_token_widths = ctx.sp_token_widths
        ctx = replace(ctx, sp_token_widths=None)
        backend = MeasuredCCBackend(
            MeasuredCCBackendConfig(summary_csv_path=str(ROOT / "data/profiling/vllm/v0.28.0/network/h800_dgx/summary.csv")),
            ClusterType.MONOLITHIC, "h800", "h800_dgx", 32,
        )
    size = operator.build_payload_bytes(ctx)
    curve = "all_gatherv" if operator.resolve_collective_alias(ctx) == "allgather" else "reduce_scatterv"
    key = ((curve, "ep", len(lanes) * 8, None), operator.sp_rows_builder(ctx), size)
    assert measured_collective_time(operator, ctx, backend, size) == backend._exact_sp_times[key] / 1000


@pytest.mark.parametrize("size_delta,rows", [(1, (1, 768)), (0, (768, 2))])
def test_unmeasured_combine_size_or_ordered_vector_is_typed(h200, size_delta, rows):
    with pytest.raises(MeasuredCCOutOfRangeError) as caught:
        h200.predict_operator_collective("reduce_scatter", CollectiveImplementation.GROUP_COORDINATOR_DIM0,
                                        50397184 + size_delta, 16, "MOE_EP", rows)
    assert caught.value.curve_key == ("reduce_scatterv", "ep", 16, None)
    assert "exact collective measurement" in caught.value.reason


@pytest.mark.parametrize("size_delta,lanes", [(1, (6144, 1)), (0, (6144, 16))])
def test_unmeasured_dispatch_size_or_ordered_vector_is_typed(h200, size_delta, lanes):
    ctx, _ = context(lanes)
    operator = get_comm_operator("dsv4_ep_dispatch_allgather")
    with pytest.raises(MeasuredCCOutOfRangeError) as caught:
        measured_collective_time(operator, ctx, h200, operator.build_payload_bytes(ctx) + size_delta)
    assert caught.value.curve_key == ("all_gatherv", "ep", 16, None)
    assert "exact collective measurement" in caught.value.reason


@pytest.mark.parametrize("lanes,dispatch_us,combine_us", [
    ((6144, 1), 560.2, 734.6), ((6144, 1, 1, 1), 1043.0, 2172.0),
])
def test_h200_eager_ep_prices_equal_isolated_decision(h200, lanes, dispatch_us, combine_us):
    import csv
    from statistics import median

    ctx, _ = context(lanes)
    ep = len(lanes) * 8
    source = ROOT / "data/profiling/vllm/v0.28.0/network/h200_dgx/summary.csv"
    # build_table verifies these copied lines against the hashed isolated sources.
    scenario = "eager_t" + "_".join(map(str, lanes))
    with source.open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["scenario"] == scenario and int(row["group_size"]) == ep]
    for name, call, expected_us in [
        ("dsv4_ep_dispatch_allgather", "moe_dispatch_all_gatherv", dispatch_us),
        ("dsv4_ep_output_reduce_scatter", "moe_combine_reduce_scatterv", combine_us),
    ]:
        operator = get_comm_operator(name)
        samples = [float(row["last_entry_median_us"]) for row in rows if row["call"] == call]
        assert len(samples) == 3
        time_ms = measured_collective_time(operator, ctx, h200, operator.build_payload_bytes(ctx))
        assert time_ms == median(samples) / 1000
        assert round(time_ms * 1000, 1) == expected_us


@pytest.mark.parametrize("network", ["h200_dgx", "h800_dgx"])
def test_exact_dispatch_and_combine_vectors_have_identical_coverage(network):
    backend = MeasuredCCBackend(
        MeasuredCCBackendConfig(summary_csv_path=str(ROOT / "data/profiling/vllm/v0.28.0/network" / network / "summary.csv")),
        ClusterType.MONOLITHIC, network.split("_")[0], network, 32,
    )
    dispatch = {(key[2], rows) for key, rows, size in backend._exact_sp_times if key[0] == "all_gatherv"}
    combine = {(key[2], rows) for key, rows, size in backend._exact_sp_times if key[0] == "reduce_scatterv"}
    assert dispatch and dispatch == combine
    import csv

    model = (
        BaseModelConfig.create_from_name("deepseek-ai/DeepSeek-V4-Flash")
        if network == "h200_dgx" else _h800_sp_model()
    )
    measured_rows = 0
    with Path(backend._source_path).open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["group"] != "ep":
                continue
            tokens = tuple(int(t) for t in row["tokens_per_dp_rank"].split("/"))
            ep = int(row["group_size"])
            widths = sequence_parallel_moe_token_widths(tokens, ep // len(tokens))
            size = int(row["max_input_bytes"])
            key = ((row["op"], "ep", ep, None), widths.local_tokens, size)
            if key not in backend._exact_sp_times:
                continue
            name = ("dsv4_ep_dispatch_allgather" if row["op"] == "all_gatherv"
                    else "dsv4_ep_output_reduce_scatter")
            producer = ep_workload(name, model, model.num_experts_per_tok, widths)
            assert size == producer["data_size_bytes"]
            input_rows, output_rows = ((max(widths.local_tokens), widths.gathered_tokens)
                                      if row["op"] == "all_gatherv"
                                      else (widths.gathered_tokens, max(widths.local_tokens)))
            assert size % input_rows == 0
            assert int(row["max_output_bytes"]) == output_rows * (size // input_rows)
            measured_rows += 1
    assert measured_rows == (96 if network == "h200_dgx" else 60)


@pytest.mark.parametrize("name,key", [
    ("dsv4_sp_attention_allgather", ("sp_all_gather", "tp", 8, None)),
    ("dsv4_sp_attention_reduce_scatter", ("sp_reduce_scatter", "tp", 8, None)),
    ("dsv4_logits_gather", ("logits_all_gather", "tp", 8, None)),
])
def test_outside_uniform_measurement_names_implementation_curve(h200, name, key):
    ctx, _ = context(selected=1)
    operator = get_comm_operator(name)
    with pytest.raises(MeasuredCCOutOfRangeError) as caught:
        measured_collective_time(operator, ctx, h200, h200._curves[key].sizes[-1] + 1)
    assert caught.value.curve_key == key


@pytest.mark.parametrize("name", CALL_OPERATORS.values())
def test_non_measured_backend_uses_alias_calls(predictor, name):
    ctx, _ = context(selected=1)
    operator = get_comm_operator(name)
    assert measured_collective_time(operator, ctx, predictor._cc_backend, operator.build_payload_bytes(ctx)) is None
    result = predictor._predict_comm_operator_with_context(operator, ctx)
    alias, kwargs = predictor._cc_backend.calls[-1]
    assert alias == operator.resolve_collective_alias(ctx)
    if name == "dsv4_ep_dispatch_allgather":
        assert kwargs["tensor_bytes"] == (8192, 24, 48)
        assert sum(kwargs["tensor_bytes"]) == operator.build_payload_bytes(ctx)
    else:
        assert kwargs["data_size_bytes"] == operator.build_payload_bytes(ctx)
    assert result == {"allreduce": 7, "allgather": 3, "reduce_scatter": 5}[alias]


@pytest.mark.parametrize("role", [ClusterType.PREFILL, ClusterType.DECODE])
@pytest.mark.parametrize("name", CALL_OPERATORS.values())
def test_pdd_payload_equals_colocation_with_descriptor_width(role, name):
    ctx, _ = context((17, 1), selected=1)
    ctx = replace(ctx, batch=source_batch(17))
    ctx.batch.decode_cuda_graph_metadata = DecodeCudaGraphMetadata(
        "full_and_piecewise", "FULL", False, 17, 40, 1, 40,
    )
    # PREFILL's old rounding API ignores the descriptor; compute_rows uses V2.
    assert compute_rows(ctx.batch) == 40
    assert ctx.batch.get_effective_total_tokens_rounded(ClusterType.PREFILL) == 17
    operator = get_comm_operator(name)
    assert operator.build_payload_bytes(replace(ctx, cluster_type=role)) == operator.build_payload_bytes(ctx)


@pytest.mark.parametrize("role", [ClusterType.DECODE_ATTN, ClusterType.DECODE_FFN])
@pytest.mark.parametrize("name", CALL_OPERATORS.values())
def test_pdaf_payload_stays_rejected(role, name):
    ctx, _ = context(selected=1)
    operator = get_comm_operator(name)
    with pytest.raises(ValueError, match="MONOLITHIC, PREFILL or DECODE"):
        operator.build_payload_bytes(replace(ctx, cluster_type=role))


def test_ids_dtype_is_owned_by_profile_and_required_only_for_dispatch():
    assert ModelArchitectureProfile.generic().gathered_topk_ids_dtype == "int32"
    assert ModelArchitectureProfile.step2_mini().gathered_topk_ids_dtype == "int32"
    assert ModelArchitectureProfile.step3_text().gathered_topk_ids_dtype == "int32"
    assert ModelArchitectureProfile.step5().gathered_topk_ids_dtype == "int32"
    assert (
        ModelArchitectureProfile.deepseek_v4().require_gathered_topk_ids_dtype()
        == ModelArchitectureProfile.deepseek_v4().gathered_topk_ids_dtype
        == "int64"
    )
    raw_v4 = json.loads((ROOT / "data/config/models/deepseek-ai__DeepSeek-V4-Flash.json").read_text())
    v4_parallel = ServingParallelism.from_engine({
        "tensor_parallel_size": 8, "data_parallel_size": 2, "pipeline_parallel_size": 1,
        "enable_expert_parallel": True, "dtype": "bfloat16", "async_scheduling": True,
    })
    v4_calls = {c.name: c for c in dsv4_forward_collectives(
        DeepseekV4Shape.from_hf_config(raw_v4), v4_parallel,
        ForwardScenario("v4_overlap", (4, 4), (0, 0), True),
    )}
    assert v4_calls["moe_dispatch_all_gatherv"].dtypes == ("bfloat16", "float32", "int64")
    assert v4_calls["moe_dispatch_all_gatherv"].row_bytes() == 8264
    profile = replace(ModelArchitectureProfile.deepseek_v4(), gathered_topk_ids_dtype=None)
    ctx, _ = context()
    model = SimpleNamespace(embedding_dim=4096, get_model_architecture_profile=lambda: profile)
    with pytest.raises(ValueError, match="SP EP dispatch requires gathered_topk_ids_dtype.*deepseek_v4"):
        ep_workload("dsv4_ep_dispatch_allgather", model, 6, ep_widths(ctx))
    with pytest.raises(ValueError, match="SP EP dispatch requires gathered_topk_ids_dtype.*step5"):
        step5_dispatch_row(4096, 8, "bfloat16", None, replace(ModelArchitectureProfile.step5(), gathered_topk_ids_dtype=None))
    assert ep_workload("dsv4_ep_output_reduce_scatter", model, 6, ep_widths(ctx))["data_size_bytes"] == 131072


@pytest.mark.parametrize("tokens,expected", [((17, 1), (3, 1)), ((1, 17), (1, 3))])
def test_source_widths_are_ordered_validated_and_read_through_context(tokens, expected):
    batches = {d: source_batch(t) for d, t in enumerate(tokens)}
    p = SimpleNamespace(_replica_config=SimpleNamespace(attn_dp=2, attn_tensor_parallel_size=8))
    widths = source_sp_token_widths(p, batches)
    assert widths.local_tokens == expected
    assert widths.gathered_tokens == 32
    ctx, _ = context(tokens)
    assert ep_widths(replace(ctx, sp_token_widths=widths)) is widths
    assert all(not hasattr(batch, "moe_sequence_parallel_token_widths") for batch in batches.values())
    with pytest.raises(ValueError, match="every attention DP rank"):
        source_sp_token_widths(p, {0: batches[0]})


def test_v4_wave_passes_widths_without_mutating_source_batches(predictor, monkeypatch):
    ctx, _ = context((6144, 1))
    predictor._replica_config = ctx.replica_config
    predictor._replica_config.total_expert_num = 256
    predictor._replica_config.attention_backend = "FLASHMLA_SPARSE_DSV4"
    batches = {0: source_batch(6144), 1: DummyForwardBatch(0, 0, 0)}
    before = {d: dict(vars(batch)) for d, batch in batches.items()}
    aggregate = Batch(0, [Request(0, 6145, 2)], [6145], is_moe=True)
    seen = []
    original = predictor._predict_comm_operator_with_context

    def record(operator, payload_ctx):
        if operator.comm_domain == "MOE_EP":
            seen.append((operator.name, ep_widths(payload_ctx).local_tokens,
                         operator.build_payload_bytes(payload_ctx)))
        return original(operator, payload_ctx)

    monkeypatch.setattr(predictor, "_predict_comm_operator_with_context", record)
    monkeypatch.setattr(predictor, "_assemble_stage", lambda layers, **_: StageExecutionTime(layers))
    monkeypatch.setattr(predictor, "_get_cluster_replica_config", lambda _: predictor._replica_config)
    from frontier.config import global_vars
    monkeypatch.setattr(global_vars, "KV_CONNECTOR", "none")
    rows, workloads = [], []

    def materialize(**kwargs):
        rows.append(kwargs["routing_token_count"])
        workloads.append(materialize_layer_ep_workload(
            routing_ratios={i: 1 / 256 for i in range(256)}, target_replica_id=0,
            global_layer_id=3, routing_token_count=kwargs["routing_token_count"],
            router_topk=6, total_expert_num=256, moe_expert_parallel_size=16,
            expert_to_ep=build_contiguous_expert_ownership(256, 16),
        ))
        return workloads[-1]

    def noop(**kwargs):
        return None

    prepare_moe_wave_from_inputs(
        wave_inputs=SimpleNamespace(aggregate_batch=aggregate, sample_batch=batches[0],
                                    step_id=1, source_batches=batches),
        time=0, materialize_workload=materialize, trace_identity_builder=noop,
        conservation_logger=noop, predictor=predictor,
        lane_builder=lambda **kw: SimpleNamespace(lane_workload=kw["layer_workload"].lane(kw["ep_id"])),
        phase_getter=get_ep_phase_times_ms, workload_logger=noop, barrier_logger=noop,
        wave_logger=noop, cluster_type=ClusterType.MONOLITHIC, replica_id=0, stage_id=0, layer_id=3,
    )
    assert rows == [6152]
    # Lanes with the same prediction key share one priced dispatch and combine.
    tp = ctx.replica_config.attn_tensor_parallel_size
    lane_keys = {_v4_ep_lane_prediction_key(ep_id // tp, workloads[0].lane(ep_id))
                 for ep_id in workloads[0].participant_ep_ids}
    assert len(seen) == 2 * len(lane_keys)
    assert {vector for _, vector, _ in seen} == {(768, 1)}
    assert {size for name, _, size in seen if name == "dsv4_ep_dispatch_allgather"} == {6346752}
    assert {size for name, _, size in seen if name == "dsv4_ep_output_reduce_scatter"} == {50397184}
    assert all(vars(batch) == before[d] for d, batch in batches.items())


def test_h200_row_classes_are_separate(h200):
    assert len(h200.describe_curves()) == 9
    assert len(h200._exact_sp_times) == 32
    assert sum(key[0] == "all_gatherv" for key, _, _ in h200._exact_sp_times) == 16
    assert sum(key[0] == "reduce_scatterv" for key, _, _ in h200._exact_sp_times) == 16
    assert h200.describe_holdouts() == []


@pytest.mark.parametrize("dummy,layer", [(False, 0), (True, 0), (False, 42), (True, 42)])
def test_endpoints_use_measured_backend_and_forward_presence(predictor, h200, dummy, layer):
    ctx, workload = context(selected=0 if dummy else (1 if layer == 42 else None))
    predictor._replica_config = ctx.replica_config
    predictor._replica_config.total_expert_num = 256
    predictor._replica_config.attention_backend = "FLASHMLA_SPARSE_DSV4"
    predictor._replica_config.speculative_decoding_config = SimpleNamespace(enabled=False)
    predictor._cc_backend = h200
    batch = DummyForwardBatch(0, 0, 0) if dummy else source_batch(1)
    timing = predictor._predict_dsv4_structural_execution(
        batch, layer, 0, lane_workload=workload.lane(0), sp_token_widths=ctx.sp_token_widths,
        execution_mode="eager", prefix_caching=False, decode_context_parallel_size=1,
        prefill_context_parallel_size=1, enable_expert_parallel=True, moe_backend="auto",
        all2all_backend="allgather_reducescatter", skip_padding=False, input_padding_mask=None,
        selected_logits_rows=(0 if dummy else 1) if layer == 42 else None,
    )
    assert ("dsv4_embedding_allreduce" in timing.op_times) == (layer == 0)
    assert ("dsv4_logits_gather" in timing.op_times) == (layer == 42 and not dummy)
    if layer == 0:
        assert timing.op_times["dsv4_embedding_allreduce"] == h200._curves[("all_reduce", "tp", 8, False)].predict_us(8192) / 1000
        assert timing._dsv4_workloads["dsv4_embedding_allreduce"]["input_shape"] == (1, 4096)
    if layer == 42 and not dummy:
        assert timing.op_times["dsv4_logits_gather"] == h200._curves[("logits_all_gather", "tp", 8, None)].predict_us(32320) / 1000
        assert timing._dsv4_workloads["dsv4_logits_gather"]["selected_logits_rows"] == 1
    assert timing._dsv4_workloads["moe_gating_routing_topk"]["topk_ids_dtype"] == "int64"


def test_collective_implementation_is_typed():
    with pytest.raises(ValueError, match="requires a CollectiveImplementation"):
        replace(get_comm_operator("dsv4_logits_gather"), collective_implementation="last_dim")
