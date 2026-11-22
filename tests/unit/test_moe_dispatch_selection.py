"""One MoE dispatch classification selects the wave geometry at every site.

``moe_all2all_backend`` and the topology choose one of three MoE token
exchanges (D39): vLLM's sequence-parallel MoE, the attention-DP group
all-gather / reduce-scatter, or the expert-parallel all-to-all.  The wave
tests run the scheduler's real wave preparation; the agreement test checks
that the scheduler, the metrics capability view, the shared-expert contracts
of the predictor and the parameter counter, and the EP collective alias read
the same classification.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from frontier.config import ReplicaConfig
from frontier.config.model_config import BaseModelConfig
from frontier.entities import Batch, EPBatchGroup, Request
from frontier.execution_time_predictor.sklearn_moe_execution_time_predictor import (
    SklearnMoEExecutionTimePredictor,
)
from frontier.metrics.capability_context import CapabilityContext
from frontier.model_architectures import LayerKind, MoEDispatch
from frontier.moe_ep_workload import build_contiguous_expert_ownership, materialize_layer_ep_workload
from frontier.operators.families import get_comm_operator
from frontier.operators.sequence_parallel_moe import moe_dispatch
from frontier.operators.spec import CommPayloadContext, TensorParallelMode
from frontier.scheduler.utils.batch_builders import build_ep_lane_batch, build_virtual_global_batch
from frontier.scheduler.utils.ep_wave import prepare_moe_wave_from_inputs
from frontier.scheduler.utils.ep_wave_inputs import DPForwardShape, prepare_ep_wave_inputs
from frontier.types import ClusterType
from frontier.utils.param_counter import ParamCounter

from dataclasses import replace
from frontier.model_architectures import ModelArchitectureProfile

BACKEND = "allgather_reducescatter"
GENERIC_MOE = "deepseek-v3"
DSV4 = "deepseek-ai/DeepSeek-V4-Flash"
STEP = "stepfun-ai/Step-5-Preview"
#: (attention TP, attention DP, EP) of each model's sequence-parallel or DP-group topology.
TOPOLOGIES = {GENERIC_MOE: (8, 4, 32), DSV4: (8, 2, 16), STEP: (8, 2, 16)}
LAYER_ID = 3


class MoEPredictor(SklearnMoEExecutionTimePredictor):
    def _get_estimator(self):
        return None

    def _get_grid_search_params(self):
        return {}


def _topology(model_name, backend, pp=1):
    tp, dp, ep = TOPOLOGIES[model_name]
    return SimpleNamespace(
        attn_tensor_parallel_size=tp, attn_dp=dp, num_pipeline_stages=pp,
        moe_tensor_parallel_size=1, moe_expert_parallel_size=ep, moe_all2all_backend=backend,
    )


@pytest.mark.parametrize("model_name,backend,pp,expected", [
    (DSV4, BACKEND, 1, MoEDispatch.SEQUENCE_PARALLEL),
    (DSV4, None, 1, MoEDispatch.EP_ALLTOALL),
    (STEP, BACKEND, 1, MoEDispatch.DP_GROUP),
    (STEP, None, 1, MoEDispatch.EP_ALLTOALL),
])
def test_backend_and_topology_select_one_dispatch(model_name, backend, pp, expected):
    model = BaseModelConfig.create_from_name(model_name)

    assert moe_dispatch(model, _topology(model_name, backend, pp)) is expected


def test_sequence_parallel_profile_selects_dp_group_when_pp_exceeds_one(monkeypatch):
    model = BaseModelConfig.create_from_name(GENERIC_MOE)
    sp_profile = replace(
        ModelArchitectureProfile.generic(),
        replicate_shared_expert_in_sequence_parallel=True,
    )
    monkeypatch.setattr(model, "get_model_architecture_profile", lambda: sp_profile)
    assert moe_dispatch(model, _topology(GENERIC_MOE, BACKEND, pp=2)) is MoEDispatch.DP_GROUP


def _wave(model_name, backend, lane_tokens, *, topology=None):
    """Run one PREFILL wave of ``lane_tokens`` per DP lane and record what it priced."""

    replica = topology or _topology(model_name, backend)
    ep = replica.moe_expert_parallel_size
    predictor = MoEPredictor.__new__(MoEPredictor)
    predictor._model_config = BaseModelConfig.create_from_name(model_name)
    predictor._replica_config = replica
    predictor._cluster_type = ClusterType.PREFILL
    predictor._dsv4_step_costs = None
    batches = {
        d: Batch(0, [Request(0.0, tokens, 0)], [tokens], is_moe=True)
        for d, tokens in enumerate(lane_tokens)
    }
    inputs = prepare_ep_wave_inputs(
        source_batches=batches, batch=batches[0], step_id_getter=lambda _: 0,
        aggregate_batch_builder=build_virtual_global_batch, cluster_type=ClusterType.PREFILL,
    )
    record = SimpleNamespace(materialize_kwargs=None, lanes=[])

    def materialize(**kwargs):
        record.materialize_kwargs = kwargs
        return materialize_layer_ep_workload(
            routing_ratios={expert: 1 / ep for expert in range(ep)},
            target_replica_id=0, global_layer_id=LAYER_ID,
            routing_token_count=kwargs.get("routing_token_count", sum(lane_tokens)),
            router_topk=1, total_expert_num=ep, moe_expert_parallel_size=ep,
            expert_to_ep=build_contiguous_expert_ownership(ep, ep),
        )

    def lane_builder(**kwargs):
        return build_ep_lane_batch(
            **kwargs, cluster_type=ClusterType.PREFILL,
            create_batch_group=lambda requests, tokens, replica_id, ep_id, time, ids, workload:
                EPBatchGroup(requests, tokens, replica_id, ep_id, time, ids, workload,
                             ClusterType.PREFILL, is_moe=True),
        )

    def predict(batch, *args, **kwargs):
        record.lanes.append(batch)

    def predict_v4_layer(fn, batch, layer_id, tp_rank, *, lane_workload=None, sp_token_widths=None, **kwargs):
        record.lanes.append(SimpleNamespace(
            moe_sequence_parallel_token_widths=sp_token_widths,
            dp_forward_shape=getattr(batch, "dp_forward_shape", None),
        ))
        return None

    predictor.predict_stage_execution_time = predict
    predictor._predict_layer_with_kernel_gap = predict_v4_layer
    predictor._assemble_stage = lambda layers, **kwargs: None
    noop = lambda **_: None
    prepare_moe_wave_from_inputs(
        wave_inputs=inputs, time=0.0, materialize_workload=materialize,
        trace_identity_builder=noop, conservation_logger=noop, predictor=predictor,
        lane_builder=lane_builder, phase_getter=lambda *_, **__: (0., 0., 0., 0., 0.),
        workload_logger=noop, barrier_logger=noop, wave_logger=noop,
        cluster_type=ClusterType.PREFILL, replica_id=0, stage_id=0, layer_id=LAYER_ID,
    )
    return record


def test_sequence_parallel_wave_routes_the_gathered_width():
    topology = _topology(GENERIC_MOE, BACKEND)
    record = _wave(DSV4, BACKEND, [1, 7, 8, 9], topology=topology)

    assert record.materialize_kwargs["routing_token_count"] == 40
    for lane in record.lanes:
        assert lane.moe_sequence_parallel_token_widths.local_tokens == (1, 1, 1, 2)
        assert lane.moe_sequence_parallel_token_widths.gathered_tokens == 40
        assert lane.dp_forward_shape is None


def test_generic_without_the_backend_runs_the_ep_alltoall_wave():
    record = _wave(GENERIC_MOE, None, [1, 7, 8, 9])

    assert "routing_token_count" not in record.materialize_kwargs
    assert record.lanes
    for lane in record.lanes:
        assert lane.moe_sequence_parallel_token_widths is None
        assert lane.dp_forward_shape is None


def test_step5_dp_group_wave_carries_every_dp_rank_width():
    record = _wave(STEP, BACKEND, [7, 3])

    assert "routing_token_count" not in record.materialize_kwargs
    assert record.lanes
    for lane in record.lanes:
        assert lane.dp_forward_shape == DPForwardShape((7, 3), False)
        assert lane.moe_pre_routing_effective_total_tokens == (7, 3)[lane.ep_id // 8]
        assert lane.moe_sequence_parallel_token_widths is None


def test_deepseek_v4_without_the_backend_stops_before_pricing():
    with pytest.raises(ValueError, match="prices MoE waves only for sequence-parallel MoE.*ep_alltoall"):
        _wave(DSV4, None, [5, 5])


#: The ReplicaConfig fields each model needs beyond its topology.
MODEL_FIELDS = {
    DSV4: dict(
        device="h800", network_device="h800_dgx", total_expert_num=256, router_topk=6,
        attention_backend="FLASHMLA_SPARSE_DSV4", kv_cache_dtype="fp8", indexer_kv_cache_dtype="fp8",
    ),
    STEP: dict(device="h200", network_device="h200_dgx"),
}


@pytest.mark.parametrize("backend", [BACKEND, None])
@pytest.mark.parametrize("model_name", [DSV4, STEP])
def test_every_site_reads_the_same_dispatch(model_name, backend):
    tp, dp, ep = TOPOLOGIES[model_name]
    replica = ReplicaConfig(
        model_name=model_name, attn_tensor_parallel_size=tp, attn_dp=dp,
        moe_tensor_parallel_size=1, moe_expert_parallel_size=ep, num_pipeline_stages=1,
        moe_all2all_backend=backend, **MODEL_FIELDS[model_name],
    )
    model = replica.model_config
    layer_id = next(layer for layer in range(model.num_layers) if model.is_moe_layer(layer))
    sequence_parallel = moe_dispatch(model, replica) is MoEDispatch.SEQUENCE_PARALLEL
    shared_mode = TensorParallelMode.REPLICATED if sequence_parallel else TensorParallelMode.ATTENTION_TP
    predictor = MoEPredictor.__new__(MoEPredictor)
    predictor._model_config = model
    predictor._replica_config = replica
    predictor._cluster_type = ClusterType.PREFILL
    batch = Batch(0, [Request(0.0, 8, 1)], [8], is_moe=True)
    ctx = CommPayloadContext(batch, model, replica, ClusterType.PREFILL, None)

    capability = CapabilityContext.from_replica_config(
        cluster_type=ClusterType.PREFILL, replica_config=replica,
    )
    assert capability.uses_sequence_parallel_moe is sequence_parallel
    assert ParamCounter(replica)._resolve_ffn_layer_contract(
        layer_id, LayerKind.SHARED,
    ).tensor_parallel_mode is shared_mode
    assert predictor._resolve_typed_linear_contract("share_expert_up_proj").tensor_parallel_mode is shared_mode
    assert get_comm_operator("expert_parallel_alltoall_dispatch").resolve_collective_alias(ctx) == (
        "allgather" if sequence_parallel else "alltoall"
    )
