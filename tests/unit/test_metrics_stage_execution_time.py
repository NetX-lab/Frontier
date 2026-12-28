"""Regression coverage for StageExecutionTime-aware operation metrics."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from frontier.config import (
    ClusterConfig,
    MetricsConfig,
    RandomForrestExecutionTimePredictorConfig,
    ReplicaConfig,
    SimulationConfig,
)
from frontier.entities import ExecutionTime, StageExecutionTime
from frontier.metrics.constants import OperationMetrics
from frontier.metrics.metrics_store import MetricsStore
from frontier.metrics.op_trace_utils import OpTraceContext
from frontier.types import ClusterType


class _Series:
    def __init__(self) -> None:
        self.calls: list[tuple[object, ...]] = []

    def put(self, *args) -> None:
        self.calls.append(args)


def _layer(
    layer_id: int,
    family_id: str,
    op_times: dict[str, float],
    pipeline_parallel_communication_time: float = 0.0,
    mlp_up_proj_time: float = 0.0,
    schedule_time: float = 0.0,
    **residual_times: float,
) -> ExecutionTime:
    return ExecutionTime(
        num_layers_per_pipeline_stage=1,
        attention_rope_execution_time=0.0,
        attention_kv_cache_save_execution_time=0.0,
        attention_decode_execution_time=0.0,
        attention_prefill_execution_time=0.0,
        attention_layer_pre_proj_execution_time=0.0,
        attention_layer_post_proj_execution_time=0.0,
        attn_norm_time=0.0,
        mlp_norm_time=0.0,
        add_time=0.0,
        tensor_parallel_communication_time=0.0,
        pipeline_parallel_communication_time=pipeline_parallel_communication_time,
        expert_parallel_communication_time=0.0,
        moe_gating_time=0.0,
        moe_shuffling_time=0.0,
        schedule_time=schedule_time,
        sampler_e2e_time=0.0,
        prepare_inputs_e2e_time=0.0,
        process_model_outputs_time=0.0,
        ray_comm_time=0.0,
        is_moe=False,
        mlp_layer_up_proj_execution_time=mlp_up_proj_time,
        mlp_layer_down_proj_execution_time=0.0,
        mlp_layer_act_execution_time=0.0,
        global_layer_id=layer_id,
        attention_family_id=family_id,
        attention_variant_id="standard" if family_id == "dense_attention" else "qwen3_5",
        op_times=op_times,
        **residual_times,
    )


def _store() -> tuple[MetricsStore, dict[OperationMetrics, _Series]]:
    store = MetricsStore.__new__(MetricsStore)
    store._config = SimpleNamespace(
        write_metrics=True,
        store_utilization_metrics=True,
        store_operation_metrics=True,
        enable_op_level_tracing=False,
        enable_per_layer_expansion=False,
        num_requests_to_trace_per_layer=0,
        enable_metrics_ground_truth_trace=False,
    )
    store._trace_store = None
    store._cluster_configs = {ClusterType.MONOLITHIC: SimpleNamespace(num_replicas=1)}
    store._replica_busy_time = {ClusterType.MONOLITHIC: [[[_Series()]]]}
    store._replica_mfu = {ClusterType.MONOLITHIC: [[[_Series()]]]}
    store._replica_full_stage_busy_time = {ClusterType.MONOLITHIC: [[_Series()]]}
    store._replica_full_stage_mfu = {ClusterType.MONOLITHIC: [[_Series()]]}
    store._mfu_calculator = {
        ClusterType.MONOLITHIC: SimpleNamespace(get_mfu=lambda _stage: 0.0)
    }
    operation = {metric: _Series() for metric in OperationMetrics}
    per_batch = {metric: _Series() for metric in OperationMetrics}
    store._operation_metrics = {ClusterType.MONOLITHIC: operation}
    store._operation_metrics_per_batch = {ClusterType.MONOLITHIC: per_batch}
    store._pending_frontier_stage_batch_ledger_rows = {}
    store._pending_frontier_stage_batch_ledger_row_keys = {}
    store._pending_frontier_stage_batch_ledger_rows_by_key = {}
    store._should_capture_frontier_stage_batch_ledger = lambda: False
    store._emit_op_level_traces = lambda **_kwargs: None
    return store, per_batch


def test_stage_operation_metrics_emit_each_layer_once_with_its_attention_family() -> None:
    dense = _layer(
        0,
        "dense_attention",
        {"attn_kv_cache_save": 2.0, "attn_prefill": 3.0, "attn_decode": 5.0},
    )
    gdn = _layer(
        1,
        "gated_delta_net",
        {
            "gdn_input_projections": 11.0,
            "gdn_core_prefill": 13.0,
            "gdn_core_decode": 17.0,
            "gdn_output_projection": 19.0,
        },
    )
    stage = StageExecutionTime((dense, gdn), stage_execution_time=dense)
    store, per_batch = _store()

    store.on_replica_stage_schedule(
        time=0.0,
        replica_id=0,
        stage_id=0,
        batch_stage=SimpleNamespace(
            _batch_id=7,
            request_ids=[],
            num_tokens=[1],
            execution_time=stage.total_time,
        ),
        execution_time=stage,
        cluster_type=ClusterType.MONOLITHIC,
    )

    assert [call[1] for call in per_batch[OperationMetrics.ATTN_PREFILL].calls] == [3.0]
    assert [call[1] for call in per_batch[OperationMetrics.ATTN_KV_CACHE_SAVE].calls] == [2.0]
    assert [call[1] for call in per_batch[OperationMetrics.GDN_INPUT_PROJECTIONS].calls] == [11.0]
    assert [call[1] for call in per_batch[OperationMetrics.GDN_CORE_PREFILL].calls] == [13.0]
    assert [call[1] for call in per_batch[OperationMetrics.GDN_CORE_DECODE].calls] == [17.0]
    assert [call[1] for call in per_batch[OperationMetrics.GDN_OUTPUT_PROJECTION].calls] == [19.0]
    assert not per_batch[OperationMetrics.ATTN_PREFILL].calls[0][1] == 16.0


def test_stage_trace_helper_keeps_dense_and_gdn_names_on_their_layers() -> None:
    dense = _layer(
        0,
        "dense_attention",
        {"attn_kv_cache_save": 2.0, "attn_prefill": 3.0, "attn_decode": 5.0},
    )
    gdn = _layer(
        1,
        "gated_delta_net",
        {
            "gdn_input_projections": 11.0,
            "gdn_core_prefill": 13.0,
            "gdn_core_decode": 17.0,
            "gdn_output_projection": 19.0,
        },
    )
    stage = StageExecutionTime((dense, gdn), stage_execution_time=dense)
    events: list[tuple[str, str, float, int, dict[str, object]]] = []

    MetricsStore.__new__(MetricsStore)._emit_stage_layer_traces(
        lambda kind, name, duration, layer_idx, metadata: events.append(
            (kind, name, duration, layer_idx, metadata)
        ),
        stage,
        ClusterType.MONOLITHIC,
        moe_tp_enabled=False,
        ep_enabled=False,
        advance_cursor=lambda _ms: None,
    )

    assert {
        name
        for _kind, name, _duration, layer_idx, _metadata in events
        if layer_idx == 0
    } >= {"attn_kv_cache_save", "attn_prefill", "attn_decode"}
    assert {
        name
        for _kind, name, _duration, layer_idx, _metadata in events
        if layer_idx == 1
    } >= {
        "gdn_input_projections",
        "gdn_core_prefill",
        "gdn_core_decode",
        "gdn_output_projection",
    }
    assert not {
        name
        for _kind, name, _duration, layer_idx, _metadata in events
        if layer_idx == 1
    }.intersection(
        {"attn_kv_cache_save", "attn_prefill", "attn_decode", "attn_pre_proj", "attn_rope", "attn_post_proj"}
    )


class _TraceStore:
    def __init__(self) -> None:
        self.events = []

    def log_event(self, event) -> None:
        self.events.append(event)


@pytest.mark.parametrize("wrap_stage", [False, True], ids=["scalar", "stage"])
@pytest.mark.parametrize(
    "proposer_ms,terminal_ms", [(3.0, 0.0), (0.0, 5.0), (3.0, 5.0)],
    ids=["proposer", "terminal", "both"],
)
def test_residual_traces_preserve_owner_and_physical_layer_metadata(
    tmp_path, request, wrap_stage, proposer_ms, terminal_ms,
) -> None:
    from frontier.attention.families import DENSE_ATTENTION_FAMILY
    from frontier.config import global_vars
    from frontier.config.config import ClusterConfig, MetricsConfig, ReplicaConfig, SimulationConfig
    from frontier.entities import BatchStage, Request

    global_vars.reset_global_vars()
    request.addfinalizer(global_vars.reset_global_vars)
    cluster = ClusterConfig(replica_config=ReplicaConfig(
        device="a100", network_device="a100_pairwise_nvlink",
        model_name="meta-llama/Llama-2-7b-hf",
    ))
    config = SimulationConfig(cluster_config=cluster, metrics_config=MetricsConfig(
        output_dir=str(tmp_path), write_metrics=False, store_plots=False,
        enable_op_level_tracing=True, enable_per_layer_expansion=True,
        num_requests_to_trace_per_layer=1,
    ))
    sink = _TraceStore()
    store = MetricsStore(config, {ClusterType.MONOLITHIC: cluster}, sink)
    attention_times = {
        operator.name: 0.0 for operator in DENSE_ATTENTION_FAMILY.e2e_trace_ops()
    }
    owner = _layer(
        7, "dense_attention", {**attention_times, "attn_prefill": 2.0},
        decode_draft_proposer_time=proposer_ms, mtp_terminal_overshoot_time=terminal_ms,
    )
    execution_time = owner
    if wrap_stage:
        other = _layer(
            9, "dense_attention", {**attention_times, "attn_prefill": 7.0},
            decode_draft_proposer_time=99.0, mtp_terminal_overshoot_time=99.0,
        )
        execution_time = StageExecutionTime((owner, other), stage_execution_time=owner)
    batch = BatchStage(
        batch_id=73, replica_id=0, pipeline_stage=0,
        execution_time=execution_time.total_time, model_execution_time=execution_time.model_time,
        requests=[Request(arrived_at=0.0, num_prefill_tokens=8, num_decode_tokens=1)],
        num_tokens=[8], request_is_decoding=[False], cluster_type=ClusterType.MONOLITHIC,
    )
    batch.on_schedule(1.0)

    store.on_replica_stage_schedule(
        time=1.0, replica_id=0, stage_id=0, batch_stage=batch,
        execution_time=execution_time, cluster_type=ClusterType.MONOLITHIC,
    )

    residuals = [
        ("decode_draft_proposer", proposer_ms, "mtp_draft_proposer", "draft_proposer"),
        ("mtp_terminal_overshoot", terminal_ms, "mtp_terminal_overshoot_compute", "terminal_overshoot"),
    ]
    expected_residuals = [item for item in residuals if item[1] > 0.0]
    events = sink.events
    assert [event.name for event in events] == [item[0] for item in expected_residuals] + [
        "attn_prefill"
    ] * (2 if wrap_stage else 1)
    cursor = 1.0
    for event, (name, duration, family, component) in zip(events, expected_residuals):
        assert (event.name, event.type, event.layer_id) == (name, "COMPUTE", -1)
        assert event.duration_ms == duration
        assert event.ts_start == pytest.approx(cursor)
        assert event.meta["residual_family"] == family
        assert event.meta["spec_decode_component"] == component
        cursor += duration * 1e-3
    for event, layer_id, duration in zip(events[len(expected_residuals):], (7, 9), (2.0, 7.0)):
        assert event.duration_ms == duration
        assert event.ts_start == pytest.approx(cursor)
        assert event.meta["tensor_shape"]
        assert event.meta["tensor_size_bytes"]
        if wrap_stage:
            assert event.layer_id == layer_id
            assert event.meta["global_layer_id"] == layer_id
            assert event.meta["attention_family_id"] == "dense_attention"
            assert event.meta["attention_variant_id"] == "standard"
        cursor += duration * 1e-3


@pytest.mark.parametrize("include_zero_cost_layer", [False, True])
def test_stage_op_level_traces_include_gdn_metadata_without_duplication(
    include_zero_cost_layer: bool,
) -> None:
    dense = _layer(
        0,
        "dense_attention",
        {"attn_kv_cache_save": 2.0, "attn_prefill": 3.0, "attn_decode": 5.0},
    )
    gdn = _layer(
        1,
        "gated_delta_net",
        {
            "gdn_input_projections": 11.0,
            "gdn_core_prefill": 13.0,
            "gdn_core_decode": 17.0,
            "gdn_output_projection": 19.0,
        },
        mlp_up_proj_time=3.0,
    )
    layers = [dense, gdn]
    if include_zero_cost_layer:
        layers.insert(
            1,
            _layer(
                2,
                "gated_delta_net",
                {name: 0.0 for name in (
                    "gdn_input_projections", "gdn_core_prefill",
                    "gdn_core_decode", "gdn_output_projection",
                )},
                add_ffn_residual_time=5.0,
            ),
        )
    stage = StageExecutionTime(tuple(layers), stage_execution_time=dense)
    store, _per_batch = _store()
    del store._emit_op_level_traces
    store._config.enable_op_level_tracing = True
    store._trace_store = _TraceStore()
    store._per_layer_traced_requests_by_cluster = {}
    store._cluster_configs = {
        ClusterType.MONOLITHIC: SimpleNamespace(
            replica_config=SimpleNamespace(
                model_config=None,
                attn_tensor_parallel_size=2,
                attn_dp=1,
                moe_tensor_parallel_size=1,
                moe_expert_parallel_size=1,
                num_pipeline_stages=1,
                model_name="synthetic",
            )
        )
    }
    model_config = SimpleNamespace(
        embedding_dim=16,
        num_q_heads=4,
        num_kv_heads=2,
        mlp_hidden_dim=32,
        num_experts=0,
        num_experts_per_tok=0,
        is_moe=False,
        model_type="synthetic",
        get_head_dim=lambda: 4,
        uses_mla=lambda: False,
    )
    replica_config = store._cluster_configs[ClusterType.MONOLITHIC].replica_config
    store._build_op_trace_context = lambda _batch, _cluster: OpTraceContext(
        cluster_type=ClusterType.MONOLITHIC,
        model_config=model_config,
        replica_config=replica_config,
        total_tokens=1,
        effective_tokens_compute=1,
        effective_tokens_transfer=1,
        effective_tokens_rounded=1,
        tokens_are_post_routing=False,
    )

    store._emit_op_level_traces(
        time=0.0,
        batch_stage=SimpleNamespace(
            _batch_id=7,
            request_ids=[],
            num_tokens=[1],
            effective_total_tokens_compute=1,
            effective_total_tokens_transfer=1,
            effective_total_tokens_rounded=1,
            tokens_are_post_routing=False,
        ),
        replica_id=0,
        execution_time=stage,
        cluster_type=ClusterType.MONOLITHIC,
        request_ids=[],
    )

    events = store._trace_store.events
    gdn_events = [event for event in events if event.name.startswith("gdn_")]
    assert [event.name for event in gdn_events] == [
        "gdn_input_projections",
        "gdn_core_prefill",
        "gdn_core_decode",
        "gdn_output_projection",
    ]
    assert [event.layer_id for event in gdn_events] == [-1, -1, -1, -1]
    assert [event.meta["global_layer_ids"] for event in gdn_events] == [[1]] * 4
    assert [event.duration_ms for event in gdn_events] == [11.0, 13.0, 17.0, 19.0]
    assert {event.meta["attention_family_id"] for event in gdn_events} == {
        "gated_delta_net"
    }
    mlp_events = [event for event in events if event.name == "mlp_up_proj"]
    assert len(mlp_events) == 1
    assert mlp_events[0].duration_ms == 3.0
    assert mlp_events[0].meta["global_layer_ids"] == [1]
    assert not any(event.name == "mlp_down_proj" for event in events)
    if include_zero_cost_layer:
        residual_events = [event for event in events if event.name == "add_ffn_residual"]
        assert len(residual_events) == 1
        assert residual_events[0].meta["global_layer_ids"] == [2]
        assert residual_events[0].ts_start == pytest.approx(
            mlp_events[0].ts_start + mlp_events[0].duration_ms * 1e-3
        )


def test_stage_component_ledger_preserves_family_names_and_owner_once() -> None:
    dense = _layer(
        0,
        "dense_attention",
        {
            "attn_kv_cache_save": 2.0,
            "attn_prefill": 3.0,
            "attn_decode": 5.0,
        },
    )
    gdn = _layer(
        1,
        "gated_delta_net",
        {
            "gdn_input_projections": 11.0,
            "gdn_core_prefill": 13.0,
            "gdn_core_decode": 17.0,
            "gdn_output_projection": 19.0,
        },
    )
    owner = _layer(
        0,
        "dense_attention",
        {
            "attn_kv_cache_save": 2.0,
            "attn_prefill": 3.0,
            "attn_decode": 5.0,
        },
        pipeline_parallel_communication_time=23.0,
    )
    stage = StageExecutionTime((owner, gdn), stage_execution_time=owner)

    ledger = MetricsStore.__new__(MetricsStore)._build_frontier_stage_batch_component_ledger(
        stage
    )

    assert ledger["gdn_core_prefill"] == 13.0
    assert ledger["gdn_core_decode"] == 17.0
    assert ledger["attention_prefill_execution_time"] == 3.0
    assert ledger["pipeline_parallel_communication_time"] == 23.0
    assert sum(ledger.values()) == stage.total_time * 1e3


@pytest.mark.parametrize("connector", ["none", "mooncake"])
def test_homogeneous_stage_projects_one_layer(monkeypatch, connector) -> None:
    from unittest.mock import Mock

    from frontier.config import global_vars

    monkeypatch.setattr(global_vars, "get_kv_connector", lambda: connector)
    source = _layer(
        0,
        "dense_attention",
        {
            "attn_kv_cache_save": 0.1,
            "attn_prefill": 0.3333333333,
            "attn_decode": 0.000000105,
            "emb": 1.25,
            "input_cast": 0.75,
            "final_residual": 0.5,
        },
        pipeline_parallel_communication_time=2.5,
        mlp_up_proj_time=0.1428571428,
        schedule_time=0.4,
        decode_draft_proposer_time=0.6,
        mtp_terminal_overshoot_time=0.8,
        attention_kv_cache_extract_execution_time=0.125 if connector == "mooncake" else 0.0,
    )
    source.add_kernel_gap(
        0.003,
        5.0,
        {"mlp_up_proj": 2.0, "input_cast": 2.0, "final_residual": 3.0},
    )
    homogeneous = StageExecutionTime.from_execution_time(
        source, num_layers=32, first_layer_id=4, layer_id_step=2,
    )
    unoptimized = StageExecutionTime(
        homogeneous.layer_execution_times,
        stage_execution_time=homogeneous.stage_execution_time,
    )
    store = MetricsStore.__new__(MetricsStore)
    project = Mock(wraps=store._build_frontier_stage_batch_component_ledger)
    monkeypatch.setattr(store, "_build_frontier_stage_batch_component_ledger", project)
    homogeneous_ledger = project(homogeneous)
    assert project.call_count == 2  # Stage and one layer.
    project.reset_mock()
    unoptimized_ledger = project(unoptimized)
    assert project.call_count == 1 + homogeneous.num_layers

    assert list(homogeneous_ledger.items()) == list(unoptimized_ledger.items())
    assert homogeneous_ledger["pipeline_parallel_communication_time"] == 2.5
    assert homogeneous_ledger["schedule_time"] == 0.4
    assert homogeneous_ledger["decode_draft_proposer_time"] == 0.6
    assert homogeneous_ledger["mtp_terminal_overshoot_time"] == 0.8
    assert homogeneous_ledger["emb"] == 1.25
    assert homogeneous_ledger["input_cast"] == 0.75
    assert homogeneous_ledger["final_residual"] == 0.5
    assert homogeneous_ledger["input_cast_kernel_gap_time"] == 0.006
    assert homogeneous_ledger["final_residual_kernel_gap_time"] == 0.009
    assert homogeneous_ledger["kernel_gap_time"] == round(0.021 * 32, 9)
    assert homogeneous.global_layer_ids == tuple(range(4, 68, 2))
    if connector == "mooncake":
        assert homogeneous_ledger["attention_kv_cache_extract_execution_time"] == 4.0
    else:
        assert "attention_kv_cache_extract_execution_time" not in homogeneous_ledger
    assert abs(round(sum(homogeneous_ledger.values()), 9) - round(homogeneous.total_time * 1e3, 9)) <= 1e-6


def test_same_family_layers_can_have_different_costs() -> None:
    layers = tuple(
        _layer(
            index, "dense_attention",
            {"attn_kv_cache_save": 1.0, "attn_prefill": cost, "attn_decode": 0.5},
            pipeline_parallel_communication_time=9.0,
        )
        for index, cost in enumerate((2.0, 5.0, 11.0))
    )
    stage = StageExecutionTime(layers)
    store = MetricsStore.__new__(MetricsStore)
    ledger = store._build_frontier_stage_batch_component_ledger(stage)
    assert ledger["attention_prefill_execution_time"] == 18.0
    assert ledger["pipeline_parallel_communication_time"] == 9.0
    assert sum(ledger.values()) == pytest.approx(stage.total_time * 1e3)


@pytest.mark.parametrize(("model_name", "tp", "ep", "expected"), [
    ("stepfun-ai/Step-5-Preview", 8, 16, {
        "total_parameters": 38_981_827_872,
        "total_memory_bytes": 43_585_517_952,
        "memory_accounting": "source-defined weight storage estimate; native allocation unverified",
        "breakdown": {
            "attention_parameters": 1_450_480_832,
            "attention_memory_bytes": 2_901_036_736,
            "ffn_parameters": 36_960_237_824,
            "ffn_memory_bytes": 38_887_965_696,
            "other_parameters": 571_109_216,
            "other_memory_bytes": 1_796_515_520,
        },
    }),
    ("qwen3-next-80b-a3b-instruct-reduced-l2", 1, 1, {
        "total_parameters": 3_261_071_360,
        "total_memory_bytes": 6_522_142_720,
        "breakdown": {
            "attention_parameters": 37_748_736,
            "attention_memory_bytes": 75_497_472,
            "ffn_parameters": 3_223_322_624,
            "ffn_memory_bytes": 6_446_645_248,
        },
    }),
])
def test_system_memory_export_preserves_source_and_legacy_numeric_metadata(
    model_name: str, tp: int, ep: int, expected: dict, tmp_path: Path,
) -> None:
    """CPU report regression; these estimates do not qualify native allocation."""

    replica = ReplicaConfig(
        model_name=model_name, device="h800", attn_tensor_parallel_size=tp,
        attn_dp=ep // tp, moe_tensor_parallel_size=1,
        moe_expert_parallel_size=ep, num_pipeline_stages=1,
        moe_all2all_backend="allgather_reducescatter",
    )
    cluster = ClusterConfig(
        replica_config=replica,
        execution_time_predictor_config=RandomForrestExecutionTimePredictorConfig(
            enable_dummy_mode=True,
        ),
    )
    config = SimulationConfig(
        cluster_config=cluster, vllm_version="v0.28.0",
        metrics_config=MetricsConfig(
            output_dir=str(tmp_path), write_metrics=True, store_plots=False,
        ),
    )
    store = MetricsStore(config, {ClusterType.MONOLITHIC: cluster})
    store._write_system_metrics()
    report = json.loads(
        (Path(config.metrics_config.output_dir) / "system_metrics.json").read_text()
    )
    memory = report["model_weight_memory"]["MONOLITHIC"]
    expected_breakdown = {
        **expected["breakdown"],
        "attention_memory_gb": expected["breakdown"]["attention_memory_bytes"] / 1024**3,
        "ffn_memory_gb": expected["breakdown"]["ffn_memory_bytes"] / 1024**3,
    }
    expected_memory = {
        **expected,
        "breakdown": expected_breakdown,
        "total_memory_gb": expected["total_memory_bytes"] / 1024**3,
        "memory_utilization_percent": expected["total_memory_bytes"] / 1024**3 / 80 * 100,
        "device_info": {
            "device_type": "H800", "total_device_memory_gb": 80.0,
            "num_replicas": 1, "expert_parallel_size": ep,
            "moe_tensor_parallel_size": 1,
        },
    }
    assert memory == expected_memory
    assert report["memory_utilization_percent"]["MONOLITHIC"] == (
        expected_memory["memory_utilization_percent"]
    )
