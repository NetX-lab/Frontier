"""Bit-for-bit parity and scheduler call-count guards for retained stage attention."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from frontier.config import (
    BaseModelConfig,
    MetricsConfig,
    RandomForrestExecutionTimePredictorConfig,
    ReplicaConfig,
    VllmV1SchedulerConfig,
)
from frontier.entities import Batch, DummyForwardBatch, ExecutionTime, Request
from frontier.execution_time_predictor.base_execution_time_predictor import (
    BaseExecutionTimePredictor,
)
from frontier.execution_time_predictor.sklearn_disaggregation_execution_time_predictor import (
    SklearnDisaggregationExecutionTimePredictor,
)
from frontier.execution_time_predictor.sklearn_moe_execution_time_predictor import (
    SklearnMoEExecutionTimePredictor,
)
from frontier.scheduler.cluster_scheduler.base_cluster_scheduler import (
    BaseClusterScheduler,
)
from frontier.scheduler.utils.collective_timing import (
    predict_and_record_stage_attention_layer,
    prepare_decode_final_timing,
    prepare_prefill_final_timing,
)
from frontier.scheduler.utils.decode_collective import handle_decode_sync_collective
from frontier.scheduler.utils.dp_dummy_forward import (
    advance_dummy_forward,
    start_dummy_forward,
)
from frontier.scheduler.utils.prefill_collective import handle_prefill_sync_collective
from frontier.types import ClusterType, MeasurementType


class _StubDisaggPredictor(SklearnDisaggregationExecutionTimePredictor):
    def _get_estimator(self):
        return None

    def _get_grid_search_params(self):
        return {}


class _StubMoEPredictor(SklearnMoEExecutionTimePredictor):
    def _get_estimator(self):
        return None

    def _get_grid_search_params(self):
        return {}


def _make_disagg_predictor(
    model_name: str,
    *,
    role: ClusterType,
    num_pipeline_stages: int = 1,
    dummy_mode: bool = False,
) -> _StubDisaggPredictor:
    model_config = BaseModelConfig.create_from_name(model_name)
    replica = ReplicaConfig(
        model_name=model_name,
        num_pipeline_stages=num_pipeline_stages,
        attn_tensor_parallel_size=2,
        moe_tensor_parallel_size=2,
        moe_expert_parallel_size=2,
    )
    replica.model_config = model_config
    predictor = object.__new__(_StubDisaggPredictor)
    BaseExecutionTimePredictor.__init__(
        predictor,
        RandomForrestExecutionTimePredictorConfig(enable_dummy_mode=dummy_mode),
        replica,
        VllmV1SchedulerConfig(),
        MetricsConfig(),
    )
    predictor._cluster_type = role
    predictor._enable_dummy_mode = dummy_mode
    predictor._dummy_execution_time = 2.5
    predictor._active_measurement_type = MeasurementType.CUDA_EVENT
    predictor._step_measurement_type = MeasurementType.CUDA_EVENT
    predictor._two_stream_eager_pricing = False
    predictor._kernel_gap_ms = None
    predictor._get_cluster_replica_config = lambda _role: SimpleNamespace(
        model_config=model_config,
        attn_tensor_parallel_size=2,
        moe_tensor_parallel_size=2,
        moe_expert_parallel_size=2,
        num_pipeline_stages=num_pipeline_stages,
    )
    return predictor


def _make_moe_predictor(
    model_name: str,
    *,
    num_pipeline_stages: int = 1,
    dummy_mode: bool = True,
) -> _StubMoEPredictor:
    is_step5 = "Step-5" in model_name
    model_config = BaseModelConfig.create_from_name(model_name)
    replica = ReplicaConfig(
        model_name=model_name,
        device="h800",
        network_device="h800_dgx",
        num_pipeline_stages=num_pipeline_stages,
        attn_tensor_parallel_size=16 if is_step5 else 2,
        moe_tensor_parallel_size=16 if is_step5 else 2,
        moe_expert_parallel_size=1 if is_step5 else 2,
        attention_backend="STEP5_DSA" if is_step5 else None,
        kv_cache_dtype="auto" if is_step5 else None,
    )
    replica.model_config = model_config
    predictor = object.__new__(_StubMoEPredictor)
    predictor._cluster_type = ClusterType.MONOLITHIC
    BaseExecutionTimePredictor.__init__(
        predictor,
        RandomForrestExecutionTimePredictorConfig(enable_dummy_mode=dummy_mode),
        replica,
        VllmV1SchedulerConfig(block_size=64 if is_step5 else 16),
        MetricsConfig(),
        cluster_type=ClusterType.MONOLITHIC,
    )
    predictor._enable_dummy_mode = dummy_mode
    predictor._dummy_execution_time = 1.75
    predictor._active_measurement_type = MeasurementType.CUDA_EVENT
    predictor._step_measurement_type = MeasurementType.CUDA_EVENT
    predictor._two_stream_eager_pricing = False
    predictor._kernel_gap_ms = None
    predictor._moe_routing_distribution_type = "uniform"
    predictor._block_size = 64 if is_step5 else 16
    predictor._step5_max_model_len = 8192
    return predictor


def _layer_execution_time(
    *,
    layer_id: int,
    include_stage_owned: bool,
    stage_num_layers: int = 1,
    heterogeneous: bool = False,
) -> ExecutionTime:
    attn_ms = 0.4 + (0.05 * layer_id if heterogeneous else 0.0)
    return ExecutionTime(
        num_layers_per_pipeline_stage=1,
        attention_rope_execution_time=0.1,
        attention_prefill_execution_time=attn_ms,
        attention_decode_execution_time=0.0,
        attention_kv_cache_save_execution_time=0.05,
        attention_layer_pre_proj_execution_time=0.15,
        attention_layer_post_proj_execution_time=0.12,
        attn_norm_time=0.03,
        mlp_norm_time=0.0,
        add_time=0.0,
        expert_parallel_communication_time=0.0,
        moe_gating_time=0.0,
        moe_shuffling_time=0.0,
        tensor_parallel_communication_time=0.08,
        attn_tensor_parallel_allreduce_time=0.08,
        pipeline_parallel_communication_time=0.6 if include_stage_owned else 0.0,
        schedule_time=0.35 if include_stage_owned else 0.0,
        prepare_inputs_e2e_time=0.22 if include_stage_owned else 0.0,
        sampler_e2e_time=0.18 if include_stage_owned else 0.0,
        process_model_outputs_time=0.11 if include_stage_owned else 0.0,
        ray_comm_time=0.0,
        forward_launch_time=0.9 if include_stage_owned else 0.0,
        decode_draft_proposer_time=0.45 if include_stage_owned else 0.0,
        mtp_terminal_overshoot_time=(
            0.25 * stage_num_layers if include_stage_owned else 0.0
        ),
        is_moe=True,
    )


def _assert_stage_parity(actual, expected) -> None:
    assert actual.global_layer_ids == expected.global_layer_ids
    assert actual.num_layers == expected.num_layers
    assert actual.model_time_ms == expected.model_time_ms
    assert actual.model_time == expected.model_time
    assert actual.total_time == expected.total_time
    assert actual.pipeline_time == expected.pipeline_time
    assert actual.forward_preparation_time == expected.forward_preparation_time
    assert actual.forward_launch_time == expected.forward_launch_time
    assert actual.forward_launch_stall_time(0.0005) == expected.forward_launch_stall_time(
        0.0005
    )
    assert actual.embedding_time == expected.embedding_time
    assert actual.embedding_allreduce_time == expected.embedding_allreduce_time
    assert actual.input_cast_time == expected.input_cast_time
    assert actual.final_residual_time == expected.final_residual_time
    assert actual.decode_draft_proposer_time == expected.decode_draft_proposer_time
    assert actual.mtp_terminal_overshoot_time == expected.mtp_terminal_overshoot_time
    assert dict(actual.op_times) == dict(expected.op_times)
    for actual_layer, expected_layer in zip(
        actual.layer_execution_times, expected.layer_execution_times
    ):
        assert actual_layer.global_layer_id == expected_layer.global_layer_id
        assert (
            actual_layer.get_single_layer_block_time()
            == expected_layer.get_single_layer_block_time()
        )
        assert actual_layer.schedule_time == expected_layer.schedule_time


@pytest.mark.parametrize("role", [ClusterType.PREFILL, ClusterType.DECODE])
@pytest.mark.parametrize("heterogeneous", [False, True])
@pytest.mark.parametrize("stage_id", [0, 1])
@pytest.mark.parametrize("log_level", [logging.INFO, logging.WARNING])
def test_disaggregation_retained_stage_attention_matches_direct_stage_bit_for_bit(
    role: ClusterType,
    heterogeneous: bool,
    stage_id: int,
    log_level: int,
    caplog,
) -> None:
    predictor = _make_disagg_predictor(
        "Qwen3-30B-A3B-tiny", role=role, num_pipeline_stages=2
    )
    num_layers = 2
    stage_layer_start = stage_id * num_layers
    calls: list[tuple[int, bool]] = []

    def price(_predict, _batch, _stage, _role, layer_id, *args, include_stage_owned):
        calls.append((layer_id, include_stage_owned))
        return _layer_execution_time(
            layer_id=layer_id,
            include_stage_owned=include_stage_owned,
            heterogeneous=heterogeneous,
        )

    predictor._predict_layer_with_kernel_gap = price
    for module in (
        "sklearn_execution_time_predictor",
        "sklearn_disaggregation_execution_time_predictor",
    ):
        caplog.set_level(log_level, logger=f"frontier.execution_time_predictor.{module}")

    batch = Batch(0, [Request(0.0, 16, 4)], [16], is_moe=True)
    expected_full = predictor.predict_stage_execution_time(
        batch,
        stage_id,
        role,
        num_layers=num_layers,
        layer_id=stage_layer_start,
        include_ffn=False,
    )
    expected_terminal = predictor.predict_stage_execution_time(
        batch,
        stage_id,
        role,
        num_layers=1,
        layer_id=stage_layer_start + num_layers - 1,
        include_ffn=False,
    )

    calls.clear()
    retained = [
        predictor.predict_stage_attention_layer_execution_time(
            batch,
            stage_id,
            role,
            layer_id=stage_layer_start + offset,
            stage_layer_start=stage_layer_start,
            stage_num_layers=num_layers,
        )
        for offset in range(num_layers)
    ]
    assert calls == [
        (stage_layer_start, True),
        (stage_layer_start + 1, False),
    ]

    actual_full = predictor.assemble_stage_attention_execution_time(
        batch,
        stage_id,
        role,
        stage_layer_start=stage_layer_start,
        stage_num_layers=num_layers,
        layer_stages=retained,
    )
    actual_terminal = predictor.terminal_stage_attention_execution_time(
        batch,
        stage_id,
        role,
        stage_layer_start=stage_layer_start,
        stage_num_layers=num_layers,
        layer_stages=retained,
    )
    assert len(calls) == num_layers, "Assembly and terminal view must not re-predict layers"
    _assert_stage_parity(actual_full, expected_full)

    components_ms = [
        entry.get_single_layer_attention_scope_time() for entry in retained
    ]
    assert prepare_prefill_final_timing(
        actual_terminal, components_ms, 1.05, 1.0, 1.00022
    ) == prepare_prefill_final_timing(
        expected_terminal, components_ms, 1.05, 1.0, 1.00022
    )
    assert prepare_decode_final_timing(
        actual_full, 0.04978
    ) == prepare_decode_final_timing(expected_full, 0.04978)


@pytest.mark.parametrize(
    ("stage_layer_start", "num_layers"),
    [(0, 92), (0, 4), (88, 4)],
)
def test_step5_dummy_stage_attention_retention_matches_direct_stage(
    stage_layer_start: int,
    num_layers: int,
) -> None:
    predictor = _make_moe_predictor(
        "stepfun-ai/Step-5-Preview",
        num_pipeline_stages=1,
        dummy_mode=True,
    )
    stage_id = 0
    batch = Batch(0, [Request(0.0, 16, 4)], [16], is_moe=True)

    expected_full = predictor.predict_stage_execution_time(
        batch,
        stage_id,
        ClusterType.MONOLITHIC,
        num_layers=num_layers,
        layer_id=stage_layer_start,
        include_ffn=False,
    )
    expected_terminal = predictor.predict_stage_execution_time(
        batch,
        stage_id,
        ClusterType.MONOLITHIC,
        num_layers=1,
        layer_id=stage_layer_start + num_layers - 1,
        include_ffn=False,
    )

    retained = [
        predictor.predict_stage_attention_layer_execution_time(
            batch,
            stage_id,
            ClusterType.MONOLITHIC,
            layer_id=stage_layer_start + offset,
            stage_layer_start=stage_layer_start,
            stage_num_layers=num_layers,
        )
        for offset in range(num_layers)
    ]
    assert (
        retained[0].get_single_layer_attention_scope_time()
        == predictor.predict_stage_execution_time(
            batch,
            stage_id,
            ClusterType.MONOLITHIC,
            num_layers=1,
            layer_id=stage_layer_start,
            include_ffn=False,
        ).get_single_layer_attention_scope_time()
    )
    actual_full = predictor.assemble_stage_attention_execution_time(
        batch,
        stage_id,
        ClusterType.MONOLITHIC,
        stage_layer_start=stage_layer_start,
        stage_num_layers=num_layers,
        layer_stages=retained,
    )
    actual_terminal = predictor.terminal_stage_attention_execution_time(
        batch,
        stage_id,
        ClusterType.MONOLITHIC,
        stage_layer_start=stage_layer_start,
        stage_num_layers=num_layers,
        layer_stages=retained,
    )
    _assert_stage_parity(actual_full, expected_full)

    components_ms = [
        entry.get_single_layer_attention_scope_time() for entry in retained
    ]
    assert prepare_prefill_final_timing(
        actual_terminal, components_ms, 2.0, 1.0, 1.01
    ) == prepare_prefill_final_timing(
        expected_terminal, components_ms, 2.0, 1.0, 1.01
    )


def test_moe_mtp_terminal_overshoot_scales_with_stage_num_layers_when_retained() -> None:
    predictor = _make_moe_predictor(
        "Qwen3-30B-A3B-tiny", num_pipeline_stages=1, dummy_mode=False
    )
    seen_calls: list[tuple[int, bool, int]] = []

    def price(
        _predict,
        _batch,
        _stage,
        _role,
        layer_id,
        _include_moe,
        _include_ffn,
        _include_attention,
        _cache,
        *,
        include_stage_owned,
        stage_num_layers,
    ):
        seen_calls.append((layer_id, include_stage_owned, stage_num_layers))
        return _layer_execution_time(
            layer_id=layer_id,
            include_stage_owned=include_stage_owned,
            stage_num_layers=stage_num_layers,
            heterogeneous=True,
        )

    predictor._predict_layer_with_kernel_gap = price
    batch = Batch(0, [Request(0.0, 16, 4)], [16], is_moe=True)
    expected = predictor.predict_stage_execution_time(
        batch, 0, ClusterType.MONOLITHIC, num_layers=4, layer_id=0, include_ffn=False
    )

    seen_calls.clear()
    retained = [
        predictor.predict_stage_attention_layer_execution_time(
            batch,
            0,
            ClusterType.MONOLITHIC,
            layer_id=offset,
            stage_layer_start=0,
            stage_num_layers=4,
        )
        for offset in range(4)
    ]
    assert seen_calls == [
        (0, True, 4),
        (1, False, 1),
        (2, False, 1),
        (3, False, 1),
    ]
    assembled = predictor.assemble_stage_attention_execution_time(
        batch,
        0,
        ClusterType.MONOLITHIC,
        stage_layer_start=0,
        stage_num_layers=4,
        layer_stages=retained,
    )
    _assert_stage_parity(assembled, expected)


@pytest.mark.parametrize("reporting_enabled", [False, True])
def test_prefill_collective_forward_prices_each_layer_once_and_clears_batch_state(
    reporting_enabled: bool,
) -> None:
    predictor = _make_disagg_predictor(
        "Qwen3-30B-A3B-tiny", role=ClusterType.PREFILL, num_pipeline_stages=1
    )
    predictor._num_layers_per_pipeline_stage = 4
    layer_calls: list[tuple[int, bool]] = []

    def price(_predict, _batch, _stage, _role, layer_id, *args, include_stage_owned):
        layer_calls.append((layer_id, include_stage_owned))
        return _layer_execution_time(
            layer_id=layer_id, include_stage_owned=include_stage_owned
        )

    predictor._predict_layer_with_kernel_gap = price
    stage_scheduler = SimpleNamespace(
        _execution_time_predictor=predictor,
        is_last_stage=True,
        predict_and_create_stage=lambda _b, skip_get_execution_time=False: (
            SimpleNamespace(
                on_schedule=lambda _t: None,
                override_execution_time=lambda _t: None,
                override_model_execution_time=lambda _t: None,
            ),
            None,
        ),
    )
    scheduler = SimpleNamespace(
        _cluster_type=ClusterType.PREFILL,
        _predictor=predictor,
        get_pipeline_stage_layer_bounds=BaseClusterScheduler.get_pipeline_stage_layer_bounds,
        _restore_forward_step_full_stage_owners=lambda **_kw: True,
        get_replica_stage_scheduler=lambda *_a: stage_scheduler,
        _create_prefill_corrected_execution_time_for_metrics=lambda _b, _s, et: et,
        _should_trigger_kv_transfer=lambda _b: False,
    )
    metrics_store = Mock(stage_execution_reporting_enabled=reporting_enabled)

    batch = Batch(0, [Request(0.0, 16, 4)], [16], is_moe=True)
    batch._prefill_stage_start_time = 1.0
    first_et = predict_and_record_stage_attention_layer(
        predictor,
        batch,
        0,
        ClusterType.PREFILL,
        layer_id=0,
        stage_layer_start=0,
        stage_num_layers=4,
    )
    batch._forward_launch_start_time = 1.0 + first_et.forward_preparation_time * 1e-3
    batch._prefill_model_execution_components_ms_by_stage = {
        0: [first_et.get_single_layer_attention_scope_time()]
    }

    now = 1.01
    for completed_layer in range(4):
        events = handle_prefill_sync_collective(
            scheduler,
            now,
            replica_id=0,
            stage_id=0,
            batch_global_id=batch.id,
            sync_stage="post_moe",
            layer_id=completed_layer,
            metrics_store=metrics_store,
            direct_batch=batch,
            owners_restored=True,
        )
        assert len(events) == 1
        now += 0.01

    assert layer_calls == [(0, True), (1, False), (2, False), (3, False)]
    assert not hasattr(batch, "_stage_attention_layer_timings_by_stage")
    metrics_store.on_replica_stage_schedule.assert_called_once()
    payload = metrics_store.on_replica_stage_schedule.call_args.args[4]
    assert (payload is not None) is reporting_enabled


def test_decode_and_dummy_forwards_price_each_layer_once_and_clear_batch_state() -> None:
    predictor = _make_disagg_predictor(
        "Qwen3-30B-A3B-tiny", role=ClusterType.DECODE, num_pipeline_stages=1
    )
    predictor._num_layers_per_pipeline_stage = 4
    predictor.requires_forward_start_agreement = True
    layer_calls: list[tuple[int, bool]] = []

    def price(_predict, _batch, _stage, _role, layer_id, *args, include_stage_owned):
        layer_calls.append((layer_id, include_stage_owned))
        return _layer_execution_time(
            layer_id=layer_id, include_stage_owned=include_stage_owned
        )

    predictor._predict_layer_with_kernel_gap = price
    stage_scheduler = SimpleNamespace(
        _execution_time_predictor=predictor,
        is_last_stage=True,
        predict_and_create_stage=lambda _b, skip_get_execution_time=False: (
            SimpleNamespace(
                on_schedule=lambda _t: None,
                override_execution_time=lambda _t: None,
                override_model_execution_time=lambda _t: None,
            ),
            None,
        ),
    )
    scheduler = SimpleNamespace(
        _cluster_type=ClusterType.DECODE,
        _predictor=predictor,
        _replica_dp_size=1,
        _config=SimpleNamespace(
            replica_config=SimpleNamespace(
                model_config=SimpleNamespace(num_layers=4)
            )
        ),
        get_pipeline_stage_layer_bounds=BaseClusterScheduler.get_pipeline_stage_layer_bounds,
        _restore_forward_step_full_stage_owners=lambda **_kw: True,
        get_replica_stage_scheduler=lambda *_a: stage_scheduler,
        _record_mtp_terminal_completion_delay=lambda *_a: None,
        _create_prefill_corrected_execution_time_for_metrics=lambda _b, _s, et: et,
    )
    metrics_store = Mock()

    req = Request(0.0, 16, 4)
    req._is_prefill_complete = True
    req._num_processed_tokens = 16
    batch = Batch(1, [req], [1], is_moe=True)
    batch._decode_ep_wave_lane_times_ms = {0: 0.2}
    batch._decode_stage_start_time = 2.0
    first_et = predict_and_record_stage_attention_layer(
        predictor,
        batch,
        0,
        ClusterType.DECODE,
        layer_id=0,
        stage_layer_start=0,
        stage_num_layers=4,
    )
    batch._forward_launch_start_time = 2.0 + first_et.forward_preparation_time * 1e-3

    now = 2.005
    for completed_layer in range(4):
        events = handle_decode_sync_collective(
            scheduler,
            now,
            replica_id=1,
            stage_id=0,
            batch_global_id=batch.id,
            sync_stage="post_moe",
            layer_id=completed_layer,
            metrics_store=metrics_store,
            direct_batch=batch,
            owners_restored=True,
        )
        assert len(events) == 1
        now += 0.005

    assert layer_calls == [(0, True), (1, False), (2, False), (3, False)]
    assert req.completed_layer_count == 4
    assert not hasattr(batch, "_stage_attention_layer_timings_by_stage")

    # Dummy forward also retains its 4 per-layer attention records and pops them at completion.
    layer_calls.clear()
    dummy = DummyForwardBatch(1, 0, 0)
    dummy._stage_owner_replica_local_id = 0
    start_events = start_dummy_forward(scheduler, 3.0, 1, 0, dummy)
    assert len(start_events) == 1
    for next_layer in range(1, 5):
        end_events = advance_dummy_forward(
            scheduler,
            time=3.0 + next_layer * 0.002,
            replica_id=1,
            stage_id=0,
            dummy_forward=dummy,
            next_layer_id=next_layer,
            stage_layer_end=4,
            owners_restored=True,
        )
        assert len(end_events) == 1
    assert layer_calls == [(0, True), (1, False), (2, False), (3, False)]
    assert not hasattr(dummy, "_stage_attention_layer_timings_by_stage")
