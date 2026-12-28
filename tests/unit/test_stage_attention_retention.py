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
    SpeculativeDecodingConfig,
    VllmV1SchedulerConfig,
)
from frontier.entities import (
    Batch,
    DummyForwardBatch,
    EPBatchGroup,
    ExecutionTime,
    Request,
    StageExecutionTime,
)
from frontier.entities.batch import SpecDecodeBatchMetadata
from frontier.entities.time_components import AttentionTime
from frontier.execution_time_predictor.base_execution_time_predictor import (
    BaseExecutionTimePredictor,
)
from frontier.execution_time_predictor.sklearn_disaggregation_execution_time_predictor import (
    SklearnDisaggregationExecutionTimePredictor,
)
from frontier.execution_time_predictor.sklearn_execution_time_predictor import (
    SklearnExecutionTimePredictor,
)
from frontier.execution_time_predictor.sklearn_moe_execution_time_predictor import (
    SklearnMoEExecutionTimePredictor,
)
from frontier.metrics.metrics_store import MetricsStore
from frontier.scheduler.cluster_scheduler.base_cluster_scheduler import (
    BaseClusterScheduler,
)
from frontier.scheduler.utils.collective_timing import (
    _can_retain_stage_attention,
    attention_delay_seconds,
    pop_stage_attention_timings,
    predict_and_record_stage_attention_layer,
    prepare_decode_final_timing,
    prepare_prefill_final_timing,
    resolve_full_stage_attention_timing,
    resolve_terminal_stage_attention_timing,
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
    assert (
        actual_terminal.global_layer_ids
        == expected_terminal.global_layer_ids
        == (stage_layer_start + num_layers - 1,)
    )
    assert actual_terminal.final_residual_time == expected_terminal.final_residual_time
    assert (
        actual_terminal.final_residual_kernel_gap_time
        == expected_terminal.final_residual_kernel_gap_time
    )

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
    assert (
        actual_terminal.global_layer_ids
        == expected_terminal.global_layer_ids
        == (stage_layer_start + num_layers - 1,)
    )
    assert actual_terminal.final_residual_time == expected_terminal.final_residual_time
    assert (
        actual_terminal.final_residual_kernel_gap_time
        == expected_terminal.final_residual_kernel_gap_time
    )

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
    predictor.uses_step5_role_measurement_families = True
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


@pytest.mark.parametrize("log_level", [logging.INFO, logging.WARNING])
def test_mtp_spec_decode_decode_forward_bypasses_retention_and_preserves_batch_ids(
    monkeypatch,
    caplog,
    log_level: int,
) -> None:
    from predictor_cache_fixtures import CacheFixturePredictor

    def _run_step(*, use_collective_helpers: bool):
        monkeypatch.setattr(Batch, "_id", -1)
        monkeypatch.setattr(Request, "_id", -1)
        predictor = CacheFixturePredictor()
        predictor._enable_dummy_mode = False
        predictor._num_layers_per_pipeline_stage = 2
        predictor._replica_config.model_name = "Qwen/Qwen3-30B-A3B"
        predictor._replica_config.speculative_decoding_config = SpeculativeDecodingConfig(
            method="qwen3_moe_mtp",
            num_speculative_tokens=2,
            mtp_n_predict=1,
            mtp_num_layers=1,
        )
        for name in (
            "_require_predictions_for_measurement_type",
            "_activate_measurement_type",
            "_emit_cuda_graph_activation_records",
        ):
            monkeypatch.setattr(predictor, name, lambda *args, **kwargs: None)
        monkeypatch.setattr(
            predictor,
            "predict_attention_layer_time",
            lambda *args, **kwargs: AttentionTime(attention_decode_execution_time=2.0),
        )
        for name in (
            "_get_gating_linear_time",
            "_get_gating_routing_topk_time",
            "_get_moe_shuffling_time",
            "_get_grouped_gemm_time",
            "_get_mlp_norm_layer_act_execution_time",
            "_get_add_layer_act_execution_time",
        ):
            monkeypatch.setattr(predictor, name, lambda *args, **kwargs: 1.0)
        monkeypatch.setattr(
            predictor, "_predict_mtp_terminal_row_time_ms", lambda **_kw: 0.75
        )
        monkeypatch.setattr(
            predictor, "_predict_mtp_structural_step_time_ms", lambda **_kw: 0.5
        )
        stage_owned: list[tuple[int, int]] = []
        priced: list[int] = []
        orig_terminal = predictor._get_mtp_terminal_overshoot_time
        orig_layer = predictor._predict_moe_layer_execution_time
        monkeypatch.setattr(
            predictor,
            "_get_mtp_terminal_overshoot_time",
            lambda b, **kw: (
                stage_owned.append((kw["layer_id"], kw["num_layers"]))
                if b is batch
                else None,
                orig_terminal(b, **kw),
            )[1],
        )
        monkeypatch.setattr(
            predictor,
            "_predict_moe_layer_execution_time",
            lambda b, *a, **kw: (
                priced.append(a[2]) if b is batch else None,
                orig_layer(b, *a, **kw),
            )[1],
        )

        req = Request(0.0, 8, 2, num_processed_tokens=8)
        req._is_prefill_complete = True
        batch = Batch(0, [req], [3], is_moe=True)
        batch.spec_decode_metadata = SpecDecodeBatchMetadata(
            method="qwen3_moe_mtp",
            planned_draft_tokens_per_request=[2],
            verify_tokens_per_request=[3],
            accepted_draft_tokens_per_request=[0],
            rejected_draft_tokens_per_request=[2],
            committed_tokens_per_request=[1],
            uses_lookahead_slots=True,
            terminal_overshoot_planned_draft_tokens_per_request=[[0]],
            terminal_overshoot_verify_tokens_per_request=[[1]],
            terminal_overshoot_accepted_draft_tokens_per_request=[[0]],
            terminal_overshoot_rejected_draft_tokens_per_request=[[0]],
            terminal_overshoot_raw_committed_tokens_per_request=[[1]],
        )
        assert _can_retain_stage_attention(predictor, batch) is False
        with pytest.raises(ValueError, match="spec_decode_metadata"):
            predictor.predict_stage_attention_layer_execution_time(
                batch,
                0,
                ClusterType.MONOLITHIC,
                layer_id=0,
                stage_layer_start=0,
                stage_num_layers=2,
            )

        caplog.clear()
        caplog.set_level(
            log_level,
            logger="frontier.execution_time_predictor.sklearn_moe_execution_time_predictor",
        )
        if use_collective_helpers:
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
                _cluster_type=ClusterType.MONOLITHIC,
                _predictor=predictor,
                _replica_dp_size=1,
                _config=SimpleNamespace(
                    replica_config=SimpleNamespace(
                        model_config=SimpleNamespace(num_layers=2)
                    )
                ),
                get_pipeline_stage_layer_bounds=BaseClusterScheduler.get_pipeline_stage_layer_bounds,
                _restore_forward_step_full_stage_owners=lambda **_kw: True,
                get_replica_stage_scheduler=lambda *_a: stage_scheduler,
                _record_mtp_terminal_completion_delay=lambda *_a: None,
                _create_prefill_corrected_execution_time_for_metrics=lambda _b, _s, et: et,
            )
            first_et = predict_and_record_stage_attention_layer(
                predictor,
                batch,
                0,
                ClusterType.MONOLITHIC,
                layer_id=0,
                stage_layer_start=0,
                stage_num_layers=2,
            )
            assert not hasattr(batch, "_stage_attention_layer_timings_by_stage")
            batch._decode_ep_wave_lane_times_ms = {0: 0.2}
            batch._decode_stage_start_time = 1.0
            batch._forward_launch_start_time = (
                1.0 + first_et.forward_preparation_time * 1e-3
            )
            for completed_layer in range(2):
                events = handle_decode_sync_collective(
                    scheduler,
                    1.005 + completed_layer * 0.005,
                    replica_id=0,
                    stage_id=0,
                    batch_global_id=batch.id,
                    sync_stage="post_moe",
                    layer_id=completed_layer,
                    metrics_store=Mock(),
                    direct_batch=batch,
                    owners_restored=True,
                )
                assert len(events) == 1
            assert not hasattr(batch, "_stage_attention_layer_timings_by_stage")
        else:
            predictor.predict_stage_execution_time(
                batch, 0, ClusterType.MONOLITHIC, num_layers=1, layer_id=0, include_ffn=False
            )
            predictor.predict_stage_execution_time(
                batch, 0, ClusterType.MONOLITHIC, num_layers=1, layer_id=1, include_ffn=False
            )
            predictor.predict_stage_execution_time(
                batch, 0, ClusterType.MONOLITHIC, num_layers=2, layer_id=0, include_ffn=False
            )
        spec_logs = [
            rec.getMessage()
            for rec in caplog.records
            if "[SPEC_DECODE]" in rec.getMessage()
        ]
        from functools import partial
        from frontier.moe_ep_workload import materialize_layer_ep_workload
        from frontier.scheduler.utils.batch_builders import build_ep_lane_batch

        next_batch = Batch(0, [Request(1.0, 4, 2)], [4], is_moe=True)
        next_batch.on_schedule(2.0)
        workload = materialize_layer_ep_workload(
            routing_ratios={0: 0.5, 1: 0.5},
            target_replica_id=0,
            global_layer_id=0,
            routing_token_count=4,
            router_topk=1,
            total_expert_num=2,
            moe_expert_parallel_size=2,
            expert_to_ep={0: 0, 1: 1},
        )
        ep_lane = build_ep_lane_batch(
            source_batch=next_batch,
            layer_id=0,
            ep_id=0,
            layer_workload=workload,
            create_batch_group=partial(
                EPBatchGroup, cluster_type=ClusterType.MONOLITHIC, is_moe=True
            ),
            cluster_type=ClusterType.MONOLITHIC,
        )

        # Verify MetricsStore.on_batch_end max_batch_index gate matches identically.
        recorded_batch_ids: list[int] = []
        store = object.__new__(MetricsStore)
        store._config = MetricsConfig(
            max_batch_index=next_batch.id - 1,
            store_utilization_metrics=False,
            store_batch_metrics=True,
        )
        store._update_per_token_execution_times = lambda *_a: None
        store._push_metric = lambda _metric, batch_id, *_a: recorded_batch_ids.append(
            batch_id
        )
        store.on_batch_end(2.5, next_batch, 0, 10, ClusterType.MONOLITHIC)
        return (
            stage_owned,
            priced,
            next_batch.id,
            ep_lane.id,
            recorded_batch_ids,
            spec_logs,
        )

    actual = _run_step(use_collective_helpers=True)
    expected = _run_step(use_collective_helpers=False)
    assert actual == expected
    assert actual[0] == [(0, 1), (1, 1), (0, 2)]
    assert actual[1] == [0, 1, 0, 1]
    assert actual[2] == 10
    assert actual[3] == 11
    assert actual[4] == []


def test_custom_predictors_and_mocks_preserve_terminal_ownership_and_original_api() -> None:
    batch = Batch(0, [Request(0.0, 16, 4)], [16], is_moe=True)

    # 1. Plain unittest.mock.Mock configured only via predict_stage_execution_time.
    mock_predictor = Mock()
    mock_predictor.predict_stage_execution_time.return_value.get_single_layer_attention_scope_time.return_value = (
        2.0
    )
    assert _can_retain_stage_attention(mock_predictor, batch) is False
    delay = attention_delay_seconds(
        predict_and_record_stage_attention_layer(
            mock_predictor,
            batch,
            0,
            ClusterType.DECODE,
            layer_id=0,
            stage_layer_start=0,
            stage_num_layers=2,
        )
    )
    assert delay == 0.002
    assert mock_predictor.predict_stage_execution_time.call_count == 1
    assert not hasattr(batch, "_stage_attention_layer_timings_by_stage")

    # 2. Custom BaseExecutionTimePredictor and custom SklearnMoEExecutionTimePredictor
    # subclasses that override only predict_stage_execution_time and attach final_residual
    # to the terminal physical layer (with equal 2.0 ms transformer block times).
    def _custom_stage_timing(layer_id: int, num_layers: int) -> StageExecutionTime:
        layers = []
        for offset in range(num_layers):
            gid = layer_id + offset
            et = ExecutionTime(
                num_layers_per_pipeline_stage=1,
                attention_rope_execution_time=0.0,
                attention_kv_cache_save_execution_time=0.0,
                attention_decode_execution_time=0.0,
                attention_prefill_execution_time=2.0,
                attention_layer_pre_proj_execution_time=0.0,
                attention_layer_post_proj_execution_time=0.0,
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
                prepare_inputs_e2e_time=0.0,
                process_model_outputs_time=0.0,
                ray_comm_time=0.0,
                is_moe=True,
                global_layer_id=gid,
                attention_family_id="standard_causal",
                attention_variant_id="standard_causal",
                op_times={"final_residual": 5.0} if gid == 1 else None,
            )
            layers.append(et)
        return StageExecutionTime(layers, stage_execution_time=layers[-1])

    def _custom_predict(
        self, _batch, _stage_id, cluster_type=ClusterType.PREFILL, num_layers=1, layer_id=0, **_kw
    ):
        del cluster_type
        self.calls.append((layer_id, num_layers))
        return _custom_stage_timing(layer_id, num_layers)

    _CustomBasePredictor = type(
        "_CustomBasePredictor",
        (BaseExecutionTimePredictor,),
        {
            **{
                name: (lambda self, *_a, **_kw: 0.0)
                for name in BaseExecutionTimePredictor.__abstractmethods__
            },
            "predict_stage_execution_time": _custom_predict,
        },
    )

    class _CustomMoESubclass(_StubMoEPredictor):
        predict_stage_execution_time = _custom_predict

    custom_base = object.__new__(_CustomBasePredictor)
    custom_base.calls = []
    custom_moe = object.__new__(_CustomMoESubclass)
    custom_moe.calls = []
    for custom_predictor in (custom_base, custom_moe):
        assert _can_retain_stage_attention(custom_predictor, batch) is False
        for layer_id in (0, 1):
            predict_and_record_stage_attention_layer(
                custom_predictor,
                batch,
                0,
                ClusterType.PREFILL,
                layer_id=layer_id,
                stage_layer_start=0,
                stage_num_layers=2,
            )
        retained = pop_stage_attention_timings(
            batch, 0, stage_layer_start=0, stage_num_layers=2
        )
        assert retained is None
        terminal = resolve_terminal_stage_attention_timing(
            custom_predictor,
            batch,
            0,
            ClusterType.PREFILL,
            stage_layer_start=0,
            stage_num_layers=2,
            retained_layers=retained,
        )
        assert terminal.global_layer_ids == (1,)
        assert (
            prepare_prefill_final_timing(
                terminal, [2.0, 2.0], 1.0, 0.0, 0.0
            ).completion_time
            == 1.005
        )
        full = resolve_full_stage_attention_timing(
            custom_predictor,
            batch,
            0,
            ClusterType.PREFILL,
            stage_layer_start=0,
            stage_num_layers=2,
            retained_layers=retained,
        )
        assert full.global_layer_ids == (0, 1)
        assert custom_predictor.calls == [(0, 1), (1, 1), (1, 1), (0, 2)]

    # 3. Built-in capability gating: monolithic dense SklearnExecutionTimePredictor,
    # dense SklearnDisaggregationExecutionTimePredictor, and monkey-patched instances
    # all opt out, while non-Step5 MoE terminal views always preserve last-layer identity.
    class _StubDensePredictor(SklearnExecutionTimePredictor):
        def _get_estimator(self):
            return None

        def _get_grid_search_params(self):
            return {}

    dense_monolithic = object.__new__(_StubDensePredictor)
    assert _can_retain_stage_attention(dense_monolithic, batch) is False

    dense_disagg = _make_disagg_predictor(
        "meta-llama/Llama-2-7b-hf", role=ClusterType.PREFILL, num_pipeline_stages=1
    )
    assert _can_retain_stage_attention(dense_disagg, batch) is False
    with pytest.raises(ValueError, match="requires an MoE model"):
        dense_disagg.predict_stage_attention_layer_execution_time(
            batch,
            0,
            ClusterType.PREFILL,
            layer_id=0,
            stage_layer_start=0,
            stage_num_layers=2,
        )

    moe_predictor = _make_moe_predictor("Qwen3-30B-A3B-tiny", dummy_mode=True)
    assert _can_retain_stage_attention(moe_predictor, batch) is True
    layer0 = _layer_execution_time(layer_id=0, include_stage_owned=True).as_single_layer(
        global_layer_id=0,
        attention_family_id="standard_causal",
        attention_variant_id="standard_causal",
    )
    layer1 = _layer_execution_time(layer_id=1, include_stage_owned=False).as_single_layer(
        global_layer_id=1,
        attention_family_id="standard_causal",
        attention_variant_id="standard_causal",
    )
    retained_equal = [StageExecutionTime([layer0]), StageExecutionTime([layer1])]
    terminal_equal = moe_predictor.terminal_stage_attention_execution_time(
        batch,
        0,
        ClusterType.MONOLITHIC,
        stage_layer_start=0,
        stage_num_layers=2,
        layer_stages=retained_equal,
    )
    assert terminal_equal.global_layer_ids == (1,)

    moe_predictor.predict_stage_execution_time = lambda *_a, **_kw: retained_equal[0]
    assert _can_retain_stage_attention(moe_predictor, batch) is False


def test_class_level_patches_and_fallback_calling_conventions_match_baseline() -> None:
    """Class-level patch.object replacements and positional-only/keyword-only custom predictors work cleanly."""
    from unittest.mock import Mock, patch

    req = Request(0.0, 8, 4)
    req._is_prefill_complete = True
    req._num_processed_tokens = 8
    batch = Batch(0, [req], [1], is_moe=True)

    # 1. Class-level patch.object on SklearnMoEExecutionTimePredictor is honored by decode sync
    moe_predictor = _make_moe_predictor("Qwen3-30B-A3B-tiny", dummy_mode=True)
    moe_predictor._num_layers_per_pipeline_stage = 2
    orig_moe_predict = SklearnMoEExecutionTimePredictor.predict_stage_execution_time
    patched_calls: list[tuple[int, int]] = []

    def _scaled_moe_predict(self, b, s, c, num_layers=1, layer_id=0, **kw):
        patched_calls.append((layer_id, num_layers))
        orig_dummy = self._dummy_execution_time
        self._dummy_execution_time = orig_dummy * 2.0
        try:
            return orig_moe_predict(
                self, b, s, c, num_layers=num_layers, layer_id=layer_id, **kw
            )
        finally:
            self._dummy_execution_time = orig_dummy

    unpatched_first = predict_and_record_stage_attention_layer(
        moe_predictor,
        batch,
        0,
        ClusterType.MONOLITHIC,
        layer_id=0,
        stage_layer_start=0,
        stage_num_layers=2,
    )
    unpatched_delay = attention_delay_seconds(unpatched_first)

    with patch.object(
        SklearnMoEExecutionTimePredictor,
        "predict_stage_execution_time",
        _scaled_moe_predict,
    ):
        assert _can_retain_stage_attention(moe_predictor, batch) is False
        patched_first = predict_and_record_stage_attention_layer(
            moe_predictor,
            batch,
            0,
            ClusterType.MONOLITHIC,
            layer_id=0,
            stage_layer_start=0,
            stage_num_layers=2,
        )
        assert attention_delay_seconds(patched_first) == pytest.approx(
            unpatched_delay * 2.0
        )
        batch._decode_stage_start_time = 1.0
        batch._decode_model_execution_components_ms_by_stage = {0: [14.0]}
        batch._forward_launch_start_time = 1.0
        batch._stage_owner_replica_local_id = 0
        stage_sched = SimpleNamespace(
            _execution_time_predictor=moe_predictor,
            is_last_stage=True,
            predict_and_create_stage=lambda b, skip_get_execution_time=True: (
                SimpleNamespace(
                    on_schedule=lambda _t: None,
                    override_execution_time=lambda _t: None,
                    override_model_execution_time=lambda _t: None,
                ),
                None,
            ),
        )
        sched = SimpleNamespace(
            _predictor=moe_predictor,
            _cluster_type=ClusterType.MONOLITHIC,
            _replica_dp_size=1,
            _config=SimpleNamespace(
                replica_config=SimpleNamespace(
                    model_config=SimpleNamespace(num_layers=2)
                )
            ),
            get_pipeline_stage_layer_bounds=lambda sid, nl: (sid * nl, (sid + 1) * nl),
            _restore_forward_step_full_stage_owners=lambda *_a, **_kw: True,
            get_replica_stage_scheduler=lambda *_a: stage_sched,
            _record_mtp_terminal_completion_delay=lambda *_a: None,
            _create_prefill_corrected_execution_time_for_metrics=lambda _b, _s, et: et,
        )
        metrics_store = SimpleNamespace(
            stage_execution_reporting_enabled=False,
            on_replica_stage_schedule=lambda *_a, **_kw: None,
        )
        mid_events = handle_decode_sync_collective(
            sched,
            1.0,
            replica_id=0,
            stage_id=0,
            batch_global_id=batch.id,
            sync_stage="post_moe",
            layer_id=0,
            metrics_store=metrics_store,
            direct_batch=batch,
            owners_restored=True,
        )
        assert len(mid_events) == 1
        assert mid_events[0].time == pytest.approx(1.0 + unpatched_delay * 2.0)
        assert patched_calls == [(0, 1), (1, 1)]

    # 2. Class-level patch.object on SklearnDisaggregationExecutionTimePredictor OR parent
    # SklearnMoEExecutionTimePredictor disables retention on disaggregated MoE predictors.
    disagg_moe = _make_disagg_predictor(
        "Qwen3-30B-A3B-tiny", role=ClusterType.DECODE, num_pipeline_stages=1
    )
    assert _can_retain_stage_attention(disagg_moe, batch) is True
    with patch.object(
        SklearnDisaggregationExecutionTimePredictor,
        "predict_stage_execution_time",
        lambda self, *a, **kw: unpatched_first,
    ):
        assert _can_retain_stage_attention(disagg_moe, batch) is False
    with patch.object(
        SklearnMoEExecutionTimePredictor,
        "predict_stage_execution_time",
        _scaled_moe_predict,
    ):
        assert _can_retain_stage_attention(disagg_moe, batch) is False

    # 3. Positional-only custom predictor works on decode/first-layer fallback (default),
    # while keyword-only custom predictor works on prefill fallback (cluster_type_as_keyword=True).
    class _PositionalOnlyPredictor:
        def predict_stage_execution_time(
            self, b, s, c, /, *, num_layers=1, layer_id=0, include_ffn=True
        ):
            assert c == ClusterType.MONOLITHIC
            assert include_ffn is False
            return unpatched_first

    pos_pred = _PositionalOnlyPredictor()
    assert (
        predict_and_record_stage_attention_layer(
            pos_pred,
            batch,
            0,
            ClusterType.MONOLITHIC,
            layer_id=0,
            stage_layer_start=0,
            stage_num_layers=2,
        )
        is unpatched_first
    )
    assert (
        resolve_full_stage_attention_timing(
            pos_pred,
            batch,
            0,
            ClusterType.MONOLITHIC,
            stage_layer_start=0,
            stage_num_layers=2,
            retained_layers=None,
        )
        is unpatched_first
    )

    class _KeywordOnlyPrefillPredictor:
        def predict_stage_execution_time(
            self, b, s, *, cluster_type, num_layers=1, layer_id=0, include_ffn=True
        ):
            assert cluster_type == ClusterType.PREFILL
            assert include_ffn is False
            return unpatched_first

    kw_pred = _KeywordOnlyPrefillPredictor()
    assert (
        predict_and_record_stage_attention_layer(
            kw_pred,
            batch,
            0,
            ClusterType.PREFILL,
            layer_id=0,
            stage_layer_start=0,
            stage_num_layers=2,
            cluster_type_as_keyword=True,
        )
        is unpatched_first
    )
    assert (
        resolve_terminal_stage_attention_timing(
            kw_pred,
            batch,
            0,
            ClusterType.PREFILL,
            stage_layer_start=0,
            stage_num_layers=2,
            retained_layers=None,
            cluster_type_as_keyword=True,
        )
        is unpatched_first
    )

    mock_pred = Mock()
    mock_pred.predict_stage_execution_time.return_value = unpatched_first
    predict_and_record_stage_attention_layer(
        mock_pred,
        batch,
        0,
        ClusterType.DECODE,
        layer_id=1,
        stage_layer_start=0,
        stage_num_layers=2,
    )
    assert mock_pred.predict_stage_execution_time.call_args.args == (
        batch,
        0,
        ClusterType.DECODE,
    )
    assert mock_pred.predict_stage_execution_time.call_args.kwargs == {
        "num_layers": 1,
        "layer_id": 1,
        "include_ffn": False,
    }


def test_functools_wraps_replacements_disable_retention_and_match_decode_event_timing() -> None:
    """functools.wraps replacements copy __dict__, yet must disable retention at class/subclass/instance scopes."""
    from functools import wraps
    from types import MethodType
    from unittest.mock import patch

    req = Request(0.0, 8, 4)
    req._is_prefill_complete = True
    req._num_processed_tokens = 8
    batch = Batch(0, [req], [1], is_moe=True)

    moe_pred = _make_moe_predictor("Qwen3-30B-A3B-tiny", dummy_mode=True)
    disagg_pred = _make_disagg_predictor(
        "Qwen3-30B-A3B-tiny", role=ClusterType.DECODE, num_pipeline_stages=1
    )
    assert _can_retain_stage_attention(moe_pred, batch) is True
    assert _can_retain_stage_attention(disagg_pred, batch) is True

    # 1. Full matrix: ordinary & @wraps replacements on canonical class, dynamic/subclass,
    # and instance (both raw function and bound MethodType) across both predictor families.
    for pred, canonical_cls in (
        (moe_pred, SklearnMoEExecutionTimePredictor),
        (disagg_pred, SklearnDisaggregationExecutionTimePredictor),
    ):
        for target in (canonical_cls, type(pred), pred):
            target_orig = getattr(target, "predict_stage_execution_time")
            raw_orig = getattr(target_orig, "__func__", target_orig)

            def _plain_replacement(*_a, **_kw):
                return None

            @wraps(raw_orig)
            def _wrapped_replacement(*_a, **_kw):
                return None

            for candidate in (_plain_replacement, _wrapped_replacement):
                with patch.object(target, "predict_stage_execution_time", candidate):
                    assert _can_retain_stage_attention(pred, batch) is False
            if target is pred:
                with patch.object(
                    pred,
                    "predict_stage_execution_time",
                    MethodType(_wrapped_replacement, pred),
                ):
                    assert _can_retain_stage_attention(pred, batch) is False
        assert _can_retain_stage_attention(pred, batch) is True

    # Subclass overriding predict_stage_execution_time with @wraps(super_fn) also falls back.
    class _WrappedMoESubclass(type(moe_pred)):
        @wraps(SklearnMoEExecutionTimePredictor.predict_stage_execution_time)
        def predict_stage_execution_time(self, *args, **kwargs):
            return super().predict_stage_execution_time(*args, **kwargs)

    sub_instance = object.__new__(_WrappedMoESubclass)
    sub_instance.__dict__.update(moe_pred.__dict__)
    assert _can_retain_stage_attention(sub_instance, batch) is False

    # 2. Actual DecodeSyncEvent timestamp parity across INFO / WARNING / DEBUG (1.014s -> 1.028s).
    moe_pred._num_layers_per_pipeline_stage = 2
    orig_moe_predict = SklearnMoEExecutionTimePredictor.predict_stage_execution_time
    recorded_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    @wraps(orig_moe_predict)
    def _wrapped_scaled_predict(self, *args, **kwargs):
        recorded_calls.append((args, dict(kwargs)))
        with patch.object(
            self, "_dummy_execution_time", 2.0 * self._dummy_execution_time
        ):
            return orig_moe_predict(self, *args, **kwargs)

    stage_sched = SimpleNamespace(_execution_time_predictor=moe_pred)
    sched = SimpleNamespace(
        _cluster_type=ClusterType.MONOLITHIC,
        get_replica_stage_scheduler=lambda *_a: stage_sched,
    )
    frontier_logger = logging.getLogger("frontier")
    prev_level = frontier_logger.level
    try:
        for level in (logging.INFO, logging.WARNING, logging.DEBUG):
            frontier_logger.setLevel(level)
            unpatched_events = handle_decode_sync_collective(
                sched,
                1.0,
                0,
                0,
                batch.id,
                "post_moe",
                0,
                None,
                direct_batch=batch,
                owners_restored=True,
                layer_advance_done=True,
            )
            assert len(unpatched_events) == 1
            assert unpatched_events[0].time == pytest.approx(1.014)

            recorded_calls.clear()
            with patch.object(
                SklearnMoEExecutionTimePredictor,
                "predict_stage_execution_time",
                _wrapped_scaled_predict,
            ):
                assert _can_retain_stage_attention(moe_pred, batch) is False
                wrapped_events = handle_decode_sync_collective(
                    sched,
                    1.0,
                    0,
                    0,
                    batch.id,
                    "post_moe",
                    0,
                    None,
                    direct_batch=batch,
                    owners_restored=True,
                    layer_advance_done=True,
                )
            assert len(wrapped_events) == 1
            assert wrapped_events[0].time == pytest.approx(1.028)
            assert len(recorded_calls) == 1
            call_args, call_kwargs = recorded_calls[0]
            assert call_args == (batch, 0, ClusterType.MONOLITHIC)
            assert call_kwargs == {
                "num_layers": 1,
                "layer_id": 1,
                "include_ffn": False,
            }
        assert _can_retain_stage_attention(moe_pred, batch) is True
    finally:
        frontier_logger.setLevel(prev_level)


def test_cross_class_and_cross_slot_canonical_method_swaps_disable_retention() -> None:
    """Assigning an already-marked canonical method from another class or slot must disable retention."""
    from unittest.mock import patch

    from frontier.config import (
        BaseModelConfig,
        MetricsConfig,
        RandomForrestExecutionTimePredictorConfig,
        ReplicaConfig,
        VllmV1SchedulerConfig,
        global_vars,
    )
    from frontier.execution_time_predictor.random_forrest_execution_time_predictor import (
        RandomForrestExecutionTimePredictor,
    )

    prev_mode = global_vars.get_simulation_mode()
    prev_arch = global_vars.get_sys_arch()
    global_vars.set_global_vars("online", "pd-disaggregation")
    try:
        role = ClusterType.DECODE
        model = "Qwen3-30B-A3B-tiny"
        replica_cfg = ReplicaConfig(
            model_name=model,
            attn_tensor_parallel_size=2,
            moe_tensor_parallel_size=1,
            moe_expert_parallel_size=2,
        )
        replica_cfg.model_config = BaseModelConfig.create_from_name(model)
        replica_cfg.cluster_num_replicas = 1
        cluster_cfg = SimpleNamespace(
            prefill_replica_config=replica_cfg,
            decode_replica_config=replica_cfg,
            prefill_cluster_num_replicas=1,
            decode_cluster_num_replicas=1,
        )
        pd_pred = RandomForrestExecutionTimePredictor(
            RandomForrestExecutionTimePredictorConfig(enable_dummy_mode=True),
            replica_cfg,
            VllmV1SchedulerConfig(),
            MetricsConfig(),
            cluster_config=cluster_cfg,
            cluster_type=role,
            actual_replica_ids=[1],
        )
        assert isinstance(pd_pred, SklearnDisaggregationExecutionTimePredictor)
        sched = SimpleNamespace(
            _cluster_type=role,
            get_replica_stage_scheduler=lambda *_a: SimpleNamespace(
                _execution_time_predictor=pd_pred
            ),
        )

        def _make_decode_batch() -> Batch:
            req = Request(0.0, 8, 4, num_processed_tokens=8)
            req._is_prefill_complete = True
            return Batch(1, [req], [1], is_moe=True)

        # Unmodified control: retention enabled, DecodeSyncEvent at 1.007 s
        ctrl_batch = _make_decode_batch()
        assert _can_retain_stage_attention(pd_pred, ctrl_batch) is True
        ctrl_direct = pd_pred.predict_stage_execution_time(
            ctrl_batch, 0, role, num_layers=1, layer_id=1, include_ffn=False
        )
        (ctrl_event,) = handle_decode_sync_collective(
            sched,
            1.0,
            1,
            0,
            ctrl_batch.id,
            "post_moe",
            0,
            None,
            direct_batch=ctrl_batch,
            owners_restored=True,
            layer_advance_done=True,
        )
        assert ctrl_event.time == pytest.approx(1.007)
        assert ctrl_event.time == pytest.approx(
            1.0 + attention_delay_seconds(ctrl_direct)
        )

        # Replacing predict_stage_execution_time with canonical MoE parent implementation
        # on either dynamic subclass type(pd_pred) OR canonical SklearnDisaggregationExecutionTimePredictor
        # must disable retention and schedule DecodeSyncEvent at 1.008 s.
        for target_cls in (type(pd_pred), SklearnDisaggregationExecutionTimePredictor):
            with patch.object(
                target_cls,
                "predict_stage_execution_time",
                SklearnMoEExecutionTimePredictor.predict_stage_execution_time,
            ):
                swapped_batch = _make_decode_batch()
                assert _can_retain_stage_attention(pd_pred, swapped_batch) is False
                expected_stage = pd_pred.predict_stage_execution_time(
                    swapped_batch, 0, role, num_layers=1, layer_id=1, include_ffn=False
                )
                (swapped_event,) = handle_decode_sync_collective(
                    sched,
                    1.0,
                    1,
                    0,
                    swapped_batch.id,
                    "post_moe",
                    0,
                    None,
                    direct_batch=swapped_batch,
                    owners_restored=True,
                    layer_advance_done=True,
                )
                assert swapped_event.time == pytest.approx(1.008)
                assert swapped_event.time == pytest.approx(
                    1.0 + attention_delay_seconds(expected_stage)
                )

        # Reverse swap (MoE <- PD), cross-slot swap, inherited-slot override on PD, and delattr on PD
        moe_pred = _make_moe_predictor("Qwen3-30B-A3B-tiny", dummy_mode=True)
        moe_batch = _make_decode_batch()
        assert _can_retain_stage_attention(moe_pred, moe_batch) is True
        with patch.object(
            SklearnMoEExecutionTimePredictor,
            "predict_stage_execution_time",
            SklearnDisaggregationExecutionTimePredictor.predict_stage_execution_time,
        ):
            assert _can_retain_stage_attention(moe_pred, moe_batch) is False
            assert _can_retain_stage_attention(pd_pred, moe_batch) is False
        with patch.object(
            SklearnMoEExecutionTimePredictor,
            "predict_stage_execution_time",
            SklearnMoEExecutionTimePredictor.predict_stage_attention_layer_execution_time,
        ):
            assert _can_retain_stage_attention(moe_pred, moe_batch) is False
        with patch.object(
            SklearnDisaggregationExecutionTimePredictor,
            "assemble_stage_attention_execution_time",
            SklearnMoEExecutionTimePredictor.assemble_stage_attention_execution_time,
        ):
            assert _can_retain_stage_attention(pd_pred, moe_batch) is False

        orig_pd_fn = SklearnDisaggregationExecutionTimePredictor.__dict__[
            "predict_stage_execution_time"
        ]
        delattr(
            SklearnDisaggregationExecutionTimePredictor,
            "predict_stage_execution_time",
        )
        try:
            assert _can_retain_stage_attention(pd_pred, moe_batch) is False
        finally:
            setattr(
                SklearnDisaggregationExecutionTimePredictor,
                "predict_stage_execution_time",
                orig_pd_fn,
            )
        assert _can_retain_stage_attention(pd_pred, moe_batch) is True
    finally:
        global_vars.set_global_vars(prev_mode, prev_arch)
