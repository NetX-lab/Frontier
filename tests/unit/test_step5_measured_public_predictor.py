"""Public predictor acceptance using labelled, unadmitted CPU measurement fixtures."""

import math
from types import SimpleNamespace

import pandas as pd
import pytest

from frontier.cc_backend.cc_backend_config import CollectiveSimCCBackendConfig
from frontier.config import (
    ClusterConfig,
    MetricsConfig,
    RandomForrestExecutionTimePredictorConfig,
    ReplicaConfig,
    SimulationConfig,
    VllmV1SchedulerConfig,
    global_vars,
)
from frontier.config.quantization_manager import QuantizationManager
from frontier.entities import Batch, BatchStage, DummyForwardBatch, Request
from frontier.metrics.constants import OperationMetrics
from frontier.metrics.metrics_store import MetricsStore
from frontier.execution_time_predictor.random_forrest_execution_time_predictor import (
    RandomForrestExecutionTimePredictor,
)
from frontier.execution_time_predictor.shared_prediction_model_manager import (
    ExecutionTimePredictionModelManager,
)
from frontier.execution_time_predictor.sklearn_moe_execution_time_predictor import (
    SklearnMoEExecutionTimePredictor,
)
from frontier.provenance import AdmissionPolicy
from frontier.types import ClusterType, MeasurementType
from tests.helpers.provenance_fixtures import stage_existing_test_files

import test_step5_measured_ffn as ffn_fixture
from test_metrics_stage_execution_time import _TraceStore
from test_step5_measured_training import _row, _write
from test_step5_mrv2_inputs import producer_row
from frontier.attention.step5_inputs import MRv2DummyDescriptor
from frontier.profiling.attention.step5_attn.inputs import Step5ProfileInput
from frontier.scheduler.utils.forward_start_agreement import bind_forward_start


def _public_predictor(tmp_path, monkeypatch, *, role=ClusterType.PREFILL,
                      graph_mode="full_decode_only", native_kernel=False):
    """Construct the public predictor from independent labelled CPU families."""
    for name, value in (
        ("VLLM_VERSION", "step-5-preview"), ("SYS_ARCH", "co-location"), ("SIMULATION_MODE", "offline"),
        ("USE_CUDA_GRAPH", False), ("DECODE_CUDA_GRAPH_MODE", graph_mode),
        ("KV_CONNECTOR", "none"), ("QUANTIZATION_MANAGER", None),
        ("CUDAGRAPH_CAPTURE_SIZES", [1, 2, 16, 32]), ("IS_MOE", None),
        ("_IS_MOE_INITIALIZED", False),
    ):
        monkeypatch.setattr(global_vars, name, value)
    monkeypatch.setattr(QuantizationManager, "_instance", None)
    monkeypatch.setattr(QuantizationManager, "_initialized", False)

    replica = ReplicaConfig(
        model_name="stepfun-ai/Step-5-Preview", device="h800", network_device="h800_dgx",
        attn_tensor_parallel_size=8, attn_dp=1,
        moe_tensor_parallel_size=1, moe_expert_parallel_size=8,
        attention_backend="STEP5_DSA", kv_cache_dtype="auto",
    )
    replica.cluster_num_replicas = 1
    scheduler = VllmV1SchedulerConfig(
        block_size=16, max_model_len=8192, batch_size_cap=1,
        max_tokens_in_batch=32, long_prefill_token_threshold=32,
        enable_chunked_prefill=True,
    )
    attention_dir, compute_dir = tmp_path / "attention", tmp_path / "compute"
    attention_dir.mkdir()
    compute_dir.mkdir()
    attention = _write(attention_dir, [
        _row(replica.model_config, layer, context=8176) for layer in range(92)
    ])
    event_dir = tmp_path / "event_attention"
    event_dir.mkdir()
    event_rows = [producer_row(replica.model_config,
        Step5ProfileInput.from_mrv2_dummy(layer,
            MRv2DummyDescriptor(1, 1, "full", None, "CPU_P_FULL_DUMMY_FIXTURE", 1),
            block_table_columns=512), duration=.321, count=17) for layer in range(92)]
    if graph_mode == "full_and_piecewise":
        event_rows.extend(_row(replica.model_config, layer, context=8176,
                               graph_mode="piecewise") for layer in range(92))
    event_attention = _write(event_dir, event_rows, MeasurementType.CUDA_EVENT)
    kernel_compute_dir = tmp_path / "kernel_compute"
    kernel_compute_dir.mkdir()
    kernel_linear, kernel_moe = ffn_fixture._tables(
        kernel_compute_dir, replica.model_config, token_counts=(1, 8, 16, 32),
        include_stage_boundaries=True,
    )
    if native_kernel:
        frame = pd.read_csv(kernel_moe)
        fp8 = frame["moe_routed_precision"].str.upper().eq("FP8")
        frame["moe_native_backend"] = fp8.map({True: "DEEPGEMM", False: "TRITON"})
        frame["moe_native_experts_class"] = fp8.map({
            True: "TritonOrDeepGemmExperts", False: "TritonExperts",
        })
        frame.to_csv(kernel_moe, index=False)
        stage_existing_test_files(
            [kernel_moe],
            producer_family="moe",
            measurement_family="KERNEL_ONLY",
            vllm_version_label="step-5-preview",
        )
    metadata = ffn_fixture._metadata
    with monkeypatch.context() as context:
        # Generate event-labelled CPU fixtures; never relabel existing measurements.
        context.setattr(ffn_fixture, "_metadata", lambda model: {
            **metadata(model), "measurement_type": MeasurementType.CUDA_EVENT.value,
        })
        linear, moe = ffn_fixture._tables(
            compute_dir, replica.model_config, token_counts=(1, 8, 16, 32),
            include_stage_boundaries=True,
        )
    gap = tmp_path / "kernel_gap.csv"
    pd.DataFrame({
        "execution_mode": ["eager", "cuda_graph"],
        "num_tensor_parallel_workers": [8, 8], "kernel_gap_us": [1., 2.],
    }).to_csv(gap, index=False)
    stage_existing_test_files(
        [gap],
        producer_family="kernel_gap",
        measurement_family="CUDA_EVENT",
        vllm_version_label="step-5-preview",
    )
    config = RandomForrestExecutionTimePredictorConfig(
        enable_dummy_mode=False, skip_cpu_overhead_modeling=True,
        linear_op_input_file=str(linear), moe_input_file=str(moe),
        linear_op_kernel_only_input_file=str(kernel_linear),
        moe_kernel_only_input_file=str(kernel_moe),
        atten_input_file=str(event_attention),
        atten_kernel_only_input_file=str(attention), kernel_gap_input_file=str(gap),
        prediction_max_tokens_per_request=32, prediction_max_batch_size=1,
        prediction_max_prefill_chunk_size=32,
        num_estimators=[2], max_depth=[3], min_samples_split=[2],
        k_fold_cv_splits=2, num_training_job_threads=1,
    )
    config._admission_policy = AdmissionPolicy(allow_development_only=True)
    metrics = MetricsConfig(
        output_dir=str(tmp_path / "metrics"), cache_dir=str(tmp_path / "cache"),
        write_metrics=False, enable_chrome_trace=False,
    )
    cluster = ClusterConfig(
        replica_config=replica, replica_scheduler_config=scheduler,
        execution_time_predictor_config=config,
        cc_backend_config=CollectiveSimCCBackendConfig(), cluster_type=role,
    )
    manager = ExecutionTimePredictionModelManager({role: cluster}, metrics)
    assert set(manager._step5_kernel_gap_file_sha256) == {role}

    predictor = RandomForrestExecutionTimePredictor(
        predictor_config=config, replica_config=replica,
        replica_scheduler_config=scheduler, metrics_config=metrics,
        model_manager=manager, cluster_type=role, actual_replica_ids=[0],
        # Communication is explicitly isolated; this is not a communication profile.
        cc_backend=SimpleNamespace(predict_allreduce=lambda **kwargs: 0.,
                                   predict_all_to_all=lambda **kwargs: 0.,
                                   measured_backend_for=lambda comm_domain, num_devices: None),
    )
    assert isinstance(predictor, SklearnMoEExecutionTimePredictor)
    assert not predictor._enable_dummy_mode
    return predictor, replica, scheduler, manager, cluster


@pytest.mark.parametrize("owner_scope", ["first", "last", "dummy_first"])
def test_normal_public_constructor_and_dense_ffn_stage(tmp_path, monkeypatch, owner_scope):
    """Train all categories normally, construct the public MoE predictor, replay FFN."""
    predictor, replica, scheduler, manager, cluster = _public_predictor(tmp_path, monkeypatch)
    request = Request(arrived_at=0., num_prefill_tokens=8192, num_decode_tokens=1,
                      num_processed_tokens=8176)
    batch = Batch(replica_id=0, requests=[request], num_tokens=[16], is_moe=True,
                  request_is_decoding=[False], num_context_tokens=[8176])
    bind_forward_start([batch], group_id=0, request_capacity=scheduler.batch_size_cap,
                       capture_sizes=global_vars.get_cudagraph_capture_sizes())
    assert batch.forward_start_descriptor.graph_mode == "NONE"
    stage = predictor.predict_stage_execution_time(
        batch, stage_id=0, cluster_type=ClusterType.PREFILL,
        layer_id=1, num_layers=1, include_attention=False, include_moe=False,
    )
    assert stage.global_layer_ids == (1,)
    assert predictor._step_measurement_type == MeasurementType.CUDA_EVENT
    assert predictor._active_measurement_type == MeasurementType.CUDA_EVENT
    layer = stage.layer_execution_times[0]
    assert math.isfinite(layer.get_single_layer_post_attention_time())
    assert layer.get_single_layer_post_attention_time() > 0
    assert layer._step5_ffn_operator_costs["mlp_up_proj"]["precision"] == "BF16"
    assert layer._step5_ffn_operator_costs["mlp_up_proj"]["evidence_kind"] == "cpu_fixture"
    assert layer._step5_ffn_operator_costs["mlp_up_proj"]["measurement_type"] == MeasurementType.CUDA_EVENT.value
    first = predictor.predict_stage_execution_time(
        batch, 0, ClusterType.PREFILL, layer_id=0, include_moe=False,
    )
    assert first.input_cast_time == first._step5_stage_operator_costs["input_cast"]["duration_ms"]
    assert first.input_cast_time > 0
    last = predictor.predict_stage_execution_time(
        batch, 0, ClusterType.PREFILL, layer_id=91, include_ffn=False,
    )
    assert last.final_residual_time == last._step5_stage_operator_costs["final_residual"]["duration_ms"]
    assert last.final_residual_time > 0
    dummy = DummyForwardBatch(0, 0, 0)
    bind_forward_start([dummy], group_id=1, request_capacity=scheduler.batch_size_cap,
                       capture_sizes=global_vars.get_cudagraph_capture_sizes())
    assert dummy.forward_start_descriptor.graph_mode == "FULL"
    idle = predictor.predict_stage_execution_time(
        dummy, 0, ClusterType.PREFILL, layer_id=1, num_layers=1, include_moe=False,
    ).layer_execution_times[0]
    assert predictor._step_measurement_type == MeasurementType.KERNEL_ONLY
    assert predictor._active_measurement_type == MeasurementType.KERNEL_ONLY
    assert idle._step5_ffn_operator_costs["mlp_up_proj"]["measurement_type"] == MeasurementType.KERNEL_ONLY.value
    assert idle.attention_operator_times.costs["step5_layer_e2e"].measurement_type == MeasurementType.CUDA_EVENT
    assert idle.get_single_layer_attention_scope_time() >= .321
    assert idle.get_single_layer_post_attention_time() > 0
    assert idle._step5_ffn_operator_costs["mlp_up_proj"]["duration_ms"] > 0
    assert dummy.requests == []
    boundary = predictor.predict_stage_execution_time(
        dummy, 0, ClusterType.PREFILL, layer_id=0, num_layers=1, include_ffn=False,
    )
    assert boundary.input_cast_time > 0
    result = {"first": first, "last": last, "dummy_first": boundary}[owner_scope]
    assert result.stage_execution_time.attention_operator_times.costs == {}
    root_cost = result.layer_execution_times[0].attention_operator_times.costs["step5_layer_e2e"]
    expected_root_family = MeasurementType.CUDA_EVENT if owner_scope == "dummy_first" else MeasurementType.KERNEL_ONLY
    assert root_cost.measurement_type == expected_root_family
    ledger = MetricsStore.__new__(MetricsStore)._build_frontier_stage_batch_component_ledger(result)
    assert ledger["step5_layer_e2e"] == root_cost.duration_ms
    assert math.fsum(ledger.values()) == pytest.approx(result.total_time * 1e3)
    boundary_name = "final_residual" if owner_scope == "last" else "input_cast"
    assert ledger[boundary_name] == result._step5_stage_operator_costs[boundary_name]["duration_ms"]
    if owner_scope == "dummy_first":
        return
    sink = _TraceStore()
    store = MetricsStore(SimulationConfig(vllm_version="step-5-preview", cluster_config=cluster, metrics_config=MetricsConfig(
        output_dir=str(tmp_path / "reported_metrics"), write_metrics=True, store_plots=False,
        store_operation_metrics=True, enable_op_level_tracing=True,
        store_frontier_stage_batch_ledger=True,
    )), {ClusterType.PREFILL: cluster}, sink)
    reported = BatchStage(batch_id=batch.id, replica_id=0, pipeline_stage=0,
                          execution_time=result.total_time, model_execution_time=result.model_time,
                          requests=batch.requests, num_tokens=batch.num_tokens,
                          request_is_decoding=batch.request_is_decoding, cluster_type=ClusterType.PREFILL)
    reported.on_schedule(0.)
    store.on_replica_stage_schedule(0., 0, 0, reported, result, ClusterType.PREFILL)
    root_series = store._operation_metrics_per_batch[ClusterType.PREFILL][OperationMetrics.STEP5_LAYER_E2E]
    assert [duration for _, duration in root_series._data_series] == [root_cost.duration_ms]
    roots = [event for event in sink.events if event.name == "step5_layer_e2e"]
    assert len(roots) == 1 and roots[0].duration_ms == root_cost.duration_ms
    assert roots[0].meta["operator_cost"]["kernel_count"] == root_cost.kernel_count
    assert roots[0].meta["operator_cost"]["duration_model_hash"] == root_cost.duration_model_hash
    boundaries = [event for event in sink.events if event.name == boundary_name]
    assert len(boundaries) == 1 and boundaries[0].duration_ms == ledger[boundary_name]
    pending = store._pending_frontier_stage_batch_ledger_rows[id(reported)]["execution_time"]
    assert pending["component_ledger_ms"] == ledger


@pytest.mark.parametrize("role", [ClusterType.PREFILL, ClusterType.DECODE])
def test_public_boundary_gaps_reach_real_and_dummy_completion(tmp_path, monkeypatch, role):
    from unittest.mock import Mock

    from frontier.scheduler.utils.collective_timing import (
        prepare_decode_final_timing, prepare_prefill_final_timing,
    )
    from frontier.scheduler.utils.dp_dummy_forward import advance_dummy_forward

    predictor, _, scheduler_config, _, _ = _public_predictor(tmp_path, monkeypatch, role=role)
    request = Request(arrived_at=0., num_prefill_tokens=8192, num_decode_tokens=1,
                      num_processed_tokens=8176)
    real = Batch(replica_id=0, requests=[request], num_tokens=[16], is_moe=True,
                 request_is_decoding=[False], num_context_tokens=[8176])
    dummy = DummyForwardBatch(0, 0, 0)
    store = MetricsStore.__new__(MetricsStore)
    for group, batch in enumerate((real, dummy)):
        bind_forward_start([batch], group_id=group, request_capacity=scheduler_config.batch_size_cap,
                           capture_sizes=global_vars.get_cudagraph_capture_sizes())
        is_dummy = isinstance(batch, DummyForwardBatch)
        assert batch.forward_start_descriptor.graph_mode == ("FULL" if is_dummy else "NONE")
        full = predictor.predict_stage_execution_time(
            batch, 0, role, layer_id=0, num_layers=92, include_ffn=False,
        )
        # All 92 native attention roots retain their measured values and counts.
        roots = [layer.attention_operator_times.costs["step5_layer_e2e"]
                 for layer in full.layer_execution_times]
        assert len(roots) == 92
        assert {root.kernel_count for root in roots} == ({17} if is_dummy else {23})
        if is_dummy:
            assert [root.duration_ms for root in roots] == [.321] * 92
        kernel_compute = is_dummy or role == ClusterType.DECODE
        expected_gap = .014 if kernel_compute else 0.0  # Seven fixture kernels at 2 us each.
        assert full.input_cast_kernel_gap_time == pytest.approx(expected_gap)
        assert full.final_residual_kernel_gap_time == pytest.approx(expected_gap)
        full_ledger = store._build_frontier_stage_batch_component_ledger(full)
        assert math.fsum(full_ledger.values()) == pytest.approx(full.model_time_ms)
        for name in ("input_cast", "final_residual"):
            proof = full._step5_stage_operator_costs[name]
            assert proof["kernel_count"] == 7
            assert proof["measurement_type"] == (MeasurementType.KERNEL_ONLY.value
                                                  if kernel_compute else MeasurementType.CUDA_EVENT.value)
            assert getattr(full, name + "_time") == proof["duration_ms"]
            key = name + "_kernel_gap_time"
            if kernel_compute:
                assert full_ledger[key] == pytest.approx(expected_gap)
            else:
                assert key not in full_ledger
        first, interior, last = [predictor.predict_stage_execution_time(
            batch, 0, role, layer_id=layer_id, include_ffn=False,
        ) for layer_id in (0, 1, 91)]
        assert first.get_single_layer_attention_scope_time() == pytest.approx(
            first.layer_execution_times[0].get_single_layer_attention_scope_time()
            + first.input_cast_time + expected_gap
        )
        assert interior.input_cast_kernel_gap_time == interior.final_residual_kernel_gap_time == 0
        no_attention = predictor.predict_stage_execution_time(
            batch, 0, role, layer_id=0, include_attention=False, include_moe=False,
        )
        assert no_attention.input_cast_kernel_gap_time == no_attention.final_residual_kernel_gap_time == 0
        residual_ms = last.final_residual_time + expected_gap
        prefill = prepare_prefill_final_timing(last, [10.], .010, 0., 0.)
        decode = prepare_decode_final_timing(last, .010)
        assert prefill.explicit_model_time == pytest.approx((10. + residual_ms) * 1e-3)
        assert prefill.total_time == pytest.approx(residual_ms * 1e-3)
        assert decode.total_time == pytest.approx(residual_ms * 1e-3)
        if is_dummy:
            stage_scheduler = SimpleNamespace(is_last_stage=True, on_stage_end=Mock(),
                                              is_empty=lambda: True)
            engine = SimpleNamespace(consume_released_dummy_part=lambda _: False,
                                     on_dummy_forward_end=Mock(return_value=False))
            cluster_scheduler = SimpleNamespace(
                _predictor=predictor, _cluster_type=role,
                get_replica_stage_scheduler=lambda *args: stage_scheduler,
                get_replica_scheduler=lambda *args: engine,
                release_stage_admission_for_batch=Mock(),
                get_waiting_replica_stage_schedule_events=lambda **kwargs: [],
            )
            dummy._stage_owner_replica_local_id = 0
            dummy.stage_start_time = .100
            events = advance_dummy_forward(
                cluster_scheduler, time=.110, replica_id=0, stage_id=0,
                dummy_forward=dummy, next_layer_id=92, stage_layer_end=92,
                owners_restored=True,
            )
            assert len(events) == 1
            end = events[0]
            assert end.time == pytest.approx(.110 + residual_ms * 1e-3)
            assert end._batch_stage.execution_time == pytest.approx(end.time - .100)
            assert end._batch_stage.model_execution_time == pytest.approx(end.time - .100)
            metrics = Mock()
            end.handle_event(SimpleNamespace(get_cluster_scheduler=lambda _: cluster_scheduler), metrics)
            engine.on_dummy_forward_end.assert_called_once_with(end.time)
            metrics.on_batch_stage_end.assert_not_called()
            assert dummy.requests == []
