"""Engine padding masks, physical payloads and exact empty expert launches."""

from collections import OrderedDict
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from frontier.config import ClusterConfig, ReplicaConfig, SimulationConfig
from frontier.config.flat_dataclass import create_flat_dataclass
from frontier.entities import Batch, DummyForwardBatch, Request
from frontier.entities.batch import DecodeCudaGraphMetadata
from frontier.execution_time_predictor.kernel_gap import LayerKernelCounts
from frontier.execution_time_predictor.moe_empty_launch import (
    DURATION_COLUMN, KERNEL_COLUMN, PAIRED_KERNEL_COLUMN, split_empty_launch_rows,
)
from frontier.execution_time_predictor.moe_operator_times import MoeOperatorTimes
from frontier.execution_time_predictor.moe_routing_workload import MoeRoutingWorkload
from frontier.execution_time_predictor.prediction_model_identity import _build_exact_feature_lookup
from frontier.moe_load_imbalance import MOE_OPERATOR_CURVE_FEATURES
from frontier.moe_ep_workload import (
    build_contiguous_expert_ownership, generate_moe_routing_ratios, materialize_layer_ep_workload,
)
from frontier.scheduler.utils.layer_workload import materialize_layer_workload
from frontier.types import ClusterType, MeasurementType
from tests.unit.predictor_cache_fixtures import trained_costs
from tests.helpers.provenance_fixtures import stage_existing_test_files
from tests.unit.test_step5_measured_ffn import _config, _tables, _replica
from tests.unit.test_step5_measured_ffn_replay import _predictor
from tests.unit.test_step5_measured_training import _manager


def test_config_defaults_and_role_propagation(monkeypatch, tmp_path):
    from frontier.config import global_vars
    from frontier.config.utils import dataclass_to_dict
    for name, value in vars(global_vars).items():
        if name.isupper():
            monkeypatch.setattr(global_vars, name, value)
    global_vars.reset_global_vars()
    assert ReplicaConfig().moe_skip_padding is False
    assert "moe_skip_padding" not in dataclass_to_dict(ReplicaConfig())
    replica = ReplicaConfig(moe_skip_padding=True)
    assert dataclass_to_dict(replica)["moe_skip_padding"] is True
    cluster = ClusterConfig(replica_config=replica)
    for prefix in ("prefill", "decode", "decode_attn", "decode_ffn"):
        assert cluster._create_replica_config_from_fields(prefix).moe_skip_padding is True
    assert cluster._create_replica_config_copy().moe_skip_padding is True
    with pytest.raises(ValueError, match="moe_skip_padding must be a bool"):
        ReplicaConfig(moe_skip_padding=1)
    flat = create_flat_dataclass(SimulationConfig)
    flat_config = flat()
    config = SimpleNamespace(__flat_config__=flat_config)
    assert "replica_config_moe_skip_padding" not in SimulationConfig.to_dict(config)
    flat_config.replica_config_moe_skip_padding = True
    assert SimulationConfig.to_dict(config)["replica_config_moe_skip_padding"] is True
    monkeypatch.setattr("sys.argv", ["frontier", "--replica_config_moe_skip_padding",
                                    "--metrics_config_output_dir", str(tmp_path / "outputs"),
                                    "--metrics_config_cache_dir", str(tmp_path / "cache")])
    assert flat.create_from_cli_args().reconstruct_original_dataclass().cluster_config.replica_config.moe_skip_padding


def _batch(rows):
    return Batch(replica_id=0, requests=[Request(0., rows, 1)], num_tokens=[rows], is_moe=True)


def _graph(batch, physical):
    batch.decode_cuda_graph_metadata = DecodeCudaGraphMetadata(
        "full_decode_only", "FULL", False, batch.total_num_tokens, physical, 1, physical,
    )
    return batch


def _routing_config(policy, enabled=True):
    return SimpleNamespace(model_config=SimpleNamespace(is_moe=True), total_expert_num=8,
                           router_topk=2, moe_expert_parallel_size=2, moe_skip_padding=enabled,
                           moe_routing_distribution_type=policy)


@pytest.mark.parametrize("policy", ["balanced", "random", "skewed", "zipf"])
@pytest.mark.parametrize("wave", ["real", "mixed", "all_padding", "graph_padding"])
def test_ratio_counts_exclude_all_non_request_rows(policy, wave):
    if wave == "real":
        sources = {0: _batch(3), 1: _batch(5)}
        physical, live = 8, 8
    elif wave == "mixed":
        sources = {0: _graph(_batch(3), 8), 1: DummyForwardBatch(0, 0, 1)}
        physical, live = 16, 3
    elif wave == "all_padding":
        sources = {0: DummyForwardBatch(0, 0, 1), 1: DummyForwardBatch(0, 0, 1)}
        physical, live = 2, 0
    else:
        sources = {0: _graph(_batch(3), 8)}
        physical, live = 8, 3
    ratios = generate_moe_routing_ratios(total_expert_num=8, distribution_type=policy, seed=13, layer_id=0)
    replica = _routing_config(policy)
    scheduler = SimpleNamespace(_config=SimpleNamespace(replica_config=replica), _cluster_type=ClusterType.MONOLITHIC,
                                _predictor=SimpleNamespace(_monolithic_routing_details={0: {0: ratios}}))
    masked = materialize_layer_workload(scheduler=scheduler, batch=sources[0], source_batches=sources,
                                        target_replica_id=0, global_layer_id=0, routing_token_count=physical)
    assert masked.routing_token_count == physical
    assert masked.live_routing_token_count == live
    assert masked.total_routed_assignments == live * 2
    assert sum(masked.global_per_expert_tokens.values()) == live * 2
    replica.moe_skip_padding = False
    unmasked = materialize_layer_workload(scheduler=scheduler, batch=sources[0], source_batches=sources,
                                          target_replica_id=0, global_layer_id=0, routing_token_count=physical)
    original = materialize_layer_ep_workload(routing_ratios=ratios, target_replica_id=0, global_layer_id=0,
        routing_token_count=physical, router_topk=2, total_expert_num=8, moe_expert_parallel_size=2,
        expert_to_ep=build_contiguous_expert_ownership(8, 2), policy_id=policy)
    assert unmasked == original
    assert unmasked.total_routed_assignments == physical * 2



class _ConservationChecked(Exception):
    pass


def test_wave_conservation_check_counts_live_rows():
    from frontier.scheduler.utils.ep_trace import log_conservation_trace
    from frontier.scheduler.utils.ep_wave import prepare_moe_wave_from_inputs
    sources = {0: _graph(_batch(3), 8), 1: DummyForwardBatch(0, 0, 1)}
    ratios = generate_moe_routing_ratios(total_expert_num=8, distribution_type="balanced", seed=13, layer_id=0)
    scheduler = SimpleNamespace(_config=SimpleNamespace(replica_config=_routing_config("balanced")),
                                _cluster_type=ClusterType.MONOLITHIC,
                                _predictor=SimpleNamespace(_monolithic_routing_details={0: {0: ratios}}))
    masked = materialize_layer_workload(scheduler=scheduler, batch=sources[0], source_batches=sources,
                                        target_replica_id=0, global_layer_id=0, routing_token_count=16)
    assert masked.padding_row_count == 13

    def conservation_logger(**kwargs):
        log_conservation_trace(**kwargs, format_identity=str)
        raise _ConservationChecked

    with pytest.raises(_ConservationChecked):
        prepare_moe_wave_from_inputs(
            wave_inputs=SimpleNamespace(aggregate_batch=sources[0], sample_batch=sources[0], step_id=0,
                                        source_batches=sources),
            time=0.0, materialize_workload=lambda **_: masked, trace_identity_builder=lambda **_: {},
            conservation_logger=conservation_logger, predictor=SimpleNamespace(), lane_builder=None,
            phase_getter=None, workload_logger=None, barrier_logger=None, wave_logger=None,
            cluster_type=ClusterType.MONOLITHIC, replica_id=0, stage_id=0, layer_id=0,
        )

@pytest.mark.parametrize("policy", ["balanced", "random", "skewed", "zipf"])
def test_predictor_and_scheduler_live_counts_and_cache_keys_agree(policy):
    replica = _routing_config(policy)
    ratios = generate_moe_routing_ratios(total_expert_num=8, distribution_type=policy, seed=13, layer_id=0)
    predictor = SimpleNamespace(_moe_routing_distribution_type=policy, _layer_workload_cache=OrderedDict(),
        _layer_workload_cache_capacity=8, _get_cluster_replica_config=lambda _: replica,
        _get_routing_details_for_cluster=lambda _: {0: {0: ratios}})
    real = _graph(_batch(1), 4)
    dummy = _graph(DummyForwardBatch(0, 0, 1), 4)
    loaded = MoeRoutingWorkload._materialize_layer_ep_workload(predictor, real, ClusterType.MONOLITHIC, 0)
    empty = MoeRoutingWorkload._materialize_layer_ep_workload(predictor, dummy, ClusterType.MONOLITHIC, 0)
    assert loaded.live_routing_token_count == 1 and empty.live_routing_token_count == 0
    assert loaded.routing_token_count == empty.routing_token_count == 4
    assert len(predictor._layer_workload_cache) == 2
    replica.moe_skip_padding = False
    unmasked = MoeRoutingWorkload._materialize_layer_ep_workload(predictor, dummy, ClusterType.MONOLITHIC, 0)
    assert unmasked.total_routed_assignments == 8
    assert len(next(reversed(predictor._layer_workload_cache))) == 7


def test_position_cyclic_counts_are_unchanged_by_mask_input():
    from tests.unit.test_moe_position_routing import materialize, source
    routing_source = source()
    expected = materialize(routing_source)
    actual = materialize_layer_ep_workload(policy_id="position_cyclic", routing_source=routing_source,
        target_replica_id=0, global_layer_id=3, routing_token_count=routing_source.gathered_physical_rows,
        router_topk=8, total_expert_num=352, moe_expert_parallel_size=16,
        expert_to_ep=build_contiguous_expert_ownership(352, 16), moe_skip_padding=True,
        live_routing_token_count=0)
    assert actual == expected


def _empty_rows(measurement="KERNEL_ONLY"):
    return pd.DataFrame([dict(num_tokens=rows, total_routed_tokens=0, num_experts_per_device=4,
        expert_parallel_size=2, moe_layer_ids="0-2", moe_routed_precision="bf16",
        moe_native_experts_class="MeasuredExperts", profiling_precision="BF16", measurement_type=measurement,
        **{DURATION_COLUMN: rows / 100., KERNEL_COLUMN: 6}) for rows in (1, 2, 4)])


def _lane(live=0, ratios=None):
    return materialize_layer_ep_workload(routing_ratios=ratios or {expert: 1. / 8 for expert in range(8)},
        target_replica_id=0, global_layer_id=0, routing_token_count=4, router_topk=2,
        total_expert_num=8, moe_expert_parallel_size=2, expert_to_ep=build_contiguous_expert_ownership(8, 2),
        moe_skip_padding=True, live_routing_token_count=live).lane(0)


@pytest.mark.parametrize("measurement", [MeasurementType.KERNEL_ONLY, MeasurementType.CUDA_EVENT])
def test_exact_empty_read_duration_count_and_kernel_gap(measurement):
    rows = _empty_rows(measurement.value)
    if measurement is MeasurementType.CUDA_EVENT:
        rows[PAIRED_KERNEL_COLUMN] = rows.pop(KERNEL_COLUMN)
    _, table = split_empty_launch_rows(rows)
    model = SimpleNamespace(_frontier_moe_empty_launch_table=table)
    counts = LayerKernelCounts()
    predictor = SimpleNamespace(_replica_config=SimpleNamespace(moe_skip_padding=True),
        _models={"moe_grouped_gemm": model}, _record_kernel_count=None,
        _supports_operation=lambda _: True, _get_moe_pre_routing_token_count=lambda _: 1,
        _active_measurement_type=measurement, _kernel_count_scopes=(counts,),
        _cluster_type=ClusterType.MONOLITHIC)
    predictor._operator_costs = trained_costs(predictor, {"moe_grouped_gemm": {
        "_on_demand_prediction": True, "_feature_names": list(MOE_OPERATOR_CURVE_FEATURES)}})
    batch = SimpleNamespace(dp_forward_shape=SimpleNamespace(num_tokens_across_dp=(2, 2)))
    assert MoeOperatorTimes._get_grouped_gemm_time(predictor, _lane(), batch) == .04
    assert counts.operators == {"moe_grouped_gemm": 6.}
    from tests.unit.test_kernel_gap_pricing import _Pricing
    from tests.unit.test_stage_finalized_contract import _layer
    from frontier.scheduler.utils.expert_parallel import get_ep_phase_times_ms
    pricing = _Pricing(gap_ms={"eager": .01, "cuda_graph": .02}, active=measurement)

    def predict_layer():
        predictor._kernel_count_scopes = pricing._kernel_count_scopes
        duration = MoeOperatorTimes._get_grouped_gemm_time(predictor, _lane(), batch)
        return _layer(0, is_moe=True, op_times={"moe_grouped_gemm": duration,
            "expert_parallel_alltoall_dispatch": 0., "expert_parallel_alltoall_combine": 0.})

    layer = pricing._predict_layer_with_kernel_gap(predict_layer)
    expected_gap = .06 if measurement is MeasurementType.KERNEL_ONLY else 0.
    assert layer.kernel_gap_time == pytest.approx(expected_gap)
    phases = get_ep_phase_times_ms(layer, cluster_type=None, batch_id=0, layer_id=0, ep_id=0)
    assert phases[2] == pytest.approx(.04 + expected_gap)
    batch.dp_forward_shape.num_tokens_across_dp = (1, 2)
    with pytest.raises(ValueError, match="gathered_rows=3.*no extrapolation"):
        MoeOperatorTimes._get_grouped_gemm_time(predictor, _lane(), batch)
    batch.dp_forward_shape.num_tokens_across_dp = (2, 2)
    table.identity["moe_native_experts_class"] = "MeasuredExperts"
    table.identity["expert_parallel_size"] = 4
    with pytest.raises(ValueError, match="requested_identity"):
        MoeOperatorTimes._get_grouped_gemm_time(predictor, _lane(), batch)
    predictor._replica_config.moe_skip_padding = False
    assert MoeOperatorTimes._get_grouped_gemm_time(predictor, _lane(), batch) == 0.
    predictor._replica_config.moe_skip_padding = True
    remote_work = _lane(live=1, ratios={expert: (1. if expert == 7 else 0.) for expert in range(8)})
    assert remote_work.routed_token_count == 0 and any(remote_work.global_token_counts)
    assert MoeOperatorTimes._get_grouped_gemm_time(predictor, remote_work, batch) == 0.


def test_empty_rows_require_measured_counts_and_separate_regression_keys():
    rows = _empty_rows()
    loaded = rows.iloc[[0]].copy()
    loaded.total_routed_tokens = 2
    frame = pd.concat([rows, loaded])
    fit, table = split_empty_launch_rows(frame)
    assert fit.total_routed_tokens.tolist() == [2]
    assert table.rows == {1: (.01, 6), 2: (.02, 6), 4: (.04, 6)}
    with pytest.raises(ValueError, match="positive measured.*kernel_count"):
        split_empty_launch_rows(rows.drop(columns=KERNEL_COLUMN))


@pytest.mark.parametrize("has_table", [False, True])
def test_globally_empty_layer_without_measured_coverage_stops(has_table):
    model = SimpleNamespace()
    if has_table:
        model._frontier_moe_empty_launch_table = split_empty_launch_rows(_empty_rows().iloc[:0])[1]
    predictor = SimpleNamespace(_replica_config=SimpleNamespace(moe_skip_padding=True),
        _models={"moe_grouped_gemm": model}, _record_kernel_count=None,
        _supports_operation=lambda _: True, _get_moe_pre_routing_token_count=lambda _: 4,
        _active_measurement_type=MeasurementType.KERNEL_ONLY)
    predictor._operator_costs = trained_costs(predictor, {"moe_grouped_gemm": {}})
    with pytest.raises(ValueError, match="moe_skip_padding=True.*measured zero-assignment"):
        MoeOperatorTimes._get_grouped_gemm_time(predictor, _lane(), _batch(1))


@pytest.mark.parametrize("enabled", [False, True])
def test_independent_fit_and_warm_cache_preserve_empty_table(tmp_path, monkeypatch, enabled):
    from sklearn.ensemble import RandomForestRegressor
    from tests.unit.test_moe_grouped_gemm_padded_features import _ConcreteMoEPredictor
    predictor = object.__new__(_ConcreteMoEPredictor)
    predictor._replica_config = SimpleNamespace(moe_skip_padding=enabled)
    predictor._config = _config()
    predictor._cache_dir = str(tmp_path)
    predictor._active_measurement_type = MeasurementType.KERNEL_ONLY
    predictor._kernel_gap_ms = {"eager": .01, "cuda_graph": .01}
    predictor._kernel_gap_input_file = "fixture_kernel_gap.csv"
    monkeypatch.setattr(predictor, "to_dict", lambda: {})
    monkeypatch.setattr(predictor, "_get_estimator", lambda: RandomForestRegressor(n_estimators=2, random_state=42))
    rows = _empty_rows()
    loaded = pd.concat([rows.iloc[[0]]] * 4, ignore_index=True)
    loaded.total_routed_tokens = [2, 4, 6, 8]
    loaded[DURATION_COLUMN] = [.1, .2, .3, .4]
    frame = pd.concat([rows, loaded], ignore_index=True)
    model = predictor._train_model("moe_grouped_gemm", frame, ["total_routed_tokens"], DURATION_COLUMN)
    expected = loaded if enabled else frame
    assert model._frontier_exact_lookup == _build_exact_feature_lookup(expected, ["total_routed_tokens"], DURATION_COLUMN)
    assert model._frontier_kernel_count_model._frontier_exact_lookup == _build_exact_feature_lookup(expected, ["total_routed_tokens"], KERNEL_COLUMN)
    assert hasattr(model, "_frontier_moe_empty_launch_table") is enabled
    warm = predictor._train_model("moe_grouped_gemm", frame, ["total_routed_tokens"], DURATION_COLUMN)
    assert warm._frontier_model_hash == model._frontier_model_hash
    if enabled:
        assert warm._frontier_moe_empty_launch_table.rows[4] == (.04, 6)


@pytest.mark.parametrize("enabled", [False, True])
def test_per_unit_time_fit_reads_loaded_rows_and_keeps_the_empty_table(tmp_path, monkeypatch, enabled):
    from sklearn.ensemble import RandomForestRegressor
    from tests.unit.test_moe_grouped_gemm_padded_features import _ConcreteMoEPredictor
    predictor = object.__new__(_ConcreteMoEPredictor)
    predictor._replica_config = SimpleNamespace(moe_skip_padding=enabled)
    predictor._config = _config()
    predictor._cache_dir = str(tmp_path)
    predictor._active_measurement_type = MeasurementType.KERNEL_ONLY
    predictor._kernel_gap_ms = {"eager": .01, "cuda_graph": .01}
    predictor._kernel_gap_input_file = "fixture_kernel_gap.csv"
    monkeypatch.setattr(predictor, "to_dict", lambda: {})
    monkeypatch.setattr(predictor, "_get_estimator", lambda: RandomForestRegressor(n_estimators=2, random_state=42))
    rows = _empty_rows()
    loaded = pd.concat([rows.iloc[[0]]] * 4, ignore_index=True)
    loaded.total_routed_tokens = [2, 4, 6, 8]
    loaded[DURATION_COLUMN] = [.15, .25, .35, .45]
    frame = pd.concat([rows, loaded], ignore_index=True) if enabled else loaded
    model = predictor._train_model(
        "moe_grouped_gemm", frame, ["total_routed_tokens"], DURATION_COLUMN,
        smallest_calls={"one_routed_token": {"total_routed_tokens": 1.}},
    )
    assert model._frontier_exact_lookup == _build_exact_feature_lookup(loaded, ["total_routed_tokens"], DURATION_COLUMN)
    assert model.predict(pd.DataFrame({"total_routed_tokens": [10.]}))[0] == pytest.approx(.55)
    assert hasattr(model, "_frontier_moe_empty_launch_table") is enabled
    if enabled:
        assert model._frontier_moe_empty_launch_table.rows[4] == (.04, 6)


def test_deepseek_v4_uses_config_input_and_fails_clearly(monkeypatch):
    from frontier.config import global_vars
    from frontier.execution_time_predictor.deepseek_v4 import serving_context, predict_structural_execution
    monkeypatch.setattr(global_vars, "USE_CUDA_GRAPH", False)
    monkeypatch.setattr(global_vars, "DECODE_CUDA_GRAPH_MODE", "none")
    monkeypatch.setattr(global_vars, "KV_CONNECTOR", "none")
    predictor = SimpleNamespace(_enable_dummy_mode=True, _replica_config=SimpleNamespace(moe_skip_padding=True),
                                _model_config=SimpleNamespace(num_layers=3))
    batch = _batch(1)
    context = serving_context(predictor, batch, 0)
    assert context["skip_padding"] is True
    with pytest.raises(NotImplementedError, match="DeepSeek V4.*moe_skip_padding=True"):
        predict_structural_execution(predictor, batch, 0, 0, **context)


def test_pdaf_wave_uses_request_owned_rows():
    from frontier.scheduler.utils.expert_parallel import materialize_wave_workload
    sources = [(_batch(3), None), (DummyForwardBatch(0, 0, 1), None)]
    workload = materialize_wave_workload(sources, 0, 0, {0: {0: {expert: 1 / 8 for expert in range(8)}}},
        total_expert_num=8, moe_expert_parallel_size=2, router_topk=2, moe_skip_padding=True)
    assert workload.routing_token_count == 4 and workload.live_routing_token_count == 3


@pytest.mark.parametrize("enabled", [False, True])
def test_shared_fit_filters_zero_rows_only_when_enabled(tmp_path, enabled):
    rows = _empty_rows()
    loaded = pd.concat([rows.iloc[[0]]] * 4, ignore_index=True)
    loaded.total_routed_tokens = [2, 4, 6, 8]
    loaded[DURATION_COLUMN] = [.1, .2, .3, .4]
    frame = pd.concat([rows, loaded], ignore_index=True)
    manager = _manager(tmp_path / "cache")
    model, precision = manager._fit_single_model("moe_grouped_gemm", frame, ["total_routed_tokens"],
        DURATION_COLUMN, _config(), {"moe_skip_padding": enabled}, True, None)
    expected = loaded if enabled else frame
    assert model._frontier_exact_lookup == _build_exact_feature_lookup(expected, ["total_routed_tokens"], DURATION_COLUMN)
    if enabled:
        assert model._frontier_moe_empty_launch_table.rows[4] == (.04, 6)
    else:
        assert not hasattr(model, "_frontier_moe_empty_launch_table")
        assert model._frontier_model_hash == manager._get_model_hash(
            "moe_grouped_gemm", frame, _config(), precision, MeasurementType.KERNEL_ONLY)
    cached, _ = manager._fit_single_model("moe_grouped_gemm", frame, ["total_routed_tokens"],
        DURATION_COLUMN, _config(), {"moe_skip_padding": enabled}, True, None)
    assert cached._frontier_model_hash == model._frontier_model_hash


def test_step_selected_empty_launch_uses_precision_and_records_measured_cost(tmp_path):
    from frontier.config.model_config import BaseModelConfig
    from frontier.config.precision_type import PrecisionType
    model_config = BaseModelConfig.create_from_name("stepfun-ai/Step-5-Preview")
    paths = _tables(tmp_path, model_config, token_counts=(16, 32))
    frame = pd.read_csv(paths[1])
    zeros = frame.copy()
    zeros.num_tokens = 4
    zeros.total_routed_tokens = 0
    zeros[DURATION_COLUMN] = [.01 if precision == "bf16" else .04 for precision in zeros.moe_routed_precision]
    pd.concat([frame, zeros]).to_csv(paths[1], index=False)
    stage_existing_test_files(
        [paths[1]],
        producer_family="moe",
        measurement_family="KERNEL_ONLY",
        vllm_version_label="step-5-preview",
    )
    manager = _manager(tmp_path / "cache")
    replica = _replica(model_config)
    replica.moe_skip_padding = True
    manager._cluster_configs = {ClusterType.MONOLITHIC: SimpleNamespace(replica_config=replica)}
    manager._train_ffn_models_for_cluster(ClusterType.MONOLITHIC, replica, _config(), str(paths[0]), str(paths[1]), True, set())
    predictor = _predictor(model_config, manager)
    predictor._replica_config.moe_skip_padding = True
    workload = materialize_layer_ep_workload(routing_ratios={expert: 1 / model_config.num_experts for expert in range(model_config.num_experts)},
        target_replica_id=0, global_layer_id=3, routing_token_count=4, router_topk=model_config.num_experts_per_tok,
        total_expert_num=model_config.num_experts, moe_expert_parallel_size=8,
        expert_to_ep=build_contiguous_expert_ownership(model_config.num_experts, 8), moe_skip_padding=True, live_routing_token_count=0)
    batch = SimpleNamespace(dp_forward_shape=SimpleNamespace(num_tokens_across_dp=(2, 2)))
    for layer, precision, duration in ((3, PrecisionType.FP8, .04), (88, PrecisionType.BF16, .01)):
        with predictor._step5_measured_layer(layer):
            assert predictor._get_grouped_gemm_time(workload.lane(0), batch) == duration
            cost = predictor._step5_ffn_costs["moe_grouped_gemm"]
            assert cost["kernel_count"] == 7 and cost["precision"] == precision.name
            assert cost["exact_lookup"] and cost["gathered_rows"] == 4


def test_workload_runner_default_stays_unchanged_and_opt_in_is_shared(tmp_path):
    from tests.integration.step5_pd import frontier_workload as runner
    engine = json.loads(Path(runner.__file__).with_name("canonical_run_h200.json").read_text())["engine"]
    default = runner.command("h200_32", engine, tmp_path / "trace.csv", tmp_path, {"enable_dummy_mode": False})
    assert default == runner.command("h200_32", engine, tmp_path / "trace.csv", tmp_path, {"enable_dummy_mode": False}, moe_skip_padding=False)
    enabled = runner.command("h200_32", engine, tmp_path / "trace.csv", tmp_path, {"enable_dummy_mode": False}, moe_skip_padding=True)
    assert "--replica_config_moe_skip_padding" not in default
    assert [arg for arg in enabled if arg != "--replica_config_moe_skip_padding"] == default

