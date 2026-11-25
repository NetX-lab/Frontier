"""Paired device-activity pricing on synthetic CPU observations, never GPU admission."""

import ast
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from frontier.execution_time_predictor.moe_dataset_training import position_moe_operator_facts
from frontier.execution_time_predictor.step5 import step5_operator_training_rows
from frontier.execution_time_predictor.step5_moe_pricing import step5_moe_duration_statistic
from frontier.operators.families import get_moe_profiling_operators
from frontier.profiling.common.trace.device_activity import parse_device_activity
from frontier.profiling.common.profile_method import ProfileMethod
from frontier.scheduler.utils.expert_parallel import EPWavePhaseTimes, calculate_ep_wave_timing
from frontier.types import ClusterType, MeasurementType
from tests.unit.test_moe_prediction_coverage import curve_rows
from tests.unit.test_step5_device_activity import annotation, launch, activity, trace
from tests.unit.test_step5_gating_physical_features import _context
from tests.unit.test_step5_measured_ffn import _config
from tests.unit.test_step5_measured_training import _manager
from tests.unit.test_step5_moe_curves_runtime import _observations


TOPK = "vidur_moe_gating_routing_topk"


def topk_trace(samples=20):
    events = [launch(-1, -20), activity(-1, 1000, name="profiler_prime")]
    for ordinal in range(samples):
        start = ordinal * 200
        events += [launch(-ordinal-2, start-10), activity(-ordinal-2, 240, name="l2_eviction"),
                   annotation(f"moe_iteration/{ordinal}", start, 150), annotation(TOPK, start+10, 100)]
        for index in range(14):
            correlation = ordinal * 100 + index
            cpu = launch(correlation, start+20+index*3)
            copy = index >= 12
            if copy:
                cpu["name"] = "cudaMemcpyAsync"
            events += [cpu, activity(correlation, .8 if copy else 14.6/12,
                category="gpu_memcpy" if copy else "kernel", name="Memcpy DtoD" if copy else "topk")]
    return events


def test_twenty_topk_samples_include_copies_and_exclude_l2_and_priming(tmp_path):
    result = parse_device_activity(trace(tmp_path, topk_trace()), [TOPK], "moe_iteration/")
    assert len(result["per_iteration"]) == 20
    for ordinal in range(20):
        root = f"moe_iteration/{ordinal}"
        assert result["per_iteration"][root][TOPK] == pytest.approx(.0162)
        assert result["per_iteration_kernel_counts"][root][TOPK] == 12
    assert result["kernel_count"] == 240 and result["memory_copy_count"] == 40
    assert result["skipped_kernel_count"] == 21


@pytest.mark.parametrize("damage", ["missing", "duplicate"])
def test_topk_correlation_gaps_and_conflicting_iteration_association_fail(tmp_path, damage):
    events = topk_trace(2)
    if damage == "missing":
        next(e for e in events if e["cat"] == "cuda_runtime" and e["args"]["correlation"] == 0)["args"] = {}
    else:
        next(e for e in events if e["cat"] == "cuda_runtime" and e["args"]["correlation"] == 100)["args"]["correlation"] = 0
    with pytest.raises(ValueError, match="no matching correlation|conflicting iteration"):
        parse_device_activity(trace(tmp_path, events), [TOPK], "moe_iteration/")


@pytest.mark.parametrize("damage", [None, "association", "count", "call", "missing_copy_launch"])
def test_actual_cell_callable_retains_events_and_records_all_paired_samples(tmp_path, damage):
    # Execute the production method without importing GPU-only MoE dependencies.
    module = ast.parse(Path("frontier/profiling/moe/moe_wrapper.py").read_text())
    cls = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "MoEWrapper")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_profile_cell_callable")
    roots, calls, evictions, primes = [], [], [], []
    tracing = [False]
    class Root:
        def __init__(self, name): self.name = name
        def __enter__(self): roots.append(self.name)
        def __exit__(self, *exc): roots.pop()
    class Tracer:
        trace_path = str(tmp_path / "paired.json")
        def __init__(self, output): pass
        def __enter__(self):
            assert not roots
            tracing[0] = True
            return self
        def __exit__(self, *exc):
            tracing[0] = False
            events = topk_trace(19 if damage == "association" else 20)
            if damage == "missing_copy_launch":
                events = [event for event in events if not (event["cat"] == "cuda_runtime"
                          and event["args"].get("correlation") == 12)]
            Path(self.trace_path).write_text(json.dumps({"traceEvents": events}))
        def get_operation_time_stats(self):
            return {TOPK.removeprefix("vidur_"): dict(median=.0146, count=20,
                                                      kernel_count=11 if damage == "count" else 12)}
    event_stats = dict(min=.1, max=.4, mean=.25, median=.2, std=.1, count=20)
    store = SimpleNamespace(profile_method=ProfileMethod.CUDA_EVENT,
        clear_stats=lambda: None, get_stats=lambda: {TOPK.removeprefix("vidur_"): event_stats.copy()})
    wrapper = SimpleNamespace(timer_stats_store=store, output_dir=str(tmp_path),
        _evict_l2=lambda: evictions.append(tuple(roots)))
    torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None),
                            profiler=SimpleNamespace(record_function=Root))
    namespace = dict(torch=torch, RecordFunctionTracer=Tracer, ProfileMethod=ProfileMethod,
        np=np, math=math, os=__import__("os"), ACTIVE_STEPS=20, WARMUP_STEPS=2)
    exec(compile(ast.Module(body=[method], type_ignores=[]), "moe_wrapper.py", "exec"), namespace)
    def run():
        calls.append((store.profile_method, tuple(roots)))
        if damage == "call" and tracing[0]:
            raise RuntimeError("native call failed")
    prime = lambda: primes.append((store.profile_method, tuple(roots)))
    if damage:
        with pytest.raises((ValueError, RuntimeError), match="paired iteration|kernel counts|native call|unassociated device activity"):
            namespace[method.name](wrapper, run, [TOPK.removeprefix("vidur_")], prime=prime)
    else:
        result = namespace[method.name](wrapper, run, [TOPK.removeprefix("vidur_")], prime=prime)
        stats = result[TOPK.removeprefix("vidur_")]
        assert {name: stats[name] for name in event_stats} == event_stats
        assert stats["device_activity_median"] == pytest.approx(.0162)
        assert stats["device_activity_count"] == 20 and stats["kernel_count"] == 12
        receipt = wrapper._cell_device_activity_receipt
        assert receipt["trace_file"] == "paired.json"
        assert [s["ordinal"] for s in receipt["samples"]] == list(range(20))
        assert [call[1] for call in calls[-20:]] == [(f"moe_iteration/{i}",) for i in range(20)]
    assert all(not root for root in evictions) and not roots and not tracing[0]
    assert all(not root for _, root in primes) and len(primes) == len(calls)
    assert store.profile_method is ProfileMethod.CUDA_EVENT


@pytest.mark.parametrize("role,method,source,live,statistic", [
    (ClusterType.PREFILL, MeasurementType.CUDA_EVENT, True, 0, "device_activity_median"),
    (ClusterType.DECODE, MeasurementType.CUDA_EVENT, True, 0, "median"),
    (ClusterType.PREFILL, MeasurementType.KERNEL_ONLY, True, 0, "median"),
    (ClusterType.PREFILL, MeasurementType.CUDA_EVENT, False, 0, "median"),
    (ClusterType.PREFILL, MeasurementType.CUDA_EVENT, True, 1, "median"),
])
def test_pricing_rule_is_source_role_family_and_live_specific(role, method, source, live, statistic):
    spec = next(op for op in get_moe_profiling_operators() if op.ep_agnostic == source)
    assert step5_moe_duration_statistic(role, method, spec, live) == statistic


def priced_observations(curve_rows):
    replica, _, templates, _ = curve_rows
    frame = _observations(templates, replica)
    frame["measurement_type"] = MeasurementType.CUDA_EVENT.value
    for name in ("moe_gating_linear", "moe_gating_routing_topk", "moe_input_quantize"):
        frame[f"time_stats.{name}.device_activity_median"] = .007
    return replica, frame


@pytest.mark.parametrize("damage", ["absent", "nan", "zero", "negative"])
def test_idle_source_missing_device_target_fails_before_fit(curve_rows, tmp_path, monkeypatch, damage):
    replica, frame = priced_observations(curve_rows)
    facts = position_moe_operator_facts(frame, replica)[0]["moe_gating_linear"]
    column = "time_stats.moe_gating_linear.device_activity_median"
    if damage == "absent":
        frame = frame.drop(columns=[column])
    else:
        frame.loc[frame.live_routing_token_count.eq(0), column] = {"nan": np.nan, "zero": 0., "negative": -1.}[damage]
    manager = _manager(tmp_path / "cache", MeasurementType.CUDA_EVENT)
    monkeypatch.setattr(manager, "_create_estimator_and_params", lambda *_: pytest.fail("invalid price reached fitting"))
    with pytest.raises(ValueError, match="positive finite paired coverage.*device_activity_median"):
        manager._train_single_model(model_name=facts["model_name"], df=frame,
            feature_cols=list(facts["feature_columns"]), target_col="time_stats.moe_gating_linear.median",
            execution_time_predictor_config=_config(), layer_contract=facts["layer_contract"],
            training_context={**_context(facts), "cluster_type": str(ClusterType.PREFILL)})


def test_mixed_active_idle_targets_exact_keys_and_cold_warm_cache_contract(curve_rows, tmp_path, monkeypatch):
    replica, frame = priced_observations(curve_rows)
    before = frame.copy(deep=True)
    facts = position_moe_operator_facts(frame, replica)[0]["moe_gating_linear"]
    context = {**_context(facts), "cluster_type": str(ClusterType.PREFILL)}
    selected, bound = step5_operator_training_rows(facts["model_name"], frame, context, MeasurementType.CUDA_EVENT)[0]
    assert bound["measurement_identity"]["duration_statistic"] == "source_pricing_median"
    assert bound["operator_facts"]["feature_columns"] == ("num_tokens", "live_routing_token_count")
    def train(manager, ctx):
        return manager._train_single_model(model_name=facts["model_name"], df=frame,
            feature_cols=list(facts["feature_columns"]), target_col="time_stats.moe_gating_linear.median",
            execution_time_predictor_config=_config(), layer_contract=facts["layer_contract"], training_context=ctx)
    cache = tmp_path / "cache"
    old = train(_manager(cache, MeasurementType.CUDA_EVENT), _context(facts))
    cold = train(_manager(cache, MeasurementType.CUDA_EVENT), context)
    warm_manager = _manager(cache, MeasurementType.CUDA_EVENT)
    monkeypatch.setattr(warm_manager, "_create_estimator_and_params", lambda *_: pytest.fail("warm price refitted"))
    warm = train(warm_manager, context)
    assert cold._frontier_model_hash != old._frontier_model_hash
    assert warm._frontier_model_hash == cold._frontier_model_hash
    assert cold._frontier_target_col == "time_stats.moe_gating_linear.source_pricing_median"
    for _, row in selected.iterrows():
        key = (float(row.num_tokens), float(row.live_routing_token_count))
        expected = row["time_stats.moe_gating_linear.median"] if row.live_routing_token_count else .007
        assert cold._frontier_exact_lookup[key] == pytest.approx(expected)
        assert cold._frontier_kernel_count_model._frontier_exact_lookup[key] == 3.
    assert cold._frontier_measurement_identity == cold._frontier_kernel_count_model._frontier_measurement_identity
    assert cold._frontier_exact_lookup == warm._frontier_exact_lookup
    pd.testing.assert_frame_equal(frame, before)


def test_independent_trainer_uses_same_source_target_and_declared_features(curve_rows, tmp_path, monkeypatch):
    from sklearn.ensemble import RandomForestRegressor
    from tests.unit.test_moe_grouped_gemm_padded_features import _ConcreteMoEPredictor, _position_source_rows
    replica = curve_rows[0]
    frame, facts = _position_source_rows(replica.model_config)
    for name in facts:
        frame[f"time_stats.{facts[name]['spec'].profiling_name()}.device_activity_median"] = .007
    frame["model_arch"] = replica.model_config.model_arch
    path = tmp_path / "moe.csv"
    frame.to_csv(path, index=False)
    predictor = object.__new__(_ConcreteMoEPredictor)
    predictor._model_config, predictor._replica_config = replica.model_config, replica
    predictor._moe_input_file, predictor._cache_dir = str(path), str(tmp_path)
    predictor._cluster_type, predictor._active_measurement_type = ClusterType.PREFILL, MeasurementType.CUDA_EVENT
    predictor._config = SimpleNamespace(no_cache=False, k_fold_cv_splits=2, num_training_job_threads=1)
    predictor._kernel_gap_ms = None
    monkeypatch.setattr(predictor, "to_dict", lambda: {})
    monkeypatch.setattr(predictor, "_get_estimator", lambda: RandomForestRegressor(n_estimators=2, random_state=0))
    monkeypatch.setattr(predictor, "_get_grid_search_params", lambda: {})
    model = predictor._train_moe_models(operator_facts=facts)["moe_gating_linear"]
    assert model._frontier_target_col == "time_stats.moe_gating_linear.source_pricing_median"
    assert tuple(model._frontier_feature_names) == ("num_tokens", "live_routing_token_count")
    for key, value in model._frontier_exact_lookup.items():
        if key[1] == 0:
            assert value == pytest.approx(.007)
            assert model._frontier_kernel_count_model._frontier_exact_lookup[key] == 3.
    assert model._frontier_measurement_identity == model._frontier_kernel_count_model._frontier_measurement_identity


@pytest.mark.parametrize("damage", [None, "old_target", "wrong_target", "wrong_policy"])
def test_actual_predictor_validates_declared_source_target_and_rejects_old_idle_prices(monkeypatch, damage):
    from frontier.config import PrecisionType
    from tests.unit.test_moe_grouped_gemm_padded_features import _ConcreteMoEPredictor
    predictor = object.__new__(_ConcreteMoEPredictor)
    predictor._cluster_type, predictor._active_measurement_type = ClusterType.PREFILL, MeasurementType.CUDA_EVENT
    predictor._step5_layer_metadata = SimpleNamespace(attention_spec=SimpleNamespace(global_layer_id=3))
    predictor._predictions, predictor._step5_ffn_costs = {}, {}
    native = dict(model_architecture_profile="step5", routing_runtime_path="position_cyclic",
                  quant_dtype=None, defer_input_quant=False)
    identity = dict(evidence_kind="cpu_fixture", native_context=json.dumps(native),
        duration_statistic="source_pricing_median",
        source_duration_statistics={"idle": "device_activity_median", "live": "median"})
    if damage == "old_target":
        identity.pop("duration_statistic")
        identity.pop("source_duration_statistics")
    if damage == "wrong_policy":
        identity["source_duration_statistics"]["idle"] = "median"
    count = SimpleNamespace(_frontier_feature_names=["num_tokens", "live_routing_token_count"],
        _frontier_exact_lookup={(1., 0.): 12., (1., 1.): 12.}, _frontier_model_hash="CPU_COUNT",
        _frontier_target_col="time_stats.moe_gating_routing_topk.kernel_count",
        _frontier_measurement_identity=json.dumps(identity))
    model = SimpleNamespace(_frontier_feature_names=count._frontier_feature_names,
        _frontier_exact_lookup={(1., 0.): .0162, (1., 1.): .2}, _frontier_kernel_count_model=count,
        _frontier_model_hash="CPU_PRICE", _frontier_measurement_identity=count._frontier_measurement_identity,
        _frontier_target_col="time_stats.moe_gating_routing_topk." + (
            "median" if damage in ("old_target", "wrong_target") else "source_pricing_median"))
    monkeypatch.setattr(predictor, "_step5_ffn_model", lambda *args, **kw: (model, PrecisionType.FP32))
    query = dict(num_tokens=1, live_routing_token_count=0)
    if damage:
        with pytest.raises(ValueError, match="declared paired device|targets differ|pricing declaration"):
            predictor._predict_step5_ffn_operator("moe_gating_routing_topk", query, context=native)
    else:
        assert predictor._predict_step5_ffn_operator("moe_gating_routing_topk", query, context=native) == .0162
        assert predictor._predict_step5_ffn_operator("moe_gating_routing_topk",
            dict(num_tokens=1, live_routing_token_count=1), context=native) == .2
        assert predictor._step5_ffn_costs["moe_gating_routing_topk"]["kernel_count"] == 12


@pytest.mark.parametrize("active,idle,maximum", [(.600, .021, .600), (.010, .021, .021)])
def test_actual_dispatch_barrier_uses_lane_max_without_an_idle_special_case(active, idle, maximum):
    phases = EPWavePhaseTimes((active, idle), (active, idle), (.03, .03), (.04, .04), (.02, .02), (.05, .05))
    barriers = []
    timing = calculate_ep_wave_timing(start_time_s=1., phases=phases,
        barrier_logger=lambda **record: barriers.append(record), wave_logger=lambda **record: None,
        cluster_type=ClusterType.PREFILL, batch_id=1, layer_id=3, participant_ep_ids=(0, 8), trace_identity=None)
    assert barriers[0]["max_lane_time_ms"] == maximum
    assert timing.dispatch_barrier_time_ms == pytest.approx(maximum + .03)
