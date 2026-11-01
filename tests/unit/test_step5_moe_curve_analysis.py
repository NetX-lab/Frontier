"""Numerical admission checks use CPU fixtures, never native latency evidence."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from frontier.types import ClusterType, MeasurementType
from tests.integration.step5_pd.moe_curve_analysis import (
    errors, observation_quality, query_model, verify_inventory,
)
from tests.unit.test_moe_operator_curves import _support, _features


QUALITY_POLICY = dict(max_cv=.05, single_kernel_median_ms=.010, single_kernel_max_std_ms=.001)
OPERATOR_CONTEXT = dict(cluster_type=str(ClusterType.PREFILL), measurement_identity={},
    operator_facts=dict(spec=SimpleNamespace(ep_agnostic=True), feature_columns=("num_tokens",)))
DEVICE_CONTEXT = dict(OPERATOR_CONTEXT, measurement_identity=dict(duration_statistic="source_pricing_median",
    source_duration_statistics=dict(idle="device_activity_median", live="median")),
    operator_facts=dict(spec=SimpleNamespace(ep_agnostic=True), feature_columns=("num_tokens", "live_routing_token_count")))


def _statistics(**changes):
    values = dict(min=.9, max=1.1, mean=1., median=1., std=.05, count=20, kernel_count=3)
    values.update(changes)
    return pd.DataFrame([dict(live_routing_token_count=1,
        **{f"time_stats.op.{key}": value for key, value in values.items()})])


def test_cv_boundary_and_each_invalid_statistic_are_retained():
    assert observation_quality(_statistics(), "op", expected_samples=20, quality_policy=QUALITY_POLICY,
        context=OPERATOR_CONTEXT, measurement_type=MeasurementType.KERNEL_ONLY)[0]["admitted"]
    for changes, reason in [({"std": .050001}, "cv"), ({"std": -.01}, "invalid_duration_statistics"),
        ({"count": 19}, "sample_count"), ({"kernel_count": 2.5}, "kernel_count"),
        ({"median": 0.}, "invalid_duration_statistics"), ({"mean": np.nan}, "nonfinite_statistic")]:
        quality = observation_quality(_statistics(**changes), "op", expected_samples=20, quality_policy=QUALITY_POLICY,
            context=OPERATOR_CONTEXT, measurement_type=MeasurementType.KERNEL_ONLY)[0]
        assert not quality["admitted"]
        assert reason in quality["reasons"]
        assert quality["admission"] is None


@pytest.mark.parametrize("method", [MeasurementType.CUDA_EVENT, MeasurementType.KERNEL_ONLY])
@pytest.mark.parametrize("changes,admission", [
    ({"median": np.nextafter(.010, 0.)}, "single_kernel_std"),
    ({"median": .010}, None),
    ({"std": np.nextafter(.001, np.inf)}, None),
    ({"kernel_count": 2}, None),
    ({"mean": .011, "median": .009}, "single_kernel_std"),
    ({"mean": .009, "median": .011}, None),
    ({"std": .0004}, "cv"),
])
def test_single_kernel_admission_uses_median_and_preserves_cv(method, changes, admission):
    values = dict(min=.005, max=.02, mean=.009, median=.009, std=.001, kernel_count=1)
    values.update(changes)
    frame = _statistics(**values)
    frame["measurement_type"] = method.value
    quality = observation_quality(frame, "op", expected_samples=20, quality_policy=QUALITY_POLICY,
        context=OPERATOR_CONTEXT, measurement_type=method)[0]
    assert quality["admitted"] == (admission is not None)
    assert quality["admission"] == admission
    assert quality["reasons"] == ([] if admission is not None else ["cv"])
    assert quality["cv"] == values["std"] / values["mean"]
    assert quality["actual_ms"] == values["median"]
    assert quality["actual_mean_ms"] == values["mean"]
    assert quality["actual_std_ms"] == values["std"]


@pytest.mark.parametrize("changes,reason", [
    ({"min": 0.}, "invalid_duration_statistics"),
    ({"std": -.001}, "invalid_duration_statistics"),
    ({"max": np.inf}, "nonfinite_statistic"),
    ({"count": 19}, "sample_count"),
    ({"kernel_count": 0}, "kernel_count"),
    ({"kernel_count": 1.5}, "kernel_count"),
    ({"kernel_count": np.nan}, "kernel_count"),
])
def test_small_rows_cannot_bypass_other_quality_checks(changes, reason):
    values = dict(min=.005, max=.02, mean=.009, median=.009, std=.001, kernel_count=1)
    values.update(changes)
    quality = observation_quality(_statistics(**values), "op", expected_samples=20, quality_policy=QUALITY_POLICY,
        context=OPERATOR_CONTEXT, measurement_type=MeasurementType.KERNEL_ONLY)[0]
    assert not quality["admitted"]
    assert quality["admission"] is None
    assert reason in quality["reasons"]


def _event_device_statistics(**device_changes):
    frame = _statistics(min=.1, max=.3, mean=.2, median=.2, std=.06)
    frame["live_routing_token_count"] = 0
    values = dict(min=.004, max=.011, mean=.006, median=.005, std=.0001, count=20)
    values.update(device_changes)
    for name, value in values.items():
        frame[f"time_stats.op.device_activity_{name}"] = value
    return frame


@pytest.mark.parametrize("kernels,changes,admission", [
    (3, {}, "cv"), (1, dict(mean=.009, median=.009, std=.001), "single_kernel_std"),
])
def test_idle_device_quality_uses_all_selected_statistics_and_keeps_raw_verdict(kernels, changes, admission):
    frame = _event_device_statistics(**changes)
    frame["time_stats.op.kernel_count"] = kernels
    quality = observation_quality(frame, "op", expected_samples=20, quality_policy=QUALITY_POLICY,
        context=DEVICE_CONTEXT, measurement_type=MeasurementType.CUDA_EVENT)[0]
    assert quality["admitted"] and quality["admission"] == admission
    assert quality["duration_statistic"] == "device_activity_median"
    assert quality["actual_min_ms"] == .004 and quality["actual_max_ms"] == .011
    assert quality["actual_ms"] == frame["time_stats.op.device_activity_median"].iloc[0]
    assert quality["actual_mean_ms"] == frame["time_stats.op.device_activity_mean"].iloc[0]
    assert quality["actual_std_ms"] == frame["time_stats.op.device_activity_std"].iloc[0]
    assert quality["samples"] == 20 and quality["actual_kernel_count"] == kernels
    assert not quality["raw_admitted"] and quality["raw_reasons"] == ["cv"]
    assert quality["raw_cv"] == .06 / .2 and quality["raw_actual_ms"] == .2
    assert quality["raw_actual_std_ms"] == .06 and quality["raw_samples"] == 20


@pytest.mark.parametrize("role,method,live,source", [
    (ClusterType.PREFILL, MeasurementType.CUDA_EVENT, 1, True),
    (ClusterType.DECODE, MeasurementType.CUDA_EVENT, 0, True),
    (ClusterType.PREFILL, MeasurementType.KERNEL_ONLY, 0, True),
    (ClusterType.PREFILL, MeasurementType.CUDA_EVENT, 0, False),
])
def test_unaffected_quality_requires_only_raw_statistics(role, method, live, source):
    frame = _statistics(std=.06)
    frame["live_routing_token_count"] = live
    context = dict(OPERATOR_CONTEXT, cluster_type=str(role),
        operator_facts=dict(spec=SimpleNamespace(ep_agnostic=source), feature_columns=("num_tokens",)))
    quality = observation_quality(frame, "op", expected_samples=20, quality_policy=QUALITY_POLICY,
        context=context, measurement_type=method)[0]
    assert quality["duration_statistic"] == "median"
    assert quality["actual_ms"] == quality["raw_actual_ms"] == 1.
    assert quality["admitted"] == quality["raw_admitted"] is False


@pytest.mark.parametrize("statistic", ["min", "max", "mean", "median", "std", "count"])
def test_missing_device_quality_field_has_no_event_fallback(statistic):
    frame = _event_device_statistics().drop(columns=[f"time_stats.op.device_activity_{statistic}"])
    with pytest.raises(ValueError, match=f"Selected MoE duration statistics are missing.*device_activity_{statistic}"):
        observation_quality(frame, "op", expected_samples=20, quality_policy=QUALITY_POLICY,
            context=DEVICE_CONTEXT, measurement_type=MeasurementType.CUDA_EVENT)


@pytest.mark.parametrize("statistic", ["min", "max", "mean", "median", "std", "count"])
def test_nonfinite_device_statistics_are_rejected(statistic):
    frame = _event_device_statistics(**{statistic: np.nan})
    quality = observation_quality(frame, "op", expected_samples=20, quality_policy=QUALITY_POLICY,
        context=DEVICE_CONTEXT, measurement_type=MeasurementType.CUDA_EVENT)[0]
    assert not quality["admitted"] and "nonfinite_statistic" in quality["reasons"]
    assert quality["admission"] is None


@pytest.mark.parametrize("changes,reason", [
    (dict(count=19), "sample_count"), (dict(std=-.0001), "invalid_duration_statistics"),
    (dict(median=.02), "invalid_duration_statistics"),
])
def test_device_sample_and_range_checks_use_device_fields(changes, reason):
    quality = observation_quality(_event_device_statistics(**changes), "op", expected_samples=20,
        quality_policy=QUALITY_POLICY, context=DEVICE_CONTEXT, measurement_type=MeasurementType.CUDA_EVENT)[0]
    assert not quality["admitted"] and reason in quality["reasons"]


def test_device_samples_cannot_be_reduced_by_expected_samples():
    with pytest.raises(ValueError, match="exactly 20 expected samples"):
        observation_quality(_event_device_statistics(count=10), "op", expected_samples=10,
            quality_policy=QUALITY_POLICY, context=DEVICE_CONTEXT, measurement_type=MeasurementType.CUDA_EVENT)


def test_zero_actual_error_is_explicitly_undefined():
    assert errors(0., 1.) == (1., None)
    assert errors(2., 3.) == (1., .5)


def test_query_cannot_use_feature_alias_outside_ordered_domain():
    support, model, _, _ = _support(((2, 0), (4, 0)))
    model._frontier_moe_curve_support = support
    row = SimpleNamespace(moe_frame_scope="dp_gathered", expert_token_counts="[0,2]",
        gathered_physical_rows=8, routing_input=json.dumps({"source_frames": [{"query_lens": [1]}]}))
    with pytest.raises(ValueError, match="outside the measured ordered-count domain"):
        query_model(model, row, _features((0, 2)))


def test_empty_kind_is_required_before_exact_lookup():
    support, model, _, _ = _support(((0, 0), (4, 0)))
    model._frontier_moe_curve_support = support
    row = SimpleNamespace(moe_frame_scope="dp_gathered", expert_token_counts="[0,0]",
        gathered_physical_rows=8, routing_input=json.dumps({"source_frames": [{"query_lens": []}]}))
    with pytest.raises(ValueError, match="exact measured launch kind"):
        query_model(model, row, _features((0, 0)))


def test_inventory_rejects_cpu_rows_before_measurement_admission(monkeypatch):
    from tests.integration.step5_pd import moe_curve_analysis as analysis
    from frontier.profiling.moe.inputs import MoERoutingProfileInput, MoESourceFrame
    from frontier.types import MeasurementType
    source = MoERoutingProfileInput("CPU_ONLY", (MoESourceFrame(0, (1,), (6144,), 8,
        "standalone_legacy"),), 8, "operator_curves")
    monkeypatch.setattr(analysis, "resolve_routed_layer_groups", lambda _: [SimpleNamespace(layer_range="3-87")])
    rows = [dict(moe_input_id=source.moe_input_id, moe_layer_ids="3-87", moe_frame_scope=scope,
        moe_source_lane_id=0, moe_ep_rank=rank, routing_input=json.dumps(source.to_json()),
        measurement_type=MeasurementType.CUDA_EVENT.value, evidence_kind="cpu_fixture")
        for scope, rank in [("source_local", None), ("dp_gathered", 0)]]
    replica = SimpleNamespace(model_config=None, attn_dp=1, moe_expert_parallel_size=1, attn_tensor_parallel_size=1)
    with pytest.raises(ValueError, match="native measurements"):
        verify_inventory(pd.DataFrame(rows), (source,), replica, MeasurementType.CUDA_EVENT)
    with pytest.raises(ValueError, match="Physical cell inventory"):
        verify_inventory(pd.DataFrame(rows[:1]), (source,), replica, MeasurementType.CUDA_EVENT)


from tests.unit.test_moe_prediction_coverage import curve_rows


def _idle_source_rows(curve_rows):
    from tests.unit.test_step5_moe_curves_runtime import _observations
    from frontier.execution_time_predictor.moe_dataset_training import position_moe_operator_facts
    from frontier.profiling.moe.inputs import MoERoutingProfileInput, MoESourceFrame
    replica, _, templates, _ = curve_rows
    frame = _observations(templates, replica)
    frame = frame.loc[frame.moe_frame_scope.eq("source_local")].copy()
    frame["measurement_type"] = MeasurementType.CUDA_EVENT.value
    for index, row in frame.iterrows():
        original = json.loads(row.routing_input)
        source = MoERoutingProfileInput(row.moe_input_id, tuple(MoESourceFrame(
            lane, (1,) if sum(item["query_lens"]) else (),
            (6160,) if sum(item["query_lens"]) else (), 1, item["gating_runtime_context"])
            for lane, item in enumerate(original["source_frames"])), replica.attn_dp, "operator_curves")
        live = source.source_frames[int(row.moe_source_lane_id)].live_rows
        frame.loc[index, ["num_tokens", "live_routing_token_count", "masked_routing_token_count",
                          "gathered_physical_rows"]] = [1, live, 1-live, replica.attn_dp]
        frame.loc[index, "routing_input"] = json.dumps(source.to_json())
    for operator in ("moe_gating_linear", "moe_gating_routing_topk", "moe_input_quantize"):
        prefix = f"time_stats.{operator}."
        applicable = frame.typed_operator_contracts.map(lambda value: operator in json.loads(value))
        median = np.where(frame.live_routing_token_count.eq(0), .2, .03)
        for statistic, value in dict(min=median*.8, max=median*1.2, mean=median, median=median,
            std=np.where(frame.live_routing_token_count.eq(0), .06, .0001), count=20, kernel_count=3).items():
            frame.loc[applicable, prefix + statistic] = pd.Series(value, index=frame.index).loc[applicable]
        for statistic, value in dict(min=.004, max=.011, mean=.006, median=.006, std=.0001, count=20).items():
            frame.loc[applicable, prefix + "device_activity_" + statistic] = value
    facts = [{name: facts for name, facts in group.items() if name == "moe_gating_linear"}
             for group in position_moe_operator_facts(frame, replica)]
    return replica, frame, facts


def _heldout_rows(frame):
    frame = frame.copy()
    for index, row in frame.iterrows():
        source = json.loads(row.routing_input)
        source["moe_input_id"] += "_heldout"
        frame.loc[index, "routing_input"] = json.dumps(source)
        frame.loc[index, "moe_input_id"] = source["moe_input_id"]
    return frame


@pytest.mark.parametrize("missing", [False, True])
def test_priced_shared_fit_keeps_live_gate_keys_and_device_heldout_actuals(curve_rows, tmp_path, monkeypatch, missing):
    from tests.integration.step5_pd import moe_curve_analysis as analysis
    from tests.unit.test_step5_measured_ffn import _config
    from frontier.execution_time_predictor.shared_prediction_model_manager import ExecutionTimePredictionModelManager
    replica, rows, facts = _idle_source_rows(curve_rows)
    heldout = _heldout_rows(rows)
    heldout["time_stats.moe_gating_linear.device_activity_mean"] = .008
    heldout["time_stats.moe_gating_linear.device_activity_median"] = .008
    if missing:
        rows = rows.drop(columns=["time_stats.moe_gating_linear.device_activity_std"])
    monkeypatch.setattr(analysis, "position_moe_operator_facts", lambda *args: facts)
    calls = []
    original = ExecutionTimePredictionModelManager._train_single_model
    def fit(self, name, frame, features, target, *args, **kwargs):
        assert not missing, "Missing duration statistics must fail before fitting"
        assert features == ["num_tokens", "live_routing_token_count"]
        assert target == "time_stats.moe_gating_linear.source_pricing_median"
        assert kwargs["training_context"]["cluster_type"] == str(ClusterType.PREFILL)
        assert not frame.moe_input_id.str.endswith("_heldout").any()
        model = original(self, name, frame, features, target, *args, **kwargs)
        assert model._frontier_exact_lookup[(1., 0.)] == pytest.approx(.006)
        assert model._frontier_exact_lookup[(1., 1.)] == pytest.approx(.03)
        assert model._frontier_kernel_count_model._frontier_exact_lookup[(1., 0.)] == 3
        assert model._frontier_measurement_identity == model._frontier_kernel_count_model._frontier_measurement_identity
        calls.append(model)
        return model
    monkeypatch.setattr(ExecutionTimePredictionModelManager, "_train_single_model", fit)
    output = tmp_path / "analysis"
    output.mkdir()
    arguments = (dict(train=rows, heldout=heldout), replica, MeasurementType.CUDA_EVENT, _config(), output)
    if missing:
        with pytest.raises(ValueError, match="statistics are missing.*device_activity_std"):
            analysis.analyze_family(*arguments, expected_samples=20, quality_policy=QUALITY_POLICY, role=ClusterType.PREFILL)
        assert not calls
        return
    observations, predictions, partitions = analysis.analyze_family(*arguments, expected_samples=20,
        quality_policy=QUALITY_POLICY, role=ClusterType.PREFILL)
    assert calls and all(part["fitted"] for part in partitions)
    assert any(row["admitted"] and not row["raw_admitted"] for row in observations)
    assert all(part["feature_columns"] == ["num_tokens", "live_routing_token_count"] for part in partitions)
    assert all(part["source_duration_statistics"] == dict(idle="device_activity_median", live="median") for part in partitions)
    idle = [row for row in predictions if row["duration_statistic"] == "device_activity_median"]
    assert idle and all(row["domain_membership"] == "inside" for row in idle)
    assert all(row["actual_ms"] == .008 and row["raw_actual_ms"] == .2 for row in idle)
    assert all(row["absolute_error_ms"] == pytest.approx(.002) and row["relative_error"] == pytest.approx(.25) for row in idle)
    assert all(row["actual_kernel_count"] == row["predicted_kernel_count"] == 3 for row in idle)
    active = [row for row in predictions if row["duration_statistic"] == "median"]
    assert active and all(row["actual_ms"] == .03 for row in active)


@pytest.mark.parametrize("method", [MeasurementType.CUDA_EVENT, MeasurementType.KERNEL_ONLY])
def test_shared_fit_excludes_rejected_rows_and_heldout_values(curve_rows, tmp_path, monkeypatch, method):
    from tests.integration.step5_pd.moe_curve_analysis import analyze_family
    from tests.unit.test_step5_measured_ffn import _config
    from frontier.execution_time_predictor.shared_prediction_model_manager import ExecutionTimePredictionModelManager
    from frontier.types import ClusterType, MeasurementType
    replica, _, rows, _ = curve_rows
    rows = rows.loc[rows.gathered_physical_rows.eq(rows.gathered_physical_rows.min())].copy()
    rows["measurement_type"] = method.value
    for column in [c for c in rows if c.startswith("time_stats.") and c.endswith(".median")]:
        prefix = column.removesuffix("median")
        for statistic, scale in (("min", .99), ("max", 1.01), ("mean", 1.), ("std", .01)):
            rows[prefix + statistic] = rows[column] * scale
        rows[prefix + "count"] = np.where(rows[column].notna(), 20, np.nan)
    source = rows.moe_frame_scope.eq("source_local")
    prefix = "time_stats.moe_gating_linear."
    for statistic, value in dict(min=.008, max=.011, mean=.009, median=.009, std=.001, kernel_count=1).items():
        rows.loc[source, prefix + statistic] = value
    heldout = rows.copy()
    for index, row in heldout.iterrows():
        source = json.loads(row.routing_input)
        source["moe_input_id"] += "_heldout"
        heldout.loc[index, "routing_input"] = json.dumps(source)
        heldout.loc[index, "moe_input_id"] = source["moe_input_id"]
    expert = rows.loc[rows.moe_frame_scope.eq("dp_gathered")].index[0]
    rows.loc[expert, "time_stats.moe_grouped_gemm.std"] = 100.
    calls = []
    original = ExecutionTimePredictionModelManager._train_single_model
    def fit(self, name, frame, *args, **kwargs):
        assert not frame.moe_input_id.str.endswith("_heldout").any()
        if name == "moe_grouped_gemm":
            assert not frame["time_stats.moe_grouped_gemm.std"].eq(100.).any()
        if name == "moe_gating_linear":
            assert frame[prefix + "std"].eq(.001).all()
            assert frame[prefix + "median"].eq(.009).all()
        calls.append(name)
        return original(self, name, frame, *args, **kwargs)
    monkeypatch.setattr(ExecutionTimePredictionModelManager, "_train_single_model", fit)
    output = tmp_path / "analysis"
    output.mkdir()
    observations, predictions, partitions = analyze_family({"train": rows, "heldout": heldout},
        replica, method, _config(), output, expected_samples=20,
        quality_policy=QUALITY_POLICY, role=ClusterType.DECODE)
    assert calls
    assert "moe_gating_linear" in calls
    assert any(p["fitted"] for p in partitions)
    assert any(p["domain_membership"] == "inside" for p in predictions)
    assert any(not r["admitted"] and r["split"] == "train" for r in observations)
    assert any(r["admission"] == "single_kernel_std" and r["split"] == "train" for r in observations)
    assert any(p["observation_admission"] == "single_kernel_std" for p in predictions)
    assert all(p["moe_input_id"].endswith("_heldout") for p in predictions)


def test_heldout_pair_preserves_unstable_and_unavailable_rows():
    from tests.integration.step5_pd.moe_curve_analysis import compare_heldout_pairs
    def row(label, **changes):
        return dict(method="CUDA_EVENT", operator="op", native_binding="NATIVE_PARTITION",
            gathered_physical_rows=64, moe_layer_ids="3-87", moe_frame_scope="source_local",
            moe_source_lane_id=0, moe_ep_rank=None, moe_input_id=label,
            actual_ms=1., predicted_ms=1.1, actual_kernel_count=3, predicted_kernel_count=3,
            observation_admitted=True, domain_membership="inside", **changes)
    left = row("order")
    right = row("lane")
    right.update(actual_ms=2., predicted_ms=np.nan, observation_admitted=False, domain_membership="unavailable")
    result = compare_heldout_pairs([left, right], [("order", "lane")])[0]
    assert result["actual_ms_absolute_difference"] == 1.
    assert result["actual_ms_relative_difference"] == 1.
    assert not result["observation_admitted_right"]
    assert result["domain_membership_right"] == "unavailable"
    assert np.isnan(result["predicted_ms_absolute_difference"])
    with pytest.raises(ValueError, match="missing or incompatible"):
        compare_heldout_pairs([left, {**right, "native_binding": "OTHER"}], [("order", "lane")])


def _main_arguments(tmp_path, monkeypatch):
    from tests.integration.step5_pd import moe_curve_analysis as analysis
    artifacts, output = tmp_path / "artifacts", tmp_path / "analysis"
    options = tmp_path / "options.json"
    options.write_text("{}")
    replica = SimpleNamespace(model_name="stepfun-ai/Step-5-Preview", model_config=None,
                              moe_expert_parallel_size=8)
    monkeypatch.setattr(analysis, "ReplicaConfig", lambda **kwargs: replica)
    monkeypatch.setattr(analysis, "read_routing_profile_inputs", lambda path: [SimpleNamespace(moe_input_id=str(path))])
    monkeypatch.setattr(analysis, "verify_inventory", lambda *args: None)
    monkeypatch.setattr(analysis, "resolve_routed_layer_groups", lambda _: [None])
    for split in ("train", "heldout"):
        for method, filename in analysis.METHOD_FILES.items():
            path = artifacts / split / "moe/compute/h800" / replica.model_name / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([dict(moe_input_id=split, moe_layer_ids="3-87", moe_frame_scope="source_local",
                moe_source_lane_id=0, moe_ep_rank=None, **{"time_stats.op.kernel_count": 1})]).to_csv(path, index=False)
    arguments = ["moe_curve_analysis", "--artifacts-root", str(artifacts), "--output-dir", str(output),
        "--train-inputs", "train.json", "--heldout-inputs", "heldout.json", "--predictor-options", str(options),
        "--device", "h800", "--attention-tp", "8", "--dp-size", "1", "--role", "DECODE",
        "--expected-samples", "20", "--max-cv", ".05"]
    return analysis, arguments, artifacts, output


def test_paired_count_conflict_fails_before_fitting(tmp_path, monkeypatch):
    analysis, arguments, artifacts, output = _main_arguments(tmp_path, monkeypatch)
    path = artifacts / "train/moe/compute/h800/stepfun-ai/Step-5-Preview/moe_kernel_only.csv"
    frame = pd.read_csv(path)
    frame["time_stats.op.kernel_count"] = 2
    frame.to_csv(path, index=False)
    monkeypatch.setattr("sys.argv", arguments)
    monkeypatch.setattr(analysis, "analyze_family", lambda *args, **kwargs: pytest.fail("Count conflict must precede fitting"))
    with pytest.raises(ValueError, match="paired-method kernel-count conflicts; no models fitted"):
        analysis.main()
    assert len(json.loads((output / "paired_counts.json").read_text())) == 1


@pytest.mark.parametrize("option,values", [
    ("--single-kernel-median-ms", ["nan", "inf", "0", "-0.001", "0.010001"]),
    ("--single-kernel-max-std-ms", ["nan", "inf", "0", "-0.001", "0.001001"]),
    ("--max-cv", ["nan", "inf", "0", "-0.001", "0.050001"]),
])
def test_cli_rejects_invalid_quality_limits(tmp_path, monkeypatch, option, values):
    analysis, arguments, _, output = _main_arguments(tmp_path, monkeypatch)
    for value in values:
        selected = list(arguments)
        if option == "--max-cv":
            selected[selected.index(option) + 1] = value
        else:
            selected.extend([option, value])
        monkeypatch.setattr("sys.argv", selected)
        with pytest.raises(SystemExit) as error:
            analysis.main()
        assert error.value.code == 2
        assert not output.exists()


@pytest.mark.parametrize("limits", [{}, dict(max_cv=.04, single_kernel_median_ms=.008, single_kernel_max_std_ms=.0008)])
def test_analysis_summary_records_selected_quality_policy(tmp_path, monkeypatch, limits):
    analysis, arguments, _, output = _main_arguments(tmp_path, monkeypatch)
    for name, value in limits.items():
        option = "--" + name.replace("_", "-")
        if option in arguments:
            arguments[arguments.index(option) + 1] = str(value)
        else:
            arguments.extend([option, str(value)])
    expected = {**QUALITY_POLICY, **limits}
    seen = []
    def analyze(frames, replica, method, config, directory, **kwargs):
        seen.append(kwargs["quality_policy"])
        return [dict(admitted=True, raw_admitted=True, duration_statistic="median")], [dict(domain_membership="inside")], []
    monkeypatch.setattr(analysis, "analyze_family", analyze)
    monkeypatch.setattr(analysis, "compare_heldout_pairs", lambda *args: [])
    monkeypatch.setattr("sys.argv", arguments)
    analysis.main()
    assert seen == [expected, expected]
    assert json.loads((output / "summary.json").read_text())["quality_policy"] == expected
