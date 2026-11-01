"""Numerical admission checks use CPU fixtures, never native latency evidence."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from frontier.types import MeasurementType
from tests.integration.step5_pd.moe_curve_analysis import (
    errors, observation_quality, query_model, verify_inventory,
)
from tests.unit.test_moe_operator_curves import _support, _features


QUALITY_POLICY = dict(max_cv=.05, single_kernel_median_ms=.010, single_kernel_max_std_ms=.001)


def _statistics(**changes):
    values = dict(min=.9, max=1.1, mean=1., median=1., std=.05, count=20, kernel_count=3)
    values.update(changes)
    return pd.DataFrame([{f"time_stats.op.{key}": value for key, value in values.items()}])


def test_cv_boundary_and_each_invalid_statistic_are_retained():
    assert observation_quality(_statistics(), "op", expected_samples=20, quality_policy=QUALITY_POLICY)[0]["admitted"]
    for changes, reason in [({"std": .050001}, "cv"), ({"std": -.01}, "invalid_duration_statistics"),
        ({"count": 19}, "sample_count"), ({"kernel_count": 2.5}, "kernel_count"),
        ({"median": 0.}, "invalid_duration_statistics"), ({"mean": np.nan}, "nonfinite_statistic")]:
        quality = observation_quality(_statistics(**changes), "op", expected_samples=20, quality_policy=QUALITY_POLICY)[0]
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
    quality = observation_quality(frame, "op", expected_samples=20, quality_policy=QUALITY_POLICY)[0]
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
    quality = observation_quality(_statistics(**values), "op", expected_samples=20, quality_policy=QUALITY_POLICY)[0]
    assert not quality["admitted"]
    assert quality["admission"] is None
    assert reason in quality["reasons"]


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
        return [dict(admitted=True)], [dict(domain_membership="inside")], []
    monkeypatch.setattr(analysis, "analyze_family", analyze)
    monkeypatch.setattr(analysis, "compare_heldout_pairs", lambda *args: [])
    monkeypatch.setattr("sys.argv", arguments)
    analysis.main()
    assert seen == [expected, expected]
    assert json.loads((output / "summary.json").read_text())["quality_policy"] == expected
