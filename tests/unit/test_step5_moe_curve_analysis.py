"""Numerical admission checks use CPU fixtures, never native latency evidence."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tests.integration.step5_pd.moe_curve_analysis import (
    errors, observation_quality, query_model, verify_inventory,
)
from tests.unit.test_moe_operator_curves import _support, _features


def _statistics(**changes):
    values = dict(min=.9, max=1.1, mean=1., median=1., std=.05, count=20, kernel_count=3)
    values.update(changes)
    return pd.DataFrame([{f"time_stats.op.{key}": value for key, value in values.items()}])


def test_cv_boundary_and_each_invalid_statistic_are_retained():
    assert observation_quality(_statistics(), "op", expected_samples=20, max_cv=.05)[0]["admitted"]
    for changes, reason in [({"std": .050001}, "cv"), ({"std": -.01}, "invalid_duration_statistics"),
        ({"count": 19}, "sample_count"), ({"kernel_count": 2.5}, "kernel_count"),
        ({"median": 0.}, "invalid_duration_statistics"), ({"mean": np.nan}, "nonfinite_statistic")]:
        quality = observation_quality(_statistics(**changes), "op", expected_samples=20, max_cv=.05)[0]
        assert not quality["admitted"]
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


def test_shared_fit_excludes_rejected_rows_and_heldout_values(curve_rows, tmp_path, monkeypatch):
    from tests.integration.step5_pd.moe_curve_analysis import analyze_family
    from tests.unit.test_step5_measured_ffn import _config
    from frontier.execution_time_predictor.shared_prediction_model_manager import ExecutionTimePredictionModelManager
    from frontier.types import ClusterType, MeasurementType
    replica, _, rows, _ = curve_rows
    rows = rows.loc[rows.gathered_physical_rows.eq(rows.gathered_physical_rows.min())].copy()
    for column in [c for c in rows if c.startswith("time_stats.") and c.endswith(".median")]:
        prefix = column.removesuffix("median")
        for statistic, scale in (("min", .99), ("max", 1.01), ("mean", 1.), ("std", .01)):
            rows[prefix + statistic] = rows[column] * scale
        rows[prefix + "count"] = np.where(rows[column].notna(), 20, np.nan)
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
        calls.append(name)
        return original(self, name, frame, *args, **kwargs)
    monkeypatch.setattr(ExecutionTimePredictionModelManager, "_train_single_model", fit)
    output = tmp_path / "analysis"
    output.mkdir()
    observations, predictions, partitions = analyze_family({"train": rows, "heldout": heldout},
        replica, MeasurementType.KERNEL_ONLY, _config(), output, expected_samples=20,
        max_cv=.05, role=ClusterType.DECODE)
    assert calls
    assert any(p["fitted"] for p in partitions)
    assert any(p["domain_membership"] == "inside" for p in predictions)
    assert any(not r["admitted"] and r["split"] == "train" for r in observations)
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
