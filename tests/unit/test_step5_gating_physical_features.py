"""Physical gate features and real shared-cache fits on unadmitted CPU rows."""

from copy import deepcopy

import pandas as pd
import pytest

from frontier.execution_time_predictor.moe_dataset_training import (
    position_moe_operator_facts, select_moe_operator_features,
)
from frontier.execution_time_predictor.step5 import step5_operator_training_rows
from frontier.moe_load_imbalance import MOE_SOURCE_LOCAL_FEATURES, moe_source_local_features
from frontier.moe_routing_runtime import filter_moe_operator_rows
from frontier.types import ClusterType, MeasurementType
from tests.unit.test_moe_prediction_coverage import curve_rows
from tests.unit.test_step5_measured_ffn import _config
from tests.unit.test_step5_measured_training import _manager
from tests.unit.test_step5_moe_curves_runtime import _observations


def _context(facts):
    return dict(operator_facts=facts, input_file="CPU_FIXTURE_NOT_NATIVE.csv",
        cluster_type=str(ClusterType.DECODE))


def _train(manager, frame, facts):
    return manager._train_single_model(
        model_name=facts["model_name"], df=frame,
        feature_cols=list(facts["feature_columns"]),
        target_col=f"time_stats.{facts['spec'].profiling_name()}.median",
        execution_time_predictor_config=_config(), training_context=_context(facts),
        layer_contract=facts["layer_contract"],
    )


@pytest.mark.parametrize("coverage", [None, "operator_curves"])
def test_only_physical_gate_adds_feature_identity_and_conflicts_fail(curve_rows, coverage):
    replica, legacy, curves, _ = curve_rows
    frame = legacy if coverage is None else curves
    for group in position_moe_operator_facts(frame, replica):
        for facts in group.values():
            if not facts["spec"].ep_agnostic:
                continue
            name = facts["spec"].name
            expected = MOE_SOURCE_LOCAL_FEATURES[name]
            assert facts["feature_columns"] == expected
            context = {**_context(facts), "measurement_identity": {"retained_field": "original"}}
            selected, derived = step5_operator_training_rows(
                facts["model_name"], frame, context, MeasurementType.KERNEL_ONLY)[0]
            _, features = select_moe_operator_features(facts["model_name"], selected, operator_facts=facts)
            assert tuple(features) == expected
            identity = derived["measurement_identity"]
            assert identity["retained_field"] == "original"
            assert "feature_columns" not in context["measurement_identity"]
            for live in (0, 3, 4):
                query = moe_source_local_features(name, physical_rows=8, live_rows=live)
                assert query == ({"num_tokens": 8} if name == "moe_gating_linear" else
                    {"num_tokens": 8, "live_routing_token_count": live})
            if name != "moe_gating_linear":
                assert "feature_columns" not in identity
                continue
            assert identity["feature_columns"] == ["num_tokens"]
            old_facts = {**facts, "feature_columns": ("num_tokens", "live_routing_token_count")}
            old_rows, old_context = step5_operator_training_rows(facts["model_name"], frame,
                {**context, "operator_facts": old_facts}, MeasurementType.KERNEL_ONLY)[0]
            pd.testing.assert_frame_equal(selected, old_rows)
            assert identity == {**old_context["measurement_identity"], "feature_columns": ["num_tokens"]}
            assert "feature_columns" not in old_context["measurement_identity"]
            matching = {**context, "measurement_identity": identity}
            assert step5_operator_training_rows(facts["model_name"], frame, matching,
                MeasurementType.KERNEL_ONLY)[0][1]["measurement_identity"] == identity
            for conflict in (["num_tokens", "live_routing_token_count"], [], None):
                broken = {**context, "measurement_identity": {**identity, "feature_columns": conflict}}
                with pytest.raises(ValueError, match="conflicts with feature_columns"):
                    step5_operator_training_rows(facts["model_name"], frame, broken, MeasurementType.KERNEL_ONLY)


@pytest.mark.parametrize("method", [MeasurementType.KERNEL_ONLY, MeasurementType.CUDA_EVENT])
def test_shared_manager_cold_warm_gate_hashes_and_unchanged_source_models(curve_rows, tmp_path, monkeypatch, method):
    replica, _, templates, _ = curve_rows
    frame = _observations(templates, replica)
    frame["measurement_type"] = method.value
    before = frame.copy(deep=True)
    groups = position_moe_operator_facts(frame, replica)
    assert {g["moe_gating_linear"]["row_metadata"]["moe_layer_ids"] for g in groups} == {"3-87", "88-90"}
    cache = tmp_path / "physical_cache"
    old = _manager(cache, method)
    current = _manager(cache, method)
    warm = _manager(cache, method)
    created = []
    create = current._create_estimator_and_params
    monkeypatch.setattr(current, "_create_estimator_and_params",
        lambda config: (created.append(True), create(config))[1])
    monkeypatch.setattr(warm, "_create_estimator_and_params",
        lambda *_: pytest.fail("warm source model unexpectedly refitted"))
    for group in groups:
        for facts in group.values():
            if not facts["spec"].ep_agnostic:
                continue
            name = facts["spec"].name
            old_facts = {**facts, "feature_columns": ("num_tokens", "live_routing_token_count")}
            previous = _train(old, frame, old_facts)
            fitted = _train(current, frame, facts)
            loaded = _train(warm, frame, facts)
            pairs = ((previous, fitted, loaded),
                (previous._frontier_kernel_count_model, fitted._frontier_kernel_count_model,
                 loaded._frontier_kernel_count_model))
            for original, candidate, cached in pairs:
                original_identity = old._measurement_identity(original)
                expected = ({**original_identity, "feature_columns": ["num_tokens"]}
                    if name == "moe_gating_linear" else original_identity)
                assert current._measurement_identity(candidate) == warm._measurement_identity(cached) == expected
                assert (original._frontier_model_hash != candidate._frontier_model_hash) == (name == "moe_gating_linear")
                assert candidate._frontier_model_hash == cached._frontier_model_hash
                assert candidate._frontier_layer_cache_identity == original._frontier_layer_cache_identity
                assert candidate._frontier_feature_names == cached._frontier_feature_names == list(MOE_SOURCE_LOCAL_FEATURES[name])
                assert candidate._frontier_exact_lookup == cached._frontier_exact_lookup
                assert candidate._frontier_cache_model_name == original._frontier_cache_model_name
            selected = filter_moe_operator_rows(frame, operator_facts=facts,
                requested_runtime_path="position_cyclic", source_name="cpu_fixture")
            if name == "moe_gating_linear":
                assert set(selected.live_routing_token_count) == {0, 4}
                expected_duration = selected[f"time_stats.{name}.median"].mean()
                assert fitted._frontier_exact_lookup == {(8.,): pytest.approx(expected_duration)}
                assert fitted._frontier_kernel_count_model._frontier_exact_lookup == {(8.,): 3.}
                support = fitted._frontier_moe_curve_support
                for live in (0, 3, 4):
                    query = moe_source_local_features(name, physical_rows=8, live_rows=live)
                    support.validate(fitted, query, gathered_width=16)
                with pytest.raises(ValueError, match="exact physical/live"):
                    support.validate(fitted, {"num_tokens": 7}, gathered_width=16)
                with pytest.raises(ValueError, match="model/physical partition"):
                    support.validate(fitted, {"num_tokens": 8}, gathered_width=32)
                conflicting = deepcopy(fitted)
                conflicting._frontier_measurement_identity = "OTHER_NATIVE_IDENTITY"
                with pytest.raises(ValueError, match="model/physical partition"):
                    support.validate(conflicting, {"num_tokens": 8}, gathered_width=16)
            else:
                with pytest.raises(ValueError, match="exact physical/live"):
                    fitted._frontier_moe_curve_support.validate(fitted,
                        {"num_tokens": 8, "live_routing_token_count": 3}, gathered_width=16)
    assert len(created) == 2 * len(groups), "only the duration/count gate models need fresh fits"
    pd.testing.assert_frame_equal(frame, before)


def test_collapsed_physical_gate_still_rejects_conflicting_kernel_counts(curve_rows, tmp_path, monkeypatch):
    replica, _, templates, _ = curve_rows
    frame = _observations(templates, replica)
    facts = position_moe_operator_facts(frame, replica)[0]["moe_gating_linear"]
    selected = filter_moe_operator_rows(frame, operator_facts=facts,
        requested_runtime_path="position_cyclic", source_name="cpu_fixture")
    empty = selected.index[selected.live_routing_token_count == 0][0]
    frame.loc[empty, "time_stats.moe_gating_linear.kernel_count"] = 4
    manager = _manager(tmp_path / "count_conflict_cache")
    monkeypatch.setattr(manager, "_create_estimator_and_params",
        lambda *_: pytest.fail("conflicting counts reached estimator fitting"))
    with pytest.raises(ValueError, match="conflicting measured kernel counts"):
        _train(manager, frame, facts)
