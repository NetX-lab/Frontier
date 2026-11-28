"""The prediction model registry: measurement identity markers, exact-lookup metadata and operator
contract resolution of cached models, on CPU fixtures."""

import hashlib
import json
from types import SimpleNamespace

import pandas as pd
import pytest
from sklearn.tree import DecisionTreeRegressor

from frontier.execution_time_predictor.prediction_model_registry import PredictionModelRegistry
from frontier.types import ClusterType


MODEL_NAME = "step5_swa_attention"


@pytest.fixture
def registry(tmp_path):
    registry = PredictionModelRegistry()
    registry._cache_dir = str(tmp_path)
    return registry


def identity(label="A"):
    return {
        "model_name": f"Step-CPU-fixture-{label}",
        "model_architecture_profile": "step5_cpu_fixture",
        "device": "cpu_fixture_device",
        "role": "prefill",
        "topology": {"tp": 1, "dp": 1, "ep": 1, "pp": 1},
        "graph_policy": "eager",
        "runtime_stack_signature": {"runtime": "sklearn_cpu_fixture", "image": "cpu_fixture_image"},
        "physical_scope": "fixture_attention_without_collective",
        "quant_signature": "none",
        "profiling_precision": "BF16",
        "backend": "sklearn_cpu_fixture",
        "evidence_kind": "cpu_fixture",
        "coverage": {"operators": [MODEL_NAME], "num_tokens": [1, 4]},
    }


def fit_and_store(registry, provenance, value=1.25, name=MODEL_NAME):
    frame = pd.DataFrame({"num_tokens": [1.0, 4.0], "time": [value, value + 2.0]})
    model = DecisionTreeRegressor(random_state=0).fit(frame[["num_tokens"]], frame["time"])
    model._frontier_model_hash = hashlib.sha256(
        (json.dumps(provenance, sort_keys=True) + frame.to_json()).encode()
    ).hexdigest()[:8]
    model._frontier_feature_names = ["num_tokens"]
    model._frontier_target_col = "time"
    model._frontier_layer_cache_identity = '{"profile_id":"step5_cpu_fixture"}'
    registry._set_measurement_identity(model, provenance)
    registry._ensure_exact_lookup_metadata(
        model_name=name, model_hash=model._frontier_model_hash, model=model,
        df=frame, feature_cols=["num_tokens"], target_col="time",
    )
    return model, frame


def test_marker_required_only_for_explicit_identity_requests(registry):
    model, _ = fit_and_store(registry, identity())
    del model._frontier_measurement_identity
    registry._store_model_in_cache(MODEL_NAME, model._frontier_model_hash, model)
    legacy = registry._load_model_from_cache(MODEL_NAME, model._frontier_model_hash)
    assert legacy.predict(pd.DataFrame({"num_tokens": [1.0]})).tolist() == [1.25]
    with pytest.raises(ValueError, match="missing measurement identity marker"):
        registry._validate_cached_measurement_identity(
            model_name=MODEL_NAME, model=legacy, requested_identity=identity(),
        )


def test_identity_marker_is_canonical_and_collision_mismatch_is_rejected(registry):
    model, _ = fit_and_store(registry, identity())
    marker = registry._set_measurement_identity(model, dict(reversed(list(identity().items()))))
    assert marker == json.dumps(identity(), sort_keys=True, separators=(",", ":"))
    with pytest.raises(ValueError, match="measurement identity mismatch"):
        registry._validate_cached_measurement_identity(
            model_name=MODEL_NAME, model=model, requested_identity=identity("B"),
        )
    with pytest.raises(ValueError, match="conflicts"):
        registry._set_measurement_identity(model, identity("B"))


@pytest.mark.parametrize("invalid", [
    {}, {"runtime": ""}, {"runtime": None}, {"runtime": {}},
    {"runtime": float("nan")}, {"runtime": float("inf")}, {1: "runtime"},
    {"runtime": {"version": float("nan")}}, {"runtime": object()},
])
def test_measurement_identity_rejects_missing_empty_or_nonfinite_json(registry, invalid):
    with pytest.raises(ValueError, match="identity"):
        registry._set_measurement_identity(DecisionTreeRegressor(), invalid)


def test_legacy_exact_lookup_migration_writes_once(registry, monkeypatch):
    model, frame = fit_and_store(registry, identity())
    del model._frontier_exact_lookup
    registry._store_model_in_cache(MODEL_NAME, model._frontier_model_hash, model)
    legacy = registry._load_model_from_cache(MODEL_NAME, model._frontier_model_hash)
    calls = []
    store = registry._store_model_in_cache

    def record(*args):
        calls.append(args)
        store(*args)

    monkeypatch.setattr(registry, "_store_model_in_cache", record)
    for _ in range(2):
        registry._ensure_exact_lookup_metadata(
            model_name=MODEL_NAME, model_hash=legacy._frontier_model_hash, model=legacy,
            df=frame, feature_cols=["num_tokens"], target_col="time",
        )
    assert len(calls) == 1
    assert registry._load_model_from_cache(MODEL_NAME, model._frontier_model_hash)._frontier_exact_lookup == {
        (1.0,): 1.25, (4.0,): 3.25,
    }


def test_replicated_typed_query_does_not_inherit_ffn_contract_but_gating_keeps_moe_tp(registry):
    from frontier.config.model_config import BaseModelConfig

    config = BaseModelConfig.create_from_name("stepfun-ai/Step-5-Preview")
    registry._cluster_configs = {
        ClusterType.MONOLITHIC: SimpleNamespace(replica_config=SimpleNamespace(model_config=config))
    }
    calls = []
    sentinel = object()

    def resolve(*args, **kwargs):
        calls.append((args, kwargs))
        return sentinel

    registry._resolve_typed_layer_contract = resolve
    assert registry._resolve_cluster_model_contract(ClusterType.MONOLITHIC, "step5_ffn_merge") is None
    assert not calls
    assert registry._resolve_cluster_model_contract(ClusterType.MONOLITHIC, "moe_gating_linear") is sentinel
    assert calls[-1][1]["is_moe_model"] is True
