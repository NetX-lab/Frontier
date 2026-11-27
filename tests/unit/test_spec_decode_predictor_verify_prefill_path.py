from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from frontier.config.config import SpeculativeDecodingConfig
from frontier.entities.batch import Batch, DecodeCudaGraphMetadata, SpecDecodeBatchMetadata
from frontier.entities.request import Request
from frontier.execution_time_predictor.sklearn_execution_time_predictor import (
    SklearnExecutionTimePredictor,
)
from frontier.config import BaseModelConfig
from tests.unit.predictor_cache_fixtures import cache_model, predictor_fixture_config
from frontier.types import ClusterType, MeasurementType


def _dense_model_config() -> BaseModelConfig:
    return replace(
        cache_model(),
        num_q_heads=32,
        num_kv_heads=8,
        is_moe=False,
        num_experts=0,
        num_experts_per_tok=0,
    )


class _DummyPredictor(SklearnExecutionTimePredictor):
    def _get_estimator(self):
        return None

    def _get_grid_search_params(self):
        return {}


def _build_predictor(
    *,
    proposer_overhead_ms: float = 0.0,
) -> _DummyPredictor:
    inputs = predictor_fixture_config(model_config=_dense_model_config())
    inputs.pop("actual_replica_ids")
    inputs["predictor_config"].kv_cache_prediction_granularity = 128
    inputs["replica_config"].speculative_decoding_config = SpeculativeDecodingConfig(
        enabled=True,
        method="eagle",
        proposer_overhead_ms_by_method={"eagle": proposer_overhead_ms},
    )
    predictor = _DummyPredictor(**inputs)
    predictor._supports_operation = lambda _operation: True
    predictor._enable_dummy_mode = False
    predictor._dummy_execution_time = 0.0
    predictor._model_config = _dense_model_config()
    predictor._log_architecture_attention_shape = lambda _batch: None
    predictor._get_attention_layer_pre_proj_execution_time = lambda _batch: 0.0
    predictor._get_attention_layer_post_proj_execution_time = lambda _batch: 0.0
    predictor._get_attention_rope_execution_time = lambda _batch: 0.0
    predictor._get_attention_kv_cache_save_execution_time = lambda _batch: 0.0
    predictor._get_attn_norm_layer_act_execution_time = lambda _batch: 0.0
    predictor._predictions = {"attn_prefill": {"_feature_names": ("prefill_requests", "query_tokens", "key_tokens", "query_key_pairs")},
                              "attn_decode": {"_feature_names": ("decode_requests", "decode_context_tokens", "query_tokens")}}
    predictor._on_demand_calls = []

    def _on_demand_prediction(model_name: str, features: dict) -> float:
        predictor._on_demand_calls.append((model_name, dict(features)))
        if model_name == "attn_prefill":
            return 18.0
        if model_name == "attn_decode":
            return 5.0
        raise ValueError(f"Unexpected model_name={model_name}")

    predictor._get_on_demand_prediction = _on_demand_prediction
    return predictor


def _build_prefill_complete_request(
    *,
    num_processed_tokens: int,
) -> Request:
    request = Request(
        arrived_at=0.0,
        num_prefill_tokens=16,
        num_decode_tokens=1024,
        num_processed_tokens=num_processed_tokens,
    )
    request._is_prefill_complete = True
    return request


def _build_spec_decode_batch() -> Batch:
    requests = [
        _build_prefill_complete_request(num_processed_tokens=512),
        _build_prefill_complete_request(num_processed_tokens=500),
        _build_prefill_complete_request(num_processed_tokens=640),
    ]
    batch = Batch(
        replica_id=0,
        requests=requests,
        num_tokens=[1, 1, 1],
        is_moe=False,
    )
    batch.spec_decode_metadata = SpecDecodeBatchMetadata(
        method="eagle",
        planned_draft_tokens_per_request=[2, 0, 1],
        verify_tokens_per_request=[3, 1, 2],
        accepted_draft_tokens_per_request=[1, 0, 1],
        rejected_draft_tokens_per_request=[1, 0, 0],
        committed_tokens_per_request=[2, 1, 2],
        uses_lookahead_slots=True,
    )
    return batch


def test_pdd_decode_materializes_prefill_prediction_for_spec_verify() -> None:
    predictor = _DummyPredictor.__new__(_DummyPredictor)
    predictor._cluster_type = ClusterType.DECODE
    predictor._active_measurement_type = MeasurementType.CUDA_EVENT
    predictor._config = SimpleNamespace(prediction_max_tokens_per_request=1024)
    predictor._model_config = _dense_model_config()
    predictor._models = {
        "attn_prefill": SimpleNamespace(
            n_features_in_=2,
            _frontier_feature_names=[
                "query_tokens",
                "query_key_pairs",
            ],
            _frontier_exact_lookup={(512.0, 9.0): 4.25},
        )
    }

    predictions = predictor._predict_for_attention_layer_models()

    assert predictions["attn_prefill"]["_on_demand_prediction"] is True
    assert predictions["attn_prefill"]["_feature_names"] == [
        "query_tokens",
        "query_key_pairs",
    ]
    assert predictions["attn_prefill"]["_exact_lookup"] == {
        (512.0, 9.0): 4.25
    }

def test_predict_attention_layer_time_aggregates_verify_and_decode_with_sum_rule() -> None:
    predictor = _build_predictor(proposer_overhead_ms=0.0)
    batch = _build_spec_decode_batch()

    attention_time = predictor.predict_attention_layer_time(
        batch=batch,
        layer_id=0,
        cluster_type=ClusterType.MONOLITHIC,
    )

    assert attention_time.attention_prefill_execution_time == 18.0
    assert attention_time.attention_decode_execution_time == 5.0
    assert attention_time.total_time() == 23.0


def test_predict_attention_layer_time_excludes_method_aware_proposer_overhead() -> None:
    predictor = _build_predictor(proposer_overhead_ms=1.25)
    batch = _build_spec_decode_batch()

    attention_time = predictor.predict_attention_layer_time(
        batch=batch,
        layer_id=0,
        cluster_type=ClusterType.MONOLITHIC,
    )

    # Proposer overhead is batch-level and must not be folded into per-layer attention.
    assert attention_time.attention_prefill_execution_time == 18.0
    assert attention_time.attention_decode_execution_time == 5.0
    assert attention_time.total_time() == 23.0


@pytest.mark.parametrize("has_verify", [True, False])
def test_predict_attention_layer_time_uses_hybrid_family_for_spec_piecewise_diagnostic(has_verify) -> None:
    predictor = _build_predictor(proposer_overhead_ms=0.0)
    predictor._predictions_eager = {}
    predictor._predictions_kernel_only = {}
    predictor._models_eager = {}
    predictor._models_kernel_only = {}
    predictor._compute_input_file_eager = None
    predictor._compute_input_file_kernel_only = None
    predictor._attention_input_file_eager = None
    predictor._attention_input_file_kernel_only = None
    predictor._moe_input_file_eager = None
    predictor._moe_input_file_kernel_only = None
    predictor._models = {}
    predictor._predictions = {}
    predictor._activate_measurement_type(MeasurementType.KERNEL_ONLY)

    if has_verify:
        batch = _build_spec_decode_batch()
    else:
        prompt = Request(arrived_at=0.0, num_prefill_tokens=16, num_decode_tokens=8)
        batch = Batch(replica_id=0, requests=[prompt, _build_prefill_complete_request(num_processed_tokens=64)],
                      num_tokens=[7, 1], is_moe=False)
        batch.spec_decode_metadata = SpecDecodeBatchMetadata(
            "eagle", [0, 0], [1, 1], [0, 0], [0, 0], [1, 1], False,
        )
    prefill_type = MeasurementType.CUDA_EVENT if has_verify else MeasurementType.KERNEL_ONLY
    batch.decode_cuda_graph_metadata = DecodeCudaGraphMetadata(
        config_mode="piecewise",
        runtime_mode="PIECEWISE",
        is_mixed_batch=True,
        original_total_tokens=batch.total_num_tokens,
        padded_total_tokens=8,
        original_decode_batch_size=len(batch.requests),
        padded_decode_batch_size=8,
    )

    call_log = []

    def _expect_measurement(name: str, expected: MeasurementType, return_value: float):
        def _inner(_batch, *work):
            call_log.append((name, predictor._active_measurement_type))
            assert predictor._active_measurement_type == expected
            return return_value

        return _inner

    predictor._get_attention_prefill_execution_time = _expect_measurement(
        "prefill", prefill_type, 18.0
    )
    predictor._get_attention_decode_execution_time = _expect_measurement(
        "normal_decode", MeasurementType.CUDA_EVENT, 5.0
    )
    predictor._get_attention_layer_pre_proj_execution_time = _expect_measurement(
        "pre_proj", MeasurementType.KERNEL_ONLY, 2.0
    )
    predictor._get_attention_layer_post_proj_execution_time = _expect_measurement(
        "post_proj", MeasurementType.KERNEL_ONLY, 3.0
    )
    predictor._get_attention_rope_execution_time = _expect_measurement(
        "rope", MeasurementType.KERNEL_ONLY, 4.0
    )
    predictor._get_attention_kv_cache_save_execution_time = _expect_measurement(
        "kv_cache_save", MeasurementType.CUDA_EVENT, 6.0
    )
    predictor._get_attn_norm_layer_act_execution_time = _expect_measurement(
        "attn_norm", MeasurementType.KERNEL_ONLY, 1.0
    )

    attention_time = predictor.predict_attention_layer_time(
        batch=batch,
        layer_id=0,
        cluster_type=ClusterType.MONOLITHIC,
    )

    assert attention_time.attention_prefill_execution_time == 18.0
    assert attention_time.attention_decode_execution_time == 5.0
    assert attention_time.attention_layer_pre_proj_execution_time == 2.0
    assert attention_time.attention_kv_cache_save_execution_time == 6.0
    assert attention_time.total_time() == 39.0
    assert predictor._active_measurement_type == MeasurementType.KERNEL_ONLY
    assert call_log == [
        ("prefill", prefill_type),
        ("normal_decode", MeasurementType.CUDA_EVENT),
        ("kv_cache_save", MeasurementType.CUDA_EVENT),
        ("pre_proj", MeasurementType.KERNEL_ONLY),
        ("post_proj", MeasurementType.KERNEL_ONLY),
        ("rope", MeasurementType.KERNEL_ONLY),
        ("attn_norm", MeasurementType.KERNEL_ONLY),
    ]


@pytest.mark.parametrize("role,beside", [(ClusterType.MONOLITHIC, 5), (ClusterType.DECODE, 0)])
def test_two_verify_requests_and_one_normal_decode_query_two_kernels(role, beside):
    predictor = _build_predictor()
    predictor._cluster_type = role
    batch = _build_spec_decode_batch()
    predictor.predict_attention_layer_time(batch, 0, role)
    assert predictor._on_demand_calls == [
        ("attn_prefill", dict(prefill_requests=2, query_tokens=5, key_tokens=1157, query_key_pairs=2829)),
        ("attn_decode", dict(decode_requests=1, decode_context_tokens=500, query_tokens=beside)),
    ]
