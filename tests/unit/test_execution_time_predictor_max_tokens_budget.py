#!/usr/bin/env python3
"""
Regression test: predictor max-token cache range must cover batch-level token budgets.

Bug (2026-02-01)
---------------
In vLLM v1 scheduling, the effective token count used for compute ops is the
*total tokens in batch* (e.g., batch_size * prefill_tokens). This can exceed
prediction_max_tokens_per_request (default=4096). If the predictor only
pre-computes caches up to prediction_max_tokens_per_request, runtime lookups
can fail with KeyError for common workloads, e.g.:
    prefill_tokens=2048, batch_size=4 => total_tokens=8192

Fix requirement:
When replica_scheduler_config exposes a token budget (e.g.,
VllmV1SchedulerConfig.max_tokens_in_batch), the predictor's internal max-token
range must be >= that budget so cache lookups are always in-range.
"""

from __future__ import annotations

import csv
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from tests.unit.predictor_cache_fixtures import trained_costs

from frontier.model_architectures import ModelArchitectureProfile


@pytest.fixture(autouse=True)
def _reset_quantization_manager() -> Iterator[None]:
    """Keep predictor initialization precision state isolated per test."""
    from frontier.config.quantization_manager import QuantizationManager

    QuantizationManager.reset()
    yield
    QuantizationManager.reset()


def _dense_model_config() -> SimpleNamespace:
    return SimpleNamespace(
        use_mla=False,
        num_q_heads=32,
        num_kv_heads=8,
        get_model_architecture_profile=ModelArchitectureProfile.generic,
    )


def _write_csv(path: Path, header: list[str], row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerow(row)


def test_max_tokens_covers_vllm_v1_max_tokens_in_batch(tmp_path: Path) -> None:
    from frontier.config import (
        MetricsConfig,
        RandomForrestExecutionTimePredictorConfig,
        ReplicaConfig,
        VllmV1SchedulerConfig,
    )
    from frontier.execution_time_predictor.sklearn_execution_time_predictor import (
        SklearnExecutionTimePredictor,
    )
    from frontier.types import ClusterType

    class _DummyPredictorImpl(SklearnExecutionTimePredictor):
        def _get_grid_search_params(self):
            return {}

        def _get_estimator(self):
            raise RuntimeError("Not used in dummy mode")

    replica_config = ReplicaConfig(
        model_name="step-moe-noquant",
        device="a800",
        network_device="a100_pairwise_nvlink",
        attn_tensor_parallel_size=1,
        attn_dp=1,
    )
    model_config = replica_config.model_config
    assert model_config is not None

    compute_path = tmp_path / "linear_op.csv"
    _write_csv(
        compute_path,
        [
            "profiling_precision",
            "model_arch",
            "quant_signature",
            "measurement_type",
            "n_head",
            "n_kv_head",
            "n_embd",
            "n_expanded_embd",
            "use_gated_mlp",
            "vocab_size",
            "num_tensor_parallel_workers",
            "time_stats.attn_pre_proj.median",
        ],
        {
            "profiling_precision": model_config.get_default_precision().name,
            "model_arch": getattr(model_config, "model_arch", "generic"),
            "quant_signature": getattr(model_config, "get_quant_signature", lambda: "none")(),
            "measurement_type": "cuda_event",
            "n_head": model_config.num_q_heads,
            "n_kv_head": model_config.num_kv_heads,
            "n_embd": model_config.embedding_dim,
            "n_expanded_embd": model_config.mlp_hidden_dim,
            "use_gated_mlp": model_config.use_gated_mlp,
            "vocab_size": model_config.vocab_size,
            "num_tensor_parallel_workers": replica_config.attn_tensor_parallel_size,
            "time_stats.attn_pre_proj.median": 1.0,
        },
    )

    attention_path = tmp_path / "attention.csv"
    _write_csv(
        attention_path,
        [
            "profiling_precision",
            "model_arch",
            "quant_signature",
            "measurement_type",
            "n_embd",
            "n_q_head",
            "n_kv_head",
            "block_size",
            "num_tensor_parallel_workers",
            "prefill_chunk_size",
            "batch_size",
            "kv_cache_size",
            "time_stats.attn_kv_cache_save.median",
        ],
        {
            "profiling_precision": model_config.get_default_precision().name,
            "model_arch": getattr(model_config, "model_arch", "generic"),
            "quant_signature": getattr(model_config, "get_quant_signature", lambda: "none")(),
            "measurement_type": "cuda_event",
            "n_embd": model_config.embedding_dim,
            "n_q_head": model_config.num_q_heads,
            "n_kv_head": model_config.num_kv_heads,
            "block_size": 16,
            "num_tensor_parallel_workers": replica_config.attn_tensor_parallel_size,
            "prefill_chunk_size": 0,
            "batch_size": 1,
            "kv_cache_size": 0,
            "time_stats.attn_kv_cache_save.median": 0.1,
        },
    )

    predictor_config = RandomForrestExecutionTimePredictorConfig(enable_dummy_mode=True)
    metrics_config = MetricsConfig(output_dir=str(tmp_path / "sim_out"))
    scheduler_config = VllmV1SchedulerConfig(max_tokens_in_batch=16384)

    predictor = _DummyPredictorImpl(
        predictor_config=predictor_config,
        replica_config=replica_config,
        replica_scheduler_config=scheduler_config,
        metrics_config=metrics_config,
        cluster_type=ClusterType.MONOLITHIC,
        training_file_paths={
            "compute_input_file": str(compute_path),
            "attention_input_file": str(attention_path),
        },
    )

    assert predictor._max_tokens >= scheduler_config.max_tokens_in_batch


def test_prefill_max_tokens_covers_prediction_prefill_chunk_size(tmp_path: Path) -> None:
    from frontier.config import (
        MetricsConfig,
        RandomForrestExecutionTimePredictorConfig,
        ReplicaConfig,
        VllmV1SchedulerConfig,
    )
    from frontier.execution_time_predictor.sklearn_execution_time_predictor import (
        SklearnExecutionTimePredictor,
    )
    from frontier.types import ClusterType

    class _DummyPredictorImpl(SklearnExecutionTimePredictor):
        def _get_grid_search_params(self):
            return {}

        def _get_estimator(self):
            raise RuntimeError("Not used in dummy mode")

    replica_config = ReplicaConfig(
        model_name="step-moe-noquant",
        device="a800",
        network_device="a100_pairwise_nvlink",
        attn_tensor_parallel_size=1,
        attn_dp=1,
    )
    model_config = replica_config.model_config
    assert model_config is not None

    predictor_config = RandomForrestExecutionTimePredictorConfig(
        enable_dummy_mode=True,
        prediction_max_tokens_per_request=4096,
        prediction_max_prefill_chunk_size=16384,
    )
    predictor = _DummyPredictorImpl(
        predictor_config=predictor_config,
        replica_config=replica_config,
        replica_scheduler_config=VllmV1SchedulerConfig(max_tokens_in_batch=4096),
        metrics_config=MetricsConfig(output_dir=str(tmp_path / "sim_out")),
        cluster_type=ClusterType.PREFILL,
    )

    assert predictor._max_tokens >= predictor_config.prediction_max_prefill_chunk_size


def test_cache_write_decode_context_includes_unprocessed_handoff_token() -> None:
    from types import SimpleNamespace

    from frontier.execution_time_predictor.sklearn_execution_time_predictor import (
        SklearnExecutionTimePredictor,
    )

    class _DummyPredictorImpl(SklearnExecutionTimePredictor):
        def _get_grid_search_params(self):
            return {}

        def _get_estimator(self):
            raise RuntimeError("Not used in this unit test")

    predictor = _DummyPredictorImpl.__new__(_DummyPredictorImpl)
    predictor._config = SimpleNamespace(kv_cache_prediction_granularity=64)
    request = SimpleNamespace(
        _is_prefill_complete=True,
        is_decoding=True,
        is_recomputing=False,
        num_processed_tokens=512,
        num_context_tokens=512,
        num_processed_decode_tokens=0,
        num_emitted_decode_tokens=1,
    )
    batch = SimpleNamespace(requests=[request], request_is_decoding=[True])

    assert predictor._get_cache_write_decode_params(batch) == (1, 576)

    no_handoff_request = SimpleNamespace(
        _is_prefill_complete=True,
        is_decoding=True,
        is_recomputing=False,
        num_processed_tokens=512,
        num_context_tokens=512,
        num_processed_decode_tokens=0,
        num_emitted_decode_tokens=0,
    )
    assert predictor._get_cache_write_decode_params(
        SimpleNamespace(requests=[no_handoff_request], request_is_decoding=[True])
    ) == (1, 512)


@pytest.mark.parametrize(
    ("processed_decode_tokens", "emitted_decode_tokens"),
    [(-1, 0), (2, 1)],
)
def test_cache_write_decode_context_rejects_invalid_token_counters(
    processed_decode_tokens: int,
    emitted_decode_tokens: int,
) -> None:
    from types import SimpleNamespace

    from frontier.execution_time_predictor.sklearn_execution_time_predictor import (
        SklearnExecutionTimePredictor,
    )

    class _DummyPredictorImpl(SklearnExecutionTimePredictor):
        def _get_grid_search_params(self):
            return {}

        def _get_estimator(self):
            raise RuntimeError("Not used in this unit test")

    predictor = _DummyPredictorImpl.__new__(_DummyPredictorImpl)
    request = SimpleNamespace(
        num_processed_tokens=512,
        num_processed_decode_tokens=processed_decode_tokens,
        num_emitted_decode_tokens=emitted_decode_tokens,
    )

    with pytest.raises(ValueError, match="(?i)decode token"):
        predictor._get_cache_write_decode_context(request)


def test_attention_decode_execution_time_mixed_batch_fail_fast_for_non_monolithic_cluster() -> None:
    from frontier.execution_time_predictor.sklearn_execution_time_predictor import (
        SklearnExecutionTimePredictor,
    )
    from frontier.types import ClusterType

    class _DummyPredictorImpl(SklearnExecutionTimePredictor):
        def _get_grid_search_params(self):
            return {}

        def _get_estimator(self):
            raise RuntimeError("Not used in this unit test")

    predictor = _DummyPredictorImpl.__new__(_DummyPredictorImpl)
    predictor._cluster_type = ClusterType.DECODE
    batch = SimpleNamespace(
        id=101,
        num_prefill_tokens=1024,
        num_decode_tokens=2,
    )

    with pytest.raises(ValueError, match="co-location"):
        predictor._get_attention_decode_execution_time(batch)


def test_on_demand_prediction_uses_dataframe_feature_names() -> None:
    import warnings

    from sklearn.ensemble import RandomForestRegressor

    from frontier.execution_time_predictor.sklearn_execution_time_predictor import (
        SklearnExecutionTimePredictor,
    )

    class _DummyPredictorImpl(SklearnExecutionTimePredictor):
        def _get_grid_search_params(self):
            return {}

        def _get_estimator(self):
            raise RuntimeError("Not used in this unit test")

    feature_names = ["request_count", "context"]
    training_df = pd.DataFrame(
        [[1.0, 128.0], [2.0, 256.0]],
        columns=feature_names,
    )
    model = RandomForestRegressor(n_estimators=1, random_state=0)
    model.fit(training_df, [0.1, 0.2])

    predictor = _DummyPredictorImpl.__new__(_DummyPredictorImpl)
    predictor._active_measurement_type = None
    predictor._measurement_family_name = lambda _measurement_type: "eager"  # type: ignore[method-assign]
    predictor._operator_costs = trained_costs(predictor, {
        "operator": {
            "_on_demand_prediction": True,
            "_feature_names": feature_names,
            "_model": model,
        }
    })

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        prediction = predictor._operator_costs.time_for_features(
            "operator",
            {
                "request_count": 1.0,
                "context": 128.0,
            },
        )

    assert prediction >= 0.0
    assert not any("valid feature names" in str(warning.message) for warning in caught)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
