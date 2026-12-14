from __future__ import annotations

import logging
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest

from frontier.attention.families import DENSE_ATTENTION_FAMILY
from predictor_cache_fixtures import cache_model, predictor_fixture_config
from frontier.execution_time_predictor.sklearn_execution_time_predictor import (
    SklearnExecutionTimePredictor,
)
from frontier.types import ClusterType
from frontier.types import MeasurementType


class _ConcreteSklearnExecutionTimePredictor(SklearnExecutionTimePredictor):
    def __init__(self):
        inputs = predictor_fixture_config(model_config=replace(cache_model(), is_moe=False))
        inputs.pop("actual_replica_ids")
        super().__init__(**inputs)

    def _get_estimator(self):
        raise AssertionError("unit test bypasses estimator construction")

    def _get_grid_search_params(self):
        raise AssertionError("unit test bypasses grid-search construction")


def _build_predictor(monkeypatch: pytest.MonkeyPatch) -> SklearnExecutionTimePredictor:
    predictor = _ConcreteSklearnExecutionTimePredictor()
    predictor._enable_dummy_mode = False

    monkeypatch.setattr(
        predictor,
        "_log_architecture_attention_shape",
        lambda batch: None,
    )
    monkeypatch.setattr(predictor, "_supports_operation", lambda operation: True)
    monkeypatch.setattr(predictor, "_get_attention_family", lambda: DENSE_ATTENTION_FAMILY)
    monkeypatch.setattr(predictor, "_get_attention_prefill_execution_time", lambda batch, work: 2.0)
    monkeypatch.setattr(predictor, "_get_attention_decode_execution_time", lambda batch, work: 3.0)
    monkeypatch.setattr(
        predictor,
        "_should_use_hybrid_attention_measurement_for_spec_piecewise",
        lambda batch: False,
    )
    monkeypatch.setattr(
        predictor,
        "_get_attention_layer_pre_proj_execution_time",
        lambda batch: 0.5,
    )
    monkeypatch.setattr(
        predictor,
        "_get_attention_layer_post_proj_execution_time",
        lambda batch: 0.7,
    )
    monkeypatch.setattr(predictor, "_get_attention_rope_execution_time", lambda batch: 0.11)
    monkeypatch.setattr(
        predictor,
        "_get_attention_kv_cache_save_execution_time",
        lambda batch: 0.13,
    )
    monkeypatch.setattr(predictor, "_get_attn_norm_layer_act_execution_time", lambda batch: 0.17)
    return predictor


def _build_batch(*, num_prefill_tokens: int, num_decode_tokens: int) -> SimpleNamespace:
    tokens = ([num_prefill_tokens] if num_prefill_tokens else []) + [1] * num_decode_tokens
    return SimpleNamespace(
        id=101,
        is_idle=False,
        num_prefill_tokens=num_prefill_tokens,
        num_decode_tokens=num_decode_tokens,
        total_num_tokens=num_prefill_tokens + num_decode_tokens,
        requests=[SimpleNamespace(num_prefill_tokens=num_prefill_tokens) for _ in tokens],
        spec_decode_metadata=None,
        request_is_decoding=([False] if num_prefill_tokens else []) + [True] * num_decode_tokens,
        num_tokens=tokens,
        num_context_tokens=[0] * len(tokens),
    )


def _extract_total_attention_time(records: list[logging.LogRecord]) -> float:
    total_records = [
        record
        for record in records
        if "[OP-TRACE][MONOLITHIC][ATTENTION][TOTAL]" in record.getMessage()
    ]
    assert len(total_records) == 1
    message = total_records[0].getMessage()
    prefix = "total_attention_time_ms="
    return float(message.split(prefix, maxsplit=1)[1])


@pytest.mark.parametrize(
    ("num_prefill_tokens", "num_decode_tokens", "expected_prefill_time"),
    [
        (0, 4, 0.0),
        (5, 4, 2.0),
    ],
)
def test_attention_trace_total_includes_decode(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    num_prefill_tokens: int,
    num_decode_tokens: int,
    expected_prefill_time: float,
) -> None:
    predictor = _build_predictor(monkeypatch)
    batch = _build_batch(
        num_prefill_tokens=num_prefill_tokens,
        num_decode_tokens=num_decode_tokens,
    )

    frontier_logger = logging.getLogger("frontier")
    frontier_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.INFO, logger="frontier"):
            attention_time = predictor.predict_attention_layer_time(
                batch=batch,
                layer_id=0,
                cluster_type=ClusterType.MONOLITHIC,
            )
    finally:
        frontier_logger.removeHandler(caplog.handler)

    expected_total = sum(
        (
            0.17,  # input_layernorm
            0.5,  # attn_pre_proj
            0.11,  # attn_rope
            expected_prefill_time,
            3.0,  # attn_decode
            0.13,  # attn_kv_cache_save
            0.7,  # attn_post_proj
        )
    )
    assert attention_time.attention_decode_execution_time == pytest.approx(3.0)
    assert _extract_total_attention_time(caplog.records) == pytest.approx(
        expected_total
    )


def test_dsa_frozen_fails_fast_in_dummy_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    predictor = _ConcreteSklearnExecutionTimePredictor()
    predictor._model_config = replace(predictor._model_config, model_type="deepseek_v3_2")

    monkeypatch.setattr(
        predictor,
        "_log_architecture_attention_shape",
        lambda batch: None,
    )
    with pytest.raises(ValueError, match="full/shared index bindings"):
        predictor.predict_attention_layer_time(
            batch=_build_batch(num_prefill_tokens=1, num_decode_tokens=0),
            layer_id=0,
            cluster_type=ClusterType.MONOLITHIC,
        )


def test_dense_attention_skips_trace_payload_when_info_disabled(monkeypatch, caplog):
    predictor = _build_predictor(monkeypatch)
    batch = _build_batch(num_prefill_tokens=5, num_decode_tokens=4)
    with caplog.at_level(logging.INFO, logger="frontier"):
        expected = predictor.predict_attention_layer_time(batch, 0, ClusterType.MONOLITHIC)

    # Request lengths are used only for the trace. Work counts live on the batch.
    batch.requests = [object() for _ in batch.requests]
    with caplog.at_level(logging.WARNING, logger="frontier"):
        actual = predictor.predict_attention_layer_time(batch, 0, ClusterType.MONOLITHIC)
    assert actual == expected
