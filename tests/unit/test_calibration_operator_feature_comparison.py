"""Operator feature comparison: cases follow Frontier's training sets, and splits keep blind rows blind."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from frontier.config import RandomForrestExecutionTimePredictorConfig
from frontier.moe_load_imbalance import MOE_LOAD_IMBALANCE_FEATURES
from tests.comparison.calibration import operator_feature_comparison as comparison

COMPUTE_ROOT = Path(__file__).resolve().parents[2] / "data/profiling/vllm/v0.10.2/compute"
ATTENTION_TABLE = "h800/Phi-tiny-MoE-instruct/attention_kernel_only.csv"
MOE_TABLE = "h200/Qwen3-30B-A3B-tiny/moe_kernel_only.csv"
MOE_TABLE_WITHOUT_PADDED_COUNT = "h800/Qwen3-30B-A3B-tiny/moe_kernel_only.csv"

TARGET = "time_stats.attn_prefill.median"
COUNT = comparison.WORK + "query_tokens"
SIZE = comparison.NEW_TOKENS_PER_PREFILL_REQUEST
FIXED_TIME = 5.0
TIME_PER_TOKEN = 0.01


def small_forest():
    return comparison.ForestSetting(
        predictor_config=RandomForrestExecutionTimePredictorConfig(),
        fixed_parameters=(20, 8, 2),
        threads=1,
    )


def linear_time_case(model, sizes, repeats=4):
    """A prefill case whose time is a fixed time plus a time per query token."""
    size = np.repeat(np.asarray(sizes, dtype=float), repeats)
    rows = pd.DataFrame({SIZE: size, COUNT: size, TARGET: FIXED_TIME + TIME_PER_TOKEN * size})
    return comparison.OperatorCase(
        table="synthetic",
        setting="TP1",
        model=model,
        rows=rows,
        target=TARGET,
        feature_sets={comparison.CURRENT: (SIZE,), comparison.WORK_COUNTS: (COUNT,)},
        size_columns=(SIZE,),
    )


def test_splits_by_size_train_the_stated_sizes():
    case = linear_time_case("attn_prefill", [100, 200, 300, 400, 500, 600])

    splits, skipped = comparison.splits_of_case(case)

    assert skipped == []
    assert list(splits) == [
        "random_80", "random_20",
        "every_other:new_tokens_per_prefill_request",
        "small_to_large:new_tokens_per_prefill_request",
    ]
    size = case.rows[SIZE]
    every_other = splits["every_other:new_tokens_per_prefill_request"]
    small_to_large = splits["small_to_large:new_tokens_per_prefill_request"]
    assert sorted(size[every_other.trained].unique()) == [100, 300, 500]
    assert sorted(size[small_to_large.trained].unique()) == [100, 200, 300]
    assert every_other.size_column == small_to_large.size_column == SIZE
    assert splits["random_80"].size_column is None
    assert splits["random_80"].trained.sum() > splits["random_20"].trained.sum() > 0


def test_splits_do_not_read_the_measured_time():
    case = linear_time_case("attn_prefill", [100, 200, 300, 400, 500, 600])
    other_time = comparison.OperatorCase(
        **{**case.__dict__, "rows": case.rows.assign(**{TARGET: case.rows[TARGET][::-1].to_numpy() * 3})}
    )

    splits, _ = comparison.splits_of_case(case)
    other_splits, _ = comparison.splits_of_case(other_time)

    assert list(splits) == list(other_splits)
    for name in splits:
        assert (splits[name].trained == other_splits[name].trained).all()


def test_a_size_with_too_few_values_is_reported_and_not_split():
    case = linear_time_case("attn_prefill", [100, 200, 300], repeats=20)

    splits, skipped = comparison.splits_of_case(case)

    assert list(splits) == ["random_80", "random_20"]
    assert [(skip["split"], skip["reason"]) for skip in skipped] == [
        ("every_other:new_tokens_per_prefill_request", "3 values of new_tokens_per_prefill_request; 4 needed"),
        ("small_to_large:new_tokens_per_prefill_request", "3 values of new_tokens_per_prefill_request; 4 needed"),
    ]


def test_attention_cases_are_the_training_sets_frontier_selects():
    cases, skipped = comparison.attention_cases(
        COMPUTE_ROOT / ATTENTION_TABLE, ATTENTION_TABLE, RandomForrestExecutionTimePredictorConfig()
    )

    assert skipped == []
    assert sorted({case.setting for case in cases}) == ["TP1", "TP2", "TP4", "TP8"]
    current_feature_count = {
        "attn_prefill": 2, "attn_decode": 2, "attn_prefill_mixed": 12, "attn_decode_in_mixed": 7,
    }
    kernel = {
        "attn_prefill": "attn_prefill", "attn_prefill_mixed": "attn_prefill",
        "attn_decode": "attn_decode", "attn_decode_in_mixed": "attn_decode",
    }
    for setting in ("TP1", "TP2", "TP4", "TP8"):
        of_setting = {case.model: case for case in cases if case.setting == setting}
        assert set(of_setting) == set(current_feature_count)
        for model, case in of_setting.items():
            assert len(case.feature_sets[comparison.CURRENT]) == current_feature_count[model]
            assert case.kernel == kernel[model]
            assert case.comparable.all()
            assert (case.rows[TENSOR_PARALLEL] == int(setting.removeprefix("TP"))).all()
    mixed = next(case for case in cases if case.model == "attn_prefill_mixed")
    decode_in_mixed = next(case for case in cases if case.model == "attn_decode_in_mixed")
    assert (mixed.rows[comparison.WORK + "prefill_requests"] > 0).all()
    assert (decode_in_mixed.rows[comparison.WORK + "decode_requests"] > 0).all()


TENSOR_PARALLEL = comparison.TENSOR_PARALLEL


def test_grouped_gemm_cases_score_only_rows_with_known_local_padded_rows():
    cases, skipped = comparison.grouped_gemm_cases(COMPUTE_ROOT / MOE_TABLE, MOE_TABLE)

    assert skipped == []
    by_setting = {case.setting: case for case in cases}
    assert set(by_setting) == {"TP1 EP1", "TP1 EP2"}
    for case in cases:
        assert case.feature_sets[comparison.CURRENT] == ("total_routed_tokens", "num_tokens_post_padded")
        assert case.feature_sets[comparison.LOAD_IMBALANCE] == tuple(MOE_LOAD_IMBALANCE_FEATURES)
        assert case.usable(comparison.CURRENT).all()
    assert by_setting["TP1 EP1"].comparable.all()
    expert_parallel = by_setting["TP1 EP2"]
    assert (expert_parallel.comparable == (expert_parallel.rows.load_distribution == "balanced")).all()
    assert 0 < expert_parallel.comparable.sum() < len(expert_parallel.rows)


def test_moe_table_without_the_padded_count_is_reported():
    cases, skipped = comparison.grouped_gemm_cases(
        COMPUTE_ROOT / MOE_TABLE_WITHOUT_PADDED_COUNT, MOE_TABLE_WITHOUT_PADDED_COUNT
    )

    assert cases == []
    assert [skip["table"] for skip in skipped] == [MOE_TABLE_WITHOUT_PADDED_COUNT]
    assert "does not record" in skipped[0]["reason"]


def test_per_unit_times_reach_sizes_above_the_trained_ones_and_a_forest_does_not():
    case = linear_time_case("attn_prefill", [100, 200, 300, 400, 800, 1600, 3200, 6400])

    results, skipped = comparison.compare_kernel([case], small_forest(), ["small_to_large:*"])

    assert skipped == []
    error = {(row["feature_set"], row["estimator"]): row["median_ape_percent"] for row in results}
    assert set(error) == {
        (comparison.CURRENT, comparison.FOREST),
        (comparison.WORK_COUNTS, comparison.FOREST),
        (comparison.WORK_COUNTS, comparison.PER_UNIT_TIMES),
        (comparison.WORK_COUNTS, comparison.PER_UNIT_TIMES_WITH_FOREST_RATIO),
    }
    assert error[(comparison.WORK_COUNTS, comparison.PER_UNIT_TIMES)] < 1e-6
    assert error[(comparison.WORK_COUNTS, comparison.PER_UNIT_TIMES_WITH_FOREST_RATIO)] < 1e-6
    assert error[(comparison.CURRENT, comparison.FOREST)] > 20
    per_unit = next(row for row in results if row["estimator"] == comparison.PER_UNIT_TIMES)
    assert per_unit["fixed_time"] == pytest.approx(FIXED_TIME)
    assert per_unit["train_rows"] == per_unit["blind_rows"] == 16


def test_one_model_per_kernel_trains_on_no_row_at_a_blind_size_of_the_scored_model():
    single_request = linear_time_case("attn_prefill", [100, 200, 300, 400, 500, 600])
    multi_request = linear_time_case("attn_prefill_mixed", [300, 400, 500, 600, 700, 800, 900, 1000])
    too_few_sizes = linear_time_case("attn_prefill_other", [150, 320, 950])
    cases = [single_request, multi_request, too_few_sizes]
    splits_by_model = {case.model: comparison.splits_of_case(case)[0] for case in cases}

    def trained_sizes(split, scored_case):
        features, target = comparison.pooled_training_rows(cases, splits_by_model, split, scored_case)
        assert len(features) == len(target)
        return sorted(np.unique(features[:, 0])), len(target)

    small_to_large = "small_to_large:new_tokens_per_prefill_request"
    # The first model keeps sizes above 350 blind, the second sizes above 650.
    assert trained_sizes(small_to_large, single_request) == ([100, 150, 200, 300, 320], (3 + 1 + 2) * 4)
    assert trained_sizes(small_to_large, multi_request) == (
        [100, 150, 200, 300, 320, 400, 500, 600], (6 + 4 + 2) * 4
    )

    every_other = "every_other:new_tokens_per_prefill_request"
    # Blind sizes: 200, 400, 600 for the first model; 400, 600, 800, 1000 for the second.
    assert trained_sizes(every_other, single_request) == (
        [100, 150, 300, 320, 500, 700, 800, 900, 950, 1000], (3 + 6 + 3) * 4
    )
    assert trained_sizes(every_other, multi_request) == (
        [100, 150, 200, 300, 320, 500, 700, 900, 950], (4 + 4 + 3) * 4
    )

    trained = sum(splits_by_model[case.model]["random_80"].trained.sum() for case in cases)
    for scored_case in cases:
        assert trained_sizes("random_80", scored_case)[1] == trained


def test_one_model_per_kernel_is_scored_on_each_case():
    cases = [
        linear_time_case("attn_prefill", [100, 200, 300, 400, 500, 600]),
        linear_time_case("attn_prefill_mixed", [300, 400, 500, 600, 700, 800, 900, 1000]),
    ]

    results, _ = comparison.compare_kernel(cases, small_forest(), ["small_to_large:*"])

    one_model = [row for row in results if row["feature_set"] == comparison.WORK_COUNTS_ONE_MODEL]
    scored = [(row["model"], row["estimator"], row["train_rows"], row["blind_rows"]) for row in one_model]
    assert sorted(scored) == sorted(
        (model, estimator, train_rows, blind_rows)
        for model, train_rows, blind_rows in (("attn_prefill", 16, 12), ("attn_prefill_mixed", 40, 16))
        for estimator in comparison.WORK_COUNT_ESTIMATORS
    )
    for row in one_model:
        if row["estimator"] == comparison.PER_UNIT_TIMES:
            assert row["median_ape_percent"] < 1e-6
