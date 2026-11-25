"""Operator feature comparison: training sets, blind splits, query paths and the per-unit-time fit."""

from __future__ import annotations

import itertools
from dataclasses import replace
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
    rows[comparison.RANDOM_SPLIT_DRAW] = comparison.random_split_draws(rows)
    return comparison.OperatorCase(
        table="synthetic",
        setting="TP1",
        model=model,
        rows=rows,
        target=TARGET,
        feature_sets={comparison.CURRENT: (SIZE,), comparison.WORK_COUNTS: (COUNT,)},
        size_columns=(SIZE,),
        calls={"prefill": (COUNT,)},
    )


def scored(results, query_path=comparison.FIT, blind_group=comparison.ALL_BLIND):
    return [
        row for row in results
        if row["query_path"] == query_path and row["blind_group"] == blind_group
    ]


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
            assert set(case.feature_sets) == {
                comparison.CURRENT, *comparison.ATTENTION_KERNEL_WORK[case.target]
            }
            assert case.comparable.all()
            assert case.calls == comparison.ATTENTION_CALLS[model]
            assert case.rows[comparison.RANDOM_SPLIT_DRAW].between(0, 1).all()
            assert (case.rows[TENSOR_PARALLEL] == int(setting.removeprefix("TP"))).all()
    mixed = next(case for case in cases if case.model == "attn_prefill_mixed")
    decode_in_mixed = next(case for case in cases if case.model == "attn_decode_in_mixed")
    assert (mixed.rows[comparison.WORK + "prefill_requests"] > 0).all()
    assert (decode_in_mixed.rows[comparison.WORK + "decode_requests"] > 0).all()
    single_request = next(case for case in cases if case.model == "attn_prefill").rows
    new_tokens = single_request[comparison.WORK + "query_tokens"]
    cached_tokens = single_request[comparison.WORK + "key_tokens"] - new_tokens
    assert (single_request[comparison.QUERY_NEW_PAIRS] == new_tokens**2).all()
    assert (single_request[comparison.QUERY_CACHED_PAIRS] == new_tokens * cached_tokens).all()
    assert (
        mixed.rows[comparison.QUERY_NEW_PAIRS] + mixed.rows[comparison.QUERY_CACHED_PAIRS]
        == mixed.rows[comparison.WORK + "query_key_pairs"]
    ).all()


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
    assert list(by_setting["TP1 EP1"].calls) == ["lane with local rows"]
    assert by_setting["TP1 EP2"].calls["lane without local rows"] == (comparison.WORK + "domain_routed_rows",)
    calls = by_setting["TP1 EP2"].calls_of(comparison.WORK_COUNTS)
    assert {kind: above_zero.tolist() for kind, above_zero in calls.items()} == {
        "lane with local rows": [True, True],
        "lane without local rows": [True, False],
    }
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
    assert {row["blind_group"] for row in results} == {
        comparison.ALL_BLIND, comparison.OUTSIDE_RANGE, comparison.OUTSIDE_SPLIT_SIZE_RANGE,
    }
    assert all(row["exact_rows"] == 0 for row in results)
    results = scored(results)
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
        features, target = comparison.pooled_training_rows(
            cases, splits_by_model, split, scored_case, comparison.WORK_COUNTS
        )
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

    one_model = [
        row for row in scored(results) if row["feature_set"] == comparison.WORK_COUNTS_ONE_MODEL
    ]
    scored_rows = [(row["model"], row["estimator"], row["train_rows"], row["blind_rows"]) for row in one_model]
    assert sorted(scored_rows) == sorted(
        (model, estimator, train_rows, blind_rows)
        for model, train_rows, blind_rows in (("attn_prefill", 16, 12), ("attn_prefill_mixed", 40, 16))
        for estimator in comparison.WORK_COUNT_ESTIMATORS
    )
    for row in one_model:
        if row["estimator"] == comparison.PER_UNIT_TIMES:
            assert row["median_ape_percent"] < 1e-6


def repeated_measurement_case():
    """Six sizes measured four times each; the repeats of a size differ in measured time."""
    case = linear_time_case("attn_prefill", [100, 200, 300, 400, 500, 600])
    repeat = np.tile(np.arange(4), 6)
    return comparison.OperatorCase(
        **{**case.__dict__, "rows": case.rows.assign(**{TARGET: case.rows[TARGET] * (1 + 0.1 * repeat)})}
    )


def test_blind_rows_are_grouped_by_what_the_trained_rows_hold():
    case = repeated_measurement_case()
    size = case.rows[SIZE].to_numpy()
    first_repeats = np.tile(np.arange(4), 6) < 2
    trained = np.isin(size, [100, 300, 500]) | ((size == 200) & first_repeats)

    blind = comparison.blind_rows_of_case(case, comparison.Split(trained, SIZE))

    assert blind.of_case.sum() == 2 + 4 + 4
    blind_size = size[blind.of_case]
    assert sorted(blind_size[blind.groups[comparison.REPEATED_SHAPE]]) == [200, 200]
    assert sorted(blind_size[blind.groups[comparison.UNSEEN_SHAPE_INSIDE_RANGE]]) == [400] * 4
    assert sorted(blind_size[blind.groups[comparison.OUTSIDE_RANGE]]) == [600] * 4
    assert sorted(blind_size[blind.groups[comparison.OUTSIDE_SPLIT_SIZE_RANGE]]) == [600] * 4
    assert blind.groups[comparison.ALL_BLIND].all()
    assert len(np.unique(blind.shape)) == 3
    without_split_size = comparison.blind_rows_of_case(case, comparison.Split(trained))
    assert not without_split_size.groups[comparison.OUTSIDE_SPLIT_SIZE_RANGE].any()


def test_rows_outside_in_another_size_are_kept_apart_from_the_blind_sizes_of_the_split():
    cached = comparison.CACHED_TOKENS_PER_PREFILL_REQUEST
    # New tokens 100 and 300 are trained with up to 10 cached tokens; 200 lies between them, 400 above.
    rows = pd.DataFrame(
        {
            SIZE: [100.0, 100.0, 300.0, 300.0, 200.0, 200.0, 400.0, 400.0],
            cached: [0.0, 10.0, 0.0, 10.0, 5.0, 50.0, 5.0, 50.0],
        }
    )
    rows[COUNT] = rows[SIZE] + rows[cached]
    rows[TARGET] = FIXED_TIME + TIME_PER_TOKEN * rows[COUNT]
    case = comparison.OperatorCase(
        table="synthetic", setting="TP1", model="attn_prefill", rows=rows, target=TARGET,
        feature_sets={comparison.CURRENT: (SIZE, cached), comparison.WORK_COUNTS: (COUNT,)},
        size_columns=(SIZE, cached), calls={"prefill": (COUNT,)},
    )
    trained = rows[SIZE].isin([100.0, 300.0]).to_numpy()

    blind = comparison.blind_rows_of_case(case, comparison.Split(trained, SIZE))

    blind_rows = rows[blind.of_case]

    def rows_of(group):
        return sorted(zip(blind_rows[SIZE][blind.groups[group]], blind_rows[cached][blind.groups[group]]))

    assert rows_of(comparison.UNSEEN_SHAPE_INSIDE_RANGE) == [(200, 5)]
    assert rows_of(comparison.OUTSIDE_RANGE) == [(200, 50), (400, 5), (400, 50)]
    assert rows_of(comparison.OUTSIDE_SPLIT_SIZE_RANGE) == [(400, 5), (400, 50)]


def test_a_measurement_two_models_train_on_is_on_one_side_of_a_random_split():
    table = repeated_measurement_case().rows
    first = comparison.OperatorCase(
        **{**linear_time_case("attn_prefill", [100]).__dict__, "rows": table.iloc[:16].reset_index(drop=True)}
    )
    second = comparison.OperatorCase(
        **{
            **linear_time_case("attn_prefill_mixed", [100]).__dict__,
            "rows": table.iloc[8:].reset_index(drop=True),
        }
    )
    cases = [first, second]
    splits_by_model = {case.model: comparison.splits_of_case(case)[0] for case in cases}

    for split in ("random_80", "random_20"):
        first_trained = splits_by_model[first.model][split].trained
        second_trained = splits_by_model[second.model][split].trained
        assert (first_trained[8:] == second_trained[:8]).all()
        assert 0 < first_trained.sum() < len(first_trained)
        for scored_case, trained in ((first, first_trained), (second, second_trained)):
            _, trained_time = comparison.pooled_training_rows(
                cases, splits_by_model, split, scored_case, comparison.WORK_COUNTS
            )
            assert not set(scored_case.measured[~trained]) & set(trained_time)


def test_every_other_split_scores_its_largest_size_as_outside_the_trained_range():
    case = repeated_measurement_case()

    results, _ = comparison.compare_kernel([case], small_forest(), ["every_other:*"])

    rows = {
        row["blind_group"]: (row["blind_rows"], row["blind_shapes"])
        for row in results
        if row["feature_set"] == comparison.CURRENT and row["query_path"] == comparison.FIT
    }
    assert rows == {
        comparison.ALL_BLIND: (12, 3),
        comparison.UNSEEN_SHAPE_INSIDE_RANGE: (8, 2),
        comparison.OUTSIDE_RANGE: (4, 1),
        comparison.OUTSIDE_SPLIT_SIZE_RANGE: (4, 1),
    }


def test_trained_shapes_are_answered_with_their_mean_measured_time():
    assert comparison.exact_measured_time(
        np.array([[1.0, 2.0], [1.0, 2.0], [3.0, 4.0]]),
        np.array([1.0, 3.0, 5.0]),
        np.array([[1.0, 2.0], [9.0, 9.0], [3.0, 4.0]]),
    ) == pytest.approx([2.0, np.nan, 5.0], nan_ok=True)

    results, _ = comparison.compare_kernel([repeated_measurement_case()], small_forest(), ["random_80"])

    repeated = {
        (row["feature_set"], row["estimator"], row["query_path"]): row
        for row in results
        if row["blind_group"] == comparison.REPEATED_SHAPE
    }
    assert len(repeated) == 2 * 4
    for (_, _, query_path), row in repeated.items():
        assert row["blind_rows"] > 0
        assert row["exact_rows"] == (row["blind_rows"] if query_path == comparison.EXACT_THEN_FIT else 0)
    exact = [row for key, row in repeated.items() if key[2] == comparison.EXACT_THEN_FIT]
    assert len({row["median_ape_percent"] for row in exact}) == 1


DECODE_WORK = np.array([[4.0, 4.0, 0.0], [8.0, 8.0, 0.0]])
DECODE_TIME = np.array([0.01, 0.03])
# Decode work counts: decode requests, decode context tokens, prefill query tokens.
DECODE_CALLS = {"decode": np.array([True, True, False])}
ONE_COUNT_CALLS = {"prefill": np.array([True])}


def test_per_unit_times_give_a_positive_time_below_the_trained_sizes():
    fit = comparison.PerUnitTimes(DECODE_WORK, DECODE_TIME, DECODE_CALLS)

    time = fit.time(np.array([[1.0, 1.0, 0.0]]))

    assert fit.fixed_time >= 0
    assert np.isfinite(time).all() and (time > 0).all()

    sizes = np.array([[100.0], [200.0], [400.0], [800.0]])
    time_with_negative_offset = 0.01 * sizes[:, 0] - 0.5
    below_trained = comparison.PerUnitTimes(sizes, time_with_negative_offset, ONE_COUNT_CALLS).time(np.array([[10.0]]))
    assert np.isfinite(below_trained).all() and (below_trained > 0).all()


def test_per_unit_times_recover_a_fixed_time_and_a_time_per_unit():
    sizes = np.array([[100.0], [200.0], [400.0], [800.0]])

    fit = comparison.PerUnitTimes(sizes, FIXED_TIME + TIME_PER_TOKEN * sizes[:, 0], ONE_COUNT_CALLS)

    assert fit.fixed_time == pytest.approx(FIXED_TIME)
    assert fit.time(np.array([[10.0], [6400.0]])) == pytest.approx(
        [FIXED_TIME + TIME_PER_TOKEN * 10, FIXED_TIME + TIME_PER_TOKEN * 6400]
    )


def test_a_measured_time_that_follows_no_work_count_has_no_per_unit_times():
    with pytest.raises(comparison.EstimatorUndefined, match="follows no work count"):
        comparison.PerUnitTimes(DECODE_WORK, np.array([0.02, 0.02]), DECODE_CALLS)
    with pytest.raises(comparison.EstimatorUndefined, match="follows no work count"):
        comparison.PerUnitTimes(DECODE_WORK[:1], DECODE_TIME[:1], DECODE_CALLS)


def test_a_fixed_time_is_reported_only_when_the_trained_rows_determine_it():
    sizes = np.array([100.0, 200.0, 400.0, 800.0])
    time = FIXED_TIME + TIME_PER_TOKEN * sizes
    one_request_each = np.column_stack([np.ones(4), sizes])

    fit = comparison.PerUnitTimes(one_request_each, time, {"prefill": np.array([True, True])})

    assert fit.fixed_time is None
    assert fit.time(np.array([[1.0, 6400.0]])) == pytest.approx([FIXED_TIME + TIME_PER_TOKEN * 6400])
    with pytest.raises(comparison.EstimatorUndefined, match="do not determine the time of 1 rows"):
        fit.time(np.array([[2.0, 6400.0]]))


def test_per_unit_times_are_undefined_on_rows_the_trained_rows_do_not_determine():
    two_rows = comparison.PerUnitTimes(DECODE_WORK, DECODE_TIME, DECODE_CALLS)
    with pytest.raises(comparison.EstimatorUndefined, match="do not determine the time of 1 rows"):
        two_rows.time(np.array([[6.0, 6.0, 0.0], [6.0, 6.0, 128.0]]))


def test_a_fit_that_gives_the_smallest_call_of_a_kind_no_time_is_undefined():
    decode_beside_prefill = np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 2.0], [2.0, 3.0, 3.0], [2.0, 4.0, 5.0]])
    # 0.01 ms per prefill query token, a count that a pure decode call does not have.
    time = np.array([0.01, 0.02, 0.03, 0.05])

    with pytest.raises(comparison.EstimatorUndefined, match="smallest decode call is zero"):
        comparison.PerUnitTimes(decode_beside_prefill, time, DECODE_CALLS)

    fit = comparison.PerUnitTimes(
        decode_beside_prefill, time, {"decode beside prefill": np.array([True, True, True])}
    )
    assert fit.fixed_time == 0
    assert fit.time(np.array([[1.0, 1.0, 1.0]])) == pytest.approx([0.01])


def test_the_order_of_the_trained_rows_does_not_decide_whether_the_fit_is_defined():
    decode_beside_prefill = np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 2.0], [2.0, 3.0, 3.0], [2.0, 4.0, 5.0]])
    # The solver leaves rounding residue on the decode counts in some orders of these rows.
    time = 0.01 * decode_beside_prefill[:, 2]

    for order in itertools.permutations(range(len(time))):
        with pytest.raises(comparison.EstimatorUndefined, match="smallest decode call is zero"):
            comparison.PerUnitTimes(decode_beside_prefill[list(order)], time[list(order)], DECODE_CALLS)


def test_a_row_every_best_fit_times_alike_is_answered_outside_the_trained_rows():
    # Context tokens and prefill query tokens are equal on every trained row, and the time
    # is 0.01 ms per decode request. A best fit could move time between the two equal counts
    # only by taking one of them below zero, so every best fit holds both at zero.
    work = np.array([[1.0, 2.0, 2.0], [2.0, 3.0, 3.0], [2.0, 5.0, 5.0], [3.0, 4.0, 4.0]])

    for order in itertools.permutations(range(len(work))):
        fit = comparison.PerUnitTimes(work[list(order)], 0.01 * work[list(order), 0], DECODE_CALLS)

        assert fit.fixed_time == 0
        assert fit.time(np.array([[1.0, 2.0, 0.0], [4.0, 0.0, 9.0]])) == pytest.approx([0.01, 0.04])


def test_a_table_comparison_lists_the_cases_it_compared():
    compared, results, skipped = comparison.compare_table(
        COMPUTE_ROOT, MOE_TABLE, small_forest(), settings=["TP1 EP1"], models=[],
        split_patterns=["random_80"], max_case_rows=None,
    )

    cases, _ = comparison.grouped_gemm_cases(COMPUTE_ROOT / MOE_TABLE, MOE_TABLE)
    case = next(case for case in cases if case.setting == "TP1 EP1")
    assert compared == [
        dict(table=MOE_TABLE, setting="TP1 EP1", kernel="moe_grouped_gemm", model="moe_grouped_gemm",
             rows=len(case.rows), comparable_rows=len(case.rows))
    ]
    assert {row["split"] for row in results} == {"random_80"}
    assert {row["feature_set"] for row in results} == {*case.feature_sets, comparison.WORK_COUNTS_SHARED_TP}


def prefill_at_tp(tp, cached_tokens, draws, measured):
    key_tokens = 1 + np.array(cached_tokens)
    requests, query, keys, pairs = comparison.PREFILL_KERNEL_WORK
    size = comparison.CACHED_TOKENS_PER_PREFILL_REQUEST
    rows = pd.DataFrame({requests: 1, query: 1, keys: key_tokens, pairs: key_tokens, size: cached_tokens,
                         "n_q_head": 8, "n_kv_head": 2, TENSOR_PARALLEL: tp,
                         comparison.RANDOM_SPLIT_DRAW: draws, TARGET: measured})
    return comparison.OperatorCase(
        table="attention.csv", setting=f"TP{tp}", model="attn_prefill", rows=rows, target=TARGET,
        feature_sets={comparison.CURRENT: (size,), comparison.WORK_COUNTS: comparison.PREFILL_KERNEL_WORK},
        size_columns=(size,), calls=comparison.ATTENTION_CALLS["attn_prefill"],
    )


def test_rank_attention_counts_shard_query_heads_and_replicate_kv_heads():
    for tp, prefill, decode in [(2, [1, 4, 3, 12], [8, 10, 4]), (8, [1, 1, 3, 3], [2, 10, 1])]:
        case = prefill_at_tp(tp, [2], [0.1], [0.5])
        assert comparison.rank_work_counts(case).tolist() == [prefill]
        counts = comparison.DECODE_KERNEL_WORK
        mixed = replace(case, target="time_stats.attn_decode.median",
                        rows=case.rows.assign(**dict(zip(counts, [2, 10, 1]))),
                        feature_sets={comparison.WORK_COUNTS: counts})
        assert comparison.rank_work_counts(mixed).tolist() == [decode]


def test_rank_gemm_counts_use_domain_elements_and_the_lanes_own_padded_products():
    domain, local = comparison.GROUPED_GEMM_WORK
    case = prefill_at_tp(1, [1], [0.1], [0.5])
    for tp, ep, local_rows, expected in [(1, 2, 4, [192, 384]), (2, 1, 8, [144, 384])]:
        # Eight routed rows (four tokens). The sum reads eight hidden vectors
        # and writes four; the activation reads two local widths and writes one.
        rows = pd.DataFrame([{domain: 8, local: local_rows, "hidden_dim": 8, "expert_hidden_dim": 4,
                              "router_topk": 2, "use_gated": True, TENSOR_PARALLEL: tp}])
        gemm = replace(case, setting=f"TP{tp} EP{ep}", target="time_stats.moe_grouped_gemm.median",
                       rows=rows, feature_sets={comparison.WORK_COUNTS: comparison.GROUPED_GEMM_WORK})
        assert comparison.rank_work_counts(gemm).tolist() == [expected]


def test_shared_random_fit_uses_no_blind_time_even_from_a_case_without_a_scored_split():
    cases = [prefill_at_tp(tp, [1, 1, 1], [0.1, 0.2, 0.9], [time, time, 2 * time])
             for tp, time in [(1, 18), (4, 12)]]
    # All three settings have one raw shape. Neither scored case defines a
    # per-unit time alone; the two ranks together determine both trained times.
    for case in cases:
        with pytest.raises(comparison.EstimatorUndefined, match="follows no work count"):
            comparison.PerUnitTimes(comparison.rank_work_counts(case)[:2], case.measured[:2],
                                    case.calls_of(comparison.WORK_COUNTS))
    no_train = prefill_at_tp(2, [1], [0.95], [10000])
    results, skipped = comparison.compare_shared_tp([*cases, no_train], small_forest(), ["random_80"])
    assert skipped == []
    assert {(r["setting"], r["estimator"], r["query_path"]) for r in results} == set(itertools.product(
        ["TP1", "TP4"], comparison.PER_UNIT_TIME_ESTIMATORS, [comparison.FIT, comparison.EXACT_THEN_FIT]))
    for row in results:
        assert (row["train_rows"], row["blind_rows"]) == (4, 1)
        assert row["blind_group"] in (comparison.ALL_BLIND, comparison.REPEATED_SHAPE)
        assert row["median_ape_percent"] == pytest.approx(50)
        assert row["exact_rows"] == int(row["query_path"] == comparison.EXACT_THEN_FIT)


def test_shared_size_fit_holds_the_scored_settings_blind_sizes_out_of_every_setting():
    cases = []
    for tp, sizes in [(1, np.arange(4)), (2, np.arange(2, 6))]:
        cases.append(prefill_at_tp(tp, sizes, [0.5] * len(sizes), 5 + (1 + sizes) * (8 // tp)))
    results, skipped = comparison.compare_shared_tp(cases, small_forest(), ["small_to_large:*", "every_other:*"])
    assert skipped == []
    for row in results:
        every_other = row["split"].startswith("every_other:")
        # TP1 reserves 1,3 (or all >1.5); TP2 reserves 3,5 (or all >3.5).
        expected = 5 if every_other else {"TP1": 2, "TP2": 6}[row["setting"]]
        assert row["train_rows"] == expected
        assert row["median_ape_percent"] < 1e-8
    for case in cases:
        baseline, _ = comparison.compare_kernel([case], small_forest(), ["small_to_large:*", "every_other:*"])
        def groups(rows, feature_set):
            return {(r["split"], r["query_path"], r["blind_group"], r["blind_rows"], r["blind_shapes"])
                    for r in rows if r["feature_set"] == feature_set and r["setting"] == case.setting}
        assert groups(results, comparison.WORK_COUNTS_SHARED_TP) == groups(baseline, comparison.CURRENT)


def decode_at_tp(tp, requests, context_tokens, draws, measured):
    decode_requests, context, prefill_query = comparison.DECODE_KERNEL_WORK
    target = "time_stats.attn_decode.median"
    rows = pd.DataFrame({decode_requests: requests, context: context_tokens, prefill_query: 0,
                         "n_q_head": 8, "n_kv_head": 2, TENSOR_PARALLEL: tp,
                         comparison.RANDOM_SPLIT_DRAW: draws, target: measured})
    return comparison.OperatorCase(
        table="attention.csv", setting=f"TP{tp}", model="attn_decode", rows=rows, target=target,
        feature_sets={comparison.CURRENT: (decode_requests, context),
                      comparison.WORK_COUNTS: comparison.DECODE_KERNEL_WORK},
        size_columns=(decode_requests,), calls=comparison.ATTENTION_CALLS["attn_decode"],
    )


def test_equal_rank_work_at_two_tp_sizes_is_answered_from_the_scored_settings_own_rows():
    draws = [0.1, 0.2, 0.3, 0.9]
    # Both settings have the per-rank work (8, 20), (16, 40), (32, 80) and
    # repeat the middle row blind; TP2 takes three times as long as TP1.
    cases = [decode_at_tp(1, [1, 2, 4, 2], [10, 20, 40, 20], draws, [1, 2, 4, 2]),
             decode_at_tp(2, [2, 4, 8, 4], [20, 40, 80, 40], draws, [3, 6, 12, 6])]
    assert comparison.rank_work_counts(cases[0]).tolist() == comparison.rank_work_counts(cases[1]).tolist()

    results, skipped = comparison.compare_shared_tp(cases, small_forest(), ["random_80"])

    assert skipped == []
    # The shared per-unit times take t and 3t at equal work as 1.2t: the best relative fit.
    shared_fit_error = {"TP1": 20, "TP2": 60}
    for row in results:
        shared_fit_only = (row["estimator"], row["query_path"]) == (comparison.PER_UNIT_TIMES, comparison.FIT)
        expected = shared_fit_error[row["setting"]] if shared_fit_only else 0
        assert row["median_ape_percent"] == pytest.approx(expected, abs=1e-6)
        assert row["train_rows"] == 6


def test_a_constant_shared_fit_records_its_reason_for_each_scored_setting_and_estimator():
    cases = [prefill_at_tp(tp, [1, 2, 3], [0.1, 0.2, 0.9], [1, 1, 1]) for tp in [1, 4]]
    results, skipped = comparison.compare_shared_tp(cases, small_forest(), ["random_80"])
    assert not results
    assert {(s["setting"], s["reason"]) for s in skipped} == {
        (setting, f"{comparison.WORK_COUNTS_SHARED_TP} {estimator}: "
                  "the fitted time of the trained rows follows no work count")
        for setting in ["TP1", "TP4"] for estimator in comparison.PER_UNIT_TIME_ESTIMATORS
    }


def test_a_blind_call_outside_the_trained_directions_only_skips_its_own_case():
    single = prefill_at_tp(1, [0, 1, 2], [0.1, 0.2, 0.9], [11, 12, 13])
    mixed = prefill_at_tp(2, [0, 1, 0], [0.1, 0.2, 0.9], [10.5, 11, 12])
    # Every trained call has one request, so fixed and per-request times can
    # trade off. Only the mixed model asks for the time of two requests.
    mixed.rows.loc[2, list(comparison.PREFILL_KERNEL_WORK)] = [2, 2, 2, 2]
    mixed = replace(mixed, model="attn_prefill_mixed", calls=comparison.ATTENTION_CALLS["attn_prefill_mixed"])

    results, skipped = comparison.compare_shared_tp([single, mixed], small_forest(), ["random_80"])

    assert {r["setting"] for r in results} == {"TP1"}
    assert len(skipped) == 2
    assert all(s["setting"] == "TP2" and "do not determine the time of 1 rows" in s["reason"] for s in skipped)
