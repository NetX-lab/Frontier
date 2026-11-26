"""Operator feature comparison: training sets, blind splits, query paths and the per-unit-time fit."""

from __future__ import annotations

import itertools
import warnings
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
GROUPED_GEMM_TIME = "time_stats.moe_grouped_gemm.median"
COUNT = comparison.WORK + "query_tokens"
SIZE = comparison.NEW_TOKENS_PER_PREFILL_REQUEST
FIXED_TIME = 5.0
TIME_PER_TOKEN = 0.01
# A time per unit whose multiples by whole counts are floats without rounding: a measured
# time written with it is that multiple, and a term it leaves at zero is zero in the fit.
TIME_PER_UNIT_WITHOUT_ROUNDING = 2.0**-7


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
        calls={"prefill": {COUNT: 1.0}},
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


@pytest.mark.parametrize("time", [0.0, -1.0, np.inf], ids=["zero", "below_zero", "infinite"])
def test_a_measured_time_that_is_not_finite_and_above_zero_is_refused(time):
    case = linear_time_case("attn_prefill", [100, 200, 300, 400, 500, 600])
    rows = case.rows.copy()
    rows.loc[[1, 7], TARGET] = time

    with pytest.raises(
        ValueError,
        match="synthetic TP1 attn_prefill: 2 rows have a measured time that is not finite and above zero",
    ):
        replace(case, rows=rows).check_measured_times()


def test_a_table_comparison_refuses_measured_times_of_the_selected_cases_only(tmp_path):
    table = pd.read_csv(COMPUTE_ROOT / MOE_TABLE)
    table.loc[table["expert_parallel_size"].eq(2).idxmax(), GROUPED_GEMM_TIME] = 0.0
    (tmp_path / MOE_TABLE).parent.mkdir(parents=True)
    table.to_csv(tmp_path / MOE_TABLE, index=False)

    def compared(compute_root, setting):
        return comparison.compare_table(
            compute_root, MOE_TABLE, small_forest(), settings=[setting], models=[],
            split_patterns=["random_80"], max_case_rows=None,
        )

    assert compared(tmp_path, "TP1 EP1") == compared(COMPUTE_ROOT, "TP1 EP1")
    with pytest.raises(ValueError, match="TP1 EP2 moe_grouped_gemm: 1 rows have a measured time"):
        compared(tmp_path, "TP1 EP2")


def test_a_row_without_a_measured_time_is_used_by_no_feature_set():
    case = linear_time_case("attn_prefill", [100, 200, 300, 400, 500, 600])
    rows = case.rows.copy()
    rows.loc[1, TARGET] = np.nan

    without_one_time = replace(case, rows=rows)

    assert not without_one_time.comparable[1]
    assert without_one_time.comparable.sum() == len(rows) - 1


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
    # Frontier gives a prefill to the mixed model only when the batch holds several prefill requests.
    assert {kind: call.tolist() for kind, call in mixed.calls_of(comparison.WORK_COUNTS).items()} == {
        "prefill of several requests": [2, 2, 2, 2]
    }
    assert {
        kind: call.tolist()
        for kind, call in mixed.calls_of(comparison.WORK_COUNTS_WITH_CACHED_AND_NEW_PAIRS).items()
    } == {"prefill of several requests": [2, 2, 2, 0, 2]}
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
    # One token is routed to 8 experts, in blocks of 16 rows: domain routed rows, local padded rows
    # and active local experts of the smallest call.
    with_active_experts = comparison.WORK_COUNTS_WITH_ACTIVE_EXPERTS
    smallest = {
        setting: {kind: call.tolist() for kind, call in case.calls_of(with_active_experts).items()}
        for setting, case in by_setting.items()
    }
    assert smallest == {
        "TP1 EP1": {"lane with local rows": [8, 128, 8]},
        "TP1 EP2": {"lane with local rows": [8, 16, 1], "lane without local rows": [8, 0, 0]},
    }
    assert by_setting["TP1 EP2"].calls_of(comparison.WORK_COUNTS)["lane without local rows"].tolist() == [8, 0]
    for case in cases:
        scored_rows = case.rows.loc[case.comparable, list(case.feature_sets[with_active_experts])].to_numpy()
        assert (scored_rows >= case.calls_of(with_active_experts)["lane with local rows"]).all()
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
            cases, splits_by_model[scored_case.model][split], comparison.WORK_COUNTS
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
        size_columns=(SIZE, cached), calls={"prefill": {COUNT: 1.0}},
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
                cases, splits_by_model[scored_case.model][split], comparison.WORK_COUNTS
            )
            assert not set(scored_case.measured[~trained]) & set(trained_time)


def with_draws(case, draws):
    return replace(case, rows=case.rows.assign(**{comparison.RANDOM_SPLIT_DRAW: draws}))


def test_one_model_per_kernel_trains_a_donor_on_the_rows_the_scored_split_trains():
    scored_case = with_draws(linear_time_case("attn_prefill", [1, 2, 3], repeats=1), [0.1, 0.2, 0.9])
    random_80 = comparison.splits_of_case(scored_case)[0]["random_80"]
    assert random_80.trained.tolist() == [True, True, False]

    def trained_time(donor):
        return comparison.pooled_training_rows([scored_case, donor], random_80, comparison.WORK_COUNTS)[1].tolist()

    donor = linear_time_case("attn_prefill_mixed", [7, 8], repeats=1)
    without_trained_rows, without_blind_rows = with_draws(donor, [0.9, 0.95]), with_draws(donor, [0.1, 0.15])
    # Neither donor has a split of its own.
    assert comparison.splits_of_case(without_trained_rows)[0] == {}
    assert comparison.splits_of_case(without_blind_rows)[0] == {}
    own_trained_rows = [5.01, 5.02]
    assert trained_time(without_trained_rows) == own_trained_rows
    assert trained_time(without_blind_rows) == own_trained_rows + [5.07, 5.08]
    # A donor that holds the scored case's blind measurement does not train on it.
    same_measurement = with_draws(linear_time_case("attn_prefill_mixed", [3], repeats=1), [0.9])
    assert same_measurement.measured.tolist() == scored_case.measured[~random_80.trained].tolist() == [5.03]
    assert trained_time(same_measurement) == own_trained_rows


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
DECODE_CALLS = {"decode": np.array([1.0, 1.0, 0.0])}
ONE_COUNT_CALLS = {"prefill": np.array([1.0])}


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


def test_a_measured_time_that_follows_no_work_count_is_fitted_by_the_fixed_time_alone():
    fit = comparison.PerUnitTimes(DECODE_WORK, np.array([0.02, 0.02]), DECODE_CALLS)

    assert fit.fixed_time == 0.02
    assert fit.time(np.array([[1.0, 1.0, 0.0], [64.0, 4096.0, 0.0]])).tolist() == [0.02, 0.02]


def test_one_trained_row_does_not_determine_the_time_of_a_smaller_call():
    with pytest.raises(comparison.EstimatorUndefined, match="time of the smallest decode call"):
        comparison.PerUnitTimes(DECODE_WORK[:1], DECODE_TIME[:1], DECODE_CALLS)


def test_a_fixed_time_is_reported_only_when_the_trained_rows_determine_it():
    sizes = np.array([100.0, 200.0, 400.0, 800.0])
    time = FIXED_TIME + TIME_PER_TOKEN * sizes
    one_request_each = np.column_stack([np.ones(4), sizes])

    fit = comparison.PerUnitTimes(one_request_each, time, {"prefill": np.array([1.0, 1.0])})

    assert fit.fixed_time is None
    assert fit.time(np.array([[1.0, 6400.0], [2.0, 6400.0]])) == pytest.approx(
        [FIXED_TIME + TIME_PER_TOKEN * 6400, np.nan], nan_ok=True
    )


def test_a_row_the_trained_rows_do_not_determine_has_no_time_and_the_other_rows_keep_theirs():
    two_rows = comparison.PerUnitTimes(DECODE_WORK, DECODE_TIME, DECODE_CALLS)

    # No trained row has prefill query tokens, so their time per token is unknown.
    time = two_rows.time(np.array([[6.0, 6.0, 0.0], [6.0, 6.0, 128.0]]))

    assert np.isnan(time).tolist() == [False, True]
    assert time[0] == pytest.approx(two_rows.time(np.array([[6.0, 6.0, 0.0]]))[0])
    assert DECODE_TIME[0] < time[0] < DECODE_TIME[1]


def test_a_smallest_call_that_two_best_fits_time_differently_leaves_the_fit_undefined():
    size = np.array([1.0, 2.0, 4.0])
    # Requests, context tokens and prefill tokens are equal on every trained row, so a best
    # fit can give the 0.01 ms per unit to any of them: a pure decode call takes 0 to 0.01 ms.
    equal_counts = np.column_stack([size, size, size])

    with pytest.raises(comparison.EstimatorUndefined, match="do not determine the time of the smallest decode call"):
        comparison.PerUnitTimes(equal_counts, 0.01 * size, DECODE_CALLS)


def test_a_fit_that_gives_a_trained_row_no_time_at_all_is_undefined():
    # A measured decode request without context tokens. The time of the other rows grows
    # faster than their context tokens, which holds the fixed and the per-request time at zero.
    work = np.array([[1.0, 0.0, 0.0], [1.0, 10.0, 0.0], [1.0, 20.0, 0.0], [1.0, 40.0, 0.0]])
    time = np.array([1000.0, 1.0, 2.5, 6.0])

    with pytest.raises(comparison.EstimatorUndefined, match="the fitted time of 1 trained rows is zero"):
        comparison.PerUnitTimes(work, time, DECODE_CALLS)

    # Without that row the same per-unit time is a fit: a request with one context token takes time.
    assert comparison.PerUnitTimes(work[1:], time[1:], DECODE_CALLS).fixed_time == 0


def test_a_large_count_does_not_hide_a_time_two_best_fits_give_differently():
    size = np.array([1.0, 2.0, 3.0])
    # Prefill requests, query tokens, key tokens and query-key pairs. Every trained call has
    # one request, so the 1 ms is a fixed time in one best fit and a time per request in another.
    one_request_each = np.column_stack([np.ones(3), size, size, size**2])

    fit = comparison.PerUnitTimes(one_request_each, 1 + 0.00001 * size, {"prefill": np.ones(4)})

    two_requests = np.array([[2.0, 32768.0, 32768.0, 536870912.0]])  # 1.32768 ms or 2.32768 ms
    one_request = np.array([[1.0, 32768.0, 32768.0, 536870912.0]])
    assert np.isnan(fit.time(two_requests)).all()
    assert fit.time(one_request) == pytest.approx([1.32768])


def test_a_small_time_per_unit_is_not_dropped_where_two_best_fits_place_it_differently():
    # Context tokens and prefill query tokens are equal on every trained row, and each context
    # token takes 1e-10 ms: a best fit can give that time to either count.
    work = np.array([[1.0, 2.0, 2.0], [2.0, 3.0, 3.0], [2.0, 5.0, 5.0], [3.0, 4.0, 4.0]])
    time = 0.01 * work[:, 0] + 1e-10 * work[:, 1]

    fit = comparison.PerUnitTimes(work, time, {"decode beside prefill": np.ones(3)})

    # 0.01 ms without the context tokens and 0.0100008192 ms with them.
    assert np.isnan(fit.time(np.array([[1.0, 8192.0, 0.0]]))).all()
    assert fit.time(work) == pytest.approx(time, rel=1e-8)


def test_nearly_dependent_terms_that_determine_a_time_are_not_taken_as_dependent():
    size = np.array([4094.0, 4095.0, 4096.0])
    # One request each: three sizes determine a fixed time, a time per token and a time per pair,
    # although sizes this close leave the three terms nearly dependent.
    one_request_each = np.column_stack([np.ones(3), size, size, size**2])
    time = 0.01 + 1e-6 * size + 1e-9 * size**2

    fit = comparison.PerUnitTimes(one_request_each, time, {"prefill": np.ones(4)})

    # A fit without the time per token is within 3e-9 of the trained times and gives 0.01205 ms.
    assert fit.time(np.ones((1, 4))) == pytest.approx([0.010001001], rel=1e-6)


def test_a_fit_within_the_tolerance_of_the_trained_times_is_not_a_best_fit():
    # Decode requests, context tokens and prefill query tokens; a context token takes 1e-11 ms.
    work = np.array([[1.0, 2.0, 0.0], [2.0, 2.0, 0.0], [1.0, 3.0, 0.0], [3.0, 4.0, 0.0]])
    time = 0.01 * work[:, 0] + 1e-11 * work[:, 1]

    fit = comparison.PerUnitTimes(work, time, DECODE_CALLS)

    # A fit without the time of a context token is within 3e-9 of the trained times and gives 0.01 ms.
    assert fit.time(np.array([[1.0, 8192.0, 0.0]])) == pytest.approx([0.01000008192], rel=1e-9)


def test_more_trained_rows_do_not_make_a_best_fit_of_a_fit_that_is_none():
    four_calls = np.array([[1.0, 2.0, 0.0], [2.0, 2.0, 0.0], [1.0, 3.0, 0.0], [3.0, 4.0, 0.0]])
    # 1 to 128 decode requests with one to two context tokens each: 8,384 calls that all differ.
    calls_that_differ = np.array([
        (requests, context, 0.0) for requests in range(1, 129) for context in range(requests, 2 * requests + 1)
    ])

    for work in (np.tile(four_calls, (4096, 1)), calls_that_differ):
        fit = comparison.PerUnitTimes(work, 0.01 * work[:, 0] + 1e-11 * work[:, 1], DECODE_CALLS)

        # A fit without the time of a context token is within 2e-9 of every trained time and gives 0.01 ms.
        assert fit.time(np.array([[1.0, 8192.0, 0.0]])) == pytest.approx([0.01000008192], rel=1e-9)


def test_equal_counts_on_many_trained_rows_are_dependent_and_the_other_counts_are_not():
    requests, keys = np.tile(np.array([[1.0, 2.0], [2.0, 2.0], [1.0, 3.0], [3.0, 4.0]]), (8192, 1)).T
    # Prefill requests, query tokens, key tokens and pairs: the first two are equal on every
    # trained row and so are the last two, which leaves the time of each pair of counts
    # to either count of the pair.
    work = np.column_stack([requests, requests, keys, keys])

    time = TIME_PER_UNIT_WITHOUT_ROUNDING * (requests + keys / 8)

    fit = comparison.PerUnitTimes(work, time, {"prefill": np.ones(4)})

    assert fit.fixed_time == 0
    assert fit.time(np.array([[5.0, 5.0, 7.0, 7.0]])) == pytest.approx(
        [TIME_PER_UNIT_WITHOUT_ROUNDING * (5 + 7 / 8)]
    )
    assert np.isnan(fit.time(np.array([[5.0, 4.0, 7.0, 7.0], [5.0, 5.0, 7.0, 8.0]]))).all()


def test_terms_that_differ_on_one_trained_row_are_independent():
    size = np.arange(1.0, 4097.0)
    # Query and key tokens are equal on every trained row but the last, where a key token is cached.
    keys = size + (size == size[-1])
    work = np.column_stack([np.ones(len(size)), size, keys, size * keys])
    time = 0.01 + 1e-6 * size + 2e-6 * keys + 1e-9 * size * keys

    fit = comparison.PerUnitTimes(work, time, {"prefill": np.ones(4)})

    # 0.01 ms for the request, 1e-6 ms for a query token, 2e-6 ms for each of 100 key tokens.
    assert fit.time(np.array([[1.0, 1.0, 100.0, 100.0]])) == pytest.approx([0.0102011], rel=1e-6)


def decode_beside_prefill_with_a_small_time_per_request(context_tokens, fixed_time, time_per_request):
    """Six trained calls of one or two decode requests, and their time without rounding.

    The time per request is some 1e-7 of the time of a call, far below the rounding error
    of a least-squares solver in floats and far above the tolerance of a fitted time.
    """
    requests = np.array([1.0, 2.0, 1.0, 2.0, 1.0, 2.0])
    context = context_tokens + np.array([0.0, 0.0, 1.0, 2.0, 2.0, 4.0])
    time = fixed_time + 2.0**-8 / context_tokens * context + time_per_request * requests
    return requests, context, time


def test_a_time_per_unit_far_below_the_others_still_leaves_the_smallest_call_undetermined():
    requests, context, time = decode_beside_prefill_with_a_small_time_per_request(32768.0, 2.0**-30, 2.0**-46)
    # Every trained call has two prefill query tokens per decode request, so a best fit can
    # give the 2**-46 ms to a request or half of it to a query token. The smallest call has
    # one of each and takes 2**-47 ms less in the second fit, four times the tolerance.
    work = np.column_stack([requests, context, 2 * requests])

    with pytest.raises(comparison.EstimatorUndefined, match="do not determine the time of the smallest decode"):
        comparison.PerUnitTimes(work, time, {"decode beside prefill": np.ones(3)})


def test_a_time_per_unit_far_below_the_others_still_leaves_a_blind_row_undetermined():
    requests, context, time = decode_beside_prefill_with_a_small_time_per_request(65536.0, 2.0**-8, 2.0**-45)
    # Every trained call has one prefill query token per decode request, so a best fit can
    # give the 2**-45 ms to either count: the smallest call takes the same time in both.
    work = np.column_stack([requests, context, requests])

    fit = comparison.PerUnitTimes(work, time, {"decode beside prefill": np.ones(3)})

    # 8,191 more query tokens than requests take 2.3e-10 ms more in one best fit, four times the tolerance.
    assert np.isnan(fit.time(np.array([[1.0, 1.0, 8192.0]]))).all()
    assert fit.time(work) == pytest.approx(time, rel=1e-12)


def test_measured_times_far_more_than_the_range_of_a_float_apart_are_fitted():
    work = np.array([[0.0], [1.0]])
    # As whole numbers of one power of two the times are 1 and 2**1200, which no float holds.
    time = np.array([2.0**-600, 2.0**600])

    fit = comparison.PerUnitTimes(work, time, {})

    assert fit.fixed_time == 2.0**-600
    assert fit.time(work).tolist() == time.tolist()


def test_the_time_of_a_row_is_the_midpoint_of_its_best_fits_below_the_normal_floats():
    smallest, normal = 2.0**-1074, 2.0**-1022
    # Two proportional counts: a best fit gives either of them the time per unit, the smallest float.
    work = np.array([[2.0**52, 2.0**52], [2.0**53, 2.0**53]])

    fit = comparison.PerUnitTimes(work, np.array([normal, 2 * normal]), {})

    # The best fits give normal + smallest and normal + 5 * smallest; half of either is rounded.
    assert fit.time(np.array([[2.0**52 + 1, 2.0**52 + 5]])).tolist() == [normal + 3 * smallest]


def test_measured_times_near_the_largest_float_are_fitted():
    work = np.array([[0.0], [1.0]])
    # Twice the larger time is above the largest float.
    time = np.array([2.0**1022, 2.0**1023])

    with np.errstate(over="raise"):
        fit = comparison.PerUnitTimes(work, time, {})

        assert fit.time(work).tolist() == time.tolist()


@pytest.mark.parametrize("smallest_time", [2.0**-1024, 0.0])
def test_a_measured_time_without_a_finite_reciprocal_leaves_the_fit_undefined(smallest_time):
    work = np.array([[0.0], [1.0]])

    with pytest.raises(comparison.EstimatorUndefined, match="reciprocal of the measured time of 1 trained rows"):
        comparison.PerUnitTimes(work, np.array([smallest_time, 1.0]), {})


def test_a_time_per_unit_above_the_largest_float_leaves_the_fit_undefined():
    # The time per unit is four times the difference of the two times.
    work = np.array([[0.0], [0.25]])

    with pytest.raises(comparison.EstimatorUndefined, match="time per unit of a best fit is above the largest float"):
        comparison.PerUnitTimes(work, np.array([1.0, 2.0**1023]), {})


NEAR_THE_LARGEST_FLOAT = 1.9 * 2.0**1023


@pytest.mark.parametrize(
    "work, time, trained_rows",
    [
        # The first row holds the fixed time low; the line through the other two is above the last one.
        pytest.param(
            [[0.0], [1.0], [2.0]],
            [NEAR_THE_LARGEST_FLOAT / 8, NEAR_THE_LARGEST_FLOAT, NEAR_THE_LARGEST_FLOAT],
            1,
            id="a_fitted_time_above_the_largest_float",
        ),
    ],
)
def test_best_fits_that_as_floats_give_a_trained_row_no_single_finite_time_leave_the_fit_undefined(
    work, time, trained_rows
):
    with pytest.raises(
        comparison.EstimatorUndefined,
        match=f"best fits as floats do not give {trained_rows} trained rows one finite time",
    ):
        comparison.PerUnitTimes(np.array(work), np.array(time), {})


@pytest.mark.parametrize(
    "work, time",
    [
        # A best fit gives either count the time per unit; that of the first, 2**-1100, is zero as a float.
        pytest.param([[2.0**1000, 1.0], [2.0**1001, 2.0]], [2.0**-100, 2.0**-99], id="zero_in_one_best_fit"),
        # The one best fit has the fixed time 2**-1000 and the times per unit 2**-1100 and 3 * 2**-1000. With
        # the first at zero the second row would be fitted at half its time and the fit still follow a count.
        pytest.param(
            [[0.0, 0.0], [2.0**100, 0.0], [0.0, 1.0]],
            [2.0**-1000, 2.0**-999, 2.0**-998],
            id="zero_in_the_one_best_fit",
        ),
        # The time per unit is three quarters of the smallest float, which as a float is the smallest float: the
        # second row would be fitted a third of its 3 * 2**-1016 above the first too high.
        pytest.param([[0.0], [2.0**60]], [2.0**-1000, 2.0**-1000 + 3 * 2.0**-1016], id="rounded_up"),
    ],
)
def test_a_time_per_unit_below_the_normal_floats_that_is_no_float_leaves_the_fit_undefined(work, time):
    with pytest.raises(
        comparison.EstimatorUndefined, match="time per unit of a best fit is below the normal floats and not a float"
    ):
        comparison.PerUnitTimes(np.array(work), np.array(time), {})


@pytest.mark.parametrize(
    "trained_work, asked_work",
    [
        pytest.param([[0.0], [1.0]], [[4.0]], id="in_every_best_fit"),
        # The two counts are equal on the trained rows, so a best fit gives either of them the time per unit.
        pytest.param([[0.0, 0.0], [1.0, 1.0]], [[1.0, 4.0]], id="in_one_best_fit_only"),
    ],
)
def test_a_row_with_a_time_above_the_largest_float_has_no_defined_time(trained_work, asked_work):
    fit = comparison.PerUnitTimes(np.array(trained_work), np.array([2.0**1022, 2.0**1023]), {})

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isnan(fit.time(np.array(asked_work))).all()


def test_a_ratio_above_the_largest_float_leaves_only_the_ratio_estimator_undefined():
    # The first two rows do the same work; the fit takes the shorter time for both.
    work = np.array([[0.0], [0.0], [1.0]])
    time = np.array([2.0**-600, 2.0**500, 2.0**501])
    asked = np.array([[1.0]])

    fitted, _ = comparison.blind_predictions(comparison.PER_UNIT_TIMES, work, time, asked, small_forest(), {})
    assert fitted.tolist() == [2.0**501]
    with pytest.raises(
        comparison.EstimatorUndefined,
        match="ratio of the measured to the fitted time of 1 trained rows is above the largest float",
    ):
        comparison.blind_predictions(
            comparison.PER_UNIT_TIMES_WITH_FOREST_RATIO, work, time, asked, small_forest(), {}
        )


def results_of_fitted_times(measured, fitted, groups):
    """The results of one estimator whose blind rows, all rows of the case, have these fitted times."""
    case = linear_time_case("attn_prefill", range(1, len(measured) + 1), repeats=1)
    case = replace(case, rows=case.rows.assign(**{TARGET: measured}))
    blind = comparison.BlindRows(
        of_case=np.ones(len(measured), dtype=bool),
        shape=np.arange(len(measured)),
        groups={group: np.array(rows) for group, rows in groups.items()},
    )
    return comparison._results(
        case, "random_80", comparison.WORK_COUNTS, 1, comparison.PER_UNIT_TIMES, small_forest(), 2, blind,
        np.array(fitted), np.full(len(measured), np.nan), None,
    )


def test_the_median_error_of_two_rows_is_finite_where_their_sum_is_above_the_largest_float():
    measured, fitted = 2.0**-20, 2.0**997

    results = results_of_fitted_times([measured, measured], [fitted, fitted], {comparison.ALL_BLIND: [True, True]})

    # The error of either row; numpy.median adds the two before it halves them.
    assert {row["median_ape_percent"] for row in results} == {100 * 2.0**1017}
    assert {row["median_absolute_error_us"] for row in results} == {1000 * 2.0**997}


@pytest.mark.parametrize(
    "fitted",
    [
        pytest.param(np.inf, id="a_fitted_time_above_the_largest_float"),
        # 2**1030 times the measured time.
        pytest.param(2.0**1010, id="a_percentage_error_above_the_largest_float"),
    ],
)
def test_a_blind_row_whose_error_is_no_finite_float_leaves_only_its_own_groups_without_an_error(fitted):
    measured = 2.0**-20

    results = results_of_fitted_times(
        [measured] * 3,
        [measured, 2 * measured, fitted],
        {comparison.ALL_BLIND: [True, True, True], comparison.REPEATED_SHAPE: [True, True, False]},
    )

    for row in scored(results, blind_group=comparison.ALL_BLIND):
        assert row["undetermined_rows"] == 1
        assert [row[error] for error in comparison.ERROR_COLUMNS] == [""] * 4
    for row in scored(results, blind_group=comparison.REPEATED_SHAPE):
        assert (row["undetermined_rows"], row["median_ape_percent"], row["p90_ape_percent"]) == (0, 50.0, 90.0)


def test_a_forest_ratio_that_adds_up_above_the_largest_float_leaves_the_row_without_an_error():
    # The first two rows do the same work; the fit takes the shorter time for both, so the ratio of the
    # second is 2**1018. Each tree answers with a finite ratio and their sum is above the largest float.
    work = np.array([[0.0], [0.0], [4.0]])
    time = np.array([2.0**-512, 2.0**506, 2.0**-511])
    forest = comparison.ForestSetting(
        predictor_config=RandomForrestExecutionTimePredictorConfig(), fixed_parameters=(250, 4, 2), threads=1
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fitted, _ = comparison.blind_predictions(
            comparison.PER_UNIT_TIMES_WITH_FOREST_RATIO, work, time, np.array([[1.0]]), forest, {}
        )
    results = results_of_fitted_times([1.0], fitted, {comparison.ALL_BLIND: [True]})

    assert [row["undetermined_rows"] for row in results] == [1, 1]
    assert all(row["median_ape_percent"] == "" for row in results)


def test_a_fit_that_gives_the_smallest_call_of_a_kind_no_time_is_undefined():
    decode_beside_prefill = np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 2.0], [2.0, 3.0, 3.0], [2.0, 4.0, 5.0]])
    # A time per prefill query token, a count that a pure decode call does not have.
    time = TIME_PER_UNIT_WITHOUT_ROUNDING * decode_beside_prefill[:, 2]

    with pytest.raises(comparison.EstimatorUndefined, match="smallest decode call is zero"):
        comparison.PerUnitTimes(decode_beside_prefill, time, DECODE_CALLS)

    fit = comparison.PerUnitTimes(decode_beside_prefill, time, {"decode beside prefill": np.ones(3)})
    assert fit.fixed_time == 0
    assert fit.time(np.array([[1.0, 1.0, 1.0]])) == pytest.approx([TIME_PER_UNIT_WITHOUT_ROUNDING])


def test_the_order_of_the_trained_rows_does_not_decide_whether_the_fit_is_defined():
    decode_beside_prefill = np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 2.0], [2.0, 3.0, 3.0], [2.0, 4.0, 5.0]])
    # A solver in floats leaves rounding residue on the decode counts in some orders of these rows.
    time = TIME_PER_UNIT_WITHOUT_ROUNDING * decode_beside_prefill[:, 2]

    for order in itertools.permutations(range(len(time))):
        with pytest.raises(comparison.EstimatorUndefined, match="smallest decode call is zero"):
            comparison.PerUnitTimes(decode_beside_prefill[list(order)], time[list(order)], DECODE_CALLS)


def test_a_row_every_best_fit_times_alike_is_answered_outside_the_trained_rows():
    # Context tokens and prefill query tokens are equal on every trained row, and the time
    # is one time per decode request. A best fit could move time between the two equal counts
    # only by taking one of them below zero, so every best fit holds both at zero.
    work = np.array([[1.0, 2.0, 2.0], [2.0, 3.0, 3.0], [2.0, 5.0, 5.0], [3.0, 4.0, 4.0]])
    time = TIME_PER_UNIT_WITHOUT_ROUNDING * work[:, 0]

    for order in itertools.permutations(range(len(work))):
        fit = comparison.PerUnitTimes(work[list(order)], time[list(order)], DECODE_CALLS)

        assert fit.fixed_time == 0
        assert fit.time(np.array([[1.0, 2.0, 0.0], [4.0, 0.0, 9.0]])).tolist() == [
            TIME_PER_UNIT_WITHOUT_ROUNDING, 4 * TIME_PER_UNIT_WITHOUT_ROUNDING
        ]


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


def prefill_of_requests_at_tp(tp, requests, cached_tokens, draws, measured):
    """Mixed prefill calls: each request of a call has one new token and the cached tokens of the call."""
    case = prefill_at_tp(tp, cached_tokens, draws, measured)
    work = list(comparison.PREFILL_KERNEL_WORK)
    rows = case.rows.assign(**case.rows[work].mul(np.array(requests), axis=0))
    return replace(case, model="attn_prefill_mixed", rows=rows,
                   calls=comparison.ATTENTION_CALLS["attn_prefill_mixed"])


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
        gemm = replace(case, setting=f"TP{tp} EP{ep}", target=GROUPED_GEMM_TIME,
                       rows=rows, feature_sets={comparison.WORK_COUNTS: comparison.GROUPED_GEMM_WORK})
        assert comparison.rank_work_counts(gemm).tolist() == [expected]


def test_rank_gemm_counts_are_whole_elements_where_a_routed_row_has_a_fraction_of_one():
    domain, local = comparison.GROUPED_GEMM_WORK
    # Three routed rows per token: the sum writes a third of a hidden vector per routed row,
    # 3 * 4 + 8 + 8 / 3 elements with the activation, 68 per token.
    tokens = np.arange(1, 4097)
    rows = pd.DataFrame({domain: 3 * tokens, local: 3 * tokens, "hidden_dim": 8, "expert_hidden_dim": 4,
                         "router_topk": 3, "use_gated": True, TENSOR_PARALLEL: 1})
    gemm = replace(prefill_at_tp(1, [1], [0.1], [0.5]), setting="TP1 EP1",
                   target=GROUPED_GEMM_TIME, rows=rows,
                   feature_sets={comparison.WORK_COUNTS: comparison.GROUPED_GEMM_WORK})

    assert comparison.rank_work_counts(gemm)[:, 0].tolist() == (68 * tokens).tolist()


def test_shared_random_fit_uses_no_blind_time_even_from_a_case_without_a_scored_split():
    cases = [prefill_at_tp(tp, [0, 0, 0], [0.1, 0.2, 0.9], [time, time, 2 * time])
             for tp, time in [(4, 12), (8, 9)]]
    # Every row is the smallest call of its setting. Neither scored case defines a
    # per-unit time alone: the rows of TP4 leave the time of a rank's smallest call open,
    # and the rows of TP8 give a time to that one call only. The two ranks together determine
    # both trained times and the time of the smallest call at TP2, whose rank does twice the
    # work of a rank at TP4.
    at_tp4, at_tp8 = cases
    with pytest.raises(comparison.EstimatorUndefined, match="time of the smallest prefill call"):
        comparison.PerUnitTimes(comparison.rank_work_counts(at_tp4)[:2], at_tp4.measured[:2],
                                at_tp4.calls_of(comparison.WORK_COUNTS))
    work_at_tp8 = comparison.rank_work_counts(at_tp8)[:2]
    alone_at_tp8 = comparison.PerUnitTimes(work_at_tp8, at_tp8.measured[:2], at_tp8.calls_of(comparison.WORK_COUNTS))
    assert alone_at_tp8.time(work_at_tp8[:1]).tolist() == [9.0]
    assert np.isnan(alone_at_tp8.time(2 * work_at_tp8[:1])).all()
    no_train = prefill_at_tp(2, [0], [0.95], [10000])
    results, skipped = comparison.compare_shared_tp([*cases, no_train], small_forest(), ["random_80"])
    assert skipped == []
    assert {(r["setting"], r["estimator"], r["query_path"]) for r in results} == set(itertools.product(
        ["TP4", "TP8"], comparison.PER_UNIT_TIME_ESTIMATORS, [comparison.FIT, comparison.EXACT_THEN_FIT]))
    for row in results:
        assert (row["train_rows"], row["blind_rows"]) == (4, 1)
        assert row["blind_group"] in (comparison.ALL_BLIND, comparison.REPEATED_SHAPE)
        assert row["median_ape_percent"] == pytest.approx(50)
        assert row["exact_rows"] == int(row["query_path"] == comparison.EXACT_THEN_FIT)


def test_shared_size_fit_holds_the_scored_settings_blind_sizes_out_of_every_setting():
    cases = []
    for tp, sizes in [(1, np.arange(4)), (2, np.arange(1, 5))]:
        cases.append(prefill_at_tp(tp, sizes, [0.5] * len(sizes), 5 + (1 + sizes) * (8 // tp)))
    results, skipped = comparison.compare_shared_tp(cases, small_forest(), ["small_to_large:*", "every_other:*"])
    assert skipped == []
    for row in results:
        every_other = row["split"].startswith("every_other:")
        # TP1 keeps the sizes 1 and 3 blind (or all above 1.5); TP2 keeps 2 and 4 (or all above 2.5).
        expected = {"TP1": 4, "TP2": 5} if every_other else {"TP1": 3, "TP2": 5}
        assert row["train_rows"] == expected[row["setting"]]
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
    # Both settings have the per-rank work (8, 2), (16, 4), (32, 8) and
    # repeat the middle row blind; TP2 takes three times as long as TP1.
    cases = [decode_at_tp(1, [1, 2, 4, 2], [1, 2, 4, 2], draws, [1, 2, 4, 2]),
             decode_at_tp(2, [2, 4, 8, 4], [2, 4, 8, 4], draws, [3, 6, 12, 6])]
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


def test_a_shared_fit_far_below_one_settings_times_skips_that_settings_ratio_estimator_only():
    draws = [0.1, 0.2, 0.3, 0.9]
    work = [1, 2, 4, 2]
    # Equal per-rank work at both sizes; the shared fit follows the times of TP1.
    cases = [decode_at_tp(1, work, work, draws, 2.0**-600 * np.array(work)),
             decode_at_tp(2, 2 * np.array(work), 2 * np.array(work), draws, 2.0**500 * np.array(work))]

    results, skipped = comparison.compare_shared_tp(cases, small_forest(), ["random_80"])

    assert [(s["setting"], s["reason"]) for s in skipped] == [
        ("TP2", f"{comparison.WORK_COUNTS_SHARED_TP} {comparison.PER_UNIT_TIMES_WITH_FOREST_RATIO}: "
                "the ratio of the measured to the fitted time of 3 trained rows is above the largest float")
    ]
    assert {(row["setting"], row["estimator"]) for row in results} == {
        ("TP1", comparison.PER_UNIT_TIMES),
        ("TP1", comparison.PER_UNIT_TIMES_WITH_FOREST_RATIO),
        ("TP2", comparison.PER_UNIT_TIMES),
    }


def test_a_constant_shared_fit_gives_every_scored_setting_the_fixed_time():
    cases = [prefill_at_tp(tp, [1, 2, 3], [0.1, 0.2, 0.9], [1, 1, 1]) for tp in [1, 4]]
    results, skipped = comparison.compare_shared_tp(cases, small_forest(), ["random_80"])
    assert skipped == []
    assert {(row["setting"], row["estimator"]) for row in results} == set(
        itertools.product(["TP1", "TP4"], comparison.PER_UNIT_TIME_ESTIMATORS)
    )
    assert {row["median_ape_percent"] for row in results} == {0.0}


def test_a_blind_row_without_a_time_leaves_only_its_own_groups_without_an_error():
    single = prefill_at_tp(1, [0, 1, 2], [0.1, 0.2, 0.9], [11, 12, 13])
    mixed = prefill_of_requests_at_tp(2, [2, 4, 2, 2], [0, 0, 0, 0], [0.1, 0.2, 0.9, 0.95], [12, 15, 12.5, 12.3])
    # Every trained request has one new token, so the time of a key token and of a
    # pair can trade off. Only the blind call of two requests of two new tokens asks for both.
    mixed.rows.loc[2, list(comparison.PREFILL_KERNEL_WORK)] = [2, 4, 4, 8]

    results, skipped = comparison.compare_shared_tp([single, mixed], small_forest(), ["random_80"])

    assert skipped == []
    without_time = {
        (row["setting"], row["blind_group"], row["query_path"]): row["undetermined_rows"]
        for row in results
        if row["estimator"] == comparison.PER_UNIT_TIMES
    }
    both_paths = (comparison.FIT, comparison.EXACT_THEN_FIT)
    assert without_time == {
        **{("TP1", group, path): 0 for group in (comparison.ALL_BLIND, comparison.OUTSIDE_RANGE)
           for path in both_paths},
        **{("TP2", group, path): 1 for group in (comparison.ALL_BLIND, comparison.UNSEEN_SHAPE_INSIDE_RANGE)
           for path in both_paths},
        **{("TP2", comparison.REPEATED_SHAPE, path): 0 for path in both_paths},
    }
    for row in results:
        if row["undetermined_rows"]:
            assert [row[error] for error in comparison.ERROR_COLUMNS] == [""] * 4
        elif row["setting"] == "TP1":
            assert row["median_ape_percent"] == pytest.approx(0, abs=1e-6)
        else:
            # The repeated call takes 12.3 ms; its trained shape took 12 ms, which is also the fit.
            assert (row["blind_rows"], row["exact_rows"]) == (1, int(row["query_path"] == comparison.EXACT_THEN_FIT))
            assert row["median_ape_percent"] == pytest.approx(0.3 / 12.3 * 100)


def test_a_table_with_one_setting_trains_both_one_model_candidates_on_the_same_rows():
    single = prefill_at_tp(1, [0, 1, 2, 3], [0.1, 0.15, 0.9, 0.95], [11, 12, 13, 14])
    # Without blind rows under random_80, so not scored there; one trained row under random_20.
    mixed = prefill_of_requests_at_tp(1, [2, 2, 2], [0, 4, 5], [0.1, 0.5, 0.6], [13, 21, 23])
    cases = [single, mixed]

    per_setting, _ = comparison.compare_kernel(cases, small_forest(), ["random_*"])
    shared, _ = comparison.compare_shared_tp(cases, small_forest(), ["random_*"])

    def trained_rows(results, feature_set):
        return {(row["model"], row["split"]): row["train_rows"] for row in results if row["feature_set"] == feature_set}

    expected = {("attn_prefill", "random_80"): 5, ("attn_prefill", "random_20"): 3,
                ("attn_prefill_mixed", "random_20"): 3}
    assert trained_rows(per_setting, comparison.WORK_COUNTS_ONE_MODEL) == expected
    assert trained_rows(shared, comparison.WORK_COUNTS_SHARED_TP) == expected
    for results in (per_setting, shared):
        assert {row["estimator"] for row in results} >= set(comparison.PER_UNIT_TIME_ESTIMATORS)


def test_a_mixed_prefill_model_of_its_own_need_not_time_a_prefill_of_one_request():
    single = prefill_at_tp(1, [0], [0.1], [11])
    mixed = prefill_of_requests_at_tp(1, [2, 2, 2], [0, 1, 2], [0.1, 0.2, 0.3], [13, 15, 17])
    work = mixed.rows[list(comparison.PREFILL_KERNEL_WORK)].to_numpy(dtype=float)

    # Every trained call has two requests: the fixed time and the time of a request can trade off.
    fit = comparison.PerUnitTimes(work, mixed.measured, mixed.calls_of(comparison.WORK_COUNTS))

    assert fit.time(np.array([[2.0, 2.0, 2.0, 2.0]])) == pytest.approx([13])
    assert fit.fixed_time is None
    with pytest.raises(comparison.EstimatorUndefined, match="the smallest prefill call"):
        comparison.PerUnitTimes(work, mixed.measured, single.calls_of(comparison.WORK_COUNTS))


@pytest.mark.parametrize("compare, candidate", [
    (comparison.compare_kernel, comparison.WORK_COUNTS_ONE_MODEL),
    (comparison.compare_shared_tp, comparison.WORK_COUNTS_SHARED_TP),
])
def test_one_fit_for_both_prefill_models_must_time_the_smallest_call_of_each(compare, candidate):
    def per_unit_reasons(skipped):
        return {skip["reason"] for skip in skipped if skip["reason"].startswith(f"{candidate} per_unit_times")}

    def per_unit_models(results):
        return {row["model"] for row in results
                if row["feature_set"] == candidate and row["estimator"] in comparison.PER_UNIT_TIME_ESTIMATORS}

    setting = "TP1 " if candidate == comparison.WORK_COUNTS_SHARED_TP else ""
    single = prefill_at_tp(1, [0, 1, 2, 3], [0.1, 0.15, 0.2, 0.9], [11, 12, 13, 14])
    mixed = prefill_of_requests_at_tp(1, [2, 2, 2, 2], [0, 1, 2, 3], [0.1, 0.15, 0.2, 0.9], [13, 15, 17, 19])

    # Both models have trained rows: the fit times the smallest call of each.
    results, skipped = compare([single, mixed], small_forest(), ["random_80"])
    assert per_unit_reasons(skipped) == set()
    assert per_unit_models(results) == {"attn_prefill", "attn_prefill_mixed"}

    # A model without a trained row in the fold is still answered by the fit.
    for blind_only, kind in [(mixed, "prefill of several requests"), (single, "prefill")]:
        trained = single if blind_only is mixed else mixed
        blind_only = replace(blind_only, rows=blind_only.rows.assign(**{comparison.RANDOM_SPLIT_DRAW: 0.95}))
        results, skipped = compare([trained, blind_only], small_forest(), ["random_80"])
        assert per_unit_models(results) == set()
        assert per_unit_reasons(skipped) == {
            f"{candidate} {estimator}: the trained rows do not determine the time of the smallest {setting}{kind} call"
            for estimator in comparison.PER_UNIT_TIME_ESTIMATORS
        }
