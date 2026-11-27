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
MOE_TABLE = "h200/Qwen3-30B-A3B-tiny/moe_kernel_only.csv"
MOE_TABLE_WITHOUT_PADDED_COUNT = "h800/Qwen3-30B-A3B-tiny/moe_kernel_only.csv"

TARGET = "time_stats.moe_grouped_gemm.median"
GROUPED_GEMM_TIME = "time_stats.moe_grouped_gemm.median"
COUNT = comparison.GROUPED_GEMM_WORK[0]
SIZE = "num_tokens"
FIXED_TIME = 5.0
TIME_PER_TOKEN = 0.01


def small_forest():
    return comparison.ForestSetting(
        predictor_config=RandomForrestExecutionTimePredictorConfig(),
        fixed_parameters=(20, 8, 2),
        threads=1,
    )


def linear_time_case(model, sizes, repeats=4):
    """A synthetic operator with a fixed time and a time per token."""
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
        calls={"lane": {COUNT: 1.0}},
    )


def scored(results, query_path=comparison.FIT, blind_group=comparison.ALL_BLIND):
    return [
        row for row in results
        if row["query_path"] == query_path and row["blind_group"] == blind_group
    ]


def test_splits_by_size_train_the_stated_sizes():
    case = linear_time_case("moe_grouped_gemm", [100, 200, 300, 400, 500, 600])

    splits, skipped = comparison.splits_of_case(case)

    assert skipped == []
    assert list(splits) == [
        "random_80", "random_20",
        "every_other:num_tokens",
        "small_to_large:num_tokens",
    ]
    size = case.rows[SIZE]
    every_other = splits["every_other:num_tokens"]
    small_to_large = splits["small_to_large:num_tokens"]
    assert sorted(size[every_other.trained].unique()) == [100, 300, 500]
    assert sorted(size[small_to_large.trained].unique()) == [100, 200, 300]
    assert every_other.size_column == small_to_large.size_column == SIZE
    assert splits["random_80"].size_column is None
    assert splits["random_80"].trained.sum() > splits["random_20"].trained.sum() > 0


def test_splits_do_not_read_the_measured_time():
    case = linear_time_case("moe_grouped_gemm", [100, 200, 300, 400, 500, 600])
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
    case = linear_time_case("moe_grouped_gemm", [100, 200, 300, 400, 500, 600])
    rows = case.rows.copy()
    rows.loc[[1, 7], TARGET] = time

    with pytest.raises(
        ValueError,
        match="synthetic TP1 moe_grouped_gemm: 2 rows have a measured time that is not finite and above zero",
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
    case = linear_time_case("moe_grouped_gemm", [100, 200, 300, 400, 500, 600])
    rows = case.rows.copy()
    rows.loc[1, TARGET] = np.nan

    without_one_time = replace(case, rows=rows)

    assert not without_one_time.comparable[1]
    assert without_one_time.comparable.sum() == len(rows) - 1


def test_a_size_with_too_few_values_is_reported_and_not_split():
    case = linear_time_case("moe_grouped_gemm", [100, 200, 300], repeats=20)

    splits, skipped = comparison.splits_of_case(case)

    assert list(splits) == ["random_80", "random_20"]
    assert [(skip["split"], skip["reason"]) for skip in skipped] == [
        ("every_other:num_tokens", "3 values of num_tokens; 4 needed"),
        ("small_to_large:num_tokens", "3 values of num_tokens; 4 needed"),
    ]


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
    case = linear_time_case("moe_grouped_gemm", [100, 200, 300, 400, 800, 1600, 3200, 6400])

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


def repeated_measurement_case():
    """Six sizes measured four times each; the repeats of a size differ in measured time."""
    case = linear_time_case("moe_grouped_gemm", [100, 200, 300, 400, 500, 600])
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
    cached = "local_rows"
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
        table="synthetic", setting="TP1", model="moe_grouped_gemm", rows=rows, target=TARGET,
        feature_sets={comparison.CURRENT: (SIZE, cached), comparison.WORK_COUNTS: (COUNT,)},
        size_columns=(SIZE, cached), calls={"lane": {COUNT: 1.0}},
    )
    trained = rows[SIZE].isin([100.0, 300.0]).to_numpy()

    blind = comparison.blind_rows_of_case(case, comparison.Split(trained, SIZE))

    blind_rows = rows[blind.of_case]

    def rows_of(group):
        return sorted(zip(blind_rows[SIZE][blind.groups[group]], blind_rows[cached][blind.groups[group]]))

    assert rows_of(comparison.UNSEEN_SHAPE_INSIDE_RANGE) == [(200, 5)]
    assert rows_of(comparison.OUTSIDE_RANGE) == [(200, 50), (400, 5), (400, 50)]
    assert rows_of(comparison.OUTSIDE_SPLIT_SIZE_RANGE) == [(400, 5), (400, 50)]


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
    case = linear_time_case("moe_grouped_gemm", range(1, len(measured) + 1), repeats=1)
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


def test_rank_gemm_counts_use_domain_elements_and_the_lanes_own_padded_products():
    domain, local = comparison.GROUPED_GEMM_WORK
    case = linear_time_case("moe_grouped_gemm", [1])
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
    gemm = replace(linear_time_case("moe_grouped_gemm", [1]), setting="TP1 EP1",
                   target=GROUPED_GEMM_TIME, rows=rows,
                   feature_sets={comparison.WORK_COUNTS: comparison.GROUPED_GEMM_WORK})

    assert comparison.rank_work_counts(gemm)[:, 0].tolist() == (68 * tokens).tolist()


def gemm_at_ep(ep, sizes, draws, measured):
    domain, local = comparison.GROUPED_GEMM_WORK
    rows = pd.DataFrame({domain: sizes, local: sizes, SIZE: sizes, "hidden_dim": 8, "expert_hidden_dim": 4,
                         "router_topk": 2, "use_gated": True, TENSOR_PARALLEL: 1,
                         comparison.RANDOM_SPLIT_DRAW: draws, TARGET: measured})
    return comparison.OperatorCase(
        table="moe.csv", setting=f"TP1 EP{ep}", model="moe_grouped_gemm", rows=rows, target=TARGET,
        feature_sets={comparison.CURRENT: (SIZE,), comparison.WORK_COUNTS: (domain, local)},
        size_columns=(SIZE,), calls={"lane": {domain: 1, local: 1}},
    )


def test_shared_size_fit_excludes_the_scored_settings_blind_sizes_from_every_setting():
    cases = [gemm_at_ep(ep, sizes, [0.5] * len(sizes), 5 + sizes)
             for ep, sizes in [(1, np.arange(1, 5)), (2, np.arange(2, 6))]]
    results, skipped = comparison.compare_shared_tp(cases, small_forest(), ["small_to_large:*", "every_other:*"])
    assert results and not skipped
    for row in results:
        expected = {"TP1 EP1": 4, "TP1 EP2": 5} if row["split"].startswith("every_other:") else {"TP1 EP1": 3, "TP1 EP2": 5}
        assert row["train_rows"] == expected[row["setting"]]
        assert row["median_ape_percent"] < 1e-8


def test_equal_rank_work_at_two_parallel_settings_is_answered_from_the_scored_settings_own_rows():
    draws = [0.1, 0.2, 0.3, 0.9]
    # Both settings repeat the middle row blind; EP2 takes three times as long.
    cases = [gemm_at_ep(1, [1, 2, 4, 2], draws, [1, 2, 4, 2]),
             gemm_at_ep(2, [1, 2, 4, 2], draws, [3, 6, 12, 6])]
    assert comparison.rank_work_counts(cases[0]).tolist() == comparison.rank_work_counts(cases[1]).tolist()

    results, skipped = comparison.compare_shared_tp(cases, small_forest(), ["random_80"])

    assert skipped == []
    # The shared per-unit times take t and 3t at equal work as 1.2t: the best relative fit.
    shared_fit_error = {"TP1 EP1": 20, "TP1 EP2": 60}
    for row in results:
        shared_fit_only = (row["estimator"], row["query_path"]) == (comparison.PER_UNIT_TIMES, comparison.FIT)
        expected = shared_fit_error[row["setting"]] if shared_fit_only else 0
        assert row["median_ape_percent"] == pytest.approx(expected, abs=1e-6)
        assert row["train_rows"] == 6


def test_a_shared_fit_far_below_one_settings_times_skips_that_settings_ratio_estimator_only():
    draws = [0.1, 0.2, 0.3, 0.9]
    work = [1, 2, 4, 2]
    # Equal per-rank work at both sizes; the shared fit follows the times of EP1.
    cases = [gemm_at_ep(1, work, draws, 2.0**-600 * np.array(work)),
             gemm_at_ep(2, work, draws, 2.0**500 * np.array(work))]

    results, skipped = comparison.compare_shared_tp(cases, small_forest(), ["random_80"])

    assert [(s["setting"], s["reason"]) for s in skipped] == [
        ("TP1 EP2", f"{comparison.WORK_COUNTS_SHARED_TP} {comparison.PER_UNIT_TIMES_WITH_FOREST_RATIO}: "
                "the ratio of the measured to the fitted time of 3 trained rows is above the largest float")
    ]
    assert {(row["setting"], row["estimator"]) for row in results} == {
        ("TP1 EP1", comparison.PER_UNIT_TIMES),
        ("TP1 EP1", comparison.PER_UNIT_TIMES_WITH_FOREST_RATIO),
        ("TP1 EP2", comparison.PER_UNIT_TIMES),
    }


def test_a_constant_shared_fit_gives_every_scored_setting_the_fixed_time():
    cases = [gemm_at_ep(tp, [1, 2, 3], [0.1, 0.2, 0.9], [1, 1, 1]) for tp in [1, 4]]
    results, skipped = comparison.compare_shared_tp(cases, small_forest(), ["random_80"])
    assert skipped == []
    assert {(row["setting"], row["estimator"]) for row in results} == set(
        itertools.product(["TP1 EP1", "TP1 EP4"], comparison.PER_UNIT_TIME_ESTIMATORS)
    )
    assert {row["median_ape_percent"] for row in results} == {0.0}
