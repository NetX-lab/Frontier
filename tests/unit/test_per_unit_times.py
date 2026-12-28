"""The per-unit fit, its ratio regressor and the two cache training entries."""

import itertools
import logging
import pickle
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from tests.unit.predictor_cache_fixtures import trained_costs

from frontier.config import RandomForrestExecutionTimePredictorConfig
from frontier.execution_time_predictor import prediction_family_trainers
from frontier.execution_time_predictor.per_unit_times import (
    EstimatorUndefined, PerUnitTimeRegressor, PerUnitTimes, PredictionUndefined,
)
from frontier.execution_time_predictor.prediction_model_registry import PredictionModelRegistry
from frontier.execution_time_predictor.shared_prediction_model_manager import ExecutionTimePredictionModelManager
from frontier.training.attention_trainer import AttentionTrainer
from frontier.types import MeasurementType

FIXED_TIME = 5.0
TIME_PER_TOKEN = 0.01
# A time per unit whose multiples by whole counts are floats without rounding: a measured
# time written with it is that multiple, and a term it leaves at zero is zero in the fit.
TIME_PER_UNIT_WITHOUT_ROUNDING = 2.0**-7


DECODE_WORK = np.array([[4.0, 4.0, 0.0], [8.0, 8.0, 0.0]])
DECODE_TIME = np.array([0.01, 0.03])
# Decode work counts: decode requests, decode context tokens, prefill query tokens.
DECODE_CALLS = {"decode": np.array([1.0, 1.0, 0.0])}
ONE_COUNT_CALLS = {"prefill": np.array([1.0])}


def test_per_unit_times_give_a_positive_time_below_the_trained_sizes():
    fit = PerUnitTimes(DECODE_WORK, DECODE_TIME, DECODE_CALLS)

    time = fit.time(np.array([[1.0, 1.0, 0.0]]))

    assert fit.fixed_time >= 0
    assert np.isfinite(time).all() and (time > 0).all()

    sizes = np.array([[100.0], [200.0], [400.0], [800.0]])
    time_with_negative_offset = 0.01 * sizes[:, 0] - 0.5
    below_trained = PerUnitTimes(sizes, time_with_negative_offset, ONE_COUNT_CALLS).time(np.array([[10.0]]))
    assert np.isfinite(below_trained).all() and (below_trained > 0).all()


def test_per_unit_times_recover_a_fixed_time_and_a_time_per_unit():
    sizes = np.array([[100.0], [200.0], [400.0], [800.0]])

    fit = PerUnitTimes(sizes, FIXED_TIME + TIME_PER_TOKEN * sizes[:, 0], ONE_COUNT_CALLS)

    assert fit.fixed_time == pytest.approx(FIXED_TIME)
    assert fit.time(np.array([[10.0], [6400.0]])) == pytest.approx(
        [FIXED_TIME + TIME_PER_TOKEN * 10, FIXED_TIME + TIME_PER_TOKEN * 6400]
    )


def test_a_measured_time_that_follows_no_work_count_is_fitted_by_the_fixed_time_alone():
    fit = PerUnitTimes(DECODE_WORK, np.array([0.02, 0.02]), DECODE_CALLS)

    assert fit.fixed_time == 0.02
    assert fit.time(np.array([[1.0, 1.0, 0.0], [64.0, 4096.0, 0.0]])).tolist() == [0.02, 0.02]


def test_one_trained_row_does_not_determine_the_time_of_a_smaller_call():
    with pytest.raises(EstimatorUndefined, match="time of the smallest decode call"):
        PerUnitTimes(DECODE_WORK[:1], DECODE_TIME[:1], DECODE_CALLS)


def test_a_fixed_time_is_reported_only_when_the_trained_rows_determine_it():
    sizes = np.array([100.0, 200.0, 400.0, 800.0])
    time = FIXED_TIME + TIME_PER_TOKEN * sizes
    one_request_each = np.column_stack([np.ones(4), sizes])

    fit = PerUnitTimes(one_request_each, time, {"prefill": np.array([1.0, 1.0])})

    assert fit.fixed_time is None
    assert fit.time(np.array([[1.0, 6400.0], [2.0, 6400.0]])) == pytest.approx(
        [FIXED_TIME + TIME_PER_TOKEN * 6400, np.nan], nan_ok=True
    )


def test_a_row_the_trained_rows_do_not_determine_has_no_time_and_the_other_rows_keep_theirs():
    two_rows = PerUnitTimes(DECODE_WORK, DECODE_TIME, DECODE_CALLS)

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

    with pytest.raises(EstimatorUndefined, match="do not determine the time of the smallest decode call"):
        PerUnitTimes(equal_counts, 0.01 * size, DECODE_CALLS)


def test_a_fit_that_gives_a_trained_row_no_time_at_all_is_undefined():
    # A measured decode request without context tokens. The time of the other rows grows
    # faster than their context tokens, which holds the fixed and the per-request time at zero.
    work = np.array([[1.0, 0.0, 0.0], [1.0, 10.0, 0.0], [1.0, 20.0, 0.0], [1.0, 40.0, 0.0]])
    time = np.array([1000.0, 1.0, 2.5, 6.0])

    with pytest.raises(EstimatorUndefined, match="the fitted time of 1 trained rows is zero"):
        PerUnitTimes(work, time, DECODE_CALLS)

    # Without that row the same per-unit time is a fit: a request with one context token takes time.
    assert PerUnitTimes(work[1:], time[1:], DECODE_CALLS).fixed_time == 0


def test_a_large_count_does_not_hide_a_time_two_best_fits_give_differently():
    size = np.array([1.0, 2.0, 3.0])
    # Prefill requests, query tokens, key tokens and query-key pairs. Every trained call has
    # one request, so the 1 ms is a fixed time in one best fit and a time per request in another.
    one_request_each = np.column_stack([np.ones(3), size, size, size**2])

    fit = PerUnitTimes(one_request_each, 1 + 0.00001 * size, {"prefill": np.ones(4)})

    two_requests = np.array([[2.0, 32768.0, 32768.0, 536870912.0]])  # 1.32768 ms or 2.32768 ms
    one_request = np.array([[1.0, 32768.0, 32768.0, 536870912.0]])
    assert np.isnan(fit.time(two_requests)).all()
    assert fit.time(one_request) == pytest.approx([1.32768])


def test_a_small_time_per_unit_is_not_dropped_where_two_best_fits_place_it_differently():
    # Context tokens and prefill query tokens are equal on every trained row, and each context
    # token takes 1e-10 ms: a best fit can give that time to either count.
    work = np.array([[1.0, 2.0, 2.0], [2.0, 3.0, 3.0], [2.0, 5.0, 5.0], [3.0, 4.0, 4.0]])
    time = 0.01 * work[:, 0] + 1e-10 * work[:, 1]

    fit = PerUnitTimes(work, time, {"decode beside prefill": np.ones(3)})

    # 0.01 ms without the context tokens and 0.0100008192 ms with them.
    assert np.isnan(fit.time(np.array([[1.0, 8192.0, 0.0]]))).all()
    assert fit.time(work) == pytest.approx(time, rel=1e-8)


def test_nearly_dependent_terms_that_determine_a_time_are_not_taken_as_dependent():
    size = np.array([4094.0, 4095.0, 4096.0])
    # One request each: three sizes determine a fixed time, a time per token and a time per pair,
    # although sizes this close leave the three terms nearly dependent.
    one_request_each = np.column_stack([np.ones(3), size, size, size**2])
    time = 0.01 + 1e-6 * size + 1e-9 * size**2

    fit = PerUnitTimes(one_request_each, time, {"prefill": np.ones(4)})

    # A fit without the time per token is within 3e-9 of the trained times and gives 0.01205 ms.
    assert fit.time(np.ones((1, 4))) == pytest.approx([0.010001001], rel=1e-6)


def test_a_fit_within_the_tolerance_of_the_trained_times_is_not_a_best_fit():
    # Decode requests, context tokens and prefill query tokens; a context token takes 1e-11 ms.
    work = np.array([[1.0, 2.0, 0.0], [2.0, 2.0, 0.0], [1.0, 3.0, 0.0], [3.0, 4.0, 0.0]])
    time = 0.01 * work[:, 0] + 1e-11 * work[:, 1]

    fit = PerUnitTimes(work, time, DECODE_CALLS)

    # A fit without the time of a context token is within 3e-9 of the trained times and gives 0.01 ms.
    assert fit.time(np.array([[1.0, 8192.0, 0.0]])) == pytest.approx([0.01000008192], rel=1e-9)


def test_more_trained_rows_do_not_make_a_best_fit_of_a_fit_that_is_none():
    four_calls = np.array([[1.0, 2.0, 0.0], [2.0, 2.0, 0.0], [1.0, 3.0, 0.0], [3.0, 4.0, 0.0]])
    # 1 to 128 decode requests with one to two context tokens each: 8,384 calls that all differ.
    calls_that_differ = np.array([
        (requests, context, 0.0) for requests in range(1, 129) for context in range(requests, 2 * requests + 1)
    ])

    for work in (np.tile(four_calls, (4096, 1)), calls_that_differ):
        fit = PerUnitTimes(work, 0.01 * work[:, 0] + 1e-11 * work[:, 1], DECODE_CALLS)

        # A fit without the time of a context token is within 2e-9 of every trained time and gives 0.01 ms.
        assert fit.time(np.array([[1.0, 8192.0, 0.0]])) == pytest.approx([0.01000008192], rel=1e-9)


def test_equal_counts_on_many_trained_rows_are_dependent_and_the_other_counts_are_not():
    requests, keys = np.tile(np.array([[1.0, 2.0], [2.0, 2.0], [1.0, 3.0], [3.0, 4.0]]), (8192, 1)).T
    # Prefill requests, query tokens, key tokens and pairs: the first two are equal on every
    # trained row and so are the last two, which leaves the time of each pair of counts
    # to either count of the pair.
    work = np.column_stack([requests, requests, keys, keys])

    time = TIME_PER_UNIT_WITHOUT_ROUNDING * (requests + keys / 8)

    fit = PerUnitTimes(work, time, {"prefill": np.ones(4)})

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

    fit = PerUnitTimes(work, time, {"prefill": np.ones(4)})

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

    with pytest.raises(EstimatorUndefined, match="do not determine the time of the smallest decode"):
        PerUnitTimes(work, time, {"decode beside prefill": np.ones(3)})


def test_a_time_per_unit_far_below_the_others_still_leaves_a_blind_row_undetermined():
    requests, context, time = decode_beside_prefill_with_a_small_time_per_request(65536.0, 2.0**-8, 2.0**-45)
    # Every trained call has one prefill query token per decode request, so a best fit can
    # give the 2**-45 ms to either count: the smallest call takes the same time in both.
    work = np.column_stack([requests, context, requests])

    fit = PerUnitTimes(work, time, {"decode beside prefill": np.ones(3)})

    # 8,191 more query tokens than requests take 2.3e-10 ms more in one best fit, four times the tolerance.
    assert np.isnan(fit.time(np.array([[1.0, 1.0, 8192.0]]))).all()
    assert fit.time(work) == pytest.approx(time, rel=1e-12)


def test_measured_times_far_more_than_the_range_of_a_float_apart_are_fitted():
    work = np.array([[0.0], [1.0]])
    # As whole numbers of one power of two the times are 1 and 2**1200, which no float holds.
    time = np.array([2.0**-600, 2.0**600])

    fit = PerUnitTimes(work, time, {})

    assert fit.fixed_time == 2.0**-600
    assert fit.time(work).tolist() == time.tolist()


def test_the_time_of_a_row_is_the_midpoint_of_its_best_fits_below_the_normal_floats():
    smallest, normal = 2.0**-1074, 2.0**-1022
    # Two proportional counts: a best fit gives either of them the time per unit, the smallest float.
    work = np.array([[2.0**52, 2.0**52], [2.0**53, 2.0**53]])

    fit = PerUnitTimes(work, np.array([normal, 2 * normal]), {})

    # The best fits give normal + smallest and normal + 5 * smallest; half of either is rounded.
    assert fit.time(np.array([[2.0**52 + 1, 2.0**52 + 5]])).tolist() == [normal + 3 * smallest]


def test_measured_times_near_the_largest_float_are_fitted():
    work = np.array([[0.0], [1.0]])
    # Twice the larger time is above the largest float.
    time = np.array([2.0**1022, 2.0**1023])

    with np.errstate(over="raise"):
        fit = PerUnitTimes(work, time, {})

        assert fit.time(work).tolist() == time.tolist()


@pytest.mark.parametrize("smallest_time", [2.0**-1024, 0.0])
def test_a_measured_time_without_a_finite_reciprocal_leaves_the_fit_undefined(smallest_time):
    work = np.array([[0.0], [1.0]])

    with pytest.raises(EstimatorUndefined, match="reciprocal of the measured time of 1 trained rows"):
        PerUnitTimes(work, np.array([smallest_time, 1.0]), {})


def test_a_time_per_unit_above_the_largest_float_leaves_the_fit_undefined():
    # The time per unit is four times the difference of the two times.
    work = np.array([[0.0], [0.25]])

    with pytest.raises(EstimatorUndefined, match="time per unit of a best fit is above the largest float"):
        PerUnitTimes(work, np.array([1.0, 2.0**1023]), {})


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
        EstimatorUndefined,
        match=f"best fits as floats do not give {trained_rows} trained rows one finite time",
    ):
        PerUnitTimes(np.array(work), np.array(time), {})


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
        EstimatorUndefined, match="time per unit of a best fit is below the normal floats and not a float"
    ):
        PerUnitTimes(np.array(work), np.array(time), {})


@pytest.mark.parametrize(
    "trained_work, asked_work",
    [
        pytest.param([[0.0], [1.0]], [[4.0]], id="in_every_best_fit"),
        # The two counts are equal on the trained rows, so a best fit gives either of them the time per unit.
        pytest.param([[0.0, 0.0], [1.0, 1.0]], [[1.0, 4.0]], id="in_one_best_fit_only"),
    ],
)
def test_a_row_with_a_time_above_the_largest_float_has_no_defined_time(trained_work, asked_work):
    fit = PerUnitTimes(np.array(trained_work), np.array([2.0**1022, 2.0**1023]), {})

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isnan(fit.time(np.array(asked_work))).all()


def test_a_fit_that_gives_the_smallest_call_of_a_kind_no_time_is_undefined():
    decode_beside_prefill = np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 2.0], [2.0, 3.0, 3.0], [2.0, 4.0, 5.0]])
    # A time per prefill query token, a count that a pure decode call does not have.
    time = TIME_PER_UNIT_WITHOUT_ROUNDING * decode_beside_prefill[:, 2]

    with pytest.raises(EstimatorUndefined, match="smallest decode call is zero"):
        PerUnitTimes(decode_beside_prefill, time, DECODE_CALLS)

    fit = PerUnitTimes(decode_beside_prefill, time, {"decode beside prefill": np.ones(3)})
    assert fit.fixed_time == 0
    assert fit.time(np.array([[1.0, 1.0, 1.0]])) == pytest.approx([TIME_PER_UNIT_WITHOUT_ROUNDING])


def test_the_order_of_the_trained_rows_does_not_decide_whether_the_fit_is_defined():
    decode_beside_prefill = np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 2.0], [2.0, 3.0, 3.0], [2.0, 4.0, 5.0]])
    # A solver in floats leaves rounding residue on the decode counts in some orders of these rows.
    time = TIME_PER_UNIT_WITHOUT_ROUNDING * decode_beside_prefill[:, 2]

    for order in itertools.permutations(range(len(time))):
        with pytest.raises(EstimatorUndefined, match="smallest decode call is zero"):
            PerUnitTimes(decode_beside_prefill[list(order)], time[list(order)], DECODE_CALLS)


def test_a_row_every_best_fit_times_alike_is_answered_outside_the_trained_rows():
    # Context tokens and prefill query tokens are equal on every trained row, and the time
    # is one time per decode request. A best fit could move time between the two equal counts
    # only by taking one of them below zero, so every best fit holds both at zero.
    work = np.array([[1.0, 2.0, 2.0], [2.0, 3.0, 3.0], [2.0, 5.0, 5.0], [3.0, 4.0, 4.0]])
    time = TIME_PER_UNIT_WITHOUT_ROUNDING * work[:, 0]

    for order in itertools.permutations(range(len(work))):
        fit = PerUnitTimes(work[list(order)], time[list(order)], DECODE_CALLS)

        assert fit.fixed_time == 0
        assert fit.time(np.array([[1.0, 2.0, 0.0], [4.0, 0.0, 9.0]])).tolist() == [
            TIME_PER_UNIT_WITHOUT_ROUNDING, 4 * TIME_PER_UNIT_WITHOUT_ROUNDING
        ]


def training_rows(work, time):
    work = np.asarray(work, dtype=float)
    names = [f"work_{i}" for i in range(work.shape[1])]
    frame = pd.DataFrame(work, columns=names)
    frame["time"] = time
    frame["profiling_precision"] = "FP16"
    frame["measurement_type"] = MeasurementType.CUDA_EVENT.value
    return frame, names


def training_entries(tmp_path, predictor_type="random_forest"):
    standalone = AttentionTrainer(
        "operator.csv", str(tmp_path / "standalone"), "llama2_7b_dense_example", "h800",
        predictor_type=predictor_type, k_fold_cv_splits=5, num_training_job_threads=1,
        num_estimators=[3, 5], max_depth=[1, 2], min_samples_split=[2],
        polynomial_degree=[1, 2], polynomial_include_bias=[False],
        polynomial_interaction_only=[False], fit_intercept=[True],
    )
    manager = ExecutionTimePredictionModelManager({}, SimpleNamespace(cache_dir=str(tmp_path / "simulator")))

    def on_demand(name, frame, columns, **kwargs):
        return manager._train_single_model(
            name, frame, columns, "time", standalone.execution_time_predictor_config,
            training_context={"input_file": standalone.dataset_path}, **kwargs,
        )

    def offline(name, frame, columns, **kwargs):
        # A trainer reads the precision and the measurement type when it loads its table.
        standalone._set_dataset_metadata(frame)
        return standalone._train_single_model(name, frame, columns, "time", **kwargs)

    return on_demand, offline, standalone


@pytest.mark.parametrize("predictor_type", ["random_forest", "linear_regression"])
def test_both_training_entries_fit_the_ratio_with_the_predictor_grid(tmp_path, predictor_type, monkeypatch):
    # Nonlinear measurements give a nonconstant ratio. A CV fold alone need not
    # determine the smallest call, so fit the physical terms on all four rows.
    frame, names = training_rows([[1], [2], [4], [8]], [2., 4., 5., 12.])
    calls = {"smallest": {names[0]: 1.0}}
    name = "moe_grouped_gemm"
    train, train_offline, _ = training_entries(tmp_path, predictor_type)
    counts = frame[names]
    expected_fit = PerUnitTimes(counts.to_numpy(), frame.time.to_numpy(), {"smallest": np.ones(1)})
    target = frame.time / expected_fit.time(counts)
    assert np.ptp(target) > 0
    if predictor_type == "random_forest":
        estimator = RandomForestRegressor(random_state=0)
        grid = {"n_estimators": [3, 5], "max_depth": [1, 2], "min_samples_split": [2]}
    else:
        estimator = make_pipeline(PolynomialFeatures(), LinearRegression())
        grid = {"polynomialfeatures__degree": [1, 2], "polynomialfeatures__include_bias": [False],
                "polynomialfeatures__interaction_only": [False], "linearregression__fit_intercept": [True]}
    expected = GridSearchCV(estimator, grid, cv=4, n_jobs=1, scoring=make_scorer(
        ExecutionTimePredictionModelManager.mean_absolute_percentage_error, greater_is_better=False,
    )).fit(counts, target).best_estimator_
    physical_fits = []
    solve = PerUnitTimes._with_independent_terms

    def record_fit(columns, measured):
        physical_fits.append(len(columns))
        return solve(columns, measured)

    monkeypatch.setattr(PerUnitTimes, "_with_independent_terms", staticmethod(record_fit))
    searches = []

    class RatioSearch(GridSearchCV):
        def fit(self, X, y, **kwargs):
            np.testing.assert_array_equal(y, target)
            searches.append((self.param_grid, self.cv, self.n_jobs, self.scoring._score_func, self.scoring._sign))
            return super().fit(X, y, **kwargs)

    monkeypatch.setattr(prediction_family_trainers, "GridSearchCV", RatioSearch)
    simulated = train(name, frame, names, smallest_calls=calls)
    offline = train_offline(name, frame, names, smallest_calls=calls)
    assert physical_fits == [len(frame), len(frame)]
    assert searches == [(grid, 4, 1, ExecutionTimePredictionModelManager.mean_absolute_percentage_error, -1)] * 2
    assert simulated._frontier_model_hash == offline._frontier_model_hash
    query = pd.DataFrame({names[0]: [0.5, 2., 16.]})
    for model in (simulated, offline, pickle.loads(pickle.dumps(offline))):
        assert isinstance(model, PerUnitTimeRegressor)
        assert model.n_features_in_ == 1
        assert model._frontier_feature_names == names
        assert model._frontier_target_col == "time"
        assert model._frontier_exact_lookup == {(1.,): 2., (2.,): 4., (4.,): 5., (8.,): 12.}
        np.testing.assert_array_equal(model.per_unit_times._best_fits, expected_fit._best_fits)
        np.testing.assert_array_equal(model.predict(query), expected_fit.time(query) * expected.predict(query))
        if predictor_type == "random_forest":
            assert model.ratio.random_state == 0

    # A prewarmed standalone cache is consumed by the simulator, including exact lookup.
    cache_name = f"{name}_{offline._frontier_model_hash}.pkl"
    (tmp_path / "simulator" / cache_name).write_bytes((tmp_path / "standalone" / cache_name).read_bytes())
    reloaded = train(name, frame, names, smallest_calls=calls)
    assert len(searches) == 2
    assert reloaded._frontier_exact_lookup == offline._frontier_exact_lookup
    np.testing.assert_array_equal(reloaded.predict(query), offline.predict(query))


def test_legacy_cache_keys_and_shared_per_unit_fit_identity(tmp_path):
    train, _, standalone = training_entries(tmp_path)
    # Removing the batching fractions rekeys both legacy hashes for this training frame.
    frame = pd.DataFrame({'work': [1., 2., 4., 8.], 'time': [2., 4., 5., 12.],
                          'profiling_precision': 'FP16', 'measurement_type': 'cuda_event'})
    name = "moe_grouped_gemm"
    config = RandomForrestExecutionTimePredictorConfig()
    standalone.execution_time_predictor_config = config
    standalone._set_dataset_metadata(frame)
    args = (name, frame, config, "FP16", MeasurementType.CUDA_EVENT)
    assert PredictionModelRegistry._get_model_hash(*args) == "727af38d"
    assert standalone._get_model_hash(name, frame) == "040e67d0"
    fit = (["work"], "time", {"one": {"work": 1.}}, 0)
    selected = PredictionModelRegistry._get_model_hash(*args, per_unit_time_fit=fit)
    assert selected == standalone._get_model_hash(name, frame, per_unit_time_fit=fit)
    assert len(selected) != len("727af38d")
    assert selected not in {"727af38d", "040e67d0"}
    # The old table digest rounds these times to the same decimal; ratio targets need their float bits.
    changed = frame.copy()
    changed.loc[0, "time"] = np.nextafter(2., 3.)
    assert changed.to_json() == frame.to_json()
    assert standalone._get_model_hash(name, changed, per_unit_time_fit=fit) != selected
    assert PredictionModelRegistry._get_model_hash(*args, per_unit_time_fit=(fit[0], fit[1], {"one": {}}, 0)) != selected
    # A legacy model of the same name remains the seeded simulator forest or the unseeded standalone forest.
    config.num_training_job_threads = 1
    config.num_estimators = [3]
    config.max_depth = [1]
    config.min_samples_split = [2]
    legacy = train(name, frame, ["work"])
    assert isinstance(legacy, RandomForestRegressor) and legacy.random_state == 0
    assert standalone._create_estimator_and_params()[0].random_state is None
    model = train(name, frame, ["work"], smallest_calls=fit[2])
    assert isinstance(model, PerUnitTimeRegressor)
    assert model._frontier_model_hash != legacy._frontier_model_hash


def test_trailing_columns_are_read_by_the_ratio_alone(tmp_path):
    # At equal work the second column changes the time: the per-unit times cannot hold it, the ratio can.
    frame, names = training_rows([[1, 0], [1, 1], [2, 0], [2, 1], [4, 0], [4, 1]], [2., 3., 4., 6., 8., 12.])
    calls = {"smallest": {names[0]: 1.}}
    train, train_offline, standalone = training_entries(tmp_path)
    work = frame[names[:1]].to_numpy()
    expected_fit = PerUnitTimes(work, frame.time.to_numpy(), {"smallest": np.ones(1)})
    query = pd.DataFrame([[3., 0.], [3., 1.], [16., 7.]], columns=names)
    models = [entry("op", frame, names, smallest_calls=calls, ratio_only_columns=1) for entry in (train, train_offline)]
    assert models[0]._frontier_model_hash == models[1]._frontier_model_hash
    for model in models:
        assert model.n_features_in_ == 2
        assert model._frontier_feature_names == names
        assert model.per_unit_times.work_count_columns == 1
        np.testing.assert_array_equal(model.per_unit_times._best_fits, expected_fit._best_fits)
        np.testing.assert_array_equal(
            model.predict(query), expected_fit.time(query[names[:1]].to_numpy()) * model.ratio.predict(query),
        )
    fit_identity = (names, "time", calls)
    assert standalone._get_model_hash("op", frame, per_unit_time_fit=(*fit_identity, 1)) != (
        standalone._get_model_hash("op", frame, per_unit_time_fit=(*fit_identity, 0))
    )


def test_one_row_uses_the_default_seeded_estimator_without_the_grid(tmp_path, monkeypatch):
    train, train_offline, _ = training_entries(tmp_path)
    frame, names = training_rows([[0]], [3.])
    calls = {"no work": {}}
    monkeypatch.setattr(prediction_family_trainers, "GridSearchCV", lambda *a, **kw: pytest.fail("single-row CV"))
    for model in (train("op", frame, names, smallest_calls=calls),
                  train_offline("op", frame, names, smallest_calls=calls)):
        assert model.ratio.get_params() == RandomForestRegressor(random_state=0).get_params()
        assert model.predict(frame[names]).tolist() == [3.]
        with pytest.raises(PredictionUndefined, match="op.*do not determine"):
            model.predict(pd.DataFrame({names[0]: [1.]}))


def test_exact_lookup_precedes_the_fitted_ratio_and_a_cache_miss_extrapolates(tmp_path):
    train, _, _ = training_entries(tmp_path)
    frame, names = training_rows([[1, 0], [1, 0], [2, 0], [4, 0]], [2., 6., 3., 6.])
    model = train("op", frame, names, smallest_calls={"smallest": {names[0]: 1.}})
    predictor = SimpleNamespace(
        _active_measurement_type=MeasurementType.CUDA_EVENT, _measurement_family_name=lambda _: "eager",
        _record_kernel_count=lambda *args: None,
    )
    costs = trained_costs(predictor, {"op": {"_on_demand_prediction": True, "_model": model, "_feature_names": names,
                             "_exact_lookup": model._frontier_exact_lookup}})
    def query(x, y):
        return costs._time_for_features("op", dict(zip(names, (x, y))))

    assert model.predict(frame.loc[:0, names])[0] != 4.
    assert query(1, 0) == 4.
    assert query(16, 0) == model.predict(pd.DataFrame([[16., 0.]], columns=names))[0] > 6.
    with pytest.raises(PredictionUndefined, match="op.*do not determine"):
        query(1, 1)


@pytest.mark.parametrize("work,time,calls,reason", [
    *[([[1], [2]], [1., bad], {}, "not finite and above zero") for bad in [np.nan, np.inf, -1., 0.]],
    ([[0], [1]], [2.**-1024, 1.], {}, "reciprocal"),
    ([[0], [.25]], [1., 2.**1023], {}, "time per unit of a best fit is above the largest float"),
    ([[0], [2.**60]], [2.**-1000, 2.**-1000 + 3 * 2.**-1016], {}, "below the normal floats"),
    ([[0], [1], [2]], [NEAR_THE_LARGEST_FLOAT / 8, NEAR_THE_LARGEST_FLOAT, NEAR_THE_LARGEST_FLOAT], {},
     "do not give 1 trained rows one finite time"),
    ([[0], [10], [20], [40]], [1000., 1., 2.5, 6.], {}, "fitted time of 1 trained rows is zero"),
    ([[1, 1], [2, 2]], [1., 2.], {"decode": {"work_0": 1.}}, "do not determine the time of the smallest decode"),
    ([[1], [2]], [1., 2.], {"empty": {}}, "smallest empty call is zero"),
    ([[0], [0], [1]], [2.**-600, 2.**500, 2.**501], {}, "ratio .* above the largest float"),
])
def test_both_entries_refuse_undefined_training_with_the_model_and_table(tmp_path, work, time, calls, reason):
    frame, names = training_rows(work, time)
    for train in training_entries(tmp_path)[:2]:
        with pytest.raises(EstimatorUndefined, match=rf"attn_prefill \(operator\.csv\): .*{reason}"):
            train("attn_prefill", frame, names, smallest_calls=calls)
    assert list(tmp_path.rglob("*.pkl")) == []


def test_each_best_fit_logs_its_terms_and_conditioning(tmp_path, caplog, monkeypatch):
    frame, names = training_rows([[0, 0], [1, 1], [2, 2]], [1., 2., 3.])
    train, _, _ = training_entries(tmp_path)
    fit_logger = logging.getLogger("frontier.execution_time_predictor.per_unit_times")
    monkeypatch.setattr(fit_logger, "handlers", [caplog.handler])
    monkeypatch.setattr(fit_logger, "propagate", False)
    with caplog.at_level(logging.INFO):
        train("decode", frame, names, smallest_calls={"decode": {name: 1. for name in names}})
    messages = [line for line in caplog.messages if line.startswith("decode: fixed_time=")]
    assert len(messages) == 2
    assert any("{'work_0': 0.0, 'work_1': 1.0}" in line for line in messages)
    assert any("{'work_0': 1.0, 'work_1': 0.0}" in line for line in messages)
    expected = np.linalg.cond([[1., 0.], [.5, .25], [1./3, 1./3]])
    for line in messages:
        assert "fixed_time=1.0" in line
        assert float(line.split("conditioning=")[1]) == pytest.approx(expected)


def test_single_row_forest_ratio_matches_batch_prediction():
    rng = np.random.default_rng(11)
    names = ["work_0", "work_1", "extra_0"]
    work_0 = rng.integers(1, 32, size=40).astype(float)
    work_1 = rng.integers(0, 64, size=40).astype(float)
    extra_0 = rng.uniform(0.0, 1.0, size=40)
    train_df = pd.DataFrame({"work_0": work_0, "work_1": work_1, "extra_0": extra_0})
    measured = (0.5 + 0.05 * work_0 + 0.02 * work_1) * (0.85 + 0.3 * extra_0)
    calls = {"smallest": np.array([1.0, 0.0])}
    model = PerUnitTimeRegressor.from_work_counts(
        train_df,
        measured,
        calls,
        lambda x, y: RandomForestRegressor(n_estimators=50, random_state=0).fit(x, y),
        "op",
        ratio_only_columns=1,
    )
    queries = pd.DataFrame([[9.5, 13.25, 0.5], [128.0, 256.0, 0.75]], columns=names)
    expected = model.predict(queries)
    for index, value in enumerate(expected):
        assert model.predict(queries.iloc[[index]])[0] == value
