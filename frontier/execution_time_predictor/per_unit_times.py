"""A fixed time plus a non-negative time per unit of each work count, fitted to measured times."""

from __future__ import annotations

import itertools
import sys
from fractions import Fraction
from typing import Callable, Mapping, Optional, Sequence

import numpy as np
from sklearn.base import BaseEstimator

from frontier.execution_time_predictor.random_forest_prediction import predict_regressor
from frontier.logger import init_logger

logger = init_logger(__name__)

# Relative size below which a difference between floats counts as none.
RELATIVE_TOLERANCE = float(np.sqrt(np.finfo(float).eps))

# Per kind of call a model answers, the work counts of its smallest call by name.
SmallestCalls = Mapping[str, Mapping[str, float]]


def work_counts_of_calls(smallest_calls: SmallestCalls, columns: Sequence[str]) -> dict[str, np.ndarray]:
    """Each smallest call as a row of the work-count columns; a count it does not name is zero."""
    return {
        kind: np.array([call.get(column, 0.0) for column in columns], dtype=float)
        for kind, call in smallest_calls.items()
    }


def midpoint(lowest: np.ndarray, highest: np.ndarray) -> np.ndarray:
    """The mean of each pair of floats.

    The two are halved before they are added only where their sum is above the
    largest float: half of a float below the normal floats is rounded.
    """
    with np.errstate(over="ignore"):
        total = lowest + highest
        return np.where(np.isfinite(total), total / 2, lowest / 2 + highest / 2)


class EstimatorUndefined(ValueError):
    """The estimator has no value on these training rows."""


class PerUnitTimes:
    """A fixed time plus a time per unit of each work count, fitted on relative error.

    The fixed time and the per-unit times, the terms, are fitted together and
    none is negative, so no fitted time is. The error of a trained row is its
    fitted time less its measured time, times the reciprocal of the measured
    time, and a best fit has the least sum of squared errors. Several fits can
    be best: they give the trained rows the same times and differ on other
    rows. Every best fit is a mixture of the best fits whose terms above zero
    are independent on the trained rows, so the time it gives a row lies
    between the lowest and the highest time those give it.

    The time of a row is defined when every best fit gives it the same time: the
    lowest and the highest differ by no more than the tolerance of their mean,
    which is then the time. A row with a work count that no trained row has
    above zero has none: a best fit can give that count any time per unit. A
    row to which a best fit gives a time above the largest float has none
    either.

    The best fits are worked out without rounding, in whole numbers and
    fractions, from the trained rows as their floats give them; only the
    reciprocal of a measured time is rounded, once. A term is zero in a best
    fit exactly where the trained rows hold it at zero, in whatever order they
    come and however many times all of them are repeated; repeating some rows
    more than others is another fit. Where there is a single best fit, the time
    of a row far outside the trained work counts is only as accurate as the
    trained rows determine the terms.

    The fit is undefined when the reciprocal of a trained row's measured time
    is not a finite float, when a time per unit of a best fit is above the
    largest float or is below the normal floats and not a float itself, when
    the best fits as floats do not give a trained row one finite time, when a
    trained row has a fitted time of zero, or when the smallest call of a kind
    the model answers has no defined time or a time of zero. A best fit that
    holds every time per unit at zero is a fit: the measured time of the
    trained rows rises with no work count, and every call gets the fixed time.
    ``calls`` gives, per kind of call, the work counts of its smallest call.
    """

    def __init__(self, work_counts: np.ndarray, measured_time: np.ndarray, calls: Mapping[str, np.ndarray]):
        columns = self._columns(work_counts)
        self._never_trained = ~columns.any(axis=0)
        self._best_fits = self._with_independent_terms(columns, measured_time)
        fitted_time = self.time(work_counts)
        # The best fits give a trained row the same time. As floats they give it none where the time is above
        # the largest float.
        if np.isnan(fitted_time).any():
            raise EstimatorUndefined(
                f"the best fits as floats do not give {int(np.isnan(fitted_time).sum())} trained rows "
                "one finite time"
            )
        if (fitted_time == 0).any():
            raise EstimatorUndefined(f"the fitted time of {int((fitted_time == 0).sum())} trained rows is zero")
        for kind, smallest_call in calls.items():
            time = self.time(smallest_call[None, :])[0]
            if np.isnan(time):
                raise EstimatorUndefined(f"the trained rows do not determine the time of the smallest {kind} call")
            if time == 0:
                raise EstimatorUndefined(f"the fitted time of the smallest {kind} call is zero")

    @staticmethod
    def _columns(work_counts: np.ndarray) -> np.ndarray:
        return np.column_stack([np.ones(len(work_counts)), work_counts])

    @staticmethod
    def _whole_numbers(values: np.ndarray) -> tuple[np.ndarray, int]:
        """The values times one power of two that makes each a whole number, and the exponent of that power.

        Every float is a whole number over a power of two, so nothing is rounded.
        """
        ratios = [value.as_integer_ratio() for value in values.ravel().tolist()]
        largest_denominator = max(denominator for _, denominator in ratios)
        whole = [numerator * (largest_denominator // denominator) for numerator, denominator in ratios]
        return np.array(whole, dtype=object).reshape(values.shape), largest_denominator.bit_length() - 1

    @staticmethod
    def _solution(equations: Sequence[Sequence[int]], constants: Sequence[int]) -> Optional[list[Fraction]]:
        """The solution of as many equations as unknowns, in fractions; None when they do not have exactly one."""
        unknowns = len(constants)
        rows = [[Fraction(value) for value in (*equation, constant)] for equation, constant in zip(equations, constants)]
        for at in range(unknowns):
            with_unknown = next((row for row in range(at, unknowns) if rows[row][at]), None)
            if with_unknown is None:
                return None
            rows[at], rows[with_unknown] = rows[with_unknown], rows[at]
            for row in range(unknowns):
                if row != at and rows[row][at]:
                    share = rows[row][at] / rows[at][at]
                    rows[row] = [value - share * taken for value, taken in zip(rows[row], rows[at])]
        return [rows[at][unknowns] / rows[at][at] for at in range(unknowns)]

    @staticmethod
    def _with_independent_terms(columns: np.ndarray, measured_time: np.ndarray) -> np.ndarray:
        """The best fits whose terms above zero are independent on the trained rows, one per row.

        Such a fit is the one solution of the least-squares equations of its
        terms above zero. It is a best fit when none of these terms is below
        zero and no term it holds at zero would lower the sum of squared errors
        by rising. Every set of terms is tried, and the sums and the solutions
        are taken in whole numbers and fractions.
        """
        with np.errstate(divide="ignore", over="ignore"):
            reciprocal = 1.0 / measured_time
        if not np.isfinite(reciprocal).all():
            raise EstimatorUndefined(
                f"the reciprocal of the measured time of {int((~np.isfinite(reciprocal)).sum())} trained rows "
                "is not a finite float"
            )
        counts, count_exponent = PerUnitTimes._whole_numbers(columns)
        weights, _ = PerUnitTimes._whole_numbers(reciprocal)
        times, time_exponent = PerUnitTimes._whole_numbers(measured_time)
        weighted = counts * weights[:, None]
        products = weighted.T @ weighted
        targets = weighted.T @ (weights * times)
        terms = columns.shape[1]
        trained = [term for term in range(terms) if products[term][term]]
        best_fits = set()
        for above_zero in itertools.chain.from_iterable(
            itertools.combinations(trained, size) for size in range(1, len(trained) + 1)
        ):
            solution = PerUnitTimes._solution(
                [[products[term][other] for other in above_zero] for term in above_zero],
                [targets[term] for term in above_zero],
            )
            if solution is None or min(solution) < 0:
                continue
            if all(
                sum(products[term][other] * value for other, value in zip(above_zero, solution)) >= targets[term]
                for term in trained
            ):
                best_fit = [Fraction(0)] * terms
                for term, value in zip(above_zero, solution):
                    best_fit[term] = value
                best_fits.add(tuple(best_fit))
        # Counts and times were taken in whole numbers of different powers of two.
        unit = Fraction(2) ** (count_exponent - time_exponent)
        terms_of_best_fits = [[term * unit for term in best_fit] for best_fit in sorted(best_fits)]
        try:
            as_floats = np.array([[float(term) for term in best_fit] for best_fit in terms_of_best_fits])
        except OverflowError:
            raise EstimatorUndefined("a time per unit of a best fit is above the largest float") from None
        # A float holds a term among the normal floats to one part in 2**53. Below them it holds a term that
        # is no float as zero or as up to twice the term.
        if any(
            term < sys.float_info.min and Fraction(as_float) != term
            for best_fit, floats in zip(terms_of_best_fits, as_floats.tolist())
            for term, as_float in zip(best_fit, floats)
        ):
            raise EstimatorUndefined("a time per unit of a best fit is below the normal floats and not a float")
        return as_floats

    @property
    def work_count_columns(self) -> int:
        return self._best_fits.shape[1] - 1

    @property
    def fixed_time(self) -> Optional[float]:
        """The time of a call without work, when every best fit gives the same one."""
        time = self.time(np.zeros((1, self.work_count_columns)))[0]
        return None if np.isnan(time) else float(time)

    def time(self, work_counts: np.ndarray) -> np.ndarray:
        """The time of each row; NaN where the best fits do not give one time."""
        columns = self._columns(work_counts)
        # A time above the largest float is infinite here.
        with np.errstate(over="ignore", invalid="ignore"):
            times = columns @ self._best_fits.T
            lowest, highest = times.min(axis=1), times.max(axis=1)
            mean = midpoint(lowest, highest)
            determined = (
                np.isfinite(highest)
                & (highest - lowest <= RELATIVE_TOLERANCE * mean)
                & ~(columns[:, self._never_trained] > 0).any(axis=1)
            )
        return np.where(determined, mean, np.nan)

    def log_best_fits(
        self, model_name: str, work_counts: np.ndarray, measured_time: np.ndarray, names: Sequence[str]
    ) -> None:
        """Log the fixed time, the per-unit times and the conditioning of each best fit on its trained rows.

        The conditioning is that of the terms above zero as the fit weighs them:
        each in units of its largest trained value, times the reciprocal of the
        measured time. A count no trained row has above zero has no per-unit time.
        """
        columns = self._columns(np.asarray(work_counts, dtype=float))
        for best_fit in self._best_fits:
            above_zero = columns[:, best_fit > 0]
            weighted = above_zero / above_zero.max(axis=0) / measured_time[:, None]
            per_unit_times = {
                name: None if never_trained else float(per_unit)
                for name, per_unit, never_trained in zip(names, best_fit[1:], self._never_trained[1:])
            }
            logger.info(
                "%s: fixed_time=%s per_unit_times=%s conditioning=%s",
                model_name, best_fit[0], per_unit_times, np.linalg.cond(weighted),
            )


class PredictionUndefined(ValueError):
    """The best fits do not give the queried work counts one finite time."""


class PerUnitTimeRegressor(BaseEstimator):
    """The time the per-unit times give a call, times a regressor's ratio of the measured to that time.

    The features of a call are its work counts, then any columns that only the
    regressor reads: what the time of a call depends on at equal work counts.
    ``fit_ratio`` trains the regressor: it takes the features and the ratio of
    the trained rows and returns a fitted regressor of the same columns.
    """

    def __init__(self, per_unit_times: PerUnitTimes, ratio: BaseEstimator, model_name: str):
        self.per_unit_times = per_unit_times
        self.ratio = ratio
        self.model_name = model_name

    @property
    def n_features_in_(self) -> int:
        return self.ratio.n_features_in_

    @staticmethod
    def _fitted_time(per_unit_times: PerUnitTimes, features) -> np.ndarray:
        work_counts = np.asarray(features, dtype=float)[:, : per_unit_times.work_count_columns]
        return per_unit_times.time(work_counts)

    @classmethod
    def from_work_counts(
        cls, features, measured_time, calls: Mapping[str, np.ndarray], fit_ratio: Callable, model_name: str,
        ratio_only_columns: int = 0,
    ) -> PerUnitTimeRegressor:
        """Fit the per-unit times on the trained rows, then the ratio on the same rows.

        The last ``ratio_only_columns`` features are not work counts.
        """
        measured_time = np.asarray(measured_time, dtype=float)
        refused = ~np.isfinite(measured_time) | (measured_time <= 0)
        if refused.any():
            raise EstimatorUndefined(
                f"the measured time of {int(refused.sum())} trained rows is not finite and above zero"
            )
        work_counts = np.asarray(features, dtype=float)
        work_counts = work_counts[:, : work_counts.shape[1] - ratio_only_columns]
        per_unit_times = PerUnitTimes(work_counts, measured_time, calls)
        return cls.from_per_unit_times(per_unit_times, features, measured_time, fit_ratio, model_name)

    @classmethod
    def from_per_unit_times(
        cls, per_unit_times: PerUnitTimes, features, measured_time: np.ndarray, fit_ratio: Callable,
        model_name: str,
    ) -> PerUnitTimeRegressor:
        """Fit the ratio of these rows to the time a fit of per-unit times gives them."""
        # The regressor is sensitive to the last bits of its target, so the fitted time is always ``time``.
        with np.errstate(over="ignore"):
            ratio = measured_time / cls._fitted_time(per_unit_times, features)
        if np.isinf(ratio).any():
            raise EstimatorUndefined(
                f"the ratio of the measured to the fitted time of {int(np.isinf(ratio).sum())} trained rows "
                "is above the largest float"
            )
        return cls(per_unit_times, fit_ratio(features, ratio), model_name)

    def predict(self, features, *, allow_undetermined: bool = False) -> np.ndarray:
        """The time of each row.

        A row whose time the per-unit times do not determine stops the
        prediction; with ``allow_undetermined`` its time is NaN instead.
        """
        times = self._fitted_time(self.per_unit_times, features)
        if not allow_undetermined and np.isnan(times).any():
            raise PredictionUndefined(f"{self.model_name}: the trained rows do not determine the time of the query")
        return times * predict_regressor(self.ratio, features)
