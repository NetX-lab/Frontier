"""Compare operator feature sets and estimators on blind rows of profiling tables.

The grouped GEMM comparison fits the reference forest and work-count candidates
on training rows and scores the blind rows. The dense attention comparison of
record is reproducible at commit 8a316514.
The shared-TP candidate fits one fixed time and one set of per-unit times to
the per-rank work of every setting of the table with the same split rule,
including across EP settings for the grouped GEMM. Its ratio forest and its
exact lookup stay inside the scored setting, because equal per-rank work at two
TP sizes does not take equal time. No split reads the measured time.

Every estimator is scored twice: as fitted, and as Frontier queries it, where a
row whose features equal those of trained rows gets their mean measured time
and only the other rows get the fit. A random split keeps repeated measurements
of a trained shape blind, so the blind rows are also scored in groups: shapes
that were trained, unseen shapes inside the trained sizes, rows with a size
outside them, and of these the rows that are outside in the size the split is
made by. A random split draws once per row of the table, so a measurement that
several Frontier models train on is trained or blind for all of them. A blind
row whose time the trained rows do not determine has no fitted time; a group
with such a row is written with their number and without errors.

Beside ``results.csv`` and ``skipped.csv`` the run writes ``cases.csv``, one row
per Frontier model of each table and setting, which is what an acceptance
verdict counts against. A run limited by ``--settings``, ``--models``,
``--splits`` or ``--max-case-rows`` compares a part of its tables and gets no
acceptance verdict.

Run from the repository root:

    PYTHONPATH=$PWD python tests/comparison/calibration/operator_feature_comparison.py \
        --compute-root data/profiling/vllm/v0.10.2/compute --output-dir <directory> \
        --forest fixed --fixed-forest 250 16 2
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import json
import platform
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV

from frontier.config import RandomForrestExecutionTimePredictorConfig
from frontier.execution_time_predictor.moe_dataset_training import (
    block_size_m_ranges,
    recorded_grouped_gemm_padding,
    select_moe_operator_features,
)
from frontier.execution_time_predictor.per_unit_times import (
    EstimatorUndefined, PerUnitTimeRegressor, PerUnitTimes, midpoint, work_counts_of_calls,
)
from frontier.execution_time_predictor.prediction_model_identity import _build_exact_feature_lookup
from frontier.execution_time_predictor.sklearn_execution_time_predictor import SklearnExecutionTimePredictor
from frontier.moe_load_imbalance import MOE_GROUPED_GEMM_PADDED_FEATURES, MOE_LOAD_IMBALANCE_FEATURES, block_size_m_for_tokens
from frontier.operator_work.grouped_gemm import (
    GROUPED_GEMM_WORK_FEATURES, NUM_TOKENS_POST_PADDED_COLUMN, grouped_gemm_smallest_calls,
    grouped_gemm_lane_work_of_profiling_rows,
    local_padded_rows_known,
)
from frontier.operator_work.roofline.ffn import GATED_UP_PROJECTION_HALVES

WORK = "work."
GROUPED_GEMM_WORK = tuple(WORK + name for name in GROUPED_GEMM_WORK_FEATURES)
ACTIVE_LOCAL_EXPERTS = WORK + "active_local_experts"

GROUPED_GEMM_SIZES = ("num_tokens",)
# A uniform draw per row of a profiling table. A random split trains the rows
# whose draw is below its fraction.
RANDOM_SPLIT_DRAW = "split.random_draw"

MOE_MODEL_SHAPE = ["num_experts", "router_topk", "hidden_dim", "expert_hidden_dim"]
TENSOR_PARALLEL = "num_tensor_parallel_workers"
EXPERT_PARALLEL = "expert_parallel_size"

CURRENT = "current"
LOAD_IMBALANCE = "load_imbalance"
WORK_COUNTS = "work_counts"
WORK_COUNTS_WITH_ACTIVE_EXPERTS = "work_counts_with_active_experts"
WORK_COUNTS_SHARED_TP = "work_counts_shared_tp"

FOREST = "forest"
PER_UNIT_TIMES = "per_unit_times"
PER_UNIT_TIMES_WITH_FOREST_RATIO = "per_unit_times_with_forest_ratio"
PER_UNIT_TIME_ESTIMATORS = (PER_UNIT_TIMES, PER_UNIT_TIMES_WITH_FOREST_RATIO)
WORK_COUNT_ESTIMATORS = (FOREST, *PER_UNIT_TIME_ESTIMATORS)
ESTIMATORS_BY_FEATURE_SET = {
    CURRENT: (FOREST,),
    LOAD_IMBALANCE: (FOREST,),
    WORK_COUNTS: WORK_COUNT_ESTIMATORS,
    WORK_COUNTS_WITH_ACTIVE_EXPERTS: WORK_COUNT_ESTIMATORS,
}
# How a blind row is answered: by the fitted estimator, or as Frontier answers a
# query, with the mean measured time of the trained rows that have the same
# features and with the fitted estimator when there are none.
FIT = "fit"
EXACT_THEN_FIT = "exact_then_fit"

# Blind rows by what the trained rows of the same case hold of them.
ALL_BLIND = "all"
REPEATED_SHAPE = "repeated_shape"
UNSEEN_SHAPE_INSIDE_RANGE = "unseen_shape_inside_range"
OUTSIDE_RANGE = "outside_range"
# The outside-range rows of a split by size that are outside in that size.
OUTSIDE_SPLIT_SIZE_RANGE = "outside_split_size_range"

# The three kinds of split. A random split trains each fraction of the rows; the
# small fraction stands for a sparse profiling sweep.
RANDOM_TRAIN_FRACTIONS = (0.8, 0.2)
SPLIT_SEED = 0
# A split by size needs two trained and two blind sizes.
MINIMUM_SIZES = 4

MICROSECONDS_PER_MILLISECOND = 1000
# The arguments of a run that compares every setting, Frontier model, split and case of its tables.
WHOLE_TABLE_ARGUMENTS = {"settings": [], "models": [], "splits": ["*"], "max_case_rows": None}

ERROR_COLUMNS = (
    "median_ape_percent", "p90_ape_percent", "median_absolute_error_us", "p90_absolute_error_us",
)
RESULT_COLUMNS = (
    "table", "setting", "kernel", "model", "split", "feature_set", "feature_count", "estimator",
    "forest", "query_path", "blind_group", "train_rows", "blind_rows", "blind_shapes", "exact_rows",
    "undetermined_rows", *ERROR_COLUMNS, "fixed_time",
)
SKIP_COLUMNS = ("table", "setting", "model", "split", "reason")
CASE_COLUMNS = ("table", "setting", "kernel", "model", "rows", "comparable_rows")


@dataclass(frozen=True)
class ForestSetting:
    """How forests are fitted: Frontier's grid search, or one fixed forest."""

    predictor_config: RandomForrestExecutionTimePredictorConfig
    fixed_parameters: Optional[tuple[int, int, int]]
    threads: int

    @classmethod
    def of_arguments(cls, fixed_forest: Optional[Sequence[int]], threads: int) -> "ForestSetting":
        """The setting that --fixed-forest, absent for the grid search, and --forest-threads select."""
        return cls(
            predictor_config=RandomForrestExecutionTimePredictorConfig(),
            fixed_parameters=None if fixed_forest is None else tuple(fixed_forest),
            threads=threads,
        )

    @property
    def most_trees(self) -> int:
        """The most trees a forest of this setting has."""
        if self.fixed_parameters is not None:
            return self.fixed_parameters[0]
        # The grid search, or scikit-learn's own forest for a single trained row.
        return max(*self.predictor_config.num_estimators, RandomForestRegressor().n_estimators)

    @property
    def label(self) -> str:
        if self.fixed_parameters is None:
            return "frontier_grid"
        return "fixed_" + "_".join(str(value) for value in self.fixed_parameters)

    def fit(self, features: np.ndarray, target: np.ndarray) -> RandomForestRegressor:
        if self.fixed_parameters is not None:
            n_estimators, max_depth, min_samples_split = self.fixed_parameters
            return RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                random_state=0,
                n_jobs=self.threads,
            ).fit(features, target)
        # Mirrors SklearnExecutionTimePredictor._train_model with the grid of
        # RandomForrestExecutionTimePredictor.
        if len(target) == 1:
            return RandomForestRegressor(random_state=0).fit(features, target)
        config = self.predictor_config
        search = GridSearchCV(
            estimator=RandomForestRegressor(random_state=0),
            param_grid={
                "n_estimators": config.num_estimators,
                "max_depth": config.max_depth,
                "min_samples_split": config.min_samples_split,
            },
            scoring=make_scorer(
                SklearnExecutionTimePredictor.mean_absolute_percentage_error,
                greater_is_better=False,
            ),
            cv=2 if len(target) < config.k_fold_cv_splits else config.k_fold_cv_splits,
            n_jobs=self.threads,
        )
        return search.fit(features, target).best_estimator_


@dataclass(frozen=True)
class OperatorCase:
    """The training rows of one operator model that Frontier trains from one table.

    ``feature_sets`` maps a name to feature columns; ``current`` holds the
    columns Frontier trains on. ``calls`` maps each kind of call the model
    answers to the work counts of the smallest call of that kind.
    Cases with the same table, setting and target time the same kernel. The
    rows carry the random-split draw of the table row they were measured in.
    A row without a measured time is used by no feature set. A case is
    compared only when every other measured time is finite and above zero: no
    relative error is defined on another one.
    """

    table: str
    setting: str
    model: str
    rows: pd.DataFrame
    target: str
    feature_sets: Mapping[str, tuple[str, ...]]
    size_columns: tuple[str, ...]
    calls: Mapping[str, Mapping[str, float]]

    def check_measured_times(self) -> None:
        measured = self.measured
        refused = (measured <= 0) | np.isinf(measured)
        if refused.any():
            raise ValueError(
                f"{self.table} {self.setting} {self.model}: {int(refused.sum())} rows have a measured time "
                "that is not finite and above zero"
            )

    @property
    def kernel(self) -> str:
        return self.target.removeprefix("time_stats.").removesuffix(".median")

    @property
    def measured(self) -> np.ndarray:
        return self.rows[self.target].to_numpy(dtype=float)

    def usable(self, feature_set: str) -> np.ndarray:
        columns = [*self.feature_sets[feature_set], self.target]
        return self.rows[columns].notna().all(axis=1).to_numpy()

    @property
    def comparable(self) -> np.ndarray:
        """Rows every feature set can describe, so all are scored on the same blind rows."""
        return np.logical_and.reduce([self.usable(name) for name in self.feature_sets])

    @property
    def shape_columns(self) -> tuple[str, ...]:
        """The columns of every feature set; rows equal on all of them have one shape."""
        return tuple(dict.fromkeys(column for columns in self.feature_sets.values() for column in columns))

    def calls_of(self, feature_set: str) -> dict[str, np.ndarray]:
        """Per kind of call, the columns of a feature set on the smallest call of that kind."""
        return work_counts_of_calls(self.calls, self.feature_sets[feature_set])


def _skip(table: str, reason: object, setting: str = "", model: str = "", split: str = "") -> dict:
    return dict(table=table, setting=setting, model=model, split=split, reason=str(reason))


def random_split_draws(table: pd.DataFrame) -> np.ndarray:
    """One uniform draw per table row, the same on every run."""
    return np.random.RandomState(SPLIT_SEED).rand(len(table))


def grouped_gemm_cases(table_path: Path, table_name: str) -> tuple[list[OperatorCase], list[dict]]:
    """One grouped-GEMM case per TP and EP size of a MoE table that records the padded row count.

    Rows are selected as MoeDatasetTraining._train_moe_models selects them. The
    work counts exist only on rows whose local padded rows are recorded or
    exactly derivable; the other rows stay in the training set of the current
    features and are not scored.
    """
    model = "moe_grouped_gemm"
    table = pd.read_csv(table_path)
    if NUM_TOKENS_POST_PADDED_COLUMN not in table.columns:
        return [], [
            _skip(table_name, f"the table does not record {NUM_TOKENS_POST_PADDED_COLUMN}", model=model)
        ]
    table = table.assign(**{RANDOM_SPLIT_DRAW: random_split_draws(table)})
    cases = []
    for key, group in table.groupby([*MOE_MODEL_SHAPE, TENSOR_PARALLEL, EXPERT_PARALLEL]):
        # CURRENT is the two-feature forest against which the work counts were judged.
        rows = group.assign(num_tokens_post_padded=recorded_grouped_gemm_padding(group))
        feature_sets = {CURRENT: MOE_GROUPED_GEMM_PADDED_FEATURES}
        _, features_without_padded_count = select_moe_operator_features(
            model, rows.drop(columns=[NUM_TOKENS_POST_PADDED_COLUMN])
        )
        if features_without_padded_count == list(MOE_LOAD_IMBALANCE_FEATURES):
            feature_sets[LOAD_IMBALANCE] = tuple(features_without_padded_count)
        work = grouped_gemm_lane_work_of_profiling_rows(rows[local_padded_rows_known(rows)])
        feature_sets[WORK_COUNTS] = GROUPED_GEMM_WORK
        feature_sets[WORK_COUNTS_WITH_ACTIVE_EXPERTS] = (*GROUPED_GEMM_WORK, ACTIVE_LOCAL_EXPERTS)
        calls = grouped_gemm_smallest_calls(int(key[MOE_MODEL_SHAPE.index("router_topk")]), int(key[-1]),
                                            block_size_m_for_tokens(block_size_m_ranges(group), 1))
        cases.append(
            OperatorCase(
                table=table_name,
                setting=f"TP{key[-2]} EP{key[-1]}",
                model=model,
                rows=rows.join(work.add_prefix(WORK)).reset_index(drop=True),
                target=f"time_stats.{model}.median",
                feature_sets=feature_sets,
                size_columns=GROUPED_GEMM_SIZES,
                calls={kind: {WORK + name: float(count) for name, count in call.items()} for kind, call in calls.items()},
            )
        )
    return cases, []


@dataclass(frozen=True)
class Split:
    """The rows of a case that are trained; the other rows are blind.

    A split by a swept size names its column and tells which sizes it keeps
    blind, so rows of another case of the same kernel can be held to the same
    rule. A random split has neither.
    """

    trained: np.ndarray
    size_column: Optional[str] = None
    blind_sizes: tuple[float, ...] = ()
    # Random training fraction, or upper training size of a small-to-large split.
    bound: Optional[float] = None

    def trained_in(self, case: OperatorCase) -> np.ndarray:
        """Apply this fold to another model or setting, even if it has no scored split."""
        if self.size_column is None:
            return case.rows[RANDOM_SPLIT_DRAW].to_numpy() < self.bound
        sizes = case.rows[self.size_column].to_numpy(dtype=float)
        if self.blind_sizes:
            return ~np.isnan(sizes) & ~np.isin(sizes, self.blind_sizes)
        return sizes <= self.bound


def splits_of_case(case: OperatorCase) -> tuple[dict[str, Split], list[dict]]:
    """The splits of a case by name, and the splits the case cannot support.

    ``random_<percent>`` trains the rows whose table row drew below that share.
    ``every_other:<size>``
    trains every other value of a swept size, so the blind sizes lie between
    trained ones. ``small_to_large:<size>`` trains the lower half of the size
    values, so the blind sizes lie above every trained one.
    """
    draw = case.rows[RANDOM_SPLIT_DRAW].to_numpy()
    candidates = {
        f"random_{round(fraction * 100)}": Split(draw < fraction, bound=fraction)
        for fraction in RANDOM_TRAIN_FRACTIONS
    }
    skipped = []
    for size_column in case.size_columns:
        size = case.rows[size_column].to_numpy(dtype=float)
        values = np.unique(size[~np.isnan(size)])
        name = size_column.removeprefix("size.").removeprefix(WORK)
        if len(values) < MINIMUM_SIZES:
            reason = f"{len(values)} values of {name}; {MINIMUM_SIZES} needed"
            skipped += [
                _skip(case.table, reason, case.setting, case.model, f"{kind}:{name}")
                for kind in ("every_other", "small_to_large")
            ]
            continue
        candidates[f"every_other:{name}"] = Split(
            np.isin(size, values[0::2]),
            size_column,
            blind_sizes=tuple(values[1::2]),
        )
        candidates[f"small_to_large:{name}"] = Split(
            size <= np.median(values),
            size_column,
            bound=np.median(values),
        )

    splits = {}
    for name, split in candidates.items():
        if not all((split.trained & case.usable(feature_set)).any() for feature_set in case.feature_sets):
            skipped.append(_skip(case.table, "a feature set has no trained rows", case.setting, case.model, name))
        elif not (~split.trained & case.comparable).any():
            skipped.append(
                _skip(case.table, "no blind rows that every feature set describes",
                      case.setting, case.model, name)
            )
        else:
            splits[name] = split
    return splits, skipped


@dataclass(frozen=True)
class BlindRows:
    """The blind rows of a case under a split, grouped by what the trained rows hold of them.

    ``repeated_shape`` rows have the shape of a trained row. ``outside_range``
    rows have a swept size below or above every trained value of that size, and
    the remaining rows are ``unseen_shape_inside_range``. Under a split by size,
    ``outside_split_size_range`` holds the outside-range rows whose size of the
    split is the one outside; the others are outside in another size only.
    Trained rows are the ones every feature set describes, and the groups do
    not depend on a feature set, so every estimator is scored on the same rows
    of a group.
    """

    of_case: np.ndarray
    shape: np.ndarray
    groups: Mapping[str, np.ndarray]


def blind_rows_of_case(case: OperatorCase, split: Split) -> BlindRows:
    trained = split.trained & case.comparable
    blind = ~split.trained & case.comparable
    shape = case.rows.groupby(list(case.shape_columns), dropna=False, sort=False).ngroup().to_numpy()
    repeated = np.isin(shape[blind], shape[trained])
    outside_in = {}
    for size_column in case.size_columns:
        size = case.rows[size_column].to_numpy(dtype=float)
        known = ~np.isnan(size)
        trained_size = size[trained & known]
        inside = (size[blind] >= trained_size.min(initial=np.inf)) & (
            size[blind] <= trained_size.max(initial=-np.inf)
        )
        outside_in[size_column] = known[blind] & ~inside
    outside = np.logical_or.reduce(list(outside_in.values()))
    outside_in_split_size = outside_in.get(split.size_column, np.zeros(int(blind.sum()), dtype=bool))
    return BlindRows(
        of_case=blind,
        shape=shape[blind],
        groups={
            ALL_BLIND: np.ones(int(blind.sum()), dtype=bool),
            REPEATED_SHAPE: repeated,
            UNSEEN_SHAPE_INSIDE_RANGE: ~repeated & ~outside,
            OUTSIDE_RANGE: ~repeated & outside,
            OUTSIDE_SPLIT_SIZE_RANGE: ~repeated & outside_in_split_size,
        },
    )


def median(values: np.ndarray) -> float:
    """The median of finite floats: the middle one, or the midpoint of the two middle ones."""
    lower, upper = (len(values) - 1) // 2, len(values) // 2
    values = np.partition(values, [lower, upper])
    return float(midpoint(values[lower], values[upper]))


def blind_predictions(
    estimator: str,
    train_features: np.ndarray,
    train_target: np.ndarray,
    blind_features: np.ndarray,
    forest: ForestSetting,
    calls: Mapping[str, np.ndarray],
    ratio_only_columns: int = 0,
) -> tuple[np.ndarray, Optional[float]]:
    """Fitted time of the blind rows, NaN where the estimator determines none, and its fixed time if it has one.

    The last ``ratio_only_columns`` features are read by the forest ratio alone.
    """
    if estimator == FOREST:
        return forest.fit(train_features, train_target).predict(blind_features), None
    if estimator == PER_UNIT_TIMES_WITH_FOREST_RATIO:
        model = PerUnitTimeRegressor.from_work_counts(
            train_features, train_target, calls, forest.fit, estimator, ratio_only_columns,
        )
        return model.predict(blind_features, allow_undetermined=True), model.per_unit_times.fixed_time
    per_unit_times = PerUnitTimes(train_features, train_target, calls)
    return per_unit_times.time(blind_features), per_unit_times.fixed_time


def exact_measured_time(
    train_features: np.ndarray, train_target: np.ndarray, blind_features: np.ndarray
) -> np.ndarray:
    """Mean measured time of the trained rows with a blind row's features; NaN where there are none."""
    feature_columns = list(range(train_features.shape[1]))
    trained = pd.DataFrame(train_features, columns=feature_columns).assign(measured=train_target)
    lookup = _build_exact_feature_lookup(trained, feature_columns, "measured")
    return np.array([lookup.get(tuple(features), np.nan) for features in blind_features.tolist()])


def _results(
    case, split, feature_set, feature_count, estimator, forest, train_rows, blind, fitted, exact, fixed_time
) -> list[dict]:
    """One result per query path and group of blind rows that has rows.

    A row has an error when it has a time and its error is a finite float as a
    percentage and in microseconds: a fitted time or an error above the largest
    float is none the comparison can score. A group with a row without an error
    has no error: its other rows do not stand for it.
    """
    measured = case.measured[blind.of_case]
    answered_exactly = ~np.isnan(exact)
    predicted_by_path = {
        FIT: (fitted, np.zeros(len(fitted), dtype=bool)),
        EXACT_THEN_FIT: (np.where(answered_exactly, exact, fitted), answered_exactly),
    }
    results = []
    for query_path, (predicted, exact_rows) in predicted_by_path.items():
        with np.errstate(over="ignore"):
            error = np.abs(predicted - measured)
            error_percent = error / measured * 100
            error_us = error * MICROSECONDS_PER_MILLISECOND
        without_error = ~(np.isfinite(error_percent) & np.isfinite(error_us))
        for group, rows in blind.groups.items():
            if not rows.any():
                continue
            undetermined_rows = int(without_error[rows].sum())
            if undetermined_rows:
                errors = dict.fromkeys(ERROR_COLUMNS, "")
            else:
                errors = dict(
                    median_ape_percent=median(error_percent[rows]),
                    p90_ape_percent=float(np.percentile(error_percent[rows], 90)),
                    median_absolute_error_us=median(error_us[rows]),
                    p90_absolute_error_us=float(np.percentile(error_us[rows], 90)),
                )
            results.append(
                dict(
                    table=case.table, setting=case.setting, kernel=case.kernel, model=case.model,
                    split=split, feature_set=feature_set, feature_count=feature_count,
                    estimator=estimator, forest=forest.label, query_path=query_path, blind_group=group,
                    train_rows=train_rows, blind_rows=int(rows.sum()),
                    blind_shapes=len(np.unique(blind.shape[rows])),
                    exact_rows=int(exact_rows[rows].sum()),
                    undetermined_rows=undetermined_rows,
                    **errors,
                    fixed_time="" if fixed_time is None else fixed_time,
                )
            )
    return results


def compare_kernel(
    cases: Sequence[OperatorCase], forest: ForestSetting, split_patterns: Sequence[str]
) -> tuple[list[dict], list[dict]]:
    """Score every feature set and estimator on the blind rows of the cases of one kernel."""
    results, skipped, splits_by_model = [], [], {}
    for case in cases:
        splits, case_skipped = splits_of_case(case)
        splits_by_model[case.model] = {
            name: split
            for name, split in splits.items()
            if any(fnmatch.fnmatchcase(name, pattern) for pattern in split_patterns)
        }
        skipped += case_skipped

    blind_rows = {
        (case.model, split): blind_rows_of_case(case, case_split)
        for case in cases
        for split, case_split in splits_by_model[case.model].items()
    }
    for case in cases:
        for split, case_split in splits_by_model[case.model].items():
            blind = blind_rows[case.model, split]
            for feature_set, columns in case.feature_sets.items():
                features = case.rows[list(columns)].to_numpy(dtype=float)
                train = case_split.trained & case.usable(feature_set)
                calls = case.calls_of(feature_set)
                exact = exact_measured_time(features[train], case.measured[train], features[blind.of_case])
                for estimator in ESTIMATORS_BY_FEATURE_SET[feature_set]:
                    try:
                        fitted, fixed_time = blind_predictions(
                            estimator, features[train], case.measured[train], features[blind.of_case], forest,
                            calls,
                        )
                    except EstimatorUndefined as undefined:
                        skipped.append(
                            _skip(case.table, f"{feature_set} {estimator}: {undefined}",
                                  case.setting, case.model, split)
                        )
                        continue
                    results += _results(case, split, feature_set, len(columns), estimator, forest,
                                        int(train.sum()), blind, fitted, exact, fixed_time)

    return results, skipped


def rank_work_scales(case: OperatorCase) -> tuple[Fraction, ...]:
    """Per work count, its units shared across the settings of one table in one unit of the case."""
    shape = case.rows.iloc[0]  # Frontier selects one model shape and one TP/EP setting per case.
    tp = int(shape[TENSOR_PARALLEL])
    hidden = int(shape["hidden_dim"])
    width = int(shape["expert_hidden_dim"]) // tp
    # Elements read/written by the domain's gated activation and expert sum;
    # weight elements per local padded row of the up and down products.
    halves = GATED_UP_PROJECTION_HALVES if shape["use_gated"] else 1
    # The expert sum writes one hidden vector per token, a fraction of one per routed row.
    return ((halves + 1) * width + hidden + Fraction(hidden, int(shape["router_topk"])),
            Fraction((halves + 1) * hidden * width))


def in_rank_units(case: OperatorCase, work_counts: np.ndarray) -> np.ndarray:
    """Work counts of the case in units shared across the settings of one table.

    Without rounding where the result is a whole number: the best fits are
    worked out from these counts as they are.
    """
    scales = rank_work_scales(case)
    return work_counts * [scale.numerator for scale in scales] / [scale.denominator for scale in scales]


def rank_work_counts(case: OperatorCase) -> np.ndarray:
    """The work-count columns in units shared across the settings of one table."""
    return in_rank_units(case, case.rows[list(case.feature_sets[WORK_COUNTS])].to_numpy(dtype=float))


def compare_shared_tp(
    cases: Sequence[OperatorCase], forest: ForestSetting, split_patterns: Sequence[str]
) -> tuple[list[dict], list[dict]]:
    """Score each case's own blind groups with per-unit times fitted across the settings of one kernel.

    The fixed time and the per-unit times are fitted once per distinct training
    fold. The ratio forest and the exact lookup use the trained rows of the
    scored case's setting only; a setting without a ratio forest is skipped
    for that estimator. The fit answers the calls of every setting.
    """
    work = [rank_work_counts(case) for case in cases]
    usable = [case.usable(WORK_COUNTS) for case in cases]
    calls = {
        f"{case.setting} {kind}": in_rank_units(case, smallest_call)
        for case in cases
        for kind, smallest_call in case.calls_of(WORK_COUNTS).items()
    }
    folds = {}
    for index, case in enumerate(cases):
        splits, _ = splits_of_case(case)
        for name, split in splits.items():
            if any(fnmatch.fnmatchcase(name, pattern) for pattern in split_patterns):
                # The same named size split can keep different sizes blind in two settings.
                folds.setdefault((name, split.blind_sizes, split.bound), []).append((index, split))

    results, skipped = [], []
    for (name, _, _), scored_cases in folds.items():
        split = scored_cases[0][1]
        trained = [mask & split.trained_in(case) for case, mask in zip(cases, usable)]
        features = np.concatenate([counts[mask] for counts, mask in zip(work, trained)])
        measured = np.concatenate([case.measured[mask] for case, mask in zip(cases, trained)])
        try:
            fit = PerUnitTimes(features, measured, calls)
        except EstimatorUndefined as undefined:
            for index, _ in scored_cases:
                case = cases[index]
                for estimator in PER_UNIT_TIME_ESTIMATORS:
                    skipped.append(_skip(case.table, f"{WORK_COUNTS_SHARED_TP} {estimator}: {undefined}",
                                         case.setting, case.model, name))
            continue
        trained_of_setting = {}
        for index, case_split in scored_cases:
            case = cases[index]
            blind = blind_rows_of_case(case, case_split)
            blind_features = work[index][blind.of_case]
            time = fit.time(blind_features)
            if case.setting not in trained_of_setting:
                members = [member for member, other in enumerate(cases) if other.setting == case.setting]
                setting_features = np.concatenate([work[member][trained[member]] for member in members])
                setting_measured = np.concatenate([cases[member].measured[trained[member]] for member in members])
                try:
                    ratio = PerUnitTimeRegressor.from_per_unit_times(
                        fit, setting_features, setting_measured, forest.fit, case.model,
                    )
                except EstimatorUndefined as undefined:
                    ratio = undefined
                trained_of_setting[case.setting] = (setting_features, setting_measured, ratio)
            setting_features, setting_measured, ratio = trained_of_setting[case.setting]
            exact = exact_measured_time(setting_features, setting_measured, blind_features)
            fitted_by_estimator = {PER_UNIT_TIMES: time}
            if isinstance(ratio, EstimatorUndefined):
                skipped.append(
                    _skip(case.table, f"{WORK_COUNTS_SHARED_TP} {PER_UNIT_TIMES_WITH_FOREST_RATIO}: {ratio}",
                          case.setting, case.model, name)
                )
            else:
                fitted_by_estimator[PER_UNIT_TIMES_WITH_FOREST_RATIO] = ratio.predict(
                    blind_features, allow_undetermined=True
                )
            for estimator, fitted in fitted_by_estimator.items():
                results += _results(case, name, WORK_COUNTS_SHARED_TP, features.shape[1], estimator, forest,
                                    len(measured), blind, fitted, exact, fit.fixed_time)
    return results, skipped


def compare_table(
    compute_root: Path,
    table_name: str,
    forest: ForestSetting,
    settings: Sequence[str],
    models: Sequence[str],
    split_patterns: Sequence[str],
    max_case_rows: Optional[int],
) -> tuple[list[dict], list[dict], list[dict]]:
    """The compared cases of one table, their results and what was skipped. Empty filters select everything."""
    table_path = compute_root / table_name
    cases, skipped = grouped_gemm_cases(table_path, table_name)
    selected = [
        case for case in cases
        if (not settings or case.setting in settings)
        and (not models or case.model in models)
        and (max_case_rows is None or len(case.rows) <= max_case_rows)
    ]
    for case in selected:
        case.check_measured_times()
    results = []
    for key in dict.fromkeys((case.setting, case.target) for case in selected):
        kernel_cases = [case for case in selected if (case.setting, case.target) == key]
        kernel_results, kernel_skipped = compare_kernel(kernel_cases, forest, split_patterns)
        results += kernel_results
        skipped += kernel_skipped
    for target in dict.fromkeys(case.target for case in selected):
        kernel_cases = [case for case in selected if case.target == target]
        kernel_results, kernel_skipped = compare_shared_tp(kernel_cases, forest, split_patterns)
        results += kernel_results
        skipped += kernel_skipped
    compared = [
        dict(table=case.table, setting=case.setting, kernel=case.kernel, model=case.model,
             rows=len(case.rows), comparable_rows=int(case.comparable.sum()))
        for case in selected
    ]
    return compared, results, skipped


def table_names(compute_root: Path, name_filters: Sequence[str]) -> list[str]:
    names = sorted(
        str(path.relative_to(compute_root))
        for path in compute_root.glob("*/*/moe*.csv")
    )
    return [name for name in names if not name_filters or any(part in name for part in name_filters)]


def _append(path: Path, columns: Sequence[str], rows: Sequence[dict]) -> None:
    with path.open("a", newline="") as handle:
        csv.DictWriter(handle, fieldnames=columns).writerows(rows)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--compute-root", type=Path, required=True,
                        help="directory holding <device>/<model>/moe*.csv")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="new directory for cases.csv, results.csv, skipped.csv and run.json")
    parser.add_argument("--forest", choices=("grid", "fixed"), required=True,
                        help="grid: Frontier's grid search over forests; fixed: one forest setting")
    parser.add_argument("--fixed-forest", type=int, nargs=3,
                        metavar=("N_ESTIMATORS", "MAX_DEPTH", "MIN_SAMPLES_SPLIT"))
    parser.add_argument("--forest-threads", type=int, required=True,
                        help="threads of one forest fit or of one grid search")
    parser.add_argument("--jobs", type=int, required=True, help="tables compared at the same time")
    parser.add_argument("--tables", nargs="*", default=[], help="keep tables whose path contains one of these")
    parser.add_argument("--settings", nargs="*", help="keep these settings, such as TP8 or 'TP1 EP4'")
    parser.add_argument("--models", nargs="*", help="keep these Frontier model names")
    parser.add_argument("--splits", nargs="*", help="keep splits matching these patterns")
    parser.add_argument("--max-case-rows", type=int, help="keep cases with at most this many rows")
    parser.set_defaults(**WHOLE_TABLE_ARGUMENTS)
    arguments = parser.parse_args(argv)
    if (arguments.forest == "fixed") != (arguments.fixed_forest is not None):
        parser.error("--fixed-forest is required with --forest fixed and not allowed with --forest grid")

    forest = ForestSetting.of_arguments(arguments.fixed_forest, arguments.forest_threads)
    arguments.output_dir.mkdir(parents=True, exist_ok=False)
    outputs = {
        arguments.output_dir / "cases.csv": CASE_COLUMNS,
        arguments.output_dir / "results.csv": RESULT_COLUMNS,
        arguments.output_dir / "skipped.csv": SKIP_COLUMNS,
    }
    for path, columns in outputs.items():
        _append(path, columns, [dict(zip(columns, columns))])
    names = table_names(arguments.compute_root, arguments.tables)
    (arguments.output_dir / "run.json").write_text(
        json.dumps(
            dict(
                arguments={name: str(value) if isinstance(value, Path) else value
                           for name, value in vars(arguments).items()},
                forest=forest.label,
                tables=names,
                python=platform.python_version(),
                scikit_learn=sklearn.__version__,
                scipy=scipy.__version__,
                pandas=pd.__version__,
                numpy=np.__version__,
            ),
            indent=2,
        )
    )

    with ProcessPoolExecutor(max_workers=arguments.jobs) as pool:
        pending = {
            pool.submit(
                compare_table, arguments.compute_root, name, forest, arguments.settings,
                arguments.models, arguments.splits, arguments.max_case_rows,
            ): name
            for name in names
        }
        for done in as_completed(pending):
            compared, results, skipped = done.result()
            for (path, columns), rows in zip(outputs.items(), (compared, results, skipped)):
                _append(path, columns, rows)
            print(f"{pending[done]}: {len(compared)} cases, {len(results)} results, {len(skipped)} skipped",
                  file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
