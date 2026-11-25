"""Compare operator feature sets and estimators on blind rows of profiling tables.

For every dense attention table and every MoE table under a compute root, each
operator model that Frontier trains is refitted on a fixed part of its own
training rows and scored on the rest, the blind rows:

- with the features Frontier trains on today, selected by Frontier's own
  training code;
- with the operator work counts of ``frontier.operator_work``, as a forest, as
  a fixed time plus non-negative per-unit times, and as that fit multiplied by
  a forest that learns the remaining ratio.

For attention the work counts are also fitted as one model per kernel, trained
on the rows of every Frontier model of that kernel; under a split by size it
is fitted once per scored model, on no row whose size is blind for that model.
No split reads the measured time. The comparison scores the fitted estimator
only: at run time Frontier answers a query that equals a trained row with that
row's measured mean, which no blind row can use.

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
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV

from frontier.attention.families import DENSE_ATTENTION_FAMILY
from frontier.config import RandomForrestExecutionTimePredictorConfig
from frontier.execution_time_predictor.attention_dataset_contract import (
    enforce_mixed_attention_input_contract,
)
from frontier.execution_time_predictor.moe_dataset_training import select_moe_operator_features
from frontier.execution_time_predictor.sklearn_execution_time_predictor import (
    SklearnExecutionTimePredictor,
)
from frontier.moe_load_imbalance import MOE_LOAD_IMBALANCE_FEATURES
from frontier.operator_work.attention import attention_work_of_profiling_rows
from frontier.operator_work.grouped_gemm import (
    NUM_TOKENS_POST_PADDED_COLUMN,
    grouped_gemm_lane_work_of_profiling_rows,
    local_padded_rows_known,
)
from frontier.types import MeasurementType

WORK = "work."
PREFILL_KERNEL_WORK = tuple(
    WORK + count for count in ("prefill_requests", "query_tokens", "key_tokens", "query_key_pairs")
)
DECODE_KERNEL_WORK = tuple(
    WORK + count for count in ("decode_requests", "decode_context_tokens", "query_tokens")
)
GROUPED_GEMM_WORK = (WORK + "domain_routed_rows", WORK + "local_padded_rows")
ATTENTION_KERNEL_WORK = {
    "time_stats.attn_prefill.median": PREFILL_KERNEL_WORK,
    "time_stats.attn_decode.median": DECODE_KERNEL_WORK,
}

# Sizes the profiling sweeps vary, per kernel. Splits by size use them.
NEW_TOKENS_PER_PREFILL_REQUEST = "size.new_tokens_per_prefill_request"
CACHED_TOKENS_PER_PREFILL_REQUEST = "size.cached_tokens_per_prefill_request"
CONTEXT_TOKENS_PER_DECODE_REQUEST = "size.context_tokens_per_decode_request"
ATTENTION_KERNEL_SIZES = {
    "time_stats.attn_prefill.median": (
        NEW_TOKENS_PER_PREFILL_REQUEST,
        CACHED_TOKENS_PER_PREFILL_REQUEST,
        WORK + "prefill_requests",
    ),
    "time_stats.attn_decode.median": (
        WORK + "decode_requests",
        CONTEXT_TOKENS_PER_DECODE_REQUEST,
    ),
}
GROUPED_GEMM_SIZES = ("num_tokens",)

ATTENTION_MODEL_SHAPE = ["n_embd", "n_q_head", "n_kv_head", "block_size"]
MOE_MODEL_SHAPE = ["num_experts", "router_topk", "hidden_dim", "expert_hidden_dim"]
TENSOR_PARALLEL = "num_tensor_parallel_workers"
EXPERT_PARALLEL = "expert_parallel_size"

CURRENT = "current"
LOAD_IMBALANCE = "load_imbalance"
WORK_COUNTS = "work_counts"
WORK_COUNTS_WITH_ACTIVE_EXPERTS = "work_counts_with_active_experts"
WORK_COUNTS_ONE_MODEL = "work_counts_one_model"

FOREST = "forest"
PER_UNIT_TIMES = "per_unit_times"
PER_UNIT_TIMES_WITH_FOREST_RATIO = "per_unit_times_with_forest_ratio"
WORK_COUNT_ESTIMATORS = (FOREST, PER_UNIT_TIMES, PER_UNIT_TIMES_WITH_FOREST_RATIO)
ESTIMATORS_BY_FEATURE_SET = {
    CURRENT: (FOREST,),
    LOAD_IMBALANCE: (FOREST,),
    WORK_COUNTS: WORK_COUNT_ESTIMATORS,
    WORK_COUNTS_WITH_ACTIVE_EXPERTS: WORK_COUNT_ESTIMATORS,
}

# The three kinds of split. A random split trains each fraction of the rows; the
# small fraction stands for a sparse profiling sweep.
RANDOM_TRAIN_FRACTIONS = (0.8, 0.2)
SPLIT_SEED = 0
# A split by size needs two trained and two blind sizes.
MINIMUM_SIZES = 4

RESULT_COLUMNS = (
    "table", "setting", "kernel", "model", "split", "feature_set", "feature_count", "estimator",
    "forest", "train_rows", "blind_rows", "median_ape_percent", "p90_ape_percent", "fixed_time",
)
SKIP_COLUMNS = ("table", "setting", "model", "split", "reason")


@dataclass(frozen=True)
class ForestSetting:
    """How forests are fitted: Frontier's grid search, or one fixed forest."""

    predictor_config: RandomForrestExecutionTimePredictorConfig
    fixed_parameters: Optional[tuple[int, int, int]]
    threads: int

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
    columns Frontier trains on. Cases with the same table, setting and target
    time the same kernel.
    """

    table: str
    setting: str
    model: str
    rows: pd.DataFrame
    target: str
    feature_sets: Mapping[str, tuple[str, ...]]
    size_columns: tuple[str, ...]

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


class AttentionTrainingRows:
    """Frontier's dense-attention training-set selection, recording rows instead of fitting.

    Runs the predictor's own derived-feature and row-selection code on the rows
    of one model shape and TP size, and keeps what each model would be trained on.
    """

    _train_attention_layer_models = SklearnExecutionTimePredictor._train_attention_layer_models
    _get_attention_df_with_derived_features = (
        SklearnExecutionTimePredictor._get_attention_df_with_derived_features
    )
    _is_event_measurement_type = staticmethod(SklearnExecutionTimePredictor._is_event_measurement_type)
    _measurement_family_name = staticmethod(SklearnExecutionTimePredictor._measurement_family_name)
    _attention_input_file = None

    def __init__(
        self,
        rows: pd.DataFrame,
        measurement_type: MeasurementType,
        predictor_config: RandomForrestExecutionTimePredictorConfig,
    ):
        self._rows = rows
        self._active_measurement_type = measurement_type
        self._config = predictor_config
        self.by_model: dict[str, tuple[pd.DataFrame, tuple[str, ...], str]] = {}
        self._train_attention_layer_models()

    def _get_attention_family(self):
        return DENSE_ATTENTION_FAMILY

    def _is_mla_attention_family(self) -> bool:
        return False

    def _load_attention_df(self, _file_path) -> pd.DataFrame:
        return self._rows

    def _train_model(self, model_name, df, feature_cols, target_col, persist_exact_lookup=True):
        self.by_model[model_name] = (df.reset_index(drop=True), tuple(feature_cols), target_col)


def _skip(table: str, reason: object, setting: str = "", model: str = "", split: str = "") -> dict:
    return dict(table=table, setting=setting, model=model, split=split, reason=str(reason))


def attention_cases(
    table_path: Path, table_name: str, predictor_config: RandomForrestExecutionTimePredictorConfig
) -> tuple[list[OperatorCase], list[dict]]:
    """One case per attention model Frontier trains from each TP size of a dense attention table."""
    # Read and deduplicated as SklearnExecutionTimePredictor._load_attention_df does.
    table = pd.read_csv(table_path).drop_duplicates()
    try:
        enforce_mixed_attention_input_contract(
            attention_file_path=str(table_path), available_columns=table.columns
        )
        if "measurement_type" not in table.columns:
            raise ValueError("the table has no measurement_type column")
        measurement_types = table["measurement_type"].unique()
        if len(measurement_types) != 1:
            raise ValueError(f"the table holds measurement types {sorted(measurement_types)}")
        measurement_type = MeasurementType.from_string(measurement_types[0])
    except ValueError as refusal:
        return [], [_skip(table_name, refusal)]

    work = attention_work_of_profiling_rows(table)
    prefill_requests = work.prefill_requests.where(work.prefill_requests > 0)
    decode_requests = work.decode_requests.where(work.decode_requests > 0)
    table = table.join(work.add_prefix(WORK)).assign(
        **{
            NEW_TOKENS_PER_PREFILL_REQUEST: work.query_tokens / prefill_requests,
            CACHED_TOKENS_PER_PREFILL_REQUEST: (work.key_tokens - work.query_tokens) / prefill_requests,
            CONTEXT_TOKENS_PER_DECODE_REQUEST: work.decode_context_tokens / decode_requests,
        }
    )

    cases, skipped = [], []
    for key, rows in table.groupby([*ATTENTION_MODEL_SHAPE, TENSOR_PARALLEL]):
        setting = f"TP{key[-1]}"
        try:
            training_rows = AttentionTrainingRows(rows, measurement_type, predictor_config)
        except ValueError as refusal:
            skipped.append(_skip(table_name, refusal, setting))
            continue
        for model, (model_rows, current_features, target) in training_rows.by_model.items():
            cases.append(
                OperatorCase(
                    table=table_name,
                    setting=setting,
                    model=model,
                    rows=model_rows,
                    target=target,
                    feature_sets={CURRENT: current_features, WORK_COUNTS: ATTENTION_KERNEL_WORK[target]},
                    size_columns=ATTENTION_KERNEL_SIZES[target],
                )
            )
    return cases, skipped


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
    cases = []
    for key, rows in table.groupby([*MOE_MODEL_SHAPE, TENSOR_PARALLEL, EXPERT_PARALLEL]):
        rows, current_features = select_moe_operator_features(model, rows)
        feature_sets = {CURRENT: tuple(current_features)}
        _, features_without_padded_count = select_moe_operator_features(
            model, rows.drop(columns=[NUM_TOKENS_POST_PADDED_COLUMN])
        )
        if features_without_padded_count == list(MOE_LOAD_IMBALANCE_FEATURES):
            feature_sets[LOAD_IMBALANCE] = tuple(features_without_padded_count)
        work = grouped_gemm_lane_work_of_profiling_rows(rows[local_padded_rows_known(rows)])
        feature_sets[WORK_COUNTS] = GROUPED_GEMM_WORK
        feature_sets[WORK_COUNTS_WITH_ACTIVE_EXPERTS] = (*GROUPED_GEMM_WORK, WORK + "active_local_experts")
        cases.append(
            OperatorCase(
                table=table_name,
                setting=f"TP{key[-2]} EP{key[-1]}",
                model=model,
                rows=rows.join(work.add_prefix(WORK)).reset_index(drop=True),
                target=f"time_stats.{model}.median",
                feature_sets=feature_sets,
                size_columns=GROUPED_GEMM_SIZES,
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
    size_is_blind: Optional[Callable[[np.ndarray], np.ndarray]] = None


def splits_of_case(case: OperatorCase) -> tuple[dict[str, Split], list[dict]]:
    """The splits of a case by name, and the splits the case cannot support.

    ``random_<percent>`` trains that share of the rows. ``every_other:<size>``
    trains every other value of a swept size, so the blind sizes lie between
    trained ones. ``small_to_large:<size>`` trains the lower half of the size
    values, so the blind sizes lie above every trained one.
    """
    uniform = np.random.RandomState(SPLIT_SEED).rand(len(case.rows))
    candidates = {
        f"random_{round(fraction * 100)}": Split(uniform < fraction)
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
            lambda sizes, blind_values=values[1::2]: np.isin(sizes, blind_values),
        )
        candidates[f"small_to_large:{name}"] = Split(
            size <= np.median(values),
            size_column,
            lambda sizes, largest_trained=np.median(values): sizes > largest_trained,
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


class EstimatorUndefined(ValueError):
    """The estimator has no value on these training rows."""


def blind_predictions(
    estimator: str,
    train_features: np.ndarray,
    train_target: np.ndarray,
    blind_features: np.ndarray,
    forest: ForestSetting,
) -> tuple[np.ndarray, Optional[float]]:
    """Predicted time of the blind rows, and the fitted fixed time when the estimator has one."""
    if estimator == FOREST:
        return forest.fit(train_features, train_target).predict(blind_features), None
    # Fixed time plus non-negative per-unit times, fitted on relative error.
    per_unit_times = LinearRegression(positive=True).fit(
        train_features, train_target, sample_weight=1.0 / train_target**2
    )
    blind_time = per_unit_times.predict(blind_features)
    if estimator == PER_UNIT_TIMES_WITH_FOREST_RATIO:
        train_time = per_unit_times.predict(train_features)
        if (train_time <= 0).any():
            raise EstimatorUndefined(
                f"{estimator}: the per-unit-time fit gives a non-positive time on "
                f"{int((train_time <= 0).sum())} trained rows, so the ratio to learn is undefined"
            )
        ratio = forest.fit(train_features, train_target / train_time)
        blind_time = blind_time * ratio.predict(blind_features)
    return blind_time, float(per_unit_times.intercept_)


def _result(case, split, feature_set, feature_count, estimator, forest, train_rows, blind, predicted, fixed_time):
    measured = case.measured[blind]
    if (measured <= 0).any():
        raise ValueError(
            f"{case.table} {case.setting} {case.model}: relative error is undefined on "
            f"{int((measured <= 0).sum())} blind rows whose measured time is not positive"
        )
    error_percent = np.abs(predicted - measured) / measured * 100
    return dict(
        table=case.table, setting=case.setting, kernel=case.kernel, model=case.model, split=split,
        feature_set=feature_set, feature_count=feature_count, estimator=estimator, forest=forest.label,
        train_rows=train_rows, blind_rows=int(blind.sum()),
        median_ape_percent=float(np.median(error_percent)),
        p90_ape_percent=float(np.percentile(error_percent, 90)),
        fixed_time="" if fixed_time is None else fixed_time,
    )


def pooled_training_rows(
    cases: Sequence[OperatorCase],
    splits_by_model: Mapping[str, Mapping[str, Split]],
    split: str,
    scored_case: OperatorCase,
) -> tuple[np.ndarray, np.ndarray]:
    """Work counts and measured time one model per kernel trains on to score a case under a split.

    Under a random split every case contributes its own trained rows; a case
    without the split has no blind rows and contributes all its rows. Under a
    split by size the scored case contributes its trained rows, and every
    other case the rows whose size the scored case's split does not keep blind.
    """
    scored_split = splits_by_model[scored_case.model][split]
    features, target = [], []
    for case in cases:
        rows = case.usable(WORK_COUNTS)
        own_split = splits_by_model[case.model].get(split)
        if case is scored_case:
            rows = rows & scored_split.trained
        elif scored_split.size_is_blind is not None:
            sizes = case.rows[scored_split.size_column].to_numpy(dtype=float)
            rows = rows & ~np.isnan(sizes) & ~scored_split.size_is_blind(sizes)
        elif own_split is not None:
            rows = rows & own_split.trained
        features.append(case.rows.loc[rows, list(case.feature_sets[WORK_COUNTS])].to_numpy(dtype=float))
        target.append(case.measured[rows])
    return np.concatenate(features), np.concatenate(target)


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

    for case in cases:
        for split, case_split in splits_by_model[case.model].items():
            blind = ~case_split.trained & case.comparable
            for feature_set, columns in case.feature_sets.items():
                features = case.rows[list(columns)].to_numpy(dtype=float)
                train = case_split.trained & case.usable(feature_set)
                for estimator in ESTIMATORS_BY_FEATURE_SET[feature_set]:
                    try:
                        predicted, fixed_time = blind_predictions(
                            estimator, features[train], case.measured[train], features[blind], forest
                        )
                    except EstimatorUndefined as undefined:
                        skipped.append(
                            _skip(case.table, f"{feature_set}: {undefined}", case.setting, case.model, split)
                        )
                        continue
                    results.append(
                        _result(case, split, feature_set, len(columns), estimator, forest,
                                int(train.sum()), blind, predicted, fixed_time)
                    )

    if len(cases) < 2:
        return results, skipped
    work_columns = list(cases[0].feature_sets[WORK_COUNTS])
    for split in dict.fromkeys(split for splits in splits_by_model.values() for split in splits):
        scored_cases = [case for case in cases if split in splits_by_model[case.model]]
        by_size = splits_by_model[scored_cases[0].model][split].size_is_blind is not None
        # A random split gives every scored case the same training rows; a split by size does not.
        for scored_together in ([[case] for case in scored_cases] if by_size else [scored_cases]):
            blind_by_case = [
                ~splits_by_model[case.model][split].trained & case.comparable for case in scored_together
            ]
            blind_features = [
                case.rows.loc[blind, work_columns].to_numpy(dtype=float)
                for case, blind in zip(scored_together, blind_by_case)
            ]
            train_features, train_target = pooled_training_rows(
                cases, splits_by_model, split, scored_together[0]
            )
            for estimator in WORK_COUNT_ESTIMATORS:
                try:
                    predicted, fixed_time = blind_predictions(
                        estimator, train_features, train_target, np.concatenate(blind_features), forest
                    )
                except EstimatorUndefined as undefined:
                    skipped += [
                        _skip(case.table, f"{WORK_COUNTS_ONE_MODEL}: {undefined}",
                              case.setting, case.model, split)
                        for case in scored_together
                    ]
                    continue
                case_ends = np.cumsum([len(features) for features in blind_features])[:-1]
                for case, blind, case_predicted in zip(
                    scored_together, blind_by_case, np.split(predicted, case_ends)
                ):
                    results.append(
                        _result(case, split, WORK_COUNTS_ONE_MODEL, len(work_columns), estimator, forest,
                                len(train_target), blind, case_predicted, fixed_time)
                    )
    return results, skipped


def compare_table(
    compute_root: Path,
    table_name: str,
    forest: ForestSetting,
    settings: Sequence[str],
    models: Sequence[str],
    split_patterns: Sequence[str],
    max_case_rows: Optional[int],
) -> tuple[list[dict], list[dict]]:
    """Every comparison of one table. Empty filters select everything."""
    table_path = compute_root / table_name
    if table_path.name.startswith("attention"):
        cases, skipped = attention_cases(table_path, table_name, forest.predictor_config)
    else:
        cases, skipped = grouped_gemm_cases(table_path, table_name)
    selected = [
        case for case in cases
        if (not settings or case.setting in settings)
        and (not models or case.model in models)
        and (max_case_rows is None or len(case.rows) <= max_case_rows)
    ]
    results = []
    for key in dict.fromkeys((case.setting, case.target) for case in selected):
        kernel_cases = [case for case in selected if (case.setting, case.target) == key]
        kernel_results, kernel_skipped = compare_kernel(kernel_cases, forest, split_patterns)
        results += kernel_results
        skipped += kernel_skipped
    return results, skipped


def table_names(compute_root: Path, name_filters: Sequence[str]) -> list[str]:
    names = sorted(
        str(path.relative_to(compute_root))
        for pattern in ("*/*/attention*.csv", "*/*/moe*.csv")
        for path in compute_root.glob(pattern)
    )
    return [name for name in names if not name_filters or any(part in name for part in name_filters)]


def _append(path: Path, columns: Sequence[str], rows: Sequence[dict]) -> None:
    with path.open("a", newline="") as handle:
        csv.DictWriter(handle, fieldnames=columns).writerows(rows)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--compute-root", type=Path, required=True,
                        help="directory holding <device>/<model>/attention*.csv and moe*.csv")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="new directory for results.csv, skipped.csv and run.json")
    parser.add_argument("--forest", choices=("grid", "fixed"), required=True,
                        help="grid: Frontier's grid search over forests; fixed: one forest setting")
    parser.add_argument("--fixed-forest", type=int, nargs=3,
                        metavar=("N_ESTIMATORS", "MAX_DEPTH", "MIN_SAMPLES_SPLIT"))
    parser.add_argument("--forest-threads", type=int, required=True,
                        help="threads of one forest fit or of one grid search")
    parser.add_argument("--jobs", type=int, required=True, help="tables compared at the same time")
    parser.add_argument("--tables", nargs="*", default=[], help="keep tables whose path contains one of these")
    parser.add_argument("--settings", nargs="*", default=[], help="keep these settings, such as TP8 or 'TP1 EP4'")
    parser.add_argument("--models", nargs="*", default=[], help="keep these Frontier model names")
    parser.add_argument("--splits", nargs="*", default=["*"], help="keep splits matching these patterns")
    parser.add_argument("--max-case-rows", type=int, help="keep cases with at most this many rows")
    arguments = parser.parse_args(argv)
    if (arguments.forest == "fixed") != (arguments.fixed_forest is not None):
        parser.error("--fixed-forest is required with --forest fixed and not allowed with --forest grid")

    forest = ForestSetting(
        predictor_config=RandomForrestExecutionTimePredictorConfig(),
        fixed_parameters=None if arguments.fixed_forest is None else tuple(arguments.fixed_forest),
        threads=arguments.forest_threads,
    )
    arguments.output_dir.mkdir(parents=True, exist_ok=False)
    results_path = arguments.output_dir / "results.csv"
    skipped_path = arguments.output_dir / "skipped.csv"
    _append(results_path, RESULT_COLUMNS, [dict(zip(RESULT_COLUMNS, RESULT_COLUMNS))])
    _append(skipped_path, SKIP_COLUMNS, [dict(zip(SKIP_COLUMNS, SKIP_COLUMNS))])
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
            results, skipped = done.result()
            _append(results_path, RESULT_COLUMNS, results)
            _append(skipped_path, SKIP_COLUMNS, skipped)
            print(f"{pending[done]}: {len(results)} results, {len(skipped)} skipped", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
