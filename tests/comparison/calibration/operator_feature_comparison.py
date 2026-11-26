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
on the rows of every Frontier model of that kernel that the split of the scored
model trains; under a split by size it is fitted once per scored model.
Further work-count sets drop or split one count, to show what each is worth.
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
import itertools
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

from frontier.attention.families import DENSE_ATTENTION_FAMILY
from frontier.attention.model_binding import resolve_attention_head_partition
from frontier.config import RandomForrestExecutionTimePredictorConfig
from frontier.execution_time_predictor.attention_dataset_contract import (
    enforce_mixed_attention_input_contract,
)
from frontier.execution_time_predictor.moe_dataset_training import (
    block_size_m_ranges,
    select_moe_operator_features,
)
from frontier.execution_time_predictor.sklearn_execution_time_predictor import (
    SklearnExecutionTimePredictor,
    _build_exact_feature_lookup,
)
from frontier.moe_load_imbalance import MOE_LOAD_IMBALANCE_FEATURES, block_size_m_for_tokens
from frontier.operator_work.attention import attention_work_of_profiling_rows
from frontier.operator_work.grouped_gemm import (
    NUM_TOKENS_POST_PADDED_COLUMN,
    grouped_gemm_lane_work_of_profiling_rows,
    local_padded_rows_known,
)
from frontier.operator_work.roofline.ffn import GATED_UP_PROJECTION_HALVES
from frontier.types import MeasurementType

WORK = "work."
PREFILL_KERNEL_WORK = tuple(
    WORK + count for count in ("prefill_requests", "query_tokens", "key_tokens", "query_key_pairs")
)
DECODE_KERNEL_WORK = tuple(
    WORK + count for count in ("decode_requests", "decode_context_tokens", "query_tokens")
)
GROUPED_GEMM_WORK = (WORK + "domain_routed_rows", WORK + "local_padded_rows")
# The query-key pairs of the prefill requests, split by the kind of key token.
QUERY_CACHED_PAIRS = WORK + "query_cached_pairs"
QUERY_NEW_PAIRS = WORK + "query_new_pairs"

# The kinds of call each Frontier model answers, with the work counts of the
# smallest call of the kind; a count it does not name is zero. Per-unit times
# are never negative, so no call of a kind takes less time than its smallest.
ONE_PREFILL_TOKEN = dict.fromkeys((*PREFILL_KERNEL_WORK, QUERY_NEW_PAIRS), 1.0)
# Frontier gives the prefill of one request to attn_prefill and of several to attn_prefill_mixed.
TWO_PREFILL_REQUESTS_OF_ONE_TOKEN = dict.fromkeys(ONE_PREFILL_TOKEN, 2.0)
ONE_DECODE_REQUEST = dict.fromkeys((WORK + "decode_requests", WORK + "decode_context_tokens"), 1.0)
ATTENTION_CALLS = {
    "attn_prefill": {"prefill": ONE_PREFILL_TOKEN},
    "attn_prefill_mixed": {"prefill of several requests": TWO_PREFILL_REQUESTS_OF_ONE_TOKEN},
    "attn_decode": {"decode": ONE_DECODE_REQUEST},
    "attn_decode_in_mixed": {"decode beside prefill": {**ONE_DECODE_REQUEST, WORK + "query_tokens": 1.0}},
}
ACTIVE_LOCAL_EXPERTS = WORK + "active_local_experts"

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
# A uniform draw per row of a profiling table. A random split trains the rows
# whose draw is below its fraction.
RANDOM_SPLIT_DRAW = "split.random_draw"

ATTENTION_MODEL_SHAPE = ["n_embd", "n_q_head", "n_kv_head", "block_size"]
MOE_MODEL_SHAPE = ["num_experts", "router_topk", "hidden_dim", "expert_hidden_dim"]
TENSOR_PARALLEL = "num_tensor_parallel_workers"
EXPERT_PARALLEL = "expert_parallel_size"

CURRENT = "current"
LOAD_IMBALANCE = "load_imbalance"
WORK_COUNTS = "work_counts"
WORK_COUNTS_WITH_ACTIVE_EXPERTS = "work_counts_with_active_experts"
# Work counts with one count dropped or split in two.
WORK_COUNTS_WITHOUT_KEY_TOKENS = "work_counts_without_key_tokens"
WORK_COUNTS_WITHOUT_QUERY_KEY_PAIRS = "work_counts_without_query_key_pairs"
WORK_COUNTS_WITH_CACHED_AND_NEW_PAIRS = "work_counts_with_cached_and_new_pairs"
WORK_COUNTS_WITHOUT_PREFILL_TOKENS = "work_counts_without_prefill_tokens"
# Suffix of a work-count set fitted as one model per kernel.
ONE_MODEL = "_one_model"
WORK_COUNTS_ONE_MODEL = WORK_COUNTS + ONE_MODEL
WORK_COUNTS_SHARED_TP = "work_counts_shared_tp"

ATTENTION_KERNEL_WORK = {
    "time_stats.attn_prefill.median": {
        WORK_COUNTS: PREFILL_KERNEL_WORK,
        WORK_COUNTS_WITHOUT_KEY_TOKENS: tuple(
            count for count in PREFILL_KERNEL_WORK if count != WORK + "key_tokens"
        ),
        WORK_COUNTS_WITHOUT_QUERY_KEY_PAIRS: tuple(
            count for count in PREFILL_KERNEL_WORK if count != WORK + "query_key_pairs"
        ),
        WORK_COUNTS_WITH_CACHED_AND_NEW_PAIRS: (
            *(count for count in PREFILL_KERNEL_WORK if count != WORK + "query_key_pairs"),
            QUERY_CACHED_PAIRS,
            QUERY_NEW_PAIRS,
        ),
    },
    "time_stats.attn_decode.median": {
        WORK_COUNTS: DECODE_KERNEL_WORK,
        WORK_COUNTS_WITHOUT_PREFILL_TOKENS: tuple(
            count for count in DECODE_KERNEL_WORK if count != WORK + "query_tokens"
        ),
    },
}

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
    WORK_COUNTS_WITHOUT_KEY_TOKENS: PER_UNIT_TIME_ESTIMATORS,
    WORK_COUNTS_WITHOUT_QUERY_KEY_PAIRS: PER_UNIT_TIME_ESTIMATORS,
    WORK_COUNTS_WITH_CACHED_AND_NEW_PAIRS: PER_UNIT_TIME_ESTIMATORS,
    WORK_COUNTS_WITHOUT_PREFILL_TOKENS: PER_UNIT_TIME_ESTIMATORS,
}
# The work-count sets of attention that are also fitted as one model per kernel.
ONE_MODEL_FEATURE_SETS = (
    WORK_COUNTS,
    WORK_COUNTS_WITHOUT_KEY_TOKENS,
    WORK_COUNTS_WITHOUT_QUERY_KEY_PAIRS,
    WORK_COUNTS_WITH_CACHED_AND_NEW_PAIRS,
    WORK_COUNTS_WITHOUT_PREFILL_TOKENS,
)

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
# Relative size below which a difference between floats counts as none.
RELATIVE_TOLERANCE = float(np.sqrt(np.finfo(float).eps))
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
        return {
            kind: np.array([smallest_call.get(column, 0.0) for column in self.feature_sets[feature_set]])
            for kind, smallest_call in self.calls.items()
        }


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


def random_split_draws(table: pd.DataFrame) -> np.ndarray:
    """One uniform draw per table row, the same on every run."""
    return np.random.RandomState(SPLIT_SEED).rand(len(table))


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
    # A request with q new tokens has q*q pairs with new keys, q*(q+1)/2 of them causal.
    query_new_pairs = 2 * (work.query_key_pairs - work.causal_query_key_pairs) + work.query_tokens
    table = table.join(work.add_prefix(WORK)).assign(
        **{
            RANDOM_SPLIT_DRAW: random_split_draws(table),
            QUERY_CACHED_PAIRS: work.query_key_pairs - query_new_pairs,
            QUERY_NEW_PAIRS: query_new_pairs,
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
                    feature_sets={CURRENT: current_features, **ATTENTION_KERNEL_WORK[target]},
                    size_columns=ATTENTION_KERNEL_SIZES[target],
                    calls=ATTENTION_CALLS[model],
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
    table = table.assign(**{RANDOM_SPLIT_DRAW: random_split_draws(table)})
    cases = []
    for key, group in table.groupby([*MOE_MODEL_SHAPE, TENSOR_PARALLEL, EXPERT_PARALLEL]):
        rows, current_features = select_moe_operator_features(model, group)
        feature_sets = {CURRENT: tuple(current_features)}
        _, features_without_padded_count = select_moe_operator_features(
            model, rows.drop(columns=[NUM_TOKENS_POST_PADDED_COLUMN])
        )
        if features_without_padded_count == list(MOE_LOAD_IMBALANCE_FEATURES):
            feature_sets[LOAD_IMBALANCE] = tuple(features_without_padded_count)
        work = grouped_gemm_lane_work_of_profiling_rows(rows[local_padded_rows_known(rows)])
        feature_sets[WORK_COUNTS] = GROUPED_GEMM_WORK
        feature_sets[WORK_COUNTS_WITH_ACTIVE_EXPERTS] = (*GROUPED_GEMM_WORK, ACTIVE_LOCAL_EXPERTS)
        # The smallest call routes one token, each of its rows to another expert.
        routed_rows = float(key[MOE_MODEL_SHAPE.index("router_topk")])
        block_rows = float(block_size_m_for_tokens(block_size_m_ranges(group), 1))
        domain_routed_rows, local_padded_rows = GROUPED_GEMM_WORK
        if key[-1] == 1:
            calls = {
                "lane with local rows": {
                    domain_routed_rows: routed_rows,
                    local_padded_rows: routed_rows * block_rows,
                    ACTIVE_LOCAL_EXPERTS: routed_rows,
                }
            }
        else:
            # Under expert parallelism a lane runs the grouped GEMM over the routed rows of
            # its domain even when none of them is routed to its own experts.
            calls = {
                "lane with local rows": {
                    domain_routed_rows: routed_rows, local_padded_rows: block_rows, ACTIVE_LOCAL_EXPERTS: 1.0,
                },
                "lane without local rows": {domain_routed_rows: routed_rows},
            }
        cases.append(
            OperatorCase(
                table=table_name,
                setting=f"TP{key[-2]} EP{key[-1]}",
                model=model,
                rows=rows.join(work.add_prefix(WORK)).reset_index(drop=True),
                target=f"time_stats.{model}.median",
                feature_sets=feature_sets,
                size_columns=GROUPED_GEMM_SIZES,
                calls=calls,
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


def midpoint(lowest: np.ndarray, highest: np.ndarray) -> np.ndarray:
    """The mean of each pair of floats.

    The two are halved before they are added only where their sum is above the
    largest float: half of a float below the normal floats is rounded.
    """
    with np.errstate(over="ignore"):
        total = lowest + highest
        return np.where(np.isfinite(total), total / 2, lowest / 2 + highest / 2)


def median(values: np.ndarray) -> float:
    """The median of finite floats: the middle one, or the midpoint of the two middle ones."""
    lower, upper = (len(values) - 1) // 2, len(values) // 2
    values = np.partition(values, [lower, upper])
    return float(midpoint(values[lower], values[upper]))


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
    the best fits as floats do not give a trained row one finite time, when the
    fitted time of the trained rows follows no work count, when a trained row
    has a fitted time of zero, or when the smallest call of a kind the model
    answers has no defined time or a time of zero.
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
        if np.ptp(fitted_time) <= RELATIVE_TOLERANCE * fitted_time.max():
            raise EstimatorUndefined("the fitted time of the trained rows follows no work count")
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
    def fixed_time(self) -> Optional[float]:
        """The time of a call without work, when every best fit gives the same one."""
        time = self.time(np.zeros((1, self._best_fits.shape[1] - 1)))[0]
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


def ratio_forest(
    forest: ForestSetting, features: np.ndarray, measured_time: np.ndarray, fitted_time: np.ndarray
) -> RandomForestRegressor:
    """A forest trained on the ratio of the measured to the fitted time of the trained rows.

    There is none when the ratio of a trained row is above the largest float.
    """
    with np.errstate(over="ignore"):
        ratio = measured_time / fitted_time
    if np.isinf(ratio).any():
        raise EstimatorUndefined(
            f"the ratio of the measured to the fitted time of {int(np.isinf(ratio).sum())} trained rows "
            "is above the largest float"
        )
    return forest.fit(features, ratio)


def blind_predictions(
    estimator: str,
    train_features: np.ndarray,
    train_target: np.ndarray,
    blind_features: np.ndarray,
    forest: ForestSetting,
    calls: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, Optional[float]]:
    """Fitted time of the blind rows, NaN where the estimator determines none, and its fixed time if it has one."""
    if estimator == FOREST:
        return forest.fit(train_features, train_target).predict(blind_features), None
    per_unit_times = PerUnitTimes(train_features, train_target, calls)
    blind_time = per_unit_times.time(blind_features)
    if estimator == PER_UNIT_TIMES_WITH_FOREST_RATIO:
        ratio = ratio_forest(forest, train_features, train_target, per_unit_times.time(train_features))
        blind_time = blind_time * ratio.predict(blind_features)
    return blind_time, per_unit_times.fixed_time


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


def pooled_training_rows(
    cases: Sequence[OperatorCase], scored_split: Split, feature_set: str
) -> tuple[np.ndarray, np.ndarray]:
    """Work counts and measured time one model per kernel trains on to score a case under its split.

    Every case contributes the rows that the split of the scored case trains,
    whether or not the case has a scored split of its own.
    """
    features, target = [], []
    for case in cases:
        rows = case.usable(feature_set) & scored_split.trained_in(case)
        features.append(case.rows.loc[rows, list(case.feature_sets[feature_set])].to_numpy(dtype=float))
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
                exact = exact_measured_time(features[train], case.measured[train], features[blind.of_case])
                for estimator in ESTIMATORS_BY_FEATURE_SET[feature_set]:
                    try:
                        fitted, fixed_time = blind_predictions(
                            estimator, features[train], case.measured[train], features[blind.of_case], forest,
                            case.calls_of(feature_set),
                        )
                    except EstimatorUndefined as undefined:
                        skipped.append(
                            _skip(case.table, f"{feature_set} {estimator}: {undefined}",
                                  case.setting, case.model, split)
                        )
                        continue
                    results += _results(case, split, feature_set, len(columns), estimator, forest,
                                        int(train.sum()), blind, fitted, exact, fixed_time)

    if len(cases) < 2:
        return results, skipped
    for split in dict.fromkeys(split for splits in splits_by_model.values() for split in splits):
        scored_cases = [case for case in cases if split in splits_by_model[case.model]]
        by_size = splits_by_model[scored_cases[0].model][split].size_column is not None
        # A random split gives every scored case the same training rows; a split by size does not.
        for scored_together in ([[case] for case in scored_cases] if by_size else [scored_cases]):
            for feature_set in ONE_MODEL_FEATURE_SETS:
                if feature_set not in scored_together[0].feature_sets:
                    continue
                columns = list(scored_together[0].feature_sets[feature_set])
                blind_features = [
                    case.rows.loc[blind_rows[case.model, split].of_case, columns].to_numpy(dtype=float)
                    for case in scored_together
                ]
                case_ends = np.cumsum([len(features) for features in blind_features])[:-1]
                train_features, train_target = pooled_training_rows(
                    cases, splits_by_model[scored_together[0].model][split], feature_set
                )
                exact = exact_measured_time(train_features, train_target, np.concatenate(blind_features))
                # One model per kernel answers the calls of every model of the kernel.
                calls = {kind: counts for case in cases for kind, counts in case.calls_of(feature_set).items()}
                for estimator in ESTIMATORS_BY_FEATURE_SET[feature_set]:
                    try:
                        fitted, fixed_time = blind_predictions(
                            estimator, train_features, train_target, np.concatenate(blind_features), forest,
                            calls,
                        )
                    except EstimatorUndefined as undefined:
                        skipped += [
                            _skip(case.table, f"{feature_set}{ONE_MODEL} {estimator}: {undefined}",
                                  case.setting, case.model, split)
                            for case in scored_together
                        ]
                        continue
                    for case, case_fitted, case_exact in zip(
                        scored_together, np.split(fitted, case_ends), np.split(exact, case_ends)
                    ):
                        results += _results(
                            case, split, feature_set + ONE_MODEL, len(columns), estimator, forest,
                            len(train_target), blind_rows[case.model, split], case_fitted, case_exact,
                            fixed_time,
                        )
    return results, skipped


def rank_work_scales(case: OperatorCase) -> tuple[Fraction, ...]:
    """Per work count, its units shared across the settings of one table in one unit of the case."""
    shape = case.rows.iloc[0]  # Frontier selects one model shape and one TP/EP setting per case.
    tp = int(shape[TENSOR_PARALLEL])
    if case.kernel == "moe_grouped_gemm":
        hidden = int(shape["hidden_dim"])
        width = int(shape["expert_hidden_dim"]) // tp
        # Elements read/written by the domain's gated activation and expert sum;
        # weight elements per local padded row of the up and down products.
        halves = GATED_UP_PROJECTION_HALVES if shape["use_gated"] else 1
        # The expert sum writes one hidden vector per token, a fraction of one per routed row.
        return ((halves + 1) * width + hidden + Fraction(hidden, int(shape["router_topk"])),
                Fraction((halves + 1) * hidden * width))
    query_heads = int(shape["n_q_head"]) // tp
    kv_heads, _ = resolve_attention_head_partition(int(shape["n_kv_head"]), tp)
    # Head width is constant within the table. Count query/output work and
    # pairs per query head, cache reads per KV head, prefill requests once.
    if case.kernel == "attn_prefill":
        return tuple(map(Fraction, (1, query_heads, kv_heads, query_heads)))
    return tuple(map(Fraction, (query_heads, kv_heads, query_heads)))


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
                    ratio = ratio_forest(forest, setting_features, setting_measured, fit.time(setting_features))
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
                fitted_by_estimator[PER_UNIT_TIMES_WITH_FOREST_RATIO] = time * ratio.predict(blind_features)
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
