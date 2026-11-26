"""Judge a work-count candidate against today's operator models, per table and kernel.

Reads ``run.json``, ``cases.csv``, ``results.csv`` and ``skipped.csv`` of one
run of ``operator_feature_comparison.py`` and applies the acceptance rule of decision
D18 on the ``exact_then_fit`` query path, which answers a blind row as Frontier
answers a query:

- on blind rows inside the trained range, the candidate's median error may be
  at most 0.3 percentage points above that of today's model;
- on blind rows outside the trained range, it must be lower.

The comparison works out a median error in floating point, and a second run
of the same comparison moves a fitted time in its last digits: a forest adds up
its trees in the order their threads finish. D18 does not say how to judge a
difference of two median errors that lies so near a threshold. This script
adds a margin to the candidate's difference and applies each threshold to the
sum as floating point gives it: a group passes inside the range when
``difference + margin <= 0.3`` and outside the range when
``difference + margin < 0``. The sum is rounded like any other, so a difference
whose distance to a threshold equals the margin up to that rounding can fall on
either side. The margin is a policy of this script. It is neither a part of D18
nor a proven bound of the rounding: ``points_of_rounding`` counts the rounded
operations behind the two errors. Against a comparison of the two errors as
they are stored, the margin changes no miss into a pass. It changes a pass
into a miss where the difference is at most 0.3 and the sum is not, inside the
range, and where the difference is below zero and the sum is not, outside it.

Today's model is the forest on the ``current`` feature set, the columns
Frontier's own training code selects for the table. The candidate is the given
work-count set and estimator, fitted as one model per kernel; where a kernel
has one Frontier model, that model's fit is the one model. The shared-TP
candidate (``work_counts_shared_tp``) uses its table-wide fit regardless of the
number of Frontier models.

A unit is one kernel of one table. Its verdict is:

- ``PASS``: every scored group of blind rows passes, every Frontier model of
  every TP/EP setting of the unit is scored, and the unit has blind rows inside
  and outside the range;
- ``FAIL_UNDEFINED``: the candidate has no fit on a scored group, or its fit
  gives some blind rows of the group no time or an error above the largest
  float;
- ``FAIL_DEFINED_MISS``: the candidate has a value everywhere and misses the
  rule on a group;
- ``UNVERIFIED``: nothing fails, but a Frontier model of a setting is not
  scored or the unit lacks blind rows inside or outside the range;
- ``UNSUPPORTED``: the comparison refuses the table, or every TP/EP setting of it.

A family has evidence for a switch only when it has a supported unit and every
supported unit passes. A run that was limited to some settings, Frontier models,
splits or cases of its tables is not judged: a verdict covers whole tables.

Run from the repository root:

    PYTHONPATH=$PWD python tests/comparison/calibration/operator_feature_acceptance.py \
        --run-dir <comparison run> --output-dir <directory> \
        --feature-set work_counts --estimator per_unit_times_with_forest_ratio
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from tests.comparison.calibration import operator_feature_comparison as comparison

KERNELS_OF_FAMILY = {
    "dense_attention": ("attn_prefill", "attn_decode"),
    "grouped_gemm": ("moe_grouped_gemm",),
}
FAMILY_OF_KERNEL = {kernel: family for family, kernels in KERNELS_OF_FAMILY.items() for kernel in kernels}

PERCENT = 100
# Decision D18: the percentage points a candidate may be worse than today's
# model on blind rows inside the trained range.
IN_RANGE_ALLOWANCE_POINTS = 0.3
IN_RANGE_GROUPS = (comparison.REPEATED_SHAPE, comparison.UNSEEN_SHAPE_INSIDE_RANGE)
OUTSIDE_RANGE_GROUPS = (comparison.OUTSIDE_RANGE,)
# Judged by the outside-range rule and reported, but not counted: its rows are
# already counted in outside_range.
REPORTED_GROUPS = (comparison.OUTSIDE_SPLIT_SIZE_RANGE,)

# The relative error of one rounded floating-point operation.
ROUNDING = np.finfo(float).eps / 2
# Operations that round a fitted time or its percentage error once, beside the
# sums over trained rows, trees and terms: a trained time over its per-unit
# time, times its weight in a tree; the division of the mean of a leaf and of
# the mean over the trees; that mean times a per-unit time; the fitted time
# minus the measured one, over the measured one, times 100; the mean of the two
# middle errors of a group.
OPERATIONS_ROUNDED_ONCE = 9

PASS = "PASS"
MISS_IN_RANGE = "MISS_IN_RANGE"
MISS_OUTSIDE_RANGE = "MISS_OUTSIDE_RANGE"
UNDEFINED = "UNDEFINED"

FAIL_UNDEFINED = "FAIL_UNDEFINED"
FAIL_DEFINED_MISS = "FAIL_DEFINED_MISS"
UNVERIFIED = "UNVERIFIED"
UNSUPPORTED = "UNSUPPORTED"
VERDICTS = (PASS, FAIL_UNDEFINED, FAIL_DEFINED_MISS, UNVERIFIED, UNSUPPORTED)

EVERY_SUPPORTED_UNIT_PASSES = "EVERY_SUPPORTED_UNIT_PASSES"
A_SUPPORTED_UNIT_DOES_NOT_PASS = "A_SUPPORTED_UNIT_DOES_NOT_PASS"
NO_SUPPORTED_UNIT = "NO_SUPPORTED_UNIT"

CASE = ["table", "setting", "kernel", "model"]
CASE_SPLIT = ["table", "setting", "model", "split"]
ERRORS = ["median_ape_percent", "median_absolute_error_us"]


@dataclass(frozen=True)
class ComparisonRun:
    """The tables of a run, its compared cases, its results on the Frontier query path, and what it skipped.

    ``most_trees`` is the most trees one of its forests has.
    """

    tables: tuple[str, ...]
    most_trees: int
    cases: pd.DataFrame
    results: pd.DataFrame
    skipped: pd.DataFrame


def load_run(run_dir: Path) -> ComparisonRun:
    manifest = json.loads((run_dir / "run.json").read_text())
    limits = {
        name: manifest["arguments"][name]
        for name, whole_table in comparison.WHOLE_TABLE_ARGUMENTS.items()
        if manifest["arguments"][name] != whole_table
    }
    if limits:
        raise ValueError(f"the run compared a part of its tables, limited by {limits}; a verdict covers whole tables")
    # The default reader of pandas gives some numbers the float beside the one the file holds.
    results = pd.read_csv(run_dir / "results.csv", float_precision="round_trip")
    forest = comparison.ForestSetting.of_arguments(
        manifest["arguments"]["fixed_forest"], manifest["arguments"]["forest_threads"]
    )
    return ComparisonRun(
        tables=tuple(manifest["tables"]),
        most_trees=forest.most_trees,
        cases=pd.read_csv(run_dir / "cases.csv"),
        results=results[results.query_path == comparison.EXACT_THEN_FIT],
        skipped=pd.read_csv(run_dir / "skipped.csv", keep_default_na=False),
    )


def points_of_rounding(judged: pd.DataFrame, most_trees: int) -> pd.Series:
    """The margin added to the difference of the two median errors of a group, in percentage points.

    It estimates how far rounding moves that difference from a count of the
    rounded operations; it is not a bound proven for the libraries that do the
    arithmetic. A forest's fitted time is a mean over its trees of means over trained rows.
    The D8 estimator divides each trained time by a per-unit time and
    multiplies the forest's mean by one; a per-unit time adds up its terms and
    is the mean of the lowest and the highest best fit. Each row, tree and term
    added rounds once. A fitted time that moves by a share of itself moves its
    percentage error, and the median error of its group, by at most that share
    of 100 plus the error.
    """
    # The fixed time and a time per feature of the candidate.
    terms = judged.feature_count + 1
    operations = (
        judged[["train_rows", "train_rows_candidate"]].max(axis=1)
        + most_trees
        + 2 * (terms + 1)
        + OPERATIONS_ROUNDED_ONCE
    )
    largest_error = judged[["median_ape_percent", "median_ape_percent_candidate"]].max(axis=1)
    # Today's fitted times and the candidate's round separately.
    return 2 * operations * ROUNDING * (PERCENT + largest_error)


def judged_groups(run: ComparisonRun, feature_set: str, estimator: str) -> pd.DataFrame:
    """One row per case, split and group of blind rows that today's model is scored on."""
    if feature_set == comparison.WORK_COUNTS_SHARED_TP:
        cases = run.cases[CASE].assign(candidate_feature_set=feature_set)
    else:
        models_of_kernel = run.cases.groupby(["table", "setting", "kernel"]).model.transform("nunique")
        cases = run.cases[CASE].assign(
            candidate_feature_set=np.where(models_of_kernel > 1, feature_set + comparison.ONE_MODEL, feature_set)
        )
    results = run.results
    today = results[
        (results.feature_set == comparison.CURRENT)
        & (results.estimator == comparison.FOREST)
        & results.blind_group.isin((*IN_RANGE_GROUPS, *OUTSIDE_RANGE_GROUPS, *REPORTED_GROUPS))
    ]
    judged = today[[*CASE, "split", "blind_group", "train_rows", "blind_rows", "blind_shapes", *ERRORS]].merge(
        cases, on=CASE, how="left", validate="many_to_one"
    )
    if judged.candidate_feature_set.isna().any():
        raise ValueError("results.csv scores a case that cases.csv does not list")
    without_todays_error = judged[judged.median_ape_percent.isna()]
    if len(without_todays_error):
        raise ValueError(
            f"today's model has no error on {len(without_todays_error)} scored groups, "
            f"the first: {without_todays_error.iloc[0][[*CASE, 'split', 'blind_group']].to_dict()}"
        )

    candidate = results[results.estimator == estimator].rename(columns={"feature_set": "candidate_feature_set"})
    judged = judged.merge(
        candidate[
            [*CASE, "split", "blind_group", "candidate_feature_set", "feature_count", "train_rows",
             "undetermined_rows", *ERRORS]
        ],
        on=[*CASE, "split", "blind_group", "candidate_feature_set"],
        how="left",
        suffixes=("", "_candidate"),
        validate="one_to_one",
    )
    # The comparison writes "<feature set> <estimator>: <reason>" where an estimator has no value.
    without_value_reason = run.skipped.reason.str.extract(
        rf"^(?P<candidate_feature_set>\S+) {re.escape(estimator)}: (?P<undefined_reason>.*)$"
    )
    judged = judged.merge(
        run.skipped[CASE_SPLIT].join(without_value_reason).dropna(),
        on=[*CASE_SPLIT, "candidate_feature_set"],
        how="left",
        validate="many_to_one",
    )
    # An accepted fit gives no time to a blind row that its trained rows do not determine. The comparison
    # counts with these rows one whose fitted time or error is above the largest float.
    undetermined = judged.undetermined_rows.fillna(0).astype(int)
    judged.loc[undetermined > 0, "undefined_reason"] = (
        "the trained rows do not determine the time of " + undetermined.astype(str) + " blind rows"
    )

    without_value = judged.median_ape_percent_candidate.isna()
    unexplained = judged[without_value & judged.undefined_reason.isna()]
    if len(unexplained):
        raise ValueError(
            f"{len(unexplained)} scored groups have neither a candidate result nor a skip reason, "
            f"the first: {unexplained.iloc[0][[*CASE, 'split', 'candidate_feature_set']].to_dict()}"
        )
    difference = judged.median_ape_percent_candidate - judged.median_ape_percent
    highest_difference = difference + points_of_rounding(judged, run.most_trees)
    in_range = judged.blind_group.isin(IN_RANGE_GROUPS)
    judged["difference_points"] = difference
    judged["status"] = np.select(
        [
            without_value,
            in_range & (highest_difference <= IN_RANGE_ALLOWANCE_POINTS),
            in_range,
            highest_difference < 0,
        ],
        [UNDEFINED, PASS, MISS_IN_RANGE, PASS],
        default=MISS_OUTSIDE_RANGE,
    )
    judged["counted"] = ~judged.blind_group.isin(REPORTED_GROUPS)
    return judged


def kernels_of_refused_table(table: str) -> tuple[str, ...]:
    family = "dense_attention" if Path(table).name.startswith("attention") else "grouped_gemm"
    return KERNELS_OF_FAMILY[family]


def _verdict(counted: pd.DataFrame, cases: pd.DataFrame) -> tuple[str, str]:
    if (counted.status == UNDEFINED).any():
        return FAIL_UNDEFINED, ""
    if counted.status.isin((MISS_IN_RANGE, MISS_OUTSIDE_RANGE)).any():
        return FAIL_DEFINED_MISS, ""
    scored = set(zip(counted.setting, counted.model))
    missing = [
        f"{setting} {model} is not scored"
        for setting, model in zip(cases.setting, cases.model)
        if (setting, model) not in scored
    ]
    if not counted.blind_group.isin(IN_RANGE_GROUPS).any():
        missing.append("no blind rows inside the trained range")
    if not counted.blind_group.isin(OUTSIDE_RANGE_GROUPS).any():
        missing.append("no blind rows outside the trained range")
    return (UNVERIFIED, "; ".join(missing)) if missing else (PASS, "")


def unit_verdicts(run: ComparisonRun, judged: pd.DataFrame) -> pd.DataFrame:
    """The verdict of every kernel of every table of the run."""
    counted = judged[judged.counted]
    # The comparison refuses a table or one of its settings with a row that names no split.
    refusals = run.skipped[run.skipped.split == ""]
    refused_settings = refusals[refusals.setting != ""].groupby("table").size()
    without_cases = refusals[~refusals.table.isin(run.cases.table)]
    neither = sorted(set(run.tables) - set(run.cases.table) - set(without_cases.table))
    if neither:
        raise ValueError(
            f"the run neither compared nor refused {len(neither)} of its tables, the first: {neither[0]}; "
            "a run that has not ended lacks its last tables"
        )
    units = []
    for (table, kernel), cases in run.cases.groupby(["table", "kernel"]):
        of_unit = counted[(counted.table == table) & (counted.kernel == kernel)]
        verdict, reason = _verdict(of_unit, cases)
        units.append(
            dict(
                family=FAMILY_OF_KERNEL[kernel], table=table, kernel=kernel, verdict=verdict, reason=reason,
                cases=len(cases), scored_cases=of_unit.groupby(["setting", "model"]).ngroups,
                in_range_groups=int(of_unit.blind_group.isin(IN_RANGE_GROUPS).sum()),
                outside_range_groups=int(of_unit.blind_group.isin(OUTSIDE_RANGE_GROUPS).sum()),
                undefined=int((of_unit.status == UNDEFINED).sum()),
                miss_in_range=int((of_unit.status == MISS_IN_RANGE).sum()),
                miss_outside_range=int((of_unit.status == MISS_OUTSIDE_RANGE).sum()),
                refused_settings=int(refused_settings.get(table, 0)),
            )
        )
    for table, of_table in without_cases.groupby("table"):
        reason = "; ".join(of_table.reason.unique())
        for kernel in kernels_of_refused_table(table):
            units.append(
                dict(
                    family=FAMILY_OF_KERNEL[kernel], table=table, kernel=kernel, verdict=UNSUPPORTED,
                    reason=reason, cases=0, scored_cases=0, in_range_groups=0, outside_range_groups=0,
                    undefined=0, miss_in_range=0, miss_outside_range=0,
                    refused_settings=int(refused_settings.get(table, 0)),
                )
            )
    return pd.DataFrame(units).sort_values(["family", "table", "kernel"], ignore_index=True)


def family_summary(units: pd.DataFrame) -> pd.DataFrame:
    """Units per verdict, and whether the units that the comparison supports give evidence for a switch."""
    summary = (
        units.groupby("family").verdict.value_counts().unstack(fill_value=0).reindex(columns=VERDICTS, fill_value=0)
    )
    summary.insert(0, "units", summary.sum(axis=1))
    summary.insert(1, "supported_units", summary.units - summary[UNSUPPORTED])
    summary["switch_evidence"] = np.select(
        [summary.supported_units == 0, summary[PASS] == summary.supported_units],
        [NO_SUPPORTED_UNIT, EVERY_SUPPORTED_UNIT_PASSES],
        default=A_SUPPORTED_UNIT_DOES_NOT_PASS,
    )
    return summary.reset_index()


def group_medians(judged: pd.DataFrame) -> pd.DataFrame:
    """Per kernel, kind of split and group of blind rows: the medians over the case-splits with a value."""
    judged = judged.assign(split_kind=judged.split.str.split(":").str[0])
    rows = []
    for (kernel, split_kind, blind_group), group in judged.groupby(["kernel", "split_kind", "blind_group"]):
        defined = group[group.status != UNDEFINED]
        rows.append(
            dict(
                kernel=kernel, split_kind=split_kind, blind_group=blind_group, case_splits=len(group),
                undefined=len(group) - len(defined),
                passing=int((defined.status == PASS).sum()),
                today_median_ape_percent=defined.median_ape_percent.median(),
                candidate_median_ape_percent=defined.median_ape_percent_candidate.median(),
                today_median_absolute_error_us=defined.median_absolute_error_us.median(),
                candidate_median_absolute_error_us=defined.median_absolute_error_us_candidate.median(),
                largest_increase_points=defined.difference_points.max(),
            )
        )
    return pd.DataFrame(rows)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="output directory of one operator_feature_comparison.py run")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="new directory for judged_groups.csv, units.csv, families.csv and group_medians.csv")
    parser.add_argument("--feature-set", required=True,
                        help="the candidate's work-count set: work_counts or work_counts_shared_tp")
    parser.add_argument("--estimator", required=True, choices=comparison.WORK_COUNT_ESTIMATORS)
    arguments = parser.parse_args(argv)

    run = load_run(arguments.run_dir)
    judged = judged_groups(run, arguments.feature_set, arguments.estimator)
    units = unit_verdicts(run, judged)
    families = family_summary(units)
    arguments.output_dir.mkdir(parents=True, exist_ok=False)
    judged.to_csv(arguments.output_dir / "judged_groups.csv", index=False)
    units.to_csv(arguments.output_dir / "units.csv", index=False)
    families.to_csv(arguments.output_dir / "families.csv", index=False)
    group_medians(judged).to_csv(arguments.output_dir / "group_medians.csv", index=False)
    print(families.to_string(index=False))


if __name__ == "__main__":
    main()
