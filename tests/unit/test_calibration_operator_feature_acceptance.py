"""Operator feature acceptance: today's model, the candidate of a kernel, and the verdict of a unit."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from frontier.config import RandomForrestExecutionTimePredictorConfig
from tests.comparison.calibration import operator_feature_acceptance as acceptance
from tests.comparison.calibration import operator_feature_comparison as comparison

COMPUTE_ROOT = Path(__file__).resolve().parents[2] / "data/profiling/vllm/v0.10.2/compute"
ATTENTION_TABLE = "h800/model/attention.csv"
MOE_TABLE = "h200/Qwen3-30B-A3B-tiny/moe_kernel_only.csv"
D8 = comparison.PER_UNIT_TIMES_WITH_FOREST_RATIO
TODAY = (comparison.CURRENT, comparison.FOREST)
CANDIDATE = (comparison.WORK_COUNTS, D8)
ONE_MODEL_CANDIDATE = (comparison.WORK_COUNTS_ONE_MODEL, D8)
INSIDE = comparison.UNSEEN_SHAPE_INSIDE_RANGE
OUTSIDE = comparison.OUTSIDE_RANGE

PREFILL = (ATTENTION_TABLE, "TP1", "attn_prefill", "attn_prefill")
PREFILL_MIXED = (ATTENTION_TABLE, "TP1", "attn_prefill", "attn_prefill_mixed")
DECODE = (ATTENTION_TABLE, "TP1", "attn_decode", "attn_decode")
GROUPED_GEMM = (MOE_TABLE, "TP1 EP2", "moe_grouped_gemm", "moe_grouped_gemm")
# Of every result of a run built here: the trees of its forest, its trained rows and its features.
TREES, TRAIN_ROWS, FEATURES = 250, 697, 2


def small_forest():
    return comparison.ForestSetting(
        predictor_config=RandomForrestExecutionTimePredictorConfig(),
        fixed_parameters=(20, 8, 2),
        threads=1,
    )


def run_of(cases, results, skipped=(), tables=None, train_rows=TRAIN_ROWS):
    """A comparison run from (case, split, (feature set, estimator), blind group, median error) results.

    A result with a sixth entry has that many blind rows without a time and no error.
    """
    if tables is None:
        tables = {case[0] for case in cases} | {case[0] for case, _, _ in skipped}
    return acceptance.ComparisonRun(
        tables=tuple(sorted(tables)),
        most_trees=TREES,
        cases=pd.DataFrame(cases, columns=acceptance.CASE),
        results=pd.DataFrame(
            [
                (*case, split, feature_set, FEATURES, estimator, blind_group, train_rows, 10, 10,
                 sum(undetermined_rows), error, error)
                for case, split, (feature_set, estimator), blind_group, error, *undetermined_rows in results
            ],
            columns=[
                *acceptance.CASE, "split", "feature_set", "feature_count", "estimator", "blind_group", "train_rows",
                "blind_rows", "blind_shapes", "undetermined_rows", *acceptance.ERRORS,
            ],
        ),
        skipped=pd.DataFrame(
            [
                dict(table=case[0], setting=case[1], model=case[3], split=split, reason=reason)
                for case, split, reason in skipped
            ],
            columns=["table", "setting", "model", "split", "reason"],
        ),
    )


def judged(run):
    groups = acceptance.judged_groups(run, comparison.WORK_COUNTS, D8)
    return groups, acceptance.unit_verdicts(run, groups)


def verdict_of(units, table, kernel):
    unit = units[(units.table == table) & (units.kernel == kernel)]
    assert len(unit) == 1
    return unit.verdict.iloc[0], unit.reason.iloc[0]


def scored_in_both_ranges(case, feature_set_and_estimator, inside_error, outside_error):
    return [
        (case, "random_80", feature_set_and_estimator, INSIDE, inside_error),
        (case, "small_to_large:num_tokens", feature_set_and_estimator, OUTSIDE, outside_error),
    ]


def test_todays_grouped_gemm_model_is_the_forest_on_the_features_frontier_trains_on():
    # Round 3, h200 Qwen3-30B-A3B-tiny kernel-only table, TP1 EP2, random_20, outside the trained range.
    load_imbalance = (comparison.LOAD_IMBALANCE, comparison.FOREST)
    run = run_of(
        [GROUPED_GEMM],
        [
            (GROUPED_GEMM, "random_20", TODAY, OUTSIDE, 3.80151860688749),
            (GROUPED_GEMM, "random_20", load_imbalance, OUTSIDE, 8.781317653620636),
            (GROUPED_GEMM, "random_20", CANDIDATE, OUTSIDE, 6.01375961937857),
        ],
    )

    groups, units = judged(run)

    assert len(groups) == 1
    assert groups.status.iloc[0] == acceptance.MISS_OUTSIDE_RANGE
    assert groups.difference_points.iloc[0] == pytest.approx(6.01375961937857 - 3.80151860688749)
    assert verdict_of(units, MOE_TABLE, "moe_grouped_gemm") == (acceptance.FAIL_DEFINED_MISS, "")


@pytest.mark.parametrize(
    "blind_group, today, candidate, status",
    [
        (INSIDE, 2.0, 2.29, acceptance.PASS),
        (INSIDE, 2.0, 2.31, acceptance.MISS_IN_RANGE),
        (comparison.REPEATED_SHAPE, 2.0, 2.31, acceptance.MISS_IN_RANGE),
        (OUTSIDE, 2.0, 1.99, acceptance.PASS),
        (OUTSIDE, 2.0, 2.0, acceptance.MISS_OUTSIDE_RANGE),
        # Round 8 against round 7, h200 Qwen3-235B-A22B attention.csv, TP8 prefill, forest on work counts:
        # the two medians agree to their last digits, and a second run moved one of them.
        (OUTSIDE, 4.53939804658303636, 4.53939804658301593, acceptance.MISS_OUTSIDE_RANGE),
        (OUTSIDE, 4.53939804658301593, 4.53939804658303636, acceptance.MISS_OUTSIDE_RANGE),
        # Within the margin of the allowance, on either side of it: a miss.
        (INSIDE, 2.0, 2.3, acceptance.MISS_IN_RANGE),
        (INSIDE, 2.0, 2.3 - 1e-11, acceptance.MISS_IN_RANGE),
        (INSIDE, 2.0, 2.3 + 1e-11, acceptance.MISS_IN_RANGE),
        # A measured 1 ms that today's model answers with 0.96875 ms, 3.125 % off. A candidate that
        # answers 1.03125 ms less 2**-27 ms is 7.5e-7 points lower, one that answers 1.03425 ms plus
        # 2**-27 ms is 0.3 points and 7.5e-7 points higher: these are other times, not rounding.
        (OUTSIDE, 3.125, 100 * (1.03125 - 2**-27 - 1), acceptance.PASS),
        (INSIDE, 3.125, 100 * (1.03425 + 2**-27 - 1), acceptance.MISS_IN_RANGE),
    ],
)
def test_a_group_passes_within_the_allowance_inside_the_range_and_only_when_lower_outside(
    blind_group, today, candidate, status
):
    run = run_of(
        [GROUPED_GEMM],
        [
            (GROUPED_GEMM, "random_80", TODAY, blind_group, today),
            (GROUPED_GEMM, "random_80", CANDIDATE, blind_group, candidate),
        ],
    )

    groups, _ = judged(run)

    assert groups.status.tolist() == [status]


@pytest.mark.parametrize("train_rows", [25, 8028, 200_000])
def test_an_error_above_the_allowance_is_a_miss_however_many_rows_are_trained(train_rows):
    # Review round 7: today's model answers a measured 1 ms exactly, the candidate with
    # 275702540665 / 274877906944 ms, which is 0.3 points and 6.1e-11 points worse.
    run = run_of(
        [GROUPED_GEMM],
        [
            (GROUPED_GEMM, "random_80", TODAY, comparison.REPEATED_SHAPE, 0.0),
            (GROUPED_GEMM, "random_80", CANDIDATE, comparison.REPEATED_SHAPE,
             100 * (275702540665 / 274877906944 - 1)),
        ],
        train_rows=train_rows,
    )

    groups, _ = judged(run)

    assert groups.difference_points.iloc[0] > acceptance.IN_RANGE_ALLOWANCE_POINTS
    assert groups.status.tolist() == [acceptance.MISS_IN_RANGE]


def test_a_kernel_is_judged_on_its_one_model_and_a_kernel_with_one_frontier_model_on_that_models_fit():
    run = run_of(
        [PREFILL, PREFILL_MIXED, DECODE],
        [
            *scored_in_both_ranges(PREFILL, TODAY, 2.0, 9.0),
            *scored_in_both_ranges(PREFILL, CANDIDATE, 9.0, 9.0),
            *scored_in_both_ranges(PREFILL, ONE_MODEL_CANDIDATE, 2.1, 5.0),
            *scored_in_both_ranges(PREFILL_MIXED, TODAY, 2.0, 9.0),
            *scored_in_both_ranges(PREFILL_MIXED, CANDIDATE, 9.0, 9.0),
            *scored_in_both_ranges(PREFILL_MIXED, ONE_MODEL_CANDIDATE, 2.2, 6.0),
            # The comparison fits no separate model per kernel where the kernel has one Frontier model.
            *scored_in_both_ranges(DECODE, TODAY, 4.3431, 4.3431),
            *scored_in_both_ranges(DECODE, CANDIDATE, 4.5, 6.3895),
        ],
    )

    groups, units = judged(run)

    assert groups[groups.kernel == "attn_prefill"].candidate_feature_set.unique().tolist() == [
        comparison.WORK_COUNTS_ONE_MODEL
    ]
    assert groups[groups.kernel == "attn_decode"].candidate_feature_set.unique().tolist() == [
        comparison.WORK_COUNTS
    ]
    assert verdict_of(units, ATTENTION_TABLE, "attn_prefill") == (acceptance.PASS, "")
    # A value that does not improve outside the range is a miss, not an undefined candidate.
    assert verdict_of(units, ATTENTION_TABLE, "attn_decode") == (acceptance.FAIL_DEFINED_MISS, "")
    decode = units[units.kernel == "attn_decode"].iloc[0]
    assert (decode.undefined, decode.miss_in_range, decode.miss_outside_range) == (0, 0, 1)


def test_a_candidate_without_a_value_is_undefined_only_with_its_own_skip_reason():
    results = [
        *scored_in_both_ranges(GROUPED_GEMM, TODAY, 2.0, 9.0),
        (GROUPED_GEMM, "random_80", CANDIDATE, INSIDE, 2.0),
    ]
    reason = "the trained rows do not determine the time of the smallest lane with local rows call"
    split = "small_to_large:num_tokens"

    groups, units = judged(
        run_of([GROUPED_GEMM], results, [(GROUPED_GEMM, split, f"{comparison.WORK_COUNTS} {D8}: {reason}")])
    )

    undefined = groups[groups.split == split].iloc[0]
    assert (undefined.status, undefined.undefined_reason) == (acceptance.UNDEFINED, reason)
    assert verdict_of(units, MOE_TABLE, "moe_grouped_gemm") == (acceptance.FAIL_UNDEFINED, "")

    other_estimator = f"{comparison.WORK_COUNTS} {comparison.PER_UNIT_TIMES}: {reason}"
    with pytest.raises(ValueError, match="neither a candidate result nor a skip reason"):
        judged(run_of([GROUPED_GEMM], results, [(GROUPED_GEMM, split, other_estimator)]))


def test_a_unit_scored_on_one_side_of_the_range_or_not_on_every_model_is_unverified():
    inside_only = run_of(
        [GROUPED_GEMM],
        [(GROUPED_GEMM, "random_80", TODAY, INSIDE, 2.0), (GROUPED_GEMM, "random_80", CANDIDATE, INSIDE, 1.0)],
    )
    assert verdict_of(judged(inside_only)[1], MOE_TABLE, "moe_grouped_gemm") == (
        acceptance.UNVERIFIED, "no blind rows outside the trained range",
    )

    outside_only = run_of(
        [GROUPED_GEMM],
        [(GROUPED_GEMM, "random_80", TODAY, OUTSIDE, 2.0), (GROUPED_GEMM, "random_80", CANDIDATE, OUTSIDE, 1.0)],
    )
    assert verdict_of(judged(outside_only)[1], MOE_TABLE, "moe_grouped_gemm") == (
        acceptance.UNVERIFIED, "no blind rows inside the trained range",
    )

    one_model_not_scored = run_of(
        [PREFILL, PREFILL_MIXED],
        [
            *scored_in_both_ranges(PREFILL, TODAY, 2.0, 9.0),
            *scored_in_both_ranges(PREFILL, ONE_MODEL_CANDIDATE, 2.0, 5.0),
        ],
        [(PREFILL_MIXED, "random_80", "no blind rows that every feature set describes")],
    )
    assert verdict_of(judged(one_model_not_scored)[1], ATTENTION_TABLE, "attn_prefill") == (
        acceptance.UNVERIFIED, "TP1 attn_prefill_mixed is not scored",
    )

    not_scored_at_all = run_of([GROUPED_GEMM], [])
    assert verdict_of(judged(not_scored_at_all)[1], MOE_TABLE, "moe_grouped_gemm")[0] == acceptance.UNVERIFIED


def test_a_model_scored_at_one_setting_does_not_cover_the_same_model_at_another_setting():
    # Round 6, h800 Phi-tiny-MoE-instruct attention_combined.csv: four TP sizes, TP1 without a scored split.
    prefill_of = {
        setting: (ATTENTION_TABLE, setting, "attn_prefill", "attn_prefill") for setting in ("TP1", "TP2", "TP4", "TP8")
    }
    scored = [prefill_of[setting] for setting in ("TP2", "TP4", "TP8")]
    run = run_of(
        list(prefill_of.values()),
        [
            row
            for case in scored
            for candidate in (TODAY, CANDIDATE)
            for row in scored_in_both_ranges(case, candidate, 2.0, 9.0 if candidate == TODAY else 5.0)
        ],
        [(prefill_of["TP1"], "random_80", "no blind rows that every feature set describes")],
    )

    _, units = judged(run)

    assert verdict_of(units, ATTENTION_TABLE, "attn_prefill") == (
        acceptance.UNVERIFIED, "TP1 attn_prefill is not scored",
    )
    unit = units.iloc[0]
    assert (unit.cases, unit.scored_cases) == (4, 3)


def test_blind_rows_without_a_time_leave_their_group_undefined_and_the_other_groups_judged():
    repeated = comparison.REPEATED_SHAPE
    run = run_of(
        [GROUPED_GEMM],
        [
            (GROUPED_GEMM, "random_80", TODAY, repeated, 2.0), (GROUPED_GEMM, "random_80", CANDIDATE, repeated, 2.0),
            (GROUPED_GEMM, "random_80", TODAY, INSIDE, 2.0), (GROUPED_GEMM, "random_80", CANDIDATE, INSIDE, 4.0),
            (GROUPED_GEMM, "random_80", TODAY, OUTSIDE, 9.0), (GROUPED_GEMM, "random_80", CANDIDATE, OUTSIDE, None, 3),
        ],
    )

    groups, units = judged(run)

    status = groups.set_index("blind_group").status
    assert status.to_dict() == {
        repeated: acceptance.PASS, INSIDE: acceptance.MISS_IN_RANGE, OUTSIDE: acceptance.UNDEFINED,
    }
    reasons = groups.set_index("blind_group").undefined_reason
    assert reasons[OUTSIDE] == "the trained rows do not determine the time of 3 blind rows"
    assert reasons[[repeated, INSIDE]].isna().all()
    assert verdict_of(units, MOE_TABLE, "moe_grouped_gemm") == (acceptance.FAIL_UNDEFINED, "")
    unit = units.iloc[0]
    assert (unit.undefined, unit.miss_in_range, unit.miss_outside_range) == (1, 1, 0)


def test_an_error_of_todays_model_near_the_largest_float_is_judged():
    # Twice this error is above the largest float.
    run = run_of(
        [GROUPED_GEMM],
        [(GROUPED_GEMM, "random_80", TODAY, INSIDE, 100 * 2.0**1017), (GROUPED_GEMM, "random_80", CANDIDATE, INSIDE, 0.0)],
    )

    groups, _ = judged(run)

    assert groups.status.tolist() == [acceptance.PASS]


def test_a_group_without_an_error_of_todays_model_is_not_judged():
    run = run_of(
        [GROUPED_GEMM],
        [
            (GROUPED_GEMM, "random_80", TODAY, INSIDE, 2.0), (GROUPED_GEMM, "random_80", CANDIDATE, INSIDE, 2.0),
            (GROUPED_GEMM, "random_80", TODAY, OUTSIDE, None, 1), (GROUPED_GEMM, "random_80", CANDIDATE, OUTSIDE, 1.0),
        ],
    )

    with pytest.raises(ValueError, match=f"today's model has no error on 1 scored groups, .*'blind_group': '{OUTSIDE}'"):
        judged(run)


def test_a_family_without_a_supported_unit_gives_no_evidence_for_a_switch():
    # A run of only a800 qwen3-a3b-30b-moe moe.csv, which the comparison refuses.
    refused_moe = "a800/qwen3-a3b-30b-moe/moe.csv"
    run = run_of(
        [], [], [((refused_moe, "", "", "moe_grouped_gemm"), "", "the table does not record the padded count")]
    )

    _, units = judged(run)

    families = acceptance.family_summary(units).set_index("family")
    counts = ["units", "supported_units", acceptance.PASS, acceptance.UNSUPPORTED]
    assert families.loc["grouped_gemm", counts].tolist() == [1, 0, 0, 1]
    assert families.loc["grouped_gemm", "switch_evidence"] == acceptance.NO_SUPPORTED_UNIT


def test_the_blind_sizes_of_the_split_are_reported_and_not_counted_a_second_time():
    split = "every_other:num_tokens"
    split_size = comparison.OUTSIDE_SPLIT_SIZE_RANGE
    run = run_of(
        [GROUPED_GEMM],
        [
            (GROUPED_GEMM, split, TODAY, INSIDE, 2.0), (GROUPED_GEMM, split, CANDIDATE, INSIDE, 2.0),
            (GROUPED_GEMM, split, TODAY, OUTSIDE, 9.0), (GROUPED_GEMM, split, CANDIDATE, OUTSIDE, 5.0),
            (GROUPED_GEMM, split, TODAY, split_size, 4.0), (GROUPED_GEMM, split, CANDIDATE, split_size, 6.0),
        ],
    )

    groups, units = judged(run)

    reported = groups[groups.blind_group == split_size].iloc[0]
    assert (reported.status, bool(reported.counted)) == (acceptance.MISS_OUTSIDE_RANGE, False)
    unit = units.iloc[0]
    assert (unit.verdict, unit.outside_range_groups, unit.miss_outside_range) == (acceptance.PASS, 1, 0)
    medians = acceptance.group_medians(groups).set_index("blind_group")
    assert medians.loc[split_size, "largest_increase_points"] == pytest.approx(2.0)
    assert medians.loc[OUTSIDE, "passing"] == 1


def test_a_refused_table_is_unsupported_and_a_family_has_switch_evidence_only_when_every_supported_unit_passes():
    refused_attention = "h800/other/attention_kernel_only.csv"
    every_setting_refused = "rtx_pro_6000/model/attention_mixed.csv"
    refused_moe = "a800/model/moe.csv"
    run = run_of(
        [GROUPED_GEMM, PREFILL],
        [
            *scored_in_both_ranges(GROUPED_GEMM, TODAY, 2.0, 9.0),
            *scored_in_both_ranges(GROUPED_GEMM, CANDIDATE, 2.0, 5.0),
            *scored_in_both_ranges(PREFILL, TODAY, 2.0, 9.0),
            *scored_in_both_ranges(PREFILL, CANDIDATE, 2.0, 9.5),
        ],
        [
            ((refused_attention, "", "", ""), "", "the table has no measurement_type column"),
            ((refused_moe, "", "", "moe_grouped_gemm"), "", "the table does not record the padded count"),
            ((ATTENTION_TABLE, "TP8", "", ""), "", "No standard decode rows found"),
            ((every_setting_refused, "TP1", "", ""), "", "No standard prefill rows found"),
            ((every_setting_refused, "TP2", "", ""), "", "No standard prefill rows found"),
        ],
    )

    _, units = judged(run)

    of_refused_settings = units[units.table == every_setting_refused]
    assert of_refused_settings.kernel.tolist() == ["attn_decode", "attn_prefill"]
    assert of_refused_settings.verdict.tolist() == [acceptance.UNSUPPORTED] * 2
    assert of_refused_settings.reason.tolist() == ["No standard prefill rows found"] * 2
    assert of_refused_settings.refused_settings.tolist() == [2, 2]

    assert verdict_of(units, refused_attention, "attn_prefill")[0] == acceptance.UNSUPPORTED
    assert verdict_of(units, refused_attention, "attn_decode")[0] == acceptance.UNSUPPORTED
    assert verdict_of(units, refused_moe, "moe_grouped_gemm") == (
        acceptance.UNSUPPORTED, "the table does not record the padded count",
    )
    assert units[units.table == ATTENTION_TABLE].refused_settings.tolist() == [1]
    families = acceptance.family_summary(units).set_index("family")
    counts = ["units", "supported_units", acceptance.PASS, acceptance.UNSUPPORTED]
    assert families.loc["grouped_gemm", counts].tolist() == [2, 1, 1, 1]
    assert families.loc["grouped_gemm", "switch_evidence"] == acceptance.EVERY_SUPPORTED_UNIT_PASSES
    assert families.loc["dense_attention", ["units", acceptance.FAIL_DEFINED_MISS, acceptance.UNSUPPORTED]].tolist() == [
        5, 1, 4,
    ]
    assert families.loc["dense_attention", "switch_evidence"] == acceptance.A_SUPPORTED_UNIT_DOES_NOT_PASS


def test_a_run_that_lacks_one_of_its_tables_is_not_judged():
    run = run_of(
        [GROUPED_GEMM],
        [*scored_in_both_ranges(GROUPED_GEMM, TODAY, 2.0, 9.0), *scored_in_both_ranges(GROUPED_GEMM, CANDIDATE, 2.0, 5.0)],
        tables=[MOE_TABLE, ATTENTION_TABLE],
    )

    with pytest.raises(ValueError, match=f"neither compared nor refused 1 of its tables, the first: {ATTENTION_TABLE}"):
        judged(run)


def compare_moe_table(run_dir, *limits):
    comparison.main([
        "--compute-root", str(COMPUTE_ROOT), "--output-dir", str(run_dir), "--tables", MOE_TABLE,
        "--forest", "fixed", "--fixed-forest", "20", "8", "2", "--forest-threads", "1", "--jobs", "1", *limits,
    ])


def judge(run_dir, verdict_dir):
    acceptance.main([
        "--run-dir", str(run_dir), "--output-dir", str(verdict_dir),
        "--feature-set", comparison.WORK_COUNTS, "--estimator", D8,
    ])


def test_a_comparison_run_is_judged_from_its_files(tmp_path):
    compare_moe_table(tmp_path / "run")

    judge(tmp_path / "run", tmp_path / "verdict")

    units = pd.read_csv(tmp_path / "verdict" / "units.csv")
    assert units[["family", "table", "kernel", "cases", "scored_cases"]].values.tolist() == [
        ["grouped_gemm", MOE_TABLE, "moe_grouped_gemm", 2, 2]
    ]
    assert units.verdict.iloc[0] in acceptance.VERDICTS
    groups = pd.read_csv(tmp_path / "verdict" / "judged_groups.csv")
    assert set(groups.setting) == {"TP1 EP1", "TP1 EP2"}
    assert set(groups.split) == {"random_80", "random_20", "small_to_large:num_tokens", "every_other:num_tokens"}
    assert set(groups.query("split == 'random_80'").blind_group) <= {*acceptance.IN_RANGE_GROUPS, OUTSIDE}
    assert sorted(path.name for path in (tmp_path / "verdict").iterdir()) == [
        "families.csv", "group_medians.csv", "judged_groups.csv", "units.csv",
    ]


def test_a_run_is_read_with_the_errors_its_results_file_holds(tmp_path):
    # One unit in the last place apart, as written by round 10 of the full comparison for one group.
    errors = [1.649113939367412, 1.6491139393674121]
    run = run_of(
        [GROUPED_GEMM],
        [(GROUPED_GEMM, "random_80", TODAY, OUTSIDE, errors[0]), (GROUPED_GEMM, "random_80", CANDIDATE, OUTSIDE, errors[1])],
    )
    arguments = {**comparison.WHOLE_TABLE_ARGUMENTS, "fixed_forest": [TREES, 8, 2], "forest_threads": 1}
    (tmp_path / "run.json").write_text(json.dumps({"tables": [MOE_TABLE], "arguments": arguments}))
    run.cases.to_csv(tmp_path / "cases.csv", index=False)
    run.results.assign(query_path=comparison.EXACT_THEN_FIT).to_csv(tmp_path / "results.csv", index=False)
    run.skipped.to_csv(tmp_path / "skipped.csv", index=False)

    read = acceptance.load_run(tmp_path)

    assert read.results.median_ape_percent.tolist() == errors
    assert read.results.median_absolute_error_us.tolist() == errors


def test_a_run_limited_to_one_setting_of_a_table_is_not_judged(tmp_path):
    # The table has the settings TP1 EP1 and TP1 EP2: the unit could pass on the one that is kept.
    compare_moe_table(tmp_path / "run", "--settings", "TP1 EP1", "--splits", "random_80")

    with pytest.raises(ValueError, match="compared a part of its tables, limited by .*'settings': .'TP1 EP1'"):
        judge(tmp_path / "run", tmp_path / "verdict")
    assert not (tmp_path / "verdict").exists()


@pytest.mark.parametrize("limit, value", [
    ("settings", ["TP1 EP1"]), ("models", ["moe_grouped_gemm"]), ("splits", ["random_80"]), ("max_case_rows", 1000),
])
def test_every_limit_on_the_cases_or_splits_of_a_run_leaves_it_without_a_verdict(tmp_path, limit, value):
    manifest = {"tables": [MOE_TABLE], "arguments": {**comparison.WHOLE_TABLE_ARGUMENTS, limit: value}}
    (tmp_path / "run.json").write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match=f"limited by .'{limit}': "):
        acceptance.load_run(tmp_path)


def test_shared_tp_is_judged_by_its_own_results_and_skips_on_single_and_multi_model_kernels():
    shared = comparison.WORK_COUNTS_SHARED_TP
    cases = [PREFILL, PREFILL_MIXED, DECODE]
    reason = "the trained rows do not determine the time of the smallest decode call"
    run = run_of(cases, [
        *(row for case in cases for row in scored_in_both_ranges(case, TODAY, 2, 8)),
        *scored_in_both_ranges(PREFILL, (shared, D8), 2.1, 4),
        *scored_in_both_ranges(PREFILL_MIXED, (shared, D8), 2.2, 4),
        *scored_in_both_ranges(DECODE, CANDIDATE, 2, 1),
        (DECODE, "random_80", (shared, D8), INSIDE, 2),
    ], [(DECODE, "small_to_large:num_tokens", f"{shared} {D8}: {reason}")])

    groups = acceptance.judged_groups(run, shared, D8)
    units = acceptance.unit_verdicts(run, groups)
    assert set(groups.candidate_feature_set) == {shared}
    assert groups[groups.status == acceptance.UNDEFINED].undefined_reason.tolist() == [reason]
    assert verdict_of(units, ATTENTION_TABLE, "attn_prefill") == (acceptance.PASS, "")
    assert verdict_of(units, ATTENTION_TABLE, "attn_decode") == (acceptance.FAIL_UNDEFINED, "")
