"""Apply the registered folds and the three pre-measurement switch rules to one H200 run."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd

from frontier.profiling.common.repeated_timing import MIN_TIMED_REPEATS
from tests.comparison.calibration import operator_feature_acceptance as acceptance
from tests.comparison.calibration.measurement_sweep import measured, tables as t
from tests.comparison.calibration.measurement_sweep.generate import FOLDS

c = t.instrument
GROUPS = (*acceptance.IN_RANGE_GROUPS, *acceptance.OUTSIDE_RANGE_GROUPS)
TABLES, SHUFFLING, LANES = "old_against_new", "moe_shuffling", "ep_lanes"
# Ticket 04's structural reference: the lane fit of the grouped GEMM lane-scope report, measured on
# the setting below; reported beside the verdicts and never part of one.
STRUCTURAL_REFERENCE_SETTING = dict(model="Qwen3-30B-A3B-tiny", tp=1, ep=2, method="kernel_only")
STRUCTURAL_REFERENCE_FIXED_MS = 2.849e-02
STRUCTURAL_REFERENCE_MS_PER_LOCAL_PADDED_ROW = 3.071e-05
STRUCTURAL_REFERENCE_MS_PER_DOMAIN_ROUTED_ROW = 6.441e-06


def split_rows(rows, registry, fold):
    train = registry.loc[rows.identity, fold].to_numpy(bool)
    return rows.loc[train], rows.loc[~train]


def groups(train, blind, op, shapes):
    rows = pd.concat([train, blind], ignore_index=True)
    case = c.OperatorCase("", "", op, rows, t.target(op), {"shape": shapes}, ("size",), {})
    split = c.Split(np.arange(len(rows)) < len(train))
    result = c.blind_rows_of_case(case, split)
    if result.of_case.sum() != len(blind):
        raise ValueError("Blind group lacks comparable features")
    return np.select([result.groups[k] for k in GROUPS], GROUPS, default="ungrouped")


def median_ape(times, predictions):
    errors = np.abs((predictions - times) / times) * 100
    return c.median(np.asarray(errors)) if np.isfinite(errors).all() else None


def noise(frame, op):
    rows = t.operator_rows(frame, op)
    prefix = f"time_stats.{op}."
    usable = rows.loc[rows.get(prefix + "count", pd.Series(0, index=rows.index)) >= MIN_TIMED_REPEATS]
    return dict(
        rows=len(rows),
        repeated_rows=len(usable),
        min_repeats=int(usable[prefix + "count"].min()) if len(usable) else None,
        median_std_ms=float(usable[prefix + "std"].median()) if len(usable) else None,
        median_range_percent=(
            float(((usable[prefix + "max"] - usable[prefix + "min"]) / usable[t.target(op)] * 100).median())
            if len(usable)
            else None
        ),
    )


def scored(rows, op, base, candidate, feature_count, train_counts, labels, role="all"):
    result = []
    for label in GROUPS:
        mask = labels == label
        if not mask.any():
            continue
        times = rows[t.target(op)].to_numpy()[mask]
        b = base[mask]
        base_error = median_ape(times, b)
        entry = dict(
            group=label,
            lane=role,
            samples=int(mask.sum()),
            identities=rows.identity[mask].nunique(),
            baseline_median_ape=base_error,
            baseline_undefined=int((~np.isfinite(b)).sum()),
        )
        if candidate is not None:
            p = candidate[mask]
            error = median_ape(times, p)
            entry.update(
                candidate_median_ape=error,
                lost_queries=int((np.isfinite(b) & ~np.isfinite(p)).sum()),
                equal_or_better=False,
                within_allowance=False,
                ticket04_pass=False,
            )
            if error is not None and base_error is not None:
                diff = error - base_error
                row = pd.DataFrame(
                    [
                        dict(
                            feature_count=feature_count,
                            train_rows=train_counts[0],
                            train_rows_candidate=train_counts[1],
                            median_ape_percent=base_error,
                            median_ape_percent_candidate=error,
                        )
                    ]
                )
                high = diff + float(acceptance.points_of_rounding(row, t.FOREST.most_trees).iloc[0])
                within = bool(high <= acceptance.IN_RANGE_ALLOWANCE_POINTS)
                entry.update(
                    equal_or_better=error <= base_error,
                    within_allowance=within,
                    ticket04_pass=within if label in acceptance.IN_RANGE_GROUPS else high < 0,
                )
        result.append(entry)
    return result


def check_overlap(train, blind):
    overlap = set(train.identity) & set(blind.identity)
    if overlap:
        raise ValueError(f"Trained and blind identities overlap: {sorted(overlap)[:3]}")
    return len(overlap)


def table_scores(old, new, registry, fold, op, ep):
    old_train, old_blind = split_rows(old, registry, fold)
    train = {"old": old_train}
    blind = {"old": old_blind}
    if new is not None:
        train["new"], blind["new"] = split_rows(new, registry, fold)
    all_blind = pd.concat(blind.values(), ignore_index=True)
    overlap = check_overlap(pd.concat(train.values()), all_blind)
    form = "legacy" if op == t.GEMM and ep > 1 else "work"
    shape = (
        t.REGISTERED_ATTENTION_WORK_COUNTS
        if not ep
        else (t.GROUPED_GEMM_WORK_FEATURES if form == "work" else t.MOE_GROUPED_GEMM_PADDED_FEATURES)
    )
    predictions = {name: t.predict(rows, all_blind, op, form) for name, rows in train.items()}
    offset = 0
    results = []
    for name, rows in blind.items():
        sl = slice(offset, offset + len(rows))
        offset += len(rows)
        labels = groups(train[name], rows, op, shape)
        train_counts = [len(v) for v in train.values()]
        result = scored(
            rows,
            op,
            predictions["old"][0][sl],
            predictions["new"][0][sl] if new is not None else None,
            predictions["new"][1] if new is not None else 0,
            train_counts,
            labels,
        )
        for r in result:
            r.update(
                comparison=TABLES,
                blind_table=name,
                op=op,
                fold=fold,
                trained_blind_overlap=overlap,
                train_rows={k: len(v) for k, v in train.items()},
                blind_rows=len(rows),
            )
        results.extend(result)
    return results


def feature_scores(rows, registry, fold, op, ep, listed=True):
    train, blind = split_rows(rows, registry, fold)
    overlap = check_overlap(train, blind)
    baseline, _ = t.predict(train, blind, op, "legacy")
    candidate, n = t.predict(train, blind, op, "work")
    cols = (
        t.MOE_GROUPED_GEMM_PADDED_FEATURES + t.GROUPED_GEMM_WORK_FEATURES
        if op == t.GEMM
        else (*t.select_moe_operator_features(op, train)[1], "domain_routed_rows")
    )
    labels = groups(train, blind, op, tuple(dict.fromkeys(cols)))

    def score(mask, role, b=baseline, p=candidate):
        return scored(blind[mask], op, b[mask], p[mask], n, [len(train)] * 2, labels[mask], role)

    if listed and ep > 1:
        counts = blind.groupby("identity").moe_ep_rank.nunique()
        if not counts.eq(2).all():
            raise ValueError("Blind route lacks its rank pair")
    if op == t.SHUFFLE:
        result = score(np.ones(len(blind), bool), "all")
    else:
        result = []
        for role in ("hottest", "coldest"):
            result.extend(score(blind.rank_role.to_numpy() == role, role))
        for rank in sorted(blind.moe_ep_rank.unique()):
            result.extend(score(blind.moe_ep_rank.to_numpy() == rank, f"rank_{rank}"))
        # Ties use the lower physical rank. Predict the barrier by taking each model's
        # maximum across both lanes, and also score its prediction for the measured slow lane.
        lane = blind[["identity", "moe_ep_rank", t.target(op)]].reset_index(drop=True)
        slower = (
            lane.sort_values(["identity", t.target(op), "moe_ep_rank"], ascending=[True, False, True])
            .drop_duplicates("identity")
            .index
        )
        mask = np.isin(np.arange(len(blind)), slower)
        result.extend(score(mask, "measured_slower"))
        bmax, pmax = [
            pd.Series(values)
            .groupby(lane.identity)
            .transform(lambda pair: np.max(pair.to_numpy()))
            .to_numpy()
            for values in (baseline, candidate)
        ]
        result.extend(score(mask, "step_max", bmax, pmax))
    for r in result:
        r.update(
            comparison=SHUFFLING if op == t.SHUFFLE else LANES,
            op=op,
            fold=fold,
            trained_blind_overlap=overlap,
            train_rows=len(train),
            blind_rows=len(blind),
            blind_identities=blind.identity.nunique(),
            both_blind_ranks=True if listed and ep > 1 else None,
        )
    return result


@lru_cache(maxsize=1)
def old_table(path, digest):
    if t.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Checked-in table changed after registration: {path}")
    return t.read_old(path)


def setting_result(args):
    s, path = args
    ep = s["ep"]
    ops = (t.GEMM,) if ep else t.ATTENTION
    registry = pd.read_csv(
        t.PLANS / s["folds"], index_col="identity", dtype={"identity": str}, keep_default_na=False
    )
    if not registry.index.is_unique or not registry.isin([0, 1]).all().all():
        raise ValueError("Invalid fold registry")
    old = old_table(t.H200 / s["model"] / s["table"], s["old_digest"])
    old = old[old[t.instrument.TENSOR_PARALLEL] == s["tp"]]
    if ep:
        old = old[old.expert_parallel_size == ep]
    plan = json.loads((t.PLANS / (s["name"] + ".json")).read_text())
    new = measured.read_measured(path, s, plan) if path is not None else None
    report = dict(
        name=s["name"],
        old_rows=len(old),
        new_rows=len(new) if new is not None else 0,
        planned_rows=s["rows"],
        noise={},
        groups=[],
        old_table_comparable=bool(len(old)),
    )
    for name, frame in [("old", old), ("new", new)]:
        if frame is None or frame.empty:
            continue
        if s[name + "_sides"] != {f: list(map(len, split_rows(frame, registry, f))) for f in FOLDS}:
            raise ValueError("Measured fold membership differs from registration")
        report["noise"][name] = {op: noise(frame, op) for op in (ops if not ep else (*ops, t.SHUFFLE))}
    if len(old):
        for op in ops:
            for fold in FOLDS:
                report["groups"].extend(
                    table_scores(
                        t.operator_rows(old, op),
                        t.operator_rows(new, op) if new is not None else None,
                        registry,
                        fold,
                        op,
                        ep,
                    )
                )
    if ep and len(old) and new is None:
        # Exercise both estimators and the ticket 04 thresholds on old rows. The registered
        # shuffle verdict is solely about the new routes, so keep this diagnostic separate.
        report["old_shuffle_diagnostic"] = [
            r for fold in FOLDS for r in feature_scores(old, registry, fold, t.SHUFFLE, ep, listed=False)
        ]
    if new is not None and ep:
        report["blind_rank_pairs"] = {
            fold: {
                "routes": blind.identity.nunique(),
                "rows": len(blind),
                "both_present": (
                    bool(blind.groupby("identity").moe_ep_rank.nunique().eq(2).all()) if ep > 1 else None
                ),
            }
            for fold in FOLDS
            for _, blind in [split_rows(new, registry, fold)]
        }
        for fold in FOLDS:
            report["groups"].extend(feature_scores(new, registry, fold, t.SHUFFLE, ep))
        frozen = new[new.route_id.str.startswith("frozen-")]
        if ep > 1 and len(frozen):
            for fold in ("random_80", "random_20", "frozen_above"):
                report["groups"].extend(feature_scores(frozen, registry, fold, t.GEMM, ep))
        if all(s[key] == value for key, value in STRUCTURAL_REFERENCE_SETTING.items()):
            report["structural_reference"] = {
                role: dict(
                    samples=len(part),
                    median_ape=median_ape(
                        part[t.target(t.GEMM)],
                        STRUCTURAL_REFERENCE_FIXED_MS
                        + STRUCTURAL_REFERENCE_MS_PER_LOCAL_PADDED_ROW * part.local_padded_rows
                        + STRUCTURAL_REFERENCE_MS_PER_DOMAIN_ROUTED_ROW * part.domain_routed_rows,
                    ),
                )
                for role, part in new.groupby("rank_role")
            }
    return report


def verdicts(settings, complete):
    result = {}
    rows = [dict(r, setting=s["name"]) for s in settings for r in s["groups"]]
    for key in (TABLES, SHUFFLING, LANES):
        judged = [r for r in rows if r["comparison"] == key]
        info = dict(groups=len(judged), verdict="no switch")
        if not complete:
            info["status"] = "awaiting measurements"
            result[key] = info
            continue
        if key == TABLES:
            info["kernels"] = {}
            for op in (*t.ATTENTION, t.GEMM):
                scores = [r for r in judged if r["op"] == op]
                answered = [r for r in scores if r["baseline_median_ape"] is not None]
                wins = sum(r["equal_or_better"] for r in answered)
                lost = sum(r["lost_queries"] for r in scores)
                info["kernels"][op] = dict(
                    judged=len(answered),
                    equal_or_better=wins,
                    within_allowance=sum(r["within_allowance"] for r in answered),
                    lost_queries=lost,
                    verdict="switch" if not lost and 2 * wins > len(answered) else "no switch",
                )
            switch = all(k["verdict"] == "switch" for k in info["kernels"].values())
        else:
            frame = pd.DataFrame(judged)
            # The measured slower lane decides ticket 04. Maximum predicted step time is diagnostic.
            info["diagnostic_groups"] = int(frame.lane.eq("step_max").sum())
            frame = frame[frame.lane != "step_max"]
            info["judged_groups"] = len(frame)
            strict = frame.ticket04_pass & (
                ~frame.lane.isin(["measured_slower", "step_max"]) | frame.equal_or_better
            )
            coverage = frame.groupby("setting").group.apply(
                lambda values: set(values).intersection(acceptance.IN_RANGE_GROUPS) != set()
                and c.OUTSIDE_RANGE in set(values)
            )
            info.update(
                passing_groups=int(strict.sum()),
                settings_without_inside_and_outside=coverage.index[~coverage].tolist(),
            )
            switch = bool(strict.all() and coverage.all())
        info.update(verdict="switch" if switch else "no switch", status="scored")
        result[key] = info
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measured-dir", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    registered = json.loads((t.PLANS / "settings.json").read_text())
    paths = measured.publication(a.measured_dir) if a.measured_dir else {}
    with ProcessPoolExecutor(2) as pool:
        settings = list(pool.map(setting_result, [(s, paths.get(s["name"])) for s in registered["settings"]]))
    result = dict(
        seed=registered["seed"],
        measurement_directory=str(a.measured_dir) if a.measured_dir else None,
        comparisons=verdicts(settings, bool(paths)),
        settings=settings,
    )
    a.output.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print(json.dumps(result["comparisons"]))


if __name__ == "__main__":
    main()
