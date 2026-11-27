"""Freeze H200 calls, identity folds, budgets and worker invocations before timing."""

import argparse
from collections import Counter
from itertools import product
from functools import lru_cache
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from frontier.moe_load_imbalance import block_size_m_for_tokens
from frontier.operator_work.grouped_gemm import num_tokens_post_padded
from frontier.profiling.moe.route_sweep import expert_ids, rank_extremes, route_identity
from tests.comparison.calibration.measurement_sweep import tables as t

HERE = Path(__file__).resolve().parent
SEED = t.instrument.SPLIT_SEED
# Ticket 02 fixes the global domain and these coordinates, independent of timing.
FROZEN_EXPERTS, FROZEN_TOP_K, REMOTE_START = 128, 8, 32
FOLDS = ("random_80", "random_20", "above")


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=1, allow_nan=False) + "\n")


def frozen_routes():
    cases = [
        (n, a, r, False, "calibration") for n, a, r in product((16, 64, 256, 1024), (8, 16, 24, 32), (2, 6))
    ]
    cases += [(n, a, r, True, "calibration") for n in (16, 64, 256, 1024) for a, r in ((8, 2), (16, 6))]
    cases += [(n, a, 4, hot, "blind") for n, a, hot in product((32, 128, 512), (12, 24), (False, True))]
    cases += [(128, 4, 2, False, "probe"), (1536, 24, 4, False, "probe")]
    for n, a, r, hot, split in cases:
        yield dict(
            route_id=f"frozen-a{a}-r{r}-" + ("hot" if hot else "balanced"),
            num_tokens=n,
            active_experts=a,
            local_choices=r,
            remote_start=REMOTE_START,
            hot_tokens=(8 if (n, a, r) == (32, 24, 4) else n) if hot else 0,
            distribution="frozen_hot" if hot else "frozen_balanced",
            frozen_split=split,
        )


def plateau(op):
    curves = pd.read_json(HERE / "learning_curves.json")
    series = curves[curves.op == op].groupby("budget").median_ape.median()
    # Smallest budget within 0.3 percentage points of every larger measured budget.
    return next(int(n) for n, err in series.items() if err - series.loc[n:].min() <= 0.3)


def attention_plan(limits, budget):
    rng = np.random.default_rng(SEED)
    length, seqs, tokens = (limits[k] for k in ("max_model_len", "max_num_seqs", "max_num_batched_tokens"))
    layouts = {}

    def add(q, c, d):
        row = t.attention_row(list(map(int, q)), list(map(int, c)), list(map(int, d)))
        layouts[row["sweep_row_id"]] = row

    for q, c, d in [
        ([1], [0], []),
        ([1, 1], [0, 0], []),
        ([], [], [1]),
        ([1], [0], [1]),
        ([3, 1], [2, 5], [7, 1]),
        ([], [], [length - 1] * seqs),
        ([length] * (tokens // length), [0] * (tokens // length), []),
        ([tokens // seqs] * seqs, [length - tokens // seqs] * seqs, []),
    ]:
        add(q, c, d)
    anchors = list(range(len(layouts)))

    def log_draw(upper):
        return int(round(np.exp(rng.uniform(0, np.log(upper)))))

    for i in range(20 * budget):
        p = 0 if i % 4 == 0 else 1 if i % 4 == 1 else log_draw(seqs - (i % 4 == 3))
        d = log_draw(seqs - p) if i % 4 in (0, 3) else 0
        q = [log_draw(min(length, (tokens - d) // p)) for _ in range(p)]
        c = [log_draw(length - v + 1) - 1 if i % 3 else 0 for v in q]
        add(q, c, [log_draw(length) - 1 for _ in range(d)])
    rows = list(layouts.values())
    work = pd.DataFrame(map(t.attention_geometry, rows))
    return [rows[i] for i in t.design_order(work, t.REGISTERED_ATTENTION_WORK_COUNTS, budget, anchors)]


def moe_routes(experts, k, sizes, budget):
    routes = []
    for n in sizes:
        for hot in ([False, True] if n > 1 else [False]):
            routes.append(
                dict(
                    num_tokens=int(n),
                    route_id="hot" if hot else "cyclic",
                    distribution="skewed" if hot else "balanced",
                    active_experts=experts,
                    local_choices=k,
                    remote_start=experts,
                    hot_tokens=int(n) if hot else 0,
                )
            )
    frame = pd.DataFrame(routes).assign(kind=lambda x: x.distribution)
    # At the upper token limit, exercise the maximum load on a single rank and
    # the rounding discontinuity just above a block boundary on many experts.
    edge = dict(routes[-1], route_id="padding-edge", distribution="padding_edge", stride=1, hot_tokens=0)
    ids = expert_ids(edge, experts, k)
    source_tokens, source_slots = np.where(ids == 0)
    edits = []
    for dest in range(1, experts):
        available = (source_tokens >= (edits[-1][0] + 1 if edits else 0)) & ~(ids[source_tokens] == dest).any(
            axis=1
        )
        pos = np.flatnonzero(available)[0]
        edits.append([int(source_tokens[pos]), int(source_slots[pos]), dest])
    edge["reassignments"] = edits
    extreme = dict(routes[-1], route_id="concentrated", distribution="concentrated", active_experts=k)
    return [routes[i] for i in t.design_order(frame, ("num_tokens",), budget - 2)] + [edge, extreme]


def with_profiled_ranks(routes, experts, k, ep):
    for r in routes:
        r["ranks"] = rank_extremes(expert_ids(r, experts, k), experts, ep)
    return routes


def moe_plan(experts, k, sizes, budget, ep):
    chosen = moe_routes(experts, k, sizes, budget)
    if (experts, k) == (FROZEN_EXPERTS, FROZEN_TOP_K):
        chosen.extend(frozen_routes())
    return with_profiled_ranks(chosen, experts, k, ep)


@lru_cache(None)
def identity_draw(value):
    seed = int.from_bytes(t.sha256(f"{SEED}:{value}".encode()).digest()[:8], "big")
    return np.random.default_rng(seed).random()


def register(old, new, threshold):
    ids = (
        pd.concat([old[["identity", "size"]], new[["identity", "size"]]])
        .drop_duplicates()
        .sort_values("identity")
    )
    if not ids.identity.is_unique:
        raise ValueError("An identity has two sizes")
    # Key the draw by identity so the same route has one fold across all files.
    draws = np.array([identity_draw(value) for value in ids.identity])
    ids = ids.assign(random_80=draws < 0.8, random_20=draws < 0.2, above=ids["size"] <= threshold)
    registry = ids.set_index("identity")[list(FOLDS)].copy()
    frozen = ids.identity.str.startswith("frozen-")
    if frozen.any():
        # Ticket 01 small-to-large uses the median of the distinct sizes.
        bound = np.median(ids.loc[frozen, "size"].unique())
        registry["frozen_above"] = (ids["size"] <= bound).to_numpy()
    return registry


def invocation(name, model, tp, ep, method, file, n, old_rate, kernel_ms, source_ep, limits):
    family = "moe" if ep else "attention"
    args = ["--models", model, "--num_tensor_parallel_workers", str(tp), "--profile_method", method]
    if ep:
        args += [
            "--expert_parallel_sizes",
            str(ep),
            "--routing_input_file",
            file,
            "--profiled_ep_rank",
            "extremes",
        ]
    else:
        args += [
            "--sweep_file",
            file,
            "--max_batch_size",
            str(limits["max_num_seqs"]),
            "--max_model_len",
            str(limits["max_model_len"]),
            "--max_seq_len",
            str(limits["max_model_len"]),
            "--block_size",
            str(limits["block_size"]),
        ]
    # Includes import/JIT allowance. Tracing now captures several calls per row.
    factor = (5 if not ep else 8) if method == "kernel_only" else 1
    # Device time is a second lower bound on each call. A previously unmeasured
    # smaller EP shard owns more weights/rows at the same TP; allow for that work.
    scale = max(1, source_ep / ep) if ep else 1
    repeats = 20 if ep else 5
    expected = math.ceil(30 + n * scale * max(old_rate * factor, repeats * kernel_ms / 1000))
    return dict(
        name=name,
        module=f"frontier.profiling.{family}.main",
        args=args,
        expected_rows=n,
        expected_seconds=expected,
        old_wall_seconds_per_row=old_rate,
        old_mean_kernel_ms=kernel_ms,
        source_ep=source_ep,
        timeout_s=max(180, 4 * expected),
        stop_on_failure=True,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=t.PLANS)
    out = cli.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    cases = json.loads(t.MATRIX.read_text())["cases"]
    models = {c["model"]["frontier_model_name"]: c for c in cases.values()}
    ref = json.loads((HERE / "reference_runs.json").read_text())
    settings = []
    smoke = []
    full = []
    registers = {}
    budgets = {op: plateau(op) for op in (*t.ATTENTION, t.GEMM)}
    for model, case in sorted(models.items()):
        config = json.loads(Path(case["model"]["config"]).read_text())
        limits = case["scheduler"]
        for path in sorted((t.H200 / model).glob("*.csv")):
            if path.name not in t.REFERENCE_TABLES:
                continue
            rows = t.read_old(path)
            attn = path.name.startswith("attention")
            method = "kernel_only" if "_kernel_only" in path.stem else "cuda_event"
            for tp, frame in rows.groupby(t.instrument.TENSOR_PARALLEL):
                tp = int(tp)
                budget = math.ceil(
                    (max(budgets[op] for op in t.ATTENTION) if attn else budgets[t.GEMM]) / 0.8
                )
                for ep in ([0] if attn else [1, 2, 4]):
                    key = f"{model}-{path.stem}-tp{tp}" + (f"-ep{ep}" if ep else "")
                    old = frame if attn else frame[frame.expert_parallel_size == ep]
                    ref_key = f"{model}/{path.stem}/tp{tp}"
                    rate = ref["invocations"][ref_key]
                    old_rate = rate["wall_s"] / rate["rows"]
                    reference = frame if attn or old.empty else old
                    kernel_ms = float(reference.filter(regex=r"^time_stats\..*\.median$").sum(axis=1).mean())
                    source_ep = 0 if attn else int(reference.expert_parallel_size.min())
                    padding = {}
                    if attn:
                        shapes = attention_plan(limits, budget)
                        new = pd.DataFrame(map(t.attention_geometry, shapes))
                        counts = list(t.REGISTERED_ATTENTION_WORK_COUNTS)
                        fold_size = limits["max_model_len"] // 2
                        payload = {"rows": shapes}
                        sample = {"rows": shapes[:5]}
                        sample_n = 5
                    else:
                        k, experts = config["num_experts_per_tok"], config["num_experts"]
                        sizes = sorted(frame.num_tokens.unique())
                        shapes = moe_plan(experts, k, sizes, budget, ep)
                        payload = {"routes": shapes}
                        records = []
                        ranges = (
                            json.loads(
                                old.loc[
                                    old.num_tokens.idxmax(), "time_stats.moe_grouped_gemm.block_size_m_ranges"
                                ]
                            )
                            if len(old)
                            else None
                        )
                        source = "H200 table"
                        if ranges is None:
                            local = experts // ep
                            rule = ref["untuned_bf16"]
                            if [local, config["moe_intermediate_size"] // tp] not in rule[
                                "local_experts_and_weight_width"
                            ]:
                                raise ValueError(f"No verified BF16 block size rule for {key}")
                            ranges = [
                                [1, local, rule["block_size_m_below_or_at_local_experts"]],
                                [local + 1, int(max(sizes)), rule["block_size_m_above_local_experts"]],
                            ]
                            source = "vLLM BF16 default"
                        padding = dict(block_size_m_ranges=ranges, padding_source=source)
                        for r in shapes:
                            n = r["num_tokens"]
                            ids = expert_ids(r, experts, k)
                            hist = np.bincount(ids.ravel(), minlength=experts).reshape(ep, -1)
                            for role, rank in r["ranks"].items():
                                lane = hist[rank]
                                records.append(
                                    dict(
                                        identity=route_identity(r["route_id"], ep, n),
                                        kind=r["distribution"],
                                        size=n,
                                        domain_routed_rows=n * k,
                                        local_routed_rows=int(lane.sum()),
                                        active_local_experts=int((lane > 0).sum()),
                                        local_padded_rows=num_tokens_post_padded(
                                            lane, block_size_m_for_tokens(ranges, n)
                                        ),
                                    )
                                )
                        new = pd.DataFrame(records)
                        counts = [
                            "domain_routed_rows",
                            "local_routed_rows",
                            "active_local_experts",
                            "local_padded_rows",
                        ]
                        fold_size = limits["max_num_batched_tokens"] // 2
                        frozen = [r for r in shapes if "frozen_split" in r]
                        sample = {"routes": [shapes[0], shapes[1], *(frozen[:1])]}
                        sample_n = len(sample["routes"]) * (2 if ep > 1 else 1)
                    registry = register(old, new, fold_size)
                    csv = registry.astype(int).to_csv()
                    digest = t.sha256(csv.encode()).hexdigest()[:16]
                    registry_name = f"folds-{digest}.csv"
                    registers[registry_name] = csv
                    dump(out / (key + ".json"), payload)
                    rel_dir = str(t.PLANS.relative_to(Path.cwd()))
                    file = f"{rel_dir}/{key}.json"
                    full.append(
                        invocation(
                            key, model, tp, ep, method, file, len(new), old_rate, kernel_ms, source_ep, limits
                        )
                    )
                    if (
                        attn
                        and not any(i["name"].startswith(f"smoke-attention-{method}") for i in smoke)
                        or not attn
                        and ep in (1, 4)
                        and frozen
                        and tp == 1
                    ):
                        name = f'smoke-{"attention" if attn else "moe"}-{method}' + (f"-ep{ep}" if ep else "")
                        dump(out / (name + ".json"), sample)
                        smoke.append(
                            invocation(
                                name,
                                model,
                                tp,
                                ep,
                                method,
                                f"{rel_dir}/{name}.json",
                                sample_n,
                                old_rate,
                                kernel_ms,
                                source_ep,
                                limits,
                            )
                        )

                    def sides(f):
                        folds = registry.loc[f.identity]
                        return {k: [int(folds[k].sum()), int((~folds[k]).sum())] for k in FOLDS}

                    settings.append(
                        dict(
                            **padding,
                            name=key,
                            model=model,
                            tp=tp,
                            ep=ep,
                            table=path.name,
                            rows=len(new),
                            old_rows=len(old),
                            method=method,
                            folds=registry_name,
                            old_digest=t.sha256(path.read_bytes()).hexdigest(),
                            kinds=dict(Counter(new.kind)),
                            ranges={
                                c: ([int(new[c].min()), int(new[c].max())] if new[c].notna().all() else None)
                                for c in counts
                            },
                            old_ranges={
                                c: [int(old[c].min()), int(old[c].max())]
                                for c in counts
                                if c in old and old[c].notna().any()
                            },
                            identities=new.identity.nunique(),
                            above_threshold=fold_size,
                            old_sides=sides(old),
                            new_sides=sides(new),
                        )
                    )
    for filename, text in registers.items():
        (out / filename).write_text(text)
    dump(out / "settings.json", dict(seed=SEED, plateau=budgets, settings=settings))
    dump(
        out / "job.json",
        dict(
            environment=ref["environment"],
            archive_traces_only=True,
            common_args=[
                "--vllm_version",
                "v0.10.2",
                "--disable_ray",
                "--num_gpus",
                "1",
                "--device",
                "h200",
                "--yes",
            ],
            invocations=smoke + full,
        ),
    )


if __name__ == "__main__":
    main()
