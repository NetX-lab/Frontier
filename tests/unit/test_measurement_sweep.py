"""CPU contracts of the H200 sweep. Timings in these examples are synthetic."""

from collections import Counter, defaultdict
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from frontier.moe_load_imbalance import MoELoadImbalanceInput, block_size_m_for_tokens
from frontier.operator_work.grouped_gemm import LOCAL_PADDED_ROWS_COLUMN, num_tokens_post_padded
from frontier.profiling.attention.standalone.metadata_utils import add_chunked_prefill_metadata
from frontier.profiling.attention.standalone.true_mixed_batch_input import TrueMixedBatchInput
from frontier.profiling.moe.route_sweep import RouteSweep, expert_ids, local_block_rows, rank_extremes, route_identity
from tests.comparison.calibration.measurement_sweep import (
    compare,
    generate,
    grouped_gemm_lanes,
    l2_cache_states,
    limit_plans,
    measured,
    tables as t,
)


def example_stats(op, time):
    return {
        f"time_stats.{op}.{k}": v
        for k, v in dict(min=time * 0.9, median=time, max=time * 1.1, std=time * 0.05, count=5).items()
    }


def attention_example(layout):
    row = TrueMixedBatchInput(**layout).to_dict()
    if row["prefill_requests"]:
        row.update(example_stats(t.ATTENTION[0], 0.01 + row["query_key_pairs"] / 2e7))
    if row["decode_requests"]:
        row.update(example_stats(t.ATTENTION[1], 0.01 + row["decode_context_tokens"] / 2e5))
    return row


def moe_examples(routes, ep, experts, top_k, tp, ranges):
    rows = []
    for r in routes:
        ids = expert_ids(r, experts, top_k)
        domain = np.bincount(ids.ravel(), minlength=experts)
        n = r["num_tokens"]
        block = block_size_m_for_tokens(ranges, n)
        for role, rank in r["ranks"].items():
            lane = domain.reshape(ep, -1)[rank]
            padded = num_tokens_post_padded(lane, block)
            row = MoELoadImbalanceInput(
                n, experts // ep, 4096, 1536, top_k, r["distribution"], list(lane), tensor_parallel_size=tp
            ).to_features_dict()
            row.update(
                expert_parallel_size=ep,
                num_tokens=n,
                route_id=r["route_id"],
                route_identity=route_identity(r["route_id"], ep, n),
                rank_role=role,
                moe_ep_rank=rank,
                num_experts=experts,
                domain_routed_rows=n * top_k,
                **{
                    t.BLOCK_SIZE_M_COLUMN: block,
                    t.NUM_TOKENS_POST_PADDED_COLUMN: num_tokens_post_padded(domain, block),
                    LOCAL_PADDED_ROWS_COLUMN: padded,
                    "time_stats.moe_grouped_gemm.block_size_m_ranges": json.dumps(
                        [[lo, min(hi, n), b] for lo, hi, b in ranges if lo <= n]
                    ),
                },
            )
            row.update(example_stats(t.GEMM, 0.03 + 0.00002 * padded + 0.000005 * n * top_k))
            row.update(example_stats(t.SHUFFLE, 0.001 + 0.00001 * n * top_k))
            rows.append(row)
    return pd.DataFrame(rows)


def test_listed_attention_csv_round_trip(tmp_path):
    layouts = [
        t.attention_row([2, 4], [1, 5], [3]),
        t.attention_row([5, 2], [3, 1], []),
        t.attention_row([], [], [0, 9]),
    ]
    frame = add_chunked_prefill_metadata(pd.DataFrame(map(attention_example, layouts)))
    assert frame.total_prefill_tokens.tolist() == [6, 7, 0]
    assert frame.is_chunked_prefill_sample.tolist() == [True, True, False]
    assert frame.is_true_mixed_batch.tolist() == [True, False, False]
    path = tmp_path / "attention.csv"
    frame.assign(num_tensor_parallel_workers=1, measurement_type="CUDA_EVENT").to_csv(path, index=False)
    setting = dict(ep=0, tp=1, method="cuda_event", rows=3)
    back = measured.read_measured(path, setting, dict(rows=layouts))
    assert back.key_tokens.tolist() == [12, 11, 0] and back.decode_context_tokens.tolist() == [3, 0, 9]
    frame = pd.read_csv(path)
    frame.loc[0, "time_stats.attn_prefill.count"] = 4
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="fewer than 5"):
        measured.read_measured(path, setting, dict(rows=layouts))


@pytest.mark.parametrize("ep", [1, 2, 4])
def test_frozen_assignments_and_rank_coverage(ep):
    routes = list(generate.frozen_routes())
    assert Counter(r["frozen_split"] for r in routes) == {"calibration": 40, "blind": 12, "probe": 2}
    for r in routes:
        ids = expert_ids(r, 128, 8)
        n, a, k = (r[x] for x in ("num_tokens", "active_experts", "local_choices"))
        assert ids.shape == (n, 8) and (np.diff(np.sort(ids, axis=1), axis=1) > 0).all()
        assert np.unique(ids[:, :k]).size == a
        np.testing.assert_array_equal(
            ids[:, k:], 32 + (np.arange(n)[:, None] * (8 - k) + np.arange(8 - k)) % 96
        )
        counts = np.bincount(ids.ravel(), minlength=128).reshape(ep, -1).sum(axis=1)
        ranks = rank_extremes(ids, 128, ep)
        if ep > 1:
            assert (
                ranks["hottest"] != ranks["coldest"]
                and counts[ranks["hottest"]] == max(counts)
                and counts[ranks["coldest"]] == min(counts)
            )
        if (n, a, k, r["distribution"]) == (32, 24, 4, "frozen_hot"):
            np.testing.assert_array_equal(ids[8:, :4], (4 * np.arange(8, 32)[:, None] + np.arange(4)) % 24)


def test_lane_counter_excludes_remote_and_unused_blocks():
    assert local_block_rows(np.array([2, -1, 0, -1, 1]), 64, 16) == 32
    assert local_block_rows(np.array([-1, 3]), 16, 16) == 0
    with pytest.raises(ValueError, match="padded row count"):
        local_block_rows(np.array([0]), 32, 16)


@pytest.mark.parametrize("damage", ["none", "rank", "counter", "route", "repeat"])
def test_listed_moe_csv(tmp_path, damage):
    ep = 4
    routes = json.loads((t.PLANS / "smoke-moe-cuda_event-ep4.json").read_text())["routes"]
    ranges = [[1, max(r["num_tokens"] for r in routes), 16]]
    rows = moe_examples(routes, ep, 128, 8, 1, ranges).assign(
        num_tensor_parallel_workers=1, measurement_type="CUDA_EVENT"
    )
    if damage == "rank":
        rows.loc[1, "moe_ep_rank"] = rows.loc[0, "moe_ep_rank"]
    if damage == "counter":
        rows.loc[0, LOCAL_PADDED_ROWS_COLUMN] += 16
    if damage == "route":
        rows.loc[0, "route_id"] = "incorrect"
    if damage == "repeat":
        rows.loc[0, "time_stats.moe_grouped_gemm.count"] = 1
    path = tmp_path / "moe.csv"
    rows.to_csv(path, index=False)
    setting = dict(ep=ep, tp=1, method="cuda_event", rows=len(rows), block_size_m_ranges=ranges)
    if damage == "none":
        actual = measured.read_measured(path, setting, dict(routes=routes))
        assert (actual.domain_routed_rows == actual.num_tokens * 8).all()
        assert actual.local_padded_rows.min() == 0
    else:
        with pytest.raises(ValueError):
            measured.read_measured(path, setting, dict(routes=routes))


def test_registered_sides_and_old_work_envelopes():
    settings = json.loads((t.PLANS / "settings.json").read_text())["settings"]
    draws = {}
    for s in settings:
        plan = json.loads((t.PLANS / (s["name"] + ".json")).read_text())
        ep = s["ep"]
        identities = (
            [r["sweep_row_id"] for r in plan["rows"]]
            if not ep
            else [
                route_identity(r["route_id"], ep, r["num_tokens"]) for r in plan["routes"] for _ in r["ranks"]
            ]
        )
        folds = pd.read_csv(t.PLANS / s["folds"], index_col=0)
        for f in generate.FOLDS:
            mask = folds.loc[identities, f].to_numpy(bool)
            ids = np.array(identities)
            assert not set(ids[mask]).intersection(ids[~mask])
            assert [sum(mask), sum(~mask)] == s["new_sides"][f]
        for i in set(identities):
            side = tuple(folds.loc[i, list(generate.FOLDS)])
            assert draws.setdefault(i, side) == side
        for col, (low, high) in s["old_ranges"].items():
            new_low, new_high = s["ranges"][col]
            assert new_low <= low <= high <= new_high, (s["name"], col)


def test_verdict_thresholds_undefined_and_barrier_loss():
    row = dict(
        comparison=compare.TABLES,
        baseline_median_ape=1,
        equal_or_better=True,
        within_allowance=True,
        lost_queries=0,
    )
    groups = [dict(row, op=op) for op in (*t.ATTENTION, t.GEMM)]
    for family in (compare.SHUFFLING, compare.LANES):
        groups.extend(
            dict(comparison=family, lane="measured_slower", group=g, ticket04_pass=True, equal_or_better=True)
            for g in (compare.c.OUTSIDE_RANGE, compare.c.REPEATED_SHAPE)
        )
    report = [dict(name="case", groups=groups)]
    assert all(v["verdict"] == "switch" for v in compare.verdicts(report, True).values())
    groups[0]["lost_queries"] = 1
    groups[-1]["equal_or_better"] = False
    assert compare.verdicts(report, True)[compare.TABLES]["verdict"] == "no switch"
    assert compare.verdicts(report, True)[compare.LANES]["verdict"] == "no switch"
    with pytest.raises(ValueError, match="overlap"):
        compare.check_overlap(pd.DataFrame({"identity": ["r"]}), pd.DataFrame({"identity": ["r"]}))


@pytest.mark.parametrize("rows_expected,status", [(1, 0), (2, 4)])
def test_worker_publishes_receipts_and_stops_on_short_output(tmp_path, monkeypatch, rows_expected, status):
    from types import SimpleNamespace
    from pathlib import Path
    from tests.comparison.calibration import run_profiling_plan as runner

    environment = dict(
        devices=["NVIDIA H200"], required_imports=[], pip_install_args=[], pip_packages=[], pip_timeout_s=1
    )
    invocation = dict(
        name="smoke",
        module="example",
        args=[],
        expected_rows=rows_expected,
        timeout_s=1,
        stop_on_failure=True,
    )
    job = tmp_path / "plan.json"
    job.write_text(
        json.dumps(
            dict(
                environment=environment,
                common_args=[],
                archive_traces_only=True,
                invocations=[invocation, dict(invocation, name="sweep")],
            )
        )
    )
    paths = SimpleNamespace(
        plan=job,
        frontier_tree=tmp_path,
        work_dir=tmp_path / "work",
        archive_dir=tmp_path / "archive",
        evidence_dir=tmp_path / "evidence",
    )
    monkeypatch.setattr(runner, "parse_args", lambda: paths)
    monkeypatch.setattr(runner, "child_environment", lambda *args: {})
    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stderr="", stdout=json.dumps(dict(devices=["NVIDIA H200"], cuda_available=True))
        ),
    )

    def fake_run(command, log, timeout, **kwargs):
        if "--output_dir" in command:
            out = Path(command[-1])
            (out / "profiler_traces").mkdir(parents=True)
            (out / "profiler_traces" / "trace.json").write_text("[]")
            (out / "moe.csv").write_text("id\n1\n")
        log.write_text("simulated")
        return dict(returncode=0, wall_s=0)

    monkeypatch.setattr(runner, "run_logged", fake_run)
    monkeypatch.setattr(runner.os, "chown", lambda *args: None)
    assert runner.main() == status
    for published in (paths.archive_dir, paths.evidence_dir):
        manifest = json.loads((published / "manifest.json").read_text())
        assert manifest["status"] == status
        assert [r["name"] for r in manifest["invocations"]] == (
            ["smoke", "sweep"] if status == 0 else ["smoke"]
        )
        assert manifest["invocations"][0]["csvs"][0]["rows"] == 1
        assert (published / "COMPLETE").read_text() == f"status={status}\n"
    assert (paths.archive_dir / "out/smoke/profiler_traces/trace.json").exists()
    assert not (paths.evidence_dir / "out/smoke/profiler_traces").exists()


def test_attention_plan_from_limits_fills_every_kind_of_call():
    length, seqs, tokens = 4096, 64, 16384
    plan = limit_plans.attention_plan(length, seqs, tokens)
    assert plan == limit_plans.attention_plan(length, seqs, tokens)
    assert len({row["sweep_row_id"] for row in plan}) == sum(limit_plans.ATTENTION_ROWS.values())
    layouts = [tuple(row[column] for column in t.LISTS) for row in plan]
    for query, cached, decode in layouts:
        assert len(query) + len(decode) <= seqs
        assert sum(query) + len(decode) <= tokens
        assert all(q > 0 and q + c <= length for q, c in zip(query, cached, strict=True))
        assert all(0 < context < length for context in decode)

    def serving_size(decode):
        return len(decode) >= seqs // 4 and sum(decode) >= tokens // 2

    decode_only = [decode for query, _, decode in layouts if not query]
    for unequal in (False, True):
        kind = [decode for decode in decode_only if (len(set(decode)) > 1) == unequal]
        assert len(kind) == limit_plans.ATTENTION_ROWS["decode_unequal" if unequal else "decode_equal"]
        assert max(map(len, kind)) == seqs
        assert sum(map(serving_size, kind)) >= 8
    prefill_only = [(query, cached) for query, cached, decode in layouts if not decode]
    assert Counter(len(query) == 1 for query, _ in prefill_only) == {True: 64, False: 64}
    assert max(sum(query) for query, _ in prefill_only) == tokens
    mixed = [layout for layout in layouts if layout[0] and layout[2]]
    assert len(mixed) == limit_plans.ATTENTION_ROWS["mixed"]
    for present in (any(cached) for _, cached, _ in mixed), (len(set(decode)) > 1 for _, _, decode in mixed):
        assert min(Counter(present).values()) >= len(mixed) // 4


@pytest.mark.parametrize("ep", [1, 2])
def test_routed_expert_plan_from_limits(ep):
    experts, top_k, limit = 128, 8, 16384
    sizes = limit_plans.routed_token_sizes(limit)
    assert sizes[:9] == [1, 2, 3, 4, 5, 6, 7, 8, 9] and sizes[-1] == limit
    assert max(b / a for a, b in zip(sizes[7:], sizes[8:])) <= 1 + 1 / limit_plans.ROUTED_TOKEN_SIZES_PER_DOUBLING
    routes = limit_plans.routed_expert_plan(experts, top_k, limit, ep)
    assert len(routes) == limit_plans.ROUTED_EXPERT_ROUTES
    assert {route["distribution"] for route in routes} == {"balanced", "skewed", "padding_edge", "concentrated"}
    assert {route["num_tokens"] for route in routes} <= set(sizes)
    assert max(route["num_tokens"] for route in routes) == limit
    for route in routes:
        assert set(route["ranks"]) == ({"hottest", "coldest"} if ep > 1 else {"only"})


def test_l2_cache_state_plans_pair_every_routed_expert_setting(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["l2_cache_states.py", "--output", str(tmp_path)])
    l2_cache_states.main()
    checked_in = sorted(l2_cache_states.PLANS.iterdir())
    assert [p.name for p in checked_in] == sorted(p.name for p in tmp_path.iterdir())
    for path in checked_in:
        assert path.read_text() == (tmp_path / path.name).read_text()
    job = json.loads((l2_cache_states.PLANS / "job.json").read_text())
    registered = json.loads((t.PLANS / "job.json").read_text())
    evicted, kept = job["invocations"][::2], job["invocations"][1::2]
    settings = [i["name"] for i in registered["invocations"] if "-moe" in i["name"] and "smoke" not in i["name"]]
    assert [i["name"] for i in evicted[len(l2_cache_states.SMOKE_CHECKS):]] == [f"{s}-l2_evicted" for s in settings]
    for first, second in zip(evicted, kept):
        assert second["name"] == first["name"].replace("l2_evicted", "l2_kept")
        assert first["module"] == "frontier.profiling.moe.main" and Path(second["script"]).is_file()
        assert (first["args"], first["expected_rows"]) == (second["args"], second["expected_rows"])
        args = first["args"]
        config = json.loads(Path(f"data/config/models/{args[args.index('--models') + 1]}.json").read_text())
        ep = int(args[args.index("--expert_parallel_sizes") + 1])
        sweep = RouteSweep(
            json.loads(Path(args[args.index("--routing_input_file") + 1]).read_text())["routes"],
            config["num_experts"],
            config["num_experts_per_tok"],
        )
        cases = list(sweep.cases(ep))
        assert len(cases) == first["expected_rows"]
        if "smoke" in first["name"]:
            continue
        rows_per_count = Counter(case["num_tokens"] for case in cases)
        assert min(rows_per_count[n] for n in l2_cache_states.SMALL_TOKEN_COUNTS) >= 7 * len(cases[0]["route"]["ranks"])


def test_grouped_gemm_lane_registration(tmp_path):
    grouped_gemm_lanes.write_plans(tmp_path)
    registered = grouped_gemm_lanes.PLANS
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(p.name for p in registered.iterdir())
    for path in registered.iterdir():
        assert (tmp_path / path.name).read_bytes() == path.read_bytes()


def test_grouped_gemm_lanes_measured_by_the_profiler():
    job = json.loads((grouped_gemm_lanes.PLANS / "job.json").read_text())
    assert job["environment"]["devices"] == ["NVIDIA H200"]
    assert job["common_args"][job["common_args"].index("--num_gpus") + 1] == "1"
    settings = Counter()
    assert job["invocations"][0]["name"].startswith("smoke-")
    for call in job["invocations"]:
        args = dict(zip(call["args"][::2], call["args"][1::2], strict=True))
        assert call["module"] == "frontier.profiling.moe.main" and args["--profiled_ep_rank"] == "extremes"
        assert 0 < call["expected_seconds"] < call["timeout_s"]
        model, method = args["--models"], args["--profile_method"]
        tp, ep = int(args["--num_tensor_parallel_workers"]), int(args["--expert_parallel_sizes"])
        config = SimpleNamespace(**json.loads(Path(f"data/config/models/{model}.json").read_text()))
        sweep = RouteSweep.read(Path(args["--routing_input_file"]), config)
        cases = list(sweep.cases(ep))  # Validates listed ranks against rank_extremes for every assignment.
        assert len(cases) == call["expected_rows"] == 2 * len(sweep.rows)
        routes_by_cell, rows_by_cell = defaultdict(set), defaultdict(set)
        for case in cases:
            tokens, rank = case["num_tokens"], case["ep_rank"]
            ids = expert_ids(case["route"], sweep.experts, sweep.top_k)
            assert tokens in (1, 2) and ids.shape == (tokens, sweep.top_k)
            assert ids.min() >= 0 and ids.max() < sweep.experts
            choices = np.sort(ids, axis=1)
            assert (np.diff(choices, axis=1) > 0).all()
            counts = np.bincount(ids.ravel(), minlength=sweep.experts).reshape(ep, -1)[rank]
            lane = MoELoadImbalanceInput(
                tokens, len(counts), config.hidden_size, config.moe_intermediate_size, sweep.top_k,
                expert_token_counts=counts.tolist(), tensor_parallel_size=tp,
            )
            cell = (tokens, round(lane.expert_utilization * len(counts)))
            # Renaming a route or permuting slots of a token is not another assignment.
            routes_by_cell[cell].add(tuple(map(tuple, choices)))
            rows_by_cell[cell].add(lane.total_routed_tokens)
        if call["name"].startswith("smoke-"):
            assert not settings and call["stop_on_failure"] and 0 < len(sweep.rows) < 4
            continue
        settings[model, tp, ep, method] += 1
        for tokens in (1, 2):
            for active in (1, 2, 3):
                cell = (tokens, active)
                assert len(routes_by_cell[cell]) >= 4, (call["name"], cell)
                assert rows_by_cell[cell] == set(range(active, tokens * active + 1)), (call["name"], cell)
    assert settings == {
        (model, tp, ep, method): 1
        for model, tp in (("Qwen3-235B-A22B", 1), ("Qwen3-235B-A22B", 8), ("Qwen3-30B-A3B-tiny", 1))
        for ep in (2, 4) for method in ("cuda_event", "record_function")
    }
