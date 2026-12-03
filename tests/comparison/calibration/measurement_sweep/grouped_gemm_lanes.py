"""Register H200 grouped GEMM calls with few active local experts at one and two tokens."""

import argparse
from itertools import product
import json
from pathlib import Path

from frontier.profiling.common.profile_method import normalize_profile_method
from tests.comparison.calibration.measurement_sweep import generate, l2_cache_states, tables as t

PLANS = Path(__file__).resolve().parent / "grouped_gemm_lane_plans"
TOKEN_COUNTS = (1, 2)
ACTIVE_EXPERT_COUNTS = (1, 2, 3)
ROUTES_PER_COUNT = 4


def lane_route(experts, top_k, ep, tokens, active, rows, offset):
    """Cycle through `active` experts on an extreme rank and spread the other rows evenly."""
    width = experts // ep
    # A tie goes to the first hottest or last coldest rank, even if all loads are equal.
    target = 0 if rows * ep >= tokens * top_k else ep - 1
    others = [rank for rank in reversed(range(ep)) if rank != target]
    local, remote = 0, 0
    base = set(range(top_k))
    edits = []
    for token in range(tokens):
        # Split the lane's rows as evenly as possible across tokens. Cycling modulo `active`
        # reuses an expert only on a different token; `offset` rotates IDs within each rank.
        count = rows // tokens + (token < rows % tokens)
        choices = {target * width + (offset + i % active) % width for i in range(local, local + count)}
        for i in range(remote, remote + top_k - count):
            expert, rank_index = divmod(i, len(others))
            choices.add(others[rank_index] * width + (offset + expert) % width)
        local += count
        remote += top_k - count
        # The listed-route format starts each token at IDs 0..top_k-1 (stride=0).
        # Keep their common IDs and replace only the missing choices, without slot collisions.
        for slot, dest in zip(sorted(base - choices), sorted(choices - base), strict=True):
            edits.append([token, slot, dest])
    return dict(
        route_id=f"lane-a{active}-r{rows}-offset{offset}", num_tokens=tokens, distribution="split",
        active_experts=experts, local_choices=top_k, remote_start=experts, hot_tokens=0,
        stride=0, reassignments=edits,
    )


def lane_routes(experts, top_k, ep):
    routes = []
    for tokens, active, offset in product(TOKEN_COUNTS, ACTIVE_EXPERT_COUNTS, range(ROUTES_PER_COUNT)):
        # At two tokens, cover every row count from `active` (no reuse) to 2 * `active` (full reuse).
        rows = active + offset % (tokens * active - active + 1)
        routes.append(lane_route(experts, top_k, ep, tokens, active, rows, offset))
    return generate.with_profiled_ranks(routes, experts, top_k, ep)


def write_plans(out):
    out.mkdir(parents=True, exist_ok=True)
    job = json.loads((t.PLANS / "job.json").read_text())
    row_counts = {}
    invocations = []
    for source in job["invocations"]:
        if source["module"] != "frontier.profiling.moe.main":
            continue
        args = dict(zip(source["args"][::2], source["args"][1::2], strict=True))
        model, ep = args["--models"], int(args["--expert_parallel_sizes"])
        name = source["name"]
        smoke = name.startswith("smoke-")
        if ep == 1 or (smoke and name not in l2_cache_states.SMOKE_CHECKS):
            continue
        file = f"{'smoke-' if smoke else ''}{model}-ep{ep}.json"
        if file not in row_counts:
            config = json.loads(Path(f"data/config/models/{model}.json").read_text())
            routes = lane_routes(config["num_experts"], config["num_experts_per_tok"], ep)
            if smoke:
                routes = [next(r for r in routes if r["num_tokens"] == n) for n in TOKEN_COUNTS]
            generate.dump(out / file, {"routes": routes})
            row_counts[file] = sum(len(r["ranks"]) for r in routes)
        method = args["--profile_method"]
        # Use the historical method name for the registered wall-time allowance, including
        # its kernel trace multiplier. Pass the current spelling to the profiler itself.
        call = generate.invocation(
            name, model, int(args["--num_tensor_parallel_workers"]), ep, method,
            f"{l2_cache_states.SUITE}/{PLANS.name}/{file}", row_counts[file],
            source["old_wall_seconds_per_row"], source["old_mean_kernel_ms"], source["source_ep"], limits=None,
        )
        call["args"][call["args"].index("--profile_method") + 1] = normalize_profile_method(method)
        call["stop_on_failure"] = smoke
        invocations.append(call)
    generate.dump(out / "job.json", dict(job, invocations=invocations))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=PLANS)
    write_plans(cli.parse_args().output)


if __name__ == "__main__":
    main()
