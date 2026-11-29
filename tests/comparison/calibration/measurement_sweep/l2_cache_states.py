"""Routed-expert settings of the registered job, each measured with the L2 cache evicted and kept.

Every MoE setting of `plans/job.json` is run twice, back to back: by the profiler itself, which evicts the L2
cache before each timed call, and by `profile_moe_keeping_l2_cache.py`, which keeps it. The two tables of a
setting hold the same calls, so they differ in the cache state alone. Each setting's route file is the
registered one plus more routes at small token counts, where the registered plans hold one to four rows per
count: balanced and skewed assignments at every count, strided assignments that vary the active experts at one
count, and split assignments that load two expert-parallel ranks.
"""

import argparse
import json
import math
from pathlib import Path

from tests.comparison.calibration.measurement_sweep import generate, tables as t

HERE = Path(__file__).resolve().parent
PLANS = HERE / "l2_cache_state_plans"
SUITE = "tests/comparison/calibration/measurement_sweep"
# Every count up to 16, then the decode CUDA graph capture sizes of the gate scenarios and their midpoints.
SMALL_TOKEN_COUNTS = (*range(1, 17), 20, 24, 28, 32, 40, 48, 56, 64)
STRIDES = (1, 2, 4)
SPLIT_LOCAL_CHOICES = (1, 2, 4)
# The split routes are the same global assignment at EP 1, 2 and 4: local choices in the first rank of EP4,
# the other choices from the second rank of EP2 onwards.
LARGEST_EP = 4
CACHE_STATES = {
    "l2_evicted": {"module": "frontier.profiling.moe.main"},
    "l2_kept": {"script": f"{SUITE}/profile_moe_keeping_l2_cache.py"},
}
SMOKE_CHECKS = ("smoke-moe-cuda_event-ep4", "smoke-moe-kernel_only-ep4")


def small_routes(experts, k):
    whole = dict(active_experts=experts, local_choices=k, remote_start=experts, hot_tokens=0)
    for n in SMALL_TOKEN_COUNTS:
        yield dict(num_tokens=n, route_id="cyclic", distribution="balanced", **whole)
        if n > 1:
            yield dict(whole, num_tokens=n, route_id="hot", distribution="skewed", hot_tokens=n)
        for stride in STRIDES:
            yield dict(whole, num_tokens=n, route_id=f"stride-{stride}", distribution="strided", stride=stride)
        for local in SPLIT_LOCAL_CHOICES:
            yield dict(
                num_tokens=n,
                route_id=f"split-r{local}",
                distribution="split",
                active_experts=experts // LARGEST_EP,
                local_choices=local,
                remote_start=experts // 2,
                hot_tokens=0,
            )


def routes_of_setting(registered, experts, k, ep):
    listed = {(r["route_id"], r["num_tokens"]) for r in registered}
    added = [r for r in small_routes(experts, k) if (r["route_id"], r["num_tokens"]) not in listed]
    return registered + generate.with_profiled_ranks(added, experts, k, ep)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=PLANS)
    out = cli.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    registered_job = json.loads((t.PLANS / "job.json").read_text())
    cases = json.loads(t.MATRIX.read_text())["cases"]
    configs = {
        c["model"]["frontier_model_name"]: json.loads(Path(c["model"]["config"]).read_text()) for c in cases.values()
    }
    smoke, full = [], []
    for registered in registered_job["invocations"]:
        if registered["module"] != "frontier.profiling.moe.main":
            continue
        name, args = registered["name"], list(registered["args"])
        is_smoke = name in SMOKE_CHECKS
        if name.startswith("smoke-") and not is_smoke:
            continue
        rows = registered["expected_rows"]
        seconds = registered["expected_seconds"]
        if not is_smoke:
            config = configs[args[args.index("--models") + 1]]
            experts, k = config["num_experts"], config["num_experts_per_tok"]
            ep = int(args[args.index("--expert_parallel_sizes") + 1])
            file = args.index("--routing_input_file") + 1
            routes = routes_of_setting(json.loads(Path(args[file]).read_text())["routes"], experts, k, ep)
            generate.dump(out / f"{name}.json", {"routes": routes})
            args[file] = f"{SUITE}/{PLANS.name}/{name}.json"
            rows = sum(len(route["ranks"]) for route in routes)
            # The registered allowance per row, which the registered run stayed below in every setting.
            seconds = math.ceil(seconds * rows / registered["expected_rows"])
        for state, entry in CACHE_STATES.items():
            (smoke if is_smoke else full).append(
                dict(
                    name=f"{name}-{state}",
                    **entry,
                    args=args,
                    expected_rows=rows,
                    expected_seconds=seconds,
                    timeout_s=max(180, 4 * seconds),
                    stop_on_failure=is_smoke,
                )
            )
    generate.dump(
        out / "job.json",
        dict(
            environment=registered_job["environment"],
            archive_traces_only=True,
            common_args=registered_job["common_args"],
            invocations=smoke + full,
        ),
    )


if __name__ == "__main__":
    main()
