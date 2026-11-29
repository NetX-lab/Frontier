"""Run the routed-expert profiler without its L2 eviction before each observation.

`frontier.profiling.moe.main` reads twice the L2 size before every timed call, so each call starts with its
weights and activations out of the L2 cache. This entry replaces that read with a counted no-op before the
profiler is imported. Each timed call then starts with what the previous call left in the cache, which is how
the MoE tables were measured before the eviction was added. It takes the profiler's own arguments and runs on
one GPU in the profiler's own process (`--disable_ray --num_gpus 1`): a worker process would import the
profiler again without this replacement.
"""

import runpy
import sys

# Started by path, this directory leads the import path; its modules (`tables`, `compare`, `generate`) must not
# answer for packages of the same name that the profiler's dependencies import.
sys.path.pop(0)

from frontier.profiling.common import l2_cache  # noqa: E402

skipped_evictions = 0


def keep_l2_cache():
    global skipped_evictions
    skipped_evictions += 1


l2_cache.l2_cache_eviction = lambda: keep_l2_cache
runpy.run_module("frontier.profiling.moe.main", run_name="__main__", alter_sys=True)
print(f"L2_EVICTIONS_SKIPPED={skipped_evictions}", flush=True)
if not skipped_evictions:
    raise SystemExit("The profiler asked for no L2 eviction, so this table does not differ from the profiler's own")
