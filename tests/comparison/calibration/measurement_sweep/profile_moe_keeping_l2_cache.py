"""Measure the sweep's ordinary CUDA-event MoE calls with the L2 cache kept.

For `cuda_event`, the profiler normally reads twice the L2 size before each timed call.
This entry replaces the read with a counted no-op before importing the profiler. For
`record_function`, the profiler already keeps L2: the count stays zero and this entry
exits with a message after profiling. Use `frontier.profiling.moe.main` directly for those
kernel-only tables. For this entry, pass `--disable_ray --num_gpus 1` so the timed calls
run in the process that installed the replacement.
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
