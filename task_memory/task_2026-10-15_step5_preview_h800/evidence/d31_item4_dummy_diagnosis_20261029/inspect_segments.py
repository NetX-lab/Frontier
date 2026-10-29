"""Diagnostic bounds anchored between two observed blocking KV resets."""
import bisect
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import statistics

base = Path('/data/ycfeng/tmp/step5_d31_workload_20261027/h200_64_hostprobe01/stage/evidence')
summary = json.loads((base / 'replay/canonical_summary.json').read_text())
bounds = {b['boundary']: b['observations'][-1] for b in summary['idle_boundaries']}
windows = []
for repetition in summary['repetitions']:
    f = repetition['phases']['formal']
    offset = f['origin_wall'] - f['origin_monotonic']
    windows.append(tuple(bounds[f'after_repeat{repetition["repeat"]:02d}_{phase}']['monotonic'] + offset
                         for phase in ('warmup', 'formal')))
segments = []
by_ordinal = defaultdict(dict)
for path in sorted((base / 'nodes').glob('*/host_probe/prefill_*.jsonl.gz')):
    with gzip.open(path, 'rt') as stream:
        header = json.loads(next(stream))
        records = [json.loads(line) for line in stream]
    dp, tp = header['dp_rank'], header['tp_rank']
    for wi, (lo, hi) in enumerate(windows):
        rows = [r for r in records if r['kind'] == 'step' and 'launch' in r and lo <= r['wall_ns'] / 1e9 <= hi]
        for r in rows:
            by_ordinal[wi, r['sync']['ordinal']][dp, tp] = r
        resets = [i for i, r in enumerate(rows) if 'first_sync' in r.get('zero', {})]
        for left, right in zip(resets, resets[1:]):
            rr = rows[left:right + 1]
            origin = rr[0]['launch']
            starts, ends = [], []
            cursor = 0.0
            for i, r in enumerate(rr):
                cursor += r['gap_ms'] if i else 0
                starts.append(cursor)
                cursor += r['span_ms']
                ends.append(cursor)
            lower = max((r['launch'] - origin) / 1e6 - starts[i] for i, r in enumerate(rr))
            z = rr[-1]['zero']
            upper = (z['first_sync'] - origin) / 1e6 - ends[-2]
            if z['prior_pending']:
                lower = max(lower, (z['first_enter'] - origin) / 1e6 - ends[-2])
            result = dict(dp=dp, tp=tp, window=wi, first_ordinal=rr[0]['sync']['ordinal'],
                          last_ordinal=rr[-1]['sync']['ordinal'], steps=len(rr),
                          lower_offset_ms=lower, upper_offset_ms=upper, feasible=lower <= upper)
            if lower <= upper:
                earlier_dummy_ends = []
                low_max, high_max = 0, 0
                for i, r in enumerate(rr):
                    host = (r['launch'] - origin) / 1e6
                    if r['dummy']:
                        low_max = max(low_max, len(earlier_dummy_ends) - bisect.bisect_right(earlier_dummy_ends, host - lower))
                        high_max = max(high_max, len(earlier_dummy_ends) - bisect.bisect_right(earlier_dummy_ends, host - upper))
                        earlier_dummy_ends.append(ends[i])
                result.update(max_preceding_dummy_pending_low=low_max, max_preceding_dummy_pending_high=high_max)
            segments.append(result)
# Cohort mode: use all TP/DP participants, never infer all-dummy from one idle rank.
groups = {k: v for k, v in by_ordinal.items() if len(v) == 32}
mode_stats = defaultdict(lambda: defaultdict(list))
for (wi, ordinal), cohort in sorted(groups.items()):
    mixed = any(not r['dummy'] for r in cohort.values())
    previous = groups.get((wi, ordinal - 1))
    for (dp, tp), r in cohort.items():
        if not r['dummy']:
            continue
        mode = 'mixed_dummy' if mixed else 'all_dummy'
        metrics = mode_stats[mode]
        metrics['device_span_ms'].append(r['span_ms'])
        metrics['launch_to_execute_exit_ms'].append((r['exit'] - r['launch']) / 1e6)
        metrics['dp_reduce_ms'].append((r['sync']['reduce_exit'] - r['sync']['reduce_enter']) / 1e6)
        metrics['before_dp_reduce_ms'].append((r['sync']['reduce_enter'] - r['enter']) / 1e6)
        metrics['dp_reduce_to_launch_ms'].append((r['launch'] - r['sync']['reduce_exit']) / 1e6)
        if previous is not None:
            metrics['previous_exit_to_enter_ms'].append((r['enter'] - previous[dp, tp]['exit']) / 1e6)
            metrics['launch_interval_ms'].append((r['launch'] - previous[dp, tp]['launch']) / 1e6)

def stats(values):
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    return dict(n=len(values), mean=statistics.fmean(values), p50=statistics.median(values),
                p90=ordered[int(.9 * (len(ordered) - 1))], max=max(values))
feasible = [r for r in segments if r['feasible']]
result = dict(segment_count=len(segments), feasible_count=len(feasible),
              infeasible_gap_ms=stats([r['lower_offset_ms'] - r['upper_offset_ms'] for r in segments if not r['feasible']]),
              maxima_histogram=dict(Counter(str((r['max_preceding_dummy_pending_low'], r['max_preceding_dummy_pending_high'])) for r in feasible)),
              segments=segments,
              cohort_groups=len(groups),
              cohort_stats={mode: {key: stats(v) for key, v in metrics.items()} for mode, metrics in mode_stats.items()})
out = Path('/data/ycfeng/tmp/d31_item4_20261029/native/segment_bounds.json')
out.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({k: v for k, v in result.items() if k != 'segments'}, indent=2))
