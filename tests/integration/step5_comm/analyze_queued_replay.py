"""Compare numeric and profiler observations of the D31 b16 queue diagnostic.

All durations are microseconds. Profiler timestamps are compared only within one
rank's capture. Combined outer residual never identifies graph head or tail.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics


def distribution(values):
    if not values:
        return None
    mean = statistics.fmean(values)
    return dict(count=len(values), median=statistics.median(values), mean=mean,
                sample_cv=statistics.stdev(values) / mean if len(values) > 1 and mean else None,
                minimum=min(values), maximum=max(values))


def numeric_stats(row):
    ranks = row['per_rank_call_us']
    groups = row['group_ranks']
    maximum = [max(sample) for sample in zip(*ranks)]
    group_min = [max(min(ranks[r][i] for r in group) for group in groups)
                 for i in range(len(ranks[0]))]
    return dict(phase=row['phase'], pass_index=row['pass'],
                max_rank=distribution(maximum), group_min=distribution(group_min),
                queue_failures=sum(not flag for flags in row['per_rank_queue_held'] for flag in flags),
                sleep_us_range=[min(row['per_rank_queue_sleep_us']), max(row['per_rank_queue_sleep_us'])])


def decompose(rank, sample, count):
    """Retain invalid samples; derive only durations with the same local scope."""
    result = dict(rank=rank['rank'], host=rank['host'], repeat=sample['repeat'],
                  skipped=sample['skipped'], queue_held=sample['queue_held'],
                  enqueue_us=sample['enqueue_us'], call_us=sample['call_us'],
                  errors=list(rank['errors']))
    incomplete = [index for index, event in enumerate(rank['events'])
                  if not all(key in event for key in ('name', 'kind', 'start_us', 'end_us'))
                  or not all(isinstance(event[key], (int, float)) and math.isfinite(event[key])
                             for key in ('start_us', 'end_us'))]
    if incomplete:
        result['errors'].append(f'Partial profiler events prevent attribution: {incomplete}')
        return result
    scopes = [e for e in rank['events'] if e.get('kind') == 'scope' and e.get('name') == sample['scope']]
    if sample['skipped'] or len(scopes) != 1:
        result['errors'].append('Missing unique completed CPU attribution scope')
        return result
    scope = scopes[0]
    device = [e for e in rank['events'] if e.get('kind') == 'device'
              and e['start_us'] >= scope['start_us'] and e['end_us'] <= scope['end_us']]
    kernels = sorted([e for e in device if 'nccl' in e['name'].lower()
                      and 'allgather' in e['name'].lower()], key=lambda e: e['start_us'])
    sleeps = [e for e in device if 'sleep' in e['name'].lower()
              or e['name'] == "at::cuda::(anonymous namespace)::spin_kernel(long)"]
    result.update(selected_kernel_count=len(kernels), device_event_count=len(device), sleep_count=len(sleeps))
    if len(kernels) != count:
        result['errors'].append(f'Expected {count} AllGather kernels, observed {len(kernels)}')
        return result
    busy = sum(e['end_us'] - e['start_us'] for e in kernels)
    envelope = kernels[-1]['end_us'] - kernels[0]['start_us']
    total = sample['event_total_us']
    result.update(event_total_us=total, kernel_busy_us=busy, kernel_envelope_us=envelope,
                  internal_gaps_us=envelope-busy, outer_residual_us=total-envelope,
                  first_kernel_us=kernels[0]['end_us']-kernels[0]['start_us'],
                  later_kernel_median_us=statistics.median(
                      [e['end_us']-e['start_us'] for e in kernels[1:]]) if count > 1 else None)
    if envelope < busy or total < envelope:
        result['errors'].append('Negative duration closure; retained without clamping')
    if len(sleeps) == 1 and sleeps[0]['end_us'] <= kernels[0]['start_us']:
        result['sleep_end_to_first_kernel_us'] = kernels[0]['start_us']-sleeps[0]['end_us']
    else:
        result['errors'].append('Missing unique preceding sleep landmark')
    for key in ('kernel_busy_us', 'kernel_envelope_us', 'internal_gaps_us', 'outer_residual_us'):
        result['per_call_'+key] = result[key] / count
    return result


def analyze(directory):
    numeric = [numeric_stats(json.loads(line)) for line in (directory/'measurements.jsonl').read_text().splitlines()]
    diagnostics = [json.loads(line) for line in (directory/'queued_diagnostics.jsonl').read_text().splitlines()]
    samples = []
    for row in diagnostics:
        for rank in row['per_rank']:
            for sample in rank['samples']:
                samples.append(dict(phase=row['phase'], pass_index=row['pass'], calls_per_repeat=row['calls_per_repeat'],
                                    **decompose(rank, sample, row['calls_per_repeat'])))
    phase_stats = {}
    for phase in ('before5', 'single1', 'after5'):
        rows = [s for s in samples if s['phase'] == phase]
        fields = ('call_us', 'per_call_kernel_busy_us', 'per_call_kernel_envelope_us',
                  'per_call_internal_gaps_us', 'per_call_outer_residual_us', 'first_kernel_us',
                  'later_kernel_median_us', 'sleep_end_to_first_kernel_us')
        phase_stats[phase] = dict(samples=len(rows), queue_failures=sum(r['queue_held'] is False for r in rows),
            skipped=sum(r['skipped'] for r in rows), samples_with_errors=sum(bool(r['errors']) for r in rows),
            all_observed_rank_samples={key:distribution([r[key] for r in rows if r.get(key) is not None]) for key in fields})
    return dict(units='microseconds', numeric=numeric, diagnostics=phase_stats, samples=samples,
                interpretation='All samples retained; descriptive rank pooling, not a price or DP endpoint. '
                'Outer residual combines both boundaries. Sleep landmark includes event overhead. '
                'Inter-rank GPU start simultaneity and intrinsic NCCL cost remain unverified.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args()
    report=analyze(args.directory)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'analysis.json').write_text(json.dumps(report,indent=2)+'\n')
    fields=list(dict.fromkeys(key for row in report['samples'] for key in row))
    with (args.output/'samples.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n')
        writer.writeheader()
        writer.writerows(report['samples'])
    print(json.dumps({key:report[key] for key in ('units','numeric','diagnostics','interpretation')},indent=2))


if __name__ == '__main__':
    main()
