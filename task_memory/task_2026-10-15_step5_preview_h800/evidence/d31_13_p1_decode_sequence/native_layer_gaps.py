"""Native decode collective skeleton and inter-collective gaps from the Item 5 DP4 trace exports.

For every exported rank and decode step, the device kernels are reduced to the ordered sequence of
collective kernels (A = NCCL dispatch all-gather, R = NCCL combine reduce-scatter, T = FlashInfer
one-shot TP all-reduce). The gap before each collective is the device time from the end of the
previous collective to its start (compute kernels plus launch slack). Output: the sequence pattern
and, per pattern position, the median/p10/p90 of collective duration and preceding gap.
"""
import gzip
import json
import statistics
import sys
from collections import Counter, defaultdict

import numpy as np


def classify(name):
    if 'ncclDevKernel_AllGather' in name:
        return 'A'
    if 'ncclDevKernel_ReduceScatter' in name:
        return 'R'
    if 'allreduce_fusion_kernel' in name:
        return 'T'
    return None


def skeleton(step):
    events = []
    for start, dur, name, kind in step['kernels']:
        if kind != 'kernel':
            continue
        label = classify(name)
        if label:
            events.append((start, dur, label))
    events.sort()
    first = min(k[0] for k in step['kernels'] if k[3] == 'kernel')
    last = max(k[0] + k[1] for k in step['kernels'] if k[3] == 'kernel')
    return events, first, last


def main(paths, output):
    patterns = Counter()
    gaps = defaultdict(list)
    durs = defaultdict(list)
    heads, tails, spans = [], [], []
    sequence = None
    for path in paths:
        for rank in json.load(gzip.open(path)):
            for step in rank['steps']:
                if step['context'] != 0:
                    continue
                events, first, last = skeleton(step)
                pattern = ''.join(e[2] for e in events)
                patterns[pattern] += 1
                if sequence is None:
                    sequence = pattern
                if pattern != sequence:
                    continue
                prev_end = first
                for i, (start, dur, label) in enumerate(events):
                    gaps[i].append(start - prev_end)
                    durs[i].append(dur)
                    prev_end = start + dur
                heads.append(events[0][0] - first)
                tails.append(last - prev_end)
                spans.append(last - first)
    stats = lambda v: dict(median=float(np.median(v)), p10=float(np.percentile(v, 10)), p90=float(np.percentile(v, 90)), n=len(v))
    positions = [dict(index=i, label=sequence[i], gap_before_us=stats(gaps[i]), duration_us=stats(durs[i]))
                 for i in range(len(sequence))]
    result = dict(paths=paths, patterns={k[:40] + '...' + k[-40:] + f' len={len(k)}': v for k, v in patterns.items()},
                  sequence=sequence, head_us=stats(heads), tail_us=stats(tails), step_span_us=stats(spans),
                  positions=positions)
    with open(output, 'w') as sink:
        json.dump(result, sink, indent=1)
    print(json.dumps({k: v for k, v in result.items() if k != 'positions'}, indent=1))


if __name__ == '__main__':
    main(sys.argv[2:], sys.argv[1])
