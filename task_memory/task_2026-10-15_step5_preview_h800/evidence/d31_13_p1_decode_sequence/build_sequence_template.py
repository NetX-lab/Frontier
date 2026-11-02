"""Build the decode-sequence template (collective order and native compute gaps) for the P1 benchmark.

Input: the Item 5 native DP4 compact kernel exports (all 32 ranks, decode-only steps, 9-13 requests per
engine, CUDA graph capture size 16). Output: one position per native collective kernel in forward order,
with the median device gap that precedes it across every rank and step. The first position's gap is the
step head (host work and DP skew), not compute, so the replay starts it at zero. Negative medians (the
TP all-reduce that starts before the combine ends) become zero.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_layer_gaps import skeleton  # noqa: E402

import gzip  # noqa: E402

OPS = {'T': 'tp_all_reduce', 'A': 'dp_dispatch', 'R': 'dp_combine'}


def main(output, paths):
    sequence, gaps, steps = None, None, 0
    for path in paths:
        for rank in json.load(gzip.open(path)):
            for step in rank['steps']:
                if step['context']:
                    continue
                events, first, _ = skeleton(step)
                labels = ''.join(e[2] for e in events)
                if sequence is None:
                    sequence, gaps = labels, [[] for _ in labels]
                if labels != sequence:
                    raise ValueError(f'{path}: collective order differs from the first step')
                previous = first
                for i, (start, duration, _) in enumerate(events):
                    gaps[i].append(start - previous)
                    previous = start + duration
                steps += 1
    if sequence[-1] != 'A' or sequence.count('R') != sequence.count('A') - 1:
        raise ValueError('Expected one dispatch per combine plus a terminal logits all-gather')
    positions = []
    for i, label in enumerate(sequence):
        op = 'tp_logits_all_gather' if i == len(sequence) - 1 else OPS[label]
        gap = 0.0 if i == 0 else max(0.0, float(np.median(gaps[i])))
        positions.append(dict(op=op, gap_before_us=round(gap, 3)))
    template = dict(
        description='Native Step-5 decode collective order with median preceding device gaps',
        source=dict(exports=paths, rank_steps=steps, capture_size=16, data_parallel_size=4,
                    tensor_parallel_size=8, requests_per_engine='9-13'),
        positions=positions)
    Path(output).write_text(json.dumps(template, indent=1) + '\n')
    counts = {op: sum(p['op'] == op for p in positions) for op in set(p['op'] for p in positions)}
    print(json.dumps(dict(rank_steps=steps, positions=len(positions), counts=counts,
                          total_gap_us=round(sum(p['gap_before_us'] for p in positions), 1)), indent=1))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
