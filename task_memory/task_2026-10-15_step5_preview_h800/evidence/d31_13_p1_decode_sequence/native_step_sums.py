"""Per-rank per-step sums of native decode collective durations by layer role (D31.13 P1 design input)."""
import gzip, json, sys
import numpy as np
from native_layer_gaps import skeleton

def main(output, paths):
    rows = []
    for path in paths:
        for rank in json.load(gzip.open(path)):
            for step in rank['steps']:
                if step['context']:
                    continue
                events, first, last = skeleton(step)
                labels = ''.join(e[2] for e in events)
                assert labels.startswith('T' * 9 + 'A') and len(labels) == 450, labels[:20]
                moe = events[9:449]
                a = [moe[5 * l][1] for l in range(88)]
                r = [moe[5 * l + 1][1] for l in range(88)]
                t1 = [moe[5 * l + 2][1] for l in range(88)]
                rows.append(dict(dp=rank['dp'], tp=rank['tp'], decode=step['decode'], first_a=a[0], rest_a=sum(a[1:]),
                                 a_median=float(np.median(a[1:])), r_sum=sum(r), r_median=float(np.median(r)),
                                 t1_sum=sum(t1), t1_median=float(np.median(t1))))
    keys = ['first_a', 'rest_a', 'a_median', 'r_sum', 'r_median', 't1_sum', 't1_median']
    result = {k: dict(mean=float(np.mean([x[k] for x in rows])), median=float(np.median([x[k] for x in rows]))) for k in keys}
    result['rows'] = len(rows)
    result['decode_counts'] = sorted({x['decode'] for x in rows})
    json.dump(result, open(output, 'w'), indent=1)
    print(json.dumps(result, indent=1))

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
