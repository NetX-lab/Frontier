"""Histogram of the per-DP-lane CUDA graph capture size over native formal decode time (D31.13 P1 widths)."""
import bisect, collections, json, math, sys
import numpy as np
sys.path.insert(0, '/data/ycfeng/tmp/d31_routing_estimate')
from estimate01 import CASES, CAPTURE_SIZES, SAMPLE_S, native_requests

out = {}
for case, spec in CASES.items():
    hist = collections.Counter()
    for repeat in (1, 2, 3):
        requests, (start, stop) = native_requests(spec['stage'], repeat)
        for t in np.arange(start, stop, SAMPLE_S):
            live = sum(1 for times, _ in requests if times[0] <= t < times[-1])
            if live:
                hist[CAPTURE_SIZES[bisect.bisect_left(CAPTURE_SIZES, math.ceil(live / spec['dp']))]] += 1
    total = sum(hist.values())
    out[case] = {str(k): round(v / total, 4) for k, v in sorted(hist.items())}
print(json.dumps(out, indent=1))
json.dump(out, open('lane_width_histogram.json', 'w'), indent=1)
