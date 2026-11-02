"""Split each native G PREFILL stage into host, device-backlog and device-execution parts.

D31.13, diagnostic only (D31.10), CPU only, existing data. Input: the native host-probe run
`h200_64_hostprobe01` (same workload and engine settings as sweep02; probe perturbation PASS).

For every formal request, the proxy record names the PREFILL DP engine (`remote_engine_id`
suffix `_dpN`). On that engine's TP rank 0 the real step with exactly one request of 6128 tokens
whose entry lies between the proxy submit and the prefill response is the request's prefill
step. Its host-probe stamps split the PREFILL stage (proxy submit -> prefill response):

- `to_entry`: proxy submit -> step entry (HTTP, API server, engine-core scheduling and the end
  of the engine's previous host step);
- `device_wait`: the first side-storage hook's `.tolist()` (entry -> return) when the previous
  step's device work is still pending; the host waits here until its own GPU has run the
  queued work (for example the dummy steps of the DP wave);
- `host_rest`: the remaining entry -> launch time (other hooks, input preparation, DP sync);
- `span`: device time from the launch event to the end of the step's main-stream work. It
  includes waits inside the step's EP collectives for the other engines;
- `after_device`: launch + span -> prefill response (output processing and HTTP).

The previous request's post-prefill phase (its prefill response -> its client first token)
contains its KV pull and its first decode step. `overlap_ms` is how long that phase runs after
this request's proxy submit, as in `prefill_overlap.py`; `pull_in_span` is the part of that
phase that lies inside this request's device span.

Clocks: the proxy, the client and PREFILL engine 0 run on one node and share
CLOCK_MONOTONIC. Other engines are mapped through the wall clock (probe header
`wall_ns - perf_ns`, proxy `proxy_arrival_time - proxy_arrival_monotonic`); the check
`entry >= submit` and `launch + span <= response` bounds the cross-node error.

Usage: prefill_stage_decomposition.py <stage_dir> <output.json>
"""
import glob
import gzip
import json
import statistics
import sys

FORMAL = 'fixed-6144-1024-req128-qps1-formal'
PREFILL_TOKENS = 6128


def stats(values):
    ordered = sorted(values)
    pick = lambda q: ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1) + 0.5))]
    return dict(n=len(values), mean=round(statistics.mean(values), 1), p10=round(pick(0.1), 1),
                p50=round(pick(0.5), 1), p90=round(pick(0.9), 1), min=round(ordered[0], 1),
                max=round(ordered[-1], 1))


def proxy_offset_s(replay):
    offsets = []
    with open(f'{replay}/proxy_requests.jsonl') as source:
        for line in source:
            row = json.loads(line)
            offsets.append(row['proxy_arrival_time'] - row['proxy_arrival_monotonic'])
    spread = max(offsets) - min(offsets)
    assert spread < 0.01, f'proxy wall-monotonic offset drifts by {spread:.4f} s'
    return statistics.median(offsets)


def engine_steps(stage, proxy_offset):
    """Real 6128-token single-request steps of TP rank 0 per PREFILL DP engine, proxy clock (s)."""
    steps = {}
    for path in sorted(glob.glob(f'{stage}/evidence/nodes/*/host_probe/prefill_*.jsonl.gz')):
        with gzip.open(path, 'rt') as source:
            header = json.loads(source.readline())
            if header['tp_rank'] != 0:
                continue
            shift = (header['wall_ns'] - header['perf_ns']) / 1e9 - proxy_offset
            rows = []
            for line in source:
                row = json.loads(line)
                if (row.get('kind') != 'step' or row.get('dummy') or row.get('profile')
                        or row.get('reqs') != 1 or row.get('tokens') != PREFILL_TOKENS
                        or not row.get('launch') or 'exit' not in row):
                    continue
                to_s = lambda ns: ns / 1e9 + shift
                zero = row.get('zero') or {}
                device_wait = 0.0
                if zero.get('prior_pending'):
                    device_wait = (zero['first_sync'] - zero['first_enter']) / 1e6
                rows.append(dict(enter=to_s(row['enter']), launch=to_s(row['launch']),
                                 span_ms=row['span_ms'], device_wait_ms=device_wait,
                                 prior_pending=bool(zero.get('prior_pending'))))
        assert header['dp_rank'] not in steps, f'two TP rank 0 files for engine {header["dp_rank"]}'
        steps[header['dp_rank']] = (abs(shift) > 1.0, rows)
    return steps


def main(stage, output):
    replay = f'{stage}/evidence/replay'
    offset = proxy_offset_s(replay)
    client = {}
    with open(f'{replay}/client_requests.jsonl') as source:
        for line in source:
            row = json.loads(line)
            client[row['request_id']] = row
    requests = []
    with open(f'{replay}/proxy_requests.jsonl') as source:
        for line in source:
            row = json.loads(line)
            if 'prefill_response_monotonic' not in row or row['request_id'] not in client:
                continue
            if client[row['request_id']].get('first_token_monotonic') is None:
                continue
            requests.append(dict(
                request_id=row['request_id'],
                engine=int(row['kv_transfer_params']['remote_engine_id'].rsplit('_dp', 1)[1]),
                submit=row['http_capture']['attempts']['prefill']['submit_monotonic'],
                response=row['prefill_response_monotonic'],
                first_token=client[row['request_id']]['first_token_monotonic']))
    requests.sort(key=lambda r: r['submit'])
    steps = engine_steps(stage, offset)
    records, unmatched = [], []
    for previous, current in zip(requests, requests[1:]):
        if not current['request_id'].startswith(FORMAL):
            continue
        cross_node, rows = steps[current['engine']]
        candidates = [s for s in rows if current['submit'] - 0.05 <= s['enter'] <= current['response']]
        if len(candidates) != 1:
            unmatched.append(dict(request_id=current['request_id'], candidates=len(candidates)))
            continue
        (step,) = candidates
        device_end = step['launch'] + step['span_ms'] / 1e3
        pull_start, pull_end = previous['response'], previous['first_token']
        records.append(dict(
            request_id=current['request_id'],
            engine=current['engine'],
            previous_engine=previous['engine'],
            cross_node_clock=cross_node,
            stage_ms=(current['response'] - current['submit']) * 1e3,
            to_entry_ms=(step['enter'] - current['submit']) * 1e3,
            device_wait_ms=step['device_wait_ms'],
            host_rest_ms=(step['launch'] - step['enter']) * 1e3 - step['device_wait_ms'],
            span_ms=step['span_ms'],
            after_device_ms=(current['response'] - device_end) * 1e3,
            overlap_ms=(pull_end - current['submit']) * 1e3,
            pull_in_span_ms=max(0.0, min(pull_end, device_end) - max(pull_start, step['launch'])) * 1e3,
        ))
    parts = ('stage_ms', 'to_entry_ms', 'device_wait_ms', 'host_rest_ms', 'span_ms', 'after_device_ms')
    groups = {
        'all': records,
        'no_overlap': [r for r in records if r['overlap_ms'] <= 0],
        'overlap': [r for r in records if r['overlap_ms'] > 0],
        'pull_in_span_le_10ms': [r for r in records if r['pull_in_span_ms'] <= 10],
        'pull_in_span_gt_100ms': [r for r in records if r['pull_in_span_ms'] > 100],
        'same_node_clock': [r for r in records if not r['cross_node_clock']],
    }
    bins = {}
    for r in records:
        edge = max(-200, min(300, int(r['overlap_ms'] // 50) * 50))
        bins.setdefault(edge, []).append(r)
    result = dict(
        stage=stage,
        proxy_wall_minus_monotonic_s=offset,
        formal_requests=sum(1 for r in requests if r['request_id'].startswith(FORMAL)),
        matched=len(records),
        unmatched=unmatched,
        clock_check=dict(
            min_to_entry_ms=round(min(r['to_entry_ms'] for r in records), 2),
            min_after_device_ms=round(min(r['after_device_ms'] for r in records), 2),
            min_to_entry_ms_same_node=round(min((r['to_entry_ms'] for r in groups['same_node_clock']), default=float('nan')), 2)),
        groups={name: {part: stats([r[part] for r in rows]) for part in parts + ('overlap_ms', 'pull_in_span_ms')}
                for name, rows in groups.items() if rows},
        by_overlap_50ms_bin={str(edge): {part: round(statistics.mean(r[part] for r in rows), 1) for part in parts}
                             | dict(n=len(rows)) for edge, rows in sorted(bins.items())},
        records=records,
    )
    with open(output, 'w') as sink:
        json.dump(result, sink, indent=1)
        sink.write('\n')
    printable = {k: v for k, v in result.items() if k != 'records'}
    print(json.dumps(printable, indent=1))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
