"""Count the DP-wave forwards that PREFILL engines run between consecutive prefills.

D31.13, diagnostic only (D31.10), CPU only, existing data (a native host-probe stage such as
`h200_64_hostprobe01`). The k-th DP all-reduce ordinal is the same forward on every PREFILL
engine, so ordinals join the engines (TP rank 0 of each engine). For each 6128-token
single-request prefill B and the previous one A:

- `forwards_between`: ordinal(B) - ordinal(A);
- `tail_forwards`: forwards of A's wave from A's ordinal to the wave end, inclusive. The wave
  ends after ordinal n when every engine's host enters its next step more than `IDLE_MS` after
  leaving step n; `None` when B joined A's wave before it ended;
- `a_paired_ms`: device span of B's engine's step at A's ordinal (it runs with A's prefill);
- `tail_device_ms`: device span of B's engine's steps strictly between A and B;
- for formal requests, joined through the proxy record (engine and time window):
  `wave_end_after_a_response_ms`, the host exit of the wave's last step on engine 0 (the proxy
  node, same clock) minus A's prefill response, and `a_first_token_after_wave_end_ms`, A's
  client first token (end of its KV pull and first decode step) minus that wave end.

Usage: prefill_wave_steps.py <stage_dir> <output.json>
"""
import collections
import glob
import gzip
import json
import statistics
import sys

FORMAL = 'fixed-6144-1024-req128-qps1-formal'
PREFILL_TOKENS = 6128
IDLE_MS = 50.0


def stats(values):
    ordered = sorted(values)
    if not ordered:
        return None
    pick = lambda q: ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1) + 0.5))]
    return dict(n=len(values), mean=round(statistics.mean(values), 1), p10=round(pick(0.1), 1),
                p50=round(pick(0.5), 1), p90=round(pick(0.9), 1), min=round(ordered[0], 1),
                max=round(ordered[-1], 1))


def proxy_requests(replay):
    client = {}
    with open(f'{replay}/client_requests.jsonl') as source:
        for line in source:
            row = json.loads(line)
            client[row['request_id']] = row
    offsets, requests = [], []
    with open(f'{replay}/proxy_requests.jsonl') as source:
        for line in source:
            row = json.loads(line)
            offsets.append(row['proxy_arrival_time'] - row['proxy_arrival_monotonic'])
            first = client.get(row['request_id'], {}).get('first_token_monotonic')
            if 'prefill_response_monotonic' not in row or first is None:
                continue
            requests.append(dict(
                request_id=row['request_id'],
                engine=int(row['kv_transfer_params']['remote_engine_id'].rsplit('_dp', 1)[1]),
                submit=row['http_capture']['attempts']['prefill']['submit_monotonic'],
                response=row['prefill_response_monotonic'], first_token=first))
    assert max(offsets) - min(offsets) < 0.01
    return statistics.median(offsets), requests


def load_engines(stage, proxy_offset):
    """{engine: {ordinal: step}} for TP rank 0, host stamps in seconds of the proxy clock."""
    engines = {}
    for path in sorted(glob.glob(f'{stage}/evidence/nodes/*/host_probe/prefill_*.jsonl.gz')):
        with gzip.open(path, 'rt') as source:
            header = json.loads(source.readline())
            if header['tp_rank'] != 0:
                continue
            shift = (header['wall_ns'] - header['perf_ns']) / 1e9 - proxy_offset
            steps = {}
            for line in source:
                row = json.loads(line)
                if row.get('kind') != 'step' or 'sync' not in row or 'exit' not in row or row.get('profile'):
                    continue
                steps[row['sync']['ordinal']] = dict(
                    dummy=row['dummy'], reqs=row.get('reqs'), tokens=row.get('tokens'),
                    enter=row['enter'] / 1e9 + shift, exit=row['exit'] / 1e9 + shift,
                    span=row.get('span_ms') or 0.0)
        assert header['dp_rank'] not in engines
        engines[header['dp_rank']] = steps
    return engines


def main(stage, output):
    offset, requests = proxy_requests(f'{stage}/evidence/replay')
    engines = load_engines(stage, offset)
    ordinals = sorted(set.intersection(*(set(s) for s in engines.values())))
    idle_after = {n for n, nxt in zip(ordinals, ordinals[1:])
                  if all((engines[e][nxt]['enter'] - engines[e][n]['exit']) * 1e3 > IDLE_MS for e in engines)}
    prefills = sorted((n, e) for e, steps in engines.items() for n, s in steps.items()
                      if not s['dummy'] and s['reqs'] == 1 and s['tokens'] == PREFILL_TOKENS)

    def request_of(n, e):
        enter = engines[e][n]['enter']
        found = [r for r in requests if r['engine'] == e and r['submit'] - 0.05 <= enter <= r['response']]
        return found[0] if len(found) == 1 else None

    records = []
    for (n_a, e_a), (n_b, e_b) in zip(prefills, prefills[1:]):
        ends = [n for n in ordinals if n_a <= n < n_b and n in idle_after]
        wave_end = ends[0] if ends else None
        record = dict(n_a=n_a, n_b=n_b, engine_a=e_a, engine_b=e_b, forwards_between=n_b - n_a,
                      tail_forwards=None if wave_end is None else wave_end - n_a + 1,
                      a_paired_ms=engines[e_b][n_a]['span'],
                      tail_device_ms=round(sum(engines[e_b][n]['span'] for n in ordinals if n_a < n < n_b), 1))
        a, b = request_of(n_a, e_a), request_of(n_b, e_b)
        if a and b and b['request_id'].startswith(FORMAL):
            record.update(request_a=a['request_id'], request_b=b['request_id'])
            if wave_end is not None:
                end = engines[0][wave_end]['exit']
                record.update(wave_end_after_a_response_ms=round((end - a['response']) * 1e3, 1),
                              a_first_token_after_wave_end_ms=round((a['first_token'] - end) * 1e3, 1))
        records.append(record)
    formal = [r for r in records if 'request_b' in r]
    steady = [r for r in records if r['forwards_between'] == 16]
    result = dict(
        stage=stage, ordinals=len(ordinals), idle_boundaries=len(idle_after), prefill_steps=len(prefills),
        formal_pairs=len(formal),
        forwards_between_counts=dict(sorted(collections.Counter(r['forwards_between'] for r in formal).items())),
        tail_forwards_counts={str(k): v for k, v in sorted(collections.Counter(r['tail_forwards'] for r in formal).items(),
                                                           key=lambda kv: (kv[0] is None, kv[0] or 0))},
        a_paired_ms=stats([r['a_paired_ms'] for r in formal]),
        tail_device_ms_when_16_forwards=stats([r['tail_device_ms'] for r in steady if 'request_b' in r]),
        all_dummy_forward_span_ms=stats([engines[e][n]['span'] for n in ordinals for e in engines
                                         if all(engines[x][n]['dummy'] for x in engines)]),
        wave_end_after_a_response_ms=stats([r['wave_end_after_a_response_ms'] for r in formal
                                            if 'wave_end_after_a_response_ms' in r]),
        a_first_token_after_wave_end_ms=stats([r['a_first_token_after_wave_end_ms'] for r in formal
                                               if 'a_first_token_after_wave_end_ms' in r]),
        records=records,
    )
    with open(output, 'w') as sink:
        json.dump(result, sink, indent=1)
        sink.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'records'}, indent=1))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
