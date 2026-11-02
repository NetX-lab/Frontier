"""Native PREFILL-stage latency split by overlap with the previous request's post-prefill phase.

D31.12, CPU only. For each formal request of the three repetitions, the PREFILL stage is the
proxy prefill submit -> prefill response interval. The previous request's post-prefill phase
(KV pull plus the first decode step) is its prefill response -> client first token interval.
A request "overlaps" when the previously submitted request's first token arrives after this
request's prefill submit. Frontier values come from the ge08 request metrics.

Usage: prefill_overlap.py <output.json>
"""
import csv
import json
import statistics
import sys

STAGES = {'h200_64': 'h200_64_sweep02', 'h200_32': 'h200_32_sweep03'}
NATIVE = '/data/ycfeng/tmp/step5_d31_workload_20261027/{stage}/stage/evidence/replay/{name}.jsonl'
FRONTIER = '/data/ycfeng/tmp/d31_ge08/{case}/metrics/stepfun_ai_step_5_preview/online_serving/{case}/request_metrics.csv'
W01_Q2 = '/data/ycfeng/tmp/d31_e05_run/{case}_w01_q2/metrics/stepfun_ai_step_5_preview/online_serving/{case}/request_metrics.csv'
FORMAL = 'fixed-6144-1024-req128-qps1-formal'
DECOMPOSITION = ('request_waiting_time_prefill', 'cluster_prefill_computation', 'prefill_e2e_time',
                 'ttft_kv_transfer', 'client_ttft', 'tpot_computation')


def stats(values):
    ordered = sorted(values)
    pick = lambda q: ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1) + 0.5))]
    return dict(n=len(values), mean=round(statistics.mean(values), 1), p50=round(pick(0.5), 1),
                p95=round(pick(0.95), 1), min=round(ordered[0], 1), max=round(ordered[-1], 1))


def native_rows(stage):
    client = {}
    with open(NATIVE.format(stage=stage, name='client_requests')) as source:
        for line in source:
            row = json.loads(line)
            client[row['request_id']] = row
    rows = []
    with open(NATIVE.format(stage=stage, name='proxy_requests')) as source:
        for line in source:
            row = json.loads(line)
            if 'prefill_response_monotonic' not in row or row['request_id'] not in client:
                continue
            if client[row['request_id']].get('first_token_monotonic') is None:
                continue
            rows.append(dict(
                request_id=row['request_id'],
                submit=row['http_capture']['attempts']['prefill']['submit_monotonic'],
                response=row['prefill_response_monotonic'],
                first_token=client[row['request_id']].get('first_token_monotonic'),
                client_ttft_ms=client[row['request_id']].get('ttft_ms'),
            ))
    rows.sort(key=lambda r: r['submit'])
    return rows


def main(output):
    result = {}
    for case, stage in STAGES.items():
        rows = native_rows(stage)
        groups = {'no_overlap': [], 'overlap': []}
        for previous, current in zip(rows, rows[1:]):
            if not current['request_id'].startswith(FORMAL):
                continue
            overlap_ms = (previous['first_token'] - current['submit']) * 1e3
            groups['overlap' if overlap_ms > 0 else 'no_overlap'].append((current, overlap_ms))
        bins = {}
        for group in groups.values():
            for current, overlap_ms in group:
                edge = max(-200, min(300, int(overlap_ms // 50) * 50))
                bins.setdefault(edge, []).append((current['response'] - current['submit']) * 1e3)
        formal = [r for r in rows if r['request_id'].startswith(FORMAL)]
        assert len(formal) == 384 and sum(len(g) for g in groups.values()) == 384
        with open(FRONTIER.format(case=case)) as source:
            frontier = list(csv.DictReader(source))
        decomposition = {}
        for run, path in (('w01_q2', W01_Q2), ('ge08', FRONTIER)):
            with open(path.format(case=case)) as source:
                run_rows = list(csv.DictReader(source))
            decomposition[run] = {column: stats([float(r[column]) for r in run_rows]) for column in DECOMPOSITION}
        result[case] = dict(
            frontier_decomposition_ms=decomposition,
            native_prefill_stage_ms_by_overlap_50ms_bin={str(edge): stats(bins[edge]) for edge in sorted(bins)},
            native_all=dict(
                prefill_stage_ms=stats([(r['response'] - r['submit']) * 1e3 for r in formal]),
                post_prefill_ms=stats([(r['first_token'] - r['response']) * 1e3 for r in formal]),
                client_ttft_ms=stats([r['client_ttft_ms'] for r in formal])),
            **{f'native_{name}': dict(
                prefill_stage_ms=stats([(r['response'] - r['submit']) * 1e3 for r, _ in group]),
                client_ttft_ms=stats([r['client_ttft_ms'] for r, _ in group]),
                overlap_ms=stats([o for _, o in group]) if name == 'overlap' else None)
               for name, group in groups.items() if group},
            frontier_ge08=dict(
                prefill_ms=stats([float(r['prefill_e2e_time']) for r in frontier]),
                post_prefill_ms=stats([float(r['client_ttft']) - float(r['prefill_e2e_time']) for r in frontier]),
                client_ttft_ms=stats([float(r['client_ttft']) for r in frontier])),
        )
    with open(output, 'w') as sink:
        json.dump(result, sink, indent=1)
        sink.write('\n')
    print(json.dumps(result, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
