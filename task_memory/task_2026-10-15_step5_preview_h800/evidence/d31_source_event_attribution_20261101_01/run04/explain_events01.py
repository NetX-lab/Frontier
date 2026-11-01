"""Predict each traced CUDA_EVENT interval from host event-record times and GPU stream backlog; observation only."""
import json, statistics, sys
from pathlib import Path

root = Path(sys.argv[1])
attribution = json.loads((root / 'attribution.json').read_text())['attribution']
summary = {}
for entry in attribution:
    label = f"group_{entry['group']}_{entry['order_index']}_traced"
    events = json.loads((root / 'traces' / f'{label}.json').read_text())['traceEvents']
    bound = tuple(entry['binding']['bound'])
    stream = sorted((e for e in events if e.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset')
                     and ((e.get('args') or {}).get('device'), (e.get('args') or {}).get('stream')) == bound),
                    key=lambda e: e['ts'])
    scopes = {e['name']: e for e in events if e.get('cat') == 'user_annotation'}
    for operator, record in entry['operators'].items():
        rows = []
        for row in record['rows']:
            scope = scopes[f"d31attr|{operator}|{row['ordinal']}"]
            calls = sorted((e for e in events if e.get('cat') in ('cuda_runtime', 'cuda_driver')
                            and e.get('tid') == scope['tid'] and e['ts'] > scope['ts']
                            and e['ts'] + e['dur'] < scope['ts'] + scope['dur']), key=lambda e: e['ts'])
            records = [c for c in calls if c['name'].startswith('cudaEventRecord')]
            assert len(records) == 2, (label, operator, row['ordinal'], [c['name'] for c in calls])
            owned = {(a[2], a[3]) for a in row['activity']}
            first = min(a[2] for a in row['activity'])
            last = max(a[2] + a[3] for a in row['activity'])
            before = [e for e in stream if e['ts'] < first and (e['ts'], e['dur']) not in owned]
            previous = max(before, key=lambda e: e['ts'] + e['dur']) if before else None
            previous_end = previous['ts'] + previous['dur'] if previous else float('-inf')
            start_enqueued = records[0]['ts'] + records[0]['dur']
            end_enqueued = records[1]['ts'] + records[1]['dur']
            predicted = max(end_enqueued, last) - max(start_enqueued, previous_end)
            rows.append(dict(ordinal=row['ordinal'], event_us=row['event_us'], predicted_us=predicted,
                             error_us=row['event_us'] - predicted, backlog_us=previous_end - start_enqueued,
                             host_record_to_launch_us=next(c['ts'] for c in calls if c.get('args', {}).get('correlation')
                                                           and any(w in c['name'] for w in ('Launch', 'Memcpy', 'Memset'))) - start_enqueued,
                             previous=None if previous is None else previous['name'][:60],
                             kernel_end_vs_end_record_us=last - end_enqueued))
        errors = [abs(r['error_us']) for r in rows]
        backlogged = [r for r in rows if r['backlog_us'] > 0]
        summary.setdefault(operator, []).append(dict(
            variant=label, samples=len(rows), median_abs_error_us=statistics.median(errors), max_abs_error_us=max(errors),
            within_2us=sum(e <= 2 for e in errors), backlogged_at_start=len(backlogged),
            event_median_backlogged=statistics.median([r['event_us'] for r in backlogged]) if backlogged else None,
            event_median_idle=statistics.median([r['event_us'] for r in rows if r['backlog_us'] <= 0]) if len(backlogged) < len(rows) else None,
            host_record_to_launch_median_us=statistics.median(r['host_record_to_launch_us'] for r in rows),
            previous_names=sorted({r['previous'] for r in rows if r['previous']})[:3], rows=rows))
(root / 'event_model01.json').write_text(json.dumps(summary, indent=1) + '\n')
for operator, variants in summary.items():
    for v in variants:
        print(operator, v['variant'], 'n', v['samples'], 'med|err|', round(v['median_abs_error_us'], 2), 'max|err|',
              round(v['max_abs_error_us'], 2), '<=2us', v['within_2us'], 'backlogged', v['backlogged_at_start'],
              'ev_med backlogged/idle', v['event_median_backlogged'] and round(v['event_median_backlogged'], 2),
              v['event_median_idle'] and round(v['event_median_idle'], 2),
              'host rec->launch', round(v['host_record_to_launch_median_us'], 1), v['previous_names'])
