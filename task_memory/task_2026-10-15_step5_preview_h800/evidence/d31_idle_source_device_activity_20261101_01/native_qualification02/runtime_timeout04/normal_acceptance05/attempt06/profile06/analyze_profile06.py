"""Summarize the profiling run: per-group wall time by role and the top functions per phase."""
import io
import json
from pathlib import Path
import pstats
import statistics
import sys

ROOT = Path(__file__).resolve().parent
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 40


def per_group(state):
    groups = state['groups']
    ends = [g['first_call_seconds'] for g in groups[1:]] + [state.get('run_seconds')]
    rows = []
    for group, end in zip(groups, ends):
        if end is None:
            continue
        rows.append(dict(role=group['role'], forward_group_id=group['forward_group_id'],
                         gathered_physical_rows=group['gathered_physical_rows'], seconds=end - group['first_call_seconds']))
    return rows


def main():
    state = json.loads((ROOT / 'profile_state.json').read_text())
    print(json.dumps({k: state.get(k) for k in ('status', 'stop_reason', 'stopped_phase', 'construction_seconds',
                                                 'run_seconds', 'position_calls')}))
    rows = per_group(state)
    for role in ('PREFILL', 'DECODE'):
        seconds = [r['seconds'] for r in rows if r['role'] == role]
        if seconds:
            print(role, dict(groups=len(seconds), median_s=round(statistics.median(seconds), 2),
                             min_s=round(min(seconds), 2), max_s=round(max(seconds), 2), total_s=round(sum(seconds), 1)))
    for phase in ('construction', 'run'):
        path = ROOT / f'{phase}.pstats'
        if not path.exists():
            continue
        for key in ('tottime', 'cumulative'):
            stream = io.StringIO()
            stats = pstats.Stats(str(path), stream=stream)
            stats.sort_stats(key).print_stats(LIMIT)
            print(f'===== {phase} by {key}')
            print(stream.getvalue())


if __name__ == '__main__':
    main()
