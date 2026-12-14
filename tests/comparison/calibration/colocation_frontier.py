"""Run Frontier twice for a prepared co-location drain case, with normal frontier.main arguments.

Invoke as ``python -m tests.comparison.calibration.colocation_frontier <frontier args>``.
Use the prepared trace.csv and a new run directory's metrics/ as the output directory.
"""

import csv
import json
import math
from pathlib import Path
import subprocess
import sys

from frontier.request_generator.trace_replay_request_generator import MICROSECONDS_PER_SECOND
from tests.comparison.calibration.e2e_metrics_gap import require_written_after
from tests.comparison.calibration.pd_replay import canonical_workload, drain_servers


def arrivals(rows, completion):
    # Use the first canonical microsecond at or after completion. Add the original
    # integer offsets so neither the first delay nor any subsequent interval changes.
    scale = MICROSECONDS_PER_SECOND
    origin = math.ceil(completion * scale)
    return [(round(row['phase_arrived_at'] * scale) + (origin if row['role'] == 'formal' else 0)) / scale
            for row in rows]


def read_pass(directory, rows, schedule, servers):
    [truth] = (directory / 'metrics').rglob('metrics_ground_truth.jsonl')
    config_path = truth.with_name('config.json')
    ledger = truth.with_name('frontier_stage_batch_ledger.jsonl')
    for path in (truth, ledger):
        require_written_after(path, config_path)
    config = json.loads(config_path.read_text())
    cluster = config['cluster_config']
    if (config['sys_arch'] != 'co-location' or config['vllm_version'] != 'v0.28.0'
            or cluster['num_replicas'] != servers or cluster['cluster_scheduler_config']['name'] != 'round_robin'):
        raise ValueError('Frontier config differs from prepared co-location placement')
    # Compare both effective configs, excluding only the two paths unique to each pass.
    trace = Path(config['request_generator_config'].pop('trace_file'))
    output = Path(config['metrics_config'].pop('output_dir'))
    if trace.name != 'trace.csv' or trace.parent / truth.parent.relative_to(directory) != output:
        raise ValueError('Frontier config does not name this pass and its derived trace')
    with (directory / trace.name).open(newline='') as stream:
        derived = list(csv.DictReader(stream))
    if len(derived) != len(rows) or any(
            float(actual['arrived_at']) != arrival or any(int(actual[key]) != template[key]
            for key in ('num_prefill_tokens', 'num_decode_tokens'))
            for actual, template, arrival in zip(derived, rows, schedule)):
        raise ValueError('Derived Frontier trace differs from the prepared phase schedule')
    placed, issued, completed = set(), set(), {}
    expected = set(range(len(rows)))
    pending_warmup = {r["frontier_request_id"] for r in rows if r["role"] == "warmup"}
    with truth.open() as stream:
        for line in stream:
            event = json.loads(line)
            kind = event['event_type']
            if kind not in ('request_arrival', 'request_completion'):
                continue
            k = int(event['request_id'])
            if (k not in expected or rows[k]['frontier_request_id'] != k
                    or event['arrived_at'] != schedule[k] or any(event[name] != rows[k][name]
                    for name in ('num_prefill_tokens', 'num_decode_tokens'))):
                raise ValueError('Frontier event differs from prepared request or phase schedule')
            if kind == 'request_arrival':
                if k in issued or event['time_s'] != schedule[k]:
                    raise ValueError('Duplicate or mistimed Frontier arrival')
                if rows[k]['role'] == 'formal' and pending_warmup:
                    raise ValueError('Frontier formal arrival precedes warm-up completion')
                issued.add(k)
            else:
                end = event['completed_at']
                if k not in issued or k in completed or not schedule[k] <= end or event['time_s'] != end:
                    raise ValueError('Invalid Frontier completion')
                completed[k] = end
                pending_warmup.discard(k)
    with ledger.open() as stream:
        for line in stream:
            batch = json.loads(line)
            for request in batch['request_ids']:
                k = int(request)
                if (k not in completed or batch['cluster_type'] != 'MONOLITHIC'
                        or batch['replica_id'] != k % servers
                        or not schedule[k] <= batch['stage_start_ts'] <= batch['stage_end_ts'] <= completed[k]):
                    raise ValueError('Frontier stage ledger disagrees with placement or request lifetime')
                placed.add(k)
    if placed != expected or completed.keys() != expected:
        raise ValueError('Incomplete Frontier completions or placements')
    return completed, config


def verify_replay(directory, rows, servers):
    warm = [row for row in rows if row['role'] == 'warmup']
    ends, config = read_pass(directory / 'warmup', warm, arrivals(warm, 0), servers)
    schedule = arrivals(rows, max(ends.values()))
    full_ends, full_config = read_pass(directory, rows, schedule, servers)
    if full_config != config or any(full_ends[k] != end for k, end in ends.items()):
        raise ValueError('Warm-up and full replay configurations or actual warm-up completions differ')
    return schedule


def main(args):
    trace_flag = '--trace_request_generator_config_trace_file'
    metrics_flag = '--metrics_config_output_dir'
    if args.count(trace_flag) != 1 or args.count(metrics_flag) != 1:
        raise ValueError('Specify exactly one prepared trace and metrics output directory')
    trace_file = Path(args[args.index(trace_flag) + 1]).resolve()
    workload, _, warm = canonical_workload(trace_file.parent)
    servers = drain_servers(workload)
    if not servers or trace_file.name != workload['trace']['file']:
        raise ValueError('Expected a prepared co-location drain trace')
    rows = json.loads((trace_file.parent / 'request_ids.json').read_text())['rows']
    metrics = Path(args[args.index(metrics_flag) + 1]).resolve()
    if metrics.name != 'metrics':
        raise ValueError('Expected a fresh run directory with output under metrics/')
    directory = metrics.parent
    directory.mkdir(parents=True, exist_ok=False)
    (directory / 'warmup').mkdir()

    def run_pass(root, templates, schedule):
        trace = root / 'trace.csv'
        with trace.open('x', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(workload['trace']['fields'])
            for row, arrival in zip(templates, schedule):
                writer.writerow([f'{arrival:.6f}', row['num_prefill_tokens'], row['num_decode_tokens']])
        command = list(args)
        command[command.index(trace_flag) + 1] = str(trace)
        command[command.index(metrics_flag) + 1] = str(root / 'metrics')
        subprocess.run([sys.executable, '-B', '-m', 'frontier.main', *command], check=True)

    run_pass(directory / 'warmup', warm, arrivals(warm, 0))
    ends, _ = read_pass(directory / 'warmup', warm, arrivals(warm, 0), servers)
    run_pass(directory, rows, arrivals(rows, max(ends.values())))
    verify_replay(directory, rows, servers)


if __name__ == '__main__':
    main(sys.argv[1:])
