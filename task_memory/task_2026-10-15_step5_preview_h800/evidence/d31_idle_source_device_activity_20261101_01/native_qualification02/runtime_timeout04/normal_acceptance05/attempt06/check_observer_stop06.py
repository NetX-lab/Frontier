"""Check that observe_runtime02.py stops on SIGTERM/SIGINT with complete exports.

The real frontier modules are imported, but SimulationConfig, Simulator and the two
priced methods are replaced by fakes, so no model is loaded or priced. Each scenario
runs the copied entry in a child process under a temporary root.
"""
import gzip
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

SOURCE_ENTRY = Path('/data/ycfeng/tmp/d31_11_runtime_recovery_20261101_04/observe_runtime02.py')
REPO = '/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify'
SCRATCH = Path('/data/ycfeng/tmp/d31_accept05/observer_stop_check06')

CHILD = r'''
import importlib.util, os, signal, sys, time
from types import SimpleNamespace
root, scenario = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location('observer', os.path.join(root, 'observe_runtime02.py'))
observer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(observer)
Predictor = observer.SklearnMoEExecutionTimePredictor

replica = SimpleNamespace(moe_routing_distribution_type='position_cyclic', attn_tensor_parallel_size=8)
cluster = SimpleNamespace(replica_config=replica, execution_time_predictor_config=SimpleNamespace(enable_dummy_mode=False))
config = SimpleNamespace(seed=0, get_clusters=lambda: {'PREFILL': cluster, 'DECODE': cluster})
observer.SimulationConfig.create_from_cli_args = staticmethod(lambda: config)

def interval(start, length):
    return SimpleNamespace(start=start, length=length)

def source(group, role_rows):
    lanes = tuple(SimpleNamespace(lane_id=i, intervals=(interval(0, rows),), physical_rows=rows,
        gating_runtime_context='standalone_legacy', forward_group_id=group, graph_mode='FULL', source_batch_id=4 * group + i)
        for i, rows in enumerate(role_rows))
    return SimpleNamespace(source_lanes=lanes, gathered_physical_rows=sum(role_rows), live_rows=sum(role_rows),
                           policy_id='position_cyclic')

predictor = SimpleNamespace(_cluster_type=SimpleNamespace(name='DECODE'), _replica_config=replica,
    _active_measurement_type=SimpleNamespace(value='KERNEL_ONLY'), _step5_ffn_costs={'moe_grouped_gemm': {'exact_lookup': True}},
    _step5_layer_metadata=SimpleNamespace(attention_spec=SimpleNamespace(global_layer_id=3)))
calls = {'position': 0}

def kill():
    os.kill(os.getpid(), signal.SIGTERM if scenario != 'sigint_pricing' else signal.SIGINT)

def fake_operator(self, model_name, features, **kwargs):
    if scenario in ('sigterm_pricing', 'sigint_pricing') and calls['position'] == 7:
        kill()
    return 0.25

def fake_position(self, batch, lane, **kwargs):
    calls['position'] += 1
    Predictor._predict_step5_ffn_operator(self, 'moe_grouped_gemm', {'num_tokens': 4.0},
        gathered_width=lane.routing_source.gathered_physical_rows, ordered_counts=list(lane.local_token_counts), all_dummy=False)
    return 1.0

Predictor._predict_step5_position_execution = fake_position
Predictor._predict_step5_ffn_operator = fake_operator
real_frame = observer.MoESourceFrame

def frame_with_signal(*args, **kwargs):
    # Called inside the observer's recording of each new forward group.
    frame = real_frame(*args, **kwargs)
    if scenario == 'sigterm_recording' and calls['position'] == 4 and not calls.get('killed'):
        calls['killed'] = True
        kill()
    return frame

observer.MoESourceFrame = frame_with_signal

class FakeSimulator:
    def __init__(self, config):
        if scenario == 'sigterm_construction':
            kill()
            time.sleep(5)

    def run(self):
        group = 0
        while True:
            group += 1
            rows = (4, 4, 4, 4) if group % 3 else (6131 // 4, 6131 // 4, 6131 // 4, 6131 - 3 * (6131 // 4))
            lane = SimpleNamespace(routing_source=source(group, rows), ep_id=group % 32, local_token_counts=(group % 5, 1))
            Predictor._predict_step5_position_execution(predictor, None, lane, layer_id=3, include_attention=False,
                include_stage_owned=False, pipeline_stage=0)
            if scenario.startswith('external'):
                time.sleep(0.002)

observer.Simulator = FakeSimulator
raise SystemExit(observer.main('h200_64'))
'''


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(name):
    root = SCRATCH / name
    if root.exists():
        raise SystemExit(f'{root} already exists; choose a new scratch directory')
    normal = root / 'h200_64' / 'normal_init02'
    (normal / 'cache').mkdir(parents=True)
    shutil.copy2(SOURCE_ENTRY, root / 'observe_runtime02.py')
    argv = [sys.executable, '-B', '-m', 'frontier.main', '--replica_config_moe_routing_distribution_type', 'position_cyclic',
            '--metrics_config_cache_dir', str(normal / 'cache'), '--metrics_config_output_dir', 'unused',
            '--log_level', 'info', '--trace_request_generator_config_trace_file', str(root / 'trace.csv')]
    (normal / 'command.json').write_text(json.dumps(argv))
    (root / 'h200_64' / 'predictor_options02.json').write_text('{}')
    (normal / 'state01.json').write_text(json.dumps(dict(status='COMPLETE', normal_initialization_complete=True,
        seeded_keys_refit=0, command_sha256=digest(normal / 'command.json'),
        options_sha256=digest(root / 'h200_64' / 'predictor_options02.json'))))
    (root / 'child.py').write_text(CHILD)
    return root


def run(name, scenario, external_seconds=None):
    root = prepare(name)
    env = dict(os.environ, PYTHONPATH=REPO, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1',
               WANDB_DISABLED='true', VIDUR_DISABLE_WANDB='1')
    command = [sys.executable, '-B', str(root / 'child.py'), str(root), scenario]
    if external_seconds is not None:
        command = ['timeout', '-k', '60s', f'{external_seconds}s'] + command
    # A non-interactive background start ignores SIGINT; the entry must install its own handlers.
    result = subprocess.run(command, cwd=REPO, env=env, capture_output=True, text=True, timeout=120,
                            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_IGN))
    output = root / 'h200_64' / 'runtime02'
    state = json.loads((output / 'state01.json').read_text())
    report = dict(name=name, scenario=scenario, exit_code=result.returncode, status=state['status'],
                  stop_signal=state.get('stop_signal'), groups=state['observed_forward_groups'],
                  position_calls=state['successful_position_calls'], operator_calls=state['successful_operator_calls'],
                  recording_failures=len(state['recording_failures']), observation_verified=state['observation_verified'],
                  finished=bool(state.get('finished_at_utc')))
    for role in ('prefill', 'decode'):
        path = output / f'{role}_inputs.json.gz'
        report[f'{role}_inputs'] = len(json.loads(gzip.open(path, 'rt').read())['inputs']) if path.exists() else None
    forwards = gzip.open(output / 'source_forwards.jsonl.gz', 'rt').read().splitlines()
    queries = gzip.open(output / 'operator_queries.jsonl.gz', 'rt').read().splitlines()
    report.update(forward_rows=len(forwards), query_rows=len(queries),
                  forward_rows_parse=all(json.loads(row) for row in forwards),
                  query_rows_parse=all(json.loads(row) for row in queries))
    report['stderr_tail'] = result.stderr.strip().splitlines()[-1:] if result.returncode not in (1, 124) else []
    return report


def main():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    reports = [run('construction', 'sigterm_construction'), run('pricing_term', 'sigterm_pricing'),
               run('pricing_int', 'sigint_pricing'), run('recording', 'sigterm_recording')]
    reports += [run(f'external_{index:02d}', 'external', external_seconds=seconds)
                for index, seconds in enumerate((6, 6.3, 6.7, 7.1, 7.6, 8.2, 8.9, 9.5))]
    failures = []
    for report in reports:
        expected_inputs = report['scenario'] != 'sigterm_construction'
        ok = (report['status'] == 'STOPPED' and report['finished'] and report['recording_failures'] == 0
              and report['observation_verified'] and report['prefill_inputs'] is not None
              and report['decode_inputs'] is not None and report['forward_rows_parse'] and report['query_rows_parse']
              and report['stop_signal'] == ('SIGINT' if report['scenario'] == 'sigint_pricing' else 'SIGTERM')
              and (report['decode_inputs'] > 0) == expected_inputs
              and report['forward_rows'] == report['groups']
              and report['exit_code'] == (124 if report['scenario'] == 'external' else 1))
        report['pass'] = ok
        if not ok:
            failures.append(report['name'])
        print(json.dumps(report))
    print(json.dumps(dict(scenarios=len(reports), failures=failures)))
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
