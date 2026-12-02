"""Exercise passive diagnostics with local files, real Python processes and faults."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

import pytest

from tests.comparison.calibration import native_pd_diagnostics as diag, native_pd_worker
from tests.unit.test_native_pd_worker import exercise

BOOTSTRAP = Path(__file__).resolve().parents[1] / 'integration/step5_pd/diagnostics_bootstrap'
# The values of the h200_32 Job A run definition.
SETTINGS = {'heartbeat_interval_s': 10, 'poll_interval_s': 1, 'startup_stall_s': 600,
            'cloud_check_timeout_s': 2, 'finish_wait_s': 10, 'failure_record_timeout_s': .2,
            'server_log_max_bytes': 134217728, 'record_max_bytes': 4194304,
            'stack_max_bytes': 2097152, 'copy_chunk_bytes': 1048576, 'copy_bytes_per_poll': 8388608}


def wait_for(condition, timeout=5):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, 'local child or diagnostics did not make progress'
        time.sleep(.02)


def monitor(tmp_path, **values):
    local, shared, cloud = [tmp_path / key for key in ('local', 'stage/diagnostics/run', 'cloud')]
    local.mkdir(parents=True)
    cloud.mkdir()
    settings = SETTINGS | {'heartbeat_interval_s': .05, 'poll_interval_s': .02,
                               'startup_stall_s': .1, 'cloud_check_timeout_s': .05,
                               'finish_wait_s': .1} | values
    observer = diag.Monitor({'settings': settings, 'local': str(local), 'shared': str(shared),
                             'output': str(shared / 'nodes/test'), 'cloud': str(cloud),
                             'worker_pid': os.getpid()})
    control = {'worker_pid': os.getpid(), 'worker_start_ticks': diag.process(os.getpid())['start_ticks'],
               'stage': 'native_start', 'group': None}
    return observer, control


def test_heartbeat_has_process_states_wait_channels_memory_and_cloud_response(tmp_path, monkeypatch):
    observer, control = monitor(tmp_path)
    reads = []
    original = diag.command_line
    monkeypatch.setattr(diag, 'command_line', lambda pid: reads.append(pid) or original(pid))
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], start_new_session=True)
    try:
        control |= {'group': child.pid, 'server_launch_s': time.monotonic(), 'startup_ready': True}
        assert observer.tick(control)
        wait_for(lambda: observer.cloud_check.result is not None)
        observer.last_beat = 0
        observer.tick(control)
        rows = [json.loads(line) for line in (observer.output / 'heartbeat.jsonl').read_text().splitlines()]
        last = rows[-1]
        assert last['time'].endswith('Z') and last['wall_time_ns'] > 0
        assert last['stage'] == 'native_start'
        [server] = last['server_processes']
        assert server['pid'] == child.pid and server['state'] in ('R', 'S') and 'wchan' in server
        assert 'time.sleep(30)' in server['cmdline'] and reads == [child.pid]
        assert sum(server['threads'].values()) >= 1
        assert all(key.split(' ', 1)[0] in 'RSDTtZXI' for key in server['threads'])
        assert last['worker']['pid'] == os.getpid()
        assert 'values' in last['memory_cgroup'] or 'errors' in last['memory_cgroup']
        assert last['cloud_check']['last_completed']['status'] == 'responsive'
        child.terminate(); child.wait(timeout=5)
        observer.last_beat = 0
        observer.tick(control)
        last = json.loads((observer.output / 'heartbeat.jsonl').read_text().splitlines()[-1])
        assert last['server_processes'][0]['state'] == 'dead'
        assert 'early_exit' in observer.seen
    finally:
        if child.poll() is None:
            child.kill(); child.wait(timeout=5)


@pytest.mark.parametrize('version', [1, 2])
def test_memory_cgroup_resolves_mount_root_and_reports_oom_counters(tmp_path, version):
    proc = tmp_path / 'proc'
    (proc / '123').mkdir(parents=True)
    mount = tmp_path / 'memory'
    mount.mkdir()
    if version == 2:
        (proc / '123/cgroup').write_text('0::/container\n')
        names = {'memory.current': '8192', 'memory.max': '16384', 'memory.events': 'oom 2\noom_kill 1'}
        entry = f'25 1 0:22 /container {mount} rw - cgroup2 cgroup rw\n'
    else:
        (proc / '123/cgroup').write_text('5:memory:/container\n')
        names = {'memory.usage_in_bytes': '8192', 'memory.limit_in_bytes': '16384',
                 'memory.failcnt': '2', 'memory.oom_control': 'under_oom 0\noom_kill 1'}
        entry = f'25 1 0:22 /container {mount} rw - cgroup cgroup rw,memory\n'
    for name, value in names.items():
        (mount / name).write_text(value)
    mountinfo = proc / 'mountinfo'; mountinfo.write_text(entry)
    result = diag.memory_cgroup(123, proc, mountinfo)
    assert result['path'] == str(mount)
    assert all(result['values'][name] == value for name, value in names.items())
    assert any('oom_kill 1' in value for value in result['values'].values())


def test_blocked_cloud_check_never_blocks_beats_and_has_only_one_outstanding_call(tmp_path):
    observer, control = monitor(tmp_path)
    release = threading.Event()
    calls = []
    def blocked(path):
        calls.append(path)
        release.wait()
    observer.cloud_check.check = blocked
    try:
        start = time.monotonic()
        observer.tick(control)
        time.sleep(.08)
        observer.tick(control)
        observer.last_beat = 0
        observer.tick(control)
        assert time.monotonic() - start < 1
        rows = [json.loads(line) for line in (observer.output / 'heartbeat.jsonl').read_text().splitlines()]
        assert len(rows) >= 2 and rows[-1]['cloud_check']['status'] == 'blocked'
        assert len(calls) == 1
    finally:
        release.set()


CHILD = '''
import os, subprocess, sys, threading, time

def stalled_thread():
    while True:
        time.sleep(1)
threading.Thread(target=stalled_thread, daemon=True).start()
if os.environ.get('TEST_FORK'):
    if os.fork() == 0:
        while True: time.sleep(1)
    subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
    subprocess.Popen(['sleep', '30'])
print('child ready', flush=True)
while True: time.sleep(1)
'''


@pytest.mark.parametrize('trigger', ['startup_stall', 'engine_hang', 'deadline', 'early_exit'])
def test_real_python_child_dumps_all_threads_once_per_trigger(tmp_path, trigger):
    observer, control = monitor(tmp_path)
    env = os.environ | {'PYTHONPATH': str(BOOTSTRAP), 'STEP5_NATIVE_PD_DIAGNOSTICS': str(observer.local),
                        'PYTHONDONTWRITEBYTECODE': '1'}
    log = (observer.local / 'server.log').open('wb')
    child = subprocess.Popen([sys.executable, '-c', CHILD], env=env, stdout=log, start_new_session=True)
    try:
        wait_for(lambda: (observer.local / 'stacks' / f'{child.pid}.json').exists())
        wait_for(lambda: b'child ready' in (observer.local / 'server.log').read_bytes())
        control |= {'group': child.pid, 'server_launch_s': time.monotonic(), 'startup_ready': True}
        if trigger == 'startup_stall':
            control |= {'server_launch_s': time.monotonic() - 1, 'startup_ready': False}
        elif trigger == 'engine_hang':
            with (observer.local / 'server.log').open('ab') as target:
                target.write(diag.HANG_LINE + b' in 60 seconds\n')
        elif trigger == 'deadline':
            control['deadline_s'] = time.monotonic() - 1
        else:
            # The leader has gone but a registered Python child is still available.
            control['trigger'] = trigger
        observer.tick(control)
        stack = observer.local / 'stacks' / f'{child.pid}.txt'
        wait_for(lambda: b'stalled_thread' in stack.read_bytes())
        initial = stack.stat().st_size
        observer.tick(control)
        assert stack.stat().st_size == initial
        observer.copy_stacks()
        assert b'stalled_thread' in (observer.output / 'stacks' / stack.name).read_bytes()
        event = json.loads((observer.output / f'{trigger}.json').read_text())
        assert event['trigger'] == trigger and event['processes'][0]['dump'] == 'requested'
        assert (observer.shared / 'triggers' / f'{trigger}.json').exists()
        assert child.poll() is None
    finally:
        os.killpg(child.pid, signal.SIGKILL); child.wait(timeout=5); log.close()


def test_fork_spawn_and_unregistered_processes_with_early_leader_exit(tmp_path):
    observer, control = monitor(tmp_path)
    log = (observer.local / 'server.log').open('wb')
    env = os.environ | {'PYTHONPATH': str(BOOTSTRAP), 'STEP5_NATIVE_PD_DIAGNOSTICS': str(observer.local),
                        'TEST_FORK': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
    child = subprocess.Popen([sys.executable, '-c', CHILD], env=env, stdout=log, start_new_session=True)
    try:
        wait_for(lambda: len(list((observer.local / 'stacks').glob('*.json'))) == 3)
        wait_for(lambda: len(diag.processes(child.pid)) >= 4)
        control |= {'group': child.pid, 'server_launch_s': time.monotonic(), 'startup_ready': True}
        observer.tick(control)
        child.terminate(); child.wait(timeout=5)
        observer.tick(control)
        event = json.loads((observer.output / 'early_exit.json').read_text())
        requested = [row for row in event['processes'] if row.get('dump') == 'requested']
        assert len(requested) == 2
        assert any(row.get('dump') == 'UNVERIFIED' and 'sleep 30' in row['cmdline'] for row in event['processes'])
        for row in requested:
            path = observer.local / 'stacks' / f"{row['pid']}.txt"
            wait_for(lambda: b'Current thread' in path.read_bytes())
        assert any('sleep 30' in diag.command_line(row['pid']) for row in diag.processes(child.pid))
    finally:
        os.killpg(child.pid, signal.SIGKILL)
        if child.poll() is None: child.wait(timeout=5)
        log.close()


def test_log_copy_is_complete_on_cloud_and_bounded_on_nfs_with_split_hang_line(tmp_path):
    observer, control = monitor(tmp_path, server_log_max_bytes=128, copy_chunk_bytes=13,
                                copy_bytes_per_poll=1048576)
    data = b'prefix\n' + diag.HANG_LINE + b'\n' + b'x' * 220
    (observer.local / 'server.log').write_bytes(data)
    observer.tick(control | {'startup_ready': True})
    diag.atomic_json(observer.local / 'control.json', control | {'group': 123})
    thread = threading.Thread(target=observer.cloud_copy)
    thread.start()
    try:
        wait_for(lambda: observer.cloud_offset == len(data))
        assert (observer.cloud / 'server.log').read_bytes() == data
        assert (observer.local / 'server.log').read_bytes() == data
        assert sum(p.stat().st_size for p in observer.output.glob('server.log*')) <= 128
        assert 'engine_hang' in observer.seen
    finally:
        observer.stop.set(); thread.join(timeout=5)


def test_hang_line_counts_only_after_startup(tmp_path):
    observer, control = monitor(tmp_path)
    log = observer.local / 'server.log'
    log.write_bytes(b'Capturing CUDA graphs ' + diag.HANG_LINE + b' in 60 seconds\n')
    observer.tick(control)
    assert 'engine_hang' not in observer.seen
    with log.open('ab') as target:
        target.write(diag.HANG_LINE + b' in 60 seconds\n')
    observer.tick(control | {'startup_ready': True})
    assert 'engine_hang' in observer.seen


def test_blocked_cloud_log_copy_does_not_stop_nfs_copy_or_heartbeat(tmp_path):
    observer, control = monitor(tmp_path)
    # A FIFO has the same blocking-open property as a stuck network mount.
    os.mkfifo(observer.cloud / 'server.log')
    (observer.local / 'server.log').write_text('complete server content\n')
    diag.atomic_json(observer.local / 'control.json', control | {'group': 123})
    thread = threading.Thread(target=observer.cloud_copy, daemon=True); thread.start()
    try:
        observer.tick(control)
        assert 'complete server content' in (observer.output / 'server.log').read_text()
        assert (observer.output / 'heartbeat.jsonl').exists()
        assert observer.cloud_offset == 0 and thread.is_alive()
    finally:
        with (observer.cloud / 'server.log').open('rb') as reader:
            assert reader.read(len('complete server content\n')) == b'complete server content\n'
        observer.stop.set(); thread.join(timeout=5)


@pytest.mark.parametrize('case', ['control', 'native_exit_at_replay_completion', 'native_shutdown_error'])
def test_unwritable_diagnostics_leave_worker_flow_and_native_codes_unchanged(tmp_path, monkeypatch, case):
    baseline = exercise(native_pd_worker, tmp_path, case)
    # Use the real soft start wrapper, with initialization failing before a server
    # environment or stdout destination changes.
    def unavailable(*args):
        raise PermissionError('unwritable diagnostics directory')
    monkeypatch.setattr(diag, 'WorkerDiagnostics', unavailable)
    result = exercise(native_pd_worker, tmp_path, case,
                      overrides=lambda directory: {'diagnostics': SETTINGS})
    for key in ('worker_returncode', 'native_server_returncode', 'native_server_stop_signal',
                'failed_sentinel', 'events'):
        assert result[key] == baseline[key]


def test_monitor_records_unwritable_nfs_errors_on_local_scratch(tmp_path):
    observer, control = monitor(tmp_path)
    observer.output.parent.mkdir(parents=True)
    observer.output.write_text('cannot be a directory')
    assert observer.soft(observer.tick, control) is None
    error = (observer.local / 'monitor_errors.jsonl').read_text()
    assert 'FileExistsError' in error


def test_composed_bootstrap_runs_both_existing_probe_bootstraps(tmp_path):
    stage = tmp_path / 'stage'; stage.mkdir()
    import shutil
    shutil.copytree(BOOTSTRAP, stage / 'diagnostics_bootstrap')
    for variable, name in [('STEP5_HOST_STEP_PROBE', 'host_probe_bootstrap'),
                           ('STEP5_PD_STATE_OBSERVATION', 'r2_bootstrap')]:
        folder = stage / name; folder.mkdir()
        (folder / 'sitecustomize.py').write_text(
            f"from pathlib import Path\nPath({str(tmp_path / variable)!r}).write_text('installed')\n")
    local = tmp_path / 'scratch'; local.mkdir()
    env = os.environ | {'PYTHONPATH': str(stage / 'diagnostics_bootstrap'),
                        'STEP5_NATIVE_PD_DIAGNOSTICS': str(local), 'STEP5_HOST_STEP_PROBE': 'true',
                        'STEP5_PD_STATE_OBSERVATION': 'true', 'PYTHONDONTWRITEBYTECODE': '1'}
    child = subprocess.run([sys.executable, '-c', 'pass'], env=env, capture_output=True, timeout=5)
    assert child.returncode == 0
    assert (tmp_path / 'STEP5_HOST_STEP_PROBE').read_text() == 'installed'
    assert (tmp_path / 'STEP5_PD_STATE_OBSERVATION').read_text() == 'installed'
    assert len(list((local / 'stacks').glob('*.json'))) == 1


def test_diagnostics_environment_keeps_nccl_values_and_precedes_probe(tmp_path):
    inherited = {'NCCL_DEBUG': 'WARN', 'NCCL_P2P_DISABLE': '0',
                 'PYTHONPATH': f'{tmp_path}/host_probe_bootstrap:existing', 'STEP5_HOST_STEP_PROBE': 'true'}
    env, changed = diag.environment({'diagnostics': SETTINGS}, tmp_path, tmp_path / 'scratch', inherited)
    assert env == inherited | changed
    assert env['PYTHONPATH'].startswith(str(tmp_path / 'diagnostics_bootstrap') + ':')
    assert all(env[key] == inherited[key] for key in inherited if key != 'PYTHONPATH')


def test_worker_deadline_and_failure_order_with_diagnostics_write_errors(tmp_path, monkeypatch):
    deadlines = []
    original_write = diag.atomic_json
    class Observation:
        def __init__(self, config, stage, host):
            self.config = config
            self.local = Path(config['model_dir']).parent / 'diagnostics_local'
            self.local.mkdir()
            self.server_log = (self.local / 'server.log').open('wb')
            self.output = stage / 'diagnostics/run/nodes' / host
            self.control = {'worker_pid': os.getpid(), 'worker_start_ticks': diag.process(os.getpid())['start_ticks']}
        error = diag.WorkerDiagnostics.error
        failure = diag.WorkerDiagnostics.failure
        update = diag.WorkerDiagnostics.update
        def finish(self, returncode):
            self.update(finished=True, workload_returncode=returncode)
    def fail_control(path, value):
        if path.name == 'control.json':
            deadlines.append(value.get('deadline_s'))
            raise PermissionError('injected diagnostics control error')
        original_write(path, value)
    monkeypatch.setattr(diag, 'WorkerDiagnostics', Observation)
    monkeypatch.setattr(diag, 'atomic_json', fail_control)
    result = exercise(native_pd_worker, tmp_path, 'startup_timeout',
                      overrides=lambda directory: {'diagnostics': SETTINGS, 'startup_timeout_s': .01})
    assert result['worker_returncode'] == 1 and result['failed_sentinel']
    assert result['native_server_returncode'] == 0
    assert any(value is not None for value in deadlines)
    root = result['directory']
    nfs_failure = json.loads((root / 'diagnostics/run/nodes/host0/failed.json').read_text())
    cloud_failure = json.loads((root / 'output/nodes/host0/failed.json').read_text())
    assert nfs_failure['error'] == cloud_failure['error']
    assert (root / 'diagnostics/run/nodes/host0/failed.json').stat().st_mtime_ns <= (
        root / 'output/nodes/host0/failed.json').stat().st_mtime_ns
    assert 'TimeoutError' in nfs_failure['error']
    assert 'injected diagnostics control error' in (root / 'diagnostics_local/errors.jsonl').read_text()


def test_separate_monitor_reports_blocked_worker_and_survives_its_exit(tmp_path):
    import shutil
    stage = tmp_path / 'stage'; stage.mkdir()
    shutil.copytree(BOOTSTRAP, stage / 'diagnostics_bootstrap')
    local_config = {'script': str(stage / 'worker.py'), 'output_dir': str(tmp_path / 'cloud'),
                    'diagnostics': SETTINGS | {'heartbeat_interval_s': .05, 'poll_interval_s': .02,
                                                   'finish_wait_s': .3}}
    config_path = tmp_path / 'config.json'; config_path.write_text(json.dumps(local_config))
    fifo = tmp_path / 'blocked_mount'; os.mkfifo(fifo)
    source = f"""
import json, os, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, {str(Path(diag.__file__).parent)!r})
import native_pd_diagnostics as diag
config = json.loads(Path({str(config_path)!r}).read_text())
(Path(config['output_dir']) / 'nodes/test').mkdir(parents=True)
observer = diag.start(config, Path(config['script']).parent, 'test')
server = subprocess.Popen([sys.executable, '-c', 'import time; print("server ready", flush=True); time.sleep(30)'], stdout=observer.server_log, start_new_session=True)
Path({str(tmp_path / 'server_pid')!r}).write_text(str(server.pid))
Path({str(tmp_path / 'monitor_pid')!r}).write_text(str(observer.monitor.pid))
observer.update(stage='blocked_cloud', group=server.pid, server_launch_s=time.monotonic(), startup_ready=True, deadline_s=time.monotonic() + .1)
os.open({str(fifo)!r}, os.O_RDONLY)
"""
    worker = subprocess.Popen([sys.executable, '-c', source], env=os.environ | {'PYTHONDONTWRITEBYTECODE': '1'})
    helper_pid = server_pid = None
    try:
        wait_for(lambda: (tmp_path / 'monitor_pid').exists())
        helper_pid = int((tmp_path / 'monitor_pid').read_text())
        server_pid = int((tmp_path / 'server_pid').read_text())
        output = stage / 'diagnostics/run/nodes/test'
        wait_for(lambda: (output / 'deadline.json').exists())
        worker_stack = output / 'stacks' / f'{worker.pid}.txt'
        wait_for(lambda: worker_stack.exists() and 'Current thread' in worker_stack.read_text())
        rows = [json.loads(line) for line in (output / 'heartbeat.jsonl').read_text().splitlines()]
        assert rows[-1]['worker']['state'] == 'S' and 'wait' in rows[-1]['worker']['wchan']
        worker.terminate(); worker.wait(timeout=5)
        wait_for(lambda: (output / 'early_exit.json').exists())
        wait_for(lambda: any(json.loads(line)['worker']['state'] == 'dead'
                            for line in (output / 'heartbeat.jsonl').read_text().splitlines()))
        time.sleep(.4)  # Longer than finish_wait_s: retain diagnostics while descendants live.
        assert diag.process(helper_pid)['state'] != 'Z'
        assert diag.process(server_pid)['state'] != 'Z'
    finally:
        if worker.poll() is None:
            worker.kill(); worker.wait(timeout=5)
        if server_pid is not None:
            try: os.kill(server_pid, signal.SIGKILL)
            except ProcessLookupError: pass
        if helper_pid is not None:
            try: os.kill(helper_pid, signal.SIGTERM)
            except ProcessLookupError: pass


def test_json_record_rotation_keeps_complete_lines(tmp_path):
    output = diag.BoundedFile(tmp_path / 'heartbeat.jsonl', 128)
    for index in range(20):
        output.write((json.dumps({'index': index}) + '\n').encode(), record=True)
    rows = [json.loads(line) for path in sorted(tmp_path.glob('heartbeat.jsonl*'))
            for line in path.read_text().splitlines()]
    assert rows and sum(path.stat().st_size for path in tmp_path.iterdir()) <= 128


def test_nfs_failure_write_that_blocks_has_bounded_failure_handling(tmp_path, monkeypatch):
    observer = diag.WorkerDiagnostics.__new__(diag.WorkerDiagnostics)
    observer.config = {'diagnostics': SETTINGS | {'failure_record_timeout_s': .03}}
    observer.local = tmp_path / 'local'; observer.local.mkdir()
    observer.output = tmp_path / 'nfs'; observer.output.mkdir()
    observer.control = {}
    released = threading.Event()
    original = diag.atomic_json
    def blocked(path, value):
        if path == observer.output / 'failed.json':
            released.wait()
        original(path, value)
    monkeypatch.setattr(diag, 'atomic_json', blocked)
    try:
        start = time.monotonic()
        observer.failure({'error': 'native timeout'})
        assert time.monotonic() - start < .5
        assert 'NFS failure record timed out' in (observer.local / 'errors.jsonl').read_text()
    finally:
        released.set()


def test_finished_acknowledges_complete_log_copy(tmp_path):
    observer, control = monitor(tmp_path)
    (observer.local / 'server.log').write_text('last server line\n')
    control |= {'finished': True}
    observer.cloud_offset = len('last server line\n')
    assert observer.tick(control) is False
    receipt = json.loads((observer.local / 'finished.json').read_text())
    assert receipt['nfs_log_complete'] is True
    assert (observer.output / 'server.log').read_text() == 'last server line\n'


def test_headless_startup_is_ready_only_when_role_head_is_healthy(tmp_path):
    observer, control = monitor(tmp_path)
    (observer.local / 'server.log').write_text('init engine took 232.38 s\n')
    control |= {'role': 'decode', 'headless': True, 'group': None}
    observer.tick(control)
    assert observer.startup_ready is False
    (observer.shared / 'decode_startup_ready.json').write_text('{}')
    observer.tick(control)
    assert observer.startup_ready is True


def test_final_copy_does_not_acknowledge_a_stale_cloud_offset(tmp_path):
    observer, control = monitor(tmp_path)
    (observer.local / 'server.log').write_text('new last line\n')
    observer.cloud_offset = 0
    assert observer.tick(control | {'finished': True}) is True
    assert not (observer.local / 'finished.json').exists()


def test_cloud_copier_waits_for_server_launch_and_recovers_from_mount_errors(tmp_path):
    observer, control = monitor(tmp_path)
    (observer.local / 'server.log').touch()
    observer.cloud.rmdir()  # The worker has not created its cloud node yet.
    thread = threading.Thread(target=observer.cloud_copy)
    thread.start()
    try:
        time.sleep(.05)
        assert observer.cloud_error is None
        diag.atomic_json(observer.local / 'control.json', control | {'group': 123})
        (observer.local / 'server.log').write_text('exact cloud copy\n')
        wait_for(lambda: observer.cloud_error is not None)
        observer.cloud.mkdir()
        wait_for(lambda: observer.cloud_offset == len('exact cloud copy\n'))
        assert (observer.cloud / 'server.log').read_text() == 'exact cloud copy\n'
    finally:
        observer.stop.set(); thread.join(timeout=5)


def test_bootstrap_error_copy_has_a_byte_budget(tmp_path):
    observer, control = monitor(tmp_path, record_max_bytes=128)
    (observer.local / 'bootstrap_errors.jsonl').write_bytes(b'x' * 1000)
    observer.output.mkdir(parents=True)
    observer.copy_stacks()
    assert (observer.output / 'bootstrap_errors.jsonl').stat().st_size == 128


def test_monitor_writes_the_failure_record_once(tmp_path):
    observer, control = monitor(tmp_path)
    control |= {'failure': {'host': 'test', 'error': 'native timeout'}}
    observer.tick(control)
    first = (observer.output / 'failed.json').read_text()
    observer.tick(control | {'failure': {'host': 'test', 'error': 'changed'}})
    assert (observer.output / 'failed.json').read_text() == first


def test_stage_diagnostics_come_only_from_the_run_definition():
    tools = {'native_pd_diagnostics.py': 'a'}
    diag.verify_config({'tool_hashes': tools}, {})
    with pytest.raises(ValueError, match='Diagnostics differ'):
        diag.verify_config({'tool_hashes': tools, 'diagnostics': SETTINGS}, {})
    with pytest.raises(ValueError, match='Missing staged diagnostics'):
        diag.verify_config({'tool_hashes': tools, 'diagnostics': SETTINGS}, {'diagnostics': SETTINGS})
    with pytest.raises(ValueError, match='one positive value'):
        diag.settings({key: value for key, value in SETTINGS.items() if key != 'finish_wait_s'})
    with pytest.raises(ValueError, match='integer'):
        diag.settings(SETTINGS | {'record_max_bytes': 1.5})
