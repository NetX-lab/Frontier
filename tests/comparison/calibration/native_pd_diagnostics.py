"""Passive, CPU-only native P/D diagnostics; never perform cloud I/O on the worker.

The server writes a complete log to local scratch. Independent readers copy it to
NFS (bounded tail) and the existing cloud file (complete, unrotated). A blocked
cloud reader/check owns only a daemon thread in this separate monitor process.
The full local spool deliberately shares the original cloud log's size policy:
finite diagnostic retention cannot promise a complete arbitrary-length log.
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import tempfile
import time
import traceback

KEYS = ('heartbeat_interval_s', 'poll_interval_s', 'startup_stall_s', 'cloud_check_timeout_s',
        'finish_wait_s', 'failure_record_timeout_s', 'server_log_max_bytes', 'record_max_bytes',
        'stack_max_bytes', 'copy_chunk_bytes', 'copy_bytes_per_poll')
BOOTSTRAP = ('diagnostics_bootstrap/sitecustomize.py', 'diagnostics_bootstrap/native_pd_stacks.py')
# vLLM also prints this line during start-up work such as CUDA graph capture, so it
# counts as a hang only after start-up; startup_stall covers start-up.
HANG_LINE = b'No available shared memory broadcast block found'
TRIGGERS = ('startup_stall', 'engine_hang', 'deadline', 'early_exit')


def settings(values):
    """Validate a run definition's `diagnostics`, the only source of these values."""
    if set(values) != set(KEYS) or any(
            type(value) not in (int, float) or value <= 0 for value in values.values()):
        raise ValueError(f"Diagnostics need one positive value for each of: {', '.join(KEYS)}")
    for key in KEYS:
        if key.endswith('_bytes') and type(values[key]) is not int:
            raise ValueError(f'Diagnostics byte limit must be an integer: {key}')
    return values


def verify_config(config, definition):
    """A stage carries its run definition's diagnostics, or none, and the staged tools."""
    if 'diagnostics' in definition:
        settings(definition['diagnostics'])
    if config.get('diagnostics') != definition.get('diagnostics'):
        raise ValueError('Diagnostics differ from the run definition')
    required = {'native_pd_diagnostics.py'} | (set(BOOTSTRAP) if 'diagnostics' in config else set())
    if not required <= set(config['tool_hashes']):
        raise ValueError('Missing staged diagnostics tools')
    if any('diagnostics' in lifecycle['settings'] for lifecycle in config.get('lifecycles', [])):
        raise ValueError('Diagnostics must be identical in every lifecycle')


def stamp():
    return {'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'wall_time_ns': time.time_ns(), 'monotonic_s': time.monotonic()}


def atomic_json(path, value):
    temporary = path.with_name(f'{path.name}.{os.getpid()}.{threading.get_ident()}.tmp')
    temporary.write_text(json.dumps(value, sort_keys=True) + '\n')
    temporary.replace(path)


def process(pid, proc=Path('/proc')):
    """State, parent, group, start time and kernel wait channel of one process.

    No command line: reading /proc/<pid>/cmdline takes the target's memory-map lock, which
    a process stuck in a page fault can hold indefinitely. `Monitor.rows` reads it once.
    """
    fields = (proc / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()
    row = {'pid': int(pid), 'state': fields[0], 'ppid': int(fields[1]),
           'group': int(fields[2]), 'start_ticks': int(fields[19])}
    try:
        row['wchan'] = (proc / str(pid) / 'wchan').read_text().strip()
    except OSError as error:
        row['wchan'] = f'UNVERIFIED: {error}'
    return row


def command_line(pid, proc=Path('/proc')):
    try:
        return (proc / str(pid) / 'cmdline').read_text().replace('\0', ' ').strip()
    except OSError as error:
        return f'UNVERIFIED: {error}'


def processes(group, proc=Path('/proc')):
    rows = []
    for path in proc.glob('[0-9]*/stat'):
        try:
            row = process(int(path.parent.name), proc)
            if row['group'] == group:
                rows.append(row)
        except (OSError, ValueError, IndexError):
            continue
    return sorted(rows, key=lambda row: row['pid'])


def memory_cgroup(pid, proc=Path('/proc'), mountinfo=None):
    """Resolve the actual v1/v2 memory hierarchy, including container mount roots."""
    entries = [line.split(':', 2) for line in (proc / str(pid) / 'cgroup').read_text().splitlines()]
    mounts = (mountinfo or proc / 'self/mountinfo').read_text().splitlines()
    for line in mounts:
        left, right = line.split(' - ', 1)
        filesystem, _, options = right.split()[:3]
        fields = left.split()
        if filesystem == 'cgroup2':
            candidates = [path for _, controllers, path in entries if not controllers]
            names = ('memory.current', 'memory.max', 'memory.peak', 'memory.events', 'memory.events.local')
        elif filesystem == 'cgroup' and 'memory' in options.split(','):
            candidates = [path for _, controllers, path in entries if 'memory' in controllers.split(',')]
            names = ('memory.usage_in_bytes', 'memory.limit_in_bytes', 'memory.max_usage_in_bytes',
                     'memory.failcnt', 'memory.oom_control')
        else:
            continue
        for path in candidates:
            relative = os.path.relpath(path, fields[3])
            # Cgroup namespaces may expose / while the mount's root is a host path.
            directory = Path(fields[4]) / (relative if not relative.startswith('..') else path.lstrip('/'))
            result = {'path': str(directory), 'version': filesystem, 'values': {}, 'errors': {}}
            for name in names:
                try:
                    result['values'][name] = (directory / name).read_text().strip()
                except OSError as error:
                    result['errors'][name] = str(error)
            return result
    return {'errors': {'memory': 'No readable memory cgroup mount'}}


class BoundedFile:
    """Retain two segments with an explicit total byte budget (most recent tail)."""
    def __init__(self, path, maximum):
        self.path, self.segment = path, max(1, maximum // 2)

    def write(self, data, record=False):
        if record and len(data) <= self.segment and self.path.exists() and (
                self.path.stat().st_size + len(data) > self.segment):
            self.path.replace(self.path.with_name(self.path.name + '.1'))
        while data:
            size = self.path.stat().st_size if self.path.exists() else 0
            if size >= self.segment:
                self.path.replace(self.path.with_name(self.path.name + '.1'))
                size = 0
            part, data = data[:self.segment - size], data[self.segment - size:]
            with self.path.open('ab') as output:
                output.write(part)


class CloudCheck:
    """At most one outstanding operation: a stuck FUSE syscall never stalls a beat."""
    def __init__(self, path, timeout, check=None):
        self.path, self.timeout = path, timeout
        self.check = check or self.read_directory
        self.thread = None
        self.started = None
        self.result = None

    @staticmethod
    def read_directory(path):
        # Enumerate the real output directory; cached stat alone proves little.
        with os.scandir(path) as entries:
            next(entries, None)

    def sample(self):
        if self.thread is None or not self.thread.is_alive():
            previous = self.result
            self.started = time.monotonic()
            self.result = None

            def run():
                begin = stamp()
                try:
                    self.check(self.path)
                    self.result = begin | {'status': 'responsive', 'elapsed_s': time.monotonic() - self.started}
                except Exception as error:
                    self.result = begin | {'status': 'error', 'error': repr(error)}
            self.thread = threading.Thread(target=run, daemon=True)
            self.thread.start()
        else:
            previous = self.result
        elapsed = time.monotonic() - self.started
        return {'path': str(self.path), 'status': 'blocked' if elapsed >= self.timeout and self.result is None
                else 'pending' if self.result is None else self.result['status'],
                'outstanding_s': elapsed, 'last_completed': previous or self.result}


class WorkerDiagnostics:
    """Local control writes, with bounded failure/final copying after native work."""
    def __init__(self, config, stage, host):
        self.config = config
        self.local = Path(tempfile.mkdtemp(prefix='native_pd_diagnostics_'))
        # Derive this path only from the shared stage, never from cloud/evidence config.
        self.server_log = (self.local / 'server.log').open('wb')
        self.lifecycle = Path(config['output_dir']).name if 'lifecycles' in config else 'run'
        self.shared = stage / 'diagnostics' / self.lifecycle
        self.output = self.shared / 'nodes' / host
        self.control = {'worker_pid': os.getpid(), 'worker_start_ticks': process(os.getpid())['start_ticks'],
                        'stage': 'worker_start', 'group': None, 'finished': False}
        self.update()
        try:
            spec = importlib.util.spec_from_file_location(
                'native_pd_worker_stacks', stage / 'diagnostics_bootstrap/native_pd_stacks.py')
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.install(self.local, fork_children=False)
            self.stack_module = module  # Keep faulthandler's file object alive.
        except Exception:
            self.error(traceback.format_exc())
        atomic_json(self.local / 'monitor.json', {
            'settings': config['diagnostics'], 'local': str(self.local), 'output': str(self.output),
            'shared': str(self.shared), 'cloud': str(Path(config['output_dir']) / 'nodes' / host),
            'worker_pid': os.getpid()})
        self.monitor = subprocess.Popen(
            [sys.executable, '-B', str(Path(__file__).resolve()), '--monitor', str(self.local / 'monitor.json')],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True, env={key: value for key, value in os.environ.items()
                                         if key not in ('STEP5_NATIVE_PD_DIAGNOSTICS', 'STEP5_HOST_STEP_PROBE',
                                                        'STEP5_PD_STATE_OBSERVATION')})

    def update(self, **values):
        try:
            self.control.update(values)
            atomic_json(self.local / 'control.json', self.control | stamp())
            if values.get('trigger') in TRIGGERS:
                request_stacks(values['trigger'], self.control, self.local)
        except Exception:
            self.error(traceback.format_exc())

    def error(self, message):
        # This path is local even when stdout/stderr have become cloud files.
        try:
            BoundedFile(self.local / 'errors.jsonl', self.config['diagnostics']['record_max_bytes']).write(
                (json.dumps(stamp() | {'error': message}) + '\n').encode(), record=True)
        except Exception:
            pass

    def finish(self, returncode):
        """Allow bounded final copying after all native work has stopped."""
        self.update(finished=True, workload_returncode=returncode)
        deadline = time.monotonic() + self.config['diagnostics']['finish_wait_s']
        try:
            while time.monotonic() < deadline:
                if (self.local / 'finished.json').is_file():
                    return
                time.sleep(self.config['diagnostics']['poll_interval_s'])
            self.error('Final diagnostic copy did not acknowledge within finish_wait_s')
        except Exception:
            self.error(traceback.format_exc())

    def failure(self, value):
        self.update(failure=value)

        def write_failure():
            try:
                self.output.mkdir(parents=True, exist_ok=True)
                atomic_json(self.output / 'failed.json', stamp() | value)
            except Exception:
                self.error(traceback.format_exc())
        try:
            writer = threading.Thread(target=write_failure, daemon=True)
            writer.start()
            # On responsive NFS this completes before the original cloud write.
            # A stuck diagnostic mount must not hang native failure handling.
            writer.join(self.config['diagnostics']['failure_record_timeout_s'])
            if writer.is_alive():
                self.error('NFS failure record timed out; original cloud failure handling continues')
        except Exception:
            self.error(traceback.format_exc())


def start(config, stage, host):
    if 'diagnostics' not in config:
        return None
    try:
        return WorkerDiagnostics(config, stage, host)
    except Exception:
        # No cloud print or fail-fast. Even an unavailable scratch directory is soft.
        try:
            sys.__stderr__.write('NATIVE_PD_DIAGNOSTICS_ERROR ' + traceback.format_exc())
        except Exception:
            pass
        return None


def environment(config, stage, local, inherited):
    env = {key: value for key, value in inherited.items() if key != 'STEP5_NATIVE_PD_DIAGNOSTICS'}
    if local is None or 'diagnostics' not in config:
        return env, {}
    changed = {'STEP5_NATIVE_PD_DIAGNOSTICS': str(local),
               'PYTHONPATH': os.pathsep.join([str(stage / 'diagnostics_bootstrap'),
                                             env.get('PYTHONPATH', '')]).rstrip(os.pathsep)}
    return env | changed, changed


def request_stacks(name, control, local):
    """Claim a trigger locally and signal only PIDs with a verified dump handler.

    Called before the worker raises AND from the monitor if the worker is blocked.
    A local claim prevents both paths from signaling a process twice.
    """
    requests = local / 'requests'
    requests.mkdir(exist_ok=True)
    record = requests / f'{name}.json'
    try:
        with (requests / f'{name}.claim').open('x'):
            pass
    except FileExistsError:
        if record.exists():
            return json.loads(record.read_text())
        return {'request_status': 'in_progress_elsewhere'}
    rows = processes(control.get('group')) if control.get('group') else []
    try:
        worker = process(control['worker_pid'])
        if worker['start_ticks'] == control['worker_start_ticks']:
            rows.append(worker)
    except OSError:
        pass
    targets = []
    for row in rows:
        try:
            registration = json.loads((local / 'stacks' / f"{row['pid']}.json").read_text())
            status = Path(f"/proc/{row['pid']}/status").read_text()
            caught = int(next(line.split()[1] for line in status.splitlines() if line.startswith('SigCgt:')), 16)
            if (registration['start_ticks'] != row['start_ticks']
                    or not caught & (1 << (signal.SIGUSR2 - 1))):
                raise ValueError('PID identity or registered SIGUSR2 handler no longer matches')
            now = process(row['pid'])
            if (now['group'], now['start_ticks']) != (row['group'], row['start_ticks']):
                raise ValueError('Process changed before dump')
            size = (local / 'stacks' / f"{row['pid']}.txt").stat().st_size
            os.kill(row['pid'], signal.SIGUSR2)
            targets.append(row | {'dump': 'requested', 'stack_bytes_before': size})
        except Exception as error:
            targets.append(row | {'dump': 'UNVERIFIED', 'error': repr(error)})
    value = {'request_time': stamp(), 'request_status': 'requested', 'processes': targets}
    atomic_json(record, value)
    return value


class Monitor:
    def __init__(self, config):
        self.settings = config['settings']
        self.local, self.output, self.shared, self.cloud = (
            Path(config[key]) for key in ('local', 'output', 'shared', 'cloud'))
        self.worker_pid = config['worker_pid']
        self.cloud_check = CloudCheck(self.cloud, self.settings['cloud_check_timeout_s'])
        self.seen, self.known = set(), {}
        self.log_offset, self.log_tail = 0, b''
        self.stack_offsets, self.record_sizes = {}, {}
        self.cloud_offset = 0
        self.cloud_error = None
        self.cloud_file_created = False
        self.stop = threading.Event()
        self.finish_at = None
        self.last_beat = 0
        self.startup_ready = False

    def error(self, error):
        try:
            BoundedFile(self.local / 'monitor_errors.jsonl', self.settings['record_max_bytes']).write(
                (json.dumps(stamp() | {'error': str(error)}) + '\n').encode(), record=True)
        except Exception:
            pass

    def soft(self, action, *args):
        try:
            return action(*args)
        except Exception:
            self.error(traceback.format_exc())

    def cloud_copy(self):
        """This thread alone may enter a cloud syscall, including open/close/flush."""
        source = self.local / 'server.log'
        while not self.stop.is_set():
            try:
                launched = False
                try:
                    launched = json.loads((self.local / 'control.json').read_text()).get('group') is not None
                except FileNotFoundError:
                    pass
                # The spool is opened before cloud rendezvous. Do not open a cloud
                # output until its parent exists and the native server has launched,
                # then reopen it only for new bytes.
                if launched and source.exists() and (
                        not self.cloud_file_created or source.stat().st_size > self.cloud_offset):
                    with source.open('rb') as reader, (self.cloud / 'server.log').open('ab', buffering=0) as writer:
                        self.cloud_file_created = True
                        reader.seek(self.cloud_offset)
                        while data := reader.read(self.settings['copy_chunk_bytes']):
                            view = memoryview(data)
                            while view:
                                written = writer.write(view)
                                if not written:
                                    raise OSError('Cloud log write made no progress')
                                self.cloud_offset += written
                                view = view[written:]
                    self.cloud_error = None
            except Exception as error:
                # Unbuffered write counts let the next pass resume at the exact
                # accepted byte, including after short writes or a mount error.
                self.cloud_error = repr(error)
                self.error(f'cloud log copy: {error!r}; complete spool: {source}')
            self.stop.wait(self.settings['poll_interval_s'])

    def rows(self, control):
        rows = processes(control.get('group')) if control.get('group') else []
        for row in rows:
            key = row['pid'], row['start_ticks']
            # A process is still young and unblocked when first seen.
            row['cmdline'] = self.known[key]['cmdline'] if key in self.known else command_line(row['pid'])
            self.known[key] = dict(row)
        current = {(row['pid'], row['start_ticks']) for row in rows}
        missing = [row | {'state': 'dead', 'wchan': None} for key, row in self.known.items() if key not in current]
        return rows, missing

    def beat(self, control):
        rows, missing = self.rows(control)
        try:
            worker = process(self.worker_pid)
            if worker['start_ticks'] != control['worker_start_ticks']:
                worker = {'pid': self.worker_pid, 'state': 'dead', 'reason': 'PID reused'}
        except OSError:
            worker = {'pid': self.worker_pid, 'state': 'dead'}
        try:
            memory = memory_cgroup(os.getpid())
        except Exception as error:
            memory = {'errors': {'memory': repr(error)}}
        for member in rows:
            # Thread counts by state and wait channel keep each beat small.
            member['threads'] = {}
            for path in Path(f"/proc/{member['pid']}/task").glob('[0-9]*/stat'):
                try:
                    state = path.read_text().rsplit(')', 1)[1].split()[0]
                    key = f"{state} {path.with_name('wchan').read_text().strip()}"
                except OSError:
                    continue
                member['threads'][key] = member['threads'].get(key, 0) + 1
        row = stamp() | {'stage': control.get('stage'), 'control': control, 'worker': worker,
                         'server_processes': rows + missing, 'memory_cgroup': memory,
                         'cloud_check': self.soft(self.cloud_check.sample), 'server_log': {
                             'local_spool': str(self.local / 'server.log'), 'nfs_bytes_read': self.log_offset,
                             'cloud_bytes_copied': self.cloud_offset, 'cloud_error': self.cloud_error},
                         'triggers': sorted(self.seen)}
        BoundedFile(self.output / 'heartbeat.jsonl', self.settings['record_max_bytes']).write(
            (json.dumps(row, sort_keys=True) + '\n').encode(), record=True)

    def trigger(self, name, control, publish=True):
        if name in self.seen:
            return
        self.seen.add(name)
        rows, missing = self.rows(control)
        request = request_stacks(name, control, self.local)
        targets = [self.known.get((row['pid'], row['start_ticks']), {}) | row
                   for row in request.get('processes', rows)]
        value = request | stamp() | {'trigger': name, 'stage': control.get('stage'),
                           'processes': targets + missing, 'worker_pid': self.worker_pid}
        self.soft(atomic_json, self.output / f'{name}.json', value)
        if publish:
            def publish_trigger():
                with (self.shared / 'triggers' / f'{name}.json').open('x') as output:
                    json.dump(value, output)
            try:
                publish_trigger()
            except FileExistsError:
                pass
            except Exception:
                self.error(traceback.format_exc())

    def copy_log(self, control):
        source = self.local / 'server.log'
        if not source.exists():
            return
        with source.open('rb') as reader:
            reader.seek(self.log_offset)
            remaining = self.settings['copy_bytes_per_poll']
            while remaining > 0 and (data := reader.read(min(remaining, self.settings['copy_chunk_bytes']))):
                combined = self.log_tail + data
                if self.startup_ready and HANG_LINE in combined:
                    self.trigger('engine_hang', control)
                self.log_tail = combined[-len(HANG_LINE):]
                BoundedFile(self.output / 'server.log', self.settings['server_log_max_bytes']).write(data)
                self.log_offset += len(data)
                remaining -= len(data)

    def copy_stacks(self):
        destination = self.output / 'stacks'
        destination.mkdir(exist_ok=True)
        for source in (self.local / 'stacks').glob('*.txt'):
            offset = self.stack_offsets.get(source.name, 0)
            with source.open('rb') as reader:
                reader.seek(offset)
                data = reader.read(self.settings['stack_max_bytes'])
            if data:
                BoundedFile(destination / source.name, self.settings['stack_max_bytes']).write(data)
                self.stack_offsets[source.name] = offset + len(data)
        for name in ('errors.jsonl', 'monitor_errors.jsonl', 'bootstrap_errors.jsonl'):
            source = self.local / name
            size = source.stat().st_size if source.exists() else None
            if size is not None and size != self.record_sizes.get(name):
                # Bound bootstrap errors too, including repeated failed child starts.
                with source.open('rb') as reader:
                    reader.seek(max(0, size - self.settings['record_max_bytes']))
                    data = reader.read(self.settings['record_max_bytes'])
                (self.output / name).write_bytes(data)
                self.record_sizes[name] = size

    def tick(self, control):
        self.output.mkdir(parents=True, exist_ok=True)
        if not (self.output / 'server.log').exists():
            (self.output / 'server.log').touch()
        (self.shared / 'triggers').mkdir(parents=True, exist_ok=True)
        if control.get('startup_ready') and not self.startup_ready:
            self.startup_ready = True
            if control.get('role'):
                atomic_json(self.shared / f"{control['role']}_startup_ready.json", stamp())
        if control.get('headless') and not self.startup_ready and control.get('role'):
            self.startup_ready = (self.shared / f"{control['role']}_startup_ready.json").is_file()
        self.soft(self.copy_log, control)
        now = time.monotonic()
        if control.get('group'):
            if (not self.startup_ready and now - control['server_launch_s']
                    >= self.settings['startup_stall_s']):
                self.trigger('startup_stall', control)
            if not control.get('stopping'):
                try:
                    leader = process(control['group'])
                    dead = leader['state'] == 'Z'
                except OSError:
                    dead = True
                if dead:
                    self.trigger('early_exit', control)
        if control.get('deadline_s') is not None and now >= control['deadline_s']:
            self.trigger('deadline', control)
        if control.get('trigger') in TRIGGERS:
            self.trigger(control['trigger'], control)
        if control.get('failure') and not (self.output / 'failed.json').exists():
            self.soft(atomic_json, self.output / 'failed.json', stamp() | control['failure'])
        for path in (self.shared / 'triggers').glob('*.json'):
            if path.stem in TRIGGERS:
                self.trigger(path.stem, control, publish=False)
        self.soft(self.copy_stacks)
        if now - self.last_beat >= self.settings['heartbeat_interval_s']:
            self.soft(self.beat, control)
            self.last_beat = now
        if control.get('finished') and self.finish_at is None:
            self.finish_at = now
        if self.finish_at is not None:
            source = self.local / 'server.log'
            nfs_complete = not source.exists() or self.log_offset == source.stat().st_size
            cloud_complete = not source.exists() or (self.cloud_offset == source.stat().st_size
                              and (self.cloud_file_created or not control.get('group')))
            stacks_complete = all(self.stack_offsets.get(path.name, 0) == path.stat().st_size
                                  for path in (self.local / 'stacks').glob('*.txt'))
            if nfs_complete and cloud_complete and stacks_complete:
                self.soft(self.beat, control)
                atomic_json(self.local / 'finished.json', stamp() | {
                    'nfs_log_complete': nfs_complete, 'cloud_error': self.cloud_error,
                    'cloud_bytes_copied': self.cloud_offset})
                return False
            if now - self.finish_at >= self.settings['finish_wait_s']:
                self.error('Final copy timed out; NFS log/stack tails and local spool are retained')
                self.soft(self.copy_stacks)
                self.soft(self.beat, control)
                return False
        return True

    def run(self):
        self.soft(threading.Thread(target=self.cloud_copy, daemon=True).start)
        control = {}
        try:
            while True:
                try:
                    control = json.loads((self.local / 'control.json').read_text())
                    try:
                        worker = process(self.worker_pid)
                        dead = worker['state'] == 'Z' or worker['start_ticks'] != control['worker_start_ticks']
                    except OSError:
                        dead = True
                    if dead and not control.get('finished'):
                        live = any(row['state'] != 'Z' for row in processes(control.get('group'))) if control.get('group') else False
                        control |= {'finished': not live, 'trigger': 'early_exit', 'stage': 'worker_dead'}
                    if self.soft(self.tick, control) is False:
                        break
                except Exception:
                    self.error(traceback.format_exc())
                self.stop.wait(self.settings['poll_interval_s'])
        finally:
            self.stop.set()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--monitor', type=Path, required=True)
    Monitor(json.loads(parser.parse_args().monitor.read_text())).run()
