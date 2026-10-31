"""Consume each original initializer once, then run one strict Simulator observation."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import select
import subprocess
import sys
from threading import Lock
import traceback

ROOT = Path(__file__).resolve().parent
INPUT_ROOT = Path('/data/ycfeng/tmp/d31_input_integration_20261031_01')
REPO = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-gating-physical-20261031')
ENTRY = ROOT / 'observe_runtime01.py'
PIDS = {'h200_32': 3691163, 'h200_64': 3691192}


def stamp():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    output = ROOT / 'consumer01'
    output.mkdir(exist_ok=False)
    lock = Lock()
    entry_sha = digest(ENTRY)
    state = dict(status='RUNNING', pid=os.getpid(), started_at_utc=stamp(),
        purpose='SOLE_ORIGINAL_INITIALIZER_CONSUMER', original_fits_restarted=False,
        entry=str(ENTRY), entry_sha256=entry_sha, consumer_sha256=digest(__file__), cases={})

    def update(case, **fields):
        with lock:
            state['cases'].setdefault(case, {}).update(fields)
            temporary = output / 'state01.json.pending'
            temporary.write_text(json.dumps(state, indent=2) + '\n')
            temporary.replace(output / 'state01.json')

    def consume(case):
        result_path = INPUT_ROOT / case / 'normal_init02' / 'state01.json'
        pid = PIDS[case]
        update(case, status='WAITING_FOR_ORIGINAL', original_pid=pid, original_result=str(result_path))
        try:
            cmd = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode()
        except FileNotFoundError:
            cmd = None
        if cmd is not None:
            assert f'{INPUT_ROOT}/init_production02.py {case}' in cmd
            try:
                descriptor = os.pidfd_open(pid)
            except ProcessLookupError:
                descriptor = None
            if descriptor is not None:
                try:
                    while not select.select([descriptor], [], [], 30)[0]:
                        update(case, last_original_wait_at_utc=stamp())
                finally:
                    os.close(descriptor)
        original = json.loads(result_path.read_text())
        update(case, original_status=original['status'], original_result_sha256=digest(result_path),
            original_fits_completed=original['completed_fit_calls'], original_consumed_at_utc=stamp())
        if original['status'] != 'COMPLETE' or not original.get('normal_initialization_complete'):
            update(case, status='ORIGINAL_NOT_COMPLETE', original_error=original.get('error'),
                runtime_started=False, cache_preserved=original['cache'])
            return
        assert digest(ENTRY) == entry_sha, 'Observation entry changed after sole consumer start'
        command = ['timeout', '7200s', sys.executable, '-u', '-B', str(ENTRY), case]
        log = ROOT / f'{case}_runtime01.log'
        update(case, status='RUNTIME_RUNNING', runtime_started=True, command=command,
            cwd=str(REPO), log=str(log), runtime_started_at_utc=stamp())
        with log.open('x') as stream:
            child = subprocess.Popen(command, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT)
            update(case, runtime_child_pid=child.pid)
            exit_code = child.wait()
        runtime_path = ROOT / case / 'runtime01' / 'state01.json'
        runtime = json.loads(runtime_path.read_text()) if runtime_path.is_file() else None
        update(case, status='RUNTIME_TERMINAL', runtime_exit_code=exit_code,
            runtime_result=str(runtime_path), runtime_status=None if runtime is None else runtime['status'],
            simulator_initialization_complete=None if runtime is None else runtime['simulator_initialization_complete'],
            canonical_position_schedule_coverage=None if runtime is None else runtime['canonical_position_schedule_coverage'],
            runtime_error=None if runtime is None else runtime.get('error'), finished_at_utc=stamp())

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = {executor.submit(consume, case): case for case in PIDS}
        for future in as_completed(futures):
            case = futures[future]
            try:
                future.result()
            except Exception as error:
                update(case, status='CONSUMER_FAILED', exception_type=type(error).__name__, error=str(error))
                (output / f'{case}_exception.txt').write_text(traceback.format_exc())
                traceback.print_exc()
    state.update(status='COMPLETE', finished_at_utc=stamp())
    update('consumer', status='COMPLETE')
    print(json.dumps(state, indent=2), flush=True)
    return 0 if all(state['cases'][case].get('runtime_exit_code') == 0 for case in PIDS) else 1


if __name__ == '__main__':
    raise SystemExit(main())
