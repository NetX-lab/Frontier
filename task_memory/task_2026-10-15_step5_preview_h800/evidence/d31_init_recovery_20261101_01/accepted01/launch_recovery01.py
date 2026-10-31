"""Run one recovered initializer and one observation after its successful exit."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parent
REPO = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-gating-physical-20261031')
COMMIT = 'cabcff41ad79be34adff4e971288e26a717f5b36'


def stamp():
    return datetime.now(timezone.utc).isoformat()


def main(case):
    assert case in ('h200_32', 'h200_64')
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip() == COMMIT
    assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=REPO, text=True).strip()
    terminal = json.loads((ROOT / 'terminal01' / 'receipt01.json').read_text())['originals'][case]
    assert terminal['status'] == 'TIMED_OUT' and terminal['actual_exit_code'] == 124
    output = ROOT / case / 'recovery01'
    output.mkdir(exist_ok=False)
    state = dict(status='INITIALIZER_RUNNING', case=case, pid=os.getpid(), started_at_utc=stamp(),
        purpose='SOLE_RECOVERED_CASE_LAUNCHER', original_timeout_exit=terminal['actual_exit_code'],
        original_result_preserved=True, completed_original_estimators_restarted=False,
        normal_exit_code=None, runtime_started=False, runtime_exit_code=None, routing_admission=False,
        canonical_position_schedule_coverage=False, entry_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

    def save():
        pending = output / 'state01.json.pending'
        pending.write_text(json.dumps(state, indent=2) + '\n')
        pending.replace(output / 'state01.json')

    save()
    try:
        command = ['timeout', '7200s', sys.executable, '-u', '-B', str(ROOT / 'run_recovery_init01.py'), case]
        state.update(normal_command=command, normal_entry_sha256=hashlib.sha256(
            (ROOT / 'run_recovery_init01.py').read_bytes()).hexdigest())
        save()
        with (ROOT / case / 'normal_init02.log').open('x') as stream:
            child = subprocess.Popen(command, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT)
            state['normal_timeout_pid'] = child.pid
            save()
            state['normal_exit_code'] = child.wait()
        normal_path = ROOT / case / 'normal_init02' / 'state01.json'
        normal = json.loads(normal_path.read_text()) if normal_path.exists() else None
        state['normal_status'] = None if normal is None else normal['status']
        state['normal_terminal_at_utc'] = stamp()
        if (state['normal_exit_code'] != 0 or normal is None or normal['status'] != 'COMPLETE'
                or not normal['normal_initialization_complete'] or normal['seeded_keys_refit'] != 0):
            state.update(status='INITIALIZER_NOT_COMPLETE', finished_at_utc=stamp())
            save()
            return state['normal_exit_code'] or 1
        command = ['timeout', '7200s', sys.executable, '-u', '-B', str(ROOT / 'observe_recovery01.py'), case]
        state.update(status='RUNTIME_RUNNING',
            runtime_command=command, bootstrap_sha256=hashlib.sha256(
                (ROOT / 'observe_recovery01.py').read_bytes()).hexdigest())
        save()
        with (ROOT / f'{case}_runtime01.log').open('x') as stream:
            child = subprocess.Popen(command, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT)
            state.update(runtime_timeout_pid=child.pid, runtime_started=True,
                runtime_started_at_utc=stamp())
            save()
            state['runtime_exit_code'] = child.wait()
        runtime_path = ROOT / case / 'runtime01' / 'state01.json'
        runtime = json.loads(runtime_path.read_text()) if runtime_path.exists() else None
        state.update(status='RUNTIME_COMPLETE' if state['runtime_exit_code'] == 0 else 'RUNTIME_FAILED',
            runtime_status=None if runtime is None else runtime['status'],
            simulator_initialization_complete=None if runtime is None else runtime['simulator_initialization_complete'],
            canonical_position_schedule_coverage=None if runtime is None else runtime['canonical_position_schedule_coverage'],
            runtime_error=None if runtime is None else runtime.get('error'), finished_at_utc=stamp())
        save()
        return state['runtime_exit_code']
    except Exception as error:
        state.update(status='LAUNCHER_FAILED', exception_type=type(error).__name__, error=str(error), finished_at_utc=stamp())
        (output / 'exception.txt').write_text(traceback.format_exc())
        save()
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1]))
