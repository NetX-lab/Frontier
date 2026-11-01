#!/usr/bin/env bash
set -e -o noclobber
ulimit -Sv 31457280
export PYTHONPATH=/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/data/ycfeng/tmp/d31_11_runtime_integration_20261101_01
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export WANDB_DISABLED=true VIDUR_DISABLE_WANDB=1
ROOT=/data/ycfeng/tmp/d31_11_runtime_integration_20261101_01
CASE=$1
case "$CASE" in h200_32|h200_64) ;; *) exit 2 ;; esac

# Retain the existing Popen/wait protocol, without its automatic observer step.
# A detached session and regular logs preserve terminal evidence across server restarts.
setsid --wait /usr/bin/python3 -u -B - "$CASE" "$ROOT" > "$ROOT/$CASE/launch03.log" 2>&1 <<'PY'
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import subprocess
import sys

case, root = sys.argv[1], Path(sys.argv[2])
assert resource.getrlimit(resource.RLIMIT_AS)[0] == 30 * 1024**3
manifest = json.loads((root / 'frozen_manifest02.json').read_text())
repo = Path(manifest['runtime_source'])
out = root / case
assert not (out / 'normal_init02').exists()
assert not (out / 'launch_start03.json').exists()
assert not (out / 'external_terminal03.json').exists()

def pid_identity(pid):
    path = Path('/proc') / str(pid)
    if not path.exists():
        return {'pid': pid, 'live_at_snapshot': False}
    tail = (path / 'stat').read_text().rsplit(')', 1)[1].split()
    return {'pid': pid, 'live_at_snapshot': True, 'start_ticks': int(tail[19]),
            'command': (path / 'cmdline').read_bytes().replace(b'\0', b' ').decode(),
            'cgroup': (path / 'cgroup').read_text()}

command = ['timeout', '7200s',
    '/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python',
    '-u', '-B', str(root / 'run_recovery_init01.py'), case]
with (out / 'normal_init02.log').open('x') as log:
    child = subprocess.Popen(command, cwd=repo, stdout=log, stderr=subprocess.STDOUT)
    start = {'case': case, 'started_at_utc': datetime.now(timezone.utc).isoformat(),
             'command': command, 'supervisor': pid_identity(os.getpid()),
             'timeout': pid_identity(child.pid),
             'address_space_limit_bytes': resource.getrlimit(resource.RLIMIT_AS)[0],
             'runtime_started': False, 'automatic_retry': False}
    with (out / 'launch_start03.json').open('x') as handle:
        handle.write(json.dumps(start, indent=2) + '\n')
    exit_code = child.wait()
terminal = {'case': case, 'actual_exit_code': exit_code,
            'finished_at_utc': datetime.now(timezone.utc).isoformat(),
            'supervisor_pid': os.getpid(), 'timeout_pid': child.pid,
            'runtime_started': False, 'automatic_retry': False}
with (out / 'external_terminal03.json').open('x') as handle:
    handle.write(json.dumps(terminal, indent=2) + '\n')
print(json.dumps(terminal), flush=True)
raise SystemExit(exit_code)
PY
