"""Run the dependent audit after a kernel exit notification, without status polling."""
import json
import os
from pathlib import Path
import resource
import select
import subprocess

ROOT = Path(__file__).resolve().parent
SOURCE = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-11a-package')
PYTHON = '/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python'


def main():
    resource.setrlimit(resource.RLIMIT_AS, (31457280 * 1024, 31457280 * 1024))
    state_path = ROOT / 'execution02.json'
    state = json.loads(state_path.read_text())
    if state['status'] == 'RUNNING':
        try:
            descriptor = os.pidfd_open(state['supervisor_pid'])
        except ProcessLookupError:
            descriptor = None
        if descriptor is not None:
            try:
                select.select([descriptor], [], [])
            finally:
                os.close(descriptor)
        state = json.loads(state_path.read_text())
    assert state['status'] == 'COMPLETE', state
    environment = dict(os.environ, PYTHONPATH=str(SOURCE), TMPDIR=str(ROOT / 'tmp'),
        PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
        NUMEXPR_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
    command = ['timeout', '300s', PYTHON, '-u', '-B', str(ROOT / 'audit_outputs02.py')]
    with (ROOT / 'audit02.log').open('x') as log:
        result = subprocess.run(command, cwd=SOURCE, env=environment, stdout=log, stderr=subprocess.STDOUT)
    print('AUDIT_EXIT', result.returncode, ROOT / 'audit02.log', flush=True)
    raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
