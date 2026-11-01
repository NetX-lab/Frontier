"""Run the attempt-06 observer exactly once under the frozen environment and record its actual exit.

Differences from start_observer05.py: entry observe_runtime02.py, output runtime02, a 48 h cap
whose SIGTERM the entry turns into a STOPPED terminal state, and a 900 s SIGKILL backstop.
"""
from datetime import datetime, timezone
import hashlib, json, os, resource, subprocess, sys
from pathlib import Path

ROOT = Path('/data/ycfeng/tmp/d31_11_runtime_recovery_20261101_04')
REPO = '/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify'
PYTHON = '/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python'
OBSERVER_SHA256 = '894b5cee3084dc1809931af3d230c2633f4918b0d5b8910d39c67c4624855555'
case = sys.argv[1]
assert case in ('h200_32', 'h200_64')
base = ROOT / case
acceptance = json.loads((Path(__file__).parent / f'{case}_acceptance05.json').read_text())
assert acceptance['verdict'] == 'PASS'
assert json.loads((base / 'observer_terminal05.json').read_text())['actual_exit_code'] == 124
assert hashlib.sha256((ROOT / 'observe_runtime02.py').read_bytes()).hexdigest() == OBSERVER_SHA256
assert not (base / 'runtime02').exists() and not (base / 'observer_start06.json').exists()
stamp = lambda: datetime.now(timezone.utc).isoformat()
cache_index = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((base / 'normal_init02/cache').glob('*.pkl'))}
(base / 'cache_sha_before_observer06.json').write_text(json.dumps(cache_index, indent=1) + '\n')
env = dict(os.environ, PYTHONPATH=REPO, PYTHONDONTWRITEBYTECODE='1', TMPDIR=str(ROOT), OMP_NUM_THREADS='1',
           OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', WANDB_DISABLED='true', VIDUR_DISABLE_WANDB='1')
limit = 30 * 2**30
command = ['timeout', '-k', '900s', '48h', PYTHON, '-u', '-B', str(ROOT / 'observe_runtime02.py'), case]
with open(base / 'runtime02.log', 'x') as log:
    child = subprocess.Popen(command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_AS, (limit, resource.getrlimit(resource.RLIMIT_AS)[1])))
(base / 'observer_start06.json').write_text(json.dumps(dict(case=case, started_at_utc=stamp(), supervisor_pid=os.getpid(),
    timeout_pid=child.pid, command=command, cwd=REPO, rlimit_as_soft=limit, observer_sha256=OBSERVER_SHA256,
    cached_models=len(cache_index), automatic_retry=False), indent=1) + '\n')
code = child.wait()
(base / 'observer_terminal06.json').write_text(json.dumps(dict(case=case, actual_exit_code=code, finished_at_utc=stamp(), timeout_pid=child.pid), indent=1) + '\n')
