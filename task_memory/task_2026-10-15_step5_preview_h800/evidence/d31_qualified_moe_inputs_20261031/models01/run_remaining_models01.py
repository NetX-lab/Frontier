"""Fit the four remaining qualified inputs once with isolated output caches."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
REPO = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-role-inputs-20261031')
ENTRY = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/moe_qualified_models.py')
PYTHON = '/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python'
STATE = ROOT / 'remaining_models_state01.json'
assert not STATE.exists(), 'Consume the existing run; do not launch twice'
cases = [
    ('h200_32', 'decode', 'moe_kernel_only.csv', 'KERNEL_ONLY'),
    ('h200_32', 'prefill', 'moe_kernel_only.csv', 'KERNEL_ONLY'),
    ('h200_64', 'prefill', 'moe.csv', 'CUDA_EVENT'),
    ('h200_64', 'prefill', 'moe_kernel_only.csv', 'KERNEL_ONLY'),
]
stamp = lambda: datetime.now(timezone.utc).isoformat()
state = dict(status='STARTING', started_at_utc=stamp(), pid=os.getpid(), cwd=str(REPO),
    entry=str(ENTRY), entry_sha256=hashlib.sha256(ENTRY.read_bytes()).hexdigest(),
    environment={k: os.environ[k] for k in ['PYTHONPATH', 'TMPDIR', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'PYTHONDONTWRITEBYTECODE']},
    runs=[], first_fit_repeated=False, price_publication=False)
pending = []
for case, role, filename, method in cases:
    output = ROOT / 'models01' / case / role / method
    assert not output.exists(), output
    receipt = ROOT / case / role / (filename + '.receipt.json')
    assert receipt.is_file()
    log = ROOT / f'{case}_{role}_{method.lower()}_fit01.log'
    assert not log.exists()
    command = ['timeout', '7200s', PYTHON, '-u', '-B', str(ENTRY),
        '--input-receipt', str(receipt), '--output-dir', str(output), '--training-jobs', '4']
    record = dict(case=case, role=role, method=method, output=str(output), command=command, log=str(log), status='PREPARED')
    state['runs'].append(record)
    pending.append(record)
STATE.write_text(json.dumps(state, indent=2) + '\n')
live = []
for record in pending:
    log = Path(record['log']).open('x')
    child = subprocess.Popen(record['command'], cwd=REPO, env=os.environ.copy(), stdout=log, stderr=subprocess.STDOUT)
    log.close()
    record.update(status='RUNNING', pid=child.pid, started_at_utc=stamp())
    live.append((child, record))
    state['status'] = 'RUNNING'
    STATE.write_text(json.dumps(state, indent=2) + '\n')
    print('STARTED', record['case'], record['role'], record['method'], child.pid, flush=True)
while live:
    for child, record in list(live):
        code = child.poll()
        if code is None:
            continue
        summary_path = Path(record['output']) / 'summary.json'
        record.update(status='COMPLETE' if code == 0 and summary_path.is_file() else 'UNVERIFIED',
                      exit_code=code, finished_at_utc=stamp())
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text())
            record['result'] = {k: v for k, v in summary.items() if k != 'partitions'}
            record['fitted_partitions'] = sum(part['fitted'] for part in summary['partitions'])
        live.remove((child, record))
        STATE.write_text(json.dumps(state, indent=2) + '\n')
        print('FINISHED', record['case'], record['role'], record['method'], code, flush=True)
    if live:
        time.sleep(5)
state.update(status='COMPLETE' if all(r['status'] == 'COMPLETE' for r in state['runs']) else 'UNVERIFIED', finished_at_utc=stamp())
STATE.write_text(json.dumps(state, indent=2) + '\n')
print(state['status'], flush=True)
sys.exit(0 if state['status'] == 'COMPLETE' else 1)
