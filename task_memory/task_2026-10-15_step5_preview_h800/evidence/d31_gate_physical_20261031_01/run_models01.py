"""Run each physical-gate candidate after its original qualified fit completes."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
BASELINE = Path('/data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01')
REPO = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-gating-physical-20261031')
ENTRY = REPO / 'tests/integration/step5_pd/moe_qualified_models.py'
PYTHON = '/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python'
STATE = ROOT / 'models_state01.json'
stamp = lambda: datetime.now(timezone.utc).isoformat()

assert not STATE.exists(), 'Consume the existing candidate run instead of launching twice'
assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=REPO, text=True).strip()
state = dict(status='WAITING_FOR_BASELINES', pid=os.getpid(), started_at_utc=stamp(),
    cwd=str(REPO), commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip(),
    entry=str(ENTRY), entry_sha256=hashlib.sha256(ENTRY.read_bytes()).hexdigest(),
    environment={key: os.environ[key] for key in ('PYTHONPATH', 'TMPDIR',
        'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'PYTHONDONTWRITEBYTECODE')},
    runs=[], price_publication=False, original_fits_restarted=False)
for case, role, filename, method in [
    ('h200_32', 'prefill', 'moe.csv', 'CUDA_EVENT'),
    ('h200_32', 'prefill', 'moe_kernel_only.csv', 'KERNEL_ONLY'),
    ('h200_64', 'prefill', 'moe.csv', 'CUDA_EVENT'),
    ('h200_64', 'prefill', 'moe_kernel_only.csv', 'KERNEL_ONLY'),
    ('h200_32', 'decode', 'moe_kernel_only.csv', 'KERNEL_ONLY'),
    ('h200_64', 'decode', 'moe_kernel_only.csv', 'KERNEL_ONLY'),
]:
    output = ROOT / 'models01' / case / role / method
    baseline = BASELINE / 'models01' / case / role / method
    log = ROOT / f'{case}_{role}_{method.lower()}01.log'
    assert not output.exists() and not log.exists()
    command = ['timeout', '7200s', PYTHON, '-u', '-B', str(ENTRY),
        '--input-receipt', str(BASELINE / case / role / (filename + '.receipt.json')),
        '--output-dir', str(output), '--training-jobs', '4',
        '--seed-cache', str(baseline / method / 'cache')]
    state['runs'].append(dict(case=case, role=role, method=method,
        baseline=str(baseline), output=str(output), log=str(log),
        status='WAITING_FOR_BASELINE', command=command))
STATE.write_text(json.dumps(state, indent=2) + '\n')
live = []
while live or any(row['status'] == 'WAITING_FOR_BASELINE' for row in state['runs']):
    changed = False
    for row in state['runs']:
        summary_path = Path(row['baseline']) / 'summary.json'
        if row['status'] != 'WAITING_FOR_BASELINE' or not summary_path.exists():
            continue
        baseline = json.loads(summary_path.read_text())
        assert baseline['status'] == 'COMPLETE'
        receipt = json.loads(Path(row['command'][7]).read_text())
        assert baseline['input_sha256'] == receipt['target_sha256']
        assert state['entry_sha256'] == hashlib.sha256(ENTRY.read_bytes()).hexdigest()
        with Path(row['log']).open('x') as log:
            child = subprocess.Popen(row['command'], cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
        row.update(status='RUNNING', pid=child.pid, started_at_utc=stamp(),
            baseline_summary_sha256=hashlib.sha256(summary_path.read_bytes()).hexdigest())
        live.append((child, row))
        changed = True
        print('STARTED', row['case'], row['role'], row['method'], child.pid, flush=True)
    for child, row in list(live):
        code = child.poll()
        if code is None:
            continue
        result_path = Path(row['output']) / 'summary.json'
        row.update(status='COMPLETE' if code == 0 and result_path.is_file() else 'UNVERIFIED',
            exit_code=code, finished_at_utc=stamp())
        if result_path.exists():
            result = json.loads(result_path.read_text())
            row['result'] = {key: value for key, value in result.items() if key != 'partitions'}
            row['fitted_partitions'] = sum(part['fitted'] for part in result['partitions'])
            row['seed_reused_partitions'] = sum(part.get('reused_exact_cache', False)
                                               for part in result['partitions'])
        live.remove((child, row))
        changed = True
        print('FINISHED', row['case'], row['role'], row['method'], code, flush=True)
    if changed:
        state['status'] = 'RUNNING'
        STATE.write_text(json.dumps(state, indent=2) + '\n')
    if live or any(row['status'] == 'WAITING_FOR_BASELINE' for row in state['runs']):
        time.sleep(5)
state.update(status='COMPLETE' if all(row['status'] == 'COMPLETE' for row in state['runs'])
    else 'UNVERIFIED', finished_at_utc=stamp())
STATE.write_text(json.dumps(state, indent=2) + '\n')
print(state['status'], flush=True)
sys.exit(0 if state['status'] == 'COMPLETE' else 1)
