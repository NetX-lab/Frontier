"""Collect the original source02 runs and inspect cached support exactly once."""
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/data/ycfeng/tmp/d31_inventory_20261030')
SOURCE = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7')
COVERAGE = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/moe_curve_coverage.py')
ANALYSIS = Path('/data/ycfeng/tmp/d31_item2b_analysis_20261029')
CASES = {'h200_32': 2247848, 'h200_64': 2247895}
SCRIPT_SHA256 = hashlib.sha256(COVERAGE.read_bytes()).hexdigest()
ENVIRONMENT = {name: os.environ[name] for name in (
    'PYTHONPATH', 'TMPDIR', 'PYTHONDONTWRITEBYTECODE', 'OMP_NUM_THREADS',
    'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'WANDB_DISABLED', 'VIDUR_DISABLE_WANDB')}

def stamp():
    return datetime.now(timezone.utc).isoformat()

def original_running(pid, inventory):
    cmdline = Path(f'/proc/{pid}/cmdline')
    if not cmdline.exists():
        return False
    values = cmdline.read_bytes().split(b'\x00')
    return str(inventory).encode() in values and any(b'moe_source_inventory.py' in v for v in values)

async def collect(case, pid):
    inventory = ROOT / f'{case}_source02'
    output = ROOT / f'{case}_coverage01'
    receipt = {'case': case, 'original_inventory_pid': pid, 'started_at_utc': stamp(),
               'inventory': str(inventory), 'output': str(output),
               'coverage_script_sha256': SCRIPT_SHA256, 'environment': ENVIRONMENT,
               'source_checkout': str(SOURCE), 'purpose': 'ORIGINAL_SOURCE02_SUPPORT_COLLECTION_ONLY'}
    try:
        if output.exists():
            raise ValueError('Coverage output already exists; do not duplicate this collector')
        deadline = time.monotonic() + 36000
        print(json.dumps({'case': case, 'state': 'WAITING_ORIGINAL_SOURCE02', 'pid': pid}), flush=True)
        while original_running(pid, inventory):
            if time.monotonic() >= deadline:
                raise TimeoutError('Original source02 did not complete within its existing time budget')
            await asyncio.sleep(10)
        summary = json.loads((inventory / 'inventory_summary.json').read_text())
        metrics = summary['request_metrics']
        if (summary['status'] != 'PASS' or summary['case'] != case
                or metrics['formal_requests'] != 128 or metrics['total_tokens'] != 917504
                or metrics['output_tokens'] != 131072
                or summary['canonical_position_schedule_coverage']):
            raise ValueError('Original source02 failed complete formal-request inventory acceptance')
        if hashlib.sha256(COVERAGE.read_bytes()).hexdigest() != SCRIPT_SHA256:
            raise ValueError('Coverage script changed after the collector was started')
        if subprocess.check_output(['git', 'status', '--porcelain'], cwd=SOURCE).strip():
            raise ValueError('The simulator source checkout is no longer clean')
        argv = [sys.executable, '-u', '-B', str(COVERAGE), '--inventory-dir', str(inventory),
                '--analysis-dir', str(ANALYSIS / 'resume02'), '--cache-root', str(ANALYSIS / 'native01'),
                '--output-dir', str(output)]
        receipt.update(invocation=argv, inventory_completed_at_utc=stamp(),
                       simulator_source=summary['simulator_source'])
        print(json.dumps({'case': case, 'state': 'RUNNING_COVERAGE', 'forwards': summary['forwards']}), flush=True)
        with (ROOT / f'{case}_coverage01.log').open('x') as log:
            child = await asyncio.create_subprocess_exec(*argv, cwd=SOURCE, stdout=log, stderr=asyncio.subprocess.STDOUT)
            code = await child.wait()
        receipt['coverage_exit_code'] = code
        if code:
            raise ValueError(f'Coverage CLI exited {code}; inspect its retained log')
        result = json.loads((output / 'coverage_summary.json').read_text())
        receipt.update(collection_status='PASS', support_status=result['status'],
                       queries=result['queries'], supported_queries=result['supported_queries'],
                       missing_unique_queries=result['missing_unique_queries'],
                       canonical_position_schedule_coverage=False, price_publication=False)
    except Exception as exc:
        receipt.update(collection_status='FAIL', error=f'{type(exc).__name__}: {exc}')
    receipt['finished_at_utc'] = stamp()
    (ROOT / f'{case}_coverage01_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt), flush=True)
    return receipt

async def main():
    results = await asyncio.gather(*(collect(case, pid) for case, pid in CASES.items()))
    result = {'collection_status': 'PASS' if all(r['collection_status'] == 'PASS' for r in results) else 'FAIL',
              'cases': results, 'price_publication': False, 'gpu_operations': 0}
    (ROOT / 'coverage_collection01.json').write_text(json.dumps(result, indent=2) + '\n')
    return 0 if result['collection_status'] == 'PASS' else 1

if __name__ == '__main__':
    sys.exit(asyncio.run(main()))
