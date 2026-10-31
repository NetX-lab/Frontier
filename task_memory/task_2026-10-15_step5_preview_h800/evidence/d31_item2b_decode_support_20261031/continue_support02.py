"""Run existing source support once, after the original collector finishes fitting."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT = Path('/data/ycfeng/tmp/d31_decode_support_20261031_01')
ORIGINAL = Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01')
FOLLOWUP = Path('/data/ycfeng/tmp/d31_h20064_source_followup_submit_20261031_01')
REPO = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7')
PYTHON = '/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python'
ENTRY = ROOT / 'moe_curve_coverage01.py'


def stamp():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    with path.open('rb') as stream:
        result = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def model_inputs(case):
    package_case = case.replace('_', '')
    event = ORIGINAL / 'results' / f'item2b_{package_case}_prefill_cuda_event_20261030_01'
    if case == 'h200_64':
        event = FOLLOWUP / 'results' / 'item2b_h20064_prefill_cuda_event_source_followup_20261031_01'
    return [event,
            ORIGINAL / 'results' / f'item2b_{package_case}_prefill_kernel_only_20261030_01',
            ORIGINAL / 'results' / f'item2b_{package_case}_decode_kernel_only_20261030_01']


def inspect(case):
    receipts = []
    for run in model_inputs(case):
        path = run / 'collection.json'
        if not path.exists():
            return None, None
        # The original collector writes this receipt while its fit is in progress.
        try:
            record = json.loads(path.read_text())
        except json.JSONDecodeError:
            return None, None
        status = record['status']
        if status == 'ANALYSIS_COMPLETE':
            assert record['analysis_exit_code'] == 0
            assert record['platform_status']['phase'] == 'Succeeded'
            assert record['creator'] == 'i-fengyicheng'
            receipts.append(record)
        elif status.endswith('UNVERIFIED') or 'FAILED' in status:
            return None, {'case': case, 'status': 'ORIGINAL_ANALYSIS_UNVERIFIED',
                          'receipt': str(path), 'original_status': status}
        else:
            return None, None
    return receipts, None


def coverage(case, receipts):
    work = ROOT / case
    work.mkdir(exist_ok=False)
    index = work / 'model_index'
    index.mkdir()
    partitions = []
    sources = []
    links = {}
    for run, receipt in zip(model_inputs(case), receipts):
        analysis = run / 'analysis01'
        summary_path = analysis / 'summary.json'
        summary = json.loads(summary_path.read_text())
        sources.append({'run_id': receipt['run_id'], 'job_name': receipt['job_name'],
                        'summary': str(summary_path), 'sha256': digest(summary_path)})
        for part in summary['partitions']:
            if not part['fitted']:
                continue
            original = analysis / part['method'] / 'cache' / f'{part["operator"]}_{part["model_hash"]}.pkl'
            destination = index / part['method'] / 'cache' / original.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination in links:
                assert digest(original) == links[destination]
            else:
                links[destination] = digest(original)
                destination.symlink_to(original)
                partitions.append(part)
    # This index references complete fitted models. It neither refits nor publishes CSVs.
    (index / 'summary.json').write_text(json.dumps({'partitions': partitions}, indent=2) + '\n')
    provenance = {'case': case, 'sources': sources, 'model_index': str(index),
                  'selected_generation_per_family': 'H20064 PREFILL CE uses the whole follow-up; all other role/families use their original collection',
                  'heldout_rows_promoted': False, 'models_refitted': False,
                  'price_publication': False, 'routing_switch': False}
    (work / 'model_sources.json').write_text(json.dumps(provenance, indent=2) + '\n')
    command = ['timeout', '7200s', PYTHON, '-u', '-B', str(ENTRY),
               '--inventory-dir', str(Path('/data/ycfeng/tmp/d31_inventory_20261030') / f'{case}_source02'),
               '--analysis-dir', str(index), '--cache-root', str(index),
               '--output-dir', str(work / 'support01')]
    env = os.environ.copy()
    temp = work / 'tmp'
    temp.mkdir()
    env.update(PYTHONPATH=str(REPO), PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               TMPDIR=str(temp), JOBLIB_TEMP_FOLDER=str(temp))
    result = {'case': case, 'status': 'CHECKING_SUPPORT', 'started_at_utc': stamp(),
              'command': command, 'cwd': str(REPO), 'entry_sha256': digest(ENTRY),
              'sources': sources, 'price_publication': False, 'routing_switch': False}
    receipt_path = work / 'command_receipt.json'
    receipt_path.write_text(json.dumps(result, indent=2) + '\n')
    with (work / 'support01.log').open('x') as log:
        process = subprocess.Popen(command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
        result['support_pid'] = process.pid
        receipt_path.write_text(json.dumps(result, indent=2) + '\n')
        code = process.wait()
    result.update(exit_code=code, finished_at_utc=stamp(),
                  status='SUPPORT_ANALYSIS_COMPLETE' if code == 0 else 'SUPPORT_UNVERIFIED')
    if code == 0:
        summary_path = work / 'support01/coverage_summary.json'
        summary = json.loads(summary_path.read_text())
        by_role = {}
        for role in ('PREFILL', 'DECODE'):
            parts = [p for p in summary['partitions'] if p['role'] == role]
            by_role[role] = {'supported': sum(p['supported'] for p in parts),
                             'missing': sum(p['missing'] for p in parts)}
        missing_roles = Counter()
        reasons = Counter()
        with gzip.open(work / 'support01/missing_queries.jsonl.gz', 'rt') as stream:
            for line in stream:
                row = json.loads(line)
                missing_roles[row['role']] += 1
                reasons[(row['role'], row['reason'])] += 1
        result.update(summary=str(summary_path), domain_status=summary['status'],
                      by_role=by_role, missing_unique_by_role=dict(missing_roles),
                      missing_reasons=[{'role': role, 'reason': reason, 'count': count}
                                       for (role, reason), count in sorted(reasons.items())],
                      actual_position_priced_schedule_checked=False)
    receipt_path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    assert ENTRY.is_file() and REPO.is_dir() and Path(PYTHON).is_file()
    deadline = time.monotonic() + 21600
    results = {}
    state_path = ROOT / 'state01.json'
    while len(results) < 2 and time.monotonic() < deadline:
        for case in ('h200_64', 'h200_32'):
            if case in results:
                continue
            receipts, failure = inspect(case)
            if failure:
                results[case] = failure
            elif receipts is not None:
                try:
                    results[case] = coverage(case, receipts)
                except Exception as error:
                    results[case] = {'case': case, 'status': 'SUPPORT_UNVERIFIED',
                                     'error_type': type(error).__name__, 'error': str(error)}
                    print('SUPPORT_UNVERIFIED', case, type(error).__name__, flush=True)
        state_path.write_text(json.dumps({'updated_at_utc': stamp(), 'continuation_pid': os.getpid(),
                             'status': 'COMPLETE' if len(results) == 2 else 'WAITING_FOR_ORIGINAL_COLLECTOR',
                             'results': results, 'pending': [c for c in ('h200_64', 'h200_32') if c not in results],
                             'collector_replaced': False, 'gpu_control_operations': 0,
                             'price_publication': False, 'routing_switch': False}, indent=2) + '\n')
        if len(results) < 2:
            time.sleep(30)
    if len(results) < 2:
        print('WAIT_LIMIT_REACHED; ORIGINAL COLLECTOR AND JOBS ARE UNAFFECTED', flush=True)
        return 2
    return 0 if all(r['status'] == 'SUPPORT_ANALYSIS_COMPLETE' for r in results.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
