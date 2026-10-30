"""Recheck the original immutable fixture stages after correcting JSON comparison."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path('/data/ycfeng/tmp/d31_moe_stages_20261030')
SOURCE = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7')
TOOL = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/moe_curve_stage.py')
ENV = {**os.environ, 'PYTHONPATH': str(SOURCE), 'PYTHONDONTWRITEBYTECODE': '1', 'TMPDIR': '/data/ycfeng/tmp',
       'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}

def verify(directory):
    stage = directory / 'package/stage'
    manifest = json.loads((stage / 'manifest.json').read_text())
    frozen = hashlib.sha256((stage / 'manifest.json').read_bytes()).hexdigest()
    command = ['timeout', '120s', sys.executable, '-B', str(TOOL), 'verify', '--stage', str(stage),
               '--output-dir', str(directory / 'verify02')]
    start = datetime.now(timezone.utc).isoformat()
    with (ROOT / (directory.name + '_verify02.log')).open('x') as stream:
        completed = subprocess.run(command, cwd=SOURCE, env=ENV, stdout=stream,
            stderr=subprocess.STDOUT, timeout=125)
    result = {'case': manifest['case'], 'role': manifest['measurement_role'], 'invocation': command,
              'cwd': str(SOURCE), 'started_at_utc': start, 'finished_at_utc': datetime.now(timezone.utc).isoformat(),
              'exit_code': completed.returncode, 'stage_manifest_sha256': frozen,
              'status': 'PASS' if completed.returncode == 0 else 'FAIL', 'constructed_fixture': True,
              'formal_request_acceptance': False, 'native_measurements': False, 'price_publication': False}
    if completed.returncode == 0:
        verification = json.loads((directory / 'verify02/verification.json').read_text())
        assert verification['status'] == 'PASS' and verification['platform_operations'] == 0
        topology = manifest['measurement_plan']['serving_topologies_per_role'][manifest['case']]
        expected = {split: manifest['input_counts'][split] *
                    (topology['attention_dp'] + topology['expert_parallel']) * 2 for split in ('train', 'heldout')}
        assert expected == manifest['expected_cells']
        assert len(verification['dry_runs']) == 2 * len(manifest['methods'])
        assert hashlib.sha256((stage / 'manifest.json').read_bytes()).hexdigest() == frozen
        result.update(source_files=verification['source_files'], methods=manifest['methods'],
                      planned_cells=sum(row['cells'] for row in verification['dry_runs']),
                      dry_run_commands=len(verification['dry_runs']), verification=str(directory / 'verify02/verification.json'))
    (directory / 'result02.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)
    return result

if __name__ == '__main__':
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(verify, sorted((ROOT / 'fixture01').iterdir())))
    result = {'status': 'PASS' if all(row['status'] == 'PASS' for row in results) else 'FAIL',
              'purpose': 'CONSTRUCTED_STAGE_CAPABILITY_ONLY', 'cases': results,
              'tool_sha256': hashlib.sha256(TOOL.read_bytes()).hexdigest(), 'python': sys.version,
              'platform_operations': 0, 'native_measurements': False, 'canonical_coverage': False, 'price_publication': False,
              'total_dry_run_commands': sum(row.get('dry_run_commands', 0) for row in results),
              'total_planned_cells': sum(row.get('planned_cells', 0) for row in results)}
    (ROOT / 'fixture02_result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'cases'}, indent=2), flush=True)
    sys.exit(0 if result['status'] == 'PASS' else 1)
