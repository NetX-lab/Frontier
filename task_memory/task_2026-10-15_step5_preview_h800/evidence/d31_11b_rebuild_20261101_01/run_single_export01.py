"""Export and fit one completed single-generation case without waiting for DECODE."""
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

NEW = Path('/data/ycfeng/tmp/d31_11b_rebuild_20261101_01')
CLEAN = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-11b-rebuild')
EVIDENCE = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_11b_rebuild_20261101_01')
PY = '/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python'


def run(command, log):
    with log.open('x') as stream:
        result = subprocess.run(command, cwd=CLEAN, stdout=stream, stderr=subprocess.STDOUT)
    assert result.returncode == 0, (command, result.returncode, str(log))


def main():
    generation = sys.argv[1]
    config = next(row for row in json.loads((NEW / 'preflight01.json').read_text())['generations']
                  if row['generation'] == generation)
    assert not (config['case'] == 'h200_64' and config['role'] == 'DECODE')
    collection = json.loads((NEW / 'results' / generation / 'collection.json').read_text())
    assert collection['status'] == 'ANALYSIS_COMPLETE' and collection['analysis_exit_code'] == 0
    resource.setrlimit(resource.RLIMIT_AS, (31457280 * 1024, 31457280 * 1024))
    os.environ.update(PYTHONPATH=str(CLEAN), TMPDIR='/data/ycfeng/tmp', PYTHONDONTWRITEBYTECODE='1',
                      OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    case, role = config['case'], config['role'].lower()
    run_root = NEW / 'case_runs01' / case / role
    run_root.mkdir(parents=True)
    state_path = run_root / 'execution01.json'
    state = dict(status='RUNNING', case=case, role=role.upper(), generation=generation,
                 supervisor_pid=os.getpid(), started_at_utc=datetime.now(timezone.utc).isoformat(), commands=[])
    state_path.write_text(json.dumps(state, indent=2) + '\n')
    started = time.monotonic()
    # A process-local copy of the read-only checker avoids races between two completed PREFILL cases.
    checker = (NEW / 'scripts/check_frame_admission01.py').read_text()
    checker = checker.replace("ROOT = Path('/data/ycfeng/tmp/d31_11b_rebuild_20261101_01/scripts')",
                              'ROOT = Path(' + repr(str(run_root)) + ')')
    local_checker = run_root / 'check_frame_admission01.py'
    local_checker.write_text(checker)
    command = ['timeout', '300s', PY, '-B', str(local_checker), generation]
    state['commands'].append(command)
    run(command, run_root / 'frame_admission01.log')
    plan = json.loads((run_root / 'frame_admission02.json').read_text())
    assert len(plan['results']) == 1
    result = plan['results'][0]
    (EVIDENCE / (generation + '_frame_admission.json')).write_text(json.dumps(plan, indent=2) + '\n')
    spec = importlib.util.spec_from_file_location('frame_export', NEW / 'scripts/export_qualified_frames01.py')
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    receipt = exporter.export(result)
    receipt_path = Path(receipt['target']).with_suffix('.receipt.json')
    command = ['timeout', '7200s', PY, '-u', '-B', str(CLEAN / 'task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_qualified_moe_inputs_20261031/verify_consumer01.py'), receipt['target']]
    state['commands'].append(command)
    run(command, run_root / 'consumer01.log')
    baseline = next(row for row in json.loads((NEW / 'baseline01.json').read_text())
                    if row['case'] == case and row['role'] == role.upper())
    output = NEW / 'models01' / case / role / 'KERNEL_ONLY'
    command = ['timeout', '7200s', PY, '-u', '-B', str(CLEAN / 'tests/integration/step5_pd/moe_qualified_models.py'),
               '--input-receipt', str(receipt_path), '--output-dir', str(output), '--training-jobs', '4',
               '--seed-cache', baseline['seed_cache']]
    state['commands'].append(command)
    state_path.write_text(json.dumps(state, indent=2) + '\n')
    run(command, run_root / 'fit01.log')
    summary = json.loads((output / 'summary.json').read_text())
    assert summary['status'] == 'COMPLETE' and all(part['fitted'] for part in summary['partitions'])
    state.update(status='COMPLETE', receipt=str(receipt_path), model_summary=str(output / 'summary.json'),
                 wall_seconds=time.monotonic() - started, finished_at_utc=datetime.now(timezone.utc).isoformat())
    state_path.write_text(json.dumps(state, indent=2) + '\n')
    (EVIDENCE / (case + '_' + role + '_execution01.json')).write_text(json.dumps(state, indent=2) + '\n')
    print(json.dumps(dict(status='COMPLETE', case=case, role=role, old_cells=baseline['retained_rows'],
                          new_cells=receipt['retained_rows'], maximum_qualified_relative_error=summary['maximum_qualified_relative_error'],
                          execution=str(state_path), model_summary=state['model_summary']), indent=2), flush=True)


if __name__ == '__main__':
    main()
