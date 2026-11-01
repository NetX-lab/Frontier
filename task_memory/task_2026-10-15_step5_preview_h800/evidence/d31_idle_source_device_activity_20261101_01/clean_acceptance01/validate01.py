"""Run final affected checks and the existing clean fidelity matrix once."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys


root = Path(__file__).resolve().parent
manifest = json.loads((root / 'source_manifest01.json').read_text())
repo = Path(manifest['candidate'])
state_path = root / 'validation_state01.json'
if state_path.exists():
    raise RuntimeError('Inspect the existing validation receipt instead of repeating work')
state = dict(status='RUNNING', supervisor_pid=os.getpid(), candidate=manifest['candidate'],
             candidate_commit=manifest['candidate_commit'], commands=[],
             started_at_utc=datetime.now(timezone.utc).isoformat(), python=sys.version)


def save():
    state_path.write_text(json.dumps(state, indent=2) + '\n')


def run(name, command, timeout):
    log = root / f'{name}.log'
    record = dict(name=name, command=command, cwd=str(repo), log=str(log),
                  timeout_seconds=timeout, started_at_utc=datetime.now(timezone.utc).isoformat())
    state['commands'].append(record)
    save()
    with log.open('w') as stream:
        result = subprocess.run(command, cwd=repo, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)
    record.update(exit_code=result.returncode, finished_at_utc=datetime.now(timezone.utc).isoformat())
    save()
    if result.returncode:
        raise RuntimeError(f'{name} failed with exit {result.returncode}; inspect {log}')


try:
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip() == manifest['candidate_commit']
    assert subprocess.check_output(['git', 'status', '--porcelain'], cwd=repo, text=True) == ''
    save()
    tests = ['tests/unit/test_step5_moe_role_binding.py',
             'tests/unit/test_step5_moe_device_pricing.py', 'tests/unit/test_step5_device_activity.py',
             'tests/unit/test_step5_moe_profiling.py', 'tests/unit/test_step5_gating_physical_features.py',
             'tests/unit/test_step5_moe_curves_runtime.py', 'tests/unit/test_step5_measured_ffn.py',
             'tests/unit/test_step5_measured_training.py', 'tests/unit/test_moe_prediction_coverage.py',
             'tests/unit/test_moe_grouped_gemm_padded_features.py',
             'tests/integration/test_step5_measured_main.py', 'tests/integration/test_pr33_nondummy_acceptance.py',
             'tests/unit/test_step5_moe_curve_analysis.py', 'tests/unit/test_step5_moe_qualified_models.py']
    run('affected01', [sys.executable, '-B', '-m', 'pytest', '-q', *tests,
                      '--basetemp=' + str(root / 'pytest01'), '-o', 'cache_dir=' + str(root / 'pytest_cache')], 900)
    state['affected_tests_complete'] = True
    save()
    driver = 'tests/e2e/refactor_fidelity/run_matrix.py'
    output = root / 'fidelity01'
    run('fidelity_run01', [sys.executable, '-u', '-B', driver, 'run', '--repo-root', str(repo),
                          '--label', 'candidate', '--output-root', str(output),
                          '--python-bin', sys.executable, '--clean-cache'], 1800)
    run('fidelity_compare01', [sys.executable, '-u', '-B', driver, 'compare', '--output-root', str(output),
                              '--baseline-label', '/data/ycfeng/tmp/d31_gate_physical_fidelity_20261031_01/candidate01',
                              '--candidate-label', 'candidate'], 300)
    assert subprocess.check_output(['git', 'status', '--porcelain'], cwd=repo, text=True) == ''
    state.update(status='COMPLETE', finished_at_utc=datetime.now(timezone.utc).isoformat())
    save()
except BaseException as error:
    state.update(status='FAILED', error=repr(error), finished_at_utc=datetime.now(timezone.utc).isoformat())
    save()
    raise
