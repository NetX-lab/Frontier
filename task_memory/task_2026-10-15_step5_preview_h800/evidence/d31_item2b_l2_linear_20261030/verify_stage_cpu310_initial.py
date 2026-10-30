"""Verify the frozen L2 packages and their four actual inert producer commands."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from frontier.profiling.common.step5_job import describe_job

root = Path('/data/ycfeng/tmp/d31_l2_linear_20261030_01')
tasks = []
receipts = []
for role in ('prefill', 'decode'):
    output = root / role
    stage = output / 'stage'
    manifest = json.loads((stage / 'manifest.json').read_text())
    assert manifest['purpose'] == 'D31_L2_LINEAR_MEASUREMENTS'
    assert (manifest['gpu_tag'], manifest['charged_group'], manifest['gpus'], manifest['preemptible']) == ('H200', 'step_main', 1, False)
    assert manifest['source']['commit'] == '16d83e797ec6f8d6c2041f97455a94a1e8f3212e'
    assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=manifest['source']['repository']).strip()
    assert manifest['native_binding']['serving_pin_count'] == 53
    assert manifest['measurement_role'] == role.upper()
    assert manifest['image'] == manifest['native_binding']['native_reference']['image']
    assert manifest['cloud_output'].startswith('/mnt/codesign-exp/ycfeng/')
    assert manifest['source_mount'] == str(stage)
    assert set(manifest['sha256']) | {'manifest.json'} == {str(path.relative_to(stage)) for path in stage.rglob('*') if path.is_file()}
    for name, digest in manifest['sha256'].items():
        assert hashlib.sha256((stage / name).read_bytes()).hexdigest() == digest, name
    assert json.loads((stage / 'profile_artifacts/profile_plan.json').read_text()) == manifest['measurement_plan']
    actual_inventory = json.loads((stage / 'profile_artifacts/source_inventory_summary.json').read_text())
    expected_tokens = sorted({width for part in actual_inventory['widths'] if part['role'] == role.upper()
                             for width in part['source_physical_rows']})
    assert expected_tokens == manifest['actual_source_inventory']['tokens'] == manifest['linear_plan']['num_tokens']
    resources = describe_job(stage, manifest['measurement_plan']['generation'], worker_command=manifest['worker_command'],
        gpus=1, gpu_tag='H200', charged_group='step_main', preemptible=False,
        timeout_seconds=manifest['timeout_seconds'], image=manifest['image'])
    assert all(manifest[key] == value for key, value in resources.items())
    for name in ('submit.sh', 'submit_with_env.sh'):
        subprocess.run(['bash', '-n', str(stage / name)], check=True)
    subprocess.run(['bash', '-n'], input=manifest['worker_command'], text=True, check=True)
    subprocess.run(['sha256sum', '-c', 'SHA256SUMS'], cwd=stage / manifest['workload']['path'], check=True, stdout=subprocess.PIPE)
    actual_commands = [shlex.split(line.split(' 2>&1 | tee ', 1)[0])[2:]
        for line in manifest['worker_command'].splitlines()
        if line.startswith('bash tests/integration/step5_profiling/run_on_worker.sh ')]
    assert actual_commands == [item['arguments'] for item in manifest['producer_commands']]
    assert len(actual_commands) == 2
    for item in manifest['producer_commands']:
        assert item['family'] == 'linear'
        assert '--routing_input_file' not in item['arguments']
        assert item['arguments'][item['arguments'].index('--source_revision') + 1] == manifest['source']['commit']
        tasks.append((role, stage, output, manifest, item))
    receipts.append({'role': role.upper(), 'stage': str(stage), 'stage_files': len(manifest['sha256']),
        'expected_rows_per_method': manifest['expected_rows_per_method'],
        'manifest_sha256': hashlib.sha256((stage / 'manifest.json').read_bytes()).hexdigest(),
        'source': manifest['source'], 'tokens': expected_tokens, 'gpus': 1, 'preemptible': False})

def dry_run(task):
    role, stage, output, manifest, item = task
    environment = {**os.environ, 'PYTHONPATH': str(stage),
        'PYTHONDONTWRITEBYTECODE': '1', 'TMPDIR': '/data/ycfeng/tmp', 'VLLM_TARGET_DEVICE': 'cpu',
        'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
        'FRONTIER_STEP5_PROFILE_MANIFEST': str(stage / 'manifest.json'),
        'VLLM_MOE_ROUTING_SIMULATION_STRATEGY': 'position_cyclic', 'VLLM_MOE_SKIP_PADDING': '1'}
    argv = [sys.executable, '-B', *item['arguments'], '--dry_run']
    started = datetime.now(timezone.utc).isoformat()
    child = subprocess.run(argv, cwd=stage, env=environment, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, timeout=60)
    log = output / (item['method'] + '_dry_run.log')
    log.write_text(child.stdout)
    assert child.returncode == 0, (role, item['method'], child.returncode, str(log))
    lines = child.stdout.splitlines()
    result = json.loads('\n'.join(lines[lines.index('{'):]))
    model = result['models']['stepfun-ai/Step-5-Preview']
    assert result['num_tokens'] == manifest['linear_plan']['num_tokens']
    assert result['profile_method'] == item['method']
    assert model['plans'] == manifest['linear_plan']['plans']
    assert model['profiled_steps'] == manifest['linear_plan']['profiled_steps_per_method']
    return {'role': role.upper(), 'method': item['method'], 'invocation': argv, 'cwd': str(stage),
        'environment': {key: environment[key] for key in ('PYTHONPATH', 'PYTHONDONTWRITEBYTECODE',
            'TMPDIR', 'VLLM_TARGET_DEVICE', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'FRONTIER_STEP5_PROFILE_MANIFEST', 'VLLM_MOE_ROUTING_SIMULATION_STRATEGY', 'VLLM_MOE_SKIP_PADDING')},
        'started_at_utc': started, 'finished_at_utc': datetime.now(timezone.utc).isoformat(),
        'exit_code': child.returncode, 'profiled_steps': model['profiled_steps'],
        'expected_csv_rows': manifest['expected_rows_per_method'], 'log': str(log), 'status': 'PASS'}

with ThreadPoolExecutor(max_workers=4) as pool:
    results = list(pool.map(dry_run, tasks))
for receipt in receipts:
    stage = Path(receipt['stage'])
    manifest = json.loads((stage / 'manifest.json').read_text())
    assert set(manifest['sha256']) | {'manifest.json'} == {str(path.relative_to(stage)) for path in stage.rglob('*') if path.is_file()}
    for name, digest in manifest['sha256'].items():
        assert hashlib.sha256((stage / name).read_bytes()).hexdigest() == digest, name
    receipt.update(status='PASS', dry_runs=[result for result in results if result['role'] == receipt['role']],
        source_files_unchanged=True, native_timing_verified=False, admitted=False, platform_operations=0)
    (stage.parent / 'verification.json').write_text(json.dumps(receipt, indent=2) + '\n')
summary = {'status': 'PASS', 'packages': receipts, 'dry_runs': len(results),
    'expected_csv_rows_total': sum(result['expected_csv_rows'] for result in results),
    'native_timing_verified': False, 'admitted': False, 'platform_operations': 0}
(root / 'verification.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps({key: value for key, value in summary.items() if key != 'packages'}, indent=2))
