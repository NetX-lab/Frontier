"""Freeze the same-pass masked-source attribution diagnostic with existing package owners."""
from pathlib import Path
import hashlib, json, os, shlex, subprocess, sys
from frontier.profiling.common.step5_job import describe_job, stage_package
from frontier.profiling.step5.job import describe_p0_profiles, REPO_ROOT, WORKLOAD

root = Path('/data/ycfeng/tmp/d31_source_event_attribution_20261101_01')
original = Path('/data/ycfeng/tmp/d31_h20064_supplement_20261030_01/stages/prefill_cuda_event/stage/manifest.json')
routing_input = original.parent / 'profile_artifacts/moe_inputs_train.json'
old = json.loads(original.read_text())
plan = old['measurement_plan'].copy()
run_id = 'item2b_source_event_attribution_20261101_04'
plan['generation'] = run_id
plan['timeout_seconds'] = 3600
plan['coverage_limits'] = ['One masked-source same-pass attribution diagnostic; no predictor input or E2E admission.']
plan_path = root / 'profile_plan04.json'
plan_path.write_text(json.dumps(plan, indent=2) + '\n')
stage = root / 'stage04'
full = describe_p0_profiles(stage, run_id, role='PREFILL', profile_plan=plan_path)
worker = full['worker_command'].splitlines()
worker = worker[:next(i for i, line in enumerate(worker) if line.startswith('bash tests/integration/step5_profiling/run_on_worker.sh '))]
argv = ['profile_artifacts/source_event_attribution01.py', '--producer-command', 'profile_artifacts/producer_command_train.json',
        '--routing-input', 'profile_artifacts/moe_inputs_train.json', '--output-dir', str(Path(full['cloud_output']) / 'diagnostic')]
worker.append(shlex.join(['bash', 'tests/integration/step5_profiling/run_on_worker.sh', *argv]) + ' 2>&1 | tee '
              + shlex.quote(str(Path(full['cloud_output']) / 'worker.log')))
resources = describe_job(stage, run_id, worker_command='\n'.join(worker), gpus=1, gpu_tag='H200', charged_group='step_main',
                         preemptible=False, timeout_seconds=plan['timeout_seconds'], image=old['image'])
manifest = {**full, **resources, 'purpose': 'D31_SOURCE_EVENT_ATTRIBUTION_DIAGNOSTIC',
            'producer_commands': [{'family': 'source_timing_diagnostic', 'arguments': argv}],
            'admitted': False, 'price_publication': False, 'routing_switch': False}
for key in ('attention_arguments', 'expected_attention_event_rows', 'expected_attention_gpu_active_rows',
            'expected_attention_candidates', 'linear_plan', 'verification_scripts'):
    manifest.pop(key, None)
files = [(Path(plan[key]), 'profile_artifacts/' + name) for key, name in [
    ('image_source_hashes', 'installed_source_pins.txt'), ('native_source_receipt', 'native_installed_sources.json'),
    ('native_derivation_manifest', 'derivation_manifest.json')]]
files += [(plan_path, 'profile_artifacts/profile_plan.json'), (routing_input, 'profile_artifacts/moe_inputs_train.json')]
files += [(root / name, 'profile_artifacts/' + name) for name in (
    'source_event_attribution01.py', 'attribute_trace01.py', 'producer_command_train.json')]
result = stage_package(stage, manifest, repo_root=REPO_ROOT, dependency_site='/data/ycfeng/tmp/d31_item2b_env_20261029/offline_site',
                       additional_paths=(WORKLOAD, 'tests/comparison/dp_placement_pp/vllm_replay.py',
                                         'tests/comparison/stage_admission_pp/vllm_burst_driver.py'), additional_files=files)
assert result['source']['commit'] == '16d83e797ec6f8d6c2041f97455a94a1e8f3212e'
for p, h in result['sha256'].items():
    assert hashlib.sha256((stage / p).read_bytes()).hexdigest() == h
for p in ('submit.sh', 'submit_with_env.sh'):
    subprocess.run(['bash', '-n', str(stage / p)], check=True)
subprocess.run(['bash', '-n'], input=result['worker_command'], text=True, check=True)
for name in ('source_event_attribution01.py', 'attribute_trace01.py'):
    compile((stage / 'profile_artifacts' / name).read_text(), name, 'exec')
env = {**os.environ, 'PYTHONPATH': str(stage), 'PYTHONDONTWRITEBYTECODE': '1', 'TMPDIR': '/data/ycfeng/tmp',
       'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'}
command = [sys.executable, '-B', *argv, '--dry-run']
r = subprocess.run(command, cwd=stage, env=env, text=True, capture_output=True, timeout=60)
(root / 'dry_run04.log').write_text(r.stdout + r.stderr)
assert r.returncode == 0, r.stderr[-2000:]
parsed = json.loads(r.stdout.splitlines()[-1])
assert parsed['status'] == 'PLANNED' and parsed['wrapper_kwargs']['use_fp8'] is True and not parsed['price_publication']
manifest_sha = hashlib.sha256((stage / 'manifest.json').read_bytes()).hexdigest()
verification = dict(status='PASS', source=result['source'], stage=str(stage), source_files=len(result['sha256']),
                    manifest_sha256=manifest_sha, command=command, dry_run=parsed, python=sys.version,
                    native_timing_verified=False, platform_operations=0, admitted=False)
(root / 'verification04.json').write_text(json.dumps(verification, indent=2) + '\n')
package = dict(run_id=run_id, stage=str(stage), ops=str(root / 'ops04'), command=['bash', str(stage / 'submit_with_env.sh')],
               manifest_sha256=manifest_sha, cloud_output=result['cloud_output'], gpus=1, preemptible=False,
               charged_group='step_main', diagnostic_only=True, label='source_event_attribution_diagnostic')
(root / 'ready_packages04.json').write_text(json.dumps(dict(packages=[package], total_gpus=1, preemptible=False), indent=2) + '\n')
print(json.dumps({k: v for k, v in verification.items() if k != 'dry_run'}, indent=2))
