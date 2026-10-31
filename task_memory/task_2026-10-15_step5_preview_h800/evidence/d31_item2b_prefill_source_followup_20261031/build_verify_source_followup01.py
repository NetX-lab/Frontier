"""Prepare three unchanged-source PREFILL stages without submitting any job."""
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path('/data/ycfeng/tmp/d31_prefill_source_followup_20261031_01')
REPO = Path('/data/ycfeng/Frontier/.worktrees/step5-preview')
CLEAN = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7')
PYTHON = '/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python'
SCRIPT = REPO / 'tests/integration/step5_pd/moe_curve_stage.py'
SOURCE = '16d83e797ec6f8d6c2041f97455a94a1e8f3212e'
IMAGE = 'hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee'
STAGER_SHA = '9a6b7714c30265acc07ca596962250d354507cb4e859b90e32f8c828a92191e0'
DEPENDENCY = Path('/data/ycfeng/tmp/d31_item2b_env_20261029/offline_site')
PUBLICATION = REPO / 'task_memory/task_2026-10-22_step5_position_routing/image_publication'
ENV_KEYS = ('PYTHONPATH', 'PYTHONDONTWRITEBYTECODE', 'TMPDIR', 'OMP_NUM_THREADS',
            'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'STEP5_POSITION_CYCLIC_IMAGE')
ENVIRONMENT = {**os.environ, 'PYTHONPATH': str(CLEAN), 'PYTHONDONTWRITEBYTECODE': '1',
               'TMPDIR': '/data/ycfeng/tmp', 'OMP_NUM_THREADS': '1',
               'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
               'STEP5_POSITION_CYCLIC_IMAGE': IMAGE}
PACKAGES = [
    ('h200_32', 'prefill_cuda_event', 'cuda_event', 'h200_32_prefill_00000', 6129),
    ('h200_32', 'prefill_kernel_only', 'record_function', 'h200_32_prefill_00001', 2),
    ('h200_64', 'prefill_cuda_event', 'cuda_event', 'h200_64_prefill_00000', 6131),
]


def stamp():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def record(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


async def prepare(case, family, method, input_id, width):
    label = case.replace('_', '') + '_' + family + '_source_followup_20261031_01'
    run_id = 'item2b_' + label
    original_root = Path('/data/ycfeng/tmp/d31_' + case.replace('_', '') + '_supplement_20261030_01')
    original_stage = original_root / 'stages' / family / 'stage'
    output = ROOT / 'stages' / label
    verification_root = ROOT / 'verification' / label
    receipt = dict(label=label, case=case, run_id=run_id, status='IN_PROGRESS',
                   source=SOURCE, stager=str(SCRIPT), stager_sha256=sha(SCRIPT),
                   original_stage=str(original_stage), commands=[], platform_operations=0,
                   admitted=False, native_timing_verified=False,
                   estimated_operator_accuracy_verified=False,
                   submission_authorized=False, submission_started=False,
                   expected_samples=20, max_cv=0.05, started_at_utc=stamp())
    receipt_path = ROOT / (label + '_commands.json')
    record(receipt_path, receipt)
    try:
        original = json.loads((original_stage / 'manifest.json').read_text())
        inputs = {split: original_stage / 'profile_artifacts' / f'moe_inputs_{split}.json'
                  for split in ('train', 'heldout')}
        train = json.loads(inputs['train'].read_text())['inputs']
        heldout = json.loads(inputs['heldout'].read_text())['inputs']
        if (len(train) != 1 or train[0]['moe_input_id'] != input_id
                or train[0]['gathered_physical_rows'] != width
                or original['methods'] != [method] or original['source']['commit'] != SOURCE):
            raise ValueError('Original selected family differs from the three reviewed inputs')
        if set(row['moe_input_id'] for row in train) & set(row['moe_input_id'] for row in heldout):
            raise ValueError('Original training and evaluation-only inputs overlap')
        receipt['inputs'] = {split: dict(path=str(path), sha256=sha(path),
                                       input_ids=[row['moe_input_id'] for row in json.loads(path.read_text())['inputs']],
                                       usage='training' if split == 'train' else 'evaluation_only')
                             for split, path in inputs.items()}
        build = ['timeout', '240s', PYTHON, '-u', '-B', str(SCRIPT), 'build',
                 '--case', case, '--role', 'PREFILL', '--train-inputs', str(inputs['train']),
                 '--heldout-inputs', str(inputs['heldout']), '--methods', method,
                 '--profile-plan', str(CLEAN / 'frontier/profiling/step5/h200_profile_plan.json'),
                 '--image-publication', str(PUBLICATION), '--dependency-site', str(DEPENDENCY),
                 '--run-id', run_id, '--output-dir', str(output)]
        verify = ['timeout', '300s', PYTHON, '-u', '-B', str(SCRIPT), 'verify',
                  '--stage', str(output / 'stage'), '--output-dir', str(verification_root)]
        for phase, argv in [('build', build), ('verify', verify)]:
            command = dict(phase=phase, argv=argv, cwd=str(CLEAN), started_at_utc=stamp(),
                           environment={key: ENVIRONMENT[key] for key in ENV_KEYS},
                           address_space_limit_kib=31457280, log=str(ROOT / (label + '_' + phase + '.log')))
            receipt['commands'].append(command)
            record(receipt_path, receipt)
            with Path(command['log']).open('x') as stream:
                proc = await asyncio.create_subprocess_exec(*argv, cwd=CLEAN, env=ENVIRONMENT,
                    stdout=stream, stderr=asyncio.subprocess.STDOUT)
                command['pid'] = proc.pid
                print(json.dumps(dict(label=label, phase=phase, pid=proc.pid, status='RUNNING')), flush=True)
                command['exit_code'] = await proc.wait()
            command['finished_at_utc'] = stamp()
            record(receipt_path, receipt)
            if command['exit_code'] != 0:
                raise ValueError(f'{phase} exited {command["exit_code"]}; inspect {command["log"]}')
        manifest_path = output / 'stage/manifest.json'
        verification_path = verification_root / 'verification.json'
        manifest = json.loads(manifest_path.read_text())
        verification = json.loads(verification_path.read_text())
        if (manifest['source']['commit'] != SOURCE or verification['status'] != 'PASS'
                or verification['admitted'] or verification['native_timing_verified']
                or len(verification['dry_runs']) != 2
                or manifest['expected_cells'] != original['expected_cells']
                or manifest['input_counts'] != original['input_counts']
                or manifest['native_binding'] != original['native_binding']
                or (manifest['image'], manifest['gpu_tag'], manifest['charged_group'],
                    manifest['gpus'], manifest['preemptible']) != (IMAGE, 'H200', 'step_main', 1, False)):
            raise ValueError('New stage differs from the unchanged original source/method/input contract')
        for split, path in inputs.items():
            staged_path = output / 'stage/profile_artifacts' / f'moe_inputs_{split}.json'
            if staged_path.read_bytes() != path.read_bytes():
                raise ValueError(f'Staged {split} inputs differ from the original frozen file')
        for old, new in zip(original['producer_commands'], manifest['producer_commands']):
            args = [value.replace(manifest['cloud_output'], original['cloud_output']) for value in new['arguments']]
            if args != old['arguments'] or new['split'] != old['split']:
                raise ValueError('Producer arguments changed beyond the fresh cloud output path')
        receipt.update(status='PASS', stage=str(manifest_path.parent), manifest=str(manifest_path),
                       manifest_sha256=sha(manifest_path), verification=str(verification_path),
                       verification_sha256=sha(verification_path), expected_cells=manifest['expected_cells'],
                       input_counts=manifest['input_counts'], payload_files=len(manifest['sha256']),
                       dry_runs=len(verification['dry_runs']), cloud_output=manifest['cloud_output'],
                       command=['bash', str(manifest_path.parent / 'submit_with_env.sh')],
                       cwd=str(manifest_path.parent), gpus=1, cpus=manifest['cpus'], mem_gb=manifest['mem_gb'],
                       preemptible=False, charged_group='step_main', methods=manifest['methods'],
                       input_files_byte_identical=True, producer_arguments_unchanged=True)
    except Exception as exc:
        receipt.update(status='FAIL', error=f'{type(exc).__name__}: {exc}',
                       failed_outputs_preserved=True)
    receipt['finished_at_utc'] = stamp()
    record(receipt_path, receipt)
    print(json.dumps({key: receipt.get(key) for key in ('label', 'status', 'expected_cells', 'dry_runs', 'error')}), flush=True)
    return receipt


async def main():
    prerequisites = dict(started_at_utc=stamp(), cwd=str(CLEAN), platform_operations=0,
        driver_layout='Unchanged task stager in step5-preview; source/cwd/PYTHONPATH from clean16d83e79, as in build_verify_actual.py',
        resolved_lookup_error="FileNotFoundError: [Errno 2] No such file or directory: '/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7/tests/integration/step5_pd/moe_curve_stage.py'",
        failed_stage_outputs=0)
    try:
        if subprocess.check_output(['git', 'status', '--porcelain'], cwd=CLEAN).strip():
            raise ValueError('Clean16d83e79 source worktree has uncommitted modifications')
        if subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CLEAN, text=True).strip() != SOURCE:
            raise ValueError('Source worktree is no longer clean16d83e79')
        if sha(SCRIPT) != STAGER_SHA:
            raise ValueError('The unchanged task stager differs from its inspected source hash')
        for path in [DEPENDENCY, PUBLICATION / 'native_installed_sources.json',
                     PUBLICATION / 'derivation_manifest.json', PUBLICATION / 'installed_source_sha256.txt',
                     Path(PYTHON), CLEAN / 'frontier/profiling/step5/h200_profile_plan.json']:
            if not path.exists():
                raise FileNotFoundError(str(path))
        prerequisites.update(status='PASS', source=SOURCE, stager_sha256=STAGER_SHA,
            python=subprocess.check_output([PYTHON, '--version'], text=True).strip(),
            environment={key: ENVIRONMENT[key] for key in ENV_KEYS})
        record(ROOT / 'prerequisites01.json', prerequisites)
        results = await asyncio.gather(*(prepare(*package) for package in PACKAGES))
        if sha(SCRIPT) != STAGER_SHA or subprocess.check_output(['git', 'status', '--porcelain'], cwd=CLEAN).strip():
            raise ValueError('Source or stager changed during preparation')
        status = 'STAGES_VERIFIED' if all(item['status'] == 'PASS' for item in results) else 'FAILED'
        ready = dict(status=status, purpose='CPU_SOURCE_FOLLOWUP_STAGE_PREPARATION_ONLY',
                     source=SOURCE, packages=results, platform_operations=0, submission_started=False,
                     submission_authorized=False, native_timing_verified=False, admitted=False,
                     estimated_operator_accuracy_verified=False, finished_at_utc=stamp())
        record(ROOT / 'ready_packages01.json', ready)
        print(json.dumps(dict(status=status, packages=len(results), platform_operations=0)), flush=True)
        return 0 if status == 'STAGES_VERIFIED' else 1
    except Exception as exc:
        prerequisites.update(status='FAIL', error=f'{type(exc).__name__}: {exc}', finished_at_utc=stamp())
        record(ROOT / 'prerequisites01.json', prerequisites)
        print(json.dumps(prerequisites), flush=True)
        return 1


if __name__ == '__main__':
    sys.exit(asyncio.run(main()))
