"""Select and stage H20064 supplements after the original coverage collector completes."""
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path('/data/ycfeng/tmp/d31_h20064_supplement_20261030_01')
INVENTORY = Path('/data/ycfeng/tmp/d31_inventory_20261030')
COVERAGE = INVENTORY / 'h200_64_coverage01'
REPO = Path('/data/ycfeng/Frontier/.worktrees/step5-preview')
CLEAN = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7')
PYTHON = '/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python'
IMAGE = 'hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee'
LABELS = [('prefill_cuda_event', 'PREFILL', 'CUDA_EVENT', 'cuda_event'),
          ('prefill_kernel_only', 'PREFILL', 'KERNEL_ONLY', 'record_function'),
          ('decode_kernel_only', 'DECODE', 'KERNEL_ONLY', 'record_function')]
ENVIRONMENT = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1', 'TMPDIR': '/data/ycfeng/tmp',
    'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
    'STEP5_POSITION_CYCLIC_IMAGE': IMAGE}


def stamp():
    return datetime.now(timezone.utc).isoformat()


async def invoke(label, phase, argv, cwd, receipt):
    environment = {**ENVIRONMENT, 'PYTHONPATH': str(cwd)}
    command = {'phase': phase, 'argv': argv, 'cwd': str(cwd), 'started_at_utc': stamp(),
        'environment': {key: environment[key] for key in ('PYTHONPATH', 'PYTHONDONTWRITEBYTECODE',
            'TMPDIR', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'STEP5_POSITION_CYCLIC_IMAGE')},
        'log': str(ROOT / f'{label}_{phase}.log')}
    receipt['commands'].append(command)
    target = ROOT / f'{label}_commands.json'
    target.write_text(json.dumps(receipt, indent=2) + '\n')
    with Path(command['log']).open('x') as stream:
        child = await asyncio.create_subprocess_exec(*argv, cwd=cwd, env=environment,
            stdout=stream, stderr=asyncio.subprocess.STDOUT)
        command['pid'] = child.pid
        print(json.dumps({'label': label, 'phase': phase, 'pid': child.pid, 'state': 'RUNNING'}), flush=True)
        command['exit_code'] = await child.wait()
    command['finished_at_utc'] = stamp()
    target.write_text(json.dumps(receipt, indent=2) + '\n')
    if command['exit_code']:
        raise ValueError(f'{label} {phase} exited {command["exit_code"]}; inspect {command["log"]}')


async def supplement(label, role, family, method, coverage):
    missing = sum(part['missing'] for part in coverage['partitions']
                  if part['role'] == role and part['method'] == family)
    receipt = {'label': label, 'case': 'h200_64', 'role': role, 'method': family,
        'missing_queries': missing, 'source': '16d83e797ec6f8d6c2041f97455a94a1e8f3212e',
        'commands': [], 'platform_operations': 0, 'native_timing_verified': False,
        'estimated_operator_accuracy_verified': False, 'canonical_position_schedule_coverage': False,
        'admitted': False}
    try:
        if not missing:
            receipt.update(status='SKIPPED', reason='No missing queries in the completed original coverage')
        else:
            selection = ['timeout', '900s', PYTHON, '-u', '-B',
                str(REPO / 'tests/integration/step5_pd/moe_curve_selection.py'),
                '--coverage-dir', str(COVERAGE), '--role', role, '--method', family,
                '--output-dir', str(ROOT / label)]
            await invoke(label, 'selection', selection, REPO, receipt)
            selected = json.loads((ROOT / label / 'selection_summary.json').read_text())
            if selected['planning_status'] != 'PASS' or selected['new_observations_admitted']:
                raise ValueError('Selection did not preserve unadmitted planning status')
            receipt['selection'] = {key: selected[key] for key in ('status', 'planning_status',
                'active_heldout_candidates_ready', 'training_inputs', 'heldout_inputs', 'expected_cells')}
            run_id = f'item2b_h20064_{label}_20261030_01'
            build = ['timeout', '240s', PYTHON, '-u', '-B',
                str(REPO / 'tests/integration/step5_pd/moe_curve_stage.py'), 'build',
                '--case', 'h200_64', '--role', role,
                '--train-inputs', str(ROOT / label / 'train_inputs.json'),
                '--heldout-inputs', str(ROOT / label / 'heldout_inputs.json'),
                '--methods', method,
                '--profile-plan', str(CLEAN / 'frontier/profiling/step5/h200_profile_plan.json'),
                '--image-publication', str(REPO / 'task_memory/task_2026-10-22_step5_position_routing/image_publication'),
                '--dependency-site', '/data/ycfeng/tmp/d31_item2b_env_20261029/offline_site',
                '--run-id', run_id, '--output-dir', str(ROOT / 'stages' / label)]
            await invoke(label, 'build', build, CLEAN, receipt)
            verify = ['timeout', '300s', PYTHON, '-u', '-B',
                str(REPO / 'tests/integration/step5_pd/moe_curve_stage.py'), 'verify',
                '--stage', str(ROOT / 'stages' / label / 'stage'),
                '--output-dir', str(ROOT / 'stages' / (label + '_verify01'))]
            await invoke(label, 'verify', verify, CLEAN, receipt)
            manifest_path = ROOT / 'stages' / label / 'stage/manifest.json'
            manifest = json.loads(manifest_path.read_text())
            verification_path = ROOT / 'stages' / (label + '_verify01') / 'verification.json'
            verified = json.loads(verification_path.read_text())
            if (verified['status'] != 'PASS' or verified['native_timing_verified'] or verified['admitted']
                    or manifest['expected_cells'] != selected['expected_cells']
                    or manifest['source']['commit'] != receipt['source']
                    or (manifest['gpu_tag'], manifest['charged_group'], manifest['gpus'], manifest['preemptible'])
                        != ('H200', 'step_main', 1, False)):
                raise ValueError('Stage verification does not match the selected native supplement')
            receipt.update(status='PASS', run_id=run_id, stage=str(manifest_path.parent),
                verification=str(verification_path), payload_files=len(manifest['sha256']),
                manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                expected_cells=manifest['expected_cells'], dry_runs=len(verified['dry_runs']),
                cloud_output=manifest['cloud_output'], gpus=1, preemptible=False,
                ops=str(ROOT / 'stages' / label / 'ops'))
    except Exception as exc:
        receipt.update(status='FAIL', error=f'{type(exc).__name__}: {exc}')
    (ROOT / f'{label}_commands.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({key: value for key, value in receipt.items() if key != 'commands'}), flush=True)
    return receipt


async def main():
    collector = Path('/proc/2759170/cmdline')
    terminal_receipt = INVENTORY / 'h200_64_coverage01_receipt.json'
    state = {'case': 'h200_64', 'started_at_utc': stamp(),
        'purpose': 'ORIGINAL_COVERAGE_THEN_ACTUAL_SUPPLEMENT_SELECTION_AND_STAGE',
        'collector_original_pid': 2759170, 'source_original_pid': 2247895,
        'source_restarted': False, 'coverage_repeated': False, 'platform_operations': 0,
        'source': '16d83e797ec6f8d6c2041f97455a94a1e8f3212e', 'state': 'WAITING_ORIGINAL_COVERAGE'}
    (ROOT / 'continuation_state.json').write_text(json.dumps(state, indent=2) + '\n')
    print(json.dumps(state), flush=True)
    while not terminal_receipt.exists():
        if not collector.exists() or b'collect_coverage01.py' not in collector.read_bytes():
            raise ValueError('Original collector ended without its receipt; inspect it without rerunning coverage')
        await asyncio.sleep(10)
    collected = json.loads(terminal_receipt.read_text())
    coverage = json.loads((COVERAGE / 'coverage_summary.json').read_text())
    inventory = json.loads((INVENTORY / 'h200_64_source02/inventory_summary.json').read_text())
    if (collected['collection_status'] != 'PASS' or collected['coverage_exit_code'] != 0
            or coverage['analysis_state'] != 'COMPLETE' or coverage['case'] != 'h200_64'
            or inventory['status'] != 'PASS' or inventory['request_metrics']['formal_requests'] != 128
            or inventory['request_metrics']['total_tokens'] != 917504
            or inventory['request_metrics']['output_tokens'] != 131072
            or subprocess.check_output(['git', 'status', '--porcelain'], cwd=CLEAN).strip()
            or subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CLEAN, text=True).strip() != state['source']):
        raise ValueError('Original completed coverage or clean simulator identity failed acceptance')
    state.update(state='SELECTING_AND_STAGING_ACTUAL_GAPS', coverage_receipt=str(terminal_receipt),
        queries=coverage['queries'], supported_queries=coverage['supported_queries'],
        missing_unique_queries=coverage['missing_unique_queries'], coverage_completed_at_utc=collected['finished_at_utc'])
    (ROOT / 'continuation_state.json').write_text(json.dumps(state, indent=2) + '\n')
    print(json.dumps(state), flush=True)
    results = await asyncio.gather(*(supplement(*label, coverage) for label in LABELS))
    (ROOT / 'stage_commands.json').write_text(json.dumps(results, indent=2) + '\n')
    state.update(state='STAGES_VERIFIED' if all(r['status'] in ('PASS','SKIPPED') for r in results) else 'FAILED',
        finished_at_utc=stamp(), verified_stages=sum(r['status']=='PASS' for r in results),
        native_timing_verified=False, admitted=False)
    (ROOT / 'continuation_state.json').write_text(json.dumps(state, indent=2) + '\n')
    print(json.dumps(state), flush=True)
    return 0 if state['state'] == 'STAGES_VERIFIED' else 1


if __name__ == '__main__':
    try:
        sys.exit(asyncio.run(main()))
    except Exception as exc:
        result = {'state':'FAILED','error':f'{type(exc).__name__}: {exc}', 'recorded_at_utc':stamp(),
                  'coverage_repeated':False, 'platform_operations':0}
        (ROOT/'continuation_failure01.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result),flush=True)
        sys.exit(1)
