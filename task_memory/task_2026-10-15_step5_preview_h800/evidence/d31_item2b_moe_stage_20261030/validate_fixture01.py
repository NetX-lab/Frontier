"""Validate new stage composition on explicit constructed P/D DP2/DP4 fixtures."""
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path('/data/ycfeng/tmp/d31_moe_stages_20261030')
SOURCE = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7')
TOOL = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/moe_curve_stage.py')
BASE = Path('/data/ycfeng/tmp/step5_item2b_curves_20261029_04/inputs')
PUBLICATION = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-22_step5_position_routing/image_publication')
ENV = {**os.environ, 'PYTHONPATH': str(SOURCE), 'PYTHONDONTWRITEBYTECODE': '1', 'TMPDIR': '/data/ycfeng/tmp',
       'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
       'WANDB_DISABLED': 'true', 'VIDUR_DISABLE_WANDB': '1',
       'STEP5_POSITION_CYCLIC_IMAGE': 'hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee'}

async def invoke(label, argv):
    started = datetime.now(timezone.utc).isoformat()
    with (ROOT / (label + '.log')).open('x') as stream:
        child = await asyncio.create_subprocess_exec('timeout', '120s', *argv, cwd=SOURCE, env=ENV,
            stdout=stream, stderr=asyncio.subprocess.STDOUT)
        code = await child.wait()
    receipt = {'label': label, 'invocation': ['timeout', '120s', *argv], 'cwd': str(SOURCE),
               'started_at_utc': started, 'finished_at_utc': datetime.now(timezone.utc).isoformat(), 'exit_code': code}
    if code:
        print(json.dumps(receipt), flush=True)
        raise ValueError(f'{label} exited {code}; see its retained log')
    return receipt

async def validate(case, dp, role):
    label = case + '_' + role.lower()
    directory = ROOT / 'fixture01' / label
    directory.mkdir(parents=True, exist_ok=False)
    paths = {}
    for split in ('train', 'heldout'):
        payload = json.loads((BASE / f'decode_dp4_{split}.json').read_text())
        payload.update(purpose='CONSTRUCTED_STAGE_CAPABILITY_ONLY', formal_request_acceptance=False,
                       native_measurements=False, price_publication=False)
        for row in payload['inputs']:
            row['moe_input_id'] = label + '_fixture_' + row['moe_input_id']
            row['source_frames'] = row['source_frames'][:dp]
            row['gathered_physical_rows'] = sum(frame['physical_rows'] for frame in row['source_frames'])
        path = directory / f'{split}.json'
        path.write_text(json.dumps(payload, indent=2) + '\n')
        paths[split] = path
    methods = ['cuda_event', 'record_function'] if role == 'PREFILL' else ['record_function']
    output = directory / 'package'
    build = [sys.executable, '-B', str(TOOL), 'build', '--case', case, '--role', role,
        '--train-inputs', str(paths['train']), '--heldout-inputs', str(paths['heldout']),
        '--methods', *methods, '--image-publication', str(PUBLICATION),
        '--dependency-site', '/data/ycfeng/tmp/d31_item2b_env_20261029/offline_site',
        '--run-id', f'd31_stage_fixture_{label}_20261030_01', '--output-dir', str(output)]
    receipts = [await invoke(label + '_build', build)]
    verify = [sys.executable, '-B', str(TOOL), 'verify', '--stage', str(output / 'stage'),
        '--output-dir', str(directory / 'verify01')]
    receipts.append(await invoke(label + '_verify', verify))
    manifest = json.loads((output / 'stage/manifest.json').read_text())
    verification = json.loads((directory / 'verify01/verification.json').read_text())
    expected = {'train': 12 * (dp + 8 * dp) * 2, 'heldout': 4 * (dp + 8 * dp) * 2}
    assert manifest['expected_cells'] == expected
    assert manifest['methods'] == methods
    assert manifest['measurement_role'] == role
    assert manifest['serving_topologies_per_role'] if 'serving_topologies_per_role' in manifest else True
    assert len(manifest['producer_commands']) == 2 * len(methods)
    assert manifest['preemptible'] is False and manifest['gpus'] == 1
    assert verification['status'] == 'PASS' and verification['platform_operations'] == 0
    result = {'case': case, 'role': role, 'status': 'PASS', 'expected_cells': expected,
              'dry_run_commands': len(verification['dry_runs']), 'methods': methods,
              'source_files': verification['source_files'], 'stage': str(output / 'stage'),
              'verification': str(directory / 'verify01/verification.json'), 'commands': receipts,
              'constructed_fixture': True, 'formal_request_acceptance': False, 'native_measurements': False}
    (directory / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'commands'}), flush=True)
    return result

async def main():
    results = await asyncio.gather(*(validate(case, dp, role) for case, dp in (('h200_32', 2), ('h200_64', 4))
                                    for role in ('PREFILL', 'DECODE')))
    result = {'status': 'PASS', 'purpose': 'CONSTRUCTED_STAGE_CAPABILITY_ONLY', 'cases': results,
              'tool_sha256': hashlib.sha256(TOOL.read_bytes()).hexdigest(), 'python': sys.version,
              'platform_operations': 0, 'native_measurements': False, 'canonical_coverage': False,
              'price_publication': False, 'total_dry_run_commands': sum(r['dry_run_commands'] for r in results),
              'total_planned_cells': sum(sum(r['expected_cells'].values()) * len(r['methods']) for r in results)}
    (ROOT / 'fixture01/result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'cases'}, indent=2), flush=True)

if __name__ == '__main__':
    asyncio.run(main())
