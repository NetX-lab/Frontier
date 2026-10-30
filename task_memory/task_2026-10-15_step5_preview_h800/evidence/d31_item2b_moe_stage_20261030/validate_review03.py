"""Verify the stage immutability corrections on a fresh, explicit fixture."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path('/data/ycfeng/tmp/d31_moe_stages_20261030')
SOURCE = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7')
TOOL = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/moe_curve_stage.py')
FIXTURE = ROOT / 'fixture01/h200_64_decode'
PUBLICATION = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-22_step5_position_routing/image_publication')
OUTPUT = ROOT / 'review03'
OUTPUT.mkdir(exist_ok=False)
ENV = {**os.environ, 'PYTHONPATH': str(SOURCE), 'PYTHONDONTWRITEBYTECODE': '1',
       'TMPDIR': '/data/ycfeng/tmp', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
       'MKL_NUM_THREADS': '1', 'WANDB_DISABLED': 'true', 'VIDUR_DISABLE_WANDB': '1',
       'STEP5_POSITION_CYCLIC_IMAGE': 'hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee'}
receipts = []

def invoke(label, argv, expected=0):
    start = datetime.now(timezone.utc).isoformat()
    with (OUTPUT / f'{label}.log').open('x') as log:
        result = subprocess.run(['timeout', '120s', sys.executable, '-B', str(TOOL), *argv],
            cwd=SOURCE, env=ENV, stdout=log, stderr=subprocess.STDOUT, timeout=125)
    receipt = dict(label=label, invocation=['timeout', '120s', sys.executable, '-B', str(TOOL), *argv],
        cwd=str(SOURCE), started_at_utc=start, finished_at_utc=datetime.now(timezone.utc).isoformat(),
        exit_code=result.returncode, expected_exit=expected)
    receipts.append(receipt)
    assert result.returncode == expected, receipt
    return (OUTPUT / f'{label}.log').read_text()

invoke('build', ['build', '--case', 'h200_64', '--role', 'DECODE',
    '--train-inputs', str(FIXTURE / 'train.json'), '--heldout-inputs', str(FIXTURE / 'heldout.json'),
    '--methods', 'record_function', '--image-publication', str(PUBLICATION),
    '--dependency-site', '/data/ycfeng/tmp/d31_item2b_env_20261029/offline_site',
    '--run-id', 'd31_stage_fixture_h200_64_decode_20261030_03', '--output-dir', str(OUTPUT / 'package')])
stage = OUTPUT / 'package/stage'
manifest = json.loads((stage / 'manifest.json').read_text())
preflights = [shlex.split(line) for line in manifest['worker_command'].splitlines()
    if line.startswith('python3 ')]
assert len(preflights) == 1 and preflights[0][:3] == ['python3', '-B', '-c']
assert manifest['source'] == dict(repository=str(SOURCE), commit='16d83e797ec6f8d6c2041f97455a94a1e8f3212e')
frozen = {str(path.relative_to(stage)): hashlib.sha256(path.read_bytes()).hexdigest()
    for path in stage.rglob('*') if path.is_file()}
for label, output in [('reject_equal', stage), ('reject_child', stage / 'verify')]:
    log = invoke(label, ['verify', '--stage', str(stage), '--output-dir', str(output)], expected=1)
    assert 'Verification output must be outside the frozen stage' in log
assert not (stage / 'verify').exists()
invoke('verify', ['verify', '--stage', str(stage), '--output-dir', str(OUTPUT / 'verification')])
current = {str(path.relative_to(stage)): hashlib.sha256(path.read_bytes()).hexdigest()
    for path in stage.rglob('*') if path.is_file()}
assert current == frozen
verification = json.loads((OUTPUT / 'verification/verification.json').read_text())
assert verification['status'] == 'PASS' and len(verification['dry_runs']) == 2
assert sum(row['cells'] for row in verification['dry_runs']) == 1152
assert not list(stage.rglob('*.pyc'))
result = dict(status='PASS', purpose='CONSTRUCTED_STAGE_IMMUTABILITY_CAPABILITY_ONLY',
    constructed_fixture=True, formal_request_acceptance=False, native_measurements=False,
    canonical_coverage=False, price_publication=False, platform_operations=0,
    tool_sha256=hashlib.sha256(TOOL.read_bytes()).hexdigest(), python=sys.version,
    stage=str(stage), stage_manifest_sha256=frozen['manifest.json'], source_files=len(manifest['sha256']),
    stage_files_unchanged=len(frozen), rejected_outputs=2, dry_runs=2, planned_cells=1152,
    preflight_argv=preflights[0], commands=receipts)
(OUTPUT / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({key: value for key, value in result.items() if key not in ('commands', 'preflight_argv')}, indent=2))
