"""Reconcile completed stage receipts after the generation-only comparison error."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path('/data/ycfeng/tmp/d31_prefill_source_followup_20261031_01')
CLEAN = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7')
SOURCE = '16d83e797ec6f8d6c2041f97455a94a1e8f3212e'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


initial = json.loads((ROOT / 'ready_packages01.json').read_text())
packages = []
for receipt in initial['packages']:
    label = receipt['label']
    stage = ROOT / 'stages' / label / 'stage'
    manifest_path = stage / 'manifest.json'
    verification_path = ROOT / 'verification' / label / 'verification.json'
    manifest = json.loads(manifest_path.read_text())
    verification = json.loads(verification_path.read_text())
    original = json.loads((Path(receipt['original_stage']) / 'manifest.json').read_text())
    expected_binding = dict(original['native_binding'], profile_generation=receipt['run_id'])
    assert manifest['native_binding'] == expected_binding
    assert manifest['source'] == original['source']
    assert manifest['source']['commit'] == SOURCE
    assert verification['status'] == 'PASS'
    assert not verification['admitted'] and not verification['native_timing_verified']
    assert len(verification['dry_runs']) == 2
    assert all(row['status'] == 'PASS' for row in verification['dry_runs'])
    assert manifest['methods'] == original['methods']
    assert manifest['input_counts'] == original['input_counts']
    assert manifest['expected_cells'] == original['expected_cells']
    assert len(manifest['producer_commands']) == len(original['producer_commands']) == 2
    for old, new in zip(original['producer_commands'], manifest['producer_commands']):
        args = [v.replace(manifest['cloud_output'], original['cloud_output']) for v in new['arguments']]
        assert args == old['arguments'] and new['split'] == old['split']
    for split, input_receipt in receipt['inputs'].items():
        staged = stage / 'profile_artifacts' / f'moe_inputs_{split}.json'
        assert staged.read_bytes() == Path(input_receipt['path']).read_bytes()
        assert sha(staged) == input_receipt['sha256']
    assert (manifest['gpu_tag'], manifest['charged_group'], manifest['gpus'],
            manifest['cpus'], manifest['mem_gb'], manifest['preemptible']) == ('H200', 'step_main', 1, 8, 32, False)
    assert all(command['exit_code'] == 0 for command in receipt['commands'])
    result = dict(receipt)
    result.pop('error')
    result.pop('failed_outputs_preserved')
    result.update(status='PASS', preparation_status='STAGES_VERIFIED',
        stage=str(stage), stage_manifest=str(manifest_path),
        manifest_sha256=sha(manifest_path), verification=str(verification_path),
        verification_sha256=sha(verification_path), source=manifest['source'],
        methods=manifest['methods'], expected_cells=manifest['expected_cells'],
        input_counts=manifest['input_counts'], payload_files=len(manifest['sha256']),
        dry_runs=len(verification['dry_runs']), source_pin_count=manifest['native_binding']['serving_pin_count'],
        cloud_output=manifest['cloud_output'], gpus=1, cpus=8, mem_gb=32, preemptible=False,
        charged_group='step_main', image=manifest['image'],
        command=['bash', str(stage / 'submit_with_env.sh')], cwd=str(stage),
        ops=str(stage.parent / 'ops'), command_executed=False,
        submission_authorized=False, submission_started=False,
        local_submission_receipt_absent=not (stage.parent / 'ops/submission.json').exists(),
        input_files_byte_identical=True, producer_arguments_unchanged=True,
        native_binding_differs_only_in_fresh_generation=True,
        canonical_position_schedule_coverage=False,
        initial_auxiliary_failure_receipt=str(ROOT / (label + '_commands.json')))
    packages.append(result)
assert subprocess.check_output(['git', 'status', '--porcelain'], cwd=CLEAN).strip() == b''
assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CLEAN, text=True).strip() == SOURCE
ready = dict(status='STAGES_VERIFIED', purpose='CPU_SOURCE_FOLLOWUP_STAGE_PREPARATION_ONLY',
    recorded_at_utc=datetime.now(timezone.utc).isoformat(), source=SOURCE, packages=packages,
    platform_operations=0, submission_started=False, submission_authorized=False,
    admitted=False, native_timing_verified=False, estimated_operator_accuracy_verified=False,
    canonical_position_schedule_coverage=False,
    initial_auxiliary_failure=str(ROOT / 'ready_packages01.json'),
    reconciliation='New profile_generation is required; all other native binding fields are unchanged.',
    stage_build_repeated=False, stage_verification_repeated=False, original_stage_verification_repeated=False)
with (ROOT / 'ready_packages02.json').open('x') as stream:
    stream.write(json.dumps(ready, indent=2) + '\n')
print(json.dumps(dict(status=ready['status'], packages=len(packages),
    dry_runs=sum(p['dry_runs'] for p in packages),
    train_cells=sum(p['expected_cells']['train'] for p in packages),
    heldout_cells=sum(p['expected_cells']['heldout'] for p in packages),
    ready_list=str(ROOT / 'ready_packages02.json'), platform_operations=0,
    submission_authorized=False, native_timing_verified=False, admitted=False), indent=2))
