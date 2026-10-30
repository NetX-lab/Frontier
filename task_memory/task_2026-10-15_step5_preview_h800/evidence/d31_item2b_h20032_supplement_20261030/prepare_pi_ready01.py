"""Prepare the exact five verified GPU packages without submitting them."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path('/data/ycfeng/tmp/d31_h20032_supplement_20261030_01')
L2 = Path('/data/ycfeng/tmp/d31_l2_linear_20261030_01')
packages = []
for role in ('prefill', 'decode'):
    stage = L2 / role / 'stage'
    manifest = json.loads((stage / 'manifest.json').read_text())
    verification = L2 / role / 'verification.json'
    checked = json.loads(verification.read_text())
    assert checked['status'] == 'PASS'
    assert checked['manifest_sha256'] == hashlib.sha256((stage / 'manifest.json').read_bytes()).hexdigest()
    packages.append(dict(label='l2_linear_' + role, stage=str(stage),
        run_id=manifest['measurement_plan']['generation'], verification=str(verification),
        manifest_sha256=checked['manifest_sha256'], source=manifest['source'],
        cloud_output=manifest['cloud_output'], ops=str(L2 / role / 'ops'),
        methods=[command['method'] for command in manifest['producer_commands']],
        expected_rows_per_method=manifest['expected_rows_per_method']))
for label in ('prefill_cuda_event', 'prefill_kernel_only', 'decode_kernel_only'):
    stage = ROOT / 'stages' / label / 'stage'
    manifest = json.loads((stage / 'manifest.json').read_text())
    verification = ROOT / 'stages' / (label + '_verify01') / 'verification.json'
    checked = json.loads(verification.read_text())
    assert checked['status'] == 'PASS'
    selected = json.loads((ROOT / label / 'selection_summary.json').read_text())
    assert selected['planning_status'] == 'PASS' and not selected['new_observations_admitted']
    packages.append(dict(label='h20032_moe_' + label, stage=str(stage),
        run_id=manifest['measurement_plan']['generation'], verification=str(verification),
        manifest_sha256=hashlib.sha256((stage / 'manifest.json').read_bytes()).hexdigest(),
        source=manifest['source'], cloud_output=manifest['cloud_output'],
        ops=str(ROOT / 'stages' / label / 'ops'), methods=manifest['methods'],
        expected_cells=manifest['expected_cells'], selection_status=selected['status'],
        active_heldout_candidates_ready=selected['active_heldout_candidates_ready'],
        estimated_operator_accuracy_verified=False))
for package in packages:
    manifest = json.loads((Path(package['stage']) / 'manifest.json').read_text())
    assert (manifest['gpu_tag'], manifest['charged_group'], manifest['gpus'], manifest['preemptible']) == ('H200', 'step_main', 1, False)
    assert manifest['native_binding']['serving_pin_count'] == 53
    assert manifest['cloud_output'].startswith('/mnt/codesign-exp/ycfeng/')
    assert not (Path(package['ops']) / 'submission.json').exists()
    package.update(gpus=1, preemptible=False, charged_group='step_main',
        source_pin_count=53, native_timing_verified=False, admitted=False,
        stage_manifest= str(Path(package['stage']) / 'manifest.json'))
assert len({package['run_id'] for package in packages}) == len(packages)
assert len({package['cloud_output'] for package in packages}) == len(packages)
ready = dict(recorded_at_utc=datetime.now(timezone.utc).isoformat(),
    purpose='VERIFIED_D31_PACKAGES_NOT_SUBMITTED', packages=packages,
    total_gpus=5, maximum_authorized_gpus=64, preemptible=False, platform_operations=0,
    status='BLOCKED', blocker='Current Pi openai OAuth refresh returns HTTP400 invalid_grant',
    pi_session='/data/ycfeng/tmp/d31_l2_linear_20261030_01/pi_sessions/2026-10-30T10-33-09-566Z_01a18c5e-dcbe-7424-aa7c-28e6ca3d74ab.jsonl')
(ROOT / 'pi_ready_packages01.json').write_text(json.dumps(ready, indent=2) + '\n')
prompt = '''Resume Frontier D31 with the existing Pi session. You own exact local GPU submission, monitoring and terminal artifact collection only. The earlier two print invocations had ZERO tool calls and ZERO actual submissions; no job was started. Parent has now verified three necessary H20032 source-derived MoE supplements in addition to the two already verified L2 linear packages. This instruction updates the concrete package list within the user's existing D31 operator-supplement authorization. Use the FIVE exact packages in /data/ycfeng/tmp/d31_h20032_supplement_20261030_01/pi_ready_packages01.json. Do not create a replacement or sixth package.

Read the current stepmind-gpu-worker skill and /data/ycfeng/stepfun-env-handbook/stepmind-python-rjob.md before GPU operations. Use local personal i-fengyicheng Python RJobBackend/RJobClient and STEPMIND_BACKEND=rjob. User authorizes at most64 H200 GPUs simultaneously, all non-preemptible on step_main; these five packages request one H200 each, total5. Inspect current personal duplicate/quota state once and honor this cap. Only exact task-owned names may be operated on; other sessions are out of scope. Submit from the current local machine with each unchanged stage's host-directory NFS source and its required personal cloud mount. Cloud reads/writes are confined to /mnt/codesign-exp/ycfeng (SSH shai-ycfeng maps it to /mnt/ws-jfs/ycfeng). Never print credentials, environment dumps or secret-bearing API objects.

The current openai OAuth login must already be restored. Use NODE_USE_ENV_PROXY=1 for this Pi process; it is the verified fix for native Node fetch on the configured route. Do not change shared provider settings, credentials, model or network routing. If the same invalid_grant remains, stop before any tools/submission and report the missing login; do not loop refresh or choose another account/provider.

For each package, read its manifest and verification.json. Confirm clean16d83e797ec6f8d6c2041f97455a94a1e8f3212e source, pinned f037d958 position-cyclic image,53 serving source pins, native constructor/offline dependencies, exact methods, planned counts, H200/step_main/1GPU/non-preemptible resources, source mount and unique run_id/output. The P CUDA_EVENT and D KERNEL_ONLY selections explicitly lack non-exact active held-out candidates; this remains unverified. It does not authorize inventing inputs or claiming numerical/routing acceptance. All selected training inputs derive from completed H20032 source02; held-out source-order variants are documented. No constructed_entry fixture is an input. All five stages and their actual dry runs are already verified; no new harness/framework, source, profile table, predictor option or task documentation is authorized here.

Use one bounded exact-run duplicate check and reuse the established operation scripts where applicable. Before each actual submission inspect its ops/submission.json; continue an existing matching job instead of submitting it again. Otherwise execute that exact stage's unchanged submit_with_env.sh ONCE. Source its existing credential environment without printing it. Record immediate Job Create name, launcher/supervisor PID and submission receipt. Keep every local Python launcher alive through queueing and workload; do not wrap launchers in a short timeout or close them to stop workers. Independent packages may run concurrently within the authorized cap. Instantaneous zero free quota, query failure or queueing is not cause for a replacement.

Monitor each exact job with scoped personal Python API reads, timeout60s for inspections, creator/source mount/imageID/resource/runtime/nvidia-smi and native preflight evidence. Preserve platform NCCL_* values. Auxiliary checks are non-blocking; do not kill a healthy package or its companion because a harness fails. Preserve native execution/I/O exceptions. A truly required authorized stop uses only /data/ycfeng/steptron/playground/users/ycfeng/tools/rjob_stop.sh for that exact task job. For Failed, unexpected Stopped or unexplained worker-init SIGTERM, follow the skill's exact-job RCA and retain the first traceback and initiating evidence; no automatic resubmission.

Collect each completed CSV, metadata and worker log to that package's ops/artifacts, verify local/cloud hashes and retain original cloud outputs. Large complete traces remain on the personal cloud. Save sanitized submission.json, status_latest.json, status_history.jsonl, result.json and summary.md in each listed ops directory. Record terminal platform/container/launcher state, source/image/runtime, actual planned-versus-observed counts and missing evidence. Write combined results to /data/ycfeng/tmp/d31_h20032_supplement_20261030_01/pi_gpu_results01.json. Parent owns numerical sample/count/CV<=5% admission, held-out accuracy, new table generations, actual position-schedule coverage, routing and clean G/E. Preserve all raw native facts, including explicit empty/zero semantics; a successful process is not calibration PASS.

Do not restart original H20064 source02 or the sole collector, repeat old profiling/fidelity/fixtures, edit frozen stages or operate on old terminal jobs. Proceed through terminal collection within this scope. Begin user-facing updates with boss YC.
'''
(ROOT / 'pi_submit_ready01.md').write_text(prompt)
print(json.dumps({'packages':len(packages), 'gpus':5, 'verified_only':True,
    'platform_operations':0, 'ready_list':str(ROOT / 'pi_ready_packages01.json')}))
