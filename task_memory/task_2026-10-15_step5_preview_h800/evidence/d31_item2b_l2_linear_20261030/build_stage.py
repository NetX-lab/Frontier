"""Compose the required L2 linear measurements from existing profile owners."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex

from frontier.profiling.common.step5_job import describe_job, stage_package
from frontier.profiling.step5.job import describe_p0_profiles, REPO_ROOT, WORKLOAD
from tests.integration.step5_pd.build_stage import committed_source

root = Path('/data/ycfeng/tmp/d31_l2_linear_20261030_01')
inventory_path = Path('/data/ycfeng/tmp/d31_inventory_20261030/h200_32_source02/inventory_summary.json')
publication = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-22_step5_position_routing/image_publication')
base = json.loads((REPO_ROOT / 'frontier/profiling/step5/h200_profile_plan.json').read_text())
inventory = json.loads(inventory_path.read_text())
assert inventory['status'] == 'PASS' and inventory['actual_pricing_policy'] == 'balanced'
metrics = inventory['request_metrics']
assert (metrics['formal_requests'], metrics['total_tokens'], metrics['output_tokens']) == (128, 917504, 131072)
source = committed_source()
assert source['commit'] == inventory['simulator_source']
image_receipt = json.loads((publication / 'native_installed_sources.json').read_text())
derivation = json.loads((publication / 'derivation_manifest.json').read_text())
image = os.environ['STEP5_POSITION_CYCLIC_IMAGE']
assert image == image_receipt['image']
model_path = REPO_ROOT / 'data/config/models/stepfun-ai__Step-5-Preview.json'
receipts = []
for role in ('PREFILL', 'DECODE'):
    output = root / role.lower()
    output.mkdir(exist_ok=False)
    stage = output / 'stage'
    run_id = 'item2b_l2_linear_' + role.lower() + '_20261030_01'
    tokens = sorted({width for item in inventory['widths'] if item['role'] == role
                     for width in item['source_physical_rows']})
    plan = deepcopy(base)
    plan['roles'] = {role: deepcopy(base['roles'][role])}
    plan['roles'][role]['linear_tokens'] = tokens
    plan.update(generation=run_id, vllm_version='step5_position_cyclic', source=source,
        model_config_revision=source['commit'], model_config_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
        native_reference={'image': image, 'base_image': derivation['base_image'], 'routing_strategy': 'position_cyclic'},
        image_paths={'installed_package': image_receipt['installed_package']},
        image_source_hashes=str(publication / 'installed_source_sha256.txt'),
        native_source_receipt=str(publication / 'native_installed_sources.json'),
        native_derivation_manifest=str(publication / 'derivation_manifest.json'),
        coverage_limits=[f'Only {role} linear operators at actual H20032 source widths {tokens}, TP8 and existing replicated TP1 rows.',
            'One isolated H200 profiles local shapes; no distributed execution or communication.',
            'No MoE, attention, host, serving or whole-step measurements.',
            'H20064 complete demand, native timing/count/CV and later profile admission remain unverified.'])
    plan_path = output / 'profile_plan.json'
    plan_path.write_text(json.dumps(plan, indent=2) + '\n')
    full = describe_p0_profiles(stage, run_id, role=role, profile_plan=plan_path)
    commands = [item for item in full['producer_commands'] if item['family'] == 'linear']
    assert len(commands) == 2 and {item['method'] for item in commands} == {'cuda_event', 'record_function'}
    worker = []
    for line in full['worker_command'].splitlines():
        if line.startswith('bash tests/integration/step5_profiling/run_on_worker.sh '):
            break
        worker.append(line)
    worker.append("python3 -B -c 'import pandas, dateutil, pytz, tzdata, yaml, tqdm, six; "
                  "from frontier.execution_time_predictor.step5_cost import step5_native_expert_features; "
                  "from frontier.execution_time_predictor.moe_dataset_training import position_moe_operator_facts; "
                  "print(\"OFFLINE_DEPENDENCIES_READY\", pandas.__version__)'")
    for item in commands:
        log = Path(full['cloud_output']) / ('linear_' + item['method'] + '_worker.log')
        worker.append(shlex.join(['bash', 'tests/integration/step5_profiling/run_on_worker.sh',
                                 *item['arguments']]) + ' 2>&1 | tee ' + shlex.quote(str(log)))
    resources = describe_job(stage, run_id, worker_command='\n'.join(worker), gpus=1,
        gpu_tag='H200', charged_group='step_main', preemptible=False,
        timeout_seconds=plan['timeout_seconds'], image=image)
    manifest = {**full, **resources, 'purpose': 'D31_L2_LINEAR_MEASUREMENTS',
        'producer_commands': commands, 'admitted': False,
        'actual_source_inventory': {'path': str(inventory_path),
            'sha256': hashlib.sha256(inventory_path.read_bytes()).hexdigest(),
            'case': 'h200_32', 'tokens': tokens, 'formal_requests': 128,
            'canonical_position_schedule_coverage': False},
        'expected_rows_per_method': full['linear_plan']['expected_rows_per_method']}
    for key in ('attention_arguments', 'expected_attention_event_rows', 'expected_attention_gpu_active_rows',
                'expected_attention_candidates', 'verification_scripts'):
        manifest.pop(key, None)
    files = [(plan[key], 'profile_artifacts/' + name) for key, name in (
        ('image_source_hashes', 'installed_source_pins.txt'),
        ('native_source_receipt', 'native_installed_sources.json'),
        ('native_derivation_manifest', 'derivation_manifest.json'))]
    files += [(plan_path, 'profile_artifacts/profile_plan.json'),
              (inventory_path, 'profile_artifacts/source_inventory_summary.json')]
    paths = (WORKLOAD, 'tests/comparison/dp_placement_pp/vllm_replay.py',
             'tests/comparison/stage_admission_pp/vllm_burst_driver.py')
    result = stage_package(stage, manifest, repo_root=REPO_ROOT,
        dependency_site='/data/ycfeng/tmp/d31_item2b_env_20261029/offline_site',
        additional_paths=paths, additional_files=files)
    receipt = {'stage': str(stage), 'run_id': run_id, 'source': source,
        'role': role, 'tokens': tokens, 'files': len(result['sha256']),
        'manifest_sha256': hashlib.sha256((stage / 'manifest.json').read_bytes()).hexdigest(),
        'expected_rows_per_method': result['expected_rows_per_method'],
        'gpus': result['gpus'], 'preemptible': result['preemptible'],
        'cloud_output': result['cloud_output'], 'image': result['image'],
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'native_timing_verified': False, 'platform_operations': 0}
    (output / 'build_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    receipts.append(receipt)
    print(json.dumps(receipt), flush=True)
(root / 'build_receipts.json').write_text(json.dumps(receipts, indent=2) + '\n')
