"""Freeze the reviewed finite gating experiment without touching original runs."""
from pathlib import Path
from datetime import datetime, timezone
import copy, hashlib, json, os, shlex, subprocess, sys
from frontier.profiling.common.step5_job import describe_job, stage_package
from frontier.profiling.step5.job import describe_p0_profiles, REPO_ROOT, WORKLOAD
root = Path('/data/ycfeng/tmp/d31_gating_live_domain_20261031_01')
repo = Path('/data/ycfeng/Frontier/.worktrees/step5-preview')
original = Path('/data/ycfeng/tmp/d31_h20032_supplement_20261030_01/stages/decode_kernel_only/stage/manifest.json')
old = json.loads(original.read_text())
audit = json.loads((root/'binding_audit.json').read_text())
plan = copy.deepcopy(old['measurement_plan'])
run_id = 'item2b_gating_live_domain_20261031_01'
plan['generation'] = run_id
plan['timeout_seconds'] = 1800
plan['coverage_limits'] = ['Finite active-source gating diagnostic only; no predictor admission or routing switch.']
profile_plan = root/'profile_plan.json'
profile_plan.write_text(json.dumps(plan, indent=2)+'\n')
experiment = dict(model=plan['model'], attention_tp=8, attention_dp=2, expert_parallel=16,
    source_revision=plan['source']['commit'], model_config_revision=plan['model_config_revision'],
    warmup_steps=2, active_steps=20, max_cv=0.05, controlled_variants=13, evaluation_calls=8,
    role='DECODE', measurement_type='KERNEL_ONLY', partitions=[], omitted_evaluation_contexts=[])
for part in audit['partitions']:
    def selection(live):
        choices = sorted((r for r in part['selected_cells'] if r['live_routing_token_count']==live),
                         key=lambda r:(r['moe_input_id'],r['moe_source_lane_id']))
        selected = choices[0]
        if len(choices)>1:
            experiment['omitted_evaluation_contexts'] += [dict(group=part['group'], **r) for r in choices[1:]]
        return dict(input_id=selected['moe_input_id'], source_lane=selected['moe_source_lane_id'], live_rows=live)
    experiment['partitions'].append(dict(name=f"group{part['group']}_g{part['gathered_rows']}_p{part['physical_rows']}",
        group=part['group'], gathered_rows=part['gathered_rows'], physical_rows=part['physical_rows'],
        control=selection(part['control_live']), targets=[selection(x) for x in part['target_lives']],
        native_binding=part['native_binding']))
experiment_path=root/'experiment_plan.json'
experiment_path.write_text(json.dumps(experiment,indent=2)+'\n')
stage=root/'stage'
full=describe_p0_profiles(stage,run_id,role='DECODE',profile_plan=profile_plan)
worker=full['worker_command'].splitlines()
worker=worker[:next(i for i,line in enumerate(worker) if line.startswith('bash tests/integration/step5_profiling/run_on_worker.sh '))]
local_output=Path('/data/ycfeng/tmp/step5_p0_profiles')/run_id/'diagnostic'
argv=['profile_artifacts/gating_live_domain_probe.py','--plan','profile_artifacts/experiment_plan.json',
      '--inputs','profile_artifacts/original_inputs.json','--output-dir',str(local_output)]
cloud=Path(full['cloud_output'])
worker += ['set +e', shlex.join(['bash','tests/integration/step5_profiling/run_on_worker.sh',*argv])+' 2>&1 | tee '+shlex.quote(str(cloud/'worker.log')),
           'diagnostic_status=${PIPESTATUS[0]}','set -e',
           'if [ -d '+shlex.quote(str(local_output))+' ]; then cp -a '+shlex.quote(str(local_output))+' '+shlex.quote(str(cloud/'diagnostic'))+'; fi',
           'exit "$diagnostic_status"']
resources=describe_job(stage,run_id,worker_command='\n'.join(worker),gpus=1,gpu_tag='H200',charged_group='step_main',
    preemptible=False,timeout_seconds=plan['timeout_seconds'],image=old['image'])
manifest={**full,**resources,'purpose':'D31_GATING_LIVE_DOMAIN_DIAGNOSTIC',
          'producer_commands':[{'family':'gating_live_domain_diagnostic','arguments':argv}],
          'admitted':False,'price_publication':False,'routing_switch':False}
for key in ('attention_arguments','expected_attention_event_rows','expected_attention_gpu_active_rows','expected_attention_candidates','linear_plan','verification_scripts'):
    manifest.pop(key,None)
files=[(Path(plan[key]),'profile_artifacts/'+name) for key,name in [
    ('image_source_hashes','installed_source_pins.txt'),('native_source_receipt','native_installed_sources.json'),
    ('native_derivation_manifest','derivation_manifest.json')]]
files += [(profile_plan,'profile_artifacts/profile_plan.json'),(experiment_path,'profile_artifacts/experiment_plan.json'),
          (repo/'tests/integration/step5_pd/gating_live_domain_probe.py','profile_artifacts/gating_live_domain_probe.py'),
          (original.parent/'profile_artifacts/moe_inputs_train.json','profile_artifacts/original_inputs.json')]
result=stage_package(stage,manifest,repo_root=REPO_ROOT,dependency_site='/data/ycfeng/tmp/d31_item2b_env_20261029/offline_site',
    additional_paths=(WORKLOAD,'tests/comparison/dp_placement_pp/vllm_replay.py','tests/comparison/stage_admission_pp/vllm_burst_driver.py'),additional_files=files)
assert result['source']['commit']==plan['source']['commit']
for path,digest in result['sha256'].items():
    assert hashlib.sha256((stage/path).read_bytes()).hexdigest()==digest
for path in ('submit.sh','submit_with_env.sh'):
    subprocess.run(['bash','-n',str(stage/path)],check=True)
subprocess.run(['bash','-n'],input=result['worker_command'],text=True,check=True)
compile((stage/'profile_artifacts/gating_live_domain_probe.py').read_text(),'gating_live_domain_probe.py','exec')
env={**os.environ,'PYTHONPATH':str(stage),'PYTHONDONTWRITEBYTECODE':'1','TMPDIR':'/data/ycfeng/tmp',
     'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
command=[sys.executable,'-B',*argv,'--dry-run']
r=subprocess.run(command,cwd=stage,env=env,text=True,capture_output=True,timeout=60)
(root/'dry_run.log').write_text(r.stdout+r.stderr)
assert r.returncode==0, r.stderr
parsed=json.loads(r.stdout.splitlines()[-1])
assert len(parsed['calls'])==34 and sum(c['controlled'] for c in parsed['calls'])==26
assert len({(c['partition'],c['cell']['routing_input']['moe_input_id'],c['cell']['source_lane_id']) for c in parsed['calls'] if not c['controlled']})==8
verification=dict(status='PASS',at_utc=datetime.now(timezone.utc).isoformat(),source=result['source'],stage=str(stage),
    source_files=len(result['sha256']),manifest_sha256=hashlib.sha256((stage/'manifest.json').read_bytes()).hexdigest(),
    command=command,dry_run=parsed,python=sys.version,native_timing_verified=False,platform_operations=0,admitted=False)
(root/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
ready=dict(run_id=run_id,label='gating_live_domain',stage=str(stage),ops=str(root/'ops'),command=['bash',str(stage/'submit_with_env.sh')],
    manifest_sha256=verification['manifest_sha256'],cloud_output=result['cloud_output'],gpus=1,preemptible=False,charged_group='step_main',diagnostic_only=True)
(root/'ready_packages01.json').write_text(json.dumps(dict(total_gpus=1,preemptible=False,packages=[ready]),indent=2)+'\n')
print(json.dumps({k:v for k,v in verification.items() if k not in ('dry_run','command')},indent=2))
