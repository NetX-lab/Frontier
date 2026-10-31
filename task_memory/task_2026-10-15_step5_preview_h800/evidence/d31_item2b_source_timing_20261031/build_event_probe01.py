"""Freeze one native event-allocation diagnostic with existing package owners."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os,shlex,subprocess,sys
from frontier.profiling.common.step5_job import describe_job,stage_package
from frontier.profiling.step5.job import describe_p0_profiles,REPO_ROOT,WORKLOAD
root=Path('/data/ycfeng/tmp/d31_source_event_probe_20261031_01');root.mkdir(exist_ok=False)
original=Path('/data/ycfeng/tmp/d31_h20064_supplement_20261030_01/stages/prefill_cuda_event/stage/manifest.json')
old=json.loads(original.read_text());plan=old['measurement_plan'].copy()
run_id='item2b_source_event_probe_20261031_01';plan['generation']=run_id
plan['coverage_limits']=['One source-local timing diagnostic; no predictor input or E2E admission.']
plan_path=root/'profile_plan.json';plan_path.write_text(json.dumps(plan,indent=2)+'\n')
stage=root/'stage';full=describe_p0_profiles(stage,run_id,role='PREFILL',profile_plan=plan_path)
worker=full['worker_command'].splitlines();worker=worker[:next(i for i,line in enumerate(worker) if line.startswith('bash tests/integration/step5_profiling/run_on_worker.sh '))]
argv=['profile_artifacts/event_allocation_probe01.py','--h20032-active','profile_artifacts/h20032_active.json','--h20032-dummy','profile_artifacts/h20032_dummy.json','--h20064-active','profile_artifacts/h20064_active.json','--output-dir',str(Path(full['cloud_output'])/'diagnostic')]
worker.append(shlex.join(['bash','tests/integration/step5_profiling/run_on_worker.sh',*argv])+' 2>&1 | tee '+shlex.quote(str(Path(full['cloud_output'])/'worker.log')))
resources=describe_job(stage,run_id,worker_command='\n'.join(worker),gpus=1,gpu_tag='H200',charged_group='step_main',preemptible=False,timeout_seconds=plan['timeout_seconds'],image=old['image'])
manifest={**full,**resources,'purpose':'D31_SOURCE_EVENT_ALLOCATION_DIAGNOSTIC','producer_commands':[{'family':'source_timing_diagnostic','arguments':argv}],'admitted':False,'price_publication':False,'routing_switch':False}
for key in ('attention_arguments','expected_attention_event_rows','expected_attention_gpu_active_rows','expected_attention_candidates','linear_plan','verification_scripts'):manifest.pop(key,None)
files=[(Path(plan[key]),'profile_artifacts/'+name) for key,name in [('image_source_hashes','installed_source_pins.txt'),('native_source_receipt','native_installed_sources.json'),('native_derivation_manifest','derivation_manifest.json')]]
files += [(plan_path,'profile_artifacts/profile_plan.json'),(Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01/event_allocation_probe01.py'),'profile_artifacts/event_allocation_probe01.py'),(Path('/data/ycfeng/tmp/d31_h20032_supplement_20261030_01/prefill_cuda_event/train_inputs.json'),'profile_artifacts/h20032_active.json'),(Path('/data/ycfeng/tmp/d31_h20032_supplement_20261030_01/prefill_kernel_only/train_inputs.json'),'profile_artifacts/h20032_dummy.json'),(Path('/data/ycfeng/tmp/d31_h20064_supplement_20261030_01/prefill_cuda_event/train_inputs.json'),'profile_artifacts/h20064_active.json')]
result=stage_package(stage,manifest,repo_root=REPO_ROOT,dependency_site='/data/ycfeng/tmp/d31_item2b_env_20261029/offline_site',additional_paths=(WORKLOAD,'tests/comparison/dp_placement_pp/vllm_replay.py','tests/comparison/stage_admission_pp/vllm_burst_driver.py'),additional_files=files)
assert result['source']['commit']=='16d83e797ec6f8d6c2041f97455a94a1e8f3212e'
for p,h in result['sha256'].items():assert hashlib.sha256((stage/p).read_bytes()).hexdigest()==h
for p in ('submit.sh','submit_with_env.sh'):subprocess.run(['bash','-n',str(stage/p)],check=True)
subprocess.run(['bash','-n'],input=result['worker_command'],text=True,check=True)
compile((stage/'profile_artifacts/event_allocation_probe01.py').read_text(),'event_allocation_probe01.py','exec')
env={**os.environ,'PYTHONPATH':str(stage),'PYTHONDONTWRITEBYTECODE':'1','TMPDIR':'/data/ycfeng/tmp','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
command=[sys.executable,'-B',*argv,'--dry-run'];r=subprocess.run(command,cwd=stage,env=env,text=True,capture_output=True,timeout=60)
(root/'dry_run.log').write_text(r.stdout+r.stderr);assert r.returncode==0
parsed=json.loads(r.stdout.splitlines()[-1]);assert len(parsed['cases'])==3 and not parsed['price_publication']
verification=dict(status='PASS',source=result['source'],stage=str(stage),source_files=len(result['sha256']),manifest_sha256=hashlib.sha256((stage/'manifest.json').read_bytes()).hexdigest(),command=command,dry_run=parsed,python=sys.version,native_timing_verified=False,platform_operations=0,admitted=False)
(root/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
ready=dict(run_id=run_id,stage=str(stage),ops=str(root/'ops'),command=['bash',str(stage/'submit_with_env.sh')],manifest_sha256=verification['manifest_sha256'],cloud_output=result['cloud_output'],gpus=1,preemptible=False,charged_group='step_main',diagnostic_only=True)
(root/'ready01.json').write_text(json.dumps(ready,indent=2)+'\n')
print(json.dumps(verification,indent=2))
