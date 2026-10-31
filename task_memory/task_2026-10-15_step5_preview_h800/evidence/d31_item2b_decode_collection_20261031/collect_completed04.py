from pathlib import Path
from datetime import datetime, timezone
import csv, hashlib, json, os, shutil, subprocess, sys, time, shlex
csv.field_size_limit(sys.maxsize)
from steptron.utils.stepmind import get_rjob_client
root=Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01')
ready=json.loads((root/'ready_packages01.json').read_text())
client=get_rjob_client()
repo=Path('/data/ycfeng/Frontier/.worktrees/step5-preview')
clean=Path('/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7')
python='/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python'
entry=root/'moe_curve_analysis01.py'
shutil.copy2(repo/'tests/integration/step5_pd/moe_curve_analysis.py',entry)
entry_hash=hashlib.sha256(entry.read_bytes()).hexdigest()
stamp=lambda:datetime.now(timezone.utc).isoformat()
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as stream:
  for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def collect(package,submission):
 work=root/'results'/package['run_id']; work.mkdir(parents=True,exist_ok=True)
 r={'run_id':package['run_id'],'job_name':submission['job_name'],'started_at_utc':stamp(),'status':'COLLECTING','source_entry_sha256':entry_hash,'admitted':False}
 receipt=work/'collection.json'
 receipt.write_text(json.dumps(r,indent=2)+'\n')
 job=client.api.get_namespaced_custom_object(group=client.group,version=client.version,namespace=client.namespace,plural=client.plural,name=submission['job_name'],_request_timeout=25)
 assert str(job.get('status',{}).get('phase')).lower()=='succeeded'
 r['platform_status']=job['status'];r['creator']=job['metadata']['labels'].get('kubebrain.brainpp.cn/creator')
 assert r['creator']=='i-fengyicheng'
 m=json.loads(Path(package['stage_manifest']).read_text())
 is_linear=package['label'].startswith('l2_linear')
 methods=package.get('methods') or m['methods']
 files=[]
 for method in methods:
  kernel=method=='record_function'; family='KERNEL_ONLY' if kernel else 'CUDA_EVENT'
  filename=('linear_op' if is_linear else 'moe')+('_kernel_only' if kernel else '')+'.csv'
  splits=['linear'] if is_linear else ['train/moe','heldout/moe']
  for split in splits:
   rel=Path(split)/'compute/h200/stepfun-ai/Step-5-Preview'/filename
   target=work/'artifacts'/rel;target.parent.mkdir(parents=True,exist_ok=True)
   remote_root=package['cloud_output'].replace('/mnt/codesign-exp/ycfeng','/mnt/ws-jfs/ycfeng',1)
   remote=remote_root+'/'+str(rel)
   assert remote.startswith('/mnt/ws-jfs/ycfeng/')
   transfer=['rsync','--partial','--append-verify','--compress','--compress-choice=zstd',
     '--compress-level=3','--stats','-e','ssh -o BatchMode=yes -o ConnectTimeout=15',
     'shai-ycfeng:'+remote,str(target)]
   with (work/('transfer_'+split.split('/')[0]+'.log')).open('a') as log:
    subprocess.run(transfer,timeout=3600,check=True,stdout=log,stderr=subprocess.STDOUT)
   hash_code="import hashlib,sys; h=hashlib.sha256(); f=open(sys.argv[1], 'rb'); [h.update(b) for b in iter(lambda:f.read(8*1024*1024), b'')]; print(h.hexdigest())"
   command=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','shai-ycfeng','python3','-c',shlex.quote(hash_code),shlex.quote(remote)]
   check=subprocess.run(command,timeout=3600,check=True,capture_output=True,text=True)
   cloud_hash=check.stdout.split()[0];local_hash=digest(target);assert cloud_hash==local_hash
   with target.open(newline='') as stream:count=sum(1 for _ in csv.DictReader(stream))
   expected=package['expected_rows_per_method'] if is_linear else package['expected_cells'][split.split('/')[0]]
   assert count==expected,(count,expected)
   files.append({'path':str(target),'cloud_path':package['cloud_output']+'/'+str(rel),'sha256':local_hash,'bytes':target.stat().st_size,'rows':count,'expected_rows':expected,'method':family})
 r.update(files=files,status='COLLECTED_COUNTS_AND_HASHES',finished_at_utc=stamp())
 receipt.write_text(json.dumps(r,indent=2)+'\n')
 print('CSV_COLLECTION_COMPLETE',package['run_id'],[(f['method'],f['rows']) for f in files],flush=True)
 if is_linear:
  # Admission stays with the lead after native sample/kernel evidence is reviewed.
  r['numerical_admission']='PENDING_LEAD_REVIEW'
  receipt.write_text(json.dumps(r,indent=2)+'\n');return r
 size=2 if 'h20032' in package['label'] else 4
 role='PREFILL' if 'prefill' in package['label'] else 'DECODE'
 config=Path('/data/ycfeng/tmp/step5_d31_profiles_20261026/options05')/f'predictor_options_h200_{size*16}_host.json'
 env=os.environ.copy();env.update(PYTHONPATH=str(clean),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',TMPDIR=str(work/'tmp'),JOBLIB_TEMP_FOLDER=str(work/'tmp'))
 (work/'tmp').mkdir()
 command=['timeout','7200s',python,'-u','-B',str(entry),'--artifacts-root',str(work/'artifacts'),'--train-inputs',str(Path(package['stage'])/'profile_artifacts/moe_inputs_train.json'),'--heldout-inputs',str(Path(package['stage'])/'profile_artifacts/moe_inputs_heldout.json'),'--predictor-options',str(config),'--output-dir',str(work/'analysis01'),'--device','h200','--attention-tp','8','--dp-size',str(size),'--role',role,'--expected-samples','20','--max-cv','0.05','--training-jobs','4','--methods']+[('KERNEL_ONLY' if method=='record_function' else 'CUDA_EVENT') for method in methods]
 r['analysis_command']=command;r['analysis_cwd']=str(clean);r['analysis_started_at_utc']=stamp();r['status']='ANALYZING';receipt.write_text(json.dumps(r,indent=2)+'\n')
 with (work/'analysis01.log').open('x') as log:
  process=subprocess.Popen(command,cwd=str(clean),env=env,stdout=log,stderr=subprocess.STDOUT)
  r['analysis_pid']=process.pid;receipt.write_text(json.dumps(r,indent=2)+'\n');code=process.wait()
 r['analysis_exit_code']=code;r['analysis_finished_at_utc']=stamp();r['status']='ANALYSIS_COMPLETE' if code==0 else 'ANALYSIS_FAILED_UNVERIFIED'
 if code==0:r['analysis_summary']=str(work/'analysis01/summary.json')
 receipt.write_text(json.dumps(r,indent=2)+'\n')
 print(r['status'],package['run_id'],code,flush=True);return r
prior=json.loads((root/'collection_state01.json').read_text())
processed={tag:record for tag,record in prior['processed'].items() if not (record.get('status')=='COLLECTION_FAILED_UNVERIFIED' and record.get('error','').startswith('TimeoutExpired:') and 'decode_kernel_only' in tag)}
while len(processed)<len(ready['packages']):
 state=json.loads((root/'submission_state01.json').read_text()); by_id={r['run_id']:r for r in state['packages']}
 for package in ready['packages']:
  tag=package['run_id'];submission=by_id[tag]
  if tag in processed or 'launcher_exit_code' not in submission:continue
  if submission['launcher_exit_code']!=0:
   processed[tag]={'status':'LAUNCHER_FAILED_NEEDS_EXACT_RCA','job_name':submission.get('job_name')}
   print('COLLECTION_SKIPPED_FAILED_JOB',tag,submission.get('job_name'),flush=True);continue
  try:processed[tag]=collect(package,submission)
  except Exception as error:
   # This collector has no GPU control path; healthy jobs continue after auxiliary failures.
   processed[tag]={'status':'COLLECTION_FAILED_UNVERIFIED','error':type(error).__name__+': '+str(error),'job_name':submission.get('job_name')}
   print('AUXILIARY_COLLECTION_ERROR',tag,processed[tag]['error'],flush=True)
  (root/'collection_state01.json').write_text(json.dumps({'updated_at_utc':stamp(),'collector_pid':os.getpid(),'processed':processed,'pending':[p['run_id'] for p in ready['packages'] if p['run_id'] not in processed],'price_publication':False,'routing_switch':False},indent=2)+'\n')
 (root/'collection_state01.json').write_text(json.dumps({'updated_at_utc':stamp(),'collector_pid':os.getpid(),'processed':processed,'pending':[p['run_id'] for p in ready['packages'] if p['run_id'] not in processed],'price_publication':False,'routing_switch':False},indent=2)+'\n')
 if len(processed)<len(ready['packages']):time.sleep(30)
print('ALL_PACKAGES_COLLECTED_OR_EXPLICITLY_UNVERIFIED',flush=True)
