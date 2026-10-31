from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
import json, os, re
from steptron.utils.stepmind import get_rjob_client
root=Path('/data/ycfeng/tmp/d31_h20064_source_followup_submit_20261031_01')
state=json.loads((root/'submission_state01.json').read_text())
client=get_rjob_client()
secrets=[os.environ.get('BRAINPP_ACCESS_KEY',''),os.environ.get('BRAINPP_SECRET_KEY','')]
def redact(text):
 for secret in secrets:
  if secret:text=text.replace(secret,'<REDACTED>')
 return re.sub(r'(https?://)[^\s/@]+:[^\s/@]+@',r'\1<REDACTED>@',text)
def inspect(record):
 name=record['job_name']; row={'run_id':record['run_id'],'name':name,'stage':record['stage']}
 try:
  job=client.api.get_namespaced_custom_object(group=client.group,version=client.version,namespace=client.namespace,plural=client.plural,name=name,_request_timeout=25)
  meta=job['metadata']; labels=meta.get('labels',{})
  row.update(creator=labels.get('kubebrain.brainpp.cn/creator'),preemptible=labels.get('quotagroup.brainpp.cn/preemptible'),phase=job.get('status',{}).get('phase'),platform_status=job.get('status',{}),tasks=[])
  assert row['creator']=='i-fengyicheng' and row['preemptible']=='no'
  total=0
  for label,task in job['spec']['taskSpecs'].items():
   template=task['template']; containers=template['spec']['containers']; mount=template['metadata'].get('annotations',{}).get('kubebrain.brainpp.cn/filestore-volume')
   assert ':'+record['stage']+':'+record['stage'] in mount,mount
   gpus=sum(int(c['resources']['limits'].get('nvidia.com/gpu',0)) for c in containers)*int(task.get('replicas',1));total+=gpus
   env={e['name']:e.get('value') for c in containers for e in c.get('env',[]) if e['name']=='EXP_ID'}
   row['tasks'].append({'label':label,'replicas':task.get('replicas'),'gpus':gpus,'mount':mount,'image':[c['image'] for c in containers],'experiment_id':env.get('EXP_ID'),'quota_labels':{k:v for k,v in template['metadata'].get('labels',{}).items() if 'quota' in k},'affinity':template['spec'].get('affinity',{}),'nodeSelector':template['spec'].get('nodeSelector',{})})
  assert total==1
  for task in job['spec']['taskSpecs'].values():
   assert task.get('positiveTags')==['H200']
   assert task['template']['metadata']['labels']['quotagroup.brainpp.cn/quotagroup']=='step_main'
   assert all(c['image']=='hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee' for c in task['template']['spec']['containers'])
  row['identity_status']='PASS'
  records=client.list([name],limit=1)
  row['replicas']=[]
  for obj in records:
   for task in obj.spec.tasks.values():
    for replica in task.replicaStatus or []:
     pid=replica.process_id; rr={'name':pid,'state':str(replica.state)}
     response=client.logs_replica(pid,tail_lines=300); data=response.json()
     if data.get('code')!=200: raise ValueError('replica log request unsuccessful')
     text=redact('\n'.join(line.get('message',line.get('line','')) for line in data.get('data',[])))
     dest=root/(name+'_replica.log'); dest.write_text(text); dest.chmod(0o600)
     rr.update(log=str(dest),log_lines=len(data.get('data',[])),device_lines=[line for line in text.splitlines() if any(k in line for k in ('NVIDIA H200','WORKER_DEVICE','OFFLINE_DEPENDENCIES_READY','NATIVE_SOURCE_PREFLIGHT','Traceback','Error:','Exception:'))][-8:])
     row['replicas'].append(rr)
  row['launcher_alive']=Path('/proc/'+str(record['launcher_pid'])).exists()
 except Exception as error:
  row['inspection_error']=redact(type(error).__name__+': '+str(error))[:1000]
 return row
with ThreadPoolExecutor(max_workers=8) as pool:
 rows=list(pool.map(inspect,state['packages']))
snapshot={'queried_at_utc':datetime.now(timezone.utc).isoformat(),'source':'local personal StepMind Python API','jobs':rows}
label=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'); dest=root/('platform_snapshot_'+label+'.json');dest.write_text(json.dumps(snapshot,indent=2)+'\n')
print('SNAPSHOT',dest)
for row in rows:
 print(row['run_id'],row.get('phase'),row.get('identity_status'),row.get('inspection_error',''), 'launcher_alive='+str(row.get('launcher_alive')))
 for replica in row.get('replicas',[]):
  print('REPLICA',replica['name'],replica['state'],'lines='+str(replica['log_lines']))
  for line in replica['device_lines']:
   if 'NATIVE_SOURCE_PREFLIGHT' not in line:print(line[:300])
