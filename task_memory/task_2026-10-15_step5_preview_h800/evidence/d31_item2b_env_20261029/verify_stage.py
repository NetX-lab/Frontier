"""Verify the finite stage and dry-run its four actual MoE producer commands."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

root=Path('/data/ycfeng/tmp/step5_item2b_curves_20261029_04')
stage=root/'stage'
m=json.loads((stage/'manifest.json').read_text())
assert m['purpose']=='D31_FINITE_DECODE_OPERATOR_CURVES'
assert (m['gpu_tag'],m['charged_group'],m['gpus'],m['preemptible'])==('H200','step_main',1,False)
assert m['source']['commit'].startswith('16d83e79')
assert m['native_binding']['serving_pin_count']==53
assert m['cloud_output'].startswith('/mnt/codesign-exp/ycfeng/')
assert m['source_mount']==str(stage)
assert m['image']==m['native_binding']['native_reference']['image']
assert shlex.split(m['submission_command'])[-1]==m['worker_command']
assert '--preemptible' not in shlex.split(m['submission_command'])
assert set(m['sha256'])|{'manifest.json'}=={str(p.relative_to(stage)) for p in stage.rglob('*') if p.is_file()}
for name,digest in m['sha256'].items():
    assert hashlib.sha256((stage/name).read_bytes()).hexdigest()==digest,name
assert not subprocess.check_output(['git','status','--porcelain'],cwd=m['source']['repository']).strip()
assert json.loads((stage/'profile_artifacts/profile_plan.json').read_text())==m['measurement_plan']
for name in ('submit.sh','submit_with_env.sh'):
    subprocess.run(['bash','-n',str(stage/name)],check=True)
subprocess.run(['bash','-n'],input=m['worker_command'],text=True,check=True)
assert len(m['producer_commands'])==4
actual=[shlex.split(line.split(' 2>&1 | tee ',1)[0])[2:] for line in m['worker_command'].splitlines()
        if line.startswith('bash tests/integration/step5_profiling/run_on_worker.sh ')]
assert actual==[c['arguments'] for c in m['producer_commands']]
assert all(c['family']=='moe' for c in m['producer_commands'])
assert set((c['split'],c['method']) for c in m['producer_commands'])=={(s,f) for s in ('train','heldout') for f in ('cuda_event','record_function')}
input_rows={}
for split,name,count in [('train','moe_inputs.json',12),('heldout','moe_inputs_heldout.json',4)]:
    rows=json.loads((stage/'profile_artifacts'/name).read_text())['inputs']
    assert len(rows)==count
    assert all(row['gathered_physical_rows']==64 and row['moe_prediction_coverage']=='operator_curves' for row in rows)
    assert all([f['physical_rows'] for f in row['source_frames']]==[16]*4 for row in rows)
    input_rows[split]=rows
train_pairs={(f['physical_rows'],sum(f['query_lens'])) for row in input_rows['train'] for f in row['source_frames']}
assert train_pairs=={(16,n) for n in (0,1,*range(8,17))}
assert not ({r['moe_input_id'] for r in input_rows['train']}&{r['moe_input_id'] for r in input_rows['heldout']})
subprocess.run(['sha256sum','-c','SHA256SUMS'],cwd=stage/m['workload']['path'],check=True,stdout=subprocess.PIPE)
env={**os.environ,'PYTHONPATH':f'{stage}:{stage / "offline_site"}','PYTHONDONTWRITEBYTECODE':'1',
     'VLLM_TARGET_DEVICE':'cpu','TMPDIR':'/data/ycfeng/tmp','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
     'FRONTIER_STEP5_PROFILE_MANIFEST':str(stage/'manifest.json'),'VLLM_MOE_ROUTING_SIMULATION_STRATEGY':'position_cyclic','VLLM_MOE_SKIP_PADDING':'1'}

def dry_run(c):
    label=c['split']+'_'+c['method']
    args=[sys.executable,'-B',*c['arguments'],'--dry_run']
    p=subprocess.run(args,cwd=stage,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=60)
    (root/(label+'_dry_run.log')).write_text(p.stdout)
    assert p.returncode==0,(label,p.returncode,p.stdout[-1500:])
    text=p.stdout.splitlines(); j=json.loads('\n'.join(text[text.index('{'):]))
    model=j['models']['stepfun-ai/Step-5-Preview']
    assert model['profiled_steps']==m['expected_cells'][c['split']]
    assert model['routing_inputs']==input_rows[c['split']]
    assert model['tensor_parallel_sizes']==[1]
    assert model['local_experts_by_expert_parallel_size']=={'32':11}
    assert len(model['routed_layer_groups'])==2
    assert j['profile_method']==c['method']
    return {'invocation':label,'command':args,'status':'PASS','cells':model['profiled_steps'],'groups':model['routed_layer_groups']}

with ThreadPoolExecutor(max_workers=2) as pool:
    results=list(pool.map(dry_run,m['producer_commands']))
assert sum(row['cells'] for row in results)==2304
result={'status':'PASS','source':m['source'],'stage':str(stage),'source_files':len(m['sha256']),
        'manifest_sha256':hashlib.sha256((stage/'manifest.json').read_bytes()).hexdigest(),
        'gpus':1,'preemptible':False,'source_pairs':sorted(train_pairs),'dry_runs':results,
        'cells':2304,'platform_operations':0,'native_timing_verified':False,'admitted':False}
(root/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='dry_runs'},indent=2))
print('GROUPS',json.dumps(results[0]['groups']))
