"""Build and verify measured-input H20032 MoE packages with the existing stager."""
import asyncio
from datetime import datetime,timezone
import json
import os
from pathlib import Path

ROOT=Path('/data/ycfeng/tmp/d31_h20032_supplement_20261030_01')
REPO=Path('/data/ycfeng/Frontier/.worktrees/step5-preview')
CLEAN=Path('/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7')
PYTHON='/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python'
SCRIPT=REPO/'tests/integration/step5_pd/moe_curve_stage.py'
IMAGE='hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee'
ENVIRONMENT={**os.environ,'PYTHONPATH':str(CLEAN),'PYTHONDONTWRITEBYTECODE':'1','TMPDIR':'/data/ycfeng/tmp',
    'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','STEP5_POSITION_CYCLIC_IMAGE':IMAGE}
LABELS=[('prefill_cuda_event','PREFILL','cuda_event'),('prefill_kernel_only','PREFILL','record_function'),('decode_kernel_only','DECODE','record_function')]

async def stage(label,role,method):
    selection=json.loads((ROOT/label/'selection_summary.json').read_text())
    assert selection['planning_status']=='PASS' and not selection['new_observations_admitted']
    run_id='item2b_h20032_'+label+'_20261030_01'
    build=['timeout','240s',PYTHON,'-u','-B',str(SCRIPT),'build','--case','h200_32','--role',role,
        '--train-inputs',str(ROOT/label/'train_inputs.json'),'--heldout-inputs',str(ROOT/label/'heldout_inputs.json'),
        '--methods',method,'--profile-plan',str(CLEAN/'frontier/profiling/step5/h200_profile_plan.json'),
        '--image-publication',str(REPO/'task_memory/task_2026-10-22_step5_position_routing/image_publication'),
        '--dependency-site','/data/ycfeng/tmp/d31_item2b_env_20261029/offline_site',
        '--run-id',run_id,'--output-dir',str(ROOT/'stages'/label)]
    verify=['timeout','300s',PYTHON,'-u','-B',str(SCRIPT),'verify','--stage',str(ROOT/'stages'/label/'stage'),
        '--output-dir',str(ROOT/'stages'/(label+'_verify01'))]
    receipt={'label':label,'run_id':run_id,'source':'16d83e797ec6f8d6c2041f97455a94a1e8f3212e',
        'cwd':str(CLEAN),'selection_status':selection['status'], 'native_timing_verified':False,
        'estimated_operator_accuracy_verified':False,'canonical_position_schedule_coverage':False,
        'admitted':False,'platform_operations':0,'commands':[]}
    for name,argv in [('build',build),('verify',verify)]:
        command={'name':name,'argv':argv,'start_at_utc':datetime.now(timezone.utc).isoformat(),
            'environment':{key:ENVIRONMENT[key] for key in ('PYTHONPATH','PYTHONDONTWRITEBYTECODE','TMPDIR','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','STEP5_POSITION_CYCLIC_IMAGE')},
            'log':str(ROOT/(label+'_'+name+'.log'))}
        receipt['commands'].append(command)
        (ROOT/(label+'_stage_command.json')).write_text(json.dumps(receipt,indent=2)+'\n')
        with Path(command['log']).open('w') as stream:
            proc=await asyncio.create_subprocess_exec(*argv,cwd=CLEAN,env=ENVIRONMENT,stdout=stream,stderr=asyncio.subprocess.STDOUT)
            print(json.dumps({'label':label,'phase':name,'pid':proc.pid,'status':'RUNNING'}),flush=True)
            command['exit_code']=await proc.wait()
        command['finish_at_utc']=datetime.now(timezone.utc).isoformat()
        (ROOT/(label+'_stage_command.json')).write_text(json.dumps(receipt,indent=2)+'\n')
        if command['exit_code']:
            print(json.dumps({'label':label,'phase':name,'exit_code':command['exit_code']}),flush=True)
            return receipt
    manifest=json.loads((ROOT/'stages'/label/'stage/manifest.json').read_text())
    verification=json.loads((ROOT/'stages'/(label+'_verify01')/'verification.json').read_text())
    assert manifest['source']['commit']==receipt['source']
    assert manifest['expected_cells']==selection['expected_cells']
    assert verification['status']=='PASS'
    receipt.update(status='PASS',files=len(manifest['sha256']),expected_cells=manifest['expected_cells'],
        dry_runs=len(verification['dry_runs']),gpus=manifest['gpus'],preemptible=manifest['preemptible'],
        cloud_output=manifest['cloud_output'],stage=str(ROOT/'stages'/label/'stage'),verification=str(ROOT/'stages'/(label+'_verify01')/'verification.json'))
    (ROOT/(label+'_stage_command.json')).write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({key:value for key,value in receipt.items() if key!='commands'}),flush=True)
    return receipt

async def main():
    results=await asyncio.gather(*(stage(*label) for label in LABELS),return_exceptions=True)
    serial=[{'error':str(item)} if isinstance(item,BaseException) else item for item in results]
    (ROOT/'stage_commands.json').write_text(json.dumps(serial,indent=2)+'\n')
    if any(isinstance(item,BaseException) or item.get('status')!='PASS' for item in results):
        raise SystemExit(1)

asyncio.run(main())
