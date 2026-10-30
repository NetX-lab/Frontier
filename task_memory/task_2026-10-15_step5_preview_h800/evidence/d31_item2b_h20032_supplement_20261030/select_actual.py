"""Select actual H20032 MoE supplements from the completed original coverage."""
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path

ROOT = Path('/data/ycfeng/tmp/d31_h20032_supplement_20261030_01')
REPO = Path('/data/ycfeng/Frontier/.worktrees/step5-preview')
PYTHON = '/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python'
COVERAGE = Path('/data/ycfeng/tmp/d31_inventory_20261030/h200_32_coverage01')
ENVIRONMENT = {**os.environ, 'PYTHONPATH':str(REPO), 'PYTHONDONTWRITEBYTECODE':'1',
    'TMPDIR':'/data/ycfeng/tmp', 'OMP_NUM_THREADS':'1', 'OPENBLAS_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1'}
LABELS = [('prefill_cuda_event','PREFILL','CUDA_EVENT'),
          ('prefill_kernel_only','PREFILL','KERNEL_ONLY'),
          ('decode_kernel_only','DECODE','KERNEL_ONLY')]

async def select(label, role, method):
    argv = ['timeout','900s',PYTHON,'-u','-B',str(REPO/'tests/integration/step5_pd/moe_curve_selection.py'),
        '--coverage-dir',str(COVERAGE),'--role',role,'--method',method,'--output-dir',str(ROOT/label)]
    receipt={'label':label, 'role':role, 'method':method, 'command':argv, 'cwd':str(REPO),
        'environment':{k:ENVIRONMENT[k] for k in ('PYTHONPATH','PYTHONDONTWRITEBYTECODE','TMPDIR','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')},
        'start_at_utc':datetime.now(timezone.utc).isoformat(), 'log':str(ROOT/(label+'.log')),
        'source':'b8600b8a', 'purpose':'ACTUAL_SOURCE_SUPPLEMENT_SELECTION_ONLY'}
    (ROOT/(label+'_command.json')).write_text(json.dumps(receipt,indent=2)+'\n')
    with (ROOT/(label+'.log')).open('w') as stream:
        proc=await asyncio.create_subprocess_exec(*argv,cwd=REPO,env=ENVIRONMENT,stdout=stream,stderr=asyncio.subprocess.STDOUT)
        receipt['pid']=proc.pid
        (ROOT/(label+'_command.json')).write_text(json.dumps(receipt,indent=2)+'\n')
        print(json.dumps({'label':label,'pid':proc.pid,'status':'RUNNING'}),flush=True)
        receipt['exit_code']=await proc.wait()
    receipt['finish_at_utc']=datetime.now(timezone.utc).isoformat()
    if (ROOT/label/'selection_summary.json').exists():
        result=json.loads((ROOT/label/'selection_summary.json').read_text())
        receipt['selection']={k:result[k] for k in ('status','planning_status','active_heldout_candidates_ready','training_inputs','heldout_inputs','expected_cells')}
    (ROOT/(label+'_command.json')).write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({'label':label,'exit_code':receipt['exit_code'],'selection':receipt.get('selection')}),flush=True)
    return receipt

async def main():
    results=await asyncio.gather(*(select(*label) for label in LABELS),return_exceptions=True)
    serial=[{'error':str(result)} if isinstance(result,BaseException) else result for result in results]
    (ROOT/'selection_commands.json').write_text(json.dumps(serial,indent=2)+'\n')
    if any(isinstance(result,BaseException) or result['exit_code'] for result in results):
        raise SystemExit(1)

asyncio.run(main())
