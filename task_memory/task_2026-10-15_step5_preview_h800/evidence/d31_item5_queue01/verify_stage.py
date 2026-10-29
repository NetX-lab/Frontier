"""Check the actual frozen queue stage without platform or CUDA operations."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

repo=Path('/data/ycfeng/Frontier/.worktrees/step5-d31-queue-8134b79')
stage=repo/'task_memory/step5_comm/d31_item5_queue01'
scratch=Path('/data/ycfeng/tmp/d31_item5_queue_20261029')
assert not subprocess.check_output(['git','status','--porcelain'],cwd=repo,text=True).strip()
for name,digest in json.loads((stage/'sequence_sha256.json').read_text()).items():
 assert hashlib.sha256((stage/name).read_bytes()).hexdigest()==digest,name
sys.path.insert(0,str(repo))
spec=importlib.util.spec_from_file_location('actual_queue_worker',stage/'collective_worker.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
job=json.loads((stage/'diagnostic/job.json').read_text());module.worker.verify_sources(job)
shadow=Path(tempfile.mkdtemp(dir=scratch,prefix='shadow_'))
(shadow/'tests').mkdir();(shadow/'tests/__init__.py').write_text('raise RuntimeError("shadow tests package must not load")\n')
env={**os.environ,'PYTHONPATH':str(shadow)+':'+str(repo),'PYTHONDONTWRITEBYTECODE':'1','TMPDIR':'/data/ycfeng/tmp'}
help_result=subprocess.run([sys.executable,str(stage/'collective_worker.py'),'--help'],cwd=shadow,env=env,text=True,capture_output=True,check=True)
command=[sys.executable,str(repo/'tests/integration/step5_comm/queued_replay_diagnostic.py'),'--config',job['benchmark'],'--list-cases']
listed=json.loads(subprocess.check_output(command,cwd=shadow,env=env,text=True))
assert listed['cases']==1 and listed['measurements']==9
assert listed['call']['dtypes']==['bfloat16','float32','int32'] and len(listed['group_ranks'])==8
dry=json.loads(subprocess.check_output([sys.executable,str(stage/'submit_sequence.py'),'--dry-run'],cwd=repo,env=env,text=True))
assert dry['resources']['gpu']*dry['resources']['replica']==32 and dry['resources']['preemptible'] is False
assert dry['charged_group']=='step_main' and dry['expected_measurements']==[9]
(scratch/'dry_run.json').write_text(json.dumps(dry,indent=2)+'\n')
for name in ['run_sequence.sh','run_collective_on_worker.sh','submit_with_env.sh']:
 subprocess.run(['bash','-n',str(stage/name)],check=True)
local=Path(tempfile.mkdtemp(dir=scratch,prefix='worker_capture_'))
node=dict(node_rank=0,node_count=4,gpus_per_node=8,master_addr='192.0.2.1',ranks=list(range(8)))
module.worker.runtime_manifest=lambda *_:dict(status='CPU_ONLY')
module.worker.local_module=lambda *_:SimpleNamespace(snapshot=lambda:dict(status='CPU_ONLY'))
module.image_source_evidence=lambda:dict(status='CPU_ONLY')
captured=[]
class Captured(RuntimeError):pass
def capture(job,node,output,coordination,phase,command,deadline):
 captured.append(command)
 raise Captured()
module.worker.run_phase=capture
try:
 module.run_collective_job({**job,'output_dir':str(local)},node,local,local,time.monotonic()+10)
except Captured:pass
assert len(captured)==1
actual=captured[0]
assert actual[-3:]==[str(repo/'tests/integration/step5_comm/queued_replay_diagnostic.py'),'--config',job['benchmark']]
assert '--nnodes=4' in actual and '--nproc-per-node=8' in actual and '--node-rank=0' in actual
assert 'frontier.profiling.collectives.vllm_collective_benchmark' not in actual
assert not (stage/'submission_attempt.json').exists()
report=dict(status='PASS',source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),
 source_files=len(job['source_hashes']),stage_files=len(json.loads((stage/'sequence_sha256.json').read_text())),
 actual_worker_command=actual,selection=listed['call'],checks=['clean_source','frozen_stage','source_hashes','shadow_worker_cli','actual_diagnostic_cli','dry_run','shell_syntax','actual_worker_command'],
 stage=str(stage),gpus=32,measurements=9,diagnostic_rows=9,native_probe_executed=False,
 limits='CPU source/CLI/command checks only; no platform, CUDA or cloud operation')
(scratch/'verify_stage.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
