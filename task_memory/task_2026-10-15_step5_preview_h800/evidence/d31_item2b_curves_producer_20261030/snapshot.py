from pathlib import Path
import os, subprocess, json
root=Path.cwd()
out=Path('/data/ycfeng/tmp/d31_item2b_curves_20261030')
paths=['frontier/moe_load_imbalance.py','frontier/moe_routing_runtime.py','frontier/profiling/moe/inputs.py','frontier/profiling/moe/main.py','frontier/profiling/moe/moe_wrapper.py','frontier/profiling/collectives/step5_dispatch_probe.py','frontier/execution_time_predictor/moe_dataset_training.py','frontier/execution_time_predictor/prediction_family_trainers.py','frontier/execution_time_predictor/moe_routing_workload.py','frontier/training/moe_trainer.py','tests/unit/test_moe_prediction_coverage.py','tests/unit/test_step5_moe_profiling.py','tests/integration/step5_measured_compute_fixture.py']
env=dict(os.environ,GIT_INDEX_FILE=str(out/'snapshot.index'))
subprocess.run(['git','read-tree','HEAD'],env=env,check=True)
subprocess.run(['git','add','--',*paths],env=env,check=True)
tree=subprocess.check_output(['git','write-tree'],env=env,text=True).strip()
base=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
commit=subprocess.check_output(['git','commit-tree',tree,'-p',base],input='Verify D31 A3/D producer and coverage identity\n',text=True).strip()
worktree=Path('/data/ycfeng/Frontier/.worktrees/step5-d31-curves-producer-20261030')
with (out/'worktree.log').open('w') as log:
    subprocess.run(['git','worktree','add','--detach',str(worktree),commit],check=True,stdout=log,stderr=subprocess.STDOUT)
assert not subprocess.check_output(['git','status','--porcelain'],cwd=worktree,text=True)
(out/'snapshot.json').write_text(json.dumps(dict(base=base,candidate=commit,worktree=str(worktree),paths=paths),indent=2)+'\n')
print(commit)
print(worktree)
