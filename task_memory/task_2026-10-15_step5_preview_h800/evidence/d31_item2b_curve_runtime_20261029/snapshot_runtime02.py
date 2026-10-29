from pathlib import Path
import json
import os
import subprocess

root = Path.cwd()
out = Path('/data/ycfeng/tmp/d31_item2b_curves_20261030')
paths = [
    'frontier/execution_time_predictor/moe_operator_curves.py',
    'frontier/execution_time_predictor/step5_moe_curves.py',
    'frontier/execution_time_predictor/moe_routing_workload.py',
    'frontier/execution_time_predictor/prediction_family_trainers.py',
    'frontier/execution_time_predictor/sklearn_disaggregation_execution_time_predictor.py',
    'frontier/execution_time_predictor/sklearn_moe_execution_time_predictor.py',
    'frontier/execution_time_predictor/step5.py',
    'frontier/moe_routing_policy.py',
    'tests/unit/test_moe_operator_curves.py',
    'tests/unit/test_step5_moe_curves_runtime.py',
    'tests/unit/test_moe_routing_runtime.py',
    'tests/unit/test_step5_measured_ffn.py',
]
env = dict(os.environ, GIT_INDEX_FILE=str(out / 'runtime02_snapshot.index'))
subprocess.run(['git', 'read-tree', 'HEAD'], env=env, check=True)
subprocess.run(['git', 'add', '--', *paths], env=env, check=True)
tree = subprocess.check_output(['git', 'write-tree'], env=env, text=True).strip()
base = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
commit = subprocess.check_output(['git', 'commit-tree', tree, '-p', base],
    input='Verify D31 A3/D count-domain shared runtime\n', text=True).strip()
worktree = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-curves-runtime02-20261029')
with (out / 'runtime02_worktree.log').open('w') as log:
    subprocess.run(['git', 'worktree', 'add', '--detach', str(worktree), commit],
        check=True, stdout=log, stderr=subprocess.STDOUT)
assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=worktree, text=True)
assert not (worktree / 'cache').exists()
(out / 'runtime02_snapshot.json').write_text(json.dumps(dict(base=base,
    candidate=commit, worktree=str(worktree), paths=paths), indent=2) + '\n')
print(commit)
print(worktree)
