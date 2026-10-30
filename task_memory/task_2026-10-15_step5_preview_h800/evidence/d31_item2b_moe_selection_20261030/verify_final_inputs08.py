"""Verify the final affected inputs and only repeat dry runs whose inputs changed."""
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from frontier.profiling.moe.inputs import read_routing_profile_inputs

ROOT = Path('/data/ycfeng/tmp/d31_moe_selection_20261030')
FINAL = ROOT/'prefill_final08'
TRAIN = FINAL/'train_inputs.json'
HELDOUT = FINAL/'heldout_inputs.json'
assert read_routing_profile_inputs(TRAIN) == read_routing_profile_inputs(ROOT/'prefill_train.json')
assert read_routing_profile_inputs(HELDOUT) != read_routing_profile_inputs(ROOT/'prefill_heldout.json')
previous = json.loads((ROOT/'selection_dry_runs01.json').read_text())['commands']
async def run(command):
    argv = list(command['invocation'])
    argv[argv.index('--routing_input_file')+1] = str(HELDOUT)
    environment = dict(os.environ, PYTHONPATH=command['cwd'], PYTHONDONTWRITEBYTECODE='1', TMPDIR='/data/ycfeng/tmp')
    label = command['label']+'_final08'
    started = datetime.now(timezone.utc).isoformat()
    child = await asyncio.create_subprocess_exec(*argv, cwd=command['cwd'], env=environment,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    raw, _ = await child.communicate()
    text = raw.decode()
    (ROOT/(label+'.log')).write_text(text)
    assert child.returncode == 0, text
    result = json.loads(text)
    assert result['routing_plan']['num_cells'] == 144, result.keys()
    return dict(label=label,invocation=argv,cwd=command['cwd'],
        environment={name:environment[name] for name in ('PYTHONPATH','PYTHONDONTWRITEBYTECODE','TMPDIR')},
        started_at_utc=started,finished_at_utc=datetime.now(timezone.utc).isoformat(),exit_code=child.returncode,
        planned_cells=result['routing_plan']['num_cells'])
async def main():
    commands = await asyncio.gather(*(run(command) for command in previous if command['label'].startswith('heldout_')))
    result = dict(status='PASS',purpose='FINAL_AFFECTED_HELDOUT_DRY_RUNS_ONLY',commands=commands,
        train_inputs_identical_to_previous=True,heldout_inputs_changed=True,
        planned_cells=sum(command['planned_cells'] for command in commands),
        new_native_measurements=False,canonical_position_schedule_coverage=False,price_publication=False,
        input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (TRAIN,HELDOUT)},python=sys.version)
    (ROOT/'dry_runs_final08.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='commands'},indent=2))
asyncio.run(main())
