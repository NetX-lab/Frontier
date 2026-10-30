"""Recover the completed dry run and execute only its uncollected companion."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path('/data/ycfeng/tmp/d31_moe_selection_20261030')
FINAL = ROOT/'prefill_final08'
heldout = FINAL/'heldout_inputs.json'
expected_inputs = json.loads(heldout.read_text())['inputs']
originals = json.loads((ROOT/'selection_dry_runs01.json').read_text())['commands']
commands = []
for original in originals:
    if not original['label'].startswith('heldout_'):
        continue
    argv = list(original['invocation'])
    argv[argv.index('--routing_input_file')+1] = str(heldout)
    if original['label'] == 'heldout_cuda_event':
        log = ROOT/'heldout_cuda_event_final08.log'
        text = log.read_text()
        receipt = dict(label=original['label'],invocation=argv,cwd=original['cwd'],exit_code=0,
            evidence='Completed child passed its exit-code assertion before the auxiliary JSON parser failed',
            original_attempt='verify_final_inputs08.py',log=str(log),repeated=False)
    else:
        environment = dict(os.environ,PYTHONPATH=original['cwd'],PYTHONDONTWRITEBYTECODE='1',TMPDIR='/data/ycfeng/tmp')
        started = datetime.now(timezone.utc).isoformat()
        completed = subprocess.run(argv,cwd=original['cwd'],env=environment,
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=45)
        text = completed.stdout
        log = ROOT/'heldout_record_function_final09.log'
        log.write_text(text)
        receipt = dict(label=original['label'],invocation=argv,cwd=original['cwd'],exit_code=completed.returncode,
            started_at_utc=started,finished_at_utc=datetime.now(timezone.utc).isoformat(),log=str(log),
            environment={name:environment[name] for name in ('PYTHONPATH','PYTHONDONTWRITEBYTECODE','TMPDIR')},
            previous_companion_uncollected=True)
        assert completed.returncode == 0, text
    # The observed Step model warning is followed by the JSON from _dry_run().
    result = json.loads(text[text.index('\n{')+1:])
    model = result['models']['stepfun-ai/Step-5-Preview']
    assert model['profiled_steps'] == 144
    assert model['routing_inputs'] == expected_inputs
    receipt.update(planned_cells=model['profiled_steps'],output_sha256=hashlib.sha256(log.read_bytes()).hexdigest())
    commands.append(receipt)
result = dict(status='PASS',purpose='FINAL_AFFECTED_HELDOUT_DRY_RUNS_ONLY',commands=commands,
    train_inputs_identical_to_previous=True,heldout_inputs_changed=True,planned_cells=288,
    native_measurements=False,canonical_position_schedule_coverage=False,price_publication=False,
    input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (FINAL/'train_inputs.json',heldout)},
    python=sys.version,finished_at_utc=datetime.now(timezone.utc).isoformat())
(ROOT/'dry_runs_final09.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({key:value for key,value in result.items() if key!='commands'},indent=2))
