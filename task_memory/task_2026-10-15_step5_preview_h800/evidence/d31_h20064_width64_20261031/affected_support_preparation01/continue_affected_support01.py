"""Consume the sole width64 analysis once; preserve every failed prerequisite."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
RUN_ID = 'item2b_h20064_decode_width64_20261031_01'
RUN = ROOT / 'results' / RUN_ID
REPO = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-role-inputs-20261031')
ENTRY = ROOT / 'check_affected_support01.py'
STATE = ROOT / 'affected_support_state01.json'
stamp = lambda: datetime.now(timezone.utc).isoformat()
assert not STATE.exists(), 'Inspect the original consumer receipt instead of starting another consumer'
state = dict(status='WAITING_FOR_ORIGINAL_ANALYSIS', started_at_utc=stamp(),
             consumer_pid=os.getpid(), price_publication=False, routing_switch=False)
STATE.write_text(json.dumps(state, indent=2) + '\n')
while True:
    collected = json.loads((ROOT / 'collection_state01.json').read_text())['processed']
    if RUN_ID in collected:
        result = collected[RUN_ID]
        break
    time.sleep(30)
if result['status'] != 'ANALYSIS_COMPLETE':
    state.update(status='PREREQUISITE_UNVERIFIED', collection=result, finished_at_utc=stamp())
    STATE.write_text(json.dumps(state, indent=2) + '\n')
    print(json.dumps(state), flush=True)
    sys.exit(1)
parts = json.loads((RUN / 'analysis01/summary.json').read_text())['partitions']
experts = [part for part in parts if part['operator'] == 'moe_grouped_gemm']
if len(experts) != 2 or not all(part['fitted'] for part in experts):
    state.update(status='GROUPED_PARTITION_UNVERIFIED', grouped_partitions=experts,
                 finished_at_utc=stamp())
    STATE.write_text(json.dumps(state, indent=2) + '\n')
    print('GROUPED_PARTITION_UNVERIFIED; no partial support replay or refit', flush=True)
    sys.exit(1)
command = ['timeout', '7200s', sys.executable, '-u', '-B', str(ENTRY)]
state.update(status='CHECKING_AFFECTED_SUPPORT', command=command, cwd=str(REPO),
             entry_sha256=hashlib.sha256(ENTRY.read_bytes()).hexdigest(), support_started_at_utc=stamp())
STATE.write_text(json.dumps(state, indent=2) + '\n')
with (ROOT / 'affected_support01.log').open('x') as log:
    child = subprocess.Popen(command, cwd=REPO, env=os.environ.copy(), stdout=log, stderr=subprocess.STDOUT)
    state['support_pid'] = child.pid
    STATE.write_text(json.dumps(state, indent=2) + '\n')
    print('SUPPORT_STARTED', child.pid, flush=True)
    code = child.wait()
state.update(status='SUPPORT_COMPLETE' if code == 0 else 'SUPPORT_UNVERIFIED',
             exit_code=code, finished_at_utc=stamp())
STATE.write_text(json.dumps(state, indent=2) + '\n')
print(json.dumps(state), flush=True)
