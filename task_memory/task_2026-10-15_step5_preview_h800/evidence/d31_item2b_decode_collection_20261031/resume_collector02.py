"""Resume the sole collector after its observed large-file transfer timeout."""
from datetime import datetime, timezone
from pathlib import Path
import json, os, signal, subprocess, sys, time
root = Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01')
old_pid = 1468449
old_proc = Path('/proc') / str(old_pid)
assert str(root / 'collect_completed01.py').encode() in (old_proc / 'cmdline').read_bytes()
start_ticks = (old_proc / 'stat').read_text().split()[21]
run_id = 'item2b_h20064_decode_kernel_only_20261030_01'
deadline = time.monotonic() + 240
while time.monotonic() < deadline:
    state = json.loads((root / 'collection_state01.json').read_text())
    row = state['processed'].get(run_id, {})
    if row.get('status') == 'COLLECTION_FAILED_UNVERIFIED':
        assert row['error'].startswith('TimeoutExpired:'), row
        break
    time.sleep(5)
else:
    raise RuntimeError('Original timeout not observed; no process was stopped')
assert (old_proc / 'stat').read_text().split()[21] == start_ticks
children = subprocess.run(['ps', '--ppid', str(old_pid), '-o', 'pid='], capture_output=True, text=True)
assert children.returncode in (0, 1) and not children.stdout.strip(), 'Original collector still has work in progress'
receipt = {'observed_at_utc': datetime.now(timezone.utc).isoformat(), 'original_collector_pid': old_pid,
 'original_collector_start_ticks': start_ticks, 'original_state': state,
 'recovery': 'Resume exact CSV bytes with rsync zstd append-verify and final SHA256/row validation',
 'completed_packages_repeated': 0, 'gpu_control_operations': 0, 'support_consumer_replaced': False,
 'collector_script': str(root / 'collect_completed02.py')}
path = root / 'collector_transport_recovery02.json'
with path.open('x') as stream:
    json.dump(receipt, stream, indent=2); stream.write('\n')
os.kill(old_pid, signal.SIGTERM)
for _ in range(100):
    if not old_proc.exists():
        break
    time.sleep(.1)
else:
    raise RuntimeError('Original collector did not exit; no replacement started')
receipt.update(original_collector_stopped=True, replacement_pid=os.getpid())
path.write_text(json.dumps(receipt, indent=2) + '\n')
print('ORIGINAL_TRANSFER_TIMEOUT_CAPTURED; RESUMING_SINGLE_COLLECTOR', flush=True)
os.execv(sys.executable, [sys.executable, '-u', '-B', str(root / 'collect_completed02.py')])
