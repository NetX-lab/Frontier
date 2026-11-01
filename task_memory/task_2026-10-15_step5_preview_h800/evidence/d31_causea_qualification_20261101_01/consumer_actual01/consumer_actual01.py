"""Verify new consumer code on isolated copies of completed native KO exports."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


repo = Path('/data/ycfeng/Frontier/.worktrees/step5-preview')
source_root = Path('/data/ycfeng/tmp/d31_11b_rebuild_20261101_01/qualified_inputs01')
output = Path(__file__).resolve().parent / 'consumer_actual01'
output.mkdir(exist_ok=False)
entry = repo / 'task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_qualified_moe_inputs_20261031/verify_consumer01.py'
result = dict(status='RUNNING', started_at_utc=datetime.now(timezone.utc).isoformat(),
              commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
              source_dirty=True, entry_sha256=hashlib.sha256(entry.read_bytes()).hexdigest(), cases=[])
for case, expected in (('h200_32', 36), ('h200_64', 72)):
    source = source_root / case / 'prefill/moe_kernel_only.csv.gz'
    source_receipt = source.with_suffix('.receipt.json')
    original_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    original_receipt_hash = hashlib.sha256(source_receipt.read_bytes()).hexdigest()
    directory = output / case
    directory.mkdir()
    target = directory / source.name
    shutil.copyfile(source, target)
    receipt = json.loads(source_receipt.read_text())
    receipt['target'] = str(target)
    target.with_suffix('.receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    command = [sys.executable, '-B', str(entry), str(target)]
    record = dict(case=case, command=command, cwd=str(repo), input=str(source),
                  original_sha256=original_hash, original_receipt_sha256=original_receipt_hash,
                  expected_frames=expected, started_at_utc=datetime.now(timezone.utc).isoformat())
    with (directory / 'consumer.log').open('w') as log:
        completed = subprocess.run(command, cwd=repo, stdout=log, stderr=subprocess.STDOUT, timeout=120)
    record.update(exit_code=completed.returncode, finished_at_utc=datetime.now(timezone.utc).isoformat())
    result['cases'].append(record)
    (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    if completed.returncode:
        raise RuntimeError(f'Consumer failed for {case}; inspect {directory / "consumer.log"}')
    consumer = json.loads(target.with_suffix('.consumer.json').read_text())
    assert consumer['status'] == 'PASS' and consumer['physical_frames'] == expected
    assert consumer['heldout_rows_promoted'] == 0 and not consumer['models_refitted']
    assert all(part['duration_target'].endswith('.median') and not part['source_duration_statistics']
               for part in consumer['partitions'])
    assert all(row['duration_statistic'] == 'median' and row['admitted'] == row['raw_admitted']
               for part in consumer['partitions'] for row in part['quality'])
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original_hash
    assert hashlib.sha256(source_receipt.read_bytes()).hexdigest() == original_receipt_hash
    record.update(status='PASS', frames=consumer['physical_frames'],
                  observations=consumer['applicable_observations'],
                  single_kernel_std_observations=consumer['single_kernel_std_observations'],
                  original_files_unchanged=True)
    print(json.dumps(record), flush=True)
result.update(status='PASS', finished_at_utc=datetime.now(timezone.utc).isoformat(),
              scope='Consumer-only native KERNEL_ONLY validation; no new device prices or runtime coverage')
(output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
