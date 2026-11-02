"""Verify a completed D31.12 ge08 balanced run and preserve its comparison evidence.

Usage: verify_ge08.py <h200_32|h200_64>
"""
import csv
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys
from datetime import datetime, timezone

source = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify')
source_commit = '604385e0447c5d8bbe177ca941439f8b5b8b9a93'
sys.path.insert(0, str(source))
spec = importlib.util.spec_from_file_location('frontier_workload', source / 'tests/integration/step5_pd/frontier_workload.py')
workload = importlib.util.module_from_spec(spec)
spec.loader.exec_module(workload)
task = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800')
case = sys.argv[1]
output = Path('/data/ycfeng/tmp/d31_ge08') / case
previous = Path('/data/ycfeng/tmp/d31_e05_run') / f'{case}_w01_q2'
archive = task / 'evidence/d31_12_routing_estimate_20261102/ge08' / f'{case}_results_20261102'
archive.mkdir()
summary = json.loads((output / 'frontier_summary.json').read_text())
assert summary['returncode'] == 0
assert int(output.with_suffix('.exit').read_text()) == 0
assert summary['commit'] == source_commit
trace = source / 'data/processed_traces/canonical_fixed_6144_1024_req128_qps1/trace.csv'
[csv_path] = list((output / 'metrics').rglob('request_metrics.csv'))
with csv_path.open() as stream:
    rows = list(csv.DictReader(stream))
assert len(rows) == 128
assert sorted(int(row['Request Id']) for row in rows) == list(range(128))
for row in rows:
    assert int(row['request_num_prefill_tokens']) == 6144
    assert int(row['request_num_decode_tokens']) == 1024
    for field in ('client_ttft', 'request_e2e_time', 'ttft', 'tpot', 'transfer_kv_cache_request_start_ts', 'transfer_kv_cache_request_end_ts'):
        assert math.isfinite(float(row[field])), (row['Request Id'], field)
    assert 0 <= float(row['ttft']) <= float(row['client_ttft']) <= float(row['request_e2e_time'])
    assert 0 <= float(row['transfer_kv_cache_request_start_ts']) <= float(row['transfer_kv_cache_request_end_ts'])
rebuilt = workload.summarize(csv_path.parent, trace)
assert rebuilt == summary['metrics']
reference = task / 'evidence' / ('d31_h200_32_sweep03_native_metrics.json' if case == 'h200_32' else 'd31_h200_64_sweep02_native_metrics.json')
native = json.loads(reference.read_text())
checks = {}
for gate in (0.3, 0.1):
    actual = json.loads((output / f'compare_gate_{gate}.json').read_text())
    assert actual == workload.compare(rebuilt, native, gate)
    expected_rc = 0 if actual['status'] == 'PASS' else 1
    assert int((output / f'compare_gate_{gate}.rc').read_text()) == expected_rc
    checks[str(gate)] = dict(status=actual['status'], passed=sum(row['status'] == 'PASS' for row in actual['rows']), rows=len(actual['rows']), returncode=expected_rc)
    for ext in ('json', 'log', 'rc'):
        shutil.copy2(output / f'compare_gate_{gate}.{ext}', archive)
for name in ('frontier_summary.json', 'command.json'):
    shutil.copy2(output / name, archive)
shutil.copy2(csv_path, archive)
shutil.copy2(output.with_suffix('.exit'), archive / 'wrapper.exit')
old = {row['metric']: row for row in json.loads((previous / 'compare_gate30.json').read_text())['rows']}
new = {row['metric']: row for row in json.loads((output / 'compare_gate_0.1.json').read_text())['rows']}
versus_w01_q2 = {metric: dict(native=row['native'], w01_q2=old[metric]['frontier'], ge08=row['frontier'],
                              w01_q2_rel=old[metric]['rel_error'], ge08_rel=row['rel_error'], ge08_status_10pct=row['status'])
                 for metric, row in new.items()}
receipt = dict(observed_at=datetime.now(timezone.utc).isoformat(), python=sys.version, case=case, output=str(output),
               reference=str(reference), source_commit=summary['commit'], request_count=len(rows), exact_ids_0_to_127=True,
               all_token_counts_6144_1024=True, finite_time_fields=True, ordered_time_intervals=True,
               summary_exact_rebuild=True, comparisons_exact_rebuild=True, wall_s=summary['wall_s'], gates=checks,
               versus_w01_q2=versus_w01_q2)
(archive / 'verification.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
