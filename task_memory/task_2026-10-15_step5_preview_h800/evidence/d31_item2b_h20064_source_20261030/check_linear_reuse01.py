"""Check H20064 local linear shapes against the two existing L2 stage plans."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

REPO = Path('/data/ycfeng/Frontier/.worktrees/step5-preview')
ROOT = Path('/data/ycfeng/tmp/d31_h20064_supplement_20261030_01')
INVENTORY = Path('/data/ycfeng/tmp/d31_inventory_20261030/h200_64_source02')
summary = json.loads((INVENTORY / 'inventory_summary.json').read_text())
assert summary['status'] == 'PASS' and summary['forwards'] == 4512
metrics = summary['request_metrics']
assert (metrics['formal_requests'], metrics['total_tokens'], metrics['output_tokens']) == (128, 917504, 131072)
reuse = []
for role in ('PREFILL', 'DECODE'):
    required = {width for row in summary['widths'] if row['role'] == role for width in row['source_physical_rows']}
    stage = Path('/data/ycfeng/tmp/d31_l2_linear_20261030_01') / role.lower() / 'stage'
    manifest = json.loads((stage / 'manifest.json').read_text())
    methods = []
    for command in manifest['producer_commands']:
        argv = command['arguments']
        start = argv.index('--num_tokens_list') + 1
        end = next(i for i in range(start, len(argv)) if argv[i].startswith('--'))
        tokens = {int(value) for value in argv[start:end]}
        assert required <= tokens
        for option in ('--attn_tp', '--ffn_tp'):
            assert argv[argv.index(option) + 1] == '8'
        assert argv[argv.index('--moe_tp') + 1] == '1'
        methods.append({'method': command['method'], 'planned_widths': sorted(tokens),
                        'missing_widths': sorted(required - tokens)})
    reuse.append({'role': role, 'h20064_required_local_widths': sorted(required),
        'existing_l2_stage': str(stage),
        'manifest_sha256': hashlib.sha256((stage / 'manifest.json').read_bytes()).hexdigest(),
        'methods': methods, 'shape_coverage': 'PASS', 'native_timing_verified': False,
        'admitted': False, 'new_l2_stage_required_for_h20064_shapes': False})
result = {'recorded_at_utc': datetime.now(timezone.utc).isoformat(), 'status': 'PASS',
    'purpose': 'ACTUAL_H20064_LINEAR_SHAPE_REUSE_ONLY', 'source_summary': str(INVENTORY / 'inventory_summary.json'),
    'source_sha256': hashlib.sha256((INVENTORY / 'inventory_summary.json').read_bytes()).hexdigest(),
    'roles': reuse, 'new_gpu_operations': 0, 'new_dry_runs': 0, 'native_timing_verified': False}
(ROOT / 'linear_shape_reuse01.json').write_text(json.dumps(result, indent=2) + '\n')
state = json.loads((ROOT / 'continuation_state.json').read_text())
pids = subprocess.check_output(['pgrep', '-f',
    '^/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -u -B '
    '/data/ycfeng/tmp/d31_h20064_supplement_20261030_01/run_actual_supplements01.py$'], text=True).splitlines()
assert len(pids) == 1
receipt = {'recorded_at_utc': datetime.now(timezone.utc).isoformat(), 'tool_session': 90070, 'pid': int(pids[0]),
    'command': ['timeout', '7200s', '/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python',
                '-u', '-B', str(ROOT / 'run_actual_supplements01.py')],
    'cwd': str(REPO), 'ulimit_v_kib': 25165824, 'log': str(ROOT / 'run_actual_supplements01.log'),
    'state': state['state'], 'original_coverage_collector_pid': 2759170,
    'coverage_repeated': False, 'source_restarted': False, 'platform_operations': 0}
(ROOT / 'launch_receipt01.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps({'linear_shape_reuse': 'PASS', 'roles': [{key: row[key] for key in (
    'role', 'h20064_required_local_widths', 'new_l2_stage_required_for_h20064_shapes')} for row in reuse],
    'continuation_pid': int(pids[0]), 'state': state['state'], 'platform_operations': 0}))
