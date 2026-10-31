"""Summarize completed original fits without training or querying support again."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import argparse
import csv
import json
import math

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--case', choices=('h200_32', 'h200_64'), required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
root = Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01/results')
run = root / f'item2b_{args.case.replace("_", "")}_decode_kernel_only_20261030_01'
receipt = json.loads((run / 'collection.json').read_text())
assert receipt['status'] == 'ANALYSIS_COMPLETE' and receipt['analysis_exit_code'] == 0
assert receipt['platform_status']['phase'] == 'Succeeded'
assert receipt['creator'] == 'i-fengyicheng'
analysis = run / 'analysis01'
summary = json.loads((analysis / 'summary.json').read_text())
for record in receipt['files']:
    assert summary['input_csv_sha256'][record['path']] == record['sha256']
    assert record['rows'] == record['expected_rows']

def rows(name):
    with (analysis / name).open(newline='') as stream:
        return list(csv.DictReader(stream))

observations = rows('observations.csv')
predictions = rows('heldout_predictions.csv')
assert len(observations) == summary['observations']
assert len(predictions) == summary['heldout_predictions']
assert sum(r['admitted'] == 'True' for r in observations) == summary['admitted_observations']
qualified = []
supported = []
for row in predictions:
    if row['domain_membership'] != 'inside':
        assert not row.get('predicted_ms')
        continue
    supported.append(row)
    for actual, predicted, absolute, relative in (
        ('actual_ms', 'predicted_ms', 'absolute_error_ms', 'relative_error'),
        ('actual_kernel_count', 'predicted_kernel_count', 'kernel_count_absolute_error', 'kernel_count_relative_error'),
    ):
        a, p = float(row[actual]), float(row[predicted])
        assert math.isfinite(a) and math.isfinite(p)
        difference = abs(p - a)
        assert math.isclose(float(row[absolute]), difference, rel_tol=1e-9, abs_tol=1e-12)
        if a == 0:
            assert not row[relative]
        else:
            assert math.isclose(float(row[relative]), difference / abs(a), rel_tol=1e-9, abs_tol=1e-12)
    if row['observation_admitted'] == 'True':
        assert float(row['observation_cv']) <= 0.05
        qualified.append(row)
assert len(supported) == summary['heldout_inside']
fields = ('method', 'operator', 'moe_input_id', 'moe_layer_ids', 'gathered_physical_rows',
          'moe_frame_scope', 'moe_source_lane_id', 'moe_ep_rank', 'domain_membership',
          'observation_admitted', 'observation_cv', 'launch_kind', 'exact_feature_lookup',
          'exact_ordered_counts', 'actual_ms', 'predicted_ms', 'absolute_error_ms', 'relative_error',
          'actual_kernel_count', 'predicted_kernel_count', 'kernel_count_absolute_error')
def compact(row):
    return {key: row[key] for key in fields if key in row}

def population(group):
    return {'count': len(group),
            'max_relative_error': max((float(r['relative_error']) for r in group), default=None),
            'kernel_count_mismatches': sum(float(r['kernel_count_absolute_error']) != 0 for r in group),
            'worst': compact(max(group, key=lambda r: float(r['relative_error']))) if group else None}
groups = defaultdict(list)
for row in qualified:
    groups[(row['operator'], row['moe_layer_ids'])].append(row)
result = {'queried_at_utc': datetime.now(timezone.utc).isoformat(), 'case': args.case,
          'collection_receipt': str(run / 'collection.json'), 'analysis_directory': str(analysis),
          'analysis_command': receipt['analysis_command'], 'analysis_cwd': receipt['analysis_cwd'],
          'raw_files': receipt['files'], 'fit_partitions': len(summary['partitions']),
          'fitted_partitions': sum(p['fitted'] for p in summary['partitions']),
          'failed_partitions': [p for p in summary['partitions'] if not p['fitted']],
          'quality': {split: {'observations': sum(r['split'] == split for r in observations),
                             'admitted': sum(r['split'] == split and r['admitted'] == 'True' for r in observations)}
                      for split in ('train', 'heldout')},
          'heldout_total': len(predictions), 'domain_counts': dict(Counter(r['domain_membership'] for r in predictions)),
          'supported': population(supported), 'qualified_supported': population(qualified),
          'qualified_by_operator': [{'operator': op, 'layers': layer, **population(group)} for (op, layer), group in sorted(groups.items())],
          'qualified_nonexact_counts': [compact(r) for r in qualified if r['exact_ordered_counts'] == 'False'],
          'qualified_estimated_active': [compact(r) for r in qualified if r['launch_kind'] == 'active' and r['exact_feature_lookup'] == 'False'],
          'unsupported_reasons': dict(Counter(r['prediction_error'] for r in predictions if r['domain_membership'] != 'inside')),
          'arithmetic_check': 'PASS', 'paired_count_check': summary['paired_count_check'],
          'paired_input_check': summary['heldout_pair_check'],
          'models_refitted': False, 'support_requeried': False, 'price_publication': False,
          'routing_switch': False, 'new_clean_ge_result': False}
with args.output.open('x') as stream:
    json.dump(result, stream, indent=2, allow_nan=False)
    stream.write('\n')
print(json.dumps({k: result[k] for k in ('case', 'fit_partitions', 'fitted_partitions', 'quality', 'heldout_total', 'domain_counts', 'arithmetic_check')}, indent=2))
print('qualified', json.dumps(result['qualified_supported']))
