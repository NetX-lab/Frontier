from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
import csv, hashlib, json, shutil
repo = Path('/data/ycfeng/Frontier/.worktrees/step5-preview')
task = repo / 'task_memory/task_2026-10-15_step5_preview_h800'
evidence = task / 'evidence/d31_item2b_h20064_source_followup_20261031'
root = Path('/data/ycfeng/tmp/d31_h20064_source_followup_submit_20261031_01')
oldroot = Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01')
new = root / 'results/item2b_h20064_prefill_cuda_event_source_followup_20261031_01/analysis01'
old = oldroot / 'results/item2b_h20064_prefill_cuda_event_20261030_01/analysis01'
def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))
def stats(path):
    observations = read_csv(path / 'observations.csv')
    heldout = read_csv(path / 'heldout_predictions.csv')
    qualified = [r for r in heldout if r['observation_admitted'] == 'True' and r['predicted_ms']]
    result = {
        'observations': len(observations),
        'quality_passes': sum(r['admitted'] == 'True' for r in observations),
        'by_split': {s: {'observations': sum(r['split'] == s for r in observations),
                         'quality_passes': sum(r['split'] == s and r['admitted'] == 'True' for r in observations)}
                     for s in ('train', 'heldout')},
        'heldout_queries': len(heldout),
        'heldout_supported': sum(bool(r['predicted_ms']) for r in heldout),
        'heldout_supported_and_quality_passes': len(qualified),
        'kernel_count_mismatches': sum(bool(r['kernel_count_absolute_error']) and float(r['kernel_count_absolute_error']) != 0 for r in heldout),
        'worst_qualified_row': max(qualified, key=lambda r: float(r['relative_error'])) if qualified else None,
        'rejected_training': [r for r in observations if r['split'] == 'train' and r['admitted'] != 'True'],
        'rejection_reasons': dict(Counter(r['reasons'] for r in observations if r['admitted'] != 'True')),
    }
    return result
result = {'queried_at_utc': datetime.now(timezone.utc).isoformat(),
          'read_only_derivation': True, 'new': stats(new), 'original': stats(old),
          'comparison_limit': 'Independent profile generations; qualified populations differ. This is not a paired accuracy improvement test.',
          'support': json.loads((root / 'h200_64_prefill_support03/summary.json').read_text()),
          'missing_queries': json.loads((root / 'h200_64_prefill_support03/missing_queries.json').read_text()),
          'price_publication': False, 'routing_switch': False, 'new_clean_ge_results': False}
(result['support']).pop('models')
(evidence / 'numerical_comparison01.json').write_text(json.dumps(result, indent=2) + '\n')
files = {'analysis_summary01.json': new / 'summary.json',
         'analysis_observations01.csv': new / 'observations.csv',
         'heldout_predictions01.csv': new / 'heldout_predictions.csv',
         'paired_counts01.json': new / 'paired_counts.json',
         'support_summary03.json': root / 'h200_64_prefill_support03/summary.json',
         'support_missing_queries03.json': root / 'h200_64_prefill_support03/missing_queries.json',
         'collection_state01.json': root / 'collection_state01.json',
         'submission_state01.json': root / 'submission_state01.json',
         'collection.json': root / 'results/item2b_h20064_prefill_cuda_event_source_followup_20261031_01/collection.json'}
for name, path in files.items():
    shutil.copy2(path, evidence / name)
shutil.copy2(Path(__file__), evidence / 'read_results01.py')
for label in ('new', 'original'):
    s = result[label]
    print(label, {k: v for k, v in s.items() if k not in ('worst_qualified_row', 'rejected_training')})
    print('worst', s['worst_qualified_row'])
    print('rejected_train', s['rejected_training'])
print('support', {k:v for k,v in result['support'].items() if k!='paired_source_initialization'})
