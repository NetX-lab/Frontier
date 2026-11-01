"""Compare rebuilt heldout outcomes and exact-cache reuse with completed baselines."""
import csv
import hashlib
import json
from pathlib import Path
import pickle

NEW = Path('/data/ycfeng/tmp/d31_11b_rebuild_20261101_01')
EVIDENCE = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_11b_rebuild_20261101_01')


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def key(row):
    return tuple(row[name] for name in ('method', 'operator', 'native_binding', 'gathered_physical_rows',
                                       'moe_input_id', 'moe_layer_ids', 'moe_frame_scope', 'moe_source_lane_id', 'moe_ep_rank'))


def predictions(path):
    with path.open(newline='') as stream:
        return {key(row): row for row in csv.DictReader(stream)}


def main():
    records = []
    policy = json.loads((NEW / 'analysis_verification01.json').read_text())['quality_policy']
    for old in json.loads((NEW / 'baseline01.json').read_text()):
        old_summary = Path(old['summary'])
        assert digest(old_summary) == old['summary_sha256']
        output = NEW / 'models01' / old['case'] / old['role'].lower() / 'KERNEL_ONLY'
        summary = json.loads((output / 'summary.json').read_text())
        assert summary['status'] == 'COMPLETE' and summary['quality_policy'] == policy
        assert all(part['fitted'] for part in summary['partitions'])
        assert summary['heldout_rows_promoted'] == 0 and summary['unpaired_heldout_rows'] == 0
        assert summary['count_mismatches'] == 0
        before = predictions(old_summary.parent / 'heldout_predictions.csv')
        after = predictions(output / 'heldout_predictions.csv')
        assert before.keys() == after.keys() and len(after) == summary['heldout_rows'] == old['heldout_rows']
        for identity, row in before.items():
            new = after[identity]
            for field in ('actual_ms', 'actual_kernel_count'):
                assert float(row[field]) == float(new[field]), (old['case'], old['role'], identity, field)
        selected_cache = output / 'KERNEL_ONLY/cache'
        prior_cache = Path(old['seed_cache'])
        exact_prior = []
        for part in summary['partitions']:
            path, = selected_cache.glob('*_' + part['model_hash'] + '.pkl')
            with path.open('rb') as stream:
                model = pickle.load(stream)
            count = model._frontier_kernel_count_model
            count_path = selected_cache / (count._frontier_cache_model_name + '_' + count._frontier_model_hash + '.pkl')
            duration_prior, count_prior = prior_cache / path.name, prior_cache / count_path.name
            duration_reused = duration_prior.exists() and digest(duration_prior) == digest(path)
            count_reused = count_prior.exists() and digest(count_prior) == digest(count_path)
            exact_prior.append(dict(operator=part['operator'], layer=part['moe_layer_ids'],
                                    width=part['gathered_physical_rows'], model_hash=part['model_hash'],
                                    reused_exact_cache=part['reused_exact_cache'],
                                    duration_matches_prior_bytes=duration_reused, count_matches_prior_bytes=count_reused))
            del model, count
        record = dict(case=old['case'], role=old['role'], status='PASS', summary=str(output / 'summary.json'),
                      partitions=len(summary['partitions']), fitted_partitions=sum(p['fitted'] for p in summary['partitions']),
                      exact_cache_partitions=sum(p['reused_exact_cache'] for p in summary['partitions']),
                      exact_prior_cache_duration_and_count_partitions=sum(p['duration_matches_prior_bytes'] and p['count_matches_prior_bytes'] for p in exact_prior),
                      prior_cache=str(prior_cache), cache_partitions=exact_prior,
                      heldout_rows=summary['heldout_rows'], old_qualified_heldout_rows=old['qualified_heldout_rows'],
                      new_qualified_heldout_rows=summary['qualified_heldout_rows'],
                      old_supported_qualified_heldout_rows=old['supported_qualified_heldout_rows'],
                      new_supported_qualified_heldout_rows=summary['supported_qualified_heldout_rows'],
                      old_maximum_qualified_relative_error=old['maximum_qualified_relative_error'],
                      new_maximum_qualified_relative_error=summary['maximum_qualified_relative_error'],
                      maximum_all_supported_relative_error=max((float(row['relative_error']) for row in after.values()
                                                                  if row['domain_membership'] == 'inside'), default=None),
                      rejected_or_unavailable_heldout_rows=sum(row['domain_membership'] != 'inside' for row in after.values()),
                      unpaired_heldout_rows=0, count_mismatches=0, actual_fields_unchanged=True,
                      heldout_rows_promoted=0)
        records.append(record)
    result = dict(status='PASS', fits=records, quality_policy=policy, preserved_heldout_rows=sum(row['heldout_rows'] for row in records),
                  note='Qualified maximum compares each policy-admitted population; the population can expand. No runtime/G/E claim.')
    for path in (NEW / 'fit_verification01.json', EVIDENCE / 'fit_verification01.json'):
        with path.open('x') as stream:
            json.dump(result, stream, indent=2)
            stream.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'fits'}, indent=2))
    for row in records:
        print(json.dumps({k: v for k, v in row.items() if k != 'cache_partitions'}, indent=2))


if __name__ == '__main__':
    main()
