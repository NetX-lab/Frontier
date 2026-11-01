"""Audit rebuilt verdicts against exact local raw statistics and old verdicts."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

NEW = Path('/data/ycfeng/tmp/d31_11b_rebuild_20261101_01')
EVIDENCE = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_11b_rebuild_20261101_01')
POLICY = dict(max_cv=0.05, single_kernel_median_ms=0.010, single_kernel_max_std_ms=0.001)
csv.field_size_limit(sys.maxsize)


def read(path):
    return json.loads(path.read_text())


def cell(row):
    return (row['moe_input_id'], row['moe_layer_ids'], row['moe_frame_scope'],
            int(float(row['moe_source_lane_id'])), int(float(row['moe_ep_rank'])) if row['moe_ep_rank'] else None)


def observation_key(row):
    return (row['split'], row['operator'], *cell(row))


def main():
    records, selected_counts = [], Counter()
    selected_partitions, replaced_partitions, selected_heldout = set(), set(), 0
    for generation in read(NEW / 'preflight01.json')['generations']:
        name = generation['generation']
        root = NEW / 'results' / name
        collection = read(root / 'collection.json')
        assert collection['status'] == 'ANALYSIS_COMPLETE' and collection['analysis_exit_code'] == 0
        summary = read(root / 'analysis01/summary.json')
        assert summary['quality_policy'] == POLICY and summary['measurement_methods'] == ['KERNEL_ONLY']
        assert all(part['fitted'] for part in summary['partitions'])
        old_collection = read(Path(generation['prior_collection']))
        old_analysis = Path(old_collection['analysis_summary']).parent
        with (old_analysis / 'observations.csv').open(newline='') as stream:
            old_rows = {observation_key(row): row for row in csv.DictReader(stream)}
        with (root / 'analysis01/observations.csv').open(newline='') as stream:
            new_rows = {observation_key(row): row for row in csv.DictReader(stream)}
        assert old_rows.keys() == new_rows.keys()
        branch = {key: row for key, row in new_rows.items() if row['admission'] == 'single_kernel_std'}
        counts = Counter()
        for key, row in new_rows.items():
            assert row['method'] == 'KERNEL_ONLY'
            assert float(row['samples']) == 20
            assert row['admitted'] in ('True', 'False')
            if old_rows[key]['admitted'] == 'True':
                assert row['admitted'] == 'True'
            if row['admission'] == 'single_kernel_std':
                assert row['admitted'] == 'True' and old_rows[key]['admitted'] == 'False'
                assert float(row['actual_kernel_count']) == 1
                assert float(row['actual_ms']) < 0.010 and float(row['actual_std_ms']) <= 0.001
                assert float(row['cv']) > 0.05
                counts[row['split'] + '_single_kernel_std'] += 1
                counts[row['split'] + '_' + row['operator']] += 1
            if row['admitted'] == 'False':
                counts[row['split'] + '_rejected'] += 1
        exact_verified = set()
        for source in collection['files']:
            split = 'train' if '/train/moe/' in source['path'] else 'heldout'
            for row in csv.DictReader(Path(source['path']).open(newline='')):
                for operator in ('moe_gating_linear', 'moe_gating_routing_topk', 'moe_input_quantize', 'moe_grouped_gemm'):
                    key = (split, operator, *cell(row))
                    if key not in branch:
                        continue
                    prefix = 'time_stats.' + operator + '.'
                    observed = branch[key]
                    for raw_field, observation_field in (
                            ('median', 'actual_ms'), ('mean', 'actual_mean_ms'), ('std', 'actual_std_ms'),
                            ('kernel_count', 'actual_kernel_count'), ('count', 'samples')):
                        assert float(row[prefix + raw_field]) == float(observed[observation_field]), (name, key, raw_field)
                    assert float(row[prefix + 'kernel_count']) == 1
                    assert float(row[prefix + 'median']) < 0.010 and float(row[prefix + 'std']) <= 0.001
                    exact_verified.add(key)
        assert exact_verified == branch.keys()
        frames = defaultdict(list)
        for row in new_rows.values():
            if row['split'] == 'train':
                frames[cell(row)].append(row)
        retained = {key for key, rows in frames.items() if all(row['admitted'] == 'True' for row in rows)}
        records.append(dict(generation=name, case=generation['case'], role=generation['role'],
                            status='PASS', quality_policy=summary['quality_policy'], exit_code=0,
                            counts=dict(counts), exact_raw_branch_rows_verified=len(exact_verified),
                            maximum_branch_median_ms=max((float(r['actual_ms']) for r in branch.values()), default=None),
                            maximum_branch_std_ms=max((float(r['actual_std_ms']) for r in branch.values()), default=None),
                            physical_train_cells=len(frames), retained_train_cells=len(retained),
                            analysis_wall_seconds=collection['analysis_wall_seconds']))
        if generation['case'] == 'h200_64' and generation['role'] == 'DECODE':
            train = read(Path(collection['analysis_command'][collection['analysis_command'].index('--train-inputs') + 1]))['inputs']
            widths = {item['moe_input_id']: sum(frame['physical_rows'] for frame in item['source_frames']) for item in train}
            width64 = 'width64' in name
            chosen = lambda width: (width == 64) == width64
            for key, rows in frames.items():
                if chosen(widths[key[0]]):
                    selected_counts['candidate_physical_frames'] += 1
                    if key in retained:
                        selected_counts['retained_physical_frames'] += 1
                        selected_counts['retained_observations'] += len(rows)
                    else:
                        selected_counts['rejected_physical_frames'] += 1
            for part in summary['partitions']:
                key = (part['method'], part['operator'], part['moe_layer_ids'], part['gathered_physical_rows'])
                if chosen(key[3]):
                    assert key not in selected_partitions
                    selected_partitions.add(key)
                    selected_heldout += part['heldout_rows']
                else:
                    replaced_partitions.add(key)
    train_rescued = sum(row['counts'].get('train_single_kernel_std', 0) for row in records)
    assert train_rescued == 712, 'Compare the rebuilt exact population with the retained cause-B estimate'
    assert selected_counts['rejected_physical_frames'] == 0
    old_manifest = read(Path('/data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/h20064_decode_preparation01/manifest.json'))
    new_counts = dict(selected_counts, partitions=len(selected_partitions),
                      replaced_partitions=len(replaced_partitions), heldout_rows=selected_heldout, quality_policy=POLICY)
    old_counts = dict(old_manifest['counts'], partitions=len(old_manifest['partitions']),
                      replaced_partitions=len(old_manifest['replaced_partitions']),
                      heldout_rows=sum(part['heldout_rows'] for part in old_manifest['partitions']))
    count_result = dict(status='PASS', derivation='Independent grouping of rebuilt train observation verdicts; width64 substitution unchanged',
                        old=old_counts, new=new_counts)
    result = dict(status='PASS', quality_policy=POLICY, generations=records, train_single_kernel_std=train_rescued,
                  heldout_single_kernel_std=sum(row['counts'].get('heldout_single_kernel_std', 0) for row in records),
                  old_estimate=dict(kernel_only_failing_train_rows=712, certain_lower_bound=704, upper_bound=712),
                  note='The 704 lower bound belongs to the stricter 0.5-us R1 estimate; the decided 1-us R2 estimate guarantees all 712.',
                  exact_std_recomputed_from_raw=True, unchanged_old_admissions=True, heldout_rows_promoted=0)
    for path, value in ((NEW / 'analysis_verification01.json', result), (EVIDENCE / 'analysis_verification01.json', result),
                        (NEW / 'assembly_expected01.json', count_result), (EVIDENCE / 'assembly_expected01.json', count_result)):
        with path.open('x') as stream:
            json.dump(value, stream, indent=2)
            stream.write('\n')
    print(json.dumps(result, indent=2))
    print(json.dumps(count_result, indent=2))


if __name__ == '__main__':
    main()
