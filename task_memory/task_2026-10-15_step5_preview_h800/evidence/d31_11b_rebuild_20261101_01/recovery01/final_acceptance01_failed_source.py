"""Fill final evidence gaps from saved observations, receipts and paired caches only."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
from pathlib import Path
import pickle
import resource
import sys
import time

NEW = Path('/data/ycfeng/tmp/d31_11b_rebuild_20261101_01')
CLEAN = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-11b-rebuild')
ROOT = Path(__file__).resolve().parent
POLICY = dict(max_cv=0.05, single_kernel_median_ms=0.010, single_kernel_max_std_ms=0.001)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def distribution(values):
    values = sorted(values)
    assert values
    result = dict(count=len(values), minimum=values[0], maximum=values[-1])
    for percent in (1, 25, 50, 75, 95, 99):
        index = (len(values) - 1) * percent / 100
        lower, upper = math.floor(index), math.ceil(index)
        result['p' + str(percent)] = values[lower] + (values[upper] - values[lower]) * (index - lower)
    return result


def cell(row):
    return (row['moe_input_id'], row['moe_layer_ids'], row['moe_frame_scope'],
            int(float(row['moe_source_lane_id'])), int(float(row['moe_ep_rank'])) if row['moe_ep_rank'] else None)


def chosen(generation, width):
    if generation['case'] == 'h200_64' and generation['role'] == 'DECODE':
        return (width == 64) == ('width64' in generation['generation'])
    return True


def main():
    started = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (31457280 * 1024, 31457280 * 1024))
    csv.field_size_limit(sys.maxsize)
    generations, branches, all_branches = [], defaultdict(list), []
    inputs = defaultdict(lambda: {'train': {}, 'heldout': {}})
    audit = read(NEW / 'analysis_verification01.json')
    assert audit['status'] == 'PASS' and audit['quality_policy'] == POLICY
    for generation in read(NEW / 'preflight01.json')['generations']:
        family = generation['case'], generation['role']
        original_inputs = {}
        for split in ('train', 'heldout'):
            source = generation['inputs'][split]
            assert digest(Path(source['path'])) == source['sha256']
            original_inputs[split] = {item['moe_input_id']: item for item in read(Path(source['path']))['inputs']}
            for name, item in original_inputs[split].items():
                width = sum(frame['physical_rows'] for frame in item['source_frames'])
                assert width == item['gathered_physical_rows']
                if chosen(generation, width):
                    assert name not in inputs[family][split]
                    inputs[family][split][name] = item
        assert not (original_inputs['train'].keys() & original_inputs['heldout'].keys())
        selected, all_rows = [], []
        path = NEW / 'results' / generation['generation'] / 'analysis01/observations.csv'
        with path.open(newline='') as stream:
            for row in csv.DictReader(stream):
                if row['admission'] != 'single_kernel_std':
                    continue
                assert row['method'] == 'KERNEL_ONLY' and row['moe_frame_scope'] == 'source_local'
                assert row['admitted'] == 'True' and float(row['actual_kernel_count']) == 1
                assert float(row['actual_ms']) < 0.010 and float(row['actual_std_ms']) <= 0.001
                assert float(row['cv']) > 0.05 and float(row['samples']) == 20
                all_rows.append(row)
                if chosen(generation, original_inputs[row['split']][row['moe_input_id']]['gathered_physical_rows']):
                    selected.append(row)
                    branches[family].append(row)
        all_branches.extend(all_rows)
        generations.append(dict(generation=generation['generation'], case=family[0], role=family[1],
            method='KERNEL_ONLY', scope='source_local', newly_admitted_train=sum(r['split'] == 'train' for r in all_rows),
            newly_admitted_heldout=sum(r['split'] == 'heldout' for r in all_rows),
            selected_export_train=sum(r['split'] == 'train' for r in selected),
            selected_native_heldout=sum(r['split'] == 'heldout' for r in selected),
            actual_std_ms=distribution([float(r['actual_std_ms']) for r in all_rows]),
            median_ms=distribution([float(r['actual_ms']) for r in all_rows]), kernel_counts=[1],
            train_ids=len(original_inputs['train']), heldout_ids=len(original_inputs['heldout']), id_overlap=0))
    assert sum(row['split'] == 'train' for row in all_branches) == 712
    assert sum(row['split'] == 'heldout' for row in all_branches) == 69
    families, seed_digest = [], {}
    for baseline in read(NEW / 'baseline01.json'):
        family = baseline['case'], baseline['role']
        receipt = read(NEW / 'qualified_inputs01' / family[0] / family[1].lower() / 'moe_kernel_only.csv.receipt.json')
        consumer = read(Path(receipt['target']).with_suffix('.consumer.json'))
        output = NEW / 'models01' / family[0] / family[1].lower() / 'KERNEL_ONLY'
        summary = read(output / 'summary.json')
        assert receipt['quality_policy'] == consumer['quality_policy'] == summary['quality_policy'] == POLICY
        assert consumer['status'] == 'PASS' and summary['status'] == 'COMPLETE'
        assert receipt['raw_fields_unchanged'] and receipt['heldout_rows_promoted'] == summary['heldout_rows_promoted'] == 0
        train_ids, heldout_ids = set(inputs[family]['train']), set(inputs[family]['heldout'])
        assert not (train_ids & heldout_ids)
        retained = {tuple(row[1:]) for row in receipt['retained_physical_cells']}
        assert all(row[0] == 'KERNEL_ONLY' for row in receipt['retained_physical_cells'])
        assert len(retained) == receipt['retained_rows']
        for name, group, scope, lane, rank in retained:
            item = inputs[family]['train'][name]
            if scope == 'source_local':
                assert item['source_frames'][lane]['source_lane_id'] == lane
            else:
                assert scope == 'expert_group' and rank is not None
            assert item['gathered_physical_rows'] == sum(frame['physical_rows'] for frame in item['source_frames'])
        selected_train = [r for r in branches[family] if r['split'] == 'train']
        assert all(cell(row) in retained for row in selected_train)
        assert len(selected_train) == consumer['single_kernel_std_observations']
        seed_rows = read(output / 'cache_sources.json')
        seeds = {Path(row['copy']).name: row for row in seed_rows}
        assert len(seeds) == len(seed_rows)
        for row in seed_rows:
            origin = Path(row['path'])
            if str(origin) not in seed_digest:
                seed_digest[str(origin)] = digest(origin)
            assert seed_digest[str(origin)] == row['sha256']
        cache = output / 'KERNEL_ONLY/cache'
        pairs, reused, bytes_preserved, prior_names = 0, 0, 0, 0
        for part in summary['partitions']:
            assert part['fitted'] and set(part['training_input_ids']) <= train_ids
            assert not (set(part['training_input_ids']) & heldout_ids)
            duration_path, = cache.glob('*_' + part['model_hash'] + '.pkl')
            with duration_path.open('rb') as stream:
                duration = pickle.load(stream)
            count = duration._frontier_kernel_count_model
            count_path = cache / (count._frontier_cache_model_name + '_' + count._frontier_model_hash + '.pkl')
            with count_path.open('rb') as stream:
                persisted_count = pickle.load(stream)
            assert duration._frontier_measurement_identity == count._frontier_measurement_identity == persisted_count._frontier_measurement_identity
            assert duration._frontier_layer_cache_identity == count._frontier_layer_cache_identity == persisted_count._frontier_layer_cache_identity
            assert duration._frontier_feature_names == count._frontier_feature_names == persisted_count._frontier_feature_names
            assert count._frontier_model_hash == persisted_count._frontier_model_hash
            metadata = json.loads(json.loads(duration._frontier_measurement_identity)['selected_native_metadata'])
            assert metadata['gathered_physical_rows'] == part['gathered_physical_rows']
            assert metadata['native_binding'] == part['native_binding']
            assert metadata['moe_layer_ids'] == part['moe_layer_ids']
            duration_seed, count_seed = seeds.get(duration_path.name), seeds.get(count_path.name)
            has_pair = duration_seed is not None and count_seed is not None
            assert part['reused_exact_cache'] == has_pair
            if has_pair:
                reused += 1
                bytes_preserved += digest(duration_path) == duration_seed['sha256'] and digest(count_path) == count_seed['sha256']
            prior = Path(baseline['seed_cache'])
            prior_names += (prior / duration_path.name).exists() and (prior / count_path.name).exists()
            pairs += 1
            del duration, count, persisted_count
        with (output / 'heldout_predictions.csv').open(newline='') as stream:
            predictions = list(csv.DictReader(stream))
        assert all(row['moe_input_id'] in heldout_ids and row['moe_input_id'] not in train_ids for row in predictions)
        assert all(row['domain_membership'] == 'inside' for row in predictions)
        assert all(float(row['predicted_kernel_count']) == float(row['actual_kernel_count']) for row in predictions)
        defined = [row for row in predictions if float(row['actual_ms']) != 0]
        worst = max(defined, key=lambda row: float(row['relative_error']))
        witness = {key: worst[key] for key in ('operator', 'moe_input_id', 'moe_layer_ids', 'moe_frame_scope',
                   'gathered_physical_rows', 'actual_ms', 'predicted_ms', 'absolute_error_ms', 'relative_error')}
        families.append(dict(case=family[0], role=family[1], method='KERNEL_ONLY', status='PASS',
            training_input_ids=len(train_ids), heldout_input_ids=len(heldout_ids), id_overlap=0,
            old_cells=baseline['retained_rows'], new_cells=receipt['retained_rows'],
            selected_train_operator_admissions=len(selected_train),
            selected_train_new_physical_cells=len({cell(r) for r in selected_train}),
            selected_native_heldout_operator_admissions=sum(r['split'] == 'heldout' for r in branches[family]),
            paired_duration_count_identities=pairs, cache_reused_pairs=reused, newly_fit_pairs=pairs-reused,
            exact_reused_seed_bytes_preserved_pairs=bytes_preserved, selected_prior_cache_hash_name_pairs=prior_names,
            seeded_files=len(seed_rows), all_seed_origins_sha_unchanged=True, full_native_geometry_unchanged=True,
            heldout_rows=len(predictions), old_qualified_rows=baseline['qualified_heldout_rows'],
            old_supported_rows=baseline['supported_qualified_heldout_rows'], supported_rows=summary['supported_qualified_heldout_rows'],
            old_maximum_relative_error=baseline['maximum_qualified_relative_error'], new_maximum_relative_error=summary['maximum_qualified_relative_error'],
            worst_duration_prediction=witness, actual_zero_ms_rows=len(predictions)-len(defined),
            relative_error_undefined_when_actual_zero=True, kernel_count_mismatches=0))
    import frontier.config
    assert Path(frontier.config.__file__).resolve().is_relative_to(CLEAN)
    result = dict(task_id='D31.11b-postprocess-recovery01', status='PASS', finished_at_utc=datetime.now(timezone.utc).isoformat(),
        source_clean_head='fb55acce1f0ae735493ceff82967d435dd88baf9', quality_policy=POLICY,
        populations='Operator observation rows, source_local scope, KERNEL_ONLY only; five raw generations versus four selected exports are distinct.',
        raw_new_train_operator_rows=712, raw_new_heldout_operator_rows=69, selected_export_new_train_operator_rows=sum(r['selected_train_operator_admissions'] for r in families),
        selected_export_new_physical_cells=sum(r['selected_train_new_physical_cells'] for r in families),
        selected_native_new_heldout_operator_rows=sum(r['selected_native_heldout_operator_admissions'] for r in families),
        all_branch_actual_std_ms=distribution([float(r['actual_std_ms']) for r in all_branches]),
        all_branch_median_ms=distribution([float(r['actual_ms']) for r in all_branches]), all_branch_kernel_counts=[1],
        quantile_method='Linear interpolation at (n-1)*p; exact parsed floats already independently matched to raw CSV by analysis_verification01.json.',
        proxy_comparison=dict(lower=704, upper=712, actual_source_local_training_operator_rows=712, result='PASS; 704 is the original stricter R1 lower bound, 712 is the decided R2 population'),
        generations=generations, families=families, heldout_rows_promoted=0,
        unverified=['global_actual_position_coverage', 'runtime_routing', 'clean_G_E', 'cause_A_native_gates'],
        targeted_read_only_check=True, workload_reruns=0, wall_seconds=time.monotonic()-started,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    with (ROOT / 'final_acceptance01.json').open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps({key: value for key, value in result.items() if key not in ('generations', 'families')}, indent=2))
    for row in families:
        print(json.dumps(row))


if __name__ == '__main__':
    main()
