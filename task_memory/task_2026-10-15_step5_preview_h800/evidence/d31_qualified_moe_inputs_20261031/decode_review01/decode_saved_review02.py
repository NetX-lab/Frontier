"""Review one completed original-core DECODE result set from saved arithmetic and metadata."""

import csv
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import pickle
import sys

ROOT = Path('/data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01')
OUTPUT = ROOT / 'numerical_review01'
ISSUES = []
IDENTITY = ('method', 'operator', 'native_binding', 'gathered_physical_rows',
            'moe_layer_ids', 'moe_input_id', 'moe_frame_scope', 'moe_source_lane_id', 'moe_ep_rank')
PREDICTION = {'domain_membership', 'prediction_error', 'predicted_ms', 'predicted_kernel_count',
              'exact_feature_lookup', 'exact_ordered_counts', 'launch_kind', 'absolute_error_ms',
              'relative_error', 'kernel_count_absolute_error', 'kernel_count_relative_error'}


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def check(condition, label, detail):
    if not condition:
        ISSUES.append({'case': label, 'detail': detail})


def integer(value):
    """Read the integral decimal spelling retained by the original CSV writer."""
    number = Decimal(str(value))
    if not number.is_finite() or number != number.to_integral_value():
        raise ValueError(f"Expected an integral CSV value, got {value!r}")
    return int(number)


def partition(row):
    return row['operator'], row['moe_layer_ids'], integer(row['gathered_physical_rows']), row['native_binding']


def cell(row):
    return tuple(row[name] for name in IDENTITY)


def close(actual, expected):
    return math.isfinite(float(actual)) and math.isclose(float(actual), float(expected), rel_tol=1e-12, abs_tol=1e-15)


def witness(row):
    if row is None:
        return None
    names = ('operator', 'moe_layer_ids', 'gathered_physical_rows', 'moe_input_id', 'moe_frame_scope',
             'moe_source_lane_id', 'moe_ep_rank', 'actual_ms', 'predicted_ms', 'absolute_error_ms',
             'relative_error', 'actual_kernel_count', 'predicted_kernel_count', 'observation_cv', 'launch_kind')
    return {name: row[name] for name in names}


import os
import subprocess

CORE = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-role-inputs-20261031')
COMMIT = '359e142a919d0f785e340ccbd30e97a9bbc0be11'
ORIGINAL_AUDIT_SHA256 = '3c3f5f98e00e842ee6c01513a63442bec43c4533f0180cc0a4cca6f528b1a122'
OBSERVATION_ID = ('method', 'operator', 'moe_input_id', 'moe_layer_ids',
                  'moe_frame_scope', 'moe_source_lane_id', 'moe_ep_rank')


def original_cell(row):
    return tuple(row[name] for name in OBSERVATION_ID)


def frozen_cell(row):
    return (row['method'], row['moe_input_id'], row['moe_layer_ids'], row['moe_frame_scope'],
            integer(row['moe_source_lane_id']), integer(row['moe_ep_rank']) if row['moe_ep_rank'] else None)


def metadata(path):
    s = Path(path).stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def core_binding():
    head = subprocess.check_output(['git', '-C', str(CORE), 'rev-parse', 'HEAD'], text=True, timeout=10).strip()
    assert head == COMMIT
    files = {}
    for name in ('moe_dataset_training.py', 'moe_operator_curves.py', 'prediction_model_identity.py'):
        relative = 'frontier/execution_time_predictor/' + name
        expected = hashlib.sha256(subprocess.check_output(
            ['git', '-C', str(CORE), 'show', COMMIT + ':' + relative], timeout=10)).hexdigest()
        assert digest(CORE / relative) == expected
        files[relative] = expected
    return {'commit': head, 'worktree': str(CORE), 'source_sha256': files}


def load_origins(case_name, receipt, label):
    manifest = None
    refs = []
    if case_name == 'h200_64':
        ref = receipt['manifest']
        check(digest(ref['path']) == ref['sha256'], label, 'Manifest hash differs')
        manifest = read(ref['path'])
        refs = manifest['sources']
        check([s['name'] for s in refs] == ['original', 'width64'], label, 'Unexpected manifest origins')
    else:
        directory = Path(receipt['observations']).parent
        check(digest(receipt['observations']) == receipt['observation_sha256'], label, 'Original observations hash differs')
        refs = [{'name': 'original', 'generation': receipt['run_id'], 'summary': {'path': str(directory / 'summary.json')}}]
    origins, immutable = {}, {}
    for ref in refs:
        directory = Path(ref['summary']['path']).parent
        collection = read(directory.parent / 'collection.json')
        check(collection['status'] == 'ANALYSIS_COMPLETE' and collection['analysis_exit_code'] == 0,
              label, 'Original generation analysis did not complete')
        check(collection['run_id'] == ref['generation'], label, 'Original generation name differs')
        command = collection['analysis_command']
        train = Path(command[command.index('--train-inputs') + 1])
        heldout = Path(command[command.index('--heldout-inputs') + 1])
        paths = {'summary': directory / 'summary.json', 'heldout_predictions': directory / 'heldout_predictions.csv',
                 'collection': directory.parent / 'collection.json', 'observations': directory / 'observations.csv',
                 'train_inputs': train, 'heldout_inputs': heldout}
        for name, path in paths.items():
            hashed = digest(path)
            immutable[str(path)] = {'sha256': hashed, 'metadata': metadata(path)}
            if manifest:
                check(str(path) == ref[name]['path'] and hashed == ref[name]['sha256'], label, f'Origin {ref["name"]}/{name} differs')
        original_summary = read(paths['summary'])
        original_rows = rows(paths['heldout_predictions'])
        train_items = read(train)['inputs']
        heldout_items = read(heldout)['inputs']
        observations = [r for r in rows(paths['observations']) if r['split'] == 'heldout']
        by_observation = {original_cell(r): r for r in observations}
        check(len(by_observation) == len(observations), label, 'Duplicate compact heldout observation')
        origin = dict(name=ref['name'], generation=ref['generation'], directory=directory,
            summary=original_summary, rows=original_rows, paths=paths,
            parts={partition(p): p for p in original_summary['partitions']},
            train_ids={r['moe_input_id'] for r in train_items},
            heldout={r['moe_input_id']: r for r in heldout_items}, observations=by_observation)
        check(not origin['train_ids'] & set(origin['heldout']), label, 'Frozen train and heldout IDs overlap')
        check(len(original_rows) == original_summary['heldout_predictions'], label, 'Original saved row count differs')
        origins[ref['name']] = origin
    selected_parts, entries = {}, {}
    if manifest:
        for entry in manifest['partitions']:
            method, operator, layer, width = entry['key']
            key = operator, layer, int(width), entry['native_binding']
            check(key not in selected_parts and method == 'KERNEL_ONLY', label, 'Duplicate or wrong manifest partition')
            origin = origins[entry['source']]
            check(entry['generation'] == origin['generation'], label, 'Manifest partition generation differs')
            old = origin['parts'][key]
            check(old['measurement_identity'] == entry['measurement_identity'], label, 'Manifest measurement identity differs')
            check((int(width) == 64) == (entry['source'] == 'width64'), label, 'Old width64 or wrong non64 origin selected')
            selected_parts[key] = origin
            entries[key] = entry
    else:
        selected_parts = {key: origins['original'] for key in origins['original']['parts']}
    selected = [(origin, row) for origin in origins.values() for row in origin['rows']
                if selected_parts.get(partition(row)) is origin]
    origin_counts = Counter(origin['name'] for origin, row in selected)
    check(dict(origin_counts) == ({'original': 1008, 'width64': 168} if manifest else {'original': 756}),
          label, f'Selected origin inventory differs: {dict(origin_counts)}')
    if manifest:
        for key, entry in entries.items():
            selected_rows = [r for origin, r in selected if partition(r) == key]
            check(len(selected_rows) == entry['heldout_rows'], label, 'Manifest heldout count differs')
            check({frozen_cell(r) for r in selected_rows} == {tuple(x) for x in entry['heldout_cells']},
                  label, 'Manifest heldout physical cells differ')
            check(sum(r['observation_admitted'] == 'False' for r in selected_rows) == entry['heldout_quality_rejected'],
                  label, 'Manifest quality rejection count differs')
    return origins, selected_parts, entries, selected, immutable, manifest


def review(case_name):
    label = case_name + '/decode/KERNEL_ONLY'
    directory = ROOT / 'models01' / label
    summary_path, prediction_path = directory / 'summary.json', directory / 'heldout_predictions.csv'
    summary = read(summary_path)
    assert summary['status'] == 'COMPLETE', 'Wait for the existing supervisor; do not run a collector or evaluation'
    summary_hash, predictions_hash = digest(summary_path), digest(prediction_path)
    new_rows = rows(prediction_path)
    binding = core_binding()
    check(digest(OUTPUT / 'audit_prefill_outputs01.py') == ORIGINAL_AUDIT_SHA256,
          label, 'Reused PREFILL arithmetic source changed')
    receipt_path = ROOT / case_name / 'decode/moe_kernel_only.csv.receipt.json'
    receipt = read(receipt_path)
    consumer = read(receipt_path.with_name('moe_kernel_only.csv.consumer.json'))
    check(summary['case'] == receipt['case'] == case_name, label, 'Case differs')
    check(summary['method'] == receipt['method'] == 'KERNEL_ONLY' and summary['role'] == receipt['role'] == 'DECODE', label, 'Method or role differs')
    check(receipt['status'] == 'EXPORTED_FIELDS_VERIFIED' and consumer['status'] == 'PASS', label, 'Input receipt is not verified')
    check(digest(receipt['target']) == summary['input_sha256'] == receipt['target_sha256'] == consumer['target_sha256'],
          label, 'Qualified compressed input hash differs')
    check(digest(receipt_path) == consumer['source_receipt_sha256'], label, 'Consumer receipt binding differs')
    check(Path(receipt['target']).stat().st_size == receipt['compressed_bytes'], label, 'Compressed byte count differs')
    check(receipt['retained_rows'] == consumer['physical_frames'] == len(receipt['retained_physical_cells']), label, 'Physical frame counts differ')
    origins, origin_parts, manifest_parts, selected, immutable, manifest = load_origins(case_name, receipt, label)
    if 'original_generations' in summary:
        expected = [dict(analysis=str(o['directory']), summary_sha256=digest(o['paths']['summary']),
                         heldout_sha256=digest(o['paths']['heldout_predictions']),
                         collection_sha256=digest(o['paths']['collection'])) for o in origins.values()]
        check(summary['original_generations'] == expected, label, 'Summary origin metadata differs')
        check(summary['input_receipt'] == str(receipt_path), label, 'Summary input receipt differs')
    else:
        check(case_name == 'h200_32', label, 'H20064 summary lacks the two-generation format')
        origin = origins['original']
        for field, name in [('original_summary_sha256','summary'), ('original_heldout_sha256','heldout_predictions'), ('original_collection_sha256','collection')]:
            check(summary[field] == digest(origin['paths'][name]), label, f'{field} differs')
    check(summary['run_id'] == (None if manifest else receipt['run_id']), label, 'Summary generation declaration differs')
    new_parts = {partition(p): p for p in summary['partitions']}
    check(set(new_parts) == set(origin_parts) and len(new_parts) == len(summary['partitions']), label, 'Selected partition inventory differs')
    old_by_cell = {cell(row): (origin, row) for origin, row in selected}
    new_by_cell = {cell(row): row for row in new_rows}
    check(len(old_by_cell) == len(selected) and len(new_by_cell) == len(new_rows), label, 'Duplicate heldout identity')
    check(set(old_by_cell) == set(new_by_cell), label, 'Selected heldout rows missing or wrong-origin rows added')
    check([cell(r) for r in new_rows] == [cell(r) for origin, r in selected], label, 'Selected heldout order differs')
    copied = read(directory / 'cache_sources.json')
    expected_copies = {str(p) for o in origins.values() for p in (o['directory'] / 'KERNEL_ONLY/cache').glob('*.pkl')}
    check(len(copied) == len(expected_copies) and {r['path'] for r in copied} == expected_copies,
          label, 'Original cache copy inventory differs')
    copy_changed = 0
    for ref in copied:
        src, dst = Path(ref['path']), Path(ref['copy'])
        check(digest(src) == ref['sha256'], label, f'Original cache changed: {src.name}')
        check(dst.resolve().is_relative_to(directory.resolve()) and not src.samefile(dst), label, 'Copied cache aliases original')
        immutable[str(src)] = {'sha256': ref['sha256'], 'metadata': metadata(src)}
        copy_changed += digest(dst) != ref['sha256']
    consumer_parts = {(p['operator'], p['layer'], int(p['gathered_width'])): p for p in consumer['partitions']}
    check(len(consumer_parts) == len(consumer['partitions']), label, 'Duplicate consumer partition')
    all_heldout_ids = set().union(*(set(o['heldout']) for o in origins.values()))
    models, model_metadata = [], {}
    for key, part in new_parts.items():
        if not part['fitted']:
            continue
        origin = origin_parts[key]
        old = origin['parts'][key]
        checkpoint = directory / 'KERNEL_ONLY/cache' / f"{part['operator']}_{part['model_hash']}.pkl"
        original_checkpoint = origin['directory'] / 'KERNEL_ONLY/cache' / f"{old['operator']}_{old['model_hash']}.pkl"
        with checkpoint.open('rb') as stream:
            model = pickle.load(stream)
        with original_checkpoint.open('rb') as stream:
            old_model = pickle.load(stream)
        check(model._frontier_model_hash == part['model_hash'], label, f'Model hash differs: {key[:3]}')
        identity = json.loads(model._frontier_measurement_identity)
        check(identity == part['measurement_identity'] == old['measurement_identity'] == json.loads(old_model._frontier_measurement_identity),
              label, f'Full measurement identity differs: {key[:3]}')
        check(model._frontier_layer_cache_identity == old_model._frontier_layer_cache_identity, label, f'Selected layer differs: {key[:3]}')
        check(model._frontier_cache_model_name == old_model._frontier_cache_model_name, label, f'Cache model name differs: {key[:3]}')
        if manifest:
            entry = manifest_parts[key]
            check(identity == entry['measurement_identity'] and model._frontier_layer_cache_identity == entry['selected_layer_cache_identity'], label, 'Model differs from manifest source/layer')
            check(str(original_checkpoint) == entry['baseline_model_cache']['path'] and digest(original_checkpoint) == entry['baseline_model_cache']['sha256'], label, 'Manifest baseline cache differs')
        admitted = consumer_parts[key[:3]]
        check(hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()).hexdigest() == admitted['measurement_identity_sha256'], label, 'Consumer measurement identity digest differs')
        check(model._frontier_feature_names == admitted['features'], label, f'Features differ from original consumer: {key[:3]}')
        check(part['admitted_train_rows'] == admitted['selected_rows'], label, f'Training row count differs: {key[:3]}')
        check(set(part['training_input_ids']) <= origin['train_ids'] and not set(part['training_input_ids']) & all_heldout_ids,
              label, f'Training IDs differ from selected generation: {key[:3]}')
        for fitted, original, target in [(model, old_model, 'median'),
                                         (model._frontier_kernel_count_model, old_model._frontier_kernel_count_model, 'kernel_count')]:
            check(fitted._frontier_target_col == f'time_stats.{part["operator"]}.{target}', label, 'Duration/count model target differs')
            check(json.loads(fitted._frontier_measurement_identity) == json.loads(original._frontier_measurement_identity) == identity,
                  label, 'Duration/count measurement identity differs')
            check(fitted._frontier_feature_names == original._frontier_feature_names == admitted['features'], label, 'Duration/count features differ')
        reused = part['model_hash'] == old['model_hash']
        check(part['reused_exact_cache'] == reused and not checkpoint.samefile(original_checkpoint), label, 'Cache reuse or isolation differs')
        model_metadata[key] = identity
        models.append(dict(operator=key[0], layer=key[1], width=key[2], origin=origin['name'], generation=origin['generation'],
            model_hash=part['model_hash'], old_model_hash=old['model_hash'], reused_exact_cache=reused,
            selected_train_rows=part['admitted_train_rows'], features=admitted['features'],
            cache_sha256=digest(checkpoint), original_cache=str(original_checkpoint)))
        del model, old_model
    check(len(models) == len(consumer_parts), label, 'Fitted partition count differs from consumer')
    check(sum(m['selected_train_rows'] for m in models) == consumer['applicable_observations'], label, 'Training observation sum differs')
    transitions, changes, origin_counts, row_checks = Counter(), Counter(), Counter(), 0
    for index, row in enumerate(new_rows):
        if cell(row) not in old_by_cell:
            continue
        origin, old = old_by_cell[cell(row)]
        tag = f'row {index + 1}'
        key = partition(row)
        check(all(row.get(name) == value for name, value in old.items() if name not in PREDICTION), label, f'Original identity/actual/quality changed: {tag}')
        observation = origin['observations'][original_cell(row)]
        for field, source in [('actual_ms','actual_ms'), ('actual_kernel_count','actual_kernel_count'),
                              ('observation_admitted','admitted'), ('observation_cv','cv')]:
            check(row[field] == observation[source], label, f'Compact original observation differs: {tag}/{field}')
        item = origin['heldout'][row['moe_input_id']]
        check(integer(row['gathered_physical_rows']) == item['gathered_physical_rows'], label, f'Frozen physical width differs: {tag}')
        lane = integer(row['moe_source_lane_id'])
        source = next(frame for frame in item['source_frames'] if frame['source_lane_id'] == lane)
        if row['moe_frame_scope'] == 'source_local':
            check(not row['moe_ep_rank'], label, f'Source-local row has expert rank: {tag}')
        else:
            check(row['moe_frame_scope'] == 'dp_gathered' and integer(row['moe_ep_rank']) // 8 == lane, label, f'Frozen expert rank/lane differs: {tag}')
        if key in model_metadata and 'gating_runtime_context' in model_metadata[key]:
            check(model_metadata[key]['gating_runtime_context'] == source['gating_runtime_context'], label, f'Frozen gating runtime context differs: {tag}')
        origin_counts[origin['name']] += 1
        transitions[old['domain_membership'] + '->' + row['domain_membership']] += 1
        check(row['observation_admitted'] in ('True','False'), label, f'Invalid quality verdict: {tag}')
        for field in ('actual_ms','actual_kernel_count','observation_cv'):
            value = Decimal(row[field])
            check(value.is_finite() and value >= 0, label, f'Invalid {field}: {tag}')
        if row['domain_membership'] == 'inside':
            check(new_parts[key]['fitted'] and not row['prediction_error'], label, f'Invalid inside result: {tag}')
            for actual_name, predicted_name, absolute_name, relative_name in (
                ('actual_ms','predicted_ms','absolute_error_ms','relative_error'),
                ('actual_kernel_count','predicted_kernel_count','kernel_count_absolute_error','kernel_count_relative_error')):
                actual, predicted = Decimal(row[actual_name]), Decimal(row[predicted_name])
                check(predicted.is_finite() and predicted >= 0, label, f'Invalid {predicted_name}: {tag}')
                absolute = abs(predicted - actual)
                check(close(row[absolute_name], absolute), label, f'Incorrect {absolute_name}: {tag}')
                check(row[relative_name] == '' if actual == 0 else close(row[relative_name], absolute / abs(actual)),
                      label, f'Incorrect {relative_name}: {tag}')
            check(row['exact_feature_lookup'] in ('True','False'), label, f'Invalid exact-feature flag: {tag}')
            if old.get('predicted_ms'):
                changes['unchanged' if float(old['predicted_ms']) == float(row['predicted_ms']) else 'changed'] += 1
            row_checks += 1
        else:
            check(row['domain_membership'] in ('rejected','unavailable','unpaired') and bool(row['prediction_error']), label, f'Unexplained unpredictable row: {tag}')
            check(all(not row.get(name) for name in PREDICTION - {'domain_membership','prediction_error'}), label, f'Stale prediction on unpredictable row: {tag}')
            if row['domain_membership'] == 'unavailable':
                check(not new_parts[key]['fitted'], label, f'Unavailable row has fitted partition: {tag}')
    qualified = [r for r in new_rows if r['observation_admitted'] == 'True']
    predicted = [r for r in new_rows if r['domain_membership'] == 'inside']
    supported = [r for r in qualified if r['domain_membership'] == 'inside']
    defined = [r for r in supported if r['relative_error']]
    worst = max(defined, key=lambda r: float(r['relative_error']), default=None)
    maximum = float(worst['relative_error']) if worst else None
    observed = dict(heldout_rows=len(new_rows), qualified_heldout_rows=len(qualified),
        supported_qualified_heldout_rows=len(supported),
        count_mismatches=sum(Decimal(r['actual_kernel_count']) != Decimal(r['predicted_kernel_count']) for r in supported),
        unpaired_heldout_rows=sum(r['domain_membership'] == 'unpaired' for r in new_rows))
    for name, value in observed.items():
        if name in summary:
            check(summary[name] == value, label, f'Aggregate {name} differs')
    check(summary['maximum_qualified_relative_error'] == maximum, label, 'Aggregate maximum error differs')
    for field, expected in [('original_quality_verdicts_reused', True), ('original_quality_reaudited', False),
                            ('original_actual_fields_preserved', True), ('heldout_rows_promoted', 0),
                            ('canonical_position_schedule_coverage', False), ('price_publication', False)]:
        check(summary[field] == expected, label, f'Scope declaration differs: {field}')
    check(summary_hash == digest(summary_path) and predictions_hash == digest(prediction_path), label, 'Completed result changed during review')
    for path, before in immutable.items():
        check(metadata(path) == before['metadata'] and digest(path) == before['sha256'], label, f'Original file changed: {path}')
    check(core_binding() == binding, label, 'Original core changed during review')
    frontier_modules = {name: module.__file__ for name, module in sys.modules.items()
                        if name.startswith('frontier.') and getattr(module, '__file__', None)}
    check(all(Path(path).resolve().is_relative_to(CORE.resolve()) for path in frontier_modules.values()), label, 'Model metadata imported a different Frontier source')
    launch_summary = {}
    for launch in sorted({r['launch_kind'] for r in predicted}):
        group = [r for r in supported if r['launch_kind'] == launch]
        launch_summary[launch] = dict(predicted_rows=sum(r['launch_kind'] == launch for r in predicted),
            qualified_supported_rows=len(group), maximum_relative_error=max((float(r['relative_error']) for r in group if r['relative_error']), default=None),
            kernel_count_mismatches=sum(Decimal(r['actual_kernel_count']) != Decimal(r['predicted_kernel_count']) for r in group))
    result = dict(status='PASS' if not ISSUES else 'FAIL', case=label, reviewed_at_utc=datetime.now(timezone.utc).isoformat(),
        **observed, quality_rejected_rows=len(new_rows)-len(qualified), predicted_rows=len(predicted), saved_prediction_rows_checked=row_checks,
        selected_origin_rows=dict(origin_counts), old_width64_rows_excluded=168 if manifest else 0,
        domain_counts=dict(Counter(r['domain_membership'] for r in new_rows)),
        qualified_domain_counts=dict(Counter(r['domain_membership'] for r in qualified)),
        quality_rejected_domain_counts=dict(Counter(r['domain_membership'] for r in new_rows if r['observation_admitted']=='False')),
        all_predicted_count_mismatches=sum(Decimal(r['actual_kernel_count']) != Decimal(r['predicted_kernel_count']) for r in predicted),
        maximum_qualified_relative_error=maximum, worst_qualified_row=witness(worst),
        qualified_relative_error_undefined=sum(not r['relative_error'] for r in supported),
        maximum_all_predicted_relative_error=max((float(r['relative_error']) for r in predicted if r['relative_error']), default=None),
        launches=launch_summary, original_to_new_domain=dict(transitions), duration_prediction_changes=dict(changes),
        unpredictable_reasons=dict(Counter(r['prediction_error'] for r in new_rows if r['domain_membership']!='inside')),
        unpredictable_rows=[dict(origin=old_by_cell[cell(r)][0]['name'], **r) for r in new_rows if r['domain_membership']!='inside'],
        fitted_partitions=len(models), inventory_partitions=len(new_parts), models=models,
        exact_reused_keys=sum(m['reused_exact_cache'] for m in models), new_model_keys=sum(not m['reused_exact_cache'] for m in models),
        copied_original_caches_checked=len(copied), copied_cache_bytes_changed=copy_changed, original_files_unchanged=len(immutable),
        original_file_evidence=immutable, core=binding, imported_frontier_modules=frontier_modules,
        provenance=dict(summary=str(summary_path), summary_sha256=summary_hash, heldout=str(prediction_path), heldout_sha256=predictions_hash,
                        receipt=str(receipt_path), receipt_sha256=digest(receipt_path), input_sha256=receipt['target_sha256'],
                        manifest=receipt.get('manifest'), original_audit_sha256=ORIGINAL_AUDIT_SHA256),
        issues=ISSUES, arithmetic_tolerance=dict(relative=1e-12, absolute=1e-15), python=sys.version, executable=sys.executable,
        fit_executed=False, evaluation_executed=False, support_queries_executed=False, measurement_executed=False,
        raw_restored_or_read=False, qualified_csv_decompressed=False, model_metadata_only=True,
        candidate_feature_semantics_used=False, complete_support_accepted=False, e2e_admission=False)
    path = OUTPUT / f'decode_{case_name}_review.json'
    with path.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    print(json.dumps({k: result[k] for k in ('status','case','heldout_rows','qualified_heldout_rows',
        'supported_qualified_heldout_rows','fitted_partitions','maximum_qualified_relative_error','count_mismatches',
        'domain_counts','selected_origin_rows','issues')}, indent=2))


if __name__ == '__main__':
    assert len(sys.argv) == 2 and sys.argv[1] in ('h200_32','h200_64')
    review(sys.argv[1])


