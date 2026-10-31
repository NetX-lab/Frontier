"""Check four saved PREFILL result sets without fitting or querying models."""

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


def partition(row):
    return row['operator'], row['moe_layer_ids'], int(row['gathered_physical_rows']), row['native_binding']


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


results = []
for case_name in ('h200_32', 'h200_64'):
    for method, filename in (('CUDA_EVENT', 'moe.csv'), ('KERNEL_ONLY', 'moe_kernel_only.csv')):
        label = f'{case_name}/prefill/{method}'
        directory = ROOT / 'models01' / label
        summary_path = directory / 'summary.json'
        prediction_path = directory / 'heldout_predictions.csv'
        summary_hash, predictions_hash = digest(summary_path), digest(prediction_path)
        summary = read(summary_path)
        new_rows = rows(prediction_path)
        receipt_path = ROOT / case_name / 'prefill' / (filename + '.receipt.json')
        receipt = read(receipt_path)
        consumer = read(receipt_path.with_name(filename + '.consumer.json'))
        original_directory = Path(receipt['observations']).parent
        original_summary = read(original_directory / 'summary.json')
        original_rows = rows(original_directory / 'heldout_predictions.csv')
        collection = read(original_directory.parent / 'collection.json')
        old_parts = {partition(p): p for p in original_summary['partitions']}
        new_parts = {partition(p): p for p in summary['partitions']}
        check(summary['status'] == 'COMPLETE', label, 'Summary is not complete')
        check(summary['case'] == receipt['case'] == case_name and summary['method'] == receipt['method'] == method,
              label, 'Case or measurement method differs')
        check(summary['run_id'] == receipt['run_id'] == collection['run_id'], label, 'Generation differs')
        check(summary['role'] == receipt['role'] == 'PREFILL', label, 'Role differs')
        check(receipt['status'] == 'EXPORTED_FIELDS_VERIFIED' and consumer['status'] == 'PASS', label, 'Input receipt is not verified')
        check(digest(receipt['target']) == summary['input_sha256'] == receipt['target_sha256'] == consumer['target_sha256'],
              label, 'Qualified compressed input hash differs')
        check(digest(receipt_path) == consumer['source_receipt_sha256'], label, 'Consumer receipt hash differs')
        check(receipt['retained_rows'] == consumer['physical_frames'] == len(receipt['retained_physical_cells']), label, 'Physical frame counts differ')
        for field, path in (('original_summary_sha256', original_directory / 'summary.json'),
                            ('original_heldout_sha256', original_directory / 'heldout_predictions.csv'),
                            ('original_collection_sha256', original_directory.parent / 'collection.json')):
            check(summary[field] == digest(path), label, f'{field} differs')
        check(set(new_parts) == set(old_parts) and len(new_parts) == len(summary['partitions']), label, 'Original partition inventory differs')
        old_by_cell = {cell(row): row for row in original_rows}
        new_by_cell = {cell(row): row for row in new_rows}
        check(len(old_by_cell) == len(original_rows) and len(new_by_cell) == len(new_rows), label, 'Duplicate heldout identity')
        check(set(old_by_cell) == set(new_by_cell), label, 'Heldout identity inventory differs')
        check([cell(r) for r in new_rows] == [cell(r) for r in original_rows], label, 'Heldout row order differs')
        command = collection['analysis_command']
        train_path = Path(command[command.index('--train-inputs') + 1])
        heldout_path = Path(command[command.index('--heldout-inputs') + 1])
        train_ids = {item['moe_input_id'] for item in read(train_path)['inputs']}
        heldout_ids = {item['moe_input_id'] for item in read(heldout_path)['inputs']}
        check(not train_ids & heldout_ids, label, 'Frozen train and heldout input IDs overlap')
        check({r['moe_input_id'] for r in new_rows} <= heldout_ids, label, 'Unknown heldout input ID')
        copied = read(directory / 'cache_sources.json')
        copy_changed = 0
        for ref in copied:
            src, dst = Path(ref['path']), Path(ref['copy'])
            check(digest(src) == ref['sha256'], label, 'An original cache changed after copying')
            check(dst.resolve().is_relative_to(directory.resolve()) and not src.samefile(dst), label, 'Copied cache writes through to original')
            copy_changed += digest(dst) != ref['sha256']
        consumer_parts = {(p['operator'], p['layer'], int(p['gathered_width'])): p for p in consumer['partitions']}
        models = []
        for key, part in new_parts.items():
            if not part['fitted']:
                continue
            old = old_parts[key]
            checkpoint = directory / method / 'cache' / f"{part['operator']}_{part['model_hash']}.pkl"
            original_checkpoint = original_directory / method / 'cache' / f"{old['operator']}_{old['model_hash']}.pkl"
            with checkpoint.open('rb') as stream:
                model = pickle.load(stream)
            with original_checkpoint.open('rb') as stream:
                old_model = pickle.load(stream)
            check(model._frontier_model_hash == part['model_hash'], label, f'Model hash differs: {key[:3]}')
            check(json.loads(model._frontier_measurement_identity) == part['measurement_identity'] == old['measurement_identity'] == json.loads(old_model._frontier_measurement_identity),
                  label, f'Full model measurement identity differs: {key[:3]}')
            check(model._frontier_layer_cache_identity == old_model._frontier_layer_cache_identity, label, f'Selected layer identity differs: {key[:3]}')
            check(model._frontier_cache_model_name == old_model._frontier_cache_model_name, label, f'Cache model name differs: {key[:3]}')
            check(model._frontier_target_col == f"time_stats.{part['operator']}.median", label, f'Model target differs: {key[:3]}')
            admitted = consumer_parts[key[:3]]
            check(model._frontier_feature_names == admitted['features'], label, f'Model features differ: {key[:3]}')
            check(part['admitted_train_rows'] == admitted['selected_rows'], label, f'Training row count differs: {key[:3]}')
            check(set(part['training_input_ids']) <= train_ids and not set(part['training_input_ids']) & heldout_ids, label, f'Training input provenance differs: {key[:3]}')
            reused = part['model_hash'] == old['model_hash']
            check(part['reused_exact_cache'] == reused, label, f'Cache reuse label differs: {key[:3]}')
            check(not checkpoint.samefile(original_checkpoint), label, 'Selected model aliases the original cache')
            models.append({'operator':key[0], 'layer':key[1], 'width':key[2], 'model_hash':part['model_hash'],
                           'old_model_hash':old['model_hash'], 'reused_exact_cache':reused, 'selected_train_rows':part['admitted_train_rows'],
                           'cache_sha256':digest(checkpoint)})
            del model, old_model
        check(len(models) == len(consumer_parts), label, 'Fitted partition count differs from consumer')
        check(sum(m['selected_train_rows'] for m in models) == consumer['applicable_observations'], label, 'Training observation total differs')
        transitions = Counter()
        prediction_changes = Counter()
        for index, row in enumerate(new_rows):
            old_row = old_by_cell[cell(row)]
            tag = f'row {index + 1}'
            check(all(row.get(name) == value for name, value in old_row.items() if name not in PREDICTION), label, f'Original identity/actual/quality fields changed: {tag}')
            transitions[old_row['domain_membership'] + '->' + row['domain_membership']] += 1
            check(row['observation_admitted'] in ('True', 'False'), label, f'Invalid quality verdict: {tag}')
            for name in ('actual_ms', 'actual_kernel_count', 'observation_cv'):
                value = Decimal(row[name])
                check(value.is_finite() and value >= 0, label, f'Invalid {name}: {tag}')
            if row['domain_membership'] == 'inside':
                check(new_parts[partition(row)]['fitted'], label, f'Prediction without a fitted partition: {tag}')
                check(not row['prediction_error'], label, f'Inside row has rejection error: {tag}')
                for actual_name, predicted_name, absolute_name, relative_name in (
                    ('actual_ms','predicted_ms','absolute_error_ms','relative_error'),
                    ('actual_kernel_count','predicted_kernel_count','kernel_count_absolute_error','kernel_count_relative_error')):
                    actual, predicted = Decimal(row[actual_name]), Decimal(row[predicted_name])
                    check(predicted.is_finite() and predicted >= 0, label, f'Invalid {predicted_name}: {tag}')
                    absolute = abs(predicted - actual)
                    check(close(row[absolute_name], absolute), label, f'Incorrect {absolute_name}: {tag}')
                    if actual == 0:
                        check(row[relative_name] == '', label, f'Relative error should be undefined: {tag}/{relative_name}')
                    else:
                        check(close(row[relative_name], absolute / abs(actual)), label, f'Incorrect {relative_name}: {tag}')
                if old_row.get('predicted_ms'):
                    prediction_changes['unchanged' if float(old_row['predicted_ms']) == float(row['predicted_ms']) else 'changed'] += 1
            else:
                check(row['domain_membership'] in ('rejected','unavailable','unpaired') and bool(row['prediction_error']), label, f'Unexplained unpredictable row: {tag}')
                check(all(not row.get(name) for name in PREDICTION - {'domain_membership','prediction_error'}), label, f'Stale prediction on unpredictable row: {tag}')
                if row['domain_membership'] == 'unavailable':
                    check(not new_parts[partition(row)]['fitted'], label, f'Unavailable row has fitted partition: {tag}')
        qualified = [r for r in new_rows if r['observation_admitted'] == 'True']
        predicted = [r for r in new_rows if r['domain_membership'] == 'inside']
        supported = [r for r in qualified if r['domain_membership'] == 'inside']
        defined = [r for r in supported if r['relative_error']]
        worst = max(defined, key=lambda r:float(r['relative_error']), default=None)
        maximum = float(worst['relative_error']) if worst else None
        count_mismatches = sum(Decimal(r['actual_kernel_count']) != Decimal(r['predicted_kernel_count']) for r in supported)
        observed = {'heldout_rows':len(new_rows), 'qualified_heldout_rows':len(qualified),
                    'supported_qualified_heldout_rows':len(supported), 'count_mismatches':count_mismatches,
                    'unpaired_heldout_rows':sum(r['domain_membership']=='unpaired' for r in new_rows)}
        for name,value in observed.items():
            if name in summary:
                check(summary[name] == value, label, f'Aggregate {name} differs')
        check(summary['maximum_qualified_relative_error'] == maximum, label, 'Aggregate maximum relative error differs')
        for field, expected in (('original_quality_verdicts_reused',True), ('original_quality_reaudited',False),
                                ('original_actual_fields_preserved',True), ('heldout_rows_promoted',0),
                                ('canonical_position_schedule_coverage',False), ('price_publication',False)):
            check(summary[field] == expected, label, f'Unexpected scope declaration: {field}')
        check(summary_hash == digest(summary_path) and predictions_hash == digest(prediction_path), label, 'Completed result changed during review')
        results.append({'case':label, 'status':'PASS' if not any(i['case']==label for i in ISSUES) else 'FAIL',
            **observed, 'quality_rejected_rows':len(new_rows)-len(qualified), 'predicted_rows':len(predicted),
            'domain_counts':dict(Counter(r['domain_membership'] for r in new_rows)),
            'qualified_domain_counts':dict(Counter(r['domain_membership'] for r in qualified)),
            'quality_rejected_domain_counts':dict(Counter(r['domain_membership'] for r in new_rows if r['observation_admitted']=='False')),
            'launch_counts':dict(Counter(r['launch_kind'] for r in predicted)),
            'qualified_launch_counts':dict(Counter(r['launch_kind'] for r in supported)),
            'qualified_relative_error_undefined':sum(not r['relative_error'] for r in supported),
            'all_predicted_count_mismatches':sum(Decimal(r['actual_kernel_count'])!=Decimal(r['predicted_kernel_count']) for r in predicted),
            'max_qualified_relative_error':maximum, 'max_all_predicted_relative_error':max((float(r['relative_error']) for r in predicted if r['relative_error']),default=None),
            'worst_qualified_row':witness(worst), 'original_to_new_domain':dict(transitions),
            'duration_prediction_changes':dict(prediction_changes),
            'unpredictable_reasons':dict(Counter(r['prediction_error'] for r in new_rows if r['domain_membership']!='inside')),
            'fitted_partitions':len(models), 'inventory_partitions':len(new_parts),
            'new_model_keys':sum(not m['reused_exact_cache'] for m in models), 'exact_reused_keys':sum(m['reused_exact_cache'] for m in models),
            'models':models, 'copied_original_caches_checked':len(copied), 'copied_cache_bytes_changed':copy_changed,
            'provenance':{'generation':summary['run_id'], 'output_dir':str(directory), 'summary_sha256':summary_hash,
                'heldout_sha256':predictions_hash, 'receipt':str(receipt_path), 'receipt_sha256':digest(receipt_path),
                'qualified_input_sha256':receipt['target_sha256'], 'original_analysis':str(original_directory),
                'original_summary_sha256':summary['original_summary_sha256'], 'original_heldout_sha256':summary['original_heldout_sha256'],
                'frozen_train_inputs_sha256':digest(train_path), 'frozen_heldout_inputs_sha256':digest(heldout_path)}})

total_fields = ('heldout_rows','qualified_heldout_rows','quality_rejected_rows','predicted_rows',
                'supported_qualified_heldout_rows','count_mismatches','all_predicted_count_mismatches',
                'fitted_partitions','inventory_partitions','new_model_keys','exact_reused_keys','unpaired_heldout_rows')
payload = {'status':'PASS' if not ISSUES else 'FAIL', 'scope':'Four completed PREFILL heldout result sets only',
           'reviewed_at_utc':datetime.now(timezone.utc).isoformat(), 'python':sys.version,
           'arithmetic_tolerance':{'relative':1e-12,'absolute':1e-15},
           'checks':{'original_rows_and_fields':'PASS' if not ISSUES else 'SEE_ISSUES',
                     'saved_prediction_arithmetic':'PASS' if not ISSUES else 'SEE_ISSUES',
                     'aggregate_and_provenance':'PASS' if not ISSUES else 'SEE_ISSUES'},
           'totals':{field:sum(result[field] for result in results) for field in total_fields},
           'results':results, 'issues':ISSUES,
           'fit_executed':False, 'evaluation_executed':False, 'support_queries_executed':False,
           'raw_csv_scan_performed':False, 'qualified_csv_decompressed':False,
           'model_metadata_only':True, 'complete_support_accepted':False, 'e2e_admission':False,
           'decode_included':False}
OUTPUT.mkdir(parents=True, exist_ok=True)
(OUTPUT/'prefill_qualified_review.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
print(json.dumps({'status':payload['status'],'totals':payload['totals'],'issues':ISSUES},indent=2))
