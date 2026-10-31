"""Audit the completed sole consumer by reading its outputs, without support queries."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json
import pickle

OUT = Path(__file__).resolve().parent
ROOT = Path('/data/ycfeng/tmp/d31_decode_support_20261031_01/h200_32')

def read(path):
    return json.loads(path.read_text())

def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()

def json_rows(path):
    with gzip.open(path, 'rt') as stream:
        for line in stream:
            yield json.loads(line)

def partition(row):
    return (row['role'], row['method'], row['moe_layer_ids'], row['gathered_physical_rows'], row['scope'])

def demand(row):
    return (partition(row), row['operator'], row['source_physical_rows'], row['source_live_rows'],
            row['gating_context'], None if row['ordered_local_counts'] is None else tuple(row['ordered_local_counts']), row['all_dummy'])

receipt = read(ROOT / 'command_receipt.json')
assert receipt['status'] == 'SUPPORT_ANALYSIS_COMPLETE' and receipt['exit_code'] == 0
summary = read(ROOT / 'support01/coverage_summary.json')
assert summary['analysis_state'] == 'COMPLETE'
assert summary['purpose'] == 'BALANCED_SCHEDULE_SOURCE_SUPPORT_ONLY'
assert not summary['canonical_position_schedule_coverage']
assert not receipt['actual_position_priced_schedule_checked']
inventory = read(Path(summary['input_inventory']) / 'inventory_summary.json')
assert inventory['actual_pricing_policy'] == 'balanced'

index = read(ROOT / 'model_index/summary.json')['partitions']
sources = read(ROOT / 'model_sources.json')
numerical = read(OUT / 'numerical_metrics.json')
decode_audits = {x['model_hash']: x for x in numerical['cache_audits']}
expected = {}
generation_checks = []
for source in sources['sources']:
    analysis = Path(source['summary']).parent
    assert digest(Path(source['summary'])) == source['sha256']
    original = read(analysis / 'summary.json')
    collection = read(analysis.parent / 'collection.json')
    assert collection['status'] == 'ANALYSIS_COMPLETE' and collection['analysis_exit_code'] == 0
    command = collection['analysis_command']
    train = {x['moe_input_id'] for x in read(Path(command[command.index('--train-inputs')+1]))['inputs']}
    heldout = {x['moe_input_id'] for x in read(Path(command[command.index('--heldout-inputs')+1]))['inputs']}
    assert not train & heldout
    fitted = [p for p in original['partitions'] if p['fitted']]
    for part in fitted:
        assert set(part['training_input_ids']) <= train
        assert not set(part['training_input_ids']) & heldout
        path = analysis / part['method'] / 'cache' / f"{part['operator']}_{part['model_hash']}.pkl"
        key = part['method'], part['operator'], part['model_hash']
        assert key not in expected
        expected[key] = (part, path)
        link = ROOT / 'model_index' / part['method'] / 'cache' / path.name
        assert link.is_symlink() and link.resolve() == path.resolve()
        if part['model_hash'] in decode_audits:
            assert decode_audits[part['model_hash']]['training_ids_match']
        else:
            with path.open('rb') as stream:
                model = pickle.load(stream)
            metadata_ids = {json.loads(x['routing_input'])['moe_input_id'] for x in model._frontier_moe_physical_rows}
            assert metadata_ids == set(part['training_input_ids'])
    generation_checks.append(dict(run_id=source['run_id'], all_partitions=len(original['partitions']),
                                  fitted_partitions=len(fitted), unfitted_partitions=len(original['partitions'])-len(fitted),
                                  summary_sha256_verified=True, all_fitted_partitions_selected=True,
                                  cached_training_ids_verified=True, heldout_ids_promoted=0))
actual = {(p['method'], p['operator'], p['model_hash']):p for p in index}
assert len(actual) == len(index) == len(expected)
assert actual == {key:part for key,(part,path) in expected.items()}
assert len(summary['admitted_models']) == len(index)
models_by_role = Counter()
for admitted in summary['admitted_models']:
    key = admitted['method'], admitted['operator'], admitted['model_hash']
    part, original_path = expected[key]
    assert Path(admitted['path']).resolve() == original_path.resolve()
    assert digest(original_path) == admitted['sha256']
    selected = json.loads(part['measurement_identity']['selected_native_metadata'])
    selected['native_binding'] = json.loads(selected['native_binding'])
    assert admitted['selected_native_metadata'] == selected
    models_by_role[selected['prediction_cluster_type'], part['method']] += 1

counts = Counter()
weighted = Counter()
reasons = Counter()
unique_missing = {}
groups = {}
enumeration = defaultdict(Counter)
missing_by_native_key = Counter()
decode_missing_rows = []
for row in json_rows(ROOT / 'support01/queries.jsonl.gz'):
    key = partition(row)
    counts[key, row['supported']] += 1
    weighted[row['role'], row['supported']] += row['forwards']
    group = row['role'], row['moe_input_id'], tuple(row['graph_modes'])
    enumeration[group][row['moe_layer_ids'],row['scope'],row['operator']] += 1
    if group in groups:
        assert groups[group]['forwards'] == row['forwards']
        groups[group]['supported'] &= row['supported']
    else:
        groups[group] = dict(forwards=row['forwards'], supported=row['supported'])
    if not row['supported']:
        if row['role']=='DECODE':
            decode_missing_rows.append(row)
        reasons[row['role'], row['method'], row['reason']] += 1
        unique_missing.setdefault(demand(row), row)
        native = (row['role'], row['method'], row['moe_layer_ids'], row['gathered_physical_rows'],
                  row['scope'], row['operator'], row['source_physical_rows'], row['source_live_rows'], row['gating_context'], row['reason'])
        missing_by_native_key[native] += row['forwards']
for part in summary['partitions']:
    key = (part['role'], part['method'], part['moe_layer_ids'], part['gathered_physical_rows'], part['scope'])
    assert part['supported'] == counts[key, True] and part['missing'] == counts[key, False]
assert len(summary['partitions']) == len({key for key, supported in counts})
assert summary['queries'] == sum(counts.values())
assert summary['supported_queries'] == sum(n for (key,supported),n in counts.items() if supported)
assert summary['complete_input_modes'] == sum(x['supported'] for x in groups.values())
retained_rows = list(json_rows(ROOT / 'support01/missing_queries.jsonl.gz'))
retained = {demand(row):row for row in retained_rows}
assert len(retained) == len(retained_rows)
assert len(retained) == len(unique_missing) == summary['missing_unique_queries']
assert retained == unique_missing
assert sorted({r['moe_input_id'] for r in retained.values()}) == summary['required_supplement_input_ids']
assert sum(x['forwards'] for x in groups.values()) == inventory['forwards']
input_ids = {role: [item['moe_input_id'] for item in read(ROOT / f'support01/{role.lower()}_inputs.json')['inputs']]
             for role in ('PREFILL','DECODE')}
original_groups = Counter()
for row in json_rows(Path(summary['input_inventory'])/'source_forwards.jsonl.gz'):
    original_groups[row['role'],input_ids[row['role']][row['input_index']],tuple(row['graph_modes'])] += 1
assert original_groups == Counter({key:value['forwards'] for key,value in groups.items()})
assert len(original_groups) == 3609
assert Counter(key[0] for key in original_groups) == Counter(PREFILL=3, DECODE=3606)
expected_enumeration = Counter({('3-87','source_local','moe_gating_linear'):2,
    ('3-87','source_local','moe_gating_routing_topk'):2, ('3-87','source_local','moe_input_quantize'):2,
    ('3-87','dp_gathered','moe_grouped_gemm'):16,
    ('88-90','source_local','moe_gating_linear'):2, ('88-90','source_local','moe_gating_routing_topk'):2,
    ('88-90','dp_gathered','moe_grouped_gemm'):16})
assert all(value == expected_enumeration for value in enumeration.values())
assert summary['queries'] == 3609 * 42 == 151578
by_role = {}
for role in ('PREFILL', 'DECODE'):
    supported = sum(n for (key,ok),n in counts.items() if key[0]==role and ok)
    missing = sum(n for (key,ok),n in counts.items() if key[0]==role and not ok)
    role_groups = [value for key,value in groups.items() if key[0]==role]
    unique = sum(row['role']==role for row in retained.values())
    assert receipt['by_role'][role] == dict(supported=supported, missing=missing)
    assert receipt['missing_unique_by_role'][role] == unique
    by_role[role] = dict(queries=supported+missing, supported=supported, missing=missing, missing_unique=unique,
        weighted_supported_uses=weighted[role,True], weighted_missing_uses=weighted[role,False],
        input_modes=len(role_groups), complete_input_modes=sum(x['supported'] for x in role_groups),
        forwards=sum(x['forwards'] for x in role_groups),
        complete_forwards=sum(x['forwards'] for x in role_groups if x['supported']),
        incomplete_forwards=sum(x['forwards'] for x in role_groups if not x['supported']))
unique_reasons = Counter((row['role'],row['reason']) for row in retained.values())
assert sorted(receipt['missing_reasons'],key=lambda r:(r['role'],r['reason'])) == [
    dict(role=role, reason=reason, count=count) for (role,reason),count in sorted(unique_reasons.items())]
prior_gap_path = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_item2b_decode_collection_20261031/h20032_quality01/observed_source_gaps.json')
prior_gaps = read(prior_gap_path)['keys']
def source_key(row):
    return row['moe_layer_ids'],row['gathered_physical_rows'],row['operator'],row['source_physical_rows'],row['source_live_rows'],row['gating_context']
new_gaps = defaultdict(list)
for row in decode_missing_rows:
    assert row['method']=='KERNEL_ONLY' and row['scope']=='source_local'
    assert row['reason']=='MoE source-local curve requires an exact physical/live measured key'
    new_gaps[source_key(row)].append(row)
old_keys = set()
gap_matches = []
for entry in prior_gaps:
    key = entry['key']
    identity = key['moe_layer_ids'],key['gathered_physical_rows'],key['operator'],key['physical_rows'],key['live_rows'],key['gating_runtime_context']
    old_keys.add(identity)
    actual_rows = new_gaps[identity]
    assert len(actual_rows)==entry['observed_source_queries']
    assert sum(row['forwards'] for row in actual_rows)==entry['forward_uses']
    old_uses = Counter()
    for example in entry['examples']:
        for mode in example['modes']:
            old_uses[example['moe_input_id'],example['source_lane'],tuple(mode['graph_modes'])] += mode['forwards']
    new_uses = Counter()
    for row in actual_rows:
        new_uses[row['moe_input_id'],row['source_lane'],tuple(row['graph_modes'])] += row['forwards']
    assert old_uses==new_uses
    gap_matches.append(dict(layer=identity[0],width=identity[1],operator=identity[2],physical_rows=identity[3],live_rows=identity[4],
        gating_context=identity[5],queries=len(actual_rows),weighted_uses=sum(row['forwards'] for row in actual_rows),
        all_prior_input_lane_mode_uses_match=True))
assert old_keys==set(new_gaps) and len(old_keys)==8
prefill_original = Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01/results/item2b_h20032_prefill_kernel_only_20261030_01/analysis01')
unfitted = [part for part in read(prefill_original/'summary.json')['partitions'] if not part['fitted']]
assert len(unfitted)==1
fifth = unfitted[0]
assert (fifth['operator'],fifth['moe_layer_ids'],fifth['gathered_physical_rows'],fifth['train_rows'],fifth['admitted_train_rows']) == ('moe_gating_linear','88-90',2,2,0)
result = dict(generated_at_utc=datetime.now(timezone.utc).isoformat(), source=str(ROOT),
    receipt_status=receipt['status'], domain_status=summary['status'],
    queries=summary['queries'], supported_queries=summary['supported_queries'],
    missing_queries=summary['queries']-summary['supported_queries'], missing_unique_queries=len(retained),
    by_role=by_role, by_role_method=[dict(role=role,method=method,
        supported=sum(n for (key,ok),n in counts.items() if key[0]==role and key[1]==method and ok),
        missing=sum(n for (key,ok),n in counts.items() if key[0]==role and key[1]==method and not ok))
        for role,method in sorted({(key[0],key[1]) for key,ok in counts})],
    reasons=[dict(role=role,method=method,reason=reason,queries=count) for (role,method,reason),count in sorted(reasons.items())],
    unique_reasons=[dict(role=role,reason=reason,count=count) for (role,reason),count in sorted(unique_reasons.items())],
    missing_by_native_key=[dict(role=k[0],method=k[1],layer=k[2],width=k[3],scope=k[4],operator=k[5],
        physical_rows=k[6],live_rows=k[7],gating_context=k[8],reason=k[9],weighted_uses=v)
        for k,v in sorted(missing_by_native_key.items(),key=lambda x:str(x[0]))],
    selected_generation_checks=generation_checks, selected_models=len(index),
    models_by_role_method=[dict(role=role,method=method,models=n) for (role,method),n in sorted(models_by_role.items())],
    whole_selected_generation_verified=True, all_selected_cache_hashes_verified=True,
    heldout_training_promotion=False, retained_missing_rows_exactly_match=True,
    aggregate_counts_verified=True, source_inventory_forwards=inventory['forwards'],
    enumeration=dict(original_input_mode_groups=len(original_groups), groups_by_role=dict(Counter(key[0] for key in original_groups)),
        queries_per_group=42, source_local_queries_per_group=10, gathered_queries_per_group=32,
        all_group_enumerations_verified=True, expected_total_queries=151578,
        previous_unresolved_partition_total=129924,
        previous_total_is_not_a_resolved_operator_denominator=True),
    decode_gap_reconciliation=dict(prior_evidence=str(prior_gap_path), exact_key_set_match=True,
        all_input_lane_graph_mode_frequencies_match=True, new_keys=0, retained_keys=len(old_keys),
        missing_queries=len(decode_missing_rows),
        by_graph_mode=dict(Counter(row['graph_modes'][0] for row in decode_missing_rows)), keys=gap_matches),
    prefill_fifth_key=dict(role='PREFILL',method='KERNEL_ONLY',layer='88-90',width=2,physical_rows=1,live_rows=0,
        operator='moe_gating_linear',reason='missing_paired_source_operator',original_train_rows=2,original_admitted_train_rows=0,
        original_partition_fitted=False,new_blocker=False, already_accounted_for_by_prior_prefill_quality=True,
        original_summary=str(prefill_original/'summary.json'),
        prior_review='/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/review_2026-10-31_item2b_prefill_admission.md'),
    source_schedule='balanced', actual_position_priced_schedule_checked=False,
    models_fitted_or_queried=False, raw_native_csvs_read=False,
    file_evidence={str(p):digest(p) for p in [ROOT/'command_receipt.json',ROOT/'model_sources.json',ROOT/'model_index/summary.json',
        ROOT/'support01/coverage_summary.json',ROOT/'support01/queries.jsonl.gz',ROOT/'support01/missing_queries.jsonl.gz']})
(OUT/'support_metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
print(json.dumps({k:v for k,v in result.items() if k in ['queries','supported_queries','missing_queries','missing_unique_queries','by_role','by_role_method','reasons','selected_models']},indent=2))
