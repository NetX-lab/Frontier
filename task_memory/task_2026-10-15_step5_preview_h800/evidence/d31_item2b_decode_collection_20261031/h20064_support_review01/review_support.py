"""Audit the completed sole consumer by reading its outputs, without support queries."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json
import pickle
from review_common import native_counts

OUT = Path(__file__).resolve().parent
ROOT = Path('/data/ycfeng/tmp/d31_decode_support_20261031_01/h200_64')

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
expected_runs = {
    'item2b_h20064_prefill_cuda_event_source_followup_20261031_01',
    'item2b_h20064_prefill_kernel_only_20261030_01',
    'item2b_h20064_decode_kernel_only_20261030_01'}
assert {source['run_id'] for source in sources['sources']} == expected_runs
assert not sources['heldout_rows_promoted'] and not sources['models_refitted']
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
    train_items = {x['moe_input_id']:x for x in read(Path(command[command.index('--train-inputs')+1]))['inputs']}
    train = set(train_items)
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
            for meta in model._frontier_moe_physical_rows:
                item = json.loads(meta['routing_input'])
                assert item == train_items[item['moe_input_id']]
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
    assert selected['prediction_cluster_type'] in ('prefill','decode')
    selected['native_binding'] = json.loads(selected['native_binding'])
    assert admitted['selected_native_metadata'] == selected
    models_by_role[selected['prediction_cluster_type'], part['method']] += 1

input_documents = {role: read(ROOT / f'support01/{role.lower()}_inputs.json') for role in ('PREFILL','DECODE')}
input_by_id = {role:{item['moe_input_id']:item for item in doc['inputs']} for role,doc in input_documents.items()}
for role,doc in input_documents.items():
    with gzip.open(Path(summary['input_inventory'])/f'{role.lower()}_inputs.json.gz','rt') as stream:
        assert json.load(stream) == doc
independent_counts = {(role,key):native_counts(item,8,352) for role,items in input_by_id.items() for key,item in items.items()}
counts = Counter()
weighted = Counter()
reasons = Counter()
unique_missing = {}
missing_query_uses = Counter()
missing_forward_uses = Counter()
groups = {}
enumeration = defaultdict(Counter)
missing_by_native_key = Counter()
decode_missing_rows = []
for row in json_rows(ROOT / 'support01/queries.jsonl.gz'):
    item = input_by_id[row['role']][row['moe_input_id']]
    source = item['source_frames'][row['source_lane']]
    assert row['gathered_physical_rows'] == item['gathered_physical_rows']
    assert row['source_physical_rows'] == source['physical_rows']
    assert row['source_live_rows'] == sum(source['query_lens'])
    assert row['gating_context'] == source['gating_runtime_context']
    assert row['all_dummy'] == (not any(sum(s['query_lens']) for s in item['source_frames']))
    if row['scope']=='dp_gathered':
        rank = row['ep_rank']
        assert row['source_lane'] == rank//8
        assert row['ordered_local_counts'] == independent_counts[row['role'],row['moe_input_id']][rank*11:(rank+1)*11]
    else:
        assert row['ordered_local_counts'] is None and row['ep_rank'] is None
    key = partition(row)
    if row['supported']:
        selected_part = actual[row['method'],row['operator'],row['model_hash']]
        selected_native = json.loads(selected_part['measurement_identity']['selected_native_metadata'])
        assert selected_native['prediction_cluster_type'] == row['role'].lower()
        assert selected_native['gathered_physical_rows'] == row['gathered_physical_rows']
        assert selected_native['moe_layer_ids'] == row['moe_layer_ids']
        assert json.loads(selected_native['native_binding']) == row['native_binding']
    counts[key, row['supported']] += 1
    weighted[row['role'], row['supported']] += row['forwards']
    group = row['role'], row['moe_input_id'], tuple(row['graph_modes'])
    enumeration[group][row['moe_layer_ids'],row['scope'],row['operator'],row['source_lane'],row['ep_rank']] += 1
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
        missing_query_uses[demand(row)] += 1
        missing_forward_uses[demand(row)] += row['forwards']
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
expected_enumeration = Counter()
for layer, operators in {'3-87':('moe_gating_linear','moe_gating_routing_topk','moe_input_quantize'),
                         '88-90':('moe_gating_linear','moe_gating_routing_topk')}.items():
    for lane in range(4):
        for operator in operators:
            expected_enumeration[layer,'source_local',operator,lane,None] += 1
    for rank in range(32):
        expected_enumeration[layer,'dp_gathered','moe_grouped_gemm',rank//8,rank] += 1
assert sum(expected_enumeration.values()) == 84
assert all(value == expected_enumeration for value in enumeration.values())
assert summary['queries'] == len(original_groups)*84
by_role = {}
for role in ('PREFILL', 'DECODE'):
    supported = sum(n for (key,ok),n in counts.items() if key[0]==role and ok)
    missing = sum(n for (key,ok),n in counts.items() if key[0]==role and not ok)
    role_groups = [value for key,value in groups.items() if key[0]==role]
    unique = sum(row['role']==role for row in retained.values())
    assert receipt['by_role'][role] == dict(supported=supported, missing=missing)
    assert receipt['missing_unique_by_role'].get(role,0) == unique
    by_role[role] = dict(queries=supported+missing, supported=supported, missing=missing, missing_unique=unique,
        weighted_supported_uses=weighted[role,True], weighted_missing_uses=weighted[role,False],
        input_modes=len(role_groups), complete_input_modes=sum(x['supported'] for x in role_groups),
        forwards=sum(x['forwards'] for x in role_groups),
        complete_forwards=sum(x['forwards'] for x in role_groups if x['supported']),
        incomplete_forwards=sum(x['forwards'] for x in role_groups if not x['supported']))
unique_reasons = Counter((row['role'],row['reason']) for row in retained.values())
assert sorted(receipt['missing_reasons'],key=lambda r:(r['role'],r['reason'])) == [
    dict(role=role, reason=reason, count=count) for (role,reason),count in sorted(unique_reasons.items())]
prior_gap_path = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_item2b_h20064_source_followup_20261031/support_missing_queries03.json')
prior_prefill = read(prior_gap_path)
actual_prefill = [row for row in retained.values() if row['role']=='PREFILL']
assert {demand(row) for row in prior_prefill} == {demand(row) for row in actual_prefill}
assert len(actual_prefill) == 4
assert by_role['PREFILL']['supported'] == 372 and by_role['PREFILL']['queries'] == 420
source_quality = {(row['operator'],row['layer'],row['width'],row['physical_rows'],row['live_rows'],row['gating_context']):row
                  for row in numerical['source_training_keys']}
decode_gap_explanations = []
count_domains = {}
for row in retained.values():
    if row['role']!='DECODE':
        continue
    key = row['operator'],row['moe_layer_ids'],row['gathered_physical_rows'],row['source_physical_rows'],row['source_live_rows'],row['gating_context']
    detail = dict(operator=key[0],layer=key[1],width=key[2],physical_rows=key[3],live_rows=key[4],
        gating_context=key[5],scope=row['scope'],reason=row['reason'],
        queries=missing_query_uses[demand(row)],weighted_forward_uses=missing_forward_uses[demand(row)],
        example_input_id=row['moe_input_id'],example_source_lane=row['source_lane'],example_ep_rank=row['ep_rank'],
        ordered_local_counts=row['ordered_local_counts'],all_dummy=row['all_dummy'])
    if row['scope']=='source_local':
        quality = source_quality.get(key)
        detail.update(source_training_quality=quality,
            interpretation='Exact source input absent from this original training generation' if quality is None else
            'Observed source input has no CV-qualified training observation' if quality['admitted_train_observations']==0 else
            'Qualified source input exists; inspect the retained support reason')
    else:
        domain_key = row['operator'],row['moe_layer_ids'],row['gathered_physical_rows']
        if domain_key not in count_domains:
            matches = [audit for audit in numerical['cache_audits'] if
                       (audit['operator'],audit['layer'],audit['width'])==domain_key]
            assert len(matches)==1
            audit = matches[0]
            part,path = expected[row['method'],row['operator'],audit['model_hash']]
            assert digest(path)==audit['model_sha256']
            with path.open('rb') as stream:
                model = pickle.load(stream)
            count_domains[domain_key] = set(model._frontier_moe_curve_support._domain.observations)
            del model
        domain = count_domains[domain_key]
        vector = tuple(row['ordered_local_counts'])
        matches = [rejected for rejected in numerical['rejected_count_scope'] if
                   rejected['moe_layer_ids']==row['moe_layer_ids'] and
                   rejected['gathered_physical_rows']==row['gathered_physical_rows'] and
                   rejected['ordered_counts']==row['ordered_local_counts']]
        detail.update(ordered_counts_seen=vector in domain,
            histogram_seen=tuple(sorted(vector)) in {tuple(sorted(v)) for v in domain},
            interpretation='Count-domain failure observed in the original balanced workload enumeration',
            matches_heldout_rejected_vector=bool(matches),
            matching_heldout_reject_ids=sorted({r['moe_input_id'] for r in matches}))
    decode_gap_explanations.append(detail)
missing_by_scope = [dict(role=role,scope=scope,queries=sum(n for (key,ok),n in counts.items() if
    not ok and key[0]==role and key[4]==scope),unique_keys=sum(r['role']==role and r['scope']==scope for r in retained.values()))
    for role in ('PREFILL','DECODE') for scope in ('source_local','dp_gathered')]
heldout_overlap = [row for row in decode_gap_explanations if row.get('matches_heldout_rejected_vector')]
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
    enumeration=dict(original_input_mode_groups=len(original_groups),groups_by_role=dict(Counter(key[0] for key in original_groups)),
        queries_per_group=84,source_local_queries_per_group=20,gathered_queries_per_group=64,
        all_group_enumerations_verified=True,all_query_physical_live_counts_and_rank_assignments_verified=True,
        expected_total_queries=len(original_groups)*84,
        previous_unresolved_partition_total=275640,
        previous_total_is_not_a_resolved_operator_denominator=True),
    prefill_gap_reconciliation=dict(prior_evidence=str(prior_gap_path),exact_key_set_match=True,retained_keys=4,new_keys=0,
        supported=372,queries=420,source_use='CUDA_EVENT dummy sibling source lanes, FP8/BF16 gating linear and routing top-k, width6131, physical1/live0'),
    decode_gap_explanations=decode_gap_explanations,
    missing_by_scope=missing_by_scope,
    heldout_rejection_workload_overlap=dict(unique_missing_keys=len(heldout_overlap),
        queries=sum(row['queries'] for row in heldout_overlap),
        weighted_forward_uses=sum(row['weighted_forward_uses'] for row in heldout_overlap),
        interpretation='Matched by layer, gathered width and ordered count vector; workload use comes from completed source enumeration'),
    review_phase='SUPPORT_INDEPENDENT_REVIEW_COMPLETE',numerical_review_repeated=False,
    l2_gaps='Retained; this MoE support review does not evaluate or close L2 support',
    source_schedule='balanced', actual_position_priced_schedule_checked=False,
    models_fitted_or_queried=False, raw_native_csvs_read=False,
    file_evidence={str(p):digest(p) for p in [ROOT/'command_receipt.json',ROOT/'model_sources.json',ROOT/'model_index/summary.json',
        ROOT/'support01/coverage_summary.json',ROOT/'support01/queries.jsonl.gz',ROOT/'support01/missing_queries.jsonl.gz']})
(OUT/'support_metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
print(json.dumps({k:v for k,v in result.items() if k in ['queries','supported_queries','missing_queries','missing_unique_queries','by_role','by_role_method','reasons','selected_models']},indent=2))
