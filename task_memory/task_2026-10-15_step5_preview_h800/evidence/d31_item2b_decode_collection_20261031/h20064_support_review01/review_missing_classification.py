"""Resolve missing-key provenance and physical rank without rerunning support."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import gzip
import hashlib
import json
import pickle

OUT = Path(__file__).resolve().parent
SUPPORT = Path('/data/ycfeng/tmp/d31_decode_support_20261031_01/h200_64/support01')
RUN = Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01/results/item2b_h20064_decode_kernel_only_20261030_01')
INPUTS = Path('/data/ycfeng/tmp/d31_h20064_supplement_20261030_01/stages/decode_kernel_only/stage/profile_artifacts')

def read(path):
    return json.loads(path.read_text())

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

support = read(OUT/'support_metrics.json')
numerical = read(OUT/'numerical_metrics.json')
assert support['receipt_status']=='SUPPORT_ANALYSIS_COMPLETE'
train = read(INPUTS/'moe_inputs_train.json')['inputs']
assert digest(INPUTS/'moe_inputs_train.json') == numerical['file_evidence'][str(INPUTS/'moe_inputs_train.json')]
with gzip.open(SUPPORT/'missing_queries.jsonl.gz','rt') as stream:
    missing = [json.loads(line) for line in stream]

def source_key(row):
    return row['operator'],row['moe_layer_ids'],row['gathered_physical_rows'],row['source_physical_rows'],row['source_live_rows'],row['gating_context']

retained = {source_key(row):row for row in missing if row['role']=='DECODE' and row['scope']=='source_local'}
cache_audits = {(a['operator'],a['layer'],a['width']):a for a in numerical['cache_audits']}
cache = {}
source_checks = []
for detail in support['decode_gap_explanations']:
    if detail['scope']!='source_local':
        continue
    key = detail['operator'],detail['layer'],detail['width'],detail['physical_rows'],detail['live_rows'],detail['gating_context']
    row = retained[key]
    if key[:3] not in cache:
        audit = cache_audits[key[:3]]
        path = RUN/'analysis01/KERNEL_ONLY/cache'/f"{audit['operator']}_{audit['model_hash']}.pkl"
        assert digest(path)==audit['model_sha256']
        with path.open('rb') as stream:
            model = pickle.load(stream)
        identity = json.loads(model._frontier_measurement_identity)
        selected = json.loads(identity['selected_native_metadata'])
        assert selected == audit['selected_native_metadata']
        assert selected['prediction_cluster_type']=='decode'
        assert selected['gathered_physical_rows']==key[2] and selected['moe_layer_ids']==key[1]
        assert model._frontier_moe_curve_support.source_local
        cache[key[:3]] = model,selected
    model,selected = cache[key[:3]]
    assert json.loads(selected['native_binding'])==row['native_binding']
    available = Counter((source['physical_rows'],sum(source['query_lens']),source['gating_runtime_context'])
        for item in train if item['gathered_physical_rows']==key[2] for source in item['source_frames'])
    frozen_count = available[key[3:]]
    values = dict(num_tokens=key[3],live_routing_token_count=key[4])
    feature_key = tuple(float(values[name]) for name in model._frontier_feature_names)
    assert feature_key not in model._frontier_exact_lookup
    cached_count = 0
    for meta in model._frontier_moe_physical_rows:
        item = json.loads(meta['routing_input'])
        source = item['source_frames'][int(meta['moe_source_lane_id'])]
        cached_count += (source['physical_rows'],sum(source['query_lens']),source['gating_runtime_context'])==key[3:]
    assert cached_count == 0
    quality = detail['source_training_quality']
    if quality is None:
        assert frozen_count==0
        classification='NOT_MEASURED_IN_SELECTED_ORIGINAL_DECODE_GENERATION'
    else:
        assert frozen_count==quality['train_observations'] and frozen_count > 0
        assert quality['admitted_train_observations']==0 and set(quality['rejection_reasons'])=={'cv'}
        classification='MEASURED_CV_REJECTED'
    check=dict(operator=key[0],layer=key[1],width=key[2],physical_rows=key[3],live_rows=key[4],gating_context=key[5],
        classification=classification,frozen_training_source_rows=frozen_count,cached_admitted_source_rows=cached_count,
        exact_feature_key_present=False,selected_role_method_native_binding_match=True,another_source_identity=False,
        queries=detail['queries'],source_training_quality=quality)
    source_checks.append(check)
    detail['classification']=classification
    detail['selected_role_method_native_binding_match']=True
    detail['another_source_identity']=False

# The completed support pass already verified every query and total. This narrow
# follow-up retains physical-rank evidence for the newly requested distinction.
grouped = []
with gzip.open(SUPPORT/'queries.jsonl.gz','rt') as stream:
    for line in stream:
        row=json.loads(line)
        if row['role']=='DECODE' and row['scope']=='dp_gathered' and not row['supported']:
            grouped.append({key:row[key] for key in ('moe_input_id','moe_layer_ids','gathered_physical_rows',
                'source_lane','ep_rank','source_physical_rows','source_live_rows','ordered_local_counts',
                'graph_modes','forwards','reason')})
assert len(grouped)==support['heldout_rejection_workload_overlap']['queries']
assert all(row['source_lane']==row['ep_rank']//8 and row['gathered_physical_rows']==64
    and row['ordered_local_counts']==[0]*8+[3]*3 for row in grouped)
groups = Counter((row['moe_input_id'],tuple(row['graph_modes'])) for row in grouped)
assert {row['moe_ep_rank'] for row in numerical['rejected_count_scope']} == {16}
classification = dict(generated_at_utc=datetime.now(timezone.utc).isoformat(),source_keys=source_checks,
    source_key_classes=dict(Counter(row['classification'] for row in source_checks)),
    source_query_classes=dict((kind,sum(row['queries'] for row in source_checks if row['classification']==kind))
        for kind in sorted({row['classification'] for row in source_checks})),
    grouped_workload=dict(queries=len(grouped),input_mode_groups=len(groups),ep_ranks=sorted({r['ep_rank'] for r in grouped}),
        source_lanes=sorted({r['source_lane'] for r in grouped}),
        queries_by_ep_rank=dict(sorted(Counter(r['ep_rank'] for r in grouped).items())),
        input_mode_groups_by_ep_rank={rank:len({(r['moe_input_id'],tuple(r['graph_modes'])) for r in grouped if r['ep_rank']==rank})
            for rank in sorted({r['ep_rank'] for r in grouped})},
        physical_rows=16,live_rows=sorted({row['source_live_rows'] for row in grouped}),
        ordered_vector=[0]*8+[3]*3,heldout_ep_ranks=[16],same_ordered_vector=True,
        deduplicated_representative_ep_ranks=sorted({r['ep_rank'] for r in missing if r['scope']=='dp_gathered'}),
        rank24_representatives_do_not_describe_all_missing_queries=True,
        observations=grouped),
    original_raw_csvs_read=False,models_fitted_or_queried=False,numerical_review_repeated=False)
support['missing_key_classification']=classification
support['heldout_rejection_workload_overlap'].update(actual_ep_ranks=classification['grouped_workload']['ep_ranks'],
    queries_by_ep_rank=classification['grouped_workload']['queries_by_ep_rank'],heldout_ep_ranks=[16],
    actual_input_mode_groups=len(groups),same_ordered_vector=True)
(OUT/'support_metrics.json').write_text(json.dumps(support,indent=2,allow_nan=False)+'\n')
print(json.dumps({key:classification[key] for key in ('source_key_classes','source_query_classes')},indent=2))
print(json.dumps({key:value for key,value in classification['grouped_workload'].items() if key!='observations'},indent=2))
