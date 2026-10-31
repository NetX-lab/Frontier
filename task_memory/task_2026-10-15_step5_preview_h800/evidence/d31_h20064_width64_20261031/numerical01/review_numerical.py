"""Audit completed width64 numerical outputs without fitting or querying models."""
import ast
from review_common import *

receipt = read(RUN / 'collection.json')
assert (ANALYSIS / 'summary.json').is_file(), 'Collector final summary is required'
assert receipt['job_name'] == 'exp-1031-180029-144035', 'Unexpected measurement job'
assert receipt['status'] in ('ANALYZING', 'ANALYSIS_COMPLETE'), receipt['status']
summary = read(ANALYSIS / 'summary.json')
parts = summary['partitions']
frozen = frozen_inputs()
preparation = read(OUT / 'preparation_metrics.json')
raw_review = read(OUT / 'raw_metrics.json')
for path, expected in preparation['file_evidence'].items():
    assert sha(Path(path)) == expected
config = read(REPO / 'data/config/models/stepfun-ai__Step-5-Preview.json')['text_config']
topk, experts = config['moe_top_k'], config['moe_num_experts']
global_counts = {key:native_counts(item, topk, experts) for split in frozen.values() for key,item in split.items()}
findings = []

def verify(condition, name, context=None):
    if not condition:
        findings.append(dict(check=name, context=context))

def close(actual, expected):
    if actual is None or expected is None:
        return actual is expected
    return math.isclose(actual, expected, abs_tol=1e-15, rel_tol=1e-13)

def observation_cell(row):
    rank = row['moe_ep_rank']
    lane = row['moe_source_lane_id']
    return (row['moe_input_id'], row['moe_frame_scope'],
            None if lane in ('',None) else int(float(lane)),
            None if rank in ('',None) else int(float(rank)))

train_ids = defaultdict(set)
admitted_cells = defaultdict(Counter)
partition_observations = defaultdict(list)
observations = {}
quality = defaultdict(list)
source_quality = defaultdict(list)
with (ANALYSIS / 'observations.csv').open() as stream:
    for row in csv.DictReader(stream):
        item = frozen[row['split']][row['moe_input_id']]
        row['gathered_physical_rows'] = item['gathered_physical_rows']
        row['admitted'] = row['admitted'] == 'True'
        row['reasons'] = ast.literal_eval(row['reasons'])
        for field in ('cv','actual_ms','actual_kernel_count','samples'):
            row[field] = float(row[field]) if row[field] else None
        key = part_key(row)
        full_key = row['split'], key, observation_cell(row)
        verify(full_key not in observations, 'unique_observation', full_key)
        observations[full_key] = row
        partition_observations[row['split'],key].append(row)
        quality[row['split']].append(row)
        verify(row['admitted'] == (not row['reasons']), 'admission_reason_agreement', full_key)
        if row['admitted']:
            verify(row['cv'] is not None and 0 <= row['cv'] <= .05 and row['samples'] == 20
                   and row['actual_kernel_count'] > 0 and row['actual_kernel_count'].is_integer(),
                   'admitted_cv_samples_counts', full_key)
        if row['split'] == 'train':
            if row['admitted']:
                train_ids[key].add(row['moe_input_id'])
                admitted_cells[key][observation_cell(row)] += 1
            if row['moe_frame_scope'] == 'source_local':
                source = item['source_frames'][int(float(row['moe_source_lane_id']))]
                source_key = (*key,source['physical_rows'],sum(source['query_lens']),source['gating_runtime_context'])
                source_quality[source_key].append(row)

with (ANALYSIS / 'heldout_predictions.csv').open() as stream:
    rows = list(csv.DictReader(stream))
for row in rows:
    for field in ('actual_ms','predicted_ms','actual_kernel_count','predicted_kernel_count','observation_cv',
                  'absolute_error_ms','relative_error','kernel_count_absolute_error','kernel_count_relative_error'):
        row[field] = float(row[field]) if row.get(field) else None
    for field in ('observation_admitted','exact_feature_lookup','exact_ordered_counts'):
        row[field] = None if not row.get(field) else row[field] == 'True'
    for field in ('gathered_physical_rows','moe_source_lane_id','moe_ep_rank'):
        row[field] = int(float(row[field])) if row[field] else None
    obs = observations['heldout',part_key(row),observation_cell(row)]
    verify(row['observation_admitted'] == obs['admitted'] and close(row['observation_cv'],obs['cv'])
           and close(row['actual_ms'],obs['actual_ms']) and close(row['actual_kernel_count'],obs['actual_kernel_count']),
           'prediction_observation_identity',cell(row))
    supported = row['domain_membership'] == 'inside'
    verify(supported == (row['predicted_ms'] is not None and row['predicted_kernel_count'] is not None),
           'prediction_support_agreement',cell(row))
    row['recomputed_absolute_error_ms'] = None
    row['recomputed_relative_error'] = None
    if supported:
        verify(math.isfinite(row['predicted_ms']) and row['predicted_ms'] > 0
               and math.isfinite(row['predicted_kernel_count']) and row['predicted_kernel_count'] > 0
               and row['predicted_kernel_count'].is_integer(),'valid_prediction',cell(row))
        row['recomputed_absolute_error_ms'] = abs(row['predicted_ms']-row['actual_ms'])
        row['recomputed_relative_error'] = relative(row['actual_ms'],row['predicted_ms'])
        expected = (row['recomputed_absolute_error_ms'],row['recomputed_relative_error'],
                    abs(row['predicted_kernel_count']-row['actual_kernel_count']),
                    relative(row['actual_kernel_count'],row['predicted_kernel_count']))
        for name,value in zip(('absolute_error_ms','relative_error','kernel_count_absolute_error','kernel_count_relative_error'),expected):
            verify(close(row[name],value),'stored_error_arithmetic',dict(**cell(row),field=name,stored=row[name],recomputed=value))

widths = {x['gathered_physical_rows'] for x in frozen['train'].values()}
operators = {'3-87':('moe_gating_linear','moe_gating_routing_topk','moe_input_quantize','moe_grouped_gemm'),
             '88-90':('moe_gating_linear','moe_gating_routing_topk','moe_grouped_gemm')}
expected_parts = {(operator,layer,width) for width in widths for layer,ops in operators.items() for operator in ops}
verify(len(parts) == len(expected_parts) == 7 and {part_key(p) for p in parts} == expected_parts,'complete_partition_set')
verify(len(rows) == summary['heldout_predictions'] == preparation['expected_heldout_observations'],'heldout_row_total')
verify(len(observations) == summary['observations'] == preparation['expected_train_observations']+len(rows),'observation_total')
verify(sum(r['domain_membership']=='inside' for r in rows) == summary['heldout_inside'],'supported_row_total')
verify(sum(r['admitted'] for r in observations.values()) == summary['admitted_observations'],'admitted_observation_total')

cache_audits, candidate_rows = [], []
domain_checks = []
domain_results = {}

def independent_domain(domain, query):
    """Check a finite held-out count vector with an independent unscaled LP."""
    from scipy.optimize import linprog
    if query in domain:
        return dict(inside=True, exact=True, maximum_residual=0.0)
    points = np.asarray(sorted(domain),dtype=float)
    matrix = np.vstack((np.ones(len(points)),points.T))
    target = np.asarray((1,*query),dtype=float)
    fit = linprog(np.zeros(len(points)),A_eq=matrix,b_eq=target,bounds=(0,None),method='highs')
    residual = float(np.max(np.abs(matrix@fit.x-target))) if fit.success else None
    inside = bool(fit.success and np.min(fit.x) >= -1e-7 and residual <= 1e-7)
    return dict(inside=inside,exact=False,solver_status=int(fit.status),maximum_residual=residual,
        nonzero_weights=[] if not fit.success else [dict(point=points[i].astype(int).tolist(),weight=float(w))
            for i,w in enumerate(fit.x) if w > 1e-12])

for part in parts:
    key = part_key(part)
    train = partition_observations['train',key]
    heldout = partition_observations['heldout',key]
    verify(part['train_rows'] == len(train) and part['heldout_rows'] == len(heldout)
           and part['admitted_train_rows'] == sum(r['admitted'] for r in train),'partition_counts',key)
    group = [r for r in rows if part_key(r) == key]
    if not part['fitted']:
        verify(all(r['domain_membership']=='unavailable' for r in group),'unfitted_predictions',key)
        continue
    verify(set(part['training_input_ids']) == train_ids[key],'partition_training_ids',key)
    verify(not set(part['training_input_ids']) & frozen['heldout'].keys(),'partition_training_isolation',key)
    path = ANALYSIS / part['method'] / 'cache' / f"{part['operator']}_{part['model_hash']}.pkl"
    with path.open('rb') as stream:
        model = pickle.load(stream)
    identity = json.loads(model._frontier_measurement_identity)
    selected = json.loads(identity['selected_native_metadata'])
    native_source_hash = hashlib.sha256(json.dumps(identity['native_source'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    verify(native_source_hash in raw_review['native_sources'],'cache_full_native_generation_matches_raw',key)
    verify(selected['native_binding'] in raw_review['native_bindings'][key[1]],'cache_native_binding_matches_raw',key)
    verify(identity == part['measurement_identity'] and model._frontier_model_hash == part['model_hash'],
           'cache_identity',key)
    verify(selected['prediction_cluster_type'] == 'decode' and selected['gathered_physical_rows'] == key[2]
           and selected['moe_layer_ids'] == key[1] and selected['moe_prediction_coverage']=='operator_curves',
           'cache_role_width_layer',key)
    metadata_ids = set()
    admitted_vectors = set()
    for meta in model._frontier_moe_physical_rows:
        item = json.loads(meta['routing_input'])
        metadata_ids.add(item['moe_input_id'])
        verify(item == frozen['train'].get(item['moe_input_id']),'cache_frozen_training_bytes',key)
        if meta['moe_frame_scope'] == 'dp_gathered':
            rank = int(meta['moe_ep_rank'])
            local = experts // 32
            admitted_vectors.add(tuple(global_counts[item['moe_input_id']][rank*local:(rank+1)*local]))
    verify(metadata_ids == train_ids[key] and not metadata_ids & frozen['heldout'].keys(),'cache_training_ids',key)
    verify(metadata_cells(model) == admitted_cells[key],'cache_admitted_physical_cells',key)
    count_model = model._frontier_kernel_count_model
    count_identity = json.loads(count_model._frontier_measurement_identity)
    verify(json.loads(count_identity['selected_native_metadata']) == selected,'count_model_native_identity',key)
    verify(count_identity['native_source'] == identity['native_source'],'count_model_generation_identity',key)
    verify(metadata_cells(count_model) == admitted_cells[key],'count_model_admitted_physical_cells',key)
    support = model._frontier_moe_curve_support
    names = model._frontier_feature_names
    domain = set() if support.source_local else set(support._domain.observations)
    if not support.source_local:
        verify(domain == admitted_vectors,'admitted_ordered_count_domain',key)
    histograms = {tuple(sorted(vector)) for vector in domain}
    cache_audits.append(dict(operator=key[0],layer=key[1],width=key[2],model_hash=part['model_hash'],
        model_sha256=sha(path),native_role=selected['prediction_cluster_type'],selected_native_metadata=selected,
        layer_identity=model._frontier_layer_cache_identity,metadata_rows=len(model._frontier_moe_physical_rows),
        metadata_input_ids=len(metadata_ids),admitted_rows=part['admitted_train_rows'],
        training_ids_match=metadata_ids==train_ids[key],heldout_ids_present=len(metadata_ids & frozen['heldout'].keys()),
        exact_lookup_rows=len(model._frontier_exact_lookup),ordered_vectors=len(domain),histograms=len(histograms),
        count_model_hash=count_model._frontier_model_hash,native_source_sha256=native_source_hash,
        profile_generation=identity['native_source']['profile_generation'],
        formerly_missing_ordered_vector_admitted=None if support.source_local else ((0,)*8+(3,)*3 in domain)))
    for row in group:
        item = frozen['heldout'][row['moe_input_id']]
        ordered = None
        if support.source_local:
            source = item['source_frames'][row['moe_source_lane_id']]
            values = dict(num_tokens=source['physical_rows'],live_routing_token_count=sum(source['query_lens']))
            exact = model._frontier_exact_lookup
        else:
            dimensions = support._dimensions
            n = dimensions['num_experts_per_device']
            rank = row['moe_ep_rank']
            ordered = tuple(global_counts[row['moe_input_id']][rank*n:(rank+1)*n])
            domain_key = key,ordered
            if domain_key not in domain_results:
                domain_results[domain_key] = independent_domain(domain,ordered)
                domain_checks.append(dict(operator=key[0],layer=key[1],width=key[2],ordered_counts=ordered,
                    **domain_results[domain_key]))
            if row['domain_membership']=='inside':
                verify(domain_results[domain_key]['inside'],'independent_heldout_ordered_domain',cell(row))
            elif row['prediction_error']=='MoE expert query is outside the measured ordered-count domain':
                verify(not domain_results[domain_key]['inside'],'independent_rejected_ordered_domain',cell(row))
            values = features(ordered,key[2],dimensions['hidden_dim'],dimensions['expert_hidden_dim'],topk)
            row['independent_ordered_counts_seen'] = ordered in domain
            row['independent_histogram_seen'] = tuple(sorted(ordered)) in histograms
            exact = model._frontier_exact_lookup
            if not any(ordered):
                all_dummy = not any(sum(s['query_lens']) for s in item['source_frames'])
                exact = support._empty_exact.get(all_dummy,({},{}))[0]
            if row['domain_membership'] == 'inside':
                verify(row['exact_ordered_counts'] == (ordered in domain),'ordered_count_flag',cell(row))
        feature_key = tuple(float(values[name]) for name in names)
        exact_feature = feature_key in exact
        row['independent_exact_feature'] = exact_feature
        if row['domain_membership'] == 'inside':
            verify(row['exact_feature_lookup'] == exact_feature,'exact_feature_flag',cell(row))
        if ordered is not None and (not row['independent_histogram_seen'] or not exact_feature):
            nearest = min(exact,key=lambda v:max(abs(a-b) for a,b in zip(v,feature_key))) if exact else None
            differences = {} if nearest is None else {name:dict(query=a,nearest_training=b,absolute_difference=abs(a-b))
                          for name,a,b in zip(names,feature_key,nearest) if a != b}
            distance = max((d['absolute_difference'] for d in differences.values()),default=0.0) if nearest is not None else None
            row['floating_point_only_feature_difference'] = bool(row['independent_histogram_seen'] and not exact_feature
                                                                  and distance is not None and distance <= 1e-12)
            candidate_rows.append(dict(**cell(row),ordered_counts=list(ordered),histogram_seen=row['independent_histogram_seen'],
                ordered_counts_seen=row['independent_ordered_counts_seen'],exact_feature_lookup=exact_feature,
                floating_point_only_feature_difference=row['floating_point_only_feature_difference'],
                nearest_feature_max_absolute_difference=distance,nearest_feature_differences=differences,
                **{name:row[name] for name in ('actual_ms','predicted_ms','recomputed_absolute_error_ms','recomputed_relative_error',
                    'actual_kernel_count','predicted_kernel_count','observation_admitted','domain_membership','prediction_error')}))
    del model

supported = [r for r in rows if r['domain_membership']=='inside']
qualified = [r for r in supported if r['observation_admitted']]
subsets = dict(supported=supported,supported_and_qualified=qualified,
    supported_but_unqualified=[r for r in supported if not r['observation_admitted']],
    unsupported=[r for r in rows if r['domain_membership']!='inside'],
    source_local=[r for r in supported if r['moe_frame_scope']=='source_local'],
    source_local_qualified=[r for r in qualified if r['moe_frame_scope']=='source_local'],
    seen_ordered_counts=[r for r in supported if r['exact_ordered_counts'] is True],
    unseen_ordered_counts=[r for r in supported if r['exact_ordered_counts'] is False],
    unseen_counts_exact_feature=[r for r in supported if r['exact_ordered_counts'] is False and r['exact_feature_lookup']],
    estimated_active=[r for r in supported if r.get('launch_kind')=='active' and r['exact_feature_lookup'] is False],
    floating_point_only_feature_difference=[r for r in supported if r.get('floating_point_only_feature_difference')],
    genuinely_unseen_histograms=[r for r in supported if r.get('independent_histogram_seen') is False],
    genuinely_unseen_histograms_qualified=[r for r in qualified if r.get('independent_histogram_seen') is False])
verify(len(subsets['unseen_ordered_counts']) == summary['heldout_nonexact_count_predictions'],'nonexact_count_total')
verify(len(subsets['estimated_active']) == summary['heldout_estimated_active_predictions'],'estimated_active_total')
quality_metrics = {}
for split,group in quality.items():
    admitted = [r for r in group if r['admitted']]
    quality_metrics[split] = dict(observations=len(group),admitted=len(admitted),rejected=len(group)-len(admitted),
        maximum_admitted_cv=max((r['cv'] for r in admitted),default=None),
        reasons=dict(Counter(reason for r in group for reason in r['reasons'])),
        by_operator=[dict(operator=op,layer=layer,observations=sum(r['operator']==op and r['moe_layer_ids']==layer for r in group),
            admitted=sum(r['operator']==op and r['moe_layer_ids']==layer and r['admitted'] for r in group))
            for op,layer in sorted({(r['operator'],r['moe_layer_ids']) for r in group})])
source_keys = [dict(operator=k[0],layer=k[1],width=k[2],physical_rows=k[3],live_rows=k[4],gating_context=k[5],
    train_observations=len(group),admitted_train_observations=sum(r['admitted'] for r in group),
    minimum_cv=min((r['cv'] for r in group if r['cv'] is not None),default=None),
    maximum_cv=max((r['cv'] for r in group if r['cv'] is not None),default=None),
    rejection_reasons=dict(Counter(reason for r in group for reason in r['reasons']))) for k,group in sorted(source_quality.items())]
result = dict(generated_at_utc=datetime.now(timezone.utc).isoformat(),original_run=str(RUN),
    original_collection_status=receipt['status'],analysis_exit_code=receipt.get('analysis_exit_code'),
    findings=findings,review_checks_pass=not findings,partition_count=len(parts),fitted_partitions=sum(p['fitted'] for p in parts),
    unfitted_partitions=[{k:v for k,v in p.items() if k not in ('measurement_identity','native_binding')} for p in parts if not p['fitted']],
    frozen_train_ids=len(frozen['train']),frozen_heldout_ids=len(frozen['heldout']),training_heldout_id_overlap=0,
    quality=quality_metrics,subsets={key:describe(group) for key,group in subsets.items()},
    by_operator={'/'.join(key):dict(supported=describe([r for r in supported if (r['operator'],r['moe_layer_ids'])==key]),
        qualified=describe([r for r in qualified if (r['operator'],r['moe_layer_ids'])==key]))
        for key in sorted({(r['operator'],r['moe_layer_ids']) for r in rows})},
    candidate_rows=candidate_rows,cache_audits=cache_audits,source_training_keys=source_keys,
    independent_heldout_domain_checks=domain_checks,
    raw_quality_review_pass=raw_review['review_checks_pass'],
    unsupported_rows=[{key:r[key] for key in (*cell(r),'domain_membership','prediction_error','observation_admitted','observation_cv')}
        for r in rows if r['domain_membership']!='inside'],
    single_method_count_pair_check=summary['paired_count_check'],heldout_pair_check=summary['heldout_pair_check'],
    raw_native_csvs_read=False,models_fitted_or_queried=False,raw_cv_reextracted=False,
    source_schedule='balanced',native_profile_routing='position_cyclic',actual_position_priced_schedule_checked=False,
    file_evidence={str(path):sha(path) for path in (RUN/'collection.json',ANALYSIS/'summary.json',ANALYSIS/'observations.csv',
        ANALYSIS/'heldout_predictions.csv',INPUTS/'moe_inputs_train.json',INPUTS/'moe_inputs_heldout.json')},
    environment=dict(python=sys.version,executable=sys.executable,numpy=np.__version__,sklearn=sklearn.__version__))
dump('numerical_metrics.json',result)
print(json.dumps({key:result[key] for key in ('review_checks_pass','findings','partition_count','fitted_partitions','quality','subsets')},indent=2))
