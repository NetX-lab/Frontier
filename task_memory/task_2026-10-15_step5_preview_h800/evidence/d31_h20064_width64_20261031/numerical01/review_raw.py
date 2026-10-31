"""Stream each newly collected CSV once to verify identities and quality arithmetic."""
import ast
from review_common import *

csv.field_size_limit(sys.maxsize)
receipt = read(RUN / 'collection.json')
assert receipt['status'] == 'ANALYSIS_COMPLETE', receipt['status']
assert receipt['job_name'] == 'exp-1031-180029-144035'
plan = read(INPUTS / 'profile_plan.json')
frozen = frozen_inputs()
config = read(REPO / 'data/config/models/stepfun-ai__Step-5-Preview.json')['text_config']
counts = {key:native_counts(item,config['moe_top_k'],config['moe_num_experts'])
          for items in frozen.values() for key,item in items.items()}
observations = {}
findings = []

def verify(condition, check, context=None):
    if not condition:
        findings.append(dict(check=check,context=context))

def number(value):
    return None if value in ('', None) else int(float(value))

def equal(left, right):
    return (left is right) if left is None or right is None else (
        math.isclose(left, right, rel_tol=1e-13, abs_tol=1e-15) or math.isnan(left) and math.isnan(right))

with (ANALYSIS / 'observations.csv').open() as stream:
    for row in csv.DictReader(stream):
        key = (row['split'],row['moe_input_id'],row['moe_layer_ids'],row['moe_frame_scope'],
               number(row['moe_source_lane_id']),number(row['moe_ep_rank']),row['operator'])
        verify(key not in observations,'unique_observation_key',key)
        observations[key] = row

files, rejections, native_sources, native_bindings, checked = [], [], {}, {}, set()
physical = {}
quality = defaultdict(Counter)
kernel_counts = defaultdict(Counter)
for split, expected in (('train',2448),('heldout',144)):
    record = next(f for f in receipt['files'] if '/'+split+'/' in f['path'])
    path = Path(record['path'])
    digest = hashlib.sha256()
    cells = set()
    def lines(stream):
        for line in stream:
            digest.update(line)
            yield line.decode('utf-8')
    with path.open('rb') as stream:
        for row in csv.DictReader(lines(stream)):
            item = json.loads(row['routing_input'])
            input_id, layer, scope = row['moe_input_id'],row['moe_layer_ids'],row['moe_frame_scope']
            lane, rank = number(row['moe_source_lane_id']), number(row['moe_ep_rank'])
            cell_id = (input_id,layer,scope,lane,rank)
            verify(cell_id not in cells,'unique_physical_cell',cell_id)
            cells.add(cell_id)
            verify(item == frozen[split].get(input_id),'raw_frozen_input_identity',cell_id)
            verify(int(row['gathered_physical_rows']) == 64,'raw_width',cell_id)
            verify(row['measurement_type'] == 'KERNEL_ONLY' and row['evidence_kind'] == 'native_measurement'
                   and row['moe_prediction_coverage'] == 'operator_curves','raw_measurement_identity',cell_id)
            shared = json.loads(row['native_facts'])['shared']
            encoded = json.dumps(shared,sort_keys=True,separators=(',',':'))
            source_sha = hashlib.sha256(encoded.encode()).hexdigest()
            native_sources[source_sha] = shared
            native_bindings.setdefault(layer,set()).add(row['native_binding'])
            verify(shared['profile_generation'] == plan['generation']
                   and shared['model_config_revision'] == plan['model_config_revision']
                   and shared['model_config_sha256'] == plan['model_config_sha256']
                   and shared['native_reference'] == plan['native_reference'],'raw_generation_and_native_source',cell_id)
            verify(row['source_revision'] == plan['source']['commit'],'raw_source_revision',cell_id)
            if scope == 'source_local':
                source = item['source_frames'][lane]
                verify(rank is None and int(row['num_tokens']) == source['physical_rows']
                       and int(row['live_routing_token_count']) == sum(source['query_lens']),
                       'raw_source_rows',cell_id)
                operators = ['moe_gating_linear','moe_gating_routing_topk']
                if layer == '3-87':
                    operators.append('moe_input_quantize')
            else:
                verify(scope == 'dp_gathered' and lane == rank//8,'raw_rank_lane',cell_id)
                verify(json.loads(row['expert_token_counts']) == counts[input_id][rank*11:(rank+1)*11],
                       'raw_position_cyclic_counts',cell_id)
                operators = ['moe_grouped_gemm']
            for op in operators:
                prefix = 'time_stats.'+op+'.'
                minimum, maximum, mean, median, std, samples, kernels = (
                    float(row[prefix+k]) for k in ('min','max','mean','median','std','count','kernel_count'))
                finite = all(math.isfinite(x) for x in (minimum,maximum,mean,median,std,samples,kernels))
                cv = std/mean if math.isfinite(mean) and mean > 0 and math.isfinite(std) else None
                reasons = []
                if not finite:
                    reasons.append('nonfinite_statistic')
                if finite and not (0 < minimum <= mean <= maximum and minimum <= median <= maximum and std >= 0):
                    reasons.append('invalid_duration_statistics')
                if samples != 20:
                    reasons.append('sample_count')
                if not math.isfinite(kernels) or kernels <= 0 or not kernels.is_integer():
                    reasons.append('kernel_count')
                if cv is None or cv < 0 or cv > .05:
                    reasons.append('cv')
                key = (split,*cell_id,op)
                obs = observations[key]
                verify(equal(cv,float(obs['cv']) if obs['cv'] else None),'raw_cv_arithmetic',key)
                for field, actual in (('actual_ms',median),('actual_kernel_count',kernels),('samples',samples)):
                    verify(equal(actual,float(obs[field])),'raw_observation_value',dict(key=key,field=field))
                verify(ast.literal_eval(obs['reasons']) == reasons and (obs['admitted']=='True') == (not reasons),
                       'raw_quality_reason_and_admission',key)
                checked.add(key)
                quality[split]['observations'] += 1
                quality[split]['admitted' if not reasons else 'rejected'] += 1
                kernel_counts[split+'/'+layer+'/'+op][str(kernels)] += 1
                if reasons:
                    rejections.append(dict(split=split,moe_input_id=input_id,moe_layer_ids=layer,
                        moe_frame_scope=scope,moe_source_lane_id=lane,moe_ep_rank=rank,operator=op,
                        cv=cv,samples=samples,actual_ms=median,actual_kernel_count=kernels,reasons=reasons))
    expected_cells = {(key,layer,'source_local',lane,None) for key in frozen[split]
                      for layer in ('3-87','88-90') for lane in range(4)}
    expected_cells |= {(key,layer,'dp_gathered',rank//8,rank) for key in frozen[split]
                       for layer in ('3-87','88-90') for rank in range(32)}
    verify(cells == expected_cells and len(cells) == expected,'complete_physical_inventory',split)
    verify(digest.hexdigest() == record['sha256'] and path.stat().st_size == record['bytes'],
           'single_pass_raw_hash_and_size',split)
    physical[split] = len(cells)
    files.append(dict(path=str(path),bytes=path.stat().st_size,sha256=digest.hexdigest(),physical_cells=len(cells)))
verify(checked == set(observations),'raw_complete_operator_inventory')
verify(len(native_sources)==1 and all(len(x)==1 for x in native_bindings.values()),'one_generation_and_binding_per_layer')
pins = {}
for line in (INPUTS / 'installed_source_pins.txt').read_text().splitlines():
    checksum, filename = line.split(None,1)
    pins[filename.removeprefix('/usr/local/lib/python3.12/dist-packages/')] = checksum
for source_sha,shared in native_sources.items():
    verify(shared['installed_source_hashes'] == pins,'raw_installed_hashes_match_frozen_source_listing',source_sha)
    verify(shared['native_source_receipt_sha256'] == sha(INPUTS/'native_installed_sources.json'),
           'raw_native_source_receipt_matches_stage',source_sha)
    verify(shared['native_derivation_manifest_sha256'] == sha(INPUTS/'derivation_manifest.json'),
           'raw_native_derivation_matches_stage',source_sha)
result = dict(generated_at_utc=datetime.now(timezone.utc).isoformat(),review_checks_pass=not findings,
    findings=findings,files=files,physical_cells=physical,quality=dict(quality),
    rejected_observations=rejections,native_sources=native_sources,
    native_bindings={k:sorted(v) for k,v in native_bindings.items()},kernel_counts=dict(kernel_counts),
    limitation='CV is recomputed from exported native mean/std. Individual timing samples are not reconstructed.',
    raw_scans_per_file=1,original_data_read_or_recovered=False,models_fitted_or_queried=False)
dump('raw_metrics.json',result)
print(json.dumps({k:result[k] for k in ('review_checks_pass','findings','physical_cells','quality')},indent=2))
