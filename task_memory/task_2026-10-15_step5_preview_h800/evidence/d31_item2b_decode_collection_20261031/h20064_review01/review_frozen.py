"""Inspect frozen decode inputs and one completed cache of each operator family."""
from review_common import *

frozen = frozen_inputs()
config_path = REPO / 'data/config/models/stepfun-ai__Step-5-Preview.json'
config = read(config_path)['text_config']
topk, experts, ep = config['moe_top_k'], config['moe_num_experts'], 32
local_experts = experts // ep
counts = {split: {key: native_counts(item, topk, experts) for key, item in items.items()}
          for split, items in frozen.items()}
training_vectors = defaultdict(set)
training_histograms = defaultdict(set)
for key, values in counts['train'].items():
    width = frozen['train'][key]['gathered_physical_rows']
    for rank in range(ep):
        vector = tuple(values[rank*local_experts:(rank+1)*local_experts])
        training_vectors[width].add(vector)
        training_histograms[width].add(tuple(sorted(vector)))
heldout = []
for key, values in counts['heldout'].items():
    width = frozen['heldout'][key]['gathered_physical_rows']
    ranks = []
    for rank in range(ep):
        vector = tuple(values[rank*local_experts:(rank+1)*local_experts])
        ranks.append(dict(rank=rank, ordered_counts=list(vector),
            ordered_counts_seen_in_frozen_train=vector in training_vectors[width],
            histogram_seen_in_frozen_train=tuple(sorted(vector)) in training_histograms[width]))
    heldout.append(dict(moe_input_id=key, width=width, ranks=ranks))

parts_path = ANALYSIS / 'KERNEL_ONLY/partitions.json'
parts = read(parts_path)
# This is a fixed, small metadata sample, not a progress poll or a numerical evaluation.
selected = parts[:4]
cache_audits = []
for part in selected:
    assert part['fitted']
    path = ANALYSIS / part['method'] / 'cache' / f"{part['operator']}_{part['model_hash']}.pkl"
    with path.open('rb') as stream:
        model = pickle.load(stream)
    identity = json.loads(model._frontier_measurement_identity)
    assert identity == part['measurement_identity']
    native = json.loads(identity['selected_native_metadata'])
    assert native['prediction_cluster_type'] == 'decode'
    assert native['gathered_physical_rows'] == part['gathered_physical_rows']
    ids = set()
    for meta in model._frontier_moe_physical_rows:
        item = json.loads(meta['routing_input'])
        ids.add(item['moe_input_id'])
        assert item == frozen['train'][item['moe_input_id']]
    assert ids == set(part['training_input_ids'])
    assert not ids & frozen['heldout'].keys()
    cache_audits.append(dict(operator=part['operator'], layer=part['moe_layer_ids'],
        width=part['gathered_physical_rows'], admitted_rows=part['admitted_train_rows'],
        metadata_rows=len(model._frontier_moe_physical_rows), training_ids=len(ids),
        native_role=native['prediction_cluster_type'], model_sha256=sha(path)))

def shape(item):
    return json.dumps({key:value for key,value in item.items() if key != 'moe_input_id'}, sort_keys=True)

train_shapes = {shape(item) for item in frozen['train'].values()}
result = dict(generated_at_utc=datetime.now(timezone.utc).isoformat(), state='PREPARATION_COMPLETE_FINAL_RESULTS_PENDING',
    original_run=str(RUN), train_inputs=len(frozen['train']), heldout_inputs=len(frozen['heldout']),
    train_width_counts=dict(sorted(Counter(x['gathered_physical_rows'] for x in frozen['train'].values()).items())),
    heldout_width_counts=dict(sorted(Counter(x['gathered_physical_rows'] for x in frozen['heldout'].values()).items())),
    overlapping_ids=[], heldout_same_physical_input_as_train=[key for key,item in frozen['heldout'].items() if shape(item) in train_shapes],
    dp_size=4, ep_size=ep, total_experts=experts, local_experts=local_experts, router_topk=topk,
    expected_partitions=49, expected_operator_observations_per_input=84,
    expected_train_observations=len(frozen['train'])*84, expected_heldout_observations=len(frozen['heldout'])*84,
    expected_train_physical_rows=len(frozen['train'])*2*(4+ep),
    expected_heldout_physical_rows=len(frozen['heldout'])*2*(4+ep),
    native_counts_basis='Direct enumeration of frozen position-cyclic token assignments; no runtime support query',
    novelty_qualification='Frozen training candidates only; admitted cache domains are checked after original fit completion',
    heldout_count_vectors=heldout, completed_cache_metadata_sample=cache_audits,
    raw_native_csvs_read=False, models_fitted_or_queried=False,
    file_evidence={str(path):sha(path) for path in [config_path, INPUTS/'moe_inputs_train.json', INPUTS/'moe_inputs_heldout.json']})
dump('preparation_metrics.json', result)
print(json.dumps({key:result[key] for key in ('train_inputs','heldout_inputs','train_width_counts','heldout_width_counts',
    'expected_train_observations','expected_heldout_observations','heldout_same_physical_input_as_train')},indent=2))
