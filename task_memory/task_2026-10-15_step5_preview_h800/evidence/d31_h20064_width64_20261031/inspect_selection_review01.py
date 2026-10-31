"""Inspect recorded selection provenance without selecting, fitting, or querying models."""
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SUPPORT = Path('/data/ycfeng/tmp/d31_decode_support_20261031_01/h200_64/support01')
OLD = Path('/data/ycfeng/tmp/d31_h20064_supplement_20261030_01/stages/decode_kernel_only/stage/profile_artifacts')

def read(path):
    return json.loads(path.read_text())

def semantics(item):
    return json.dumps({k: v for k, v in item.items() if k != 'moe_input_id'}, sort_keys=True)

def positions(item):
    return tuple((frame['physical_rows'], frame['gating_runtime_context'], tuple(sorted(
        position for start, length in zip(frame['context_lens'], frame['query_lens'])
        for position in range(start, start + length)))) for frame in item['source_frames'])

original = {item['moe_input_id']: item for item in read(SUPPORT / 'decode_inputs.json')['inputs']}
train = read(ROOT / 'train_inputs.json')['inputs']
heldout = read(ROOT / 'heldout_inputs.json')['inputs']
summary = read(ROOT / 'selection_summary.json')
assert len(train) == len({item['moe_input_id'] for item in train}) == 34
assert len(heldout) == 2
assert {item['moe_input_id'] for item in train}.isdisjoint(item['moe_input_id'] for item in heldout)
assert all(item == original[item['moe_input_id']] for item in train)
assert all(item['gathered_physical_rows'] == 64 for item in train + heldout)
old_heldout = read(OLD / 'moe_inputs_heldout.json')['inputs']
semantic_train = {semantics(item) for item in train}
train_old_heldout_overlap = [item['moe_input_id'] for item in old_heldout if semantics(item) in semantic_train]
new_heldout_overlap = [item['moe_input_id'] for item in heldout if semantics(item) in semantic_train]
width_counts = defaultdict(dict)
source_keys = set()
empty_kinds = set()
native_bindings = defaultdict(set)
totals = Counter()
with gzip.open(SUPPORT / 'queries.jsonl.gz', 'rt') as stream:
    for line in stream:
        row = json.loads(line)
        if row['role'] != 'DECODE' or row['method'] != 'KERNEL_ONLY':
            continue
        totals['decode_kernel_only'] += 1
        if row['gathered_physical_rows'] != 64:
            continue
        totals['width64'] += 1
        native_bindings[row['moe_layer_ids']].add(json.dumps(row['native_binding'], sort_keys=True))
        if row['scope'] == 'source_local':
            source_keys.add((row['source_physical_rows'], row['source_live_rows'], row['gating_context']))
        else:
            point = tuple(row['ordered_local_counts'])
            prior = width_counts[row['moe_input_id']].setdefault(row['ep_rank'], point)
            assert prior == point
            if not any(point):
                empty_kinds.add(row['all_dummy'])
        if not row['supported']:
            totals['width64_missing'] += 1
all_points = set().union(*(set(counts.values()) for counts in width_counts.values()))
train_points = set().union(*(set(width_counts[item['moe_input_id']].values()) for item in train))
train_keys = {(frame['physical_rows'], sum(frame['query_lens']), frame['gating_runtime_context'])
              for item in train for frame in item['source_frames']}
train_empty_kinds = {not any(sum(frame['query_lens']) for frame in item['source_frames'])
                    for item in train if any(not any(point) for point in width_counts[item['moe_input_id']].values())}
assert source_keys == train_keys == {tuple(key) for key in summary['source_keys']}
assert empty_kinds <= train_empty_kinds
assert len(all_points) == summary['all_consumed_count_vectors']
assert len(train_points) == summary['selection']['new_training_count_vectors']
assert all(set(counts) == set(range(32)) for counts in width_counts.values())
seed_id = summary['heldout']['origin_input_id']
assert semantics(heldout[0]) == semantics(original[seed_id])
assert positions(heldout[0]) == positions(heldout[1])
unseen = set(width_counts[seed_id].values()) - train_points
histograms = {tuple(sorted(point)) for point in train_points}
unseen_histograms = {tuple(sorted(point)) for point in width_counts[seed_id].values()} - histograms
missing_vector = (0,) * 8 + (3,) * 3
result = dict(
    original_query_totals=dict(totals), width64_input_owners=len(width_counts),
    required_source_keys=sorted(source_keys), actual_empty_kinds=sorted(empty_kinds),
    selected_empty_kinds=sorted(train_empty_kinds), all_count_vectors=len(all_points),
    selected_exact_count_vectors=len(train_points),
    native_bindings_per_layer={layer: len(values) for layer, values in native_bindings.items()},
    selected_training_records_equal_original_inputs=True,
    training_original_heldout_semantic_overlap=train_old_heldout_overlap,
    new_heldout_training_semantic_overlap=new_heldout_overlap,
    heldout_origin=seed_id, heldout_source_lane_position_multisets_equal=True,
    heldout_unseen_ordered_counts=sorted(unseen),
    heldout_unseen_histograms=sorted(unseen_histograms),
    originally_missing_vector_selected_exactly=missing_vector in train_points,
    originally_missing_vector_training_owners=[item['moe_input_id'] for item in train
        if missing_vector in width_counts[item['moe_input_id']].values()],
    expected_physical_cells={'train': len(train) * 2 * (4 + 32), 'heldout': len(heldout) * 2 * (4 + 32)},
    model_fit=False, model_support_query=False, selection_repeated=False, domain_solver_run=False)
(ROOT / 'selection_review_evidence01.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
