"""Recompute completed H20032 review outputs without fitting or querying a model."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import csv
import gzip
import hashlib
import json
import math
import pickle
import platform
import sys

import numpy as np
import sklearn

OUT = Path(__file__).resolve().parent
REPO = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7')
RUN = Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01/results/item2b_h20032_decode_kernel_only_20261030_01')
ANALYSIS = RUN / 'analysis01'
INPUTS = Path('/data/ycfeng/tmp/d31_h20032_supplement_20261030_01/stages/decode_kernel_only/stage/profile_artifacts')
SUPPORT = Path('/data/ycfeng/tmp/d31_decode_support_20261031_01/h200_32')

def read(path):
    return json.loads(path.read_text())

def sha(path):
    with path.open('rb') as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()

def dump(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')

def relative(actual, predicted):
    return None if actual == 0 else abs(predicted - actual) / abs(actual)

def cell(row):
    names = ('moe_input_id', 'moe_layer_ids', 'operator', 'gathered_physical_rows',
             'moe_source_lane_id', 'moe_ep_rank')
    return {name: row[name] for name in names}

def describe(rows):
    valid = [r for r in rows if r['recomputed_relative_error'] is not None]
    worst = max(valid, key=lambda r: r['recomputed_relative_error']) if valid else None
    errors = [r['recomputed_relative_error'] for r in valid]
    return dict(rows=len(rows), relative_error_undefined=len(rows)-len(valid),
                mean_relative_error=float(np.mean(errors)) if errors else None,
                p90_relative_error=float(np.percentile(errors, 90)) if errors else None,
                maximum_relative_error=max(errors) if errors else None,
                maximum_absolute_error_ms=max((r['recomputed_absolute_error_ms'] for r in rows), default=None),
                kernel_count_mismatches=sum(r['actual_kernel_count'] != r['predicted_kernel_count'] for r in rows),
                worst=None if worst is None else {**cell(worst), **{k: worst[k] for k in (
                    'actual_ms', 'predicted_ms', 'recomputed_absolute_error_ms', 'recomputed_relative_error',
                    'actual_kernel_count', 'predicted_kernel_count', 'observation_admitted')}})

def native_counts(item, topk, experts):
    # Enumerate each assignment directly, independently of the runtime interval implementation.
    counts = [0] * experts
    for source in item['source_frames']:
        for start, length in zip(source['context_lens'], source['query_lens']):
            for position in range(start, start + length):
                for choice in range(topk):
                    counts[(position * topk + choice) % experts] += 1
    return counts

def features(counts, width, hidden, expert_hidden, topk):
    counts = np.asarray(counts)
    n = len(counts)
    total = int(counts.sum())
    mean = float(counts.mean())
    probabilities = counts.astype(float) / total + 1e-12 if total else None
    entropy = float(-np.sum(probabilities * np.log2(probabilities + 1e-12))) if total else 0.0
    ordered = np.sort(counts.astype(float))
    gini = float(2 * np.sum((np.arange(n) + 1) * ordered) / (n * total) - (n + 1) / n) if total else 0.0
    return dict(num_tokens=width, total_routed_tokens=total, num_experts_per_device=n,
                hidden_dim=hidden, expert_hidden_dim=expert_hidden, router_topk=topk,
                model_expansion_ratio=expert_hidden/hidden, tokens_per_expert_avg=total/n,
                tokens_to_experts_ratio=total/n, expert_utilization=float(np.sum(counts > 0)/n),
                min_load_ratio=float(counts.min()/mean) if mean else 0.0,
                load_imbalance_cv=float(counts.std()/mean) if mean else 0.0,
                max_load_ratio=float(counts.max()/mean) if mean else 0.0,
                load_entropy=entropy, load_gini_coefficient=gini)

receipt = read(RUN / 'collection.json')
assert receipt['status'] == 'ANALYSIS_COMPLETE' and receipt['analysis_exit_code'] == 0
summary = read(ANALYSIS / 'summary.json')
parts = summary['partitions']
frozen = {split: {r['moe_input_id']: r for r in read(INPUTS / f'moe_inputs_{split}.json')['inputs']}
          for split in ('train', 'heldout')}
assert not set(frozen['train']) & set(frozen['heldout'])
all_inputs = {**frozen['train'], **frozen['heldout']}
config = read(REPO / 'data/config/models/stepfun-ai__Step-5-Preview.json')['text_config']
topk, experts = config['moe_top_k'], config['moe_num_experts']
global_counts = {key: native_counts(item, topk, experts) for key, item in all_inputs.items()}

with (ANALYSIS / 'heldout_predictions.csv').open() as stream:
    rows = list(csv.DictReader(stream))
for row in rows:
    for key in ('actual_ms', 'predicted_ms', 'actual_kernel_count', 'predicted_kernel_count',
                'observation_cv', 'absolute_error_ms', 'relative_error',
                'kernel_count_absolute_error', 'kernel_count_relative_error'):
        row[key] = float(row[key]) if row[key] else None
    for key in ('observation_admitted', 'exact_feature_lookup', 'exact_ordered_counts'):
        row[key] = None if row[key] == '' else row[key] == 'True'
    for key in ('gathered_physical_rows', 'moe_source_lane_id', 'moe_ep_rank'):
        row[key] = int(float(row[key])) if row[key] else None
    row['recomputed_absolute_error_ms'] = abs(row['predicted_ms'] - row['actual_ms'])
    row['recomputed_relative_error'] = relative(row['actual_ms'], row['predicted_ms'])
    for actual, expected in ((row['absolute_error_ms'], row['recomputed_absolute_error_ms']),
                             (row['relative_error'], row['recomputed_relative_error']),
                             (row['kernel_count_absolute_error'], abs(row['predicted_kernel_count']-row['actual_kernel_count'])),
                             (row['kernel_count_relative_error'], relative(row['actual_kernel_count'], row['predicted_kernel_count']))):
        assert actual == expected or math.isclose(actual, expected, abs_tol=1e-15, rel_tol=1e-13)
    assert row['observation_admitted'] == (row['observation_cv'] <= 0.05)
assert len(rows) == summary['heldout_predictions']
assert sum(r['domain_membership']=='inside' for r in rows) == summary['heldout_inside']

# Reuse completed observation admission flags; do not reopen native CSVs or recompute raw CVs.
train_ids = defaultdict(set)
admitted_counts = Counter()
split_counts = Counter()
with (ANALYSIS / 'observations.csv').open() as stream:
    for row in csv.DictReader(stream):
        split_counts[row['split'], row['admitted']] += 1
        if row['split']=='train' and row['admitted']=='True':
            width = frozen['train'][row['moe_input_id']]['gathered_physical_rows']
            key = row['operator'], row['moe_layer_ids'], width
            train_ids[key].add(row['moe_input_id'])
            admitted_counts[key] += 1

cache_audits = []
candidate_rows = []
novel_rows = []
source_keys = defaultdict(set)
histogram_counts = defaultdict(set)
all_vector_counts = defaultdict(set)
for part in parts:
    assert part['fitted']
    key = part['operator'], part['moe_layer_ids'], part['gathered_physical_rows']
    assert set(part['training_input_ids']) == train_ids[key]
    assert part['admitted_train_rows'] == admitted_counts[key]
    assert not set(part['training_input_ids']) & set(frozen['heldout'])
    path = ANALYSIS / part['method'] / 'cache' / f"{part['operator']}_{part['model_hash']}.pkl"
    with path.open('rb') as stream:
        model = pickle.load(stream)
    identity = json.loads(model._frontier_measurement_identity)
    assert identity == part['measurement_identity']
    selected = json.loads(identity['selected_native_metadata'])
    assert selected['gathered_physical_rows'] == part['gathered_physical_rows']
    assert selected['moe_layer_ids'] == part['moe_layer_ids']
    assert selected['moe_prediction_coverage'] == 'operator_curves'
    assert selected['prediction_cluster_type'] == 'decode'
    assert model._frontier_model_hash == part['model_hash']
    metadata_ids = {json.loads(r['routing_input'])['moe_input_id'] for r in model._frontier_moe_physical_rows}
    assert metadata_ids == set(part['training_input_ids'])
    for meta in model._frontier_moe_physical_rows:
        native_input = json.loads(meta['routing_input'])
        assert native_input == frozen['train'][native_input['moe_input_id']]
    count_model = model._frontier_kernel_count_model
    count_identity = json.loads(count_model._frontier_measurement_identity)
    assert json.loads(count_identity['selected_native_metadata']) == selected
    role_identity = model._frontier_layer_cache_identity
    cache_audits.append(dict(operator=key[0], layer=key[1], width=key[2], model_hash=part['model_hash'],
        native_role=selected['prediction_cluster_type'], selected_native_metadata=selected,
        layer_identity=role_identity, metadata_input_ids=len(metadata_ids), metadata_rows=len(model._frontier_moe_physical_rows),
        admitted_rows=part['admitted_train_rows'], training_ids_match=True, heldout_ids_present=0,
        exact_lookup_rows=len(model._frontier_exact_lookup), count_model_hash=count_model._frontier_model_hash))
    group = [r for r in rows if (r['operator'], r['moe_layer_ids'], r['gathered_physical_rows']) == key]
    support = model._frontier_moe_curve_support
    if support.source_local:
        exact = set(model._frontier_exact_lookup)
        source_keys[key] = exact
        for row in group:
            source = frozen['heldout'][row['moe_input_id']]['source_frames'][row['moe_source_lane_id']]
            source_features = dict(num_tokens=source['physical_rows'], live_routing_token_count=len(source['query_lens']))
            feature_key = tuple(float(source_features[k]) for k in model._frontier_feature_names)
            assert row['exact_feature_lookup'] == (feature_key in exact)
    else:
        domain = set(support._domain.observations)
        histograms = {tuple(sorted(v)) for v in domain}
        histogram_counts[part['gathered_physical_rows']].update(histograms)
        all_vector_counts[part['gathered_physical_rows']].update(domain)
        names = model._frontier_feature_names
        template = dict(zip(names, next(iter(model._frontier_exact_lookup))))
        n = int(template['num_experts_per_device'])
        for row in group:
            rank = row['moe_ep_rank']
            counts = tuple(global_counts[row['moe_input_id']][rank*n:(rank+1)*n])
            exact_counts = counts in domain
            known_histogram = tuple(sorted(counts)) in histograms
            values = features(counts, key[2], template['hidden_dim'], template['expert_hidden_dim'], topk)
            feature_key = tuple(float(values[k]) for k in names)
            exact_feature = feature_key in model._frontier_exact_lookup
            assert exact_counts == row['exact_ordered_counts']
            # Empty paths have a dedicated lookup; their flags are already reported separately.
            if any(counts):
                assert exact_feature == row['exact_feature_lookup'], (cell(row), feature_key)
            row['independent_histogram_seen'] = known_histogram
            row['independent_ordered_counts_seen'] = exact_counts
            if not known_histogram or not exact_feature:
                nearest = min(model._frontier_exact_lookup, key=lambda x: max(abs(a-b) for a,b in zip(x,feature_key)))
                changes = {name: dict(query=a, nearest_training=b, absolute_difference=abs(a-b))
                           for name,a,b in zip(names,feature_key,nearest) if a!=b}
                candidate = {**cell(row), 'ordered_counts': list(counts), 'histogram_seen': known_histogram,
                             'ordered_counts_seen': exact_counts, 'exact_feature_lookup': row['exact_feature_lookup'],
                             'nearest_feature_max_absolute_difference': max(abs(a-b) for a,b in zip(nearest,feature_key)),
                             'nearest_feature_differences': changes,
                             **{k:row[k] for k in ('actual_ms','predicted_ms','recomputed_absolute_error_ms','recomputed_relative_error',
                                 'actual_kernel_count','predicted_kernel_count','observation_admitted','domain_membership')}}
                candidate_rows.append(candidate)
            if not known_histogram:
                novel_rows.append(row)
    del model

supported = [r for r in rows if r['domain_membership']=='inside']
qualified = [r for r in supported if r['observation_admitted']]
subsets = dict(supported=supported, supported_and_qualified=qualified,
    supported_but_unqualified=[r for r in supported if not r['observation_admitted']],
    source_local=[r for r in supported if r['moe_frame_scope']=='source_local'],
    source_local_qualified=[r for r in qualified if r['moe_frame_scope']=='source_local'],
    seen_ordered_counts=[r for r in supported if r['exact_ordered_counts'] is True],
    unseen_ordered_counts=[r for r in supported if r['exact_ordered_counts'] is False],
    unseen_counts_exact_feature=[r for r in supported if r['exact_ordered_counts'] is False and r['exact_feature_lookup']],
    estimated_active=[r for r in supported if r['launch_kind']=='active' and not r['exact_feature_lookup']],
    genuinely_unseen_histograms=novel_rows)
by_operator = {}
for name in sorted({(r['operator'],r['moe_layer_ids']) for r in rows}):
    group = [r for r in supported if (r['operator'],r['moe_layer_ids'])==name]
    by_operator['/'.join(name)] = dict(supported=describe(group), qualified=describe([r for r in group if r['observation_admitted']]))
numerical = dict(generated_at_utc=datetime.now(timezone.utc).isoformat(), original_run=str(RUN),
    original_collection_status=receipt['status'], analysis_exit_code=receipt['analysis_exit_code'],
    partition_count=len(parts), fitted_partitions=sum(p['fitted'] for p in parts),
    train_observations=sum(p['train_rows'] for p in parts), qualified_train_observations=sum(p['admitted_train_rows'] for p in parts),
    heldout_observations=sum(p['heldout_rows'] for p in parts), frozen_train_ids=len(frozen['train']),
    frozen_heldout_ids=len(frozen['heldout']), training_heldout_id_overlap=0,
    cache_training_ids_verified=True, cached_physical_inputs_verified=True, raw_native_csvs_read=False,
    models_fitted_or_queried=False, stored_errors_verified=True, subsets={k:describe(v) for k,v in subsets.items()},
    by_operator=by_operator, candidate_rows=candidate_rows, cache_audits=cache_audits,
    single_method_count_pair_check=summary['paired_count_check'], heldout_pair_check=summary['heldout_pair_check'],
    file_evidence={str(p):sha(p) for p in [RUN/'collection.json', ANALYSIS/'summary.json', ANALYSIS/'heldout_predictions.csv',
        ANALYSIS/'observations.csv', INPUTS/'moe_inputs_train.json', INPUTS/'moe_inputs_heldout.json']},
    environment=dict(python=sys.version, executable=sys.executable, numpy=np.__version__, sklearn=sklearn.__version__, platform=platform.platform()))
dump('numerical_metrics.json', numerical)
print(json.dumps({k:v for k,v in numerical.items() if k in ['partition_count','fitted_partitions','subsets']},indent=2))
