"""Recompute completed H20064 review outputs without fitting or querying a model."""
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
RUN = Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01/results/item2b_h20064_decode_kernel_only_20261030_01')
ANALYSIS = RUN / 'analysis01'
INPUTS = Path('/data/ycfeng/tmp/d31_h20064_supplement_20261030_01/stages/decode_kernel_only/stage/profile_artifacts')
SUPPORT = Path('/data/ycfeng/tmp/d31_decode_support_20261031_01/h200_64')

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
    predicted = [r for r in rows if r.get('predicted_ms') is not None]
    valid = [r for r in predicted if r.get('recomputed_relative_error') is not None]
    errors = [r['recomputed_relative_error'] for r in valid]
    worst = max(valid, key=lambda r: r['recomputed_relative_error']) if valid else None
    counted = [r for r in rows if r.get('predicted_kernel_count') is not None]
    return dict(rows=len(rows), rows_with_predictions=len(predicted), relative_error_undefined=len(predicted)-len(valid),
        mean_relative_error=float(np.mean(errors)) if errors else None,
        p90_relative_error=float(np.percentile(errors, 90)) if errors else None,
        maximum_relative_error=max(errors) if errors else None,
        maximum_absolute_error_ms=max((r['recomputed_absolute_error_ms'] for r in predicted), default=None),
        actual_duration_sum_ms=sum(r['actual_ms'] for r in predicted),
        predicted_duration_sum_ms=sum(r['predicted_ms'] for r in predicted),
        kernel_count_rows=len(counted), actual_kernel_count_sum=sum(r['actual_kernel_count'] for r in counted),
        predicted_kernel_count_sum=sum(r['predicted_kernel_count'] for r in counted),
        kernel_count_mismatches=sum(r['actual_kernel_count'] != r['predicted_kernel_count'] for r in counted),
        worst=None if worst is None else {**cell(worst), **{k:worst[k] for k in (
            'actual_ms','predicted_ms','recomputed_absolute_error_ms','recomputed_relative_error',
            'actual_kernel_count','predicted_kernel_count','observation_admitted')}})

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

def frozen_inputs():
    result = {}
    for split in ('train','heldout'):
        document = read(INPUTS / f'moe_inputs_{split}.json')
        assert document['routing_runtime_path'] == 'position_cyclic'
        items = document['inputs']
        result[split] = {item['moe_input_id']:item for item in items}
        assert len(items) == len(result[split])
        for item in items:
            assert item['moe_prediction_coverage'] == 'operator_curves'
            assert len(item['source_frames']) == 4
            assert {source['source_lane_id'] for source in item['source_frames']} == set(range(4))
            assert sum(source['physical_rows'] for source in item['source_frames']) == item['gathered_physical_rows']
            for source in item['source_frames']:
                assert len(source['context_lens']) == len(source['query_lens'])
                assert all(isinstance(length, int) and length > 0 for length in source['query_lens'])
                assert sum(source['query_lens']) <= source['physical_rows']
                assert source['gating_runtime_context'] == 'standalone_legacy'
    assert not result['train'].keys() & result['heldout'].keys()
    return result


def part_key(row):
    return row['operator'], row['moe_layer_ids'], int(row['gathered_physical_rows'])


def metadata_cells(model):
    return Counter((json.loads(r['routing_input'])['moe_input_id'], r['moe_frame_scope'],
                    int(r['moe_source_lane_id']), None if r['moe_ep_rank'] is None or
                    (isinstance(r['moe_ep_rank'],float) and math.isnan(r['moe_ep_rank']))
                    else int(r['moe_ep_rank'])) for r in model._frontier_moe_physical_rows)
