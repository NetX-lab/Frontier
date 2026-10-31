"""Describe two frozen width64 gating gaps without models or raw profiling CSVs."""

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import csv
import gzip
import hashlib
import json
import math
import platform
import statistics
import sys

OUT = Path(__file__).resolve().parent
REPO = Path('/data/ycfeng/Frontier/.worktrees/step5-preview')
ROOT = Path('/data/ycfeng/tmp/d31_h20064_width64_20261031_01')
STAGE = ROOT / 'native01/stage'
ANALYSIS = ROOT / 'results/item2b_h20064_decode_width64_20261031_01/analysis01'
NATIVE = Path('/data/ycfeng/tmp/d29_published_sources01/source')
TARGETS = {'3-87': 15, '88-90': 11}
IDENTITY = ('split', 'method', 'moe_input_id', 'moe_layer_ids',
            'moe_frame_scope', 'moe_source_lane_id', 'moe_ep_rank')
evidence = []


def read_bytes(path, expected=None):
    value = path.read_bytes()
    digest = hashlib.sha256(value).hexdigest()
    if expected is not None:
        assert digest == expected, str(path)
    evidence.append(dict(path=str(path), bytes=len(value), sha256=digest,
                         expected_sha256=expected, pin_match=None if expected is None else True))
    return value


def read_json(path, expected=None):
    return json.loads(read_bytes(path, expected))


def describe(rows):
    if not rows:
        return dict(rows=0)
    values = [r['actual_ms'] for r in rows]
    return dict(rows=len(rows), input_ids=len({r['moe_input_id'] for r in rows}),
                median_ms=statistics.median(values), min_ms=min(values), max_ms=max(values),
                min_cv=min(r['cv'] for r in rows), max_cv=max(r['cv'] for r in rows),
                measured_kernel_counts=sorted({r['actual_kernel_count'] for r in rows}))


manifest = read_json(STAGE / 'manifest.json')
native_listing = read_json(STAGE / 'profile_artifacts/native_installed_sources.json',
                          manifest['sha256']['profile_artifacts/native_installed_sources.json'])
export = read_json(REPO / 'task_memory/task_2026-10-22_step5_position_routing/'
                  'image_publication/installed_export_receipt.json')
assert export['source_root'] == str(NATIVE)
assert export['source_receipt_sha256'] == evidence[-2]['sha256']
assert export['image'] == native_listing['image']
for relative in (
    'vllm/model_executor/layers/fused_moe/router/gate_linear.py',
    'vllm/models/step5/nvidia/model.py',
    'vllm/_custom_ops.py',
    'vllm/model_executor/layers/linear.py',
    'vllm/model_executor/layers/fused_moe/router/routing_simulator_router.py',
):
    read_bytes(NATIVE / relative, native_listing['sources'][relative])
for relative in (
    'frontier/execution_time_predictor/moe_dataset_training.py',
    'frontier/execution_time_predictor/moe_operator_curves.py',
    'frontier/profiling/moe/moe_impl.py',
    'frontier/profiling/moe/moe_wrapper.py',
    'frontier/profiling/moe/inputs.py',
    'frontier/moe_gating_runtime.py',
):
    value = read_bytes(STAGE / relative, manifest['sha256'][relative])
    if relative.startswith('frontier/execution_time_predictor/'):
        assert read_bytes(REPO / relative) == value

inputs = {}
for split in ('train', 'heldout'):
    relative = f'profile_artifacts/moe_inputs_{split}.json'
    payload = read_json(STAGE / relative, manifest['sha256'][relative])
    assert payload['routing_runtime_path'] == 'position_cyclic'
    inputs[split] = {item['moe_input_id']: item for item in payload['inputs']}
    assert len(inputs[split]) == len(payload['inputs'])
assert not inputs['train'].keys() & inputs['heldout'].keys()
assert (len(inputs['train']), len(inputs['heldout'])) == (34, 2)
summary = read_json(ANALYSIS / 'summary.json')
read_bytes(ROOT / 'moe_curve_analysis01.py')
observation_bytes = read_bytes(ANALYSIS / 'observations.csv')
observations = list(csv.DictReader(observation_bytes.decode().splitlines()))
assert len(observations) == summary['observations'] == 3024
coverage = read_json(ROOT / 'affected_support01/coverage_summary.json')
missing_path = ROOT / 'affected_support01/missing_queries.jsonl.gz'
missing = [json.loads(line) for line in gzip.decompress(read_bytes(missing_path)).splitlines()]
assert len(missing) == 2
assert {(r['moe_layer_ids'], r['source_physical_rows'], r['source_live_rows'])
        for r in missing} == {('3-87', 16, 15), ('88-90', 16, 11)}
assert all(r['operator'] == 'moe_gating_linear' for r in missing)
assert coverage['queries'] - coverage['supported_queries'] == 1739
assert (coverage['old_complete_input_modes'], coverage['complete_input_modes']) == (1248, 1012)

cells = defaultdict(list)
for row in observations:
    if row['moe_frame_scope'] == 'source_local':
        cells[tuple(row[name] for name in IDENTITY)].append(row)
joined = []
for identity, rows in cells.items():
    split, method, input_id, layers, scope, lane, ep_rank = identity
    assert method == 'KERNEL_ONLY' and layers in TARGETS and ep_rank == ''
    expected_operators = {'moe_gating_linear', 'moe_gating_routing_topk'}
    if layers == '3-87':
        expected_operators.add('moe_input_quantize')
    assert {r['operator'] for r in rows} == expected_operators and len(rows) == len(expected_operators)
    gate = next(r for r in rows if r['operator'] == 'moe_gating_linear')
    item = inputs[split][input_id]
    frame = item['source_frames'][int(lane)]
    assert frame['source_lane_id'] == int(lane)
    assert frame['physical_rows'] == 16 and item['gathered_physical_rows'] == 64
    assert frame['gating_runtime_context'] == 'standalone_legacy'
    for row in rows:
        assert row['admitted'] in ('True', 'False')
        assert float(row['samples']) == 20
        kernels = float(row['actual_kernel_count'])
        assert kernels > 0 and kernels == math.floor(kernels)
        assert math.isfinite(float(row['actual_ms'])) and float(row['actual_ms']) > 0
        if row['admitted'] == 'True':
            assert 0 <= float(row['cv']) <= 0.05 and row['reasons'] == '[]'
    assert float(gate['actual_kernel_count']) == 1
    joined.append(dict(zip(IDENTITY, identity), physical_rows=16, gathered_rows=64,
        live_rows=sum(frame['query_lens']), runtime_context=frame['gating_runtime_context'],
        all_dummy=not any(sum(f['query_lens']) for f in item['source_frames']),
        actual_ms=float(gate['actual_ms']), actual_kernel_count=float(gate['actual_kernel_count']),
        cv=float(gate['cv']), samples=float(gate['samples']), gate_admitted=gate['admitted'] == 'True',
        joint_admitted=all(r['admitted'] == 'True' for r in rows),
        rejected_operators=[dict(operator=r['operator'], cv=float(r['cv']), reasons=r['reasons'])
                            for r in rows if r['admitted'] != 'True']))
assert len(joined) == 288

grouped = defaultdict(list)
for row in joined:
    grouped[(row['split'], row['moe_layer_ids'], row['live_rows'])].append(row)
groups = []
for (split, layers, live), rows in sorted(grouped.items()):
    groups.append(dict(split=split, layer_ids=layers, physical_rows=16, live_rows=live,
        total_rows=len(rows), gate_qualified_rows=sum(r['gate_admitted'] for r in rows),
        jointly_qualified=describe([r for r in rows if r['joint_admitted']])))

comparisons = []
layer_summaries = []
for layers in TARGETS:
    selected = [r for r in joined if r['moe_layer_ids'] == layers]
    train = [r for r in selected if r['split'] == 'train' and r['live_rows'] > 0 and r['joint_admitted']]
    heldout = [r for r in selected if r['split'] == 'heldout' and r['live_rows'] > 0 and r['joint_admitted']]
    layer_summaries.append(dict(layer_ids=layers, active_train=describe(train), active_heldout=describe(heldout),
        local_empty=describe([r for r in selected if r['live_rows'] == 0 and r['joint_admitted']]),
        global_all_dummy_observations=sum(r['all_dummy'] for r in selected),
        gate_rejections=sum(not r['gate_admitted'] for r in selected),
        joint_rejections=sum(not r['joint_admitted'] for r in selected)))
    for same_live in (True, False):
        pairs = [(a, b, abs(a['actual_ms'] - b['actual_ms']),
                  abs(a['actual_ms'] - b['actual_ms']) / abs(b['actual_ms']))
                 for a in train for b in heldout if (a['live_rows'] == b['live_rows']) == same_live]
        worst = max(pairs, key=lambda p: p[3])
        comparisons.append(dict(layer_ids=layers, same_live=same_live, pairs=len(pairs),
            median_relative_difference=statistics.median(p[3] for p in pairs),
            maximum_relative_difference=worst[3], maximum_absolute_difference_ms=max(p[2] for p in pairs),
            worst_train=worst[0], worst_heldout=worst[1], relative_difference_undefined=0))

target_rows = [r for r in joined if r['live_rows'] == TARGETS[r['moe_layer_ids']]]
result = dict(status='DESCRIPTIVE_ONLY_NO_ADMISSION', completed_at_utc=datetime.now(timezone.utc).isoformat(),
    frozen_native_image=native_listing['image'], native_installed_python=native_listing['python_version'],
    host_python=platform.python_version(), executable=sys.executable,
    allowed_data_reads='Frozen input JSON, compact observations.csv, completed support summaries and source files only.',
    joint_rule='All applicable source-local operators in the same split/method/input/layer/scope/lane/EP cell retain their original admission; cross-split comparison requires both cells jointly qualified.',
    relative_difference_definition='abs(train_observed_ms - heldout_observed_ms) / abs(heldout_observed_ms); undefined for zero denominator; no zero observations here.',
    comparison_limit='Pairs reuse observations and are not independent replicates; no fitted function, prediction, equivalence test or acceptance threshold.',
    scope=dict(gathered_rows=64, source_physical_rows=16, layers=list(TARGETS), context='standalone_legacy',
               train_inputs=34, heldout_inputs=2, gate_observations=288),
    coverage={k: coverage[k] for k in ('status', 'queries', 'supported_queries', 'old_supported_queries',
        'old_complete_input_modes', 'complete_input_modes', 'transitions', 'canonical_position_schedule_coverage')},
    missing_keys=missing, target_rows=target_rows, groups=groups, layer_summaries=layer_summaries,
    train_heldout_observed_comparisons=comparisons,
    jointly_rejected_with_qualified_gate=[r for r in joined if r['gate_admitted'] and not r['joint_admitted']],
    fitting_performed=False, model_loaded=False, support_rerun=False, raw_profile_csv_read=False,
    measurement_performed=False, admission_changed=False, feature_semantics_changed=False,
    evidence=evidence)
with (OUT / 'diagnostic.json').open('x') as stream:
    json.dump(result, stream, indent=2, allow_nan=False)
    stream.write('\n')
print(json.dumps({k: result[k] for k in ('status', 'scope', 'layer_summaries')}, indent=2))
print('Pinned reads:', sum(e['pin_match'] is True for e in evidence))
print('PASS: 288 gate rows joined; rejected rows preserved; zero models/raw profiling reads.')
