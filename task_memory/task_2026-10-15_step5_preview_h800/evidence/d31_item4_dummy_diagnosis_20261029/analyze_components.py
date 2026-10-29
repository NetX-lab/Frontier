"""Verify the dummy-stage arithmetic and export compact evidence for D31 Item 4."""
import collections
import csv
import json
import math
from pathlib import Path
import statistics

ROOT = Path('/data/ycfeng/tmp/d31_item4_20261029/frontier')
BASE = ROOT / 'baseline_complete/components.jsonl'
QUERY = ROOT / 'family_comparison/family_queries.jsonl'
RETAINED = Path('/data/ycfeng/tmp/d31_diag/wave_frontier2/h200_64_wave.jsonl')
PHASES = ('pre_dispatch', 'dispatch', 'routed_compute', 'combine', 'post_combine')
FIELDS = ('pre_dispatch_times_ms', 'dispatch_times_ms', 'routed_compute_times_ms',
          'combine_times_ms', 'post_combine_times_ms')

def read(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]

def close(actual, expected):
    assert math.isclose(actual, expected, abs_tol=1e-8, rel_tol=1e-11), (actual, expected)

def phase(row, name):
    return math.fsum(value for _, _, value in row['phases'][name]) + row['gaps_ms'][name]

baseline = read(BASE)
queries = read(QUERY)
old = read(RETAINED)
ends = [r for r in baseline if r['kind'] == 'stage_end' and r['ordinal'] == 1]
starts = [r for r in baseline if r['kind'] == 'stage_start' and r['ordinal'] == 1]
attention = [r for r in baseline if r['kind'] == 'attention' and r['ordinal'] == 1 and r['lane'] == 0]
waves = [r for r in baseline if r['kind'] == 'moe_wave' and all(s['ordinal'] == 1 for s in r['source'])]
ready = {(r['lane'], r['layer']): r['t'] for r in baseline if r['kind'] == 'pre_moe_ready' and r['ordinal'] == 1}
assert len(ends) == len(starts) == 4
assert len(attention) == 92 and len(waves) == 88
for start in starts:
    assert start['host_delay'] == 0
    assert start['descriptor']['forward_start_descriptor']['graph_mode'] == 'FULL'
    assert start['descriptor']['forward_start_descriptor']['num_tokens'] == 1
for end in ends:
    old_end = next(r for r in old if r['kind'] == 'stage_end' and r['dummy'] and r['ordinal'] == 1 and r['lane'] == end['lane'])
    assert end['t'] == old_end['t'] and end['exec_s'] == old_end['exec_s']

observed = ends[0]['exec_s'] * 1000
phases = {name: math.fsum(max(w['times_ms'][field]) for w in waves) for name, field in zip(PHASES, FIELDS)}
pre_wait = {lane: math.fsum((w['t'] - ready[lane, w['layer']])*1000 for w in waves) for lane in range(4)}
assert all(abs(v) < 1e-8 for v in pre_wait.values())
for row in waves:
    assert row['measurement'] == 'MeasurementType.CUDA_EVENT'
    assert sum(lane['routed_tokens'] for lane in row['lanes']) == 32

families = {}
for family in ('CUDA_EVENT', 'KERNEL_ONLY'):
    selected = [r for r in queries if r['family'] == family]
    attn = [r for r in selected if r['scope'] != 'moe']
    dense = [r for r in selected if r['scope'] == 'attention_and_dense']
    assert [r['layer'] for r in dense] == [0, 1, 2, 91]
    by_layer = collections.defaultdict(list)
    for row in selected:
        if row['scope'] == 'moe':
            by_layer[row['layer']].append(row)
    costs = dict(attention_scope=math.fsum(r['attention_ms'] for r in attn),
                 dense_ffn=math.fsum(r['post_attention_ms'] for r in dense))
    costs.update({name: math.fsum(max(phase(row, name) for row in group) for group in by_layer.values())
                  for name in PHASES})
    families[family] = dict(components_ms=costs, sum_ms=math.fsum(costs.values()))
    if family == 'CUDA_EVENT':
        close(costs['attention_scope'], math.fsum(r['attention_ms'] for r in attention))
        for name in PHASES:
            close(costs[name], phases[name])
        close(families[family]['sum_ms'], observed)
    # This is a sensitivity calculation, not an assertion of native routing or an accepted model.
    zero = [r for group in by_layer.values() for r in group if r['routed_tokens'] == 0]
    assert len(zero) == 88
    families[family]['all_zero_routed_lane_sensitivity_ms'] = (
        costs['attention_scope'] + costs['dense_ffn'] + math.fsum(phase(r, p) for r in zero for p in PHASES))

operator_rows = []
attention_ops = collections.defaultdict(list)
for row in attention:
    comp = row['attention_component']
    for name, value in comp['operator_times']['op_times'].items():
        attention_ops[name].append(value)
    attention_ops['input_layernorm'].append(comp['attn_norm_time'])
    attention_ops['attn_tensor_parallel_allreduce'].append(row['communication_component']['attn_tensor_parallel_allreduce_time'])
    if row['input_cast_ms']:
        attention_ops['input_cast'].append(row['input_cast_ms'])
for name, values in attention_ops.items():
    operator_rows.append(dict(scope='attention', operator=name, count=len(values), sum_ms=math.fsum(values)))
close(math.fsum(r['sum_ms'] for r in operator_rows), families['CUDA_EVENT']['components_ms']['attention_scope'])
# final_residual is present in the last-layer prediction but not executed on this dummy path.
dense = [r for r in queries if r['family'] == 'CUDA_EVENT' and r['scope'] == 'attention_and_dense']
for name, key in [('mlp_up_proj', 'mlp_layer_up_proj_execution_time'), ('mlp_act', 'mlp_layer_act_execution_time'),
                  ('mlp_down_proj', 'mlp_layer_down_proj_execution_time'), ('post_attention_layernorm', 'mlp_norm_time')]:
    operator_rows.append(dict(scope='dense_ffn', operator=name, count=4, sum_ms=math.fsum(r['ffn'][key] for r in dense)))
operator_rows.append(dict(scope='dense_ffn', operator='mlp_tensor_parallel_allreduce', count=4,
                         sum_ms=math.fsum(r['communication']['moe_tensor_parallel_allreduce_time'] for r in dense)))
close(math.fsum(r['sum_ms'] for r in operator_rows if r['scope']=='dense_ffn'), families['CUDA_EVENT']['components_ms']['dense_ffn'])

rank_costs = {}
for ep in range(32):
    values = collections.defaultdict(list)
    for wave in waves:
        lane = wave['lanes'][ep]
        for name in PHASES:
            for kind, operator, value in lane['phases'][name]:
                if value:
                    values[name, operator].append(value)
            assert lane['gaps_ms'][name] == 0
    local = math.fsum(v for values_list in values.values() for v in values_list)
    wait = math.fsum(phases.values()) - local
    work = families['CUDA_EVENT']['components_ms']['attention_scope'] + families['CUDA_EVENT']['components_ms']['dense_ffn'] + local
    close(work + wait, observed)
    rank_costs[ep] = dict(local_priced_ms=work, ep_barrier_wait_ms=wait, stage_sum_ms=work+wait)
    if ep == 0:
        for (scope, operator), values_list in values.items():
            operator_rows.append(dict(scope=scope, operator=operator, count=len(values_list), sum_ms=math.fsum(values_list)))
close(math.fsum(r['sum_ms'] for r in operator_rows) + rank_costs[0]['ep_barrier_wait_ms'], observed)

with (ROOT / 'operator_components.csv').open('w') as stream:
    writer = csv.DictWriter(stream, fieldnames=['scope', 'operator', 'count', 'sum_ms'])
    writer.writeheader()
    writer.writerows(operator_rows)

native_mean = 32.09195
native_p50 = 30.964
candidate = families['KERNEL_ONLY']['sum_ms']
summary = dict(
    status='PASS', source_tree='/data/ycfeng/Frontier/.worktrees/step5-d31-wave-d5b11f6',
    source_revision='d5b11f63 (user-supplied; no Git command executed)',
    inputs=dict(trace='/data/ycfeng/tmp/d31_diag/wave_frontier/trace16.csv',
                options='/data/ycfeng/tmp/step5_d31_profiles_20261026/options05/predictor_options_h200_64_host_wave.json'),
    baseline_components_path=str(BASE), family_queries_path=str(QUERY),
    counts=dict(stage_lanes=4, attention_layers=92, dense_layers=4, moe_layers=88,
                attention_tp_allreduces=92, dense_tp_allreduces=4, shared_expert_tp_allreduces=88,
                moe_tp_allreduces=88, ep_dispatches=88, ep_combines=88),
    stage_start_s=starts[0]['t'], stage_end_s=ends[0]['t'], observed_span_ms=observed,
    retained_dummy_count=304, retained_median_ms=1000*statistics.median(r['exec_s'] for r in old if r['kind']=='stage_end' and r['dummy']),
    arithmetic_residual_ms=families['CUDA_EVENT']['sum_ms']-observed,
    host_delay_ms=0, pre_moe_peer_wait_ms=pre_wait, families=families, ep_rank_costs=rank_costs,
    native_all_dummy_mean_ms=native_mean, native_all_dummy_p50_ms=native_p50,
    native_reference_source='User-reported native analysis; not used as a predictor input',
    candidate_error_vs_native_mean_ms=candidate-native_mean,
    candidate_relative_error_vs_native_mean=(candidate-native_mean)/native_mean,
    candidate_error_vs_native_p50_ms=candidate-native_p50,
    candidate_relative_error_vs_native_p50=(candidate-native_p50)/native_p50,
    baseline_minus_candidate_ms=observed-candidate,
    qualification='Operator-table counterfactual, not an implemented or E2E-validated correction',
    routing_observation='32 expert assignments from 4 physical dummy tokens; native padding validity needs separate confirmation',
    excluded_from_stage='Final residual predictions are not charged by advance_dummy_forward; no artificial post-attention scope is added for attention-only predictions',
)
(ROOT / 'component_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print('PASS: 4/4 stage ends exactly equal retained logs; 92 attention + 4 dense + 88 MoE layers')
print('baseline_ms', observed, 'component_sum_ms', families['CUDA_EVENT']['sum_ms'], 'residual_ms', summary['arithmetic_residual_ms'])
print('kernel_only_counterfactual_ms', candidate, 'native_mean_ms', native_mean,
      'error_ms', summary['candidate_error_vs_native_mean_ms'], 'relative_error', summary['candidate_relative_error_vs_native_mean'])
print('components', json.dumps(families))
print('rank_views', json.dumps({ep:rank_costs[ep] for ep in (0, 8, 16, 24)}))
print('output', ROOT / 'component_summary.json')
