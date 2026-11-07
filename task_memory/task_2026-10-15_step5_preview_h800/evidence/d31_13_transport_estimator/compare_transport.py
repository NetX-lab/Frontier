"""CPU-only diagnostic: retain estimator/context non-identifiability explicitly.

Imports the existing native matcher, rail table, benchmark reducers and measured
curve loader. Reads raw files in place; writes compact evidence only. The common
kernel estimator is mean(callwise min(peer kernel duration)), averaged equally
over rails/engines and complete steps. No candidate is admitted by this script.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import statistics as st
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent / 'd31_13_dispatch_sync'))
from dispatch_rail_structure import layer_table, layer_dispatch_from
from tests.integration.step5_pd import native_decode_critical_path as native
from frontier.profiling.collectives.decode_sequence_profile import collective_indices as p1_indices
from frontier.profiling.collectives.vllm_collective_benchmark import last_entry, payload_groups, summarize, _percentile
from frontier.cc_backend.backends.measured_cc_backend import MeasuredCCBackend

TASK = HERE.parents[1]
FROZEN = ROOT.parent / 'step5-d31-13-payload'
ORIGINAL = Path('/data/ycfeng/tmp/step5_d31_comm_20261026/downloads')
P1 = Path('/data/ycfeng/tmp/d31_13_p1_20261102/downloads')
G = Path('/data/ycfeng/tmp/d31_item5_20261029/dp4_analysis01')
CALLS = {'fp8_dispatch': ('moe_dispatch_all_gatherv_fp8', 85),
         'bf16_dispatch': ('moe_dispatch_all_gatherv_bf16', 3),
         'combine': ('moe_combine_reduce_scatterv', 88),
         'tp_all_reduce': (None, 272)}
TP_NAMES = {'attention_all_reduce', 'dense_down_proj_all_reduce',
            'shared_expert_down_proj_all_reduce', 'routed_expert_all_reduce'}
ALIASES = {name: short for short, (name, _) in CALLS.items() if name}
INPUTS = {}


def identity(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    INPUTS[str(path)] = {'bytes': path.stat().st_size, 'sha256': digest.hexdigest()}


def load(path):
    identity(path)
    with (gzip.open(path, 'rt') if str(path).endswith('.gz') else Path(path).open()) as f:
        return json.load(f)


def jsonlines(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for line_number, line in enumerate(f, 1):
            digest.update(line)
            yield line_number, json.loads(line)
    INPUTS[str(path)] = {'bytes': path.stat().st_size, 'sha256': digest.hexdigest(),
                         'jsonl_rows': line_number}


def stats(values):
    values = list(values)
    if not values:
        return {'n': 0}
    return {'n': len(values), 'mean_us': st.fmean(values), 'median_us': st.median(values),
            'p10_us': _percentile(values, .1), 'p90_us': _percentile(values, .9),
            'min_us': min(values), 'max_us': max(values), 'std_us': st.pstdev(values)}


def point_key(row, dp, width, backend):
    """Match an admitted loader point; no alternate fit or price statistic."""
    if row['cuda_graph'] not in ('True', True):
        return None
    op, group, size = row['op'], row['group'], int(row['group_size'])
    if op == 'reduce_scatterv_into_output':
        op = 'reduce_scatterv'  # Same payload/family; retained API difference stays visible.
    tokens = tuple(map(int, row['tokens_per_dp_rank'].split('/')))
    if group == 'dp' and size == dp and len(set(tokens)) == 1 and tokens[0] == width:
        if int(row.get('concurrent_dp_rails') or 8) != 8:
            return None
        rb = backend._dp_row_bytes(row, (op, group, size), tokens, int(row['max_input_bytes']), 0)
        return {('all_gatherv', 4288): 'fp8_dispatch', ('all_gatherv', 8256): 'bf16_dispatch',
                ('reduce_scatterv', 8192): 'combine'}.get((op, rb))
    if (op, group, size) == ('all_reduce', 'tp', 8) and int(row['max_input_bytes']) == width * 8192:
        return 'tp_all_reduce'
    return None


def prices(dp, width):
    path = FROZEN / f'data/profiling/network/h200_dgx/step5_tp8_dp{dp}/summary.csv'
    identity(path)
    backend = object.__new__(MeasuredCCBackend)
    backend._source_path = str(path)
    backend._curves, backend._dp_curves = backend._load_curves()
    result = {k: {'source': str(path), 'source_rows': []} for k in CALLS}
    with path.open() as f:
        for line, row in enumerate(csv.DictReader(f), 2):
            key = point_key(row, dp, width, backend)
            if key:
                result[key]['source_rows'].append({'csv_line': line, 'pass': int(row['pass']),
                    'scenario': row['scenario'], 'call': row['call'],
                    'group_rows': row.get('group_rows'), 'last_entry_median_us': float(row['last_entry_median_us'])})
    for key, r in result.items():
        r['row_medians'] = stats(x['last_entry_median_us'] for x in r['source_rows'])
        r['price_us'] = r['row_medians']['median_us']
        if key == 'tp_all_reduce':
            actual = backend.predict_allreduce(width * 8192, 8, comm_domain='ATTN_TP', cuda_graph=True) * 1000
        else:
            op, rb = {'fp8_dispatch': ('all_gatherv', 4288), 'bf16_dispatch': ('all_gatherv', 8256),
                      'combine': ('reduce_scatterv', 8192)}[key]
            actual = backend.predict_dp_rows(op, (width,) * dp, rb, True, 'dp') * 1000
        r['loader_price_us'] = actual
        assert abs(actual - r['price_us']) < 1e-8
    return result, backend


def benchmark(path, dp, width, backend):
    kernel_records = [r for _, r in jsonlines(path / 'kernels.jsonl')]
    supports_kernels = any('per_rank_timeline' in r for r in kernel_records)
    kernels = {(r['scenario'], r['call']): r['kernels'] for r in kernel_records}
    samples, records = defaultdict(list), defaultdict(list)
    balanced, rail_samples, rank_samples, pass_samples = (defaultdict(list) for _ in range(4))
    for line, record in jsonlines(path / 'measurements.jsonl'):
        record['kernels'] = kernels[record['scenario'], record['call']]
        # Call summarize only for eligible graph transport records. It is pure CPU.
        if record['cuda_graph'] is not True or record['op'] not in ('all_reduce', 'all_gatherv', 'reduce_scatterv', 'reduce_scatterv_into_output'):
            continue
        if record['group'] == 'dp' and (min(record['tokens_per_dp_rank']) != max(record['tokens_per_dp_rank'])
                                        or max(record['tokens_per_dp_rank']) != width):
            continue
        if record['group'] == 'tp' and width not in record['shard_rows']:
            continue
        for row in summarize(record):
            key = point_key(row, dp, width, backend)
            if key is None:
                continue
            groups = payload_groups(record)[row['group_rows']]
            vals = last_entry(record['per_rank_call_us'], groups)
            samples[key].extend(vals)
            pass_samples[key, record['pass']].extend(vals)
            balanced_row = record['scenario'] == f'graph_decode_b{width}'
            if balanced_row:
                balanced[key].extend(vals)
            for group in groups:
                shortest = last_entry(record['per_rank_call_us'], [group])
                rail_samples[key, '/'.join(map(str, group))].extend(shortest)
                for rank in group:
                    rank_samples[key, rank].extend(record['per_rank_call_us'][rank])
            records[key].append({'jsonl_line': line, 'pass': record['pass'], 'scenario': record['scenario'],
                'call': record['call'], 'native_api_op': record['op'], 'group_rows': row['group_rows'], 'group_ranks': groups,
                'repeat_count': len(record['per_rank_call_us'][groups[0][0]]), 'kernel_names': record['kernels'],
                'row_last_entry_median_us': st.median(vals), 'row_samples': stats(vals),
                'queue_held_fraction': row['queue_held_fraction'], 'max_input_bytes': row['max_input_bytes'],
                'max_output_bytes': row['max_output_bytes']})
    return {'source': str(path), 'kernel_estimator_supported': supports_kernels,
            'reason': ('per_rank_timeline supports the common estimator; see p1_control_kernels.json' if supports_kernels
                       else 'kernels.jsonl contains identities/counts only, not kernel start/duration'),
            'calls': {key: {'event_shortest_group_repeat': stats(samples[key]),
               'balanced_graph_decode_only': stats(balanced[key]),
               'hierarchical_price_us': st.median(r['row_last_entry_median_us'] for r in records[key]),
               'row_medians': stats(r['row_last_entry_median_us'] for r in records[key]),
               'by_pass': {str(p): stats(v) for (k, p), v in pass_samples.items() if k == key},
               'by_group': {r: stats(v) for (k, r), v in rail_samples.items() if k == key},
               'by_rank_event_duration': {str(r): stats(v) for (k, r), v in rank_samples.items() if k == key},
               'source_rows': records[key]} for key in samples}}


def kernel_groups(items, classify, dispatches):
    samples, replicas, rails, last_tp = (defaultdict(list) for _ in range(4))
    metadata, names = [], Counter()
    for meta, group in items:
        table = layer_table(group, len(dispatches), classify)
        per_step = defaultdict(list)
        for layer, dispatch in enumerate(dispatches):
            key = ALIASES[dispatch]
            for kind, target in [('dispatch', key), ('combine', 'combine')]:
                for rail, cell in enumerate(table[kind][layer]['rails']):
                    value = cell['transport_us']
                    samples[target].append(value); per_step[target].append(value); rails[target, rail].append(value)
        # Drop only the embedding reduction (first of 273); retain all matched 272.
        for dp, engine in enumerate(table['tp_all_reduce']):
            assert len(engine) == 273
            for value in engine[1:]:
                samples['tp_all_reduce'].append(value); per_step['tp_all_reduce'].append(value)
                rails['tp_all_reduce', dp].append(value)
        tp_ordinals = [o for o, kind in enumerate(classify(group[min(group)]['kernels']).values()) if kind == 'tp_all_reduce'][1:]
        for dp in sorted({r[0] for r in group}):
            for o in tp_ordinals:
                calls = [group[dp, tp]['kernels'][table['order'][dp, tp][o]] for tp in range(8)]
                last_tp['tp_all_reduce'].append(max(calls, key=lambda k: k[0])[1])
        for rank, step in group.items():
            for i in classify(step['kernels']):
                names[step['kernels'][i][2]] += 1
        for key, values in per_step.items():
            replicas[key].append(st.fmean(values))
        metadata.append({**meta, 'call_mean_us': {k: st.fmean(v) for k, v in per_step.items()}})
    result = {'replicas': len(metadata), 'replica_rows': metadata, 'kernel_names': dict(names),
              'calls': {key: {'kernel_shortest_peer': stats(samples[key]), 'replica_means': stats(replicas[key]),
                  'by_rail_or_engine': {str(r): stats(v) for (k, r), v in rails.items() if k == key},
                  'legacy_latest_tp_entry_kernel': stats(last_tp[key]) if key in last_tp else None}
                        for key in CALLS}}
    return result


def read_native(path, dp, dispatches, tolerance):
    exports = load(path)
    ranks = {(r['dp'], r['tp']): r['steps'] for r in exports}
    assert set(ranks) == {(d, t) for d in range(dp) for t in range(8)}
    groups, matching = native.match_steps(ranks, tolerance, len(dispatches))
    buckets = defaultdict(list)
    for ordinal, (group, _) in enumerate(groups):
        loads = [group[d, 0]['decode'] for d in range(dp)]
        # Serving DP padding is synchronized to the maximum load; infer only a
        # capture-width bucket. Source contract does not constitute tensor receipts.
        width = next(w for w in (1, 2, 4, 8, 16, 24, 32, 48, 64, 128) if w >= max(loads))
        buckets[width].append(({'ordinal': ordinal, 'decode_requests': loads}, group))
    return {'source': str(path), 'matching': matching, 'matched_groups': len(groups),
            'width_buckets': {str(w): kernel_groups(items, native.collective_indices, dispatches)
                              for w, items in sorted(buckets.items())}}


def read_p1(path, dispatches):
    buckets = defaultdict(list)
    for line, replay in jsonlines(path / 'sequence_profiled.jsonl'):
        group = {(r['dp'], r['tp']): r['steps'][0] for r in replay['exports']}
        assert all(len(r['steps']) == 1 for r in replay['exports'])
        buckets[replay['scenario']].append(({'jsonl_line': line, 'pass': replay['pass'],
            'replay': replay['replay'], 'case': replay['case']}, group))
    return {'source': str(path / 'sequence_profiled.jsonl'), 'admitted': False,
            'cases': {case: kernel_groups(items, p1_indices, dispatches) for case, items in buckets.items()}}


def timed_sequence(path, dispatches, dp):
    """Shorten each single-call event interval across DP peers, then average.

    This is an event-bracket diagnostic, not the event-free kernel estimator.
    The timed graph has six external events per MoE layer.
    """
    values, replicas, passes = (defaultdict(list) for _ in range(3))
    locators = defaultdict(list)
    for line, replay in jsonlines(path / 'sequence_measurements.jsonl'):
        if replay['variant'] != 'timed' or not replay['case'].endswith(':spin=1:expert=1'):
            continue
        ranks = {r['rank']: r for r in replay['ranks']}
        assert set(ranks) == set(range(dp * 8))
        one = defaultdict(list)
        for layer, dispatch in enumerate(dispatches):
            for key, low, high in [(ALIASES[dispatch], 'a0', 'a1'), ('combine', 'r0', 'r1')]:
                for rail in range(8):
                    shortest = min(ranks[d * 8 + rail]['layers'][layer][high]
                                   - ranks[d * 8 + rail]['layers'][layer][low] for d in range(dp))
                    one[key].append(shortest)
        for key, v in one.items():
            values[replay['scenario'], key].extend(v)
            replicas[replay['scenario'], key].append(st.fmean(v))
            passes[replay['scenario'], key, replay['pass']].append(st.fmean(v))
        locators[replay['scenario']].append({'jsonl_line': line, 'pass': replay['pass'], 'replay': replay['replay']})
    return {case: {'source': str(path / 'sequence_measurements.jsonl'), 'source_rows': refs,
            'calls': {key: {'event_shortest_peer': stats(values[case, key]),
                           'replica_means': stats(replicas[case, key]),
                           'by_pass': {str(p): stats(v) for (c, k, p), v in passes.items() if c == case and k == key}}
                      for key in ALIASES.values()}}
            for case, refs in locators.items()}


def splits(native_row, p1_row, price):
    result = {}
    for key, (_, count) in CALLS.items():
        n = native_row['calls'][key]['kernel_shortest_peer']['mean_us']
        s = p1_row['calls'][key]['kernel_shortest_peer']['mean_us']
        c = price[key]['price_us']
        combined = (s - c) * count / 1000
        remaining = (n - s) * count / 1000
        result[key] = {'calls_per_step': count, 'native_us': n, 'sequence_kernel_us': s, 'current_price_us': c,
            'native_minus_current_ms': (n - c) * count / 1000,
            'estimator_part_ms': None, 'estimator_category': 'unresolved',
            'replay_context_part_ms': None, 'replay_context_category': 'unresolved',
            'estimator_plus_context_ms': combined,
            'remaining_same_estimator_ms': remaining, 'remaining_category': 'unresolved',
            'closure_error_ms': combined + remaining - (n - c) * count / 1000,
            'three_way_reason': 'K5 (event-free callwise peer-minimum kernel cost of the five-call graph) is absent. '
                 'Estimator=(K5-C)*count/1000; replay=(Kseq-K5)*count/1000. Only their sum is observed. '
                 'Native compute versus P1 spin and buffer/runtime/trace receipts also prevent a same-context causal claim.'}
        if key == 'tp_all_reduce':
            latest = native_row['calls'][key]['legacy_latest_tp_entry_kernel']['mean_us']
            result[key].update(legacy_audit_native_us=latest, legacy_audit_gap_ms=(latest-c)*count/1000,
                              latest_to_shortest_adjustment_ms=(n-latest)*count/1000,
                              legacy_reconciliation_category='(a) residual')
    return result


def load_distribution():
    path = TASK / 'evidence/d31_h200_32_native_decode_steps_20261027.txt'
    identity(path)
    rows = [(int(r[0]), int(r[1])) for l in path.read_text().splitlines()[1:] if (r := l.split()) and r[0].isdigit()]
    total = sum(n for _, n in rows)
    quantiles = {}
    for q in (.1, .5, .9):
        cumulative = 0
        for request, count in rows:
            cumulative += count
            if cumulative >= q * total:
                quantiles[str(q)] = request; break
    widths = Counter()
    for request, count in rows:
        widths[next(w for w in (1, 2, 4, 8, 16, 24, 32, 48, 64, 128) if w >= request)] += count
    return {'source': str(path), 'engine_steps': total, 'request_weighting': 'one engine-step, not token/request weighting',
            'mean_requests': sum(r*n for r,n in rows)/total, 'quantiles_requests': quantiles,
            'mode_requests': max(rows, key=lambda r:r[1])[0], 'counts_by_inferred_capture_width': dict(widths),
            'rows': rows, 'limit': 'Historical host-probe workload, not the ge10 full-workload frequency distribution.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-e', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    dispatches = layer_dispatch_from(ROOT / 'data/config/models/stepfun-ai__Step-5-Preview.json')
    assert Counter(ALIASES[d] for d in dispatches) == {'fp8_dispatch': 85, 'bf16_dispatch': 3}
    result = {'diagnostic_only': True, 'candidate_prices': [], 'python': sys.version, 'inputs': INPUTS,
              'scope': 'CPU only; no simulation, calibration, profile modification or candidate admission',
              'native': {}, 'p1_sequence': {}, 'p1_timed': {}, 'prices': {}, 'original': {}, 'p1_controls': {}, 'splits': {}}
    result['native']['t036'] = read_native(G / 'load_t036.json.gz', 4, dispatches, 6000)
    result['native']['t048'] = read_native(G / 'load_t048.json.gz', 4, dispatches, 6000)
    result['native']['e_t016'] = read_native(args.native_e, 2, dispatches, 1000)
    result['e_load_distribution'] = load_distribution()
    for dp in (4, 2):
        tag = f'dp{dp}'
        p1 = P1 / f'd31_13_p1_dp{dp}_20261102a/collectives'
        result['p1_sequence'][tag] = read_p1(p1, dispatches)
        result['p1_timed'][tag] = timed_sequence(p1, dispatches, dp)
        result['prices'][tag] = {};result['original'][tag] = {};result['p1_controls'][tag] = {}
        widths = (16,) if dp == 4 else tuple(map(int, result['native']['e_t016']['width_buckets']))
        for width in widths:
            price, backend = prices(dp, width)
            result['prices'][tag][str(width)] = price
            original = ORIGINAL / f'd31_h200_s{1 if dp == 4 else 2}_20261026_01/artifacts/collectives'
            result['original'][tag][str(width)] = benchmark(original, dp, width, backend)
            result['p1_controls'][tag][str(width)] = benchmark(p1, dp, width, backend)
            for window in (('t036', 't048') if dp == 4 else ('e_t016',)):
                row = result['native'][window]['width_buckets'][str(width)]
                seq = result['p1_sequence'][tag]['cases'][f'graph_decode_b{width}']
                result['splits'][f'{window}_b{width}'] = splits(row, seq, price)
    for path in [Path(__file__), ROOT / 'AGENTS.md', TASK / 'requirements.md', TASK / 'plan.md',
                 ROOT / 'tests/integration/step5_pd/native_decode_critical_path.py',
                 HERE.parent / 'd31_13_dispatch_sync/dispatch_rail_structure.py',
                 ROOT / 'frontier/profiling/collectives/decode_sequence_profile.py',
                 ROOT / 'frontier/profiling/collectives/decode_sequence_runner.py',
                 ROOT / 'frontier/profiling/collectives/vllm_collective_benchmark.py',
                 ROOT / 'frontier/cc_backend/backends/measured_cc_backend.py']:
        identity(path)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'native_groups': {k: v['matched_groups'] for k,v in result['native'].items()},
        'splits': result['splits'], 'candidate_prices': []}, indent=2))


if __name__ == '__main__':
    main()
