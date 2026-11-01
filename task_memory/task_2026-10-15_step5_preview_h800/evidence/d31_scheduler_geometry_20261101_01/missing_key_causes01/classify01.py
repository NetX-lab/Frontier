"""Trace every retained missing source key to the CV-failing observations of its excluded frames."""

from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics

TASK = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800')
SUPPORT = TASK / 'evidence/d31_gate_physical_20261031_01/support_entry03'
RESULTS = Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01/results')
OBSERVATIONS = {
    ('h200_32', 'PREFILL', 'CUDA_EVENT'): RESULTS / 'item2b_h20032_prefill_cuda_event_20261030_01/analysis01/observations.csv',
    ('h200_32', 'PREFILL', 'KERNEL_ONLY'): RESULTS / 'item2b_h20032_prefill_kernel_only_20261030_01/analysis01/observations.csv',
    ('h200_32', 'DECODE', 'KERNEL_ONLY'): RESULTS / 'item2b_h20032_decode_kernel_only_20261030_01/analysis01/observations.csv',
    ('h200_64', 'PREFILL', 'CUDA_EVENT'): Path('/data/ycfeng/tmp/d31_h20064_source_followup_submit_20261031_01/results/'
        'item2b_h20064_prefill_cuda_event_source_followup_20261031_01/analysis01/observations.csv'),
    ('h200_64', 'PREFILL', 'KERNEL_ONLY'): RESULTS / 'item2b_h20064_prefill_kernel_only_20261030_01/analysis01/observations.csv',
}
H20064_DECODE_FAILURES = Path('/data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/h20064_decode_preparation01/quality_failures.json')


def load_observations():
    rows = defaultdict(list)
    for (case, role, method), path in OBSERVATIONS.items():
        with path.open() as stream:
            for row in csv.DictReader(stream):
                rows[(case, role)].append(dict(row, case=case, role=role))
    for item in json.loads(H20064_DECODE_FAILURES.read_text())['observations']:
        rows[('h200_64', 'DECODE')].append(dict(item['observation'], case='h200_64', role='DECODE',
            generation=item['generation']))
    return rows


def frame_of(row):
    rank = row['moe_ep_rank']
    return (row['method'], row['moe_input_id'], row['moe_layer_ids'], row['moe_frame_scope'],
        str(row['moe_source_lane_id']), None if rank in ('', None) else int(rank))


def main():
    rows = load_observations()
    frames = defaultdict(list)
    for (case, role), items in rows.items():
        for row in items:
            if row['split'] == 'train' and row['moe_frame_scope'] == 'source_local':
                frames[(case, role) + frame_of(row)].append(row)
    keys = []
    for case in ('h200_64', 'h200_32'):
        exclusions = json.loads((SUPPORT / case / 'source_key_exclusions.json').read_text())
        by_key = defaultdict(list)
        for item in exclusions:
            identity = (item['role'], item['method'], item['moe_layer_ids'], item['gathered_physical_rows'], tuple(item['feature_key']))
            by_key[identity].extend(tuple(str(v) if i == 4 else v for i, v in enumerate(f)) for f in item['excluded_original_frames'])
        for missing in json.loads((SUPPORT / case / 'missing_keys.json').read_text()):
            key = missing['key']
            identity = (key['role'], key['method'], key['moe_layer_ids'], key['gathered_physical_rows'],
                (float(key['source_physical_rows']), float(key['source_live_rows'])))
            excluded = by_key.get(identity, [])
            if not excluded and key['role'] == 'PREFILL' and key['method'] == 'CUDA_EVENT':
                # Idle-lane keys were never retained in a qualified frame; list their measured training frames.
                excluded = sorted({f[2:] for f in frames if f[0] == case and f[1] == 'PREFILL' and f[2] == 'CUDA_EVENT'
                    and f[4] == key['moe_layer_ids'] and f[6] != '0' and any(
                        r['operator'] == key['operator'] and r['admitted'] == 'False' for r in frames[f])})
            failing = []
            for frame in excluded:
                matched = frames.get((case, key['role']) + tuple(frame))
                assert matched, (case, key, frame)
                for row in matched:
                    if row['admitted'] == 'False':
                        failing.append(dict(frame='/'.join(map(str, frame[1:])), operator=row['operator'],
                            reasons=row['reasons'], cv=round(float(row['cv']), 6), median_ms=float(row['actual_ms']),
                            kernels=float(row['actual_kernel_count'])))
            assert failing, (case, key)
            assert all(f['reasons'] == "['cv']" for f in failing), (case, key)
            own = [f for f in failing if f['operator'] == key['operator']]
            idle_event = key['method'] == 'CUDA_EVENT' and (key['source_physical_rows'], key['source_live_rows']) == (1, 0)
            tiny_kernel = all(f['kernels'] == 1.0 and f['median_ms'] < 0.010 for f in failing)
            assert idle_event != tiny_kernel or not idle_event, (case, key)
            cause = ('A_idle_lane_cuda_event_interval' if idle_event else
                'B_tiny_single_kernel_cv' if tiny_kernel and key['method'] == 'KERNEL_ONLY' else 'UNCLASSIFIED')
            keys.append(dict(case=case, role=key['role'], method=key['method'], operator=key['operator'],
                group=key['moe_layer_ids'], gathered=key['gathered_physical_rows'],
                physical_live=[key['source_physical_rows'], key['source_live_rows']], all_dummy=key['all_dummy'],
                queries=missing['queries'], reason=missing['reason'], cause=cause,
                own_operator_failed=bool(own), failing_operators=sorted({f['operator'] for f in failing}),
                failing_cv_range=[min(f['cv'] for f in failing), max(f['cv'] for f in failing)],
                failing_median_ms_range=[min(f['median_ms'] for f in failing), max(f['median_ms'] for f in failing)],
                excluded_frames=['/'.join(map(str, f[1:])) for f in excluded], failing_observations=failing))
    population = {}
    for (case, role), items in sorted(rows.items()):
        for method in ('CUDA_EVENT', 'KERNEL_ONLY'):
            for operator in ('moe_gating_linear', 'moe_gating_routing_topk', 'moe_input_quantize'):
                chosen = [r for r in items if r['split'] == 'train' and r['moe_frame_scope'] == 'source_local'
                    and r['method'] == method and r['operator'] == operator]
                failed = [r for r in chosen if r['admitted'] == 'False']
                if not failed:
                    continue
                complete = case != 'h200_64' or role != 'DECODE'
                population[f'{case}/{role}/{method}/{operator}'] = dict(
                    train_observations=len(chosen) if complete else None, failed=len(failed),
                    failed_median_ms_quartiles=[round(q, 6) for q in statistics.quantiles(
                        [float(r['actual_ms']) for r in failed], n=4)] if len(failed) > 1 else [float(failed[0]['actual_ms'])],
                    failed_cv_range=[round(min(float(r['cv']) for r in failed), 6), round(max(float(r['cv']) for r in failed), 6)],
                    failed_below_10us=sum(float(r['actual_ms']) < 0.010 for r in failed))
    result = dict(keys=keys, failing_population=population,
        limitation='H20064 DECODE reads preserved failure verdicts only; its passing population is not counted here.')
    out = Path(__file__).resolve().parent / 'missing_key_causes01.json'
    out.write_text(json.dumps(result, indent=2) + '\n')
    result['cause_counts'] = {f'{case}/{cause}': sum(k['case'] == case and k['cause'] == cause for k in keys)
        for case in ('h200_64', 'h200_32') for cause in sorted({k['cause'] for k in keys})}
    out.write_text(json.dumps(result, indent=2) + '\n')
    for item in keys:
        print(item['case'], item['role'], item['method'], item['operator'], item['group'], item['gathered'],
            item['physical_live'], item['queries'], item['cause'], 'own' if item['own_operator_failed'] else 'paired',
            item['failing_operators'], item['failing_cv_range'], [round(v * 1000, 3) for v in item['failing_median_ms_range']])
    print(json.dumps(result['cause_counts'], indent=1))


if __name__ == '__main__':
    main()
