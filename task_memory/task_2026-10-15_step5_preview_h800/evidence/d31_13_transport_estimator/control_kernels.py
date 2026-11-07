"""Use P1's retained five-call timelines to expose a diagnostic four-part bridge.

The original acquisition lacks K5, so its true three-part causal decomposition
remains non-identifiable. P1 supports one profiled control replay per call site
and five sequence replays, all in pass 2; neither is an admitted price source.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics as st
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from frontier.profiling.collectives.vllm_collective_benchmark import last_entry, _percentile


def stats(v):
    v = list(v)
    return dict(n=len(v), mean_us=st.fmean(v), median_us=st.median(v),
                p10_us=_percentile(v, .1), p90_us=_percentile(v, .9),
                min_us=min(v), max_us=max(v), std_us=st.pstdev(v))


def control(record, groups):
    durations, spans, means = [], [], []
    ranks, overlaps = {}, []
    for rank, events in enumerate(record['per_rank_timeline']):
        kernels = sorted((e for e in events if e['kind'] == 'device'), key=lambda e:e['start_us'])
        assert len(kernels) == 5, (record['scenario'], record['call'], rank, len(kernels))
        expected = ('AllGather' if 'dispatch' in record['call'] else 'ReduceScatter'
                    if 'combine' in record['call'] else 'allreduce_fusion_kernel_oneshot_lamport')
        assert all(expected in e['name'] for e in kernels)
        values = [e['end_us'] - e['start_us'] for e in kernels]
        durations.append(values); means.append([st.fmean(values)])
        spans.append([(max(e['end_us'] for e in kernels)-kernels[0]['start_us'])/5])
        gaps = [b['start_us'] - a['end_us'] for a,b in zip(kernels,kernels[1:])]
        ranks[str(rank)] = {'kernel_durations_us': values, 'gaps_us': gaps,
                            'span_per_call_us': spans[-1][0]}
        overlaps.extend(g for g in gaps if g < 0)
    assert not any(e for rank_errors in record['per_rank_timeline_errors'] for e in rank_errors)
    callwise = last_entry(durations, groups)
    return {'kernel_shortest_peer': stats(callwise),
            'min_of_rank_kernel_means': stats(last_entry(means, groups)),
            'shortest_rank_profile_span_div5': stats(last_entry(spans, groups)),
            'by_group_kernel_shortest_peer': {'/'.join(map(str,g)):stats(last_entry(durations,[g])) for g in groups},
            'ranks': ranks, 'negative_gap_count': len(overlaps),
            'most_negative_gap_us': min(overlaps) if overlaps else None,
            'ordinal_peer_matching': 'provisional chronological order; overlapping TP kernels have no graph-node/correlation receipt' if overlaps else 'five non-overlapping kernels in rank-local chronological order',
            'rank_durations_count': len(durations)*5, 'profile_replays': 1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    x = json.loads(args.comparison.read_text())
    result = {'diagnostic_only': True, 'candidate_prices': [], 'python': sys.version,
              'source_acquisition_bridge_category': 'unresolved', 'controls': {}, 'splits': {}}
    for dp, widths in x['p1_controls'].items():
        result['controls'][dp] = {}
        path = Path(next(iter(widths.values()))['source']) / 'kernels.jsonl'
        with path.open() as f:
            records = {(r['scenario'],r['call']):(i,r) for i,text in enumerate(f,1) if (r:=json.loads(text))}
        source_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        for width, source in widths.items():
            result['controls'][dp][width] = {}
            for key, c in source['calls'].items():
                unique = {(r['scenario'],r['call']):r for r in c['source_rows']}
                cells = []
                for identity, row in unique.items():
                    line, record = records[identity]
                    cells.append({'kernel_jsonl_line': line, 'scenario': identity[0], 'call': identity[1],
                                  'native_api_op': row['native_api_op'], **control(record, row['group_ranks'])})
                total = sum(cell['kernel_shortest_peer']['n'] for cell in cells)
                mean = sum(cell['kernel_shortest_peer']['n']*cell['kernel_shortest_peer']['mean_us'] for cell in cells)/total
                # P1 sequence uses the original embedding issue for all TP positions.
                chosen = next(cell for cell in cells if cell['call'] == 'embedding_all_reduce') if key == 'tp_all_reduce' else cells[0]
                chosen_rows = [r for r in c['source_rows'] if r['call']==chosen['call']]
                c1 = st.median(r['row_last_entry_median_us'] for r in chosen_rows)
                result['controls'][dp][width][key] = {'source':str(path), 'source_sha256':source_sha,
                    'pooled_call_sites':cells, 'pooled_kernel_n':total, 'pooled_kernel_mean_us':mean,
                    'matched_sequence_issue':chosen, 'matched_event_price_us':c1,
                    'matched_event_source_rows':chosen_rows, 'all_call_sites_event_price_us':c['hierarchical_price_us']}
    for window, splits in x['splits'].items():
        dp = 'dp2' if window.startswith('e_') else 'dp4'
        width = window.rsplit('b',1)[1]
        result['splits'][window] = {}
        for key,r in splits.items():
            c = result['controls'][dp][width][key]
            k5 = c['matched_sequence_issue']['kernel_shortest_peer']['mean_us']
            c1, c0, seq, n = c['matched_event_price_us'], r['current_price_us'], r['sequence_kernel_us'], r['native_us']
            scale = r['calls_per_step']/1000
            parts = {'acquisition_bridge':(c1-c0)*scale, 'p1_estimator':(k5-c1)*scale,
                     'p1_replay_context':(seq-k5)*scale, 'native_minus_p1_sequence':(n-seq)*scale}
            result['splits'][window][key] = {'k5_p1_us':k5, 'c1_matched_us':c1, 'c0_us':c0, 'sequence_us':seq, 'native_us':n,
                'parts_ms':parts, 'categories':{k:'unresolved' for k in parts},
                'native_minus_current_ms':(n-c0)*scale,
                'closure_error_ms':sum(parts.values())-(n-c0)*scale,
                'original_three_way_split':'NOT_IDENTIFIABLE: no original K5. P1 four-part numerical bridge is not a causal three-part result.',
                'limits':'One profiled control replay per call site; five sequence replays in pass 2 only. '
                    'Control profile and sequence profile are separate executions; profiler perturbation and cross-acquisition variation remain.'}
    # Residual already identified in follow-up 3: isolate its contribution to
    # the mean transport itself, not the larger critical-rail/wait amounts.
    result['native_stall_transport_residuals'] = {}
    for window in ('t036','t048'):
        path=Path(f'/data/ycfeng/tmp/d31_13_dispatch/rails_{window}.json')
        rails=json.loads(path.read_text()); n=len(rails['steps'])
        result['native_stall_transport_residuals'][window] = {}
        for call in ('dispatch','combine'):
            stalls=[r for step in rails['steps'] for r in step[call]['stalls']]
            result['native_stall_transport_residuals'][window][call] = {
                'category':'(a) residual', 'source':str(path), 'stall_calls':len(stalls),
                'above_own_rail_median_ms_per_step':sum(r['above_median_us'] for r in stalls)/(8*n*1000),
                'limit':'Diagnostic subset of native transport; do not add to any split. '
                        'Rail median and >1ms threshold identify rare events, not a replacement price statistic.'}
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['splits'],indent=2))


if __name__=='__main__':
    main()
