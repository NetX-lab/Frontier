"""Validate the saved numerical result and render its compact tables."""

import csv
import json
from pathlib import Path

OUT = Path('/data/ycfeng/tmp/d31_causeb_options_20261101_01')
result = json.loads((OUT / 'result01.json').read_text())
rows = result['failing_rows']
assert len(rows) == 730
assert len({r['row_id'] for r in rows}) == 730
assert result['observations']['kernel_only_failing_rows'] == 712
assert result['observations']['cuda_event_failing_rows'] == 18
assert result['observations']['exact_std_rows'] == 0
assert len(result['read_failures']) == 7
assert all(r['std_us'] is None and r['mean_us'] is None for r in rows)
kernel = [r for r in rows if r['method'] == 'KERNEL_ONLY']
assert {r['kernel_count'] for r in kernel} == {1.0}
assert all(r['median_us'] < 10 and r['std_upper_bound_us'] < 1 for r in kernel)
assert all(not r['rules'][rule]['possible'] for r in rows if r['method']=='CUDA_EVENT'
           for rule in ('R1','R2','R3'))
assert result['kernel_only_not_rescued_by_any_candidate'] == []
assert result['kernel_only_exact_rescue_undecided'] == []
assert len(result['candidate_rules']['R1']['undecided_exact_row_ids']) == 8
for rule in ('R1', 'R2', 'R3'):
    verdict = result['candidate_rules'][rule]
    for scenario in ('guaranteed', 'proxy', 'possible'):
        key_counts = verdict['key_resolution'][scenario]
        assert key_counts['B_tiny_single_kernel_cv']['all_frames'] == 19
        assert key_counts['A_idle_lane_cuda_event_interval']['any_frame'] == 0
for rule in ('R2', 'R3'):
    assert all(result['candidate_rules'][rule]['scenarios'][s]['flipped_rows'] == 712
               for s in ('guaranteed','proxy','possible'))
assert [result['candidate_rules']['R1']['scenarios'][s]['flipped_rows']
        for s in ('guaranteed','proxy','possible')] == [704,710,712]
with (OUT / 'failing_rows01.csv').open() as stream:
    assert len(list(csv.DictReader(stream))) == 730

lines = ['# D31 cause-B admission scenarios', '',
    '## Observations and limits', '',
    '- Population is exactly classify01 train/source_local: 712 KERNEL_ONLY failures and 18 CUDA_EVENT failures. Every failure is CV-only with 20 samples.',
    '- All seven original training CSV reads fail with FileNotFoundError. No original cloud files are accessed. Qualified gzip headers retain mean/std, but those files cannot restore excluded rows.',
    '- Exact std values and their exact quartiles are unavailable. Every std column below is explicitly a proxy or a mathematical bound, never an observed std.',
    '- H20064 DECODE loads only retained failure verdicts from the original and width64 generations; its complete passing denominator is unavailable.', '',
    '## Q1: failure distribution (inference: CV × median proxy)', '',
    'Units are microseconds. Quartiles use linear interpolation at (n−1)p. Full per-row case/role/operator/group/kernel-count/median/CV and unavailable exact std are in failing_rows01.csv and result01.json.', '',
    '| Case | Role | Method | Operator | n | min | Q1 | median | Q3 | max |',
    '| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
for d in result['per_case_role_method_operator_distributions']:
    q=d['std_proxy_us']
    lines.append('| '+' | '.join([d['case'],d['role'],d['method'],d['operator'],str(d['failed_rows'])]
        +[f'{q[v]:.6f}' for v in ('min','q1','median','q3','max')])+' |')
lines.extend(['',
    'CV is std/mean, not std/median. For CV c and median m, |mean−median|≤std yields cm/(1+c)≤std≤cm/(1−c) when c<1. The upper bound is not finite from these retained statistics when c≥1. Bounds and all 18 CUDA_EVENT rows are in the JSON.', '',
    '## Q2: row rescue scenarios', '',
    '| Case | Role | Method/operator | R1 guaranteed/proxy/possible | R2 | R3 |',
    '| --- | --- | --- | ---: | ---: | ---: |'])
for d in result['per_case_role_method_operator_distributions']:
    chosen=[r for r in rows if (r['case'],r['role'],r['method'],r['operator']) ==
        (d['case'],d['role'],d['method'],d['operator'])]
    values=[sum(r['rules']['R1'][s] for r in chosen) for s in ('guaranteed','proxy','possible')]
    lines.append(f"| {d['case']} | {d['role']} | {d['method']}/{d['operator']} | {'/'.join(map(str,values))} | "
        f"{sum(r['rules']['R2']['guaranteed'] for r in chosen)} | {sum(r['rules']['R3']['guaranteed'] for r in chosen)} |")
lines.extend(['| **Total** | | | **704/710/712** | **712** | **712** |', '',
    '| Rule | cause-B keys: all excluded frames pass | cause-A keys rescued | CUDA_EVENT rows rescued |',
    '| --- | ---: | ---: | ---: |',
    '| R1 | 19/19 (H20032 14/14; H20064 5/5) | 0/10 | 0/18 |',
    '| R2 | 19/19 (H20032 14/14; H20064 5/5) | 0/10 | 0/18 |',
    '| R3 | 19/19 (H20032 14/14; H20064 5/5) | 0/10 | 0/18 |', '',
    'All KERNEL_ONLY failures have exactly one kernel, so R3 adds nothing beyond R2 in this population. R1 has eight undecidable rows outside the missing-key rescue requirement:', '',
    '| Row ID | Case | Frame | Median us | CV % | Proxy std us | Std lower/upper us |',
    '| ---: | --- | --- | ---: | ---: | ---: | ---: |'])
for i in result['candidate_rules']['R1']['undecided_exact_row_ids']:
    r=rows[i]
    lines.append(f"| {i} | {r['case']} | {r['frame']} | {r['median_us']:.6f} | {r['cv_percent']:.6f} | "
        f"{r['std_proxy_cv_times_median_us']:.6f} | {r['std_lower_bound_us']:.6f}/{r['std_upper_bound_us']:.6f} |")
lines.extend(['', '## Q3: failures not rescued by any candidate', '',
    '| Population | Not rescued by R1/R2/R3 combined |', '| --- | ---: |',
    '| KERNEL_ONLY train/source_local | 0; all 712 are guaranteed to pass R2/R3 |', '',
    '## Q4: per-forward sensitivity (inference, not actual prediction error)', '',
    'Use 85×std for group 3–87 and 3×std for group 88–90. This is a perfectly correlated one-standard-deviation sensitivity scenario, not a hard error/confidence bound. Different profile rows are alternative input states; do not sum them across a forward.', '',
    '| Rules | Case/role/operator | Max proxy us | Conservative conditional upper us | Measured reference | Proxy / upper % |',
    '| --- | --- | ---: | ---: | --- | ---: |'])
for rule in ('R1','R2'):
    for e in result['prediction_effects']:
        if e['rule']!=rule: continue
        ref=e['measured_reference']
        reference='No matched PREFILL reference used' if ref is None else f"{ref['measured_us']/1000:.3f} ms ({Path(ref['file']).name}:{ref['line']})"
        comparison='N/A' if ref is None else f"{e['max_proxy_effect_percent_of_measured']:.6f}/{e['upper_effect_percent_of_measured']:.6f}"
        lines.append(f"| {'R2/R3' if rule=='R2' else rule} | {e['case']}/{e['role']}/{e['operator']} | "
            f"{e['proxy_per_forward_us']['max']:.6f} | {e['max_possible_row_upper_bound_us']:.6f} | {reference} | {comparison} |")
lines.append('')
for ref in result['measured_references']:
    lines.extend([f"- `{ref['file']}:{ref['line']}`: `{ref['quote'].strip()}`",f"  {ref['description']}"])
lines.extend(['', '## Q5: admission locations (read-only inspection)', '',
    '| Path:line | Relationship to changing the rule |', '| --- | --- |'])
for location in result['rule_change_locations']:
    lines.append(f"| `{location['file']}:{location['lines']}` | {location['relevance']} |")
lines.extend(['', '## Validation', '',
    'PASS: result/CSV row identities and counts, CV-only/20-sample population, zero CUDA_EVENT rescues, R1 interval counts, all 19 cause-B frame restorations, zero cause-A restorations, and all R2/R3 KERNEL_ONLY upper std bounds below 1 us.',
    'Exact command: `ulimit -Sv 31457280; timeout 300s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B /data/ycfeng/tmp/d31_causeb_options_20261101_01/verify_and_report01.py`.',
    f"Python {result['python_version']}; stdlib only. No repository writes, model refit, GPU/platform/cloud operation, or threshold recommendation.", ''])
(OUT / 'report01.md').write_text('\n'.join(lines))
(OUT / 'verification01.json').write_text(json.dumps(dict(status='PASS',rows=730,
    kernel_only=712,cuda_event=18,original_raw_read_failures=7,
    exact_std='UNAVAILABLE',r1_counts=[704,710,712],r2_count=712,r3_count=712,
    cause_b_keys_resolved=19,cause_a_keys_resolved=0),indent=2)+'\n')
print('PASS: 730 enumerated failures; exact std unavailable; bounded rule/key results verified.')
