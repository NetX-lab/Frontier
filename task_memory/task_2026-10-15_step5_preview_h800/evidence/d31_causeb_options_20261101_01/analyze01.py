"""Read-only D31 admission scenarios; write artifacts only beside this script.

No model, GPU, platform, or cloud operation is performed. Missing original raw
CSVs are recorded, never replaced by fabricated standard deviations. CV*median
is an explicitly labeled proxy. Mean/median bounds separately settle rules
whose outcomes do not depend on the missing exact mean.
"""

from collections import Counter, defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import platform
import runpy
import statistics
import sys

OUT = Path('/data/ycfeng/tmp/d31_causeb_options_20261101_01')
REPO = Path('/data/ycfeng/Frontier/.worktrees/step5-preview')
TASK = REPO / 'task_memory/task_2026-10-15_step5_preview_h800'
CLASSIFIER = TASK / 'evidence/d31_scheduler_geometry_20261101_01/missing_key_causes01/classify01.py'
QUALIFIED = Path('/data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01')
RULES = {
    'R1': dict(single_kernel=True, median_lt_us=10.0, std_le_us=0.5),
    'R2': dict(single_kernel=True, median_lt_us=10.0, std_le_us=1.0),
    'R3': dict(single_kernel=False, median_lt_us=10.0, std_le_us=1.0),
}
LAYER_COUNTS = {'3-87': 85, '88-90': 3}
csv.field_size_limit(sys.maxsize)


def distribution(values):
    ordered = sorted(values)
    if not ordered:
        return None
    # Linear interpolation at (n-1)*p, as pandas' default quantile method.
    def quantile(p):
        location = (len(ordered) - 1) * p
        left, right = math.floor(location), math.ceil(location)
        return ordered[left] + (location - left) * (ordered[right] - ordered[left])
    return dict(n=len(ordered), min=ordered[0], q1=quantile(.25),
                median=quantile(.5), q3=quantile(.75), max=ordered[-1])


def row_key(row):
    rank = row['moe_ep_rank']
    return (row['method'], row['moe_input_id'], row['moe_layer_ids'],
            row['moe_frame_scope'], int(float(row['moe_source_lane_id'])),
            None if rank in ('', None) else int(float(rank)), row['operator'])


def group_counts(rows):
    counts = Counter((r['case'], r['role'], r['method'], r['operator']) for r in rows)
    return [dict(case=c, role=r, method=m, operator=o, rows=n)
            for (c, r, m, o), n in sorted(counts.items())]


def scenario_pass(row, rule, scenario):
    if row['cv'] <= .05:
        return True
    if row['median_us'] >= rule['median_lt_us']:
        return False
    if rule['single_kernel'] and row['kernel_count'] != 1:
        return False
    value = row['std_us'] if row['std_us'] is not None else {
        'guaranteed': row['std_upper_bound_us'],
        'proxy': row['std_proxy_cv_times_median_us'],
        'possible': row['std_lower_bound_us'],
    }[scenario]
    return value is not None and value <= rule['std_le_us']


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    classifier = runpy.run_path(str(CLASSIFIER))  # main() is deliberately not run.
    loaded = classifier['load_observations']()
    classified = json.loads(CLASSIFIER.with_name('missing_key_causes01.json').read_text())
    decode_manifest = json.loads((classifier['H20064_DECODE_FAILURES'].parent / 'manifest.json').read_text())
    generations, origins = {}, {}
    for (case, role, method), path in classifier['OBSERVATIONS'].items():
        generation = path.parent.parent.name
        generations[generation] = dict(case=case, role=role, method=method,
            summary=path.parent / 'summary.json', observations=str(path))
        origins[(case, role, method)] = generation
    for source in decode_manifest['sources']:
        generations[source['generation']] = dict(case='h200_64', role='DECODE', method='KERNEL_ONLY',
            summary=Path(source['summary']['path']), observations=source['observations']['path'])

    selected, outside, read_failures = [], [], []
    for (case, role), items in sorted(loaded.items()):
        for observation_index, row in enumerate(items):
            if row['admitted'] != 'False':
                continue
            item = dict(row)
            item['generation'] = row.get('generation', origins.get((case, role, row['method'])))
            item['loaded_observation_index'] = observation_index
            if row['split'] == 'train' and row['moe_frame_scope'] == 'source_local':
                selected.append(item)
            else:
                outside.append(item)

    source_inventory, exact_stats = [], {}
    for generation, spec in sorted(generations.items()):
        summary = json.loads(spec['summary'].read_text())
        sources = [Path(p) for p in summary['input_csv_sha256'] if '/train/' in p]
        assert len(sources) == 1
        source = sources[0]
        filename = 'moe_kernel_only.csv.gz' if spec['method'] == 'KERNEL_ONLY' else 'moe.csv.gz'
        qualified = QUALIFIED / spec['case'] / spec['role'].lower() / filename
        with gzip.open(qualified, 'rt', newline='') as stream:
            qualified_header = next(csv.reader(stream))
        entry = dict(generation=generation, source_csv=str(source),
            observation_source=spec['observations'], observation_has_std=False,
            observation_has_mean=False, qualified_csv_header_reference=str(qualified),
            raw_schema_has_mean='time_stats.moe_gating_linear.mean' in qualified_header,
            raw_schema_has_std='time_stats.moe_gating_linear.std' in qualified_header,
            qualified_csv_cannot_restore_excluded_rows=True)
        wanted = {row_key(r): r for r in selected if r['generation'] == generation}
        try:
            with source.open(newline='') as stream:
                reader = csv.DictReader(stream)
                entry.update(original_raw_read='PASS', source_csv_header=reader.fieldnames)
                for raw in reader:
                    for key, observation in wanted.items():
                        raw_identity = dict(raw, method=raw['measurement_type'], operator=key[-1])
                        if row_key(raw_identity) != key:
                            continue
                        prefix = 'time_stats.' + key[-1] + '.'
                        values = {name: float(raw[prefix + name]) for name in ('mean', 'median', 'std')}
                        assert math.isclose(values['std'] / values['mean'], float(observation['cv']),
                                            rel_tol=1e-12, abs_tol=1e-12)
                        assert math.isclose(values['median'], float(observation['actual_ms']), rel_tol=1e-12)
                        exact_stats[(generation, key)] = values
        except (OSError, csv.Error) as exc:
            failure = dict(path=str(source), operation='read_original_raw_training_csv',
                           error_type=type(exc).__name__, error=str(exc))
            read_failures.append(failure)
            entry.update(original_raw_read='FAIL', failure=failure)
        source_inventory.append(entry)

    failing_rows = []
    for i, row in enumerate(sorted(selected, key=lambda r: (
            r['case'], r['role'], r['method'], r['operator'], r['moe_layer_ids'],
            r['generation'], r['moe_input_id'], int(float(r['moe_source_lane_id']))))):
        cv, median = float(row['cv']), float(row['actual_ms']) * 1000
        exact = exact_stats.get((row['generation'], row_key(row)))
        std = None if exact is None else exact['std'] * 1000
        proxy = cv * median
        # At least half the samples lie on each side of the median. Cantelli's
        # inequality therefore implies abs(mean-median) <= population std.
        # Substitute std=cv*mean to obtain these conservative exact bounds.
        lower = std if std is not None else proxy / (1 + cv)
        upper = std if std is not None else proxy / (1 - cv) if cv < 1 else None
        rank = row['moe_ep_rank']
        frame = '/'.join(map(str, (row['moe_input_id'], row['moe_layer_ids'], row['moe_frame_scope'],
                                  str(row['moe_source_lane_id']), None if rank in ('', None) else int(rank))))
        item = dict(row_id=i, case=row['case'], role=row['role'], method=row['method'],
            operator=row['operator'], group=row['moe_layer_ids'], generation=row['generation'],
            frame=frame, source_lane=int(float(row['moe_source_lane_id'])), split=row['split'],
            kernel_count=float(row['actual_kernel_count']), median_us=median, cv=cv, cv_percent=cv*100,
            samples=float(row['samples']), reasons=row['reasons'], std_us=std,
            mean_us=None if exact is None else exact['mean']*1000,
            std_proxy_cv_times_median_us=proxy, std_lower_bound_us=lower, std_upper_bound_us=upper,
            std_status='OBSERVED_RAW_STD' if exact else 'EXACT_STD_UNAVAILABLE_PROXY_AND_BOUNDS_ONLY',
            routed_layers=LAYER_COUNTS[row['moe_layer_ids']],
            per_forward_proxy_us=LAYER_COUNTS[row['moe_layer_ids']]*proxy,
            per_forward_lower_bound_us=LAYER_COUNTS[row['moe_layer_ids']]*lower,
            per_forward_upper_bound_us=None if upper is None else LAYER_COUNTS[row['moe_layer_ids']]*upper,
            original_observation=dict(row))
        assert item['reasons'] == "['cv']" and item['samples'] == 20
        item['rules'] = {name: {scenario: scenario_pass(item, rule, scenario)
            for scenario in ('guaranteed', 'proxy', 'possible')} for name, rule in RULES.items()}
        failing_rows.append(item)

    groups = defaultdict(list)
    for row in failing_rows:
        groups[(row['case'], row['role'], row['method'], row['operator'])].append(row)
    distributions = []
    for (case, role, method, operator), rows in sorted(groups.items()):
        distributions.append(dict(case=case, role=role, method=method, operator=operator,
            failed_rows=len(rows), median_us=distribution([r['median_us'] for r in rows]),
            cv_percent=distribution([r['cv_percent'] for r in rows]), exact_std_us=None if any(
                r['std_us'] is None for r in rows) else distribution([r['std_us'] for r in rows]),
            std_proxy_us=distribution([r['std_proxy_cv_times_median_us'] for r in rows]),
            std_lower_bound_us=distribution([r['std_lower_bound_us'] for r in rows]),
            std_upper_bound_us=None if any(r['std_upper_bound_us'] is None for r in rows) else
                distribution([r['std_upper_bound_us'] for r in rows])))

    by_frame = defaultdict(list)
    for row in failing_rows:
        by_frame[(row['case'], row['role'], row['method'], row['frame'])].append(row)
    key_results = []
    for index, key in enumerate(classified['keys']):
        frame_rows = [by_frame[(key['case'], key['role'], key['method'], f)] for f in key['excluded_frames']]
        assert all(frame_rows)
        assert sum(map(len, frame_rows)) == len(key['failing_observations'])
        entry = {k: v for k, v in key.items() if k != 'failing_observations'}
        entry['key_index'] = index
        entry['frame_row_ids'] = [[r['row_id'] for r in rows] for rows in frame_rows]
        entry['rules'] = {}
        for rule in RULES:
            entry['rules'][rule] = {}
            for scenario in ('guaranteed', 'proxy', 'possible'):
                frames = [all(r['rules'][rule][scenario] for r in rows) for rows in frame_rows]
                entry['rules'][rule][scenario] = dict(restored_frames=sum(frames),
                    excluded_frames=len(frames), key_resolved_any_frame=any(frames),
                    all_excluded_frames_pass=all(frames))
        key_results.append(entry)

    rules = {}
    for name, spec in RULES.items():
        rule = dict(condition=spec, scenarios={}, key_resolution={})
        for scenario in ('guaranteed', 'proxy', 'possible'):
            flipped = [r for r in failing_rows if r['rules'][name][scenario]]
            rule['scenarios'][scenario] = dict(flipped_rows=len(flipped),
                per_case_role_method_operator=group_counts(flipped),
                row_ids=[r['row_id'] for r in flipped],
                cuda_event_row_ids=[r['row_id'] for r in flipped if r['method']=='CUDA_EVENT'])
            rule['key_resolution'][scenario] = {cause: dict(total=sum(k['cause']==cause for k in key_results),
                any_frame=sum(k['cause']==cause and k['rules'][name][scenario]['key_resolved_any_frame'] for k in key_results),
                all_frames=sum(k['cause']==cause and k['rules'][name][scenario]['all_excluded_frames_pass'] for k in key_results),
                per_case={case: dict(total=sum(k['case']==case and k['cause']==cause for k in key_results),
                    any_frame=sum(k['case']==case and k['cause']==cause and k['rules'][name][scenario]['key_resolved_any_frame'] for k in key_results),
                    all_frames=sum(k['case']==case and k['cause']==cause and k['rules'][name][scenario]['all_excluded_frames_pass'] for k in key_results))
                    for case in ('h200_32','h200_64')}) for cause in sorted({k['cause'] for k in key_results})}
        rule['undecided_exact_row_ids'] = [r['row_id'] for r in failing_rows
            if r['rules'][name]['guaranteed'] != r['rules'][name]['possible']]
        rules[name] = rule

    references = [dict(case='h200_32', role='DECODE', measured_us=41500.0,
        description='Lower endpoint of measured 41.5-42.3 ms forward-body range, at 9 requests per engine; diagnostic, not clean E2E.',
        file=str(TASK / 'progress.md'), line=2195),
        dict(case='h200_64', role='DECODE', measured_us=56749.0,
        description='Lower endpoint of measured 56.749-59.018 ms native body medians; instrumented diagnostic, not clean E2E.',
        file=str(TASK / 'summary.md'), line=413)]
    for ref in references:
        ref['quote'] = Path(ref['file']).read_text().splitlines()[ref['line']-1]
    effects = []
    for rule in RULES:
        for identity, rows in sorted(groups.items()):
            if identity[2] != 'KERNEL_ONLY':
                continue
            chosen = [r for r in rows if r['rules'][rule]['proxy']]
            guaranteed = [r for r in rows if r['rules'][rule]['guaranteed']]
            possible = [r for r in rows if r['rules'][rule]['possible']]
            reference = next((r for r in references if (r['case'],r['role'])==identity[:2]), None)
            if chosen:
                upper = max(r['routed_layers'] * min(r['std_upper_bound_us'],
                    RULES[rule]['std_le_us']) for r in possible)
                effects.append(dict(rule=rule, case=identity[0], role=identity[1], method=identity[2], operator=identity[3],
                    guaranteed_rows=len(guaranteed), proxy_rescued_rows=len(chosen), possible_rows=len(possible),
                    proxy_per_forward_us=distribution([r['per_forward_proxy_us'] for r in chosen]),
                    max_possible_row_upper_bound_us=upper,
                    measured_reference=reference,
                    max_proxy_effect_percent_of_measured=None if reference is None else
                        max(r['per_forward_proxy_us'] for r in chosen)/reference['measured_us']*100,
                    upper_effect_percent_of_measured=None if reference is None else upper/reference['measured_us']*100))

    locations = [
        dict(file='tests/integration/step5_pd/moe_curve_analysis.py', lines='69-90',
             relevance='Direct MoE row admission: mean/median/std/kernel_count already available; CV test at 87-88.'),
        dict(file='tests/integration/step5_pd/moe_curve_analysis.py', lines='153-160,246,252-253',
             relevance='Shared quality result consumed; CLI requires max_cv<=0.05. OR exceptions need not change the CV ceiling.'),
        dict(file='tests/integration/step5_pd/moe_qualified_models.py', lines='356-357',
             relevance='Production qualified input rechecks shared observation_quality with 20 samples/max_cv=0.05; shared OR logic would propagate.'),
        dict(file='tests/unit/test_step5_moe_curve_analysis.py', lines='16-29',
             relevance='test_cv_boundary_and_each_invalid_statistic_are_retained pins CV=0.05 pass / 0.050001 fail and other invalid statistics.'),
        dict(file='tests/unit/test_step5_moe_curve_analysis.py', lines='76-114',
             relevance='test_shared_fit_excludes_rejected_rows_and_heldout_values pins quality filtering and heldout isolation.'),
        dict(file=str(CLASSIFIER.relative_to(REPO)), lines='35-38,45-47,49-75',
             relevance='Frame identity and source-key exclusion mapping used here, not the row-admission implementation.'),
        dict(file='task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_qualified_moe_inputs_20261031/export_qualified_frames01.py', lines='38-42,65-74',
             relevance='Whole-frame export uses all original admitted flags; observations/exports must be regenerated after any approved rule change.'),
        dict(file='/data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01/h20064_decode_preparation01/prepare_assembly.py', lines='64-85,169',
             relevance='H20064 merged DECODE keeps original failure verdicts and joint frame policy.'),
        dict(file='tests/integration/step5_pd/gating_live_domain_probe.py', lines='153-154',
             relevance='Separate gating probe quality using plan[max_cv]; not the classifier population path.'),
        dict(file='frontier/profiling/step5/rows.py', lines='42-55',
             relevance='Separate attention stability gate combines CV and median disagreement; not MoE row admission.'),
        dict(file='frontier/profiling/step5/main.py', lines='41,54-55',
             relevance='Separate attention max_time_cv default/validation; not required for a MoE-only rule change.'),
        dict(file='frontier/profiling/step5/job.py', lines='98,199',
             relevance='Separate attention launch arguments max-time-cv=0.05; not required for a MoE-only rule change.'),
    ]
    outside_counts = Counter((r['case'],r['role'],r['split'],r['method'],r['moe_frame_scope']) for r in outside)
    result = dict(status='COMPLETE_READ_ONLY_ANALYSIS_EXACT_STD_BLOCKED_BY_MISSING_RAW',
        task_id='d31_causeb_options_20261101_01', python=sys.executable, python_version=platform.python_version(),
        invocation='ulimit -Sv 31457280; timeout 300s /data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python -B /data/ycfeng/tmp/d31_causeb_options_20261101_01/analyze01.py',
        scope='Exact classify01 population: train/source_local; all failing operators included. H20064 DECODE has preserved failures only, including original and width64 generations as classify01 loads them.',
        source_inventory=source_inventory, read_failures=read_failures,
        observations=dict(kernel_only_failing_rows=sum(r['method']=='KERNEL_ONLY' for r in failing_rows),
            cuda_event_failing_rows=sum(r['method']=='CUDA_EVENT' for r in failing_rows),
            exact_std_rows=sum(r['std_us'] is not None for r in failing_rows),
            all_failures_cv_only=True, all_failures_have_20_samples=True,
            cause_counts=Counter(k['cause'] for k in key_results)),
        statistical_inferences=dict(proxy='std_proxy_us = CV * median_us; NOT the observed standard deviation.',
            exact_identity='std_us = CV * mean_us; original raw schema retains mean/std, but excluded rows are absent locally.',
            mean_median_bound='abs(mean-median)<=population_std; median has at least half the samples on each side (Cantelli).',
            std_bound='CV*median/(1+CV) <= std <= CV*median/(1-CV), when CV<1; no finite upper bound here for CV>=1.',
            rule_bounds='guaranteed uses std upper bound; possible uses std lower bound; proxy assumes mean=median. Bounds may be conservative.',
            quartiles='linear interpolation at (n-1)*p (pandas default), not classify01 statistics.quantiles exclusive convention.',
            prediction_effect='layers*std is a linear, perfectly correlated one-standard-deviation sensitivity scenario, not a hard error bound or an actual model-refit change. Different profiled rows are alternative input states and are not summed.'),
        failing_rows=failing_rows, per_case_role_method_operator_distributions=distributions,
        candidate_rules=rules, cause_key_results=key_results,
        kernel_only_not_rescued_by_any_candidate=[r['row_id'] for r in failing_rows if r['method']=='KERNEL_ONLY'
            and not any(r['rules'][name]['possible'] for name in RULES)],
        kernel_only_exact_rescue_undecided=[r['row_id'] for r in failing_rows if r['method']=='KERNEL_ONLY'
            and not any(r['rules'][name]['guaranteed'] for name in RULES)],
        prediction_effects=effects, measured_references=references,
        rule_change_locations=locations,
        outside_classifier_population=dict(failing_rows=len(outside),
            counts=[dict(case=c,role=r,split=s,method=m,frame_scope=f,rows=n)
                for (c,r,s,m,f),n in sorted(outside_counts.items())],
            not_used_for_training_admission=True, rows=outside),
        limits=['No exact failing-row standard deviations or exact standard-deviation quartiles are available locally.',
            'R1 exact row count is interval-valued unless its missing raw means/stds are restored.',
            'H20064 DECODE passing population denominator is unavailable in classify01 loading.',
            'PREFILL has no matched measured per-forward reference used in this analysis.',
            'Original raw cloud copies were not accessed; no GPU/platform/cloud operation or model refit occurred.'])
    (OUT / 'result01.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    fields = ['row_id','case','role','method','operator','group','generation','frame','kernel_count',
        'median_us','cv_percent','std_us','std_proxy_cv_times_median_us','std_lower_bound_us',
        'std_upper_bound_us','per_forward_proxy_us','per_forward_upper_bound_us','std_status']
    with (OUT / 'failing_rows01.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
        writer.writeheader(); writer.writerows(failing_rows)
    print('COUNTS',json.dumps(result['observations']))
    for distribution_row in distributions:
        print('DISTRIBUTION',json.dumps(distribution_row))
    for name, rule in rules.items():
        print('RULE',name,'guaranteed/proxy/possible',*[rule['scenarios'][s]['flipped_rows']
            for s in ('guaranteed','proxy','possible')], 'key_resolution',json.dumps(rule['key_resolution']),
            'undecided',rule['undecided_exact_row_ids'])
    for row in effects:
        print('EFFECT',json.dumps(row))
    print('UNRESCUED',result['kernel_only_not_rescued_by_any_candidate'])
    print('OUTPUT',str(OUT / 'result01.json'))


if __name__ == '__main__':
    main()
