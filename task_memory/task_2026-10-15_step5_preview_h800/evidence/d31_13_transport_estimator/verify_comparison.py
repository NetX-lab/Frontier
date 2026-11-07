"""Independent CPU evidence checks; no simulation or candidate admission.

Runs with CPython 3.12 to reproduce the original benchmark row medians via its
existing reducer. Checks retained reader outputs, price lookup identities,
explicit missing K5, signed closure and preserved input bytes.
"""
import argparse
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from frontier.profiling.collectives.vllm_collective_benchmark import summarize, last_entry


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison', type=Path, required=True)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    x = json.loads(args.comparison.read_text())
    checks = []

    def check(name, passed, actual=None):
        checks.append({'name': name, 'status': 'PASS' if passed else 'FAIL', 'actual': actual})

    check('diagnostic_only_no_admitted_candidates', x['diagnostic_only'] and not x['candidate_prices'])
    for window, expected in [('t036', 27), ('t048', 23), ('e_t016', 26), ('e_t040', 27)]:
        check(f'{window}_complete_groups', x['native'][window]['matched_groups'] == expected,
              x['native'][window]['matched_groups'])
    for window, widths in [('e_t016', {'8': 3, '16': 23}), ('e_t040', {'24': 27})]:
        observed = {w: r['replicas'] for w, r in x['native'][window]['width_buckets'].items()}
        check(f'{window}_separate_capture_widths', observed == widths, observed)
    receipt = x['native_capture_receipt']
    logged = Path(receipt['source']).read_text().splitlines()[receipt['line']-1]
    check('E_native_capture_receipt_exact_logged_grid',
          str(receipt['sizes']) in logged and 'data_parallel_size=2' in logged)
    check('E_b24_original_row_absent_not_fabricated', x['original']['dp2']['24']['calls'] == {})
    for call, price in x['prices']['dp2']['24'].items():
        endpoints = price['interpolation']
        low, high = endpoints['lower'], endpoints['upper']
        expected = math.exp(math.log(low['price_us']) + math.log(24/16) / math.log(32/16)
                            * math.log(high['price_us']/low['price_us']))
        check(f'E_b24_{call}_existing_loglog_interpolation', abs(expected-price['price_us']) < 1e-8,
              {'expected_us': expected, 'actual_us': price['price_us']})
        check(f'E_b24_{call}_no_exact_samples', price['row_medians']['n'] == 0 and not price['source_rows'])
        for label, endpoint in [('b16', low), ('b32', high)]:
            path = Path(endpoint['source'])
            with path.open() as f:
                csv_rows = {line: row for line, row in enumerate(csv.DictReader(f), 2)}
            values = [float(csv_rows[r['csv_line']]['last_entry_median_us']) for r in endpoint['source_rows']]
            check(f'E_b24_{call}_{label}_endpoint_csv_median',
                  statistics.median(values) == endpoint['price_us'], endpoint['price_us'])
    for window, n in x['native'].items():
        dp = 2 if window.startswith('e_') else 4
        for width, row in n['width_buckets'].items():
            for call, count in [('fp8_dispatch',85),('bf16_dispatch',3),('combine',88),('tp_all_reduce',272)]:
                expected = row['replicas'] * count * (dp if call == 'tp_all_reduce' else 8)
                actual = row['calls'][call]['kernel_shortest_peer']['n']
                check(f'{window}_b{width}_{call}_native_common_sample_count', actual == expected,
                      {'expected': expected, 'actual': actual})
    for window in ['t036', 't048']:
        old = json.loads(Path(f'/data/ycfeng/tmp/d31_13_dispatch/rails_{window}.json').read_text())['summary']['native']
        new = x['native'][window]['width_buckets']['16']['calls']
        for kind, aliases in [('dispatch', ['fp8_dispatch', 'bf16_dispatch']), ('combine', ['combine'])]:
            actual = sum(new[k]['kernel_shortest_peer']['mean_us'] * (85 if k == 'fp8_dispatch' else 3 if k == 'bf16_dispatch' else 88) / 1000 for k in aliases)
            error = actual - old[kind]['mean_transport_mean_ms']
            check(f'{window}_{kind}_matches_unchanged_followup3', abs(error) < 1e-9, error)
    for window, expected in [('t036',-.233363),('t048',-.235393)]:
        r = x['splits'][f'{window}_b16']['tp_all_reduce']
        check(f'{window}_legacy_audit_tp_gap_reproduced', abs(r['legacy_audit_gap_ms']-expected) < 1e-6,
              r['legacy_audit_gap_ms'])
        check(f'{window}_legacy_to_common_tp_bridge_closes',
              abs(r['legacy_audit_gap_ms'] + r['latest_to_shortest_adjustment_ms']
                  - r['native_minus_current_ms']) < 1e-12)
    for name, rows in x['splits'].items():
        for call, r in rows.items():
            check(f'{name}_{call}_signed_two_part_closure', abs(r['closure_error_ms']) <= .01, r['closure_error_ms'])
            check(f'{name}_{call}_three_way_not_fabricated', r['estimator_part_ms'] is None and r['replay_context_part_ms'] is None)
            check(f'{name}_{call}_exclusive_categories', all(r[k] in ['(a) residual', '(b) native benchmark', '(c) confirmed price error', 'unresolved']
                  for k in ['estimator_category', 'replay_context_category', 'remaining_category']))
    for dp, widths in x['original'].items():
        for width, source in widths.items():
            path = Path(source['source'])
            desired = {r['jsonl_line']: [] for c in source['calls'].values() for r in c['source_rows']}
            for call, c in source['calls'].items():
                for r in c['source_rows']:
                    desired[r['jsonl_line']].append((call, r))
            kernels = {}
            with (path / 'kernels.jsonl').open() as f:
                for line in f:
                    r = json.loads(line)
                    kernels[r['scenario'], r['call']] = r['kernels']
                    check_name = f'{dp}_b{width}_kernel_identity_has_no_durations'
                    # Retained per-rank profiling lists contain names, not timed kernels.
                    assert all(isinstance(e, str) for v in r['per_rank_events'] if v for e in v)
            check(check_name, True)
            check(f'{dp}_b{width}_no_retained_isolated_kernel_trace', not any(p.suffix == '.gz' or 'trace' in p.name for p in path.iterdir()))
            reproduced = 0
            with (path / 'measurements.jsonl').open() as f:
                for line, text in enumerate(f, 1):
                    if line not in desired:
                        continue
                    record = json.loads(text); record['kernels'] = kernels[record['scenario'], record['call']]
                    summary = {r['group_rows']: r for r in summarize(record)}
                    for call, expected in desired[line]:
                        actual = summary[expected['group_rows']]['last_entry_median_us']
                        check(f'{dp}_b{width}_raw_row_{line}_{call}_existing_reducer', actual == expected['row_last_entry_median_us'], actual)
                        reproduced += 1
            check(f'{dp}_b{width}_every_source_row_reproduced', reproduced == sum(len(c['source_rows']) for c in source['calls'].values()), reproduced)
            for call, c in source['calls'].items():
                price = x['prices'][dp][width][call]
                check(f'{dp}_b{width}_{call}_raw_to_admitted_price', abs(c['hierarchical_price_us'] - price['price_us']) < 1e-9,
                      c['hierarchical_price_us'] - price['price_us'])
                check(f'{dp}_b{width}_{call}_loader_to_csv_price', abs(price['loader_price_us'] - price['price_us']) < 1e-8)
    for dp, source in x['p1_sequence'].items():
        for case, row in source['cases'].items():
            check(f'{dp}_{case}_five_profiled_replays', row['replicas'] == 5)
            check(f'{dp}_{case}_one_profiled_pass_only', {r['pass'] for r in row['replica_rows']} == {2})
            for call, count in [('fp8_dispatch', 85*8*5), ('bf16_dispatch', 3*8*5), ('combine', 88*8*5)]:
                check(f'{dp}_{case}_{call}_rail_sample_count', row['calls'][call]['kernel_shortest_peer']['n'] == count)
            check(f'{dp}_{case}_matched_272_tp_samples', row['calls']['tp_all_reduce']['kernel_shortest_peer']['n'] == int(dp[-1])*272*5)
    for path, receipt in x['inputs'].items():
        check(f'input_sha256:{path}', sha(path) == receipt['sha256'])
    controls = json.loads(args.control.read_text())
    check('p1_control_no_candidate', controls['diagnostic_only'] and not controls['candidate_prices'])
    for window, rows in controls['splits'].items():
        for call, r in rows.items():
            check(f'{window}_{call}_four_part_closure', abs(r['closure_error_ms']) < .01, r['closure_error_ms'])
            check(f'{window}_{call}_same_total_as_common_estimator', abs(r['native_minus_current_ms'] - x['splits'][window][call]['native_minus_current_ms']) < 1e-10)
            check(f'{window}_{call}_one_category_per_part', all(c == 'unresolved' for c in r['categories'].values()))
    for dp, widths in controls['controls'].items():
        for width, rows in widths.items():
            for call, r in rows.items():
                check(f'{dp}_b{width}_{call}_control_source_hash', sha(r['source']) == r['source_sha256'])
                for cell in r['pooled_call_sites']:
                    durations=[cell['ranks'][str(rank)]['kernel_durations_us'] for rank in range(int(dp[-1])*8)]
                    groups = [list(map(int, g.split('/'))) for g in cell['by_group_kernel_shortest_peer']]
                    actual = statistics.fmean(last_entry(durations, groups))
                    check(f'{dp}_b{width}_{cell["call"]}_common_callwise_kernel_estimator', abs(actual-cell['kernel_shortest_peer']['mean_us']) < 1e-10)
                    check(f'{dp}_b{width}_{cell["call"]}_single_control_profile_explicit', cell['profile_replays'] == 1)
    before = json.loads((HERE / 'scope_before.json').read_text())
    for path, digest in before['preserved_hashes'].items():
        observed = sha(path)
        check(f'preserved:{path}', observed == digest,
              {'expected_sha256': digest, 'observed_sha256': observed,
               'mtime_ns': Path(path).stat().st_mtime_ns})
    task = HERE.parents[1]
    previous = set(before['task_preexisting_paths'])
    current = {str(p.relative_to(ROOT)) for p in task.rglob('*') if p.is_file()}
    allowed_prefix = str(HERE.relative_to(ROOT)) + '/'
    allowed_report = str((task/'test_report_2026-11-07_transport_estimator.md').relative_to(ROOT))
    unexpected = sorted(p for p in current-previous if not p.startswith(allowed_prefix) and p != allowed_report)
    # The lead may add unrelated task briefs concurrently. Inventory additions
    # are observations; input-byte preservation and scoped executor outputs are
    # checked separately. Do not delete or adopt external assignment documents.
    concurrent_additions = [{'path': path, 'bytes': (ROOT/path).stat().st_size,
                            'mtime_ns': (ROOT/path).stat().st_mtime_ns,
                            'sha256': sha(ROOT/path), 'executor_wrote': False}
                           for path in unexpected]
    check('preexisting_task_files_retained', previous <= current, sorted(previous-current))
    for path in HERE.glob('*.py'):
        ast.parse(path.read_text())
        check(f'syntax:{path.name}', True)
    size = sum(p.stat().st_size for p in HERE.rglob('*') if p.is_file())
    check('evidence_below_50MB', size < 50_000_000, size)
    result = {'python': sys.version, 'comparison_sha256': sha(args.comparison), 'checks': checks, 'concurrent_task_additions': concurrent_additions,
              'passed': sum(c['status'] == 'PASS' for c in checks), 'failed': sum(c['status'] == 'FAIL' for c in checks),
              'scope': 'Arithmetic and evidence integrity only; scientific non-identifiability is not a calibration PASS.'}
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(f"{result['passed']} PASS; {result['failed']} FAIL")
    if result['failed']:
        for c in checks:
            if c['status'] == 'FAIL': print(c)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
