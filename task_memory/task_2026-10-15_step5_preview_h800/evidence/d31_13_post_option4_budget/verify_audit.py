"""Validate diagnostic acceptance artifacts and immutable consumed inputs (CPU only).

No simulator, native attribution, profile modification, or price admission.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parent.parent


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(data)
    return result.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--budget', type=Path, required=True)
    p.add_argument('--ownership', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    b = json.loads(args.budget.read_text())
    o = json.loads(args.ownership.read_text())
    inputs = json.loads((HERE / 'audit_inputs.json').read_text())
    checks = []

    def check(name, okay, evidence):
        checks.append({'check': name, 'status': 'PASS' if okay else 'FAIL', 'evidence': evidence})

    for path in sorted(HERE.glob('*.py')):
        ast.parse(path.read_text(), filename=str(path))
    check('diagnostic syntax', True, 'ast.parse for all new diagnostic Python files; no bytecode written')
    for name, row in inputs['sources'].items():
        actual = digest(Path(row['path']))
        check('unchanged input: ' + name, actual == row['sha256'], {'expected': row['sha256'], 'actual': actual})
    frozen = Path(b['source'])
    root = TASK.parent.parent
    for name, row in inputs['sources'].items():
        path = Path(row['path'])
        if path.is_relative_to(frozen):
            current = root / path.relative_to(frozen)
            check('source reference parity: ' + name, current.exists() and digest(current) == row['sha256'], str(current))
    check('budget completed', b['status'] == 'PASS', b['mode'])
    check('classification completed', o['status'] == 'PASS', o['classification_closure_error_ms'])
    check('ownership consumes selected budget', o['budget_sha256'] == digest(args.budget), str(args.budget))
    check('unique classification rows', len({r['id'] for r in o['rows']}) == len(o['rows']), len(o['rows']))
    check('exclusive and complete categories', all(r['category'] in ('a', 'b', 'c', 'unresolved') for r in o['rows']), o['category_subtotals_ms'])
    check('all rows have three ownership items', all(r['native_caller'] and r['profile_inclusion_exclusion'] and r['frontier_owner'] for r in o['rows']), 'Absent exact lower mappings explicitly unresolved')
    check('no price admitted', all(not r['price_approved_implemented_or_admitted'] for r in o['rows']), o['eligible_category_c_candidates'])
    check('bounded new evidence', sum(p.stat().st_size for p in HERE.rglob('*') if p.is_file()) < 50_000_000, sum(p.stat().st_size for p in HERE.rglob('*') if p.is_file()))
    tol = b['tolerance_ms']
    for c in b['columns']:
        tag = c['native_window']
        check(tag + ' fixed price references', all(abs(r['reference_error_ms']) <= tol for r in c['fixed_footprint_repricing'].values()) and abs(c['total_reference_error_ms']) <= tol, c['total_signed_change_ms'])
        check(tag + ' independent native closure', all(abs(v) <= tol for v in c['native_independent_closure_errors'].values()), c['native_independent_closure_errors'])
        check(tag + ' fixed unmatched closure', abs(c['fixed_unmatched_independent_closure_error_ms']) <= tol, c['fixed_unmatched_independent_closure_error_ms'])
        prefix = 'observed' if b['mode'] == 'observed_and_fixed' else 'fixed'
        for key in ('partition', 'dispatch_detail', 'expert_combine_detail'):
            row = c[prefix + '_' + key]
            check(tag + ' ' + prefix + '_' + key, row['status'] == 'PASS', row.get('closure_errors', row.get('closure_error_ms')))
        if b['mode'] == 'observed_and_fixed':
            check(tag + ' observed total repricing', c['observed_total_collective_check']['status'] == 'PASS', c['observed_total_collective_check'])
            check(tag + ' observed collective repricing', all(r['status'] == 'PASS' for r in c['observed_vs_repriced'].values()), c['observed_vs_repriced'])
            check(tag + ' four TP owner prices', all(r['status'] == 'PASS' for r in c['observed_tp_term_checks'].values()), c['observed_tp_term_checks'])
            check(tag + ' unmatched operator closure', abs(c['unmatched_independent_closure_error_ms']) <= tol, c['unmatched_independent_closure_error_ms'])
    if b['mode'] == 'observed_and_fixed':
        exit_file = Path('/data/ycfeng/tmp/d31_13_post_option4_budget/curve_ge10/exit')
        curve_root = exit_file.parent
        completion = {'exit': exit_file.read_text().strip(),
                      'exit_receipt_mtime_utc': datetime.fromtimestamp(exit_file.stat().st_mtime, timezone.utc).isoformat(),
                      'launched_at': (curve_root / 'launched_at').read_text().strip(),
                      'wall_s': next((line.split()[1] for line in (curve_root / 'run.log').read_text().splitlines() if line.startswith('wall_s ')), None),
                      'inputs': {name: {'path': str(HERE / name), 'sha256': digest(HERE / name)}
                                 for name in ('frontier_steps_ge10.json', 'nonmoe_reconciliation_ge10.json')},
                      'ledgers': {name: {'path': str(curve_root / 'metrics/stepfun_ai_step_5_preview/online_serving/curve_ge10' / name),
                                        'bytes': (curve_root / 'metrics/stepfun_ai_step_5_preview/online_serving/curve_ge10' / name).stat().st_size}
                                  for name in ('frontier_ep_wave_lane_ledger.jsonl', 'frontier_stage_batch_ledger.jsonl')}}
        check('lead curve exit', completion['exit'] == '0', completion)
        steps = json.loads((HERE / 'frontier_steps_ge10.json').read_text())
        check('selected FULL decode footprint', all(steps['sizes'][f'{size}:no_host_delay']['steps'] > 0 and
              steps['sizes'][f'{size}:no_host_delay']['median']['waves'] == 88 for size in (9, 13)),
              {key: {'steps': row['steps'], 'waves': row['median']['waves']} for key, row in steps['sizes'].items()})
        n = json.loads((HERE / 'nonmoe_reconciliation_ge10.json').read_text())
        for c, independent in zip(b['columns'], n['columns']):
            check(c['native_window'] + ' unchanged follow-up-2 reconciliation', abs(c['observed_partition']['frontier_body_ms'] - independent['frontier_device_ms']) <= tol and all(abs(c['observed_classes_ms'][k] - v['frontier']) <= tol for k, v in independent['classes'].items()), 'Independent existing script output agrees')
    result = {'diagnostic_only': True, 'checked_at': datetime.now(timezone.utc).isoformat(), 'mode': b['mode'], 'checks': checks, 'status': 'PASS' if all(c['status'] == 'PASS' for c in checks) else 'FAIL'}
    args.output.write_text(json.dumps(result, indent=1) + '\n')
    print(result['status'], len(checks), 'checks;', b['mode'])
    if result['status'] != 'PASS':
        print(json.dumps([c for c in checks if c['status'] != 'PASS'], indent=1))
        raise SystemExit(1)


if __name__ == '__main__':
    main()
