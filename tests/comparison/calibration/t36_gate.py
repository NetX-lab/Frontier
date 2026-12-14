"""Publish the D40/T36 matrix from the native owner's postchecked D5 readings.

Usage: python -m tests.comparison.calibration.t36_gate NATIVE_DIR NEW.csv [--qualified OWNER_INDEX.json]
Only supply an index frozen after price-owner/D11 adjudication. Never discover predictions by filename.
"""
import argparse
from collections import Counter
import csv
from decimal import Decimal
from fractions import Fraction
import hashlib
import itertools
import json
from pathlib import Path
import re


METRICS = {'ttft_ms': 'ms', 'tpot_ms': 'ms', 'request_e2e_time_ms': 'ms', 'token_throughput_tps': 'tokens/s'}
CELLS = tuple(itertools.product((8, 16), (30, 60, 90), (1, 2, 3)))


def read(path):
    return json.loads(Path(path).read_bytes(), parse_float=Decimal)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(test, message):
    if not test:
        raise ValueError(message)


def errors(actual, predicted):
    if actual is None or predicted is None:
        return None, None, 'UNMEASURED'
    delta = predicted - actual
    relative = delta / abs(actual) if actual else None
    passes = actual != 0 and 10 * abs(Fraction(predicted) - Fraction(actual)) < abs(Fraction(actual))
    return abs(delta), relative, 'PASS' if passes else 'FAIL'


def native_readings(directory):
    result, rates = {}, {}
    for path in sorted(directory.glob('t36-qwen3-*h800-sizing*.capacity.json')):
        cap = read(path)
        if cap['status'] == 'MEASURED':
            scale = cap['scale']
            host = read(path.with_name(path.name.replace('.capacity.json', '.host.json')))
            require(scale in (8, 16) and scale not in rates and cap['sizing_plan_sha256'] == host['sha256']
                    and Path(host['plan']).parent.name.startswith(f't36-qwen3-{scale}h800-sizing') and cap['qps'] > 0,
                    f'Ambiguous or mismatched H800 capacity: {path}')
            rates[scale] = Decimal(cap['qps'])
    for path in sorted(directory.glob('t36-qwen3-*pct*.native.json')):
        receipt = read(path)
        plan = read(receipt['plan'])
        scale = plan['resources']['gpus']
        tag = plan['run_tag']
        match = re.fullmatch(rf't36-qwen3-{scale}h800-(30|60|90)pct-g\d+', tag)
        layout = f'qwen3-4x-tp{scale//4}-ep{scale//4}'
        require(match and path.name == tag + '.native.json' and scale in rates and plan['layout'] == layout
                and (plan['device'], plan['model'], plan['run_kind'], receipt['kind']) ==
                ('h800', 'qwen3-a3b-30b-moe', 'clean-repeats', 'clean-repeats'), f'Wrong formal case: {path}')
        load = int(match[1])
        case, = receipt['cases']
        require(case['qps'] == rates[scale]*load/100 and set(case['repeats']) == {'repeat01','repeat02','repeat03'},
                f'Wrong frozen load or repeat population: {path}')
        run = read(Path(case['run']) / 'run_manifest.json')
        trace_sha = run['inputs_sha256'][run['trace_dir'] + '/SHA256SUMS']
        require(trace_sha == sha(Path(case['trace']) / 'SHA256SUMS'), f'Changed frozen trace: {path}')
        identity = dict(layout=layout, qps=case['qps'], native_job=case['job'], native_run=case['run'],
                        native_commit=run['harness_commit'], native_image=run['resources']['image'],
                        native_receipt_sha256=sha(path), trace_bundle_sha256=trace_sha)
        for label, rep in case['repeats'].items():
            key = scale, load, int(label[-2:])
            require(key not in result, f'Duplicate native generation: {key}')
            result[key] = identity | dict(native_receipt=str(path), metrics=rep['metrics'])
    return rates, result


def check_d11():
    from frontier.provenance.contract import get_operation_contract

    contract = get_operation_contract('v0.28.0', 'cuda', 'attention', 'native')
    require(contract.admissible_for_timing, f'D11: {contract.blocked_reason}')


def qualified_readings(index, native, rates):
    result = {}
    entries = read(index) if index else []
    if entries:
        check_d11()
    for entry in entries:
        # This operator-selected index is the trust boundary. It pins a separate
        # adjudication and the exact D5 metric export that it qualified.
        receipt, decision = (Path(index).parent / entry[k] for k in ('metrics', 'decision'))
        require(receipt.resolve() != decision.resolve() and sha(receipt) == entry['metrics_sha256']
                and sha(decision) == entry['decision_sha256'], f'Changed qualified input: {receipt}')
        with receipt.open(newline='') as stream:
            for row in csv.DictReader(stream):
                key = int(row['gpus']), int(row['load_pct']), int(row['repeat'])
                ref = native.get(key)
                scale, load, _ = key
                require(key in CELLS and key not in result and scale in rates and Decimal(row['qps']) == rates[scale]*load/100
                    and row['layout'] == f'qwen3-4x-tp{scale//4}-ep{scale//4}' and row['native_run']
                    and re.fullmatch('[0-9a-f]{64}', row['trace_bundle_sha256'])
                    and (ref is None or all(row[k] == ref[k] for k in ('native_run', 'native_job', 'trace_bundle_sha256')))
                    and row['frontier_run'] and re.fullmatch('[0-9a-f]{40}', row['frontier_commit']),
                    f'Unmatched or duplicate qualified reading: {key}')
                result[key] = dict(metrics=row, native_run=row['native_run'], trace_bundle_sha256=row['trace_bundle_sha256'],
                                   frontier_run=row['frontier_run'], frontier_commit=row['frontier_commit'],
                                   qualified_metrics=str(receipt), decision=str(decision),
                                   qualified_metrics_sha256=entry['metrics_sha256'], decision_sha256=entry['decision_sha256'])
    return result


def matrix(directory, index=None):
    rates, native = native_readings(directory)
    predictions = qualified_readings(index, native, rates)
    for key in CELLS:
        scale, load, repeat = key
        n, p = native.get(key, {}), predictions.get(key, {})
        for metric, unit in METRICS.items():
            a, b = (Decimal(side['metrics'][metric]) if side else None for side in (n, p))
            require(all(v is None or (v.is_finite() and v >= 0) for v in (a, b)), f'Invalid {metric}: {key}')
            delta, signed, verdict = errors(a, b)
            yield dict(gpus=scale, layout=f'qwen3-4x-tp{scale//4}-ep{scale//4}', load_pct=load, repeat=repeat,
                       qps=rates[scale]*load/100 if scale in rates else None, metric=metric, unit=unit,
                       actual=a, predicted=b, absolute_error=delta, signed_relative_error=signed, verdict=verdict,
                       **{k: n.get(k, p.get(k)) for k in ('native_receipt', 'native_receipt_sha256', 'native_job', 'native_run',
                                                'native_commit', 'native_image', 'trace_bundle_sha256')},
                       **{k: p.get(k) for k in ('qualified_metrics', 'qualified_metrics_sha256', 'decision',
                                                'decision_sha256', 'frontier_run', 'frontier_commit')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('native_dir', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--qualified', type=Path)
    args = parser.parse_args()
    require(args.native_dir.is_dir(), f'Missing native evidence directory: {args.native_dir}')
    rows = list(matrix(args.native_dir, args.qualified))
    with args.output.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    counts = Counter(r['verdict'] for r in rows)
    print(f"native={sum(r['actual'] is not None for r in rows)} paired={len(rows)-counts['UNMEASURED']}", dict(counts))
    return 2 if counts['UNMEASURED'] else int(bool(counts['FAIL']))


if __name__ == '__main__':
    raise SystemExit(main())
