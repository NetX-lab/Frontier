"""Synthetic summaries only; the T36 reporter never recalculates D5 endpoints."""
import csv
from decimal import Decimal as D
import json

import pytest

from tests.comparison.calibration import t36_gate as gate


@pytest.mark.parametrize(('b', 'verdict'), [('0.8999999999999999', 'FAIL'), ('0.9', 'FAIL'),
    ('0.9000000000000001', 'PASS'), ('1.0999999999999999', 'PASS'), ('1.1', 'FAIL'), ('1.1000000000000001', 'FAIL')])
def test_strict_unrounded_boundary(b, verdict):
    delta = D(b) - 1
    assert gate.errors(D(1), D(b)) == (abs(delta), delta, verdict)


@pytest.mark.parametrize(('a', 'b', 'expected'), [(0, 0, (0, None, 'FAIL')), (0, 2, (2, None, 'FAIL')),
    (None, 2, (None, None, 'UNMEASURED')), (0, None, (None, None, 'UNMEASURED'))])
def test_undefined_inputs(a, b, expected):
    assert gate.errors(a, b) == expected


def write(path, obj):
    path.write_text(json.dumps(obj))
    return path


@pytest.fixture
def native(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, 'check_d11', lambda: None)  # Isolate reporting after external qualification.
    tag = 't36-qwen3-8h800-30pct-g1'
    size = 't36-qwen3-8h800-sizing-g1'
    write(tmp_path/(size+'.capacity.json'), dict(scale=8, status='MEASURED', qps=10, sizing_plan_sha256='sizing'))
    write(tmp_path/(size+'.host.json'), dict(plan=str(tmp_path/size/'plan.json'), sha256='sizing'))
    plan = write(tmp_path/'plan.json', dict(run_tag=tag, device='h800', model='qwen3-a3b-30b-moe',
                 run_kind='clean-repeats', resources={'gpus':8}, layout='qwen3-4x-tp2-ep2'))
    trace = tmp_path/'SHA256SUMS'
    trace.write_text('synthetic canonical trace checksums')
    run = tmp_path / 'native-run'
    run.mkdir()
    write(run / 'run_manifest.json', dict(trace_dir='trace', harness_commit='f'*40, resources={'image':'fixture'},
          inputs_sha256={'trace/SHA256SUMS':gate.sha(trace)}))
    repeats = {f'repeat{i:02}': {'metrics': dict(ttft_ms=10*i, tpot_ms=5, request_e2e_time_ms=50, token_throughput_tps=100)}
               for i in (1,2,3)}
    case = dict(qps=3, job='native-job', run=str(run), trace=str(tmp_path), repeats=repeats)
    write(tmp_path/(tag+'.native.json'), dict(kind='clean-repeats', plan=str(plan), cases=[case]))
    return tmp_path


def admitted(directory, **override):
    path = directory/'metrics.csv'
    with path.open('w', newline='') as stream:
        for i in (1,2):
            row = dict(gpus=8, layout='qwen3-4x-tp2-ep2', load_pct=30, repeat=i, qps=3, native_job='native-job',
                       native_run=str(directory / 'native-run'), trace_bundle_sha256=gate.sha(directory/'SHA256SUMS'),
                       frontier_run='/frontier/shared-frozen-replay', frontier_commit='a'*40,
                       ttft_ms=10, tpot_ms=5, request_e2e_time_ms=50, token_throughput_tps=110) | override
            if i == 1:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
    decision = directory/'price-owner.txt'
    decision.write_text('synthetic test adjudication')
    return write(directory/'index.json', [dict(metrics=path.name, metrics_sha256=gate.sha(path),
                 decision=decision.name, decision_sha256=gate.sha(decision))])


def test_repeats_share_prediction_without_pooling(native):
    index = admitted(native)
    rows = list(gate.matrix(native, index))
    assert len(rows) == len({(r['gpus'], r['load_pct'], r['repeat'], r['metric']) for r in rows}) == 72
    assert [r['actual'] for r in rows[:9:4]] == [10,20,30]
    assert [r['verdict'] for r in rows[:9:4]] == ['PASS','FAIL','UNMEASURED']
    assert rows[4]['signed_relative_error'] == D('-.5') and rows[4]['absolute_error'] == 10
    assert rows[3]['metric'] == 'token_throughput_tps' and rows[3]['unit'] == 'tokens/s' and rows[3]['verdict'] == 'FAIL'
    assert rows[8]['predicted'] is None and rows[8]['absolute_error'] is None
    assert rows[-1]['qps'] is rows[-1]['actual'] is None
    assert all(r['verdict'] == 'UNMEASURED' for r in gate.matrix(native))  # A nearby metric file is not admission.


@pytest.mark.parametrize('override', [dict(trace_bundle_sha256='other'), dict(native_run='/sizing'), dict(qps='4'),
    dict(layout='qwen3-4x-tp4-ep4'), dict(native_job='diagnostic-job'), dict(repeat=1), dict(repeat=4)])
def test_unmatched_or_duplicate_rows_are_not_admitted(native, override):
    with pytest.raises(ValueError, match='Unmatched or duplicate'):
        list(gate.matrix(native, admitted(native, **override)))


def test_frozen_input_changed(native):
    index = admitted(native)
    (native/'metrics.csv').write_text('new candidate')
    with pytest.raises(ValueError, match='Changed qualified input'):
        list(gate.matrix(native, index))


def test_relabelled_sizing_receipt_is_not_formal(native):
    path, = native.glob('*.native.json')
    write(path, gate.read(path) | dict(kind='sizing'))
    with pytest.raises(ValueError, match='Wrong formal case'):
        list(gate.matrix(native))


def test_owner_index_does_not_override_closed_d11(monkeypatch):
    from types import SimpleNamespace
    from frontier.provenance import contract
    monkeypatch.setattr(contract, 'get_operation_contract', lambda *args: SimpleNamespace(
        admissible_for_timing=False, blocked_reason='unqualified attention'))
    with pytest.raises(ValueError, match='D11: unqualified attention'):
        gate.check_d11()


def test_prediction_before_native_postcheck_stays_unmeasured(native):
    pending = native / 'before-postcheck'
    pending.mkdir()
    for path in native.glob('*sizing*.json'):
        (pending / path.name).write_bytes(path.read_bytes())
    rows = list(gate.matrix(pending, admitted(native)))
    row = next(r for r in rows if (r['gpus'], r['load_pct'], r['repeat'], r['metric']) == (8, 30, 1, 'tpot_ms'))
    assert (row['actual'], row['predicted'], row['verdict'], row['signed_relative_error']) == (None, 5, 'UNMEASURED', None)
