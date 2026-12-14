"""Exercise the public roofline examples with the measured predictor paths forbidden."""

import csv
import json
import math
import os
from pathlib import Path
import runpy
import shlex
import shutil
import subprocess
import sys
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[2]
MATRIX = Path('examples/architecture/run_roofline_matrix.sh')


def _probed_simulator():
    assert sys.argv[1:3] == ['-m', 'frontier.main']
    del sys.argv[1:3]
    roots = (os.path.abspath('data/profiling'), os.environ['ROOFLINE_EMPTY_CACHE'])

    def forbidden(reason):
        # A simulator error handler cannot turn a forbidden attempt into a passing run.
        with open(os.environ['ROOFLINE_PROBE_FAILURES'], 'a') as log:
            print(reason, file=log)
        raise AssertionError(reason)

    def audit(event, args):
        if event not in ('open', 'os.listdir', 'os.scandir', 'os.mkdir', 'os.rename', 'os.remove', 'os.rmdir'):
            return
        for path in args[:2 if event == 'os.rename' else 1]:
            if isinstance(path, (str, bytes)):
                path = os.path.abspath(os.fsdecode(path))
                if any(path == root or path.startswith(root + os.sep) for root in roots):
                    forbidden(f'{event}: {path}')

    sys.addaudithook(audit)
    from frontier.execution_time_predictor.shared_prediction_model_manager import ExecutionTimePredictionModelManager
    from frontier.execution_time_predictor.sklearn_execution_time_predictor import SklearnExecutionTimePredictor

    for cls in (ExecutionTimePredictionModelManager, SklearnExecutionTimePredictor):
        for name in dir(cls):
            if name.startswith('_train') or (cls is ExecutionTimePredictionModelManager and name == '__init__'):
                label = f'{cls.__name__}.{name}'
                patch.object(cls, name, lambda *args, label=label, **kwargs: forbidden(label)).start()
    from frontier.execution_time_predictor.prediction_family_trainers import PredictionFamilyTrainers

    for name in vars(PredictionFamilyTrainers):
        if name.startswith('_train'):
            patch.object(PredictionFamilyTrainers, name, lambda *args, name=name, **kwargs: forbidden(name)).start()
    print('Roofline probes installed.', flush=True)
    runpy.run_module('frontier.main', run_name='__main__', alter_sys=True)


def _run_examples(root, tmp_path, case_filter='', **settings):
    cache = tmp_path / 'empty-predictor-cache'
    cache.mkdir()
    failures = tmp_path / 'probe-failures'
    python = tmp_path / 'probed-python'
    python.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(__file__)} "$@"\n')
    python.chmod(0o700)
    metrics = tmp_path / 'metrics'
    log = tmp_path / 'simulator.log'
    with log.open('w') as output:
        result = subprocess.run(
            ['bash', str(MATRIX), '--', '--metrics_config_cache_dir', str(cache)], cwd=root,
            env={**os.environ, 'PYTHON_BIN': str(python), 'PYTHONPATH': str(root),
                 'METRICS_OUTPUT_DIR': str(metrics), 'RUN_ID_PREFIX': 'roofline', 'NUM_REQUESTS': '1',
                 'PREFILL_TOKENS': '8', 'DECODE_TOKENS': '2', 'CASE_FILTER': case_filter,
                 'ROOFLINE_EMPTY_CACHE': str(cache), 'ROOFLINE_PROBE_FAILURES': str(failures), **settings},
            stdout=output, stderr=subprocess.STDOUT, check=False, timeout=600,
        )
    assert not failures.exists(), failures.read_text()
    assert result.returncode == 0, log.read_text()[-6000:]
    assert not list(cache.iterdir())
    cases = set()
    for system_metrics in metrics.rglob('system_metrics.json'):
        metadata = json.loads(system_metrics.read_text())['simulation_metadata']
        assert metadata['execution_time_predictor_type'] == 'roofline'
        assert metadata['completed_requests'] == metadata['total_requests'] == 1
        roles = {'co-location': {'MONOLITHIC'}, 'pd-disaggregation': {'PREFILL', 'DECODE'},
                 'pd-af-disaggregation': {'PREFILL', 'DECODE_ATTN', 'DECODE_FFN'}}
        devices = metadata['roofline']['devices']
        assert devices.keys() == roles[metadata['system_architecture']]
        for device in devices.values():
            assert device['device'] and device['memory_bandwidth_bytes_per_second'] > 0
            rates = device['peak_arithmetic_operations_per_second']
            assert rates and all(rate > 0 for rate in rates.values())
        [requests] = system_metrics.parent.rglob('request_metrics.csv')
        with requests.open() as stream:
            [request] = csv.DictReader(stream)
        for field in ('ttft', 'tpot', 'request_e2e_time'):
            value = float(request[field])
            assert math.isfinite(value) and value > 0, (system_metrics, field, value)
        cases.add(system_metrics.parent.name)
    assert log.read_text().count('Roofline probes installed.') == len(cases)
    return cases


def test_roofline_matrix_without_measured_inputs(tmp_path):
    assert _run_examples(ROOT, tmp_path) == {
        f'roofline_{arch}_{mode}_{model}_model_basic{suffix}_sh'
        for arch in ('co_location', 'pdd', 'pd_af_disagg')
        for mode, suffix in (('offline', ''), ('online', '_online')) for model in ('dense', 'moe')
    }


def test_existing_kernel_gap_is_not_opened_for_pipeline_parallel_roofline(tmp_path):
    assert (ROOT / 'data/profiling/vllm/v0.10.2/other_overhead/h200/llama2_7b_dense_example/kernel_gap.csv').is_file()
    assert len(_run_examples(ROOT, tmp_path, 'co-location/offline/dense',
                             DEVICE='h200', MODEL_NAME='llama2_7b_dense_example', PP='2')) == 1


def test_roofline_completes_with_unreadable_profiling_tree(tmp_path):
    root = tmp_path / 'repo'
    for directory in ('examples', 'frontier', 'data/config'):
        shutil.copytree(ROOT / directory, root / directory)
    profiling = root / 'data/profiling'
    profiling.mkdir(mode=0)
    try:
        if os.access(profiling, os.R_OK):
            pytest.skip('This account can read directories with mode 000')
        assert len(_run_examples(root, tmp_path, 'co-location/offline/dense')) == 1
    finally:
        profiling.chmod(0o700)


if __name__ == '__main__':
    _probed_simulator()
