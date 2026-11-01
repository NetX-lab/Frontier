"""Qualify one immutable native H20064 package through local CPU consumers."""
from collections import defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
SOURCE = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-11a-package')
RAW = Path('/data/ycfeng/tmp/d31_prefill_device_activity_20261101_02')
TASK = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800')
EVIDENCE = TASK / 'evidence/d31_idle_source_device_activity_20261101_01/native_qualification02/h200_64'
PYTHON = '/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python'
COMMIT = '604385e0447c5d8bbe177ca941439f8b5b8b9a93'
GENERATION = 'item2b_h20064_prefill_device_activity_20261101_02'
csv.field_size_limit(sys.maxsize)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    assert Path(sys.executable).resolve() == Path(PYTHON).resolve()
    assert not (ROOT / 'preflight02.json').exists(), 'Do not duplicate this workflow'
    resource.setrlimit(resource.RLIMIT_AS, (31457280 * 1024, 31457280 * 1024))
    os.environ.update(PYTHONPATH=str(SOURCE), TMPDIR=str(ROOT / 'tmp'),
        PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1',
        WANDB_DISABLED='true', VIDUR_DISABLE_WANDB='1')
    for name in ('tmp', 'inputs', 'scripts', 'qualified'):
        (ROOT / name).mkdir(exist_ok=False)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=SOURCE, text=True).strip()
    dirty = subprocess.check_output(['git', 'status', '--porcelain=v1'], cwd=SOURCE, text=True).strip()
    assert head == COMMIT and not dirty
    records = []
    for name in ('native_receipt_verification02.json', 'retrieval_integrity02.json', 'cloud_sha25602.json'):
        source = RAW / name
        target = ROOT / 'inputs' / name
        shutil.copyfile(source, target)
        assert digest(source) == digest(target)
        records.append(dict(source=str(source), copy=str(target), sha256=digest(source)))
    native = json.loads((ROOT / 'inputs/native_receipt_verification02.json').read_text())
    assert native['status'] == 'PASS' and native['raw_traces_retained_in_cloud']
    native_records = [row for row in native['records'] if row['case'] == 'h200_64']
    assert len(native_records) == 216 and all(row['samples'] == 20 for row in native_records)
    integrity = json.loads((ROOT / 'inputs/retrieval_integrity02.json').read_text())
    assert integrity['status'] == 'PASS'
    files = []
    for split, expected in (('train', 72), ('heldout', 144)):
        relative = split + '/moe/compute/h200/stepfun-ai/Step-5-Preview/moe.csv'
        source = RAW / 'collected02/h200_64' / relative
        target = ROOT / 'artifacts' / relative
        target.parent.mkdir(parents=True)
        shutil.copyfile(source, target)
        proof = next(row for row in integrity['local_files'] if row['case'] == 'h200_64' and row['path'] == relative)
        assert digest(source) == digest(target) == proof['sha256']
        assert source.stat().st_size == target.stat().st_size == proof['bytes']
        with target.open(newline='') as stream:
            reader = csv.reader(stream)
            columns = next(reader)
            rows = sum(1 for row in reader)
        assert rows == expected
        files.append(dict(path=str(target), source=str(source), sha256=digest(target),
            bytes=target.stat().st_size, rows=rows, expected_rows=expected,
            method='CUDA_EVENT', schema=columns))
    stage = RAW / 'h200_64/stage/profile_artifacts'
    for split in ('train', 'heldout'):
        source = stage / ('moe_inputs_' + split + '.json')
        target = ROOT / 'inputs' / source.name
        shutil.copyfile(source, target)
        assert digest(source) == digest(target)
        records.append(dict(source=str(source), copy=str(target), sha256=digest(source)))
    options = Path('/data/ycfeng/tmp/step5_d31_profiles_20261026/options05/predictor_options_h200_64_host.json')
    shutil.copyfile(options, ROOT / 'inputs/predictor_options.json')
    records.append(dict(source=str(options), copy=str(ROOT / 'inputs/predictor_options.json'), sha256=digest(options)))
    consumer = TASK / 'evidence/d31_qualified_moe_inputs_20261031/verify_consumer01.py'
    exporter = Path('/data/ycfeng/tmp/d31_11b_rebuild_20261101_01/scripts/export_qualified_frames01.py')
    for source in (consumer, exporter):
        target = ROOT / 'scripts' / source.name
        shutil.copyfile(source, target)
        records.append(dict(source=str(source), copy=str(target), sha256=digest(target)))
    preflight = dict(status='PASS', task_id='D31.11a-native-qualification-h20064-02',
        source_commit=head, source_dirty=dirty, python=sys.version, python_executable=sys.executable,
        environment={name: os.environ[name] for name in ('PYTHONPATH', 'TMPDIR', 'PYTHONDONTWRITEBYTECODE',
            'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS', 'WANDB_DISABLED', 'VIDUR_DISABLE_WANDB')},
        virtual_memory_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],
        copies=records, files=files, native_physical_cells=len(native_records),
        native_paired_samples=sum(row['samples'] for row in native_records),
        cloud_and_platform_operations=0, raw_inputs_changed=0, created_at_utc=now())
    save(ROOT / 'preflight02.json', preflight)
    save(EVIDENCE / 'preflight02.json', preflight)
    state = dict(status='RUNNING', supervisor_pid=os.getpid(), started_at_utc=now(), commands=[])
    state_path = ROOT / 'execution02.json'

    def run(command, label, timeout):
        argv = ['timeout', str(timeout) + 's', *command]
        entry = dict(command=argv, cwd=str(SOURCE), started_at_utc=now(), log=str(ROOT / (label + '.log')))
        state['commands'].append(entry)
        state_path.write_text(json.dumps(state, indent=2) + '\n')
        started = time.monotonic()
        with Path(entry['log']).open('x') as log:
            result = subprocess.run(argv, cwd=SOURCE, stdout=log, stderr=subprocess.STDOUT)
        entry.update(exit_code=result.returncode, finished_at_utc=now(), wall_seconds=time.monotonic() - started)
        state_path.write_text(json.dumps(state, indent=2) + '\n')
        if result.returncode != 0:
            state.update(status='FAILED', failed_phase=label)
            state_path.write_text(json.dumps(state, indent=2) + '\n')
            raise RuntimeError(f'{label} exited {result.returncode}; inspect {entry["log"]}')
        print(label, 'PASS', round(entry['wall_seconds'], 3), flush=True)

    analysis = ROOT / 'analysis02'
    command = [PYTHON, '-u', '-B', str(SOURCE / 'tests/integration/step5_pd/moe_curve_analysis.py'),
        '--artifacts-root', str(ROOT / 'artifacts'), '--train-inputs', str(ROOT / 'inputs/moe_inputs_train.json'),
        '--heldout-inputs', str(ROOT / 'inputs/moe_inputs_heldout.json'), '--predictor-options',
        str(ROOT / 'inputs/predictor_options.json'), '--output-dir', str(analysis), '--device', 'h200',
        '--attention-tp', '8', '--dp-size', '4', '--role', 'PREFILL', '--expected-samples', '20',
        '--max-cv', '0.05', '--single-kernel-median-ms', '0.010', '--single-kernel-max-std-ms', '0.001',
        '--training-jobs', '1', '--methods', 'CUDA_EVENT']
    collection = dict(status='PREPARED', run_id=GENERATION, files=files, analysis_command=command,
        source_commit=COMMIT, analysis_cwd=str(SOURCE), native_receipts=records[:3], platform_access=False)
    save(ROOT / 'collection.json', collection)
    run(command[:4] + ['--help'], 'analysis_help02', 60)
    run(command, 'analysis02', 7200)
    collection.update(status='ANALYSIS_COMPLETE', analysis_exit_code=0, finished_at_utc=now())
    (ROOT / 'collection.json').write_text(json.dumps(collection, indent=2) + '\n')
    with (analysis / 'observations.csv').open(newline='') as stream:
        observations = list(csv.DictReader(stream))
    groups = defaultdict(list)
    spec = importlib.util.spec_from_file_location('frame_export', ROOT / 'scripts/export_qualified_frames01.py')
    exporter_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter_module)
    exporter_module.OUT = ROOT / 'qualified'
    for row in observations:
        if row['split'] == 'train':
            groups[exporter_module.cell(row, 'method')].append(row)
    frame_result = dict(case='h200_64', role='PREFILL', run_id=GENERATION,
        observations=str(analysis / 'observations.csv'), observation_sha256=digest(analysis / 'observations.csv'),
        physical_cells=len(groups), joint_qualified_cells=sum(all(row['admitted'] == 'True' for row in rows)
            for rows in groups.values()),
        excluded_frames=[dict(cell=key, rejected_operators=[row['operator'] for row in rows if row['admitted'] != 'True'],
            admitted_operators_removed=[row['operator'] for row in rows if row['admitted'] == 'True'])
            for key, rows in groups.items() if not all(row['admitted'] == 'True' for row in rows)])
    save(ROOT / 'frame_admission02.json', frame_result)
    receipt = exporter_module.export(frame_result)
    receipt_path = Path(receipt['target']).with_suffix('.receipt.json')
    summary = json.loads((analysis / 'summary.json').read_text())
    save(ROOT / 'export_identity02.json', dict(status='PASS', source_schema=files[0]['schema'],
        quality_policy=summary['quality_policy'], target=receipt['target'], target_sha256=receipt['target_sha256'],
        source=files[0], receipt=str(receipt_path), receipt_sha256=digest(receipt_path),
        declarations=[{key: part[key] for key in ('operator', 'native_binding', 'moe_layer_ids',
            'gathered_physical_rows', 'duration_target', 'source_duration_statistics', 'feature_columns',
            'measurement_identity')} for part in summary['partitions']]))
    run([PYTHON, '-u', '-B', str(ROOT / 'scripts/verify_consumer01.py'), receipt['target']], 'consumer02', 7200)
    run([PYTHON, '-u', '-B', str(SOURCE / 'tests/integration/step5_pd/moe_qualified_models.py'),
        '--help'], 'candidate_help02', 60)
    run([PYTHON, '-u', '-B', str(SOURCE / 'tests/integration/step5_pd/moe_qualified_models.py'),
        '--input-receipt', str(receipt_path), '--output-dir', str(ROOT / 'candidate02'),
        '--training-jobs', '1'], 'candidate02', 7200)
    state.update(status='COMPLETE', receipt=str(receipt_path), model_summary=str(ROOT / 'candidate02/summary.json'),
        finished_at_utc=now(), price_publication=False, runtime_started=False)
    state_path.write_text(json.dumps(state, indent=2) + '\n')
    save(EVIDENCE / 'execution02.json', state)
    print(json.dumps(state, indent=2), flush=True)


if __name__ == '__main__':
    main()
