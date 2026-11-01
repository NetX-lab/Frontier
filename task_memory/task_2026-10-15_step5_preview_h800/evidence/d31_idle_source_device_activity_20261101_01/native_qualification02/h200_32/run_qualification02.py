"""Qualify one measured native package locally without publishing prices."""
from collections import Counter, defaultdict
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
CLEAN = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-11a-package')
TASK = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800')
EVIDENCE = TASK / 'evidence/d31_idle_source_device_activity_20261101_01/native_qualification02/h200_32'
PACKAGE = Path('/data/ycfeng/tmp/d31_prefill_device_activity_20261101_02')
ARTIFACTS = PACKAGE / 'collected02/h200_32'
STAGE = PACKAGE / 'h200_32/stage/profile_artifacts'
TEMPLATES = Path('/data/ycfeng/tmp/d31_11b_rebuild_20261101_01/scripts')
PY = '/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python'
HEAD = '604385e0447c5d8bbe177ca941439f8b5b8b9a93'
RUN_ID = 'item2b_h20032_prefill_device_activity_20261101_02'
POLICY = dict(max_cv=.05, single_kernel_median_ms=.010, single_kernel_max_std_ms=.001)
STATE = dict(task_id='D31.11a-native-qualification-h20032-02', status='RUNNING',
             started_at_utc=datetime.now(timezone.utc).isoformat(), commands=[])
csv.field_size_limit(sys.maxsize)


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def save():
    write(ROOT / 'execution02.json', STATE)


def run(command, label):
    entry = dict(command=command, cwd=str(CLEAN), log=str(ROOT / (label + '.log')),
                 started_at_utc=datetime.now(timezone.utc).isoformat())
    STATE['commands'].append(entry)
    save()
    started = time.monotonic()
    with Path(entry['log']).open('x') as stream:
        process = subprocess.Popen(command, cwd=CLEAN, stdout=stream, stderr=subprocess.STDOUT)
        entry['pid'] = process.pid
        save()
        code = process.wait()
    entry.update(exit_code=code, wall_seconds=time.monotonic()-started,
                 finished_at_utc=datetime.now(timezone.utc).isoformat())
    save()
    if code:
        raise RuntimeError(f'{label} exited {code}; inspect {entry["log"]}')
    print('COMPLETE', label, entry['wall_seconds'], flush=True)


def cell(row):
    return (row['moe_input_id'], row['moe_layer_ids'], row['moe_frame_scope'],
            int(float(row['moe_source_lane_id'])),
            int(float(row['moe_ep_rank'])) if row['moe_ep_rank'] else None)


def audit_observations():
    analysis = ROOT / 'analysis02'
    summary = read(analysis / 'summary.json')
    assert summary['quality_policy'] == POLICY
    assert summary['measurement_methods'] == ['CUDA_EVENT']
    raw = {}
    for split in ('train', 'heldout'):
        path = ARTIFACTS / split / 'moe/compute/h200/stepfun-ai/Step-5-Preview/moe.csv'
        with path.open(newline='') as stream:
            raw.update({(split, *cell(row)): row for row in csv.DictReader(stream)})
    with (analysis / 'observations.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    counts = defaultdict(Counter)
    branch, rejected, idle, mismatched_verdict = [], [], [], []
    for row in rows:
        source = raw[(row['split'], *cell(row))]
        operator = row['operator']
        live = int(float(source['live_routing_token_count']))
        selected_device = source['moe_frame_scope'] == 'source_local' and live == 0
        expected_statistic = 'device_activity_median' if selected_device else 'median'
        assert row['duration_statistic'] == expected_statistic
        prefix = 'time_stats.' + operator + '.'
        names = dict(actual_min_ms='min', actual_max_ms='max', actual_mean_ms='mean',
                     actual_ms='median', actual_std_ms='std', samples='count')
        for field, suffix in names.items():
            selected = prefix + ('device_activity_' if selected_device else '') + suffix
            assert float(row[field]) == float(source[selected]), (cell(row), field)
            assert float(row['raw_' + field]) == float(source[prefix + suffix])
        assert float(row['actual_kernel_count']) == float(source[prefix + 'kernel_count'])
        assert float(row['samples']) == 20
        selected_cv = float(row['actual_std_ms']) / float(row['actual_mean_ms'])
        raw_cv = float(row['raw_actual_std_ms']) / float(row['raw_actual_mean_ms'])
        for cv, lead in ((selected_cv, ''), (raw_cv, 'raw_')):
            median = float(row[lead + 'actual_ms'])
            std = float(row[lead + 'actual_std_ms'])
            count = float(row['actual_kernel_count'])
            expected = cv <= .05 or count == 1 and median < .010 and std <= .001
            assert (row[lead + 'admitted'] == 'True') == expected
            expected_branch = 'cv' if cv <= .05 else 'single_kernel_std' if expected else ''
            assert row[lead + 'admission'] == expected_branch
        key = (row['split'], operator)
        counts[key]['rows'] += 1
        counts[key]['admitted' if row['admitted'] == 'True' else 'rejected'] += 1
        counts[key]['raw_admitted' if row['raw_admitted'] == 'True' else 'raw_rejected'] += 1
        counts[key][row['admission'] or 'no_branch'] += 1
        counts[key][expected_statistic] += 1
        if row['admission'] == 'single_kernel_std':
            branch.append(row)
        if row['admitted'] == 'False':
            rejected.append(row)
        if selected_device:
            idle.append(row)
        if row['admitted'] != row['raw_admitted']:
            mismatched_verdict.append(row)
    frames = defaultdict(list)
    for row in rows:
        frames[(row['split'], *cell(row))].append(row)
    exclusions = [dict(split=key[0], cell=list(key[1:]),
                       rejecting_operators=[row['operator'] for row in values if row['admitted'] == 'False'],
                       qualified_operators_removed=[row['operator'] for row in values if row['admitted'] == 'True'])
                  for key, values in frames.items() if any(row['admitted'] == 'False' for row in values)]
    result = dict(status='PASS', quality_policy=POLICY, exact_raw_and_selected_fields_verified=len(rows),
                  physical_cells={split:sum(key[0] == split for key in frames) for split in ('train','heldout')},
                  per_operator=[dict(split=k[0], operator=k[1], **v) for k,v in sorted(counts.items())],
                  single_kernel_std_rows=branch, rejected_rows=rejected, idle_source_rows=idle,
                  selected_raw_verdict_changes=mismatched_verdict, physical_frame_exclusions=exclusions,
                  observed_partitions=len(summary['partitions']),
                  fitted_partitions=sum(p['fitted'] for p in summary['partitions']),
                  unfit_partitions=[p for p in summary['partitions'] if not p['fitted']],
                  heldout_rows_promoted=0, price_publication=False)
    write(ROOT / 'observation_audit02.json', result)
    print('OBSERVATION_AUDIT_PASS', len(rows), 'idle', len(idle), 'R2', len(branch),
          'excluded_frames',len(exclusions), flush=True)


def main():
    assert not (ROOT / 'execution02.json').exists(), 'Do not rerun this qualification'
    EVIDENCE.mkdir(parents=True, exist_ok=False)
    (ROOT / 'scripts').mkdir()
    (ROOT / 'inputs').mkdir()
    (ROOT / 'tmp').mkdir()
    resource.setrlimit(resource.RLIMIT_AS, (31457280 * 1024, 31457280 * 1024))
    os.environ.update(PYTHONPATH=str(CLEAN), TMPDIR=str(ROOT / 'tmp'), PYTHONDONTWRITEBYTECODE='1',
                      OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      NUMEXPR_NUM_THREADS='1', BLIS_NUM_THREADS='1')
    assert subprocess.check_output(['git','rev-parse','HEAD'], cwd=CLEAN, text=True).strip() == HEAD
    dirty = subprocess.check_output(['git','status','--porcelain'], cwd=CLEAN, text=True)
    assert not dirty
    STATE.update(frontier_commit=HEAD, dirty_paths=[], python=sys.version,
                 environment={k:os.environ[k] for k in ('PYTHONPATH','TMPDIR','PYTHONDONTWRITEBYTECODE',
                    'OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS')},
                 virtual_memory_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0])
    save()
    import numpy, pandas, scipy, sklearn
    STATE['versions'] = dict(python=sys.version, numpy=numpy.__version__, pandas=pandas.__version__,
                              scipy=scipy.__version__, sklearn=sklearn.__version__)
    plan = read(PACKAGE / 'h200_32/profile_plan.json')
    assert plan['source']['commit'] == HEAD and plan['generation'] == RUN_ID
    files = []
    integrity = read(PACKAGE / 'retrieval_integrity02.json')
    for item in integrity['local_files']:
        if item['case'] == 'h200_32' and item['path'].endswith('/moe.csv'):
            path = ARTIFACTS / item['path']
            assert digest(path) == item['sha256'] and path.stat().st_size == item['bytes']
            files.append(dict(path=str(path), sha256=item['sha256'], bytes=item['bytes'], method='CUDA_EVENT'))
    assert len(files) == 2
    for split in ('train','heldout'):
        shutil.copyfile(STAGE / f'moe_inputs_{split}.json', ROOT / f'inputs/moe_inputs_{split}.json')
    prior = read(Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01/results') /
                 'item2b_h20032_prefill_cuda_event_20261030_01/collection.json')
    original_command = prior['analysis_command']
    options = Path(original_command[original_command.index('--predictor-options')+1])
    shutil.copyfile(options, ROOT / 'inputs/predictor_options.json')
    STATE['predictor_options_origin'] = dict(path=str(options), sha256=digest(options))
    STATE['native_reference'] = plan['native_reference']
    STATE['raw_csvs'] = files
    STATE['upstream_native_verification'] = {name:dict(path=str(PACKAGE / name), sha256=digest(PACKAGE / name))
        for name in ('native_receipt_verification02.json','retrieval_integrity02.json','cloud_sha25602.json')}
    save()
    analysis_tool = CLEAN / 'tests/integration/step5_pd/moe_curve_analysis.py'
    fit_tool = CLEAN / 'tests/integration/step5_pd/moe_qualified_models.py'
    run([PY,'-B',str(analysis_tool),'--help'],'analysis_help02')
    run([PY,'-B',str(fit_tool),'--help'],'fit_help02')
    command = ['timeout','7200s',PY,'-u','-B',str(analysis_tool),
        '--artifacts-root',str(ARTIFACTS),'--train-inputs',str(ROOT / 'inputs/moe_inputs_train.json'),
        '--heldout-inputs',str(ROOT / 'inputs/moe_inputs_heldout.json'),
        '--predictor-options',str(ROOT / 'inputs/predictor_options.json'),
        '--output-dir',str(ROOT / 'analysis02'),'--device','h200','--attention-tp','8','--dp-size','2',
        '--role','PREFILL','--expected-samples','20','--max-cv','0.05',
        '--single-kernel-median-ms','0.010','--single-kernel-max-std-ms','0.001',
        '--training-jobs','1','--methods','CUDA_EVENT']
    collection = dict(status='ANALYSIS_RUNNING', run_id=RUN_ID, analysis_command=command, files=files,
                      native_job='exp-1101-171833-007409', native_terminal_status='Succeeded',
                      native_status_source='Parent-provided terminal result; no platform access performed',
                      frontier_commit=HEAD, native_reference=plan['native_reference'])
    write(ROOT / 'collection.json', collection)
    run(command,'analysis02')
    collection.update(status='ANALYSIS_COMPLETE', analysis_exit_code=0,
                      analysis_summary=str(ROOT / 'analysis02/summary.json'))
    write(ROOT / 'collection.json', collection)
    audit_observations()
    model_sources = ROOT / 'model_sources02/h200_32'
    model_sources.mkdir(parents=True)
    write(model_sources / 'model_sources.json', dict(sources=[dict(run_id=RUN_ID,summary=collection['analysis_summary'])]))
    checker = (TEMPLATES / 'check_frame_admission01.py').read_text()
    checker = checker.replace("ROOT = Path('/data/ycfeng/tmp/d31_11b_rebuild_20261101_01/scripts')", f'ROOT = Path({str(ROOT / "scripts")!r})')
    checker = checker.replace("for case in ('h200_32', 'h200_64'):", "for case in ('h200_32',):")
    checker = checker.replace("Path('/data/ycfeng/tmp/d31_11b_rebuild_20261101_01/model_sources01')", f'Path({str(ROOT / "model_sources02")!r})')
    checker_path = ROOT / 'scripts/check_frame_admission02.py'
    checker_path.write_text(checker)
    run(['timeout','300s',PY,'-B',str(checker_path),RUN_ID],'frame_admission02')
    exporter = (TEMPLATES / 'export_qualified_frames01.py').read_text()
    exporter = exporter.replace("ROOT = Path('/data/ycfeng/tmp/d31_11b_rebuild_20261101_01/scripts')", f'ROOT = Path({str(ROOT / "scripts")!r})')
    exporter = exporter.replace("OUT = Path('/data/ycfeng/tmp/d31_11b_rebuild_20261101_01/qualified_inputs01')", f'OUT = Path({str(ROOT / "qualified_inputs02")!r})')
    exporter_path = ROOT / 'scripts/export_qualified_frames02.py'
    exporter_path.write_text(exporter)
    module_spec = importlib.util.spec_from_file_location('native_frame_export', exporter_path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    result, = read(ROOT / 'scripts/frame_admission02.json')['results']
    receipt = module.export(result)
    target = Path(receipt['target'])
    receipt_path = target.with_suffix('.receipt.json')
    summary = read(ROOT / 'analysis02/summary.json')
    receipt.update(frontier_commit=HEAD,
                   pricing_partitions=[{key:part[key] for key in ('operator','moe_layer_ids','gathered_physical_rows',
                        'native_binding','duration_target','source_duration_statistics','feature_columns','measurement_identity')}
                        for part in summary['partitions']],
                   configured_cluster_role='PREFILL', raw_duration_statistic='median')
    write(receipt_path,receipt)
    consumer_origin = TASK / 'evidence/d31_qualified_moe_inputs_20261031/verify_consumer01.py'
    consumer_path = ROOT / 'scripts/verify_consumer02.py'
    shutil.copyfile(consumer_origin, consumer_path)
    STATE['adapted_scripts'] = [dict(path=str(path),sha256=digest(path)) for path in
        (checker_path,exporter_path,consumer_path)]
    STATE['consumer_origin'] = dict(path=str(consumer_origin),sha256=digest(consumer_origin))
    save()
    run(['timeout','7200s',PY,'-u','-B',str(consumer_path),str(target)],'consumer02')
    run(['timeout','7200s',PY,'-u','-B',str(fit_tool),'--input-receipt',str(receipt_path),
         '--output-dir',str(ROOT / 'candidate02'),'--training-jobs','1'],'candidate_fit02')
    STATE.update(status='QUALIFICATION_COMPLETE_PENDING_AUDIT', target=str(target), receipt=str(receipt_path),
                 candidate_summary=str(ROOT / 'candidate02/summary.json'),
                 finished_at_utc=datetime.now(timezone.utc).isoformat())
    save()
    print(STATE['status'], flush=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        STATE.update(status='FAILED',error=repr(error),finished_at_utc=datetime.now(timezone.utc).isoformat())
        save()
        raise
