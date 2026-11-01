"""Continue the rebuild on process-exit events, without status polling or reruns."""
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import resource
import select
import subprocess
import time

NEW = Path('/data/ycfeng/tmp/d31_11b_rebuild_20261101_01')
CLEAN = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-11b-rebuild')
EVIDENCE = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_11b_rebuild_20261101_01')
PY = '/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python'
STATE = NEW / 'recovery01/postprocess_execution02.json'
state = dict(status='RUNNING', task_id='D31.11b-postprocess-recovery01', recovery_of=str(NEW / 'postprocess_execution01.json'), started_at_utc=datetime.now(timezone.utc).isoformat(), supervisor_pid=os.getpid(), commands=[])


def save():
    STATE.write_text(json.dumps(state, indent=2) + '\n')


def run(command, log):
    started = time.monotonic()
    entry = dict(command=command, log=str(log), started_at_utc=datetime.now(timezone.utc).isoformat())
    state['commands'].append(entry)
    save()
    with log.open('x') as stream:
        process = subprocess.Popen(command, cwd=CLEAN, stdout=stream, stderr=subprocess.STDOUT)
        entry['pid'] = process.pid
        save()
        code = process.wait()
    entry.update(exit_code=code, wall_seconds=time.monotonic() - started)
    save()
    assert code == 0, entry
    print('COMPLETE', log.name, entry['wall_seconds'], flush=True)


def wait_for_exit(pids):
    descriptors = []
    for pid in pids:
        try:
            descriptors.append(os.pidfd_open(pid))
        except ProcessLookupError:
            pass
    while descriptors:
        completed, _, _ = select.select(descriptors, [], [])
        for descriptor in completed:
            descriptors.remove(descriptor)
            os.close(descriptor)


def main():
    resource.setrlimit(resource.RLIMIT_AS, (31457280 * 1024, 31457280 * 1024))
    os.environ.update(PYTHONPATH=str(CLEAN), TMPDIR='/data/ycfeng/tmp', PYTHONDONTWRITEBYTECODE='1',
                      OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    save()
    generations = json.loads((NEW / 'preflight01.json').read_text())['generations']
    pids = []
    for generation in generations:
        collection = json.loads((NEW / 'results' / generation['generation'] / 'collection.json').read_text())
        if collection['status'] == 'ANALYSIS_RUNNING':
            pids.append(collection['analysis_supervisor_pid'])
    state['waiting_analysis_supervisor_pids'] = pids
    save()
    wait_for_exit(pids)
    for generation in generations:
        collection = json.loads((NEW / 'results' / generation['generation'] / 'collection.json').read_text())
        assert collection['status'] == 'ANALYSIS_COMPLETE' and collection['analysis_exit_code'] == 0, collection
    print('ALL_FIVE_ANALYSES_COMPLETE', flush=True)
    run(['timeout', '1800s', PY, '-B', str(NEW / 'scripts/verify_analyses01.py')], NEW / 'verify_analyses01.log')
    run(['timeout', '300s', PY, '-B', str(NEW / 'scripts/check_frame_admission01.py')], NEW / 'frame_admission01.log')
    plan = json.loads((NEW / 'scripts/frame_admission02.json').read_text())
    (EVIDENCE / 'frame_admission02.json').write_text(json.dumps(plan, indent=2) + '\n')
    spec = importlib.util.spec_from_file_location('frame_export', NEW / 'scripts/export_qualified_frames01.py')
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    for item in plan['results']:
        if item['case'] == 'h200_64' and item['role'] == 'DECODE':
            continue
        path = NEW / 'qualified_inputs01' / item['case'] / item['role'].lower() / 'moe_kernel_only.csv.receipt.json'
        if not path.exists():
            receipt = exporter.export(item)
            run(['timeout', '7200s', PY, '-u', '-B', str(CLEAN / 'task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_qualified_moe_inputs_20261031/verify_consumer01.py'), receipt['target']],
                NEW / (item['case'] + '_' + item['role'].lower() + '_consumer01.log'))
    assembly = NEW / 'qualified_inputs01/h20064_decode_preparation01'
    assembly.mkdir()
    run(['timeout', '1800s', PY, '-B', str(NEW / 'scripts/prepare_assembly.py')], NEW / 'prepare_assembly01.log')
    run(['timeout', '7200s', PY, '-B', str(NEW / 'scripts/export_assembly.py')], NEW / 'export_assembly01.log')
    target = NEW / 'qualified_inputs01/h200_64/decode/moe_kernel_only.csv.gz'
    run(['timeout', '7200s', PY, '-u', '-B', str(CLEAN / 'task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_qualified_moe_inputs_20261031/verify_consumer01.py'), str(target)], NEW / 'h200_64_decode_consumer01.log')
    run(['timeout', '300s', PY, '-B', str(NEW / 'scripts/verify_partition_identity.py')], NEW / 'partition_identity01.log')
    run(['timeout', '300s', PY, '-B', str(NEW / 'scripts/verify_exports01.py')], NEW / 'verify_exports01.log')
    active_case_pids = []
    for path in (NEW / 'case_runs01').glob('*/*/execution01.json'):
        record = json.loads(path.read_text())
        if record['status'] == 'RUNNING':
            active_case_pids.append(record['supervisor_pid'])
    wait_for_exit(active_case_pids)
    fits = []
    for baseline in json.loads((NEW / 'baseline01.json').read_text()):
        case, role = baseline['case'], baseline['role'].lower()
        output = NEW / 'models01' / case / role / 'KERNEL_ONLY'
        if (output / 'summary.json').exists():
            assert json.loads((output / 'summary.json').read_text())['status'] == 'COMPLETE'
            continue
        assert not output.exists(), 'Do not retry a partial fit without inspecting its failure'
        receipt = NEW / 'qualified_inputs01' / case / role / 'moe_kernel_only.csv.receipt.json'
        command = ['timeout', '7200s', PY, '-u', '-B', str(CLEAN / 'tests/integration/step5_pd/moe_qualified_models.py'),
                   '--input-receipt', str(receipt), '--output-dir', str(output), '--training-jobs', '4',
                   '--seed-cache', baseline['seed_cache']]
        log = NEW / (case + '_' + role + '_fit01.log')
        stream = log.open('x')
        process = subprocess.Popen(command, cwd=CLEAN, stdout=stream, stderr=subprocess.STDOUT)
        entry = dict(command=command, log=str(log), pid=process.pid, started_at_utc=datetime.now(timezone.utc).isoformat())
        state['commands'].append(entry)
        fits.append((process, stream, entry))
        save()
    for process, stream, entry in fits:
        code = process.wait()
        stream.close()
        entry.update(exit_code=code, finished_at_utc=datetime.now(timezone.utc).isoformat())
        save()
        assert code == 0, entry
        print('FIT_COMPLETE', entry['log'], flush=True)
    run(['timeout', '1800s', PY, '-B', str(NEW / 'scripts/verify_fits01.py')], NEW / 'verify_fits01.log')
    state.update(status='COMPLETE', finished_at_utc=datetime.now(timezone.utc).isoformat())
    save()
    (EVIDENCE / 'recovery01/postprocess_execution02.json').write_text(json.dumps(state, indent=2) + '\n')
    print('D31_11B_REBUILD_COMPLETE', NEW, flush=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        state.update(status='FAILED', error=repr(error), finished_at_utc=datetime.now(timezone.utc).isoformat())
        save()
        raise
