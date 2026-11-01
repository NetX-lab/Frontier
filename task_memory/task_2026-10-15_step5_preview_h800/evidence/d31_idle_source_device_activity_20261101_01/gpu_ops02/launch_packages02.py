from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, os, re, socket, subprocess, time

root = Path('/data/ycfeng/tmp/d31_prefill_device_activity_20261101_02')
ready = json.loads((root / 'ready_packages02.json').read_text())
preflight = json.loads((root / 'platform_preflight02.json').read_text())
assert preflight['status'] == 'PASS' and not preflight['duplicate_packages']
assert ready['total_gpus'] == 2 and ready['preemptible'] is False
stamp = lambda: datetime.now(timezone.utc).isoformat()
processes = []
for package in ready['packages']:
    stage, ops = Path(package['stage']), Path(package['ops'])
    ops.mkdir(exist_ok=True)
    assert not (ops / 'submission.json').exists(), package['run_id']
    assert hashlib.sha256((stage / 'manifest.json').read_bytes()).hexdigest() == package['manifest_sha256']
    logfile = root / (package['run_id'] + '_launcher.log')
    stream = logfile.open('x')
    logfile.chmod(0o600)
    record = {'run_id': package['run_id'], 'label': package['label'], 'stage': str(stage),
              'manifest_sha256': package['manifest_sha256'], 'command': package['command'], 'cwd': str(stage),
              'cloud_output': package['cloud_output'], 'host': socket.gethostname(), 'started_at_utc': stamp(),
              'gpus': 1, 'charged_group': 'step_main', 'preemptible': False, 'launcher_log': str(logfile),
              'state': 'LAUNCHING', 'job_name': None, 'native_timing_verified': False, 'admitted': False}
    process = subprocess.Popen(package['command'], cwd=str(stage), stdin=subprocess.DEVNULL,
                               stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    stream.close()
    record['launcher_pid'] = process.pid
    (ops / 'submission.json').write_text(json.dumps(record, indent=2) + '\n')
    processes.append((package, process, record))
    print('LAUNCHER_STARTED', package['run_id'], process.pid, flush=True)
while True:
    done = 0
    for package, process, record in processes:
        if not record['job_name']:
            text = Path(record['launcher_log']).read_text(errors='replace')
            match = re.search(r'Job Create:.*?\b(exp-\d{4}-\d{6}-\d{6}(?:-\d+)?)\b', text)
            if match:
                record['job_name'], record['state'] = match.group(1), 'SUBMITTED'
                record['job_name_observed_at_utc'] = stamp()
                print('JOB_CREATED', record['run_id'], record['job_name'], flush=True)
        code = process.poll()
        if code is not None:
            done += 1
            if 'launcher_exit_code' not in record:
                record['launcher_exit_code'], record['finished_at_utc'] = code, stamp()
                record['state'] = 'LAUNCHER_FINISHED' if code == 0 else 'LAUNCHER_FAILED'
                print('LAUNCHER_FINISHED', record['run_id'], code, flush=True)
        (Path(package['ops']) / 'submission.json').write_text(json.dumps(record, indent=2) + '\n')
    state = {'updated_at_utc': stamp(), 'supervisor_pid': os.getpid(), 'total_packages': len(processes),
             'finished_launchers': done, 'packages': [r for _, _, r in processes]}
    (root / 'submission_state02.json').write_text(json.dumps(state, indent=2) + '\n')
    if done == len(processes):
        break
    time.sleep(5)
print('ALL_LAUNCHERS_FINISHED', flush=True)
