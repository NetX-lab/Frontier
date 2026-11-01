"""Launch the existing supervisor with owned regular output files before detach."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess

NEW = Path('/data/ycfeng/tmp/d31_11b_rebuild_20261101_01')
CLEAN = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-11b-rebuild')
ROOT = Path(__file__).resolve().parent
PY = '/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python'


def main():
    failed = NEW / 'postprocess_execution01.json'
    assert failed.read_bytes() == (ROOT / 'FAILED01_postprocess_execution01.json').read_bytes()
    assert json.loads(failed.read_text())['status'] == 'FAILED'
    assert not (NEW / 'recovery01/postprocess_execution02.json').exists()
    for path in (NEW / 'results').glob('*/collection.json'):
        result = json.loads(path.read_text())
        assert result['status'] == 'ANALYSIS_COMPLETE' and result['analysis_exit_code'] == 0
    launcher_log = NEW / 'recovery01/launcher02.log'
    with launcher_log.open('xb') as launcher:
        os.dup2(launcher.fileno(), 1)
        os.dup2(launcher.fileno(), 2)
    log = NEW / 'recovery01/postprocess_execution02.log'
    source = ROOT.parent / 'run_postprocess01.py'
    command = [PY, '-u', '-B', str(source)]
    env = dict(os.environ, PYTHONPATH=str(CLEAN), TMPDIR='/data/ycfeng/tmp', PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with log.open('xb') as output:
        assert stat.S_ISREG(os.fstat(output.fileno()).st_mode)
        process = subprocess.Popen(command, cwd=CLEAN, env=env, stdin=subprocess.DEVNULL,
                                   stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
    record = dict(task_id='D31.11b-postprocess-recovery01', status='RUNNING', command=command,
                  cwd=str(CLEAN), environment={key: env[key] for key in ('PYTHONPATH', 'TMPDIR', 'PYTHONDONTWRITEBYTECODE', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')},
                  supervisor_pid=process.pid, launcher_pid=os.getpid(), output=str(log),
                  launcher_output=str(launcher_log), receipt=str(NEW / 'recovery01/postprocess_execution02.json'),
                  stdout_opened_before_spawn=True, stderr='STDOUT', stdin='DEVNULL', start_new_session=True,
                  source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  failed01_sha256=hashlib.sha256(failed.read_bytes()).hexdigest(),
                  started_at_utc=datetime.now(timezone.utc).isoformat())
    path = NEW / 'recovery01/launch02.json'
    with path.open('x') as stream:
        json.dump(record, stream, indent=2)
        stream.write('\n')
    code = process.wait()
    record.update(status='COMPLETE' if code == 0 else 'FAILED', exit_code=code,
                  finished_at_utc=datetime.now(timezone.utc).isoformat())
    path.write_text(json.dumps(record, indent=2) + '\n')
    (ROOT / 'launch02.json').write_text(json.dumps(record, indent=2) + '\n')
    assert failed.read_bytes() == (ROOT / 'FAILED01_postprocess_execution01.json').read_bytes()
    raise SystemExit(code)


if __name__ == '__main__':
    main()
