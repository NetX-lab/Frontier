"""Run one prepared analysis from the pinned clean worktree and record its exit."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

NEW = Path('/data/ycfeng/tmp/d31_11b_rebuild_20261101_01')
CLEAN = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-11b-rebuild')
EVIDENCE = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_11b_rebuild_20261101_01')


def main():
    manifest = json.loads((NEW / 'preflight01.json').read_text())
    generation = sys.argv[1]
    config = next(row for row in manifest['generations'] if row['generation'] == generation)
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CLEAN, text=True).strip() == manifest['clean_head']
    resource.setrlimit(resource.RLIMIT_AS, (31457280 * 1024, 31457280 * 1024))
    env = dict(os.environ, PYTHONPATH=str(CLEAN), TMPDIR='/data/ycfeng/tmp',
               PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    root = NEW / 'results' / generation
    collection_path = root / 'collection.json'
    collection = json.loads(collection_path.read_text())
    assert collection['status'] == 'REBUILD_PREPARED'
    collection.update(status='ANALYSIS_RUNNING', analysis_started_at_utc=datetime.now(timezone.utc).isoformat(),
                      analysis_supervisor_pid=os.getpid(), analysis_environment={key: env[key] for key in
                      ('PYTHONPATH', 'TMPDIR', 'PYTHONDONTWRITEBYTECODE', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')},
                      analysis_virtual_memory_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0])
    collection_path.write_text(json.dumps(collection, indent=2) + '\n')
    started = time.monotonic()
    with (root / 'analysis01.log').open('x') as log:
        process = subprocess.Popen(config['analysis_command'], cwd=CLEAN, env=env, stdout=log, stderr=subprocess.STDOUT)
        collection['analysis_pid'] = process.pid
        collection_path.write_text(json.dumps(collection, indent=2) + '\n')
        code = process.wait()
    collection.update(status='ANALYSIS_COMPLETE' if code == 0 else 'ANALYSIS_FAILED',
                      analysis_exit_code=code, analysis_wall_seconds=time.monotonic() - started,
                      analysis_finished_at_utc=datetime.now(timezone.utc).isoformat())
    collection_path.write_text(json.dumps(collection, indent=2) + '\n')
    (EVIDENCE / (generation + '_collection.json')).write_text(json.dumps(collection, indent=2) + '\n')
    print(json.dumps(dict(generation=generation, exit_code=code, wall_seconds=collection['analysis_wall_seconds'],
                          collection=str(collection_path), log=str(root / 'analysis01.log')), indent=2), flush=True)
    raise SystemExit(code)


if __name__ == '__main__':
    main()
