"""Compose passive stack registration with the existing opt-in native probes."""
import json
import os
import sys
import time
import traceback
from pathlib import Path
import runpy

if os.environ.get('STEP5_NATIVE_PD_DIAGNOSTICS'):
    try:
        from native_pd_stacks import install
        install()
    except BaseException:
        try:
            with (Path(os.environ['STEP5_NATIVE_PD_DIAGNOSTICS']) / 'bootstrap_errors.jsonl').open('a') as _output:
                _output.write(json.dumps({'pid': os.getpid(), 'wall_time_ns': time.time_ns(),
                                          'error': traceback.format_exc()}) + '\n')
        except BaseException:
            pass

# Only one sitecustomize loads. Execute the existing bootstraps, including their
# error handling, after registration; their installation rules remain unchanged.
_stage = Path(__file__).resolve().parent.parent
for _variable, _directory in (('STEP5_HOST_STEP_PROBE', 'host_probe_bootstrap'),
                             ('STEP5_PD_STATE_OBSERVATION', 'r2_bootstrap')):
    if os.environ.get(_variable):
        try:
            runpy.run_path(str(_stage / _directory / 'sitecustomize.py'))
        except Exception as error:
            print(f'STEP5_NATIVE_PD_DIAGNOSTICS UNVERIFIED bootstrap {_directory}: {error!r}',
                  file=sys.stderr, flush=True)
