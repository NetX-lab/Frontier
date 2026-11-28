"""Register one idle faulthandler per interpreter, with separate files after fork.

SIGUSR2 is unused in the pinned vLLM sources. Dump only on explicit stall/deadline
requests; no thread, periodic timer, vLLM import, or work in the serving loop.
Files stay open for faulthandler and live on local scratch, never a network mount.
"""
import faulthandler
import json
import os
from pathlib import Path
import signal
import time
import traceback

_output = None
_root = None


def register():
    global _output
    root = _root
    try:
        stacks = root / 'stacks'
        stacks.mkdir(parents=True, exist_ok=True)
        # Leave an existing application handler alone; never signal this PID later.
        if _output is None and signal.getsignal(signal.SIGUSR2) != signal.SIG_DFL:
            raise RuntimeError('SIGUSR2 already has a handler')
        previous = _output
        _output = (stacks / f'{os.getpid()}.txt').open('ab', buffering=0)
        _output.write(f'pid={os.getpid()} registered_wall_ns={time.time_ns()}\n'.encode())
        faulthandler.register(signal.SIGUSR2, file=_output, all_threads=True, chain=False)
        if previous is not None:
            previous.close()
        start = int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19])
        (stacks / f'{os.getpid()}.json').write_text(json.dumps({
            'pid': os.getpid(), 'start_ticks': start, 'signal': 'SIGUSR2', 'wall_time_ns': time.time_ns()}))
    except BaseException:
        try:
            with (root / 'bootstrap_errors.jsonl').open('a') as output:
                output.write(json.dumps({'pid': os.getpid(), 'wall_time_ns': time.time_ns(),
                                         'error': traceback.format_exc()}) + '\n')
        except BaseException:
            pass


def install(root=None, fork_children=True):
    global _root
    _root = Path(root or os.environ['STEP5_NATIVE_PD_DIAGNOSTICS'])
    register()
    if fork_children:
        os.register_at_fork(after_in_child=register)
