"""Bind the accepted position observer to the reviewed scheduler correction."""
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
INPUT_ROOT = Path('/data/ycfeng/tmp/d31_init_recovery_20261101_01')
REPO = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-scheduler-geometry-20261101')
COMMIT = '77b1cbac0cfe79094c872e7f8d95d3598f381305'
ENTRY = Path('/data/ycfeng/tmp/d31_position_demands_20261101_01/observe_runtime01.py')
OBSERVER_SHA = 'fe1d436700c8ac1e1d1783ccc8d6581bdee177b835e263d22b038e66bd807ef1'


def main(case):
    assert case == 'h200_64'
    assert hashlib.sha256(ENTRY.read_bytes()).hexdigest() == OBSERVER_SHA
    normal_path = INPUT_ROOT / case / 'normal_init02' / 'state01.json'
    normal = json.loads(normal_path.read_text())
    launcher = json.loads((INPUT_ROOT / case / 'recovery01' / 'state01.json').read_text())
    assert launcher['normal_exit_code'] == 0
    assert normal['status'] == 'COMPLETE' and normal['normal_initialization_complete']
    assert normal['seeded_keys_refit'] == 0
    spec = importlib.util.spec_from_file_location('d31_scheduler_position_observer', ENTRY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT, module.INPUT_ROOT, module.REPO, module.COMMIT = ROOT, INPUT_ROOT, REPO, COMMIT
    receipt = dict(started_at_utc=datetime.now(timezone.utc).isoformat(),
        purpose='ACTUAL_POSITION_PRICED_DEMAND_OBSERVATION_AFTER_SCHEDULER_CORRECTION',
        original_observer=str(ENTRY), original_observer_sha256=OBSERVER_SHA,
        bootstrap_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        bindings=dict(ROOT=str(ROOT), INPUT_ROOT=str(INPUT_ROOT), REPO=str(REPO), COMMIT=COMMIT),
        normal_result=str(normal_path), normal_result_sha256=hashlib.sha256(normal_path.read_bytes()).hexdigest(),
        normal_exit_code=launcher['normal_exit_code'], original_entry_modified=False,
        normal_initializer_restarted=False, cache_copied=False, exit_code=None)
    receipt_path = ROOT / 'bootstrap_receipt01.json'
    with receipt_path.open('x') as stream:
        json.dump(receipt, stream, indent=2)
        stream.write('\n')
    result = module.main(case)
    receipt.update(exit_code=result, finished_at_utc=datetime.now(timezone.utc).isoformat())
    receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
    return result


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1]))
