"""Bind the unchanged reviewed observer to the successful recovery generation."""
from pathlib import Path
import hashlib
import importlib.util
import json
import sys

ROOT = Path(__file__).resolve().parent
ENTRY = Path('/data/ycfeng/tmp/d31_position_demands_20261101_01/observe_runtime01.py')
OBSERVER_SHA = 'fe1d436700c8ac1e1d1783ccc8d6581bdee177b835e263d22b038e66bd807ef1'


def main(case):
    assert case in ('h200_32', 'h200_64')
    assert hashlib.sha256(ENTRY.read_bytes()).hexdigest() == OBSERVER_SHA
    launcher = json.loads((ROOT / case / 'recovery01' / 'state01.json').read_text())
    assert launcher['normal_exit_code'] == 0 and launcher['status'] == 'RUNTIME_RUNNING'
    normal = json.loads((ROOT / case / 'normal_init02' / 'state01.json').read_text())
    assert normal['status'] == 'COMPLETE' and normal['normal_initialization_complete']
    assert normal['seeded_keys_refit'] == 0
    spec = importlib.util.spec_from_file_location('d31_recovered_position_observer', ENTRY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = ROOT
    module.INPUT_ROOT = ROOT
    receipt = dict(status='PASS', original_observer=str(ENTRY), original_observer_sha256=OBSERVER_SHA,
        bindings={'ROOT': str(ROOT), 'INPUT_ROOT': str(ROOT)}, original_entry_modified=False,
        normal_exit_code=launcher['normal_exit_code'], normal_result_sha256=hashlib.sha256(
            (ROOT / case / 'normal_init02' / 'state01.json').read_bytes()).hexdigest())
    (ROOT / case / 'recovery01' / 'observer_binding01.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return module.main(case)


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1]))
