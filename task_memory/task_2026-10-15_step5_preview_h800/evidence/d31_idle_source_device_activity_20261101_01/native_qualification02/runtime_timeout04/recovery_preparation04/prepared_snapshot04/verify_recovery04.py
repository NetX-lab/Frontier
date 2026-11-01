"""Verify preparation and only the newly changed terminal/process boundary."""
import ast
from collections import Counter
import copy
from datetime import datetime, timezone
import difflib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
ORIGIN = Path('/data/ycfeng/tmp/d31_11_runtime_integration_20261101_01')
EVIDENCE = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_idle_source_device_activity_20261101_01/native_qualification02/runtime_timeout04/recovery_preparation04')
RESULT = EVIDENCE / 'verification04'
RESULT.mkdir(exist_ok=False)
checks = []
forbidden_operations = []


def audit_guard(event, args):
    if event == 'import' and args[0].split('.')[0] in ('frontier', 'pandas', 'sklearn'):
        forbidden_operations.append(dict(event=event, module=args[0]))
        raise AssertionError('Manager/scientific-package imports are forbidden in this preparation check')
    if event == 'open' and isinstance(args[0], (str, bytes)):
        path = os.fsdecode(args[0])
        if path.endswith('.pkl') or (path.startswith(str(ORIGIN) + '/') and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)):
            forbidden_operations.append(dict(event=event, path=path))
            raise AssertionError('Pickle opens and original-root writes are forbidden')


sys.addaudithook(audit_guard)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(name, action):
    try:
        detail = action()
        checks.append(dict(name=name, status='PASS', detail=detail))
    except Exception:
        failure = traceback.format_exc()
        (RESULT / (name + '_failure.txt')).write_text(failure)
        checks.append(dict(name=name, status='FAIL', traceback=failure))


def rejected(action):
    try:
        action()
    except AssertionError:
        return 'Expected rejection observed'
    raise AssertionError('Controlled fault was accepted')


tree = ast.parse((ROOT / 'run_recovery_init01.py').read_text())
original_tree = ast.parse((ORIGIN / 'run_recovery_init01.py').read_text())
# Execute exactly the entry's stdlib preflight definitions, never its main/imports.
allowed = [node for node in tree.body if isinstance(node, (ast.Import, ast.Assign))
           or isinstance(node, ast.ImportFrom) and not node.module.startswith('frontier')
           or isinstance(node, ast.FunctionDef) and node.name != 'main']
scope = dict(__file__=str(ROOT / 'run_recovery_init01.py'))
exec(compile(ast.Module(body=allowed, type_ignores=[]), str(ROOT / 'run_recovery_init01.py'), 'exec'), scope)
pins = json.loads((ROOT / 'preflight_pins04.json').read_text())
frozen = json.loads((ROOT / 'frozen_manifest02.json').read_text())
before = {item['path']: sha(item['path']) for case in pins['original_records'].values() for item in case.values()}
before.update({pins[key]['path']: sha(pins[key]['path']) for key in ('original_entry', 'original_frozen', 'startup', 'audit')})
before_cache = {case: [(path.name, path.stat().st_size, path.stat().st_mtime_ns)
                      for path in sorted((ORIGIN / case / 'normal_init02/cache').glob('*.pkl'))]
                for case in ('h200_32', 'h200_64')}


def protected_identity():
    for name in ('record_fit', 'record_create'):
        old = next(node for node in ast.walk(original_tree) if isinstance(node, ast.FunctionDef) and node.name == name)
        new = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name)
        assert ast.dump(old, include_attributes=False) == ast.dump(new, include_attributes=False)
    old_main = next(node for node in original_tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
    new_main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
    old_try = next(node for node in old_main.body if isinstance(node, ast.Try))
    new_try = next(node for node in new_main.body if isinstance(node, ast.Try))
    assert ast.dump(old_try, include_attributes=False) == ast.dump(new_try, include_attributes=False)
    for main in (old_main, new_main):
        loop = next(node for node in main.body if isinstance(node, ast.For)
                    and ast.unparse(node.iter) == "seeds['copies']")
        if main is old_main:
            old_loop = loop
        else:
            assert ast.dump(old_loop, include_attributes=False) == ast.dump(loop, include_attributes=False)
    return 'record_fit, record_create, complete manager try/except/finally and seed copy loop AST identical'


def frozen_case(case):
    checked = json.loads(Path(pins['audit']['path']).read_text())['cases'][case]
    old = json.loads((ORIGIN / case / 'normal_init02/command.json').read_text())
    new_path = ROOT / case / 'commands02/normal_command.json'
    new = json.loads(new_path.read_text())
    assert len(old) == len(new) == 181
    assert [i for i, (a, b) in enumerate(zip(old, new)) if a != b] == [118, 120]
    assert (ROOT / case / 'predictor_options02.json').read_bytes() == (ORIGIN / case / 'predictor_options02.json').read_bytes()
    expected = json.loads(Path(pins['decision_json']['path']).read_text())['cases'][case]
    assert sha(new_path) == expected['proposed_output_only_command_sha256']
    assert sha(ROOT / case / 'predictor_options02.json') == expected['options_sha256_unchanged']
    seeds = json.loads((ROOT / case / 'seed_manifest02.json').read_text())
    index = json.loads(Path(seeds['inventory']).read_text())
    assert len(index) == len(seeds['copies']) == 143
    assert [item['name'] for item in seeds['copies']] == [item['name'] for item in index] == checked['candidate_seed_names']
    for seed, item in zip(seeds['copies'], index):
        assert (seed['source'], seed['name'], seed['bytes'], seed['sha256']) == (item['original_path'], item['name'], item['bytes'], item['sha256'])
        assert seed['destination'] == str(ROOT / case / 'normal_init02/cache' / item['name'])
    pairs = json.loads(Path(seeds['stored_pairs']).read_text())
    assert Counter(item['classification'] for item in pairs) == dict(MOE_PERSISTED_PAIR=53, GENERIC_KERNEL_GAP_PAIR=13)
    names = {item['name'] for item in index}
    assert all(item['duration_file'] in names and item['count_file'] in names and not item['failures'] for item in pairs)
    terminal, selected = scope['preflight'](case)
    assert terminal['actual_exit_code'] == 124 and terminal['completed_fit_or_load_calls'] == expected['current_completed_calls']
    assert selected == seeds and len(terminal['process_exit_checks']) == 18
    return dict(command_sha256=sha(new_path), options_sha256=sha(ROOT / case / 'predictor_options02.json'),
                argv_length=181, changed_value_indexes=[118, 120], selected_seeds=143,
                nominal_MoE_pairs=53, nominal_generic_pairs=13, actual_original_exit_code=124,
                current_completed_calls=terminal['completed_fit_or_load_calls'],
                original_pid=terminal['original_pid'], original_start_ticks=terminal['original_start_ticks'],
                process_exit_checks=terminal['process_exit_checks'])


def terminal_fault(name, changes):
    fixture = RESULT / (name + '.json')
    terminal = json.loads(Path(pins['original_records']['h200_32']['terminal']['path']).read_text())
    terminal.update(changes)
    fixture.write_text(json.dumps(terminal, indent=2) + '\n')
    candidate = copy.deepcopy(pins)
    candidate['original_records']['h200_32']['terminal']['path'] = str(fixture)
    return rejected(lambda: scope['read_current_terminal']('h200_32', candidate))


def startup_fault():
    fixture = RESULT / 'startup_start_time_mismatch.json'
    startup = json.loads(Path(pins['startup']['path']).read_text())
    startup['cases'][0]['normal_state_at_start']['started_at_utc'] = '2026-11-01T10:34:39+00:00'
    fixture.write_text(json.dumps(startup, indent=2) + '\n')
    candidate = copy.deepcopy(pins)
    candidate['startup']['path'] = str(fixture)
    return rejected(lambda: scope['read_current_terminal']('h200_32', candidate))


def startup_ticks_fault():
    fixture = RESULT / 'startup_start_ticks_mismatch.json'
    startup = json.loads(Path(pins['startup']['path']).read_text())
    process = next(item for item in startup['cases'][0]['process_tree']
                   if item['pid'] == startup['cases'][0]['normal_state_at_start']['pid'])
    process['start_ticks'] += 1
    fixture.write_text(json.dumps(startup, indent=2) + '\n')
    candidate = copy.deepcopy(pins)
    candidate['startup']['path'] = str(fixture)
    return rejected(lambda: scope['read_current_terminal']('h200_32', candidate))


def native_complete_fault():
    fixture = RESULT / 'native_complete_rejected'
    original = fixture / 'h200_32/normal_init02'
    original.mkdir(parents=True)
    state = json.loads((ORIGIN / 'h200_32/normal_init02/state01.json').read_text())
    state.update(status='COMPLETE', normal_initialization_complete=True)
    (original / 'state01.json').write_text(json.dumps(state, indent=2) + '\n')
    with patch.dict(scope, ORIGINAL_ROOT=fixture):
        return rejected(lambda: scope['read_current_terminal']('h200_32', pins))


def source_and_launch_contract():
    repo = Path(frozen['runtime_source'])
    submodule = repo / 'frontier/cc_backend/backends/collective-sim'
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip() == frozen['source_commit']
    assert not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=all', '--ignore-submodules=none'], cwd=repo, text=True).strip()
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=submodule, text=True).strip() == frozen['initialized_submodule']
    assert not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=all'], cwd=submodule, text=True).strip()
    launch = json.loads((ROOT / 'launch_commands04.json').read_text())
    supervisor = Path(launch['supervisor']['path'])
    assert sha(supervisor) == launch['supervisor']['sha256']
    body = supervisor.read_text().replace(str(ORIGIN), str(ROOT))
    assert body.count(str(ROOT)) == supervisor.read_text().count(str(ORIGIN))
    assert 'ulimit -Sv 31457280' in body and "'7200s'" in body
    assert 'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1' in body
    assert 'export WANDB_DISABLED=true VIDUR_DISABLE_WANDB=1' in body
    assert 'observe_runtime01.py' not in body and not launch['automatic_observer']
    return 'Actual source604/submodule3dac clean; init-only supervisor SHA/environment/7200s/30GiB preserved'


def stat_fixture(name, start, group):
    root = RESULT / name
    directory = root / '12345'
    directory.mkdir(parents=True)
    fields = ['0'] * 50
    fields[0] = 'S'
    fields[1] = '99'
    fields[2] = str(group)
    fields[19] = str(start)
    (directory / 'stat').write_text('12345 (worker name (nested) with spaces) ' + ' '.join(fields) + '\n')
    return root


check('syntax_all_new_code', lambda: [compile(path.read_text(), str(path), 'exec') and path.name for path in sorted(ROOT.glob('*.py'))])
check('current_source_and_unlaunched_supervisor_contract', source_and_launch_contract)
check('protected_original_AST_identity', protected_identity)
for case in ('h200_32', 'h200_64'):
    check('frozen_identity_and_real_current_terminal_' + case, lambda case=case: frozen_case(case))
check('observer_byte_identity', lambda: sha(ROOT / 'observe_runtime01.py') == sha(ORIGIN / 'observe_runtime01.py') or (_ for _ in ()).throw(AssertionError('Observer changed')))
check('external_non124_rejected', lambda: terminal_fault('non124', dict(actual_exit_code=0)))
check('external_wrong_timeout_PID_rejected', lambda: terminal_fault('wrong_timeout_PID', dict(timeout_pid=2683647)))
check('current_start_timestamp_mismatch_rejected', startup_fault)
check('current_start_ticks_mismatch_rejected', startup_ticks_fault)
check('native_complete_does_not_replace_current_incomplete_origin', native_complete_fault)
live = stat_fixture('original_identity_live', 4242, 77)
reused = stat_fixture('PID_reused', 4243, 77)
group = stat_fixture('original_group_live', 4243, 88)
check('stat_parenthesized_comm_parsing', lambda: scope['process_identity'](12345, live) == dict(pid=12345, start_ticks=4242, process_group=77) or (_ for _ in ()).throw(AssertionError('Incorrect /proc stat parsing')))
check('live_original_start_identity_rejected', lambda: rejected(lambda: scope['require_exited']([dict(pid=12345, start_ticks=4242)], [], live)))
check('PID_reuse_with_different_start_ticks_allowed', lambda: scope['require_exited']([dict(pid=12345, start_ticks=4242)], [88], reused))
check('live_original_group_rejected_even_reused_PID', lambda: rejected(lambda: scope['require_exited']([dict(pid=12345, start_ticks=4242)], [88], group)))


def unchanged_and_unlaunched():
    assert all(sha(path) == value for path, value in before.items())
    for case, rows in before_cache.items():
        assert rows == [(path.name, path.stat().st_size, path.stat().st_mtime_ns)
                        for path in sorted((ORIGIN / case / 'normal_init02/cache').glob('*.pkl'))]
        assert not (ROOT / case / 'normal_init02').exists()
        assert not (ROOT / case / 'runtime01').exists()
        assert not (ROOT / case / 'launch_start03.json').exists()
    assert not forbidden_operations
    return 'Original records/cache stat unchanged; no pickle opens, manager imports or launched outputs'


check('original_preserved_and_no_launch_fit_copy', unchanged_and_unlaunched)
diff = ''.join(difflib.unified_diff((ORIGIN / 'run_recovery_init01.py').read_text().splitlines(True),
    (ROOT / 'run_recovery_init01.py').read_text().splitlines(True),
    fromfile=str(ORIGIN / 'run_recovery_init01.py'), tofile=str(ROOT / 'run_recovery_init01.py')))
(EVIDENCE / 'entry_diff04.patch').write_text(diff)
result = dict(task_id='D31.11-current-cache-recovery-prepare04',
              recorded_at_utc=datetime.now(timezone.utc).isoformat(),
              status='FAIL' if any(item['status'] == 'FAIL' for item in checks) else 'PASS',
              passed=sum(item['status'] == 'PASS' for item in checks),
              failed=sum(item['status'] == 'FAIL' for item in checks), checks=checks,
              command=sys.argv, cwd=str(Path.cwd()), python=sys.version, executable=sys.executable,
              source_commit=frozen['source_commit'], submodule=frozen['initialized_submodule'],
              actual_initializers_launched=0, actual_model_fits=0, actual_manager_imports=0,
              actual_Simulator_runs=0, pickle_reads=0, pickle_copies=0,
              forbidden_operations=forbidden_operations,
              script_SHA={path.name: sha(path) for path in sorted(ROOT.glob('*.py'))},
              preparation_SHA={path.name: sha(path) for path in sorted(ROOT.glob('*.json'))},
              entry_diff=str(EVIDENCE / 'entry_diff04.patch'), entry_diff_sha256=sha(EVIDENCE / 'entry_diff04.patch'),
              limitations=['No manager/fit/Simulator execution; current terminal validation is not normal completion.',
                           'Seed eligibility/pair integrity is accepted from the retained independent audit; no pickle reread.',
                           'Only newly changed terminal/process boundaries are fault-tested; old fit suite is not duplicated.',
                           'Process fixture checks test /proc parsing and identity semantics, not kernel PID reuse timing.'])
(RESULT / 'result04.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(dict(status=result['status'], passed=result['passed'], failed=result['failed'],
                      entry_sha256=sha(ROOT / 'run_recovery_init01.py'), result=str(RESULT / 'result04.json')), indent=2))
raise SystemExit(int(result['failed'] > 0))
