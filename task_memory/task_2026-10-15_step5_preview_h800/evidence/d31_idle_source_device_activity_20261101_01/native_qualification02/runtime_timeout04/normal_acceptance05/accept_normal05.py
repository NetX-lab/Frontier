"""Read-only acceptance of one current-cache normal initializer (acceptance_readiness04.md, adapted to 143 seeds)."""
import hashlib, json, subprocess, sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path('/data/ycfeng/tmp/d31_11_runtime_recovery_20261101_04')
REPO = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify')
COMMIT = '604385e0447c5d8bbe177ca941439f8b5b8b9a93'
SUBMODULE = '3dac53c544e546574cb6e8078cd14053d0916113'
ENTRY = 'f3081930d4848283cd12d2648e0c1dc3fa5059e386c310ceed88eb7eed6af126'
COMMAND = {'h200_32': '4ca89567d5627ebca397f2abfd67c3d02eacdbc462736d0664eee2c0fd668f35',
           'h200_64': '2b7688d1b3c3afa2e6b46c7e8ac8f84d92d69d6570b854e3dd2165b53b972079'}
OPTIONS = {'h200_32': '789383ed9b1a708573f0d479287ed5df5832aebeb5db54a28a36fac3bb55e7d9',
           'h200_64': 'afc3db7759ff0fea14b4d00f878da05fabefaa0b1e328d84a61d00e9e4636d15'}

case = sys.argv[1]
base = ROOT / case
normal = base / 'normal_init02'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
load = lambda p: json.loads(Path(p).read_text())
t = lambda s: datetime.fromisoformat(s)
checks = []
def check(name, ok, observed=None):
    checks.append(dict(name=name, passed=bool(ok), observed=observed))

terminal_path = base / 'external_terminal03.json'
if not terminal_path.exists():
    print(json.dumps(dict(case=case, verdict='NOT_TERMINAL')))
    sys.exit(2)
terminal = load(terminal_path)
start = load(base / 'launch_start03.json')
state = load(normal / 'state01.json')
calls = [json.loads(line) for line in (normal / 'fit_calls.jsonl').read_text().splitlines()]
seed_manifest = load(base / 'seed_manifest02.json')
seed_receipt = load(normal / 'seed_receipt01.json')

check('external_exit_0', terminal['actual_exit_code'] == 0, terminal['actual_exit_code'])
check('native_complete', state['status'] == 'COMPLETE' and state['normal_initialization_complete'] is True, state['status'])
check('registered_prefill_decode', sorted(state['registered_roles']) == ['decode', 'prefill'] and state['configuration_parsed'] is True, state['registered_roles'])
git = lambda cwd, *a: subprocess.check_output(['git', *a], cwd=cwd, text=True).strip()
sub = REPO / 'frontier/cc_backend/backends/collective-sim'
check('source_identity', git(REPO, 'rev-parse', 'HEAD') == COMMIT == state['candidate_commit']
      and not git(REPO, 'status', '--porcelain', '--untracked-files=all', '--ignore-submodules=none')
      and git(sub, 'rev-parse', 'HEAD') == SUBMODULE and not git(sub, 'status', '--porcelain', '--untracked-files=all'), git(REPO, 'rev-parse', 'HEAD'))
check('entry_identity', sha(ROOT / 'run_recovery_init01.py') == ENTRY == state['entry_sha256'], state['entry_sha256'])
check('options_identity', sha(base / 'predictor_options02.json') == OPTIONS[case] == state['options_sha256'], state['options_sha256'])
frozen, used = load(base / 'commands02/normal_command.json'), load(normal / 'command.json')
check('command_identity', sha(base / 'commands02/normal_command.json') == COMMAND[case] == state['source_command_sha256']
      == sha(normal / 'command.json') == state['command_sha256'] and frozen == used, len(used))
check('launch_command', start['command'] == ['timeout', '7200s', '/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python', '-u', '-B', str(ROOT / 'run_recovery_init01.py'), case], start['command'][:2])
check('terminal_matches_launch', terminal['supervisor_pid'] == start['supervisor']['pid'] and terminal['timeout_pid'] == start['timeout']['pid'], [terminal['supervisor_pid'], terminal['timeout_pid']])
launch_log = (base / 'launch03.log').read_text().strip()
check('launch_log_equals_terminal', json.loads(launch_log) == terminal, len(launch_log))

seeds = {Path(c['destination'] if 'destination' in c else c['name']).name for c in seed_manifest['copies']}
n_new = sum(r['estimator_creations_during_call'] > 0 for r in calls)
n_seed = sum(bool(r['from_seed_cache']) for r in calls)
reuse = [r for r in calls if not r['from_seed_cache'] and r['estimator_creations_during_call'] == 0]
refit = [r for r in calls if r['from_seed_cache'] and r['estimator_creations_during_call'] > 0]
keys = lambda r: f"{r['model_name']}_{r['model_hash']}.pkl"
check('seed_count_143', len(seeds) == 143 == seed_manifest['selected_seed_files'] == state['seeded_model_files'] and state['cache_seeded'] is True, len(seeds))
check('seeded_keys_refit_0', state['seeded_keys_refit'] == 0 and not refit and not (seeds & {keys(r) for r in calls if r['estimator_creations_during_call'] > 0}), len(refit))
check('call_counts', len(calls) == state['completed_fit_calls'] and n_new == state['estimator_fits_started'] == state['missing_key_fit_calls']
      and n_seed == state['seeded_cache_load_calls'] and len(calls) == n_new + n_seed + len(reuse), dict(calls=len(calls), new=n_new, seed=n_seed, reuse=len(reuse)))
check('estimator_creations_in_0_1', set(r['estimator_creations_during_call'] for r in calls) <= {0, 1}, sorted(set(r['estimator_creations_during_call'] for r in calls)))

wall = (t(state['finished_at_utc']) - t(state['started_at_utc'])).total_seconds()
durations = [(t(r['completed_at_utc']) - t(r['started_at_utc'])).total_seconds() for r in calls]
by = defaultdict(lambda: [0, 0.0])
for r, d in zip(calls, durations):
    by[f"{r['cluster']}/{r['method']}"][0] += 1
    by[f"{r['cluster']}/{r['method']}"][1] += d
check('call_timing', min(durations) >= 0 and sum(durations) <= wall and 'active_fit' not in state, dict(wall_s=wall, call_s=round(sum(durations), 1)))

names_from_calls = {keys(r) for r in calls}
cache_all = list((normal / 'cache').iterdir())
pkl = {p.name for p in cache_all if p.suffix == '.pkl'}
check('cache_equals_calls', pkl == names_from_calls and all((normal / 'cache' / n).stat().st_size > 0 for n in pkl),
      dict(pkl=len(pkl), unique_call_keys=len(names_from_calls), other_files=len(cache_all) - len(pkl), only_cache=sorted(pkl - names_from_calls), only_calls=sorted(names_from_calls - pkl)))
created = {Path(p).name for p in state['created_model_files']}
check('created_lists_final_cache', created == pkl and len(state['created_model_files']) == len(created), dict(listed=len(created), new_beyond_seeds=len(pkl - seeds), only_listed=sorted(created - pkl), only_cache=sorted(pkl - created)))
changed = sorted(c['name'] for c in seed_manifest['copies'] if sha(normal / 'cache' / c['name']) != c['sha256'])
check('seed_rewrites_only_moe_duration', all(n.startswith('moe_') and '_kernel_count_' not in n for n in changed), dict(changed=len(changed), unchanged=len(seed_manifest['copies']) - len(changed)))

orphans, adjacency = Counter(), Counter()
for i, r in enumerate(calls):
    if not r['model_name'].endswith('_kernel_count'):
        continue
    prev = calls[i - 1] if i else {}
    good = (prev.get('model_name') == r['model_name'][:-len('_kernel_count')] and prev.get('cluster') == r['cluster']
            and prev.get('input_file') == r['input_file'] and r['target'].endswith('.kernel_count') and not prev.get('target', '').endswith('.kernel_count'))
    (adjacency if good else orphans)[r['method']] += 1
count_ko = sum(r['model_name'].endswith('_kernel_count') and r['method'] == 'KERNEL_ONLY' for r in calls)
dur_ko = sum(not r['model_name'].endswith('_kernel_count') and r['method'] == 'KERNEL_ONLY' for r in calls)
check('duration_count_adjacent', not orphans and dur_ko == count_ko, dict(paired=dict(adjacency), orphans=dict(orphans), ko_duration=dur_ko, ko_count=count_ko))

log_text = (base / 'normal_init02.log').read_text(errors='replace')
tail = json.loads(log_text[log_text.rindex('\n{\n'):])
check('log_tail_matches_state', all(tail.get(k) == state.get(k) for k in ('case', 'status', 'normal_initialization_complete', 'estimator_fits_started', 'completed_fit_calls')) and tail['error'] is None, tail['status'])

result = dict(case=case, verdict='PASS' if all(c['passed'] for c in checks) else 'FAIL', checks=checks, wall_s=wall,
              calls=len(calls), new=n_new, seed_loads=n_seed, reuse=len(reuse), unique_keys=len(names_from_calls),
              per_cluster_method={k: dict(calls=v[0], seconds=round(v[1], 1)) for k, v in sorted(by.items())},
              rlimit_as=start.get('rlimit_as'), process_tree_exit='not_checked_by_this_script')
out = Path(__file__).parent / f'{case}_acceptance05.json'
out.write_text(json.dumps(result, indent=1) + '\n')
for c in checks:
    print('PASS' if c['passed'] else 'FAIL', c['name'], c['observed'])
print(result['verdict'], {k: result[k] for k in ('wall_s', 'calls', 'new', 'seed_loads', 'reuse', 'unique_keys', 'per_cluster_method')})
