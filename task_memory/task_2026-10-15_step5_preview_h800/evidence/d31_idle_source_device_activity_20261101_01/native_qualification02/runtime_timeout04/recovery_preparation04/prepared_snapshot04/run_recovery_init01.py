"""Recover exact-config initialization from completed original cache files."""
from datetime import datetime, timezone
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import traceback

from frontier.config import SimulationConfig
from frontier.execution_time_predictor.shared_prediction_model_manager import ExecutionTimePredictionModelManager

ROOT = Path(__file__).resolve().parent
REPO = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify')
COMMIT = '604385e0447c5d8bbe177ca941439f8b5b8b9a93'
ORIGINAL_ROOT = Path('/data/ycfeng/tmp/d31_11_runtime_integration_20261101_01')
PREFLIGHT_SHA256 = '8cd0b840a49c1f032a14cbd2e065a6b1569149fb2770ac95a86e813ed3686a06'


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def process_identity(pid, proc_root=Path('/proc')):
    try:
        text = (proc_root / str(pid) / 'stat').read_text()
    except (FileNotFoundError, ProcessLookupError):
        return None
    fields = text.rsplit(')', 1)[1].split()
    return dict(pid=int(text.split('(', 1)[0]), start_ticks=int(fields[19]),
                process_group=int(fields[2]))


def require_exited(processes, groups, proc_root=Path('/proc')):
    observations = []
    for item in processes:
        current = process_identity(item['pid'], proc_root)
        assert current is None or current['start_ticks'] != item['start_ticks'], \
            f"Original process identity still present: {item}"
        observations.append(dict(original=item, current=current))
    for directory in proc_root.iterdir():
        if directory.name.isdigit():
            current = process_identity(int(directory.name), proc_root)
            assert current is None or current['process_group'] not in groups, \
                f"Original process group still present: {current}"
    return observations


def read_current_terminal(case, pins):
    paths = pins['original_records'][case]
    terminal = json.loads(Path(paths['terminal']['path']).read_text())
    launch = json.loads(Path(paths['launch']['path']).read_text())
    original = ORIGINAL_ROOT / case / 'normal_init02'
    original_state = json.loads((original / 'state01.json').read_text())
    startup = json.loads(Path(pins['startup']['path']).read_text())
    startup_case = next(item for item in startup['cases'] if item['case'] == case)
    audit = json.loads(Path(pins['audit']['path']).read_text())
    checked = audit['cases'][case]
    assert terminal['case'] == launch['case'] == original_state['case'] == case
    assert terminal['actual_exit_code'] == 124 and not terminal['runtime_started']
    assert not terminal['automatic_retry'] and not launch['automatic_retry']
    assert launch == startup_case['launch']
    assert terminal['supervisor_pid'] == launch['supervisor']['pid']
    assert terminal['timeout_pid'] == launch['timeout']['pid']
    assert original_state['pid'] == startup_case['normal_state_at_start']['pid']
    assert original_state['started_at_utc'] == startup_case['normal_state_at_start']['started_at_utc']
    python_process = next(item for item in startup_case['process_tree']
                          if item['pid'] == original_state['pid'])
    assert python_process['ppid'] == terminal['timeout_pid']
    assert original_state['status'] == 'RUNNING' and not original_state['normal_initialization_complete']
    assert 'active_fit' not in original_state and not checked['active_fit_present']
    assert original_state['candidate_commit'] == COMMIT and original_state['cwd'] == str(REPO)
    assert original_state['entry_sha256'] == pins['original_entry']['sha256']
    assert digest(original / 'command.json') == original_state['command_sha256']
    assert digest(ORIGINAL_ROOT / case / 'commands02/normal_command.json') == original_state['source_command_sha256'] == original_state['command_sha256']
    assert digest(ORIGINAL_ROOT / case / 'predictor_options02.json') == original_state['options_sha256']
    calls = [json.loads(line) for line in (original / 'fit_calls.jsonl').read_text().splitlines()]
    assert len(calls) == original_state['completed_fit_calls'] == checked['completed_calls']
    assert checked['actual_exit_code'] == 124 and checked['partial_cache_verdict'] == 'PASS'
    assert checked['normal_admission'] == 'TIMED_OUT' and not checked['normal_initialization_complete']
    assert checked['malformed_unmatched_incomplete_pairs'] == 0
    assert sum(item['estimator_creations_during_call'] for item in calls) == checked['create_calls'] == 143
    processes = [dict(pid=process['pid'], start_ticks=process['start_ticks'])
                 for case_start in startup['cases'] for process in case_start['process_tree']]
    audited_processes = [dict(pid=item['pid'], start_ticks=item['original_start_ticks'])
                        for item in audit['original_identity_check']['original_processes']]
    assert sorted(processes, key=lambda item: item['pid']) == sorted(audited_processes, key=lambda item: item['pid'])
    groups = sorted({item['launch'][kind]['pid'] for item in startup['cases']
                     for kind in ('supervisor', 'timeout')})
    assert groups == sorted(audit['original_identity_check']['recorded_process_groups'])
    observations = require_exited(processes, groups)
    return dict(terminal, status='TIMED_OUT', original_pid=python_process['pid'],
                original_start_ticks=python_process['start_ticks'],
                completed_fit_or_load_calls=len(calls), process_exit_checks=observations)


def preflight(case):
    assert digest(ROOT / 'preflight_pins04.json') == PREFLIGHT_SHA256
    pins = json.loads((ROOT / 'preflight_pins04.json').read_text())
    records = [pins[key] for key in ('frozen', 'startup', 'audit', 'original_entry',
                                    'original_frozen', 'decision', 'decision_json')]
    records += list(pins['original_records'][case].values())
    for item in records:
        assert digest(item['path']) == item['sha256'], f"Changed pinned record: {item['path']}"
    frozen = json.loads((ROOT / 'frozen_manifest02.json').read_text())
    assert frozen['root'] == str(ROOT) and frozen['original_root'] == str(ORIGINAL_ROOT)
    assert frozen['source_commit'] == COMMIT
    prepared = next(item for item in frozen['configurations'] if item['case'] == case)
    assert digest(ROOT / case / 'predictor_options02.json') == prepared['options_sha256']
    assert digest(ROOT / case / 'commands02/normal_command.json') == prepared['commands']['normal_init02']['sha256']
    assert digest(ROOT / case / 'seed_manifest02.json') == prepared['seed_manifest_sha256']
    assert digest(ROOT / 'observe_runtime01.py') == frozen['observer']['sha256']
    seeds = json.loads((ROOT / case / 'seed_manifest02.json').read_text())
    assert seeds['status'] == 'PREPARED' and seeds['no_relabeling']
    assert seeds['original_root'] == str(ORIGINAL_ROOT)
    assert digest(seeds['inventory']) == seeds['inventory_sha256']
    assert digest(seeds['stored_pairs']) == seeds['stored_pairs_sha256']
    inventory = json.loads(Path(seeds['inventory']).read_text())
    expected = [dict(source=item['original_path'], destination=str(ROOT / case / 'normal_init02/cache' / item['name']),
                     name=item['name'], bytes=item['bytes'], sha256=item['sha256']) for item in inventory]
    assert seeds['copies'] == expected and len(expected) == seeds['selected_seed_files'] == 143
    assert len({item['name'] for item in expected}) == 143
    assert all(Path(item['source']) == ORIGINAL_ROOT / case / 'normal_init02/cache' / item['name'] for item in expected)
    old_argv = json.loads((ORIGINAL_ROOT / case / 'normal_init02/command.json').read_text())
    argv = json.loads((ROOT / case / 'commands02/normal_command.json').read_text())
    assert len(old_argv) == len(argv) == 181
    assert [i for i, (a, b) in enumerate(zip(old_argv, argv)) if a != b] == [118, 120]
    for flag, value in (('--metrics_config_output_dir', str(ROOT / case / 'normal_init02/metrics')),
                        ('--metrics_config_cache_dir', str(ROOT / case / 'normal_init02/cache'))):
        assert argv[argv.index(flag) + 1] == value
    terminal = read_current_terminal(case, pins)
    return terminal, seeds


def main(case):
    assert case in ('h200_32', 'h200_64')
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip() == COMMIT
    assert not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=all', '--ignore-submodules=none'], cwd=REPO, text=True).strip()
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO / 'frontier/cc_backend/backends/collective-sim', text=True).strip() == '3dac53c544e546574cb6e8078cd14053d0916113'
    assert not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=all'], cwd=REPO / 'frontier/cc_backend/backends/collective-sim', text=True).strip()
    terminal, seeds = preflight(case)
    out = ROOT / case / 'normal_init02'
    out.mkdir(exist_ok=False)
    cache = out / 'cache'
    cache.mkdir()
    seed_copies = []
    for item in seeds['copies']:
        source = Path(item['source'])
        assert not (cache / item['name']).exists()
        assert source.name == item['name'] and source.stat().st_size == item['bytes']
        assert digest(source) == item['sha256']
        destination = cache / item['name']
        shutil.copy2(source, destination)
        assert digest(destination) == item['sha256']
        assert digest(source) == item['sha256']
        seed_copies.append(dict(source=str(source), destination=str(destination),
            name=item['name'], sha256=item['sha256'], bytes=item['bytes']))
    seeded_names = {item['name'] for item in seed_copies}
    assert len(seeded_names) == seeds['selected_seed_files']
    (out / 'seed_receipt01.json').write_text(json.dumps(dict(status='PASS',
        original_exit_code=terminal['actual_exit_code'], original_cache_preserved=True,
        copied_files=len(seed_copies), copies=seed_copies), indent=2) + '\n')
    joblib = out / 'joblib'
    joblib.mkdir()
    os.environ['JOBLIB_TEMP_FOLDER'] = str(joblib)
    source = ROOT / case / 'commands02/normal_command.json'
    argv = json.loads(source.read_text())
    assert argv[:4] == [sys.executable, '-B', '-m', 'frontier.main']
    for flag, value in (('--metrics_config_output_dir', str(out / 'metrics')),
                        ('--metrics_config_cache_dir', str(cache)), ('--log_level', 'info')):
        assert argv[argv.index(flag) + 1] == value
    thread_flag = '--random_forrest_execution_time_predictor_config_num_training_job_threads'
    assert thread_flag in argv and argv[argv.index(thread_flag) + 1] == '4'
    (out / 'command.json').write_text(json.dumps(argv, indent=2) + '\n')
    sys.argv = argv[3:]
    state = dict(status='RUNNING', purpose='NORMAL_EXACT_CONFIG_WITH_VERIFIED_FINAL_KEY_SEEDS',
                 case=case, pid=os.getpid(), started_at_utc=stamp(), candidate_commit=COMMIT,
                 cwd=str(REPO), python=sys.version, python_executable=sys.executable,
                 source_command=str(source), source_command_sha256=digest(source),
                 command=str(out / 'command.json'), command_sha256=digest(out / 'command.json'),
                 options=str(ROOT / case / 'predictor_options02.json'),
                 options_sha256=digest(ROOT / case / 'predictor_options02.json'),
                 entry_sha256=digest(__file__), cache=str(cache), fresh_cache=True,
                 model_relabeling=False, cache_seeded=bool(seeded_names), finite_fit_replayed=False,
                 completed_original_estimators_restarted=False, seeded_cache_load_calls=0,
                 missing_key_fit_calls=0, seeded_keys_refit=0,
                 original_exit_code=terminal['actual_exit_code'],
                 original_completed_calls=terminal['completed_fit_or_load_calls'],
                 original_root=str(ORIGINAL_ROOT), original_pid=terminal['original_pid'],
                 original_start_ticks=terminal['original_start_ticks'],
                 preflight_pins_sha256=PREFLIGHT_SHA256,
                 seeded_model_files=len(seeded_names),
                 normal_initialization_complete=False, estimator_fits_started=0,
                 completed_fit_calls=0, position_prices_executed=False,
                 canonical_position_schedule_coverage=False, routing_admission=False,
                 price_publication=False)
    path = out / 'state01.json'
    save = lambda: path.write_text(json.dumps(state, indent=2) + '\n')
    save()
    original_fit = ExecutionTimePredictionModelManager._fit_single_model
    original_create = ExecutionTimePredictionModelManager._create_estimator_and_params
    events = (out / 'fit_calls.jsonl').open('x')

    def record_fit(self, model_name, df, feature_cols, target_col, execution_time_predictor_config,
                   training_context, persist_exact_lookup, layer_contract):
        record = dict(model_name=model_name, rows=len(df), features=list(feature_cols),
                      target=target_col, started_at_utc=stamp(),
                      method=self._active_measurement_type.value,
                      cluster=(training_context or {}).get('cluster_type'),
                      input_file=(training_context or {}).get('input_file'))
        state['active_fit'] = record
        save()
        estimator_creations_before = state['estimator_fits_started']
        model, precision = original_fit(self, model_name, df, feature_cols, target_col,
                                      execution_time_predictor_config, training_context, persist_exact_lookup, layer_contract)
        created = state['estimator_fits_started'] - estimator_creations_before
        seeded = f"{model_name}_{model._frontier_model_hash}.pkl" in seeded_names
        record.update(from_seed_cache=seeded, estimator_creations_during_call=created)
        if seeded and created:
            state['seeded_keys_refit'] += 1
            raise RuntimeError('Seeded exact cache key unexpectedly entered estimator creation')
        if seeded:
            state['seeded_cache_load_calls'] += 1
        elif created:
            state['missing_key_fit_calls'] += 1
        record.update(model_hash=model._frontier_model_hash, precision=precision,
                      completed_at_utc=stamp())
        events.write(json.dumps(record, separators=(',', ':')) + '\n')
        events.flush()
        state['completed_fit_calls'] += 1
        state.pop('active_fit', None)
        save()
        return model, precision

    def record_create(self, config):
        state['estimator_fits_started'] += 1
        save()
        return original_create(self, config)

    ExecutionTimePredictionModelManager._fit_single_model = record_fit
    ExecutionTimePredictionModelManager._create_estimator_and_params = record_create
    try:
        config = SimulationConfig.create_from_cli_args()
        clusters = config.get_clusters()
        state['roles'] = list(map(str, clusters))
        state['configuration_parsed'] = True
        for cluster in clusters.values():
            predictor_config = cluster.execution_time_predictor_config
            assert not predictor_config.enable_dummy_mode
            assert predictor_config.skip_cpu_overhead_modeling
            assert predictor_config.num_training_job_threads == 4
        save()
        manager = ExecutionTimePredictionModelManager(clusters, config.metrics_config)
        state.update(status='COMPLETE', normal_initialization_complete=True,
                     registered_roles=list(map(str, manager._cluster_configs)))
    except Exception as error:
        state.update(status='FAILED', exception_type=type(error).__name__, error=str(error))
        (out / 'exception.txt').write_text(traceback.format_exc())
        traceback.print_exc()
    finally:
        ExecutionTimePredictionModelManager._fit_single_model = original_fit
        ExecutionTimePredictionModelManager._create_estimator_and_params = original_create
        events.close()
        state['finished_at_utc'] = stamp()
        state['created_model_files'] = [str(p) for p in sorted(cache.glob('*.pkl'))]
        save()
    print(json.dumps({k: state.get(k) for k in ('case', 'status', 'normal_initialization_complete',
          'estimator_fits_started', 'completed_fit_calls', 'error')}, indent=2), flush=True)
    return 0 if state['status'] == 'COMPLETE' else 1


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1]))
