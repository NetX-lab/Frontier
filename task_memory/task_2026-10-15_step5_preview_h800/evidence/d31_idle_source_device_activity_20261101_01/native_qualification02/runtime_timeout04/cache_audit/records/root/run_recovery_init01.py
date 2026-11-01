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
ORIGINAL_ROOT = Path('/data/ycfeng/tmp/d31_input_integration_20261031_01')


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def main(case):
    assert case in ('h200_32', 'h200_64')
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip() == COMMIT
    assert not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=all', '--ignore-submodules=none'], cwd=REPO, text=True).strip()
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO / 'frontier/cc_backend/backends/collective-sim', text=True).strip() == '3dac53c544e546574cb6e8078cd14053d0916113'
    assert not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=all'], cwd=REPO / 'frontier/cc_backend/backends/collective-sim', text=True).strip()
    terminal = json.loads((Path('/data/ycfeng/tmp/d31_init_recovery_20261101_01') / 'terminal01/receipt01.json').read_text())['originals'][case]
    assert digest(ROOT / 'frozen_manifest02.json') == '01c0473efe7c50451f0d2b9478a5a4425a46518679f8b366f5575fadc7230fd2'
    frozen = json.loads((ROOT / 'frozen_manifest02.json').read_text())
    prepared = next(item for item in frozen['configurations'] if item['case'] == case)
    assert digest(ROOT / case / 'predictor_options02.json') == prepared['options_sha256']
    assert digest(ROOT / case / 'commands02/normal_command.json') == prepared['commands']['normal_init02']['sha256']
    seeds = json.loads((ROOT / case / 'seed_manifest02.json').read_text())
    assert digest(ROOT / case / 'seed_manifest02.json') == {'h200_32': '35bddc412a4d24f723f65b3eed83e5baa64ef774252e8004593e5119a174974e', 'h200_64': '728bb21fbaa82e1576962372a8d49f08736350e7153decf871464c24de834b51'}[case]
    assert seeds['status'] == 'PREPARED' and seeds['no_relabeling']
    assert digest(seeds['inventory']) == seeds['inventory_sha256']
    assert terminal['status'] == 'TIMED_OUT' and terminal['actual_exit_code'] == 124
    assert not Path(f"/proc/{terminal['original_pid']}").exists()
    original = ORIGINAL_ROOT / case / 'normal_init02'
    original_state = json.loads((original / 'state01.json').read_text())
    assert not original_state['normal_initialization_complete']
    assert digest(original / 'command.json') == original_state['command_sha256']
    assert digest(ORIGINAL_ROOT / case / 'predictor_options02.json') == original_state['options_sha256']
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
        argv[argv.index(flag) + 1] = value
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
