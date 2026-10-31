"""Exercise the new recovery release rules using isolated lightweight fixtures."""
from contextlib import redirect_stdout, redirect_stderr
import ast
import hashlib
import importlib.util
import inspect
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
RESULT_ROOT = ROOT / 'verification04'
RESULT_ROOT.mkdir(exist_ok=False)
results = []


def load(name):
    spec = importlib.util.spec_from_file_location('verify_' + name, ROOT / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check(name, action):
    action()
    results.append(dict(name=name, status='PASS'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


init = load('run_recovery_init01')
launch = load('launch_recovery01')
observe = load('observe_recovery01')
production_fit_parameters = list(inspect.signature(init.ExecutionTimePredictionModelManager._fit_single_model).parameters)
for filename in ('launch_recovery01.py',):
    check('syntax_' + filename, lambda filename=filename: ast.parse((ROOT / filename).read_text()))
init_tree = ast.parse((ROOT / 'run_recovery_init01.py').read_text())
fit_hook = next(n for n in ast.walk(init_tree) if isinstance(n, ast.FunctionDef) and n.name == 'record_fit')


def initializer_fixture(name, refit=False):
    fixture = RESULT_ROOT / name
    case = 'h200_32'
    original = fixture / 'original' / case / 'normal_init02'
    cache = original / 'cache'
    cache.mkdir(parents=True)
    original_options = fixture / 'original' / case / 'predictor_options02.json'
    original_options.write_text('{"input":"unchanged"}\n')
    recovered = fixture / 'recovery'
    (recovered / case).mkdir(parents=True)
    (recovered / case / 'predictor_options02.json').write_bytes(original_options.read_bytes())
    seed = cache / 'seed_h0.pkl'
    seed.write_bytes(b'completed-seed-fixture')
    argv = [sys.executable, '-B', '-m', 'frontier.main', '--metrics_config_output_dir', 'old-metrics',
            '--metrics_config_cache_dir', str(cache), '--log_level', 'info',
            '--random_forrest_execution_time_predictor_config_num_training_job_threads', '4']
    (original / 'command.json').write_text(json.dumps(argv))
    original_state = dict(normal_initialization_complete=False, command_sha256=sha(original / 'command.json'), options_sha256=sha(original_options))
    (original / 'state01.json').write_text(json.dumps(original_state))
    (recovered / 'terminal01').mkdir()
    terminal = dict(status='TIMED_OUT', actual_exit_code=124, original_pid=999999999,
                    completed_pickle_files=1, completed_fit_or_load_calls=1,
                    models=[dict(path=str(seed),name=seed.name,bytes=seed.stat().st_size,sha256=sha(seed))])
    (recovered / 'terminal01' / 'receipt01.json').write_text(json.dumps(dict(originals={case:terminal})))
    predictor = SimpleNamespace(enable_dummy_mode=False, skip_cpu_overhead_modeling=True, num_training_job_threads=4)
    clusters = {'prefill':SimpleNamespace(execution_time_predictor_config=predictor)}
    config = SimpleNamespace(get_clusters=lambda:clusters, metrics_config=None)
    calls = []

    class Manager:
        def _create_estimator_and_params(self, config):
            calls.append('create')
            return None

        def _fit_single_model(self, model_name, df, feature_cols, target_col, execution_time_predictor_config,
                              training_context, persist_exact_lookup, layer_contract):
            calls.append(model_name)
            if model_name == 'new' or refit:
                self._create_estimator_and_params(execution_time_predictor_config)
            return SimpleNamespace(_frontier_model_hash='h0' if model_name == 'seed' else 'h1'), 'BF16'

        def __init__(self, clusters, metrics):
            self._cluster_configs = clusters
            self._active_measurement_type = SimpleNamespace(value='KERNEL_ONLY')
            for model_name in ('seed', 'new'):
                self._fit_single_model(model_name=model_name, df=[1], feature_cols=['x'], target_col='y',
                    execution_time_predictor_config=predictor, training_context={'cluster_type':'prefill'},
                    persist_exact_lookup=False, layer_contract=None)

    before = {path:sha(path) for path in (seed,original / 'state01.json',original / 'command.json',original_options)}
    with patch.object(init,'ROOT',recovered), patch.object(init,'ORIGINAL_ROOT',fixture / 'original'), \
         patch.object(init,'ExecutionTimePredictionModelManager',Manager), \
         patch.object(init,'SimulationConfig',SimpleNamespace(create_from_cli_args=lambda:config)), \
         redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        code=init.main(case)
    state=json.loads((recovered / case / 'normal_init02' / 'state01.json').read_text())
    assert code == (1 if refit else 0)
    assert state['seeded_keys_refit'] == int(refit)
    assert state['normal_initialization_complete'] is (not refit)
    assert state['status'] == ('FAILED' if refit else 'COMPLETE')
    assert all(sha(path)==value for path,value in before.items())
    seed_receipt=json.loads((recovered / case / 'normal_init02' / 'seed_receipt01.json').read_text())
    assert seed_receipt['copied_files']==1
    assert sha(Path(seed_receipt['copies'][0]['destination']))==sha(seed)
    if not refit:
        assert state['seeded_cache_load_calls']==1 and state['missing_key_fit_calls']==1
        assert calls==['seed','new','create']
    copied_argv=json.loads((recovered / case / 'normal_init02' / 'command.json').read_text())
    allowed={argv.index(flag)+1 for flag in ('--metrics_config_output_dir','--metrics_config_cache_dir','--log_level')}
    assert all(a==b for i,(a,b) in enumerate(zip(argv,copied_argv)) if i not in allowed)
    assert len(argv)==len(copied_argv)




def launcher_fixture(name, normal_exit, normal_state, runtime_exit=0, duplicate=False, spawn_failure=False, log_failure=False):
    fixture=RESULT_ROOT / name
    fixture.mkdir()
    case='h200_64'
    (fixture / case).mkdir()
    (fixture / 'terminal01').mkdir()
    (fixture / 'terminal01' / 'receipt01.json').write_text(json.dumps(dict(originals={case:dict(status='TIMED_OUT',actual_exit_code=124)})))
    for script in ('run_recovery_init01.py','observe_recovery01.py'):
        (fixture / script).write_bytes((ROOT / script).read_bytes())
    commands=[]
    if log_failure:
        (fixture / f'{case}_runtime01.log').write_text('Existing log fixture')

    class Child:
        pid=999999998
        def __init__(self,command,**kwargs):
            if len(commands)==1 and spawn_failure:
                raise OSError('Injected runtime Popen failure')
            commands.append(command)
            assert command[:2]==['timeout','7200s'] and command[2]==sys.executable
            if len(commands)==1 and normal_state is not None:
                out=fixture / case / 'normal_init02'
                out.mkdir()
                (out / 'state01.json').write_text(json.dumps(normal_state))
            if len(commands)==2:
                launcher_state=json.loads((fixture / case / 'recovery01' / 'state01.json').read_text())
                assert launcher_state['normal_exit_code']==0 and launcher_state['status']=='RUNTIME_RUNNING'
                out=fixture / case / 'runtime01'
                out.mkdir()
                (out / 'state01.json').write_text(json.dumps(dict(status='COMPLETE' if runtime_exit==0 else 'REJECTED',
                    simulator_initialization_complete=True,canonical_position_schedule_coverage=(runtime_exit==0))))
        def wait(self):
            return normal_exit if len(commands)==1 else runtime_exit

    with patch.object(launch,'ROOT',fixture), patch.object(launch,'subprocess',SimpleNamespace(check_output=launch.subprocess.check_output,Popen=Child,STDOUT=launch.subprocess.STDOUT)):
        code=launch.main(case)
        state=json.loads((fixture / case / 'recovery01' / 'state01.json').read_text())
        released=(normal_exit==0 and normal_state is not None and normal_state['status']=='COMPLETE'
                  and normal_state['normal_initialization_complete'] and normal_state['seeded_keys_refit']==0)
        if spawn_failure or log_failure:
            assert code==1 and state['status']=='LAUNCHER_FAILED'
            assert not state['runtime_started']
            assert 'runtime_started_at_utc' not in state
            assert 'runtime_timeout_pid' not in state
            assert state['runtime_exit_code'] is None and len(commands)==1
            return
        assert len(commands)==(2 if released else 1)
        assert state['runtime_started']==released
        assert code==(runtime_exit if released else (normal_exit or 1))
        if duplicate:
            try:launch.main(case)
            except FileExistsError:pass
            else:raise AssertionError('duplicate launcher accepted')
            assert len(commands)==2


complete=dict(status='COMPLETE',normal_initialization_complete=True,seeded_keys_refit=0)
check('launcher_success_and_duplicate_refusal', lambda:launcher_fixture('launch_success',0,complete,duplicate=True))
check('launcher_actual_exit_nonzero_blocks_runtime', lambda:launcher_fixture('launch_timeout',124,complete))
check('launcher_missing_state_blocks_runtime', lambda:launcher_fixture('launch_no_state',0,None))
check('launcher_incomplete_state_blocks_runtime', lambda:launcher_fixture('launch_incomplete',0,dict(complete,status='RUNNING',normal_initialization_complete=False)))
check('launcher_refit_state_blocks_runtime', lambda:launcher_fixture('launch_refit',0,dict(complete,seeded_keys_refit=1)))
check('launcher_runtime_failure_is_retained', lambda:launcher_fixture('launch_runtime_failure',0,complete,1))
check('runtime_popen_failure_does_not_report_started', lambda:launcher_fixture('launch_spawn_failure',0,complete,spawn_failure=True))
check('runtime_log_failure_does_not_report_started', lambda:launcher_fixture('launch_log_failure',0,complete,log_failure=True))
result=dict(status='PASS',checks=results,passed=len(results),failed=0,
            candidate_commit=init.COMMIT,python=sys.version,actual_model_fits=0,actual_simulator_runs=0,
            original_cache_writes=0,scripts={p.name:sha(p) for p in [ROOT / n for n in ('run_recovery_init01.py','observe_recovery01.py','launch_recovery01.py')]})
(RESULT_ROOT / 'result01.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(status=result['status'],passed=result['passed'],failed=0)))
