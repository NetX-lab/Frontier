"""Prepare current-generation seed manifests without reading or copying pickles."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
ORIGIN = Path('/data/ycfeng/tmp/d31_11_runtime_integration_20261101_01')
TIMEOUT = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_idle_source_device_activity_20261101_01/native_qualification02/runtime_timeout04')
AUDIT = TIMEOUT / 'cache_audit'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def record(path):
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


def main():
    decision = json.loads((TIMEOUT / 'recovery_decision04.json').read_text())
    audit = json.loads((AUDIT / 'verification_report04.json').read_text())
    assert decision['proposed_root'] == str(ROOT) and decision['original_root'] == str(ORIGIN)
    assert audit['partial_cache_verdict'] == 'PASS'
    original_frozen = json.loads((ORIGIN / 'frozen_manifest02.json').read_text())
    observer = ROOT / 'observe_runtime01.py'
    with observer.open('xb') as stream:
        stream.write((ORIGIN / observer.name).read_bytes())
    pins = dict(task_id='D31.11-current-cache-recovery-prepare04',
                original_entry=record(ORIGIN / 'run_recovery_init01.py'),
                original_frozen=record(ORIGIN / 'frozen_manifest02.json'),
                startup=record(TIMEOUT.parent / 'runtime_execution03/startup_telemetry03.json'),
                audit=record(AUDIT / 'verification_report04.json'),
                decision=record(TIMEOUT / 'recovery_decision04.md'),
                decision_json=record(TIMEOUT / 'recovery_decision04.json'),
                original_records={})
    configurations = []
    for case in ('h200_32', 'h200_64'):
        expected = decision['cases'][case]
        checked = audit['cases'][case]
        assert checked['files'] == checked['deserialized'] == 143
        assert checked['stored_pair_counts'] == dict(MOE_PERSISTED_PAIR=53, GENERIC_KERNEL_GAP_PAIR=13)
        assert checked['malformed_unmatched_incomplete_pairs'] == 0
        assert all(checked['checks'].values())
        out = ROOT / case
        (out / 'commands02').mkdir(parents=True, exist_ok=False)
        assert not (out / 'normal_init02').exists()
        options = out / 'predictor_options02.json'
        with options.open('xb') as stream:
            stream.write((ORIGIN / case / options.name).read_bytes())
        assert sha(options) == expected['options_sha256_unchanged']
        original_command = ORIGIN / case / 'normal_init02/command.json'
        assert sha(original_command) == expected['original_actual_command_sha256']
        argv = json.loads(original_command.read_text())
        new_argv = list(argv)
        for flag, value in (('--metrics_config_output_dir', str(out / 'normal_init02/metrics')),
                            ('--metrics_config_cache_dir', str(out / 'normal_init02/cache'))):
            new_argv[new_argv.index(flag) + 1] = value
        assert len(argv) == len(new_argv) == 181
        assert [i for i, (a, b) in enumerate(zip(argv, new_argv)) if a != b] == [118, 120]
        command = out / 'commands02/normal_command.json'
        write(command, new_argv)
        assert sha(command) == expected['proposed_output_only_command_sha256']
        index_path = AUDIT / case / 'pkl_sha_index04.json'
        index = json.loads(index_path.read_text())
        assert sha(index_path) == checked['pkl_sha_index_sha256']
        assert len(index) == 143 and sorted(item['name'] for item in index) == checked['candidate_seed_names']
        cache = ORIGIN / case / 'normal_init02/cache'
        assert sorted(p.name for p in cache.glob('*.pkl')) == checked['candidate_seed_names']
        for item in index:
            assert Path(item['original_path']) == cache / item['name']
            assert Path(item['original_path']).stat().st_size == item['bytes']
        pairs_path = AUDIT / case / 'stored_pairs04.json'
        pairs = json.loads(pairs_path.read_text())
        assert Counter(item['classification'] for item in pairs) == checked['stored_pair_counts']
        names = {item['name'] for item in index}
        assert all(item['duration_file'] in names and item['count_file'] in names and not item['failures'] for item in pairs)
        seeds = dict(task_id=pins['task_id'], status='PREPARED', original_root=str(ORIGIN),
                     selected_seed_files=143, selected_seed_bytes=sum(item['bytes'] for item in index),
                     no_relabeling=True, pickle_reads_during_preparation=0, pickle_copies_during_preparation=0,
                     inventory=str(index_path), inventory_sha256=sha(index_path),
                     stored_pairs=str(pairs_path), stored_pairs_sha256=sha(pairs_path),
                     audit=str(AUDIT / 'verification_report04.json'), audit_sha256=pins['audit']['sha256'],
                     primary_accepted_audit=True, acceptance_basis='Explicit primary delegation; not inferred from published names',
                     copies=[dict(source=item['original_path'], destination=str(out / 'normal_init02/cache' / item['name']),
                                  name=item['name'], bytes=item['bytes'], sha256=item['sha256']) for item in index])
        seed_path = out / 'seed_manifest02.json'
        write(seed_path, seeds)
        paths = dict(terminal=ORIGIN / case / 'external_terminal03.json',
                     launch=ORIGIN / case / 'launch_start03.json',
                     state=ORIGIN / case / 'normal_init02/state01.json', command=original_command,
                     source_command=ORIGIN / case / 'commands02/normal_command.json',
                     options=ORIGIN / case / 'predictor_options02.json',
                     fit_calls=ORIGIN / case / 'normal_init02/fit_calls.jsonl',
                     log=ORIGIN / case / 'normal_init02.log')
        pins['original_records'][case] = {key: record(path) for key, path in paths.items()}
        configurations.append(dict(case=case, options=str(options), options_sha256=sha(options),
                                   original_actual_command=record(original_command),
                                   commands=dict(normal_init02=record(command)), argv_length=181,
                                   changed_value_indexes=[118, 120], seed_manifest=str(seed_path),
                                   seed_manifest_sha256=sha(seed_path), selected_seed_files=143,
                                   current_completed_calls=checked['completed_calls'],
                                   original_actual_exit_code=124,
                                   structural_expected_calls=expected['structural_expected_total_calls'],
                                   structural_expected_unique_keys=expected['structural_expected_total_unique_keys']))
    frozen = dict(task_id=pins['task_id'], frozen_at_utc=datetime.now(timezone.utc).isoformat(),
                  root=str(ROOT), original_root=str(ORIGIN),
                  runtime_source=original_frozen['runtime_source'], source_commit=decision['source_commit'],
                  initialized_submodule=decision['submodule_commit'],
                  original_frozen=pins['original_frozen'], original_entry=pins['original_entry'],
                  startup=pins['startup'], accepted_current_audit=pins['audit'],
                  decision=pins['decision'], configurations=configurations,
                  input_mappings=original_frozen['input_mappings'],
                  observer=record(observer), observer_automatic_chain=False,
                  planned_timeout_seconds=7200, planned_RLIMIT_AS_bytes=30 * 1024**3,
                  planned_training_workers=4, planned_BLAS_OMP_threads=1,
                  recovery_launched=False, pickle_copies_during_preparation=0,
                  scope='Prepared normal initializer only; no completion, fit, Simulator, coverage, routing or G/E claim')
    write(ROOT / 'frozen_manifest02.json', frozen)
    pins['frozen'] = record(ROOT / 'frozen_manifest02.json')
    write(ROOT / 'preflight_pins04.json', pins)
    supervisor = TIMEOUT.parent / 'runtime_execution03/start_normal_init03.sh'
    launch = dict(task_id=pins['task_id'], status='PREPARED_NOT_RUN',
                  primary_launch_only=True, initializer_attempts_per_case=1,
                  automatic_observer=False, automatic_retry=False,
                  supervisor=record(supervisor), supervisor_root_substitution_only=True,
                  environment=dict(PYTHONPATH=frozen['runtime_source'], PYTHONDONTWRITEBYTECODE='1',
                                   TMPDIR=str(ROOT), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                                   MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
                                   WANDB_DISABLED='true', VIDUR_DISABLE_WANDB='1'),
                  RLIMIT_AS_bytes=30 * 1024**3, cases={})
    for case in ('h200_32', 'h200_64'):
        launch['cases'][case] = dict(cwd=frozen['runtime_source'],
            shell_command=f"sed 's#{ORIGIN}#{ROOT}#g' {supervisor} | bash -s -- {case}",
            child_argv=['timeout', '7200s', '/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python',
                        '-u', '-B', str(ROOT / 'run_recovery_init01.py'), case])
    write(ROOT / 'launch_commands04.json', launch)
    print(json.dumps(dict(status='PREPARED_NOT_RUN', preflight_pins_sha256=sha(ROOT / 'preflight_pins04.json'),
                         commands={item['case']: item['commands']['normal_init02']['sha256'] for item in configurations},
                         pickle_reads=0, pickle_copies=0, python=sys.version), indent=2))


if __name__ == '__main__':
    main()
