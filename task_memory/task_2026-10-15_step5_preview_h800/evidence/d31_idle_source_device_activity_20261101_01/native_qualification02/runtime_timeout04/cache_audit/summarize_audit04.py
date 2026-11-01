"""Summarize retained evidence without reopening the original cache or records."""
import collections
import hashlib
import json
from pathlib import Path
import re
import resource

resource.setrlimit(resource.RLIMIT_AS, (30 * 1024**3, 30 * 1024**3))
OUT = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_idle_source_device_activity_20261101_01/native_qualification02/runtime_timeout04/cache_audit')
SCRATCH = Path('/data/ycfeng/tmp/d31_11_timeout_20261101_04/cache_audit')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open('xb') as stream:
        stream.write(data)


summary = dict(task_id='D31.11-cold-timeout-cache04', scope='Verified partial cache only; no normal admission or recovery execution', cases={})
manifest = load(OUT / 'records/root/frozen_manifest02.json')
record_index = load(OUT / 'record_sha_index04.json')
summary['record_index_sha256'] = digest((OUT / 'record_sha_index04.json').read_bytes())
summary['original_identity_check'] = load(OUT / 'process_identity_before_capture04.json')
for case in ('h200_32', 'h200_64'):
    report = load(OUT / case / 'cache_report04.json')
    calls = load(OUT / case / 'call_audit04.json')
    markers = load(OUT / case / 'model_markers04.json')
    pairs = load(OUT / case / 'stored_pairs04.json')
    state = load(OUT / 'records/root' / case / 'normal_init02/state01.json')
    rows = [json.loads(line) for line in (OUT / 'records/root' / case / 'normal_init02/fit_calls.jsonl').read_text().splitlines()]
    seed = load(OUT / 'records/root' / case / 'normal_init02/seed_receipt01.json')
    checks, errors = {}, []
    for marker in markers:
        identity = marker['measurement_identity']
        if not isinstance(identity, dict) or not identity:
            errors.append(dict(name=marker['name'], reason='Missing/nonmapping measurement identity'))
            continue
        canonical = json.dumps(identity, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)
        if canonical != marker['measurement_identity_marker']:
            errors.append(dict(name=marker['name'], reason='Noncanonical identity marker'))
        declared_features = identity.get('feature_columns')
        if declared_features is not None:
            if isinstance(declared_features, str):
                declared_features = json.loads(declared_features)
            if declared_features != marker['features']:
                errors.append(dict(name=marker['name'], reason='Identity feature_columns differ from stored features'))
    ko_duration_files = {f"{r['model_name']}_{r['model_hash']}.pkl" for r in rows if r['method'] == 'KERNEL_ONLY' and not r['model_name'].endswith('_kernel_count')}
    paired_files = {p['duration_file'] for p in pairs}
    missing_pairs = sorted(ko_duration_files - paired_files)
    if missing_pairs:
        errors.append(dict(reason='KERNEL_ONLY duration without count sibling', files=missing_pairs))
    log = (OUT / 'records/root' / case / 'normal_init02.log').read_text()
    final_objects = []
    for match in re.finditer(r'^\{', log, flags=re.MULTILINE):
        try:
            obj, _ = json.JSONDecoder().raw_decode(log[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and {'case', 'status', 'normal_initialization_complete', 'completed_fit_calls'} <= obj.keys():
            final_objects.append(obj)
    frozen = next(c for c in manifest['configurations'] if c['case'] == case)
    checks.update(entry_sha_matches_retained_script=digest((OUT / 'records/root/run_recovery_init01.py').read_bytes()) == state['entry_sha256'],
                  recorded_options_sha_matches_frozen=state['options_sha256'] == frozen['options_sha256'],
                  recorded_source_command_sha_matches_frozen=state['source_command_sha256'] == frozen['commands']['normal_init02']['sha256'],
                  all_measurement_identities_valid=not errors, completed_count_pairs_all_adjacent=not calls['malformed_records'],
                  all_KO_duration_files_have_count_sibling=not missing_pairs, zero_external_seed_files=seed['copied_files'] == state['seeded_model_files'] == 0,
                  command_matches_frozen=calls['command_matches_frozen'], command_sha_matches_state=calls['command_sha_matches_state'],
                  launch_log_matches_terminal=calls['external_launch_log_matches'], terminal_launch_identity_matches=calls['terminal_launch_identity_matches'],
                  completed_call_counter_matches=calls['completed_row_counter_matches'])
    absent_count = sum(p['classification'] == 'GENERIC_KERNEL_GAP_PAIR' and not p['duration_attached_count_present'] for p in pairs)
    if errors or not all(checks.values()):
        report['partial_cache_verdict'] = 'FAIL'
    summary['cases'][case] = dict(normal_admission='TIMED_OUT', partial_cache_verdict=report['partial_cache_verdict'],
        actual_exit_code=calls['terminal']['actual_exit_code'], external_finished_at_utc=calls['terminal']['finished_at_utc'],
        native_status=state['status'], normal_initialization_complete=state['normal_initialization_complete'], registered_roles=state.get('registered_roles'),
        completed_calls=calls['completed_rows'], create_calls=calls['call_counts'].get('create', 0), reuse_calls=calls['call_counts'].get('reuse', 0), external_seed_calls=calls['call_counts'].get('external_seed', 0),
        by_cluster_method=calls['counts_by_cluster_method'], files=report['files'], bytes=report['total_bytes'], deserialized=report['deserialized'],
        count_call_rows=len(calls['count_pairs']), unique_stored_pairs=report['unique_stored_pairs'], stored_pair_counts=report['stored_pair_counts'],
        generic_pair_time_attachments_absent_expected=absent_count, unique_CUDA_EVENT_files=sum(m['measurement_identity']['measurement_type'] == 'CUDA_EVENT' for m in markers),
        unique_KERNEL_ONLY_files=sum(m['measurement_identity']['measurement_type'] == 'KERNEL_ONLY' for m in markers),
        malformed_unmatched_incomplete_pairs=len(calls['malformed_records']) + len(report['stored_pair_failures']) + len(errors),
        pkl_sha_index_sha256=digest((OUT / case / 'pkl_sha_index04.json').read_bytes()), checks=checks, additional_identity_errors=errors,
        initializer_final_json_objects=final_objects, active_fit_present='active_fit' in state, uncompleted_creation_calls=report['uncompleted_creation_calls'],
        model_lock_files=sum(f['kind'] == 'model_lock' for f in report['non_pkl_files']),
        lock_total_bytes=sum(f['bytes'] for f in report['non_pkl_files'] if f['kind'] == 'model_lock'),
        partial_tmp_or_joblib_files=[f for f in report['non_pkl_files'] if f['kind'] != 'model_lock'],
        candidate_seed_name_index=f'{case}/pkl_sha_index04.json', candidate_seed_names=report['candidate_seed_names'])
summary['partial_cache_verdict'] = 'PASS' if all(c['partial_cache_verdict'] == 'PASS' for c in summary['cases'].values()) else 'FAIL'
summary['limits'] = [
    'PASS verifies the currently published partial cache metadata, not normal initialization, numerical accuracy, Simulator, coverage, routing, G/E or publication.',
    'No raw dataframe, source data hash or model hash was recomputed; frozen entry/options/source assertions are retained/trusted as requested.',
    'Completed rows lack the full requested measurement identity. All stored identities are canonical/nonempty, match method and any declared feature columns, and agree within pairs; full requested-identity recomputation was intentionally not attempted.',
    'MoE duration/count exact-key parity runs after both fit and cache-hit returns in the shared trainer; COMPLETE is absent here. Stored current MoE pairs were checked explicitly.',
    'All actual candidate seed names are listed without any pickle copy, rename, fitting or recovery execution. Recovery policy remains with the primary agent.',
]
write(OUT / 'verification_report04.json', (json.dumps(summary, indent=2, sort_keys=True) + '\n').encode())
for name in ('run_audit04.sh', 'summarize_audit04.py', 'capture04.log', 'h200_32_metadata04.log', 'h200_64_metadata04.log'):
    write(OUT / name, (SCRATCH / name).read_bytes())
write(OUT / 'actual_candidate_seed_names04.json', (json.dumps({c: s['candidate_seed_names'] for c, s in summary['cases'].items()}, indent=2) + '\n').encode())
print(json.dumps(dict(task_id=summary['task_id'], partial_cache_verdict=summary['partial_cache_verdict'],
                     cases={c: {k: s[k] for k in ('files', 'completed_calls', 'create_calls', 'reuse_calls', 'pkl_sha_index_sha256', 'model_lock_files', 'generic_pair_time_attachments_absent_expected', 'malformed_unmatched_incomplete_pairs')} for c, s in summary['cases'].items()}), indent=2))
