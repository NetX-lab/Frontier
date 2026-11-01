"""Retain terminal records and inspect only the exited cold-run cache metadata."""
from __future__ import annotations

import collections
from datetime import datetime, timezone
import gc
import hashlib
import io
import json
import math
import os
from pathlib import Path
import pickle
import resource
import stat
import subprocess
import sys
import traceback

LIMIT = 30 * 1024**3
resource.setrlimit(resource.RLIMIT_AS, (LIMIT, LIMIT))
ROOT = Path('/data/ycfeng/tmp/d31_11_runtime_integration_20261101_01')
REPO = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-11a-verify')
EXECUTION = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_idle_source_device_activity_20261101_01/native_qualification02/runtime_execution03')
OUT = EXECUTION.parent / 'runtime_timeout04/cache_audit'
TASK = 'D31.11-cold-timeout-cache04'
CASES = ('h200_32', 'h200_64')


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def read_copy(relative):
    return (OUT / 'records' / relative).read_bytes()


def original_processes(telemetry):
    rows = []
    groups = set()
    for case in telemetry['cases']:
        groups.update(case['launch'][kind]['pid'] for kind in ('supervisor', 'timeout'))
        for original in case['process_tree']:
            row = dict(case=case['case'], pid=original['pid'], original_start_ticks=original['start_ticks'])
            try:
                tail = Path(f"/proc/{original['pid']}/stat").read_text().rsplit(')', 1)[1].split()
            except FileNotFoundError:
                row.update(disposition='ABSENT', same_identity_live=False)
            else:
                ticks = int(tail[19])
                row.update(observed_start_ticks=ticks, same_identity_live=ticks == original['start_ticks'],
                           disposition='SAME_IDENTITY_LIVE' if ticks == original['start_ticks'] else 'PID_REUSED')
            rows.append(row)
    group_members = []
    for item in Path('/proc').iterdir():
        if not item.name.isdecimal():
            continue
        try:
            tail = (item / 'stat').read_text().rsplit(')', 1)[1].split()
        except (FileNotFoundError, ProcessLookupError):
            continue
        if int(tail[2]) in groups:
            group_members.append(dict(pid=int(item.name), process_group=int(tail[2]), start_ticks=int(tail[19])))
    return dict(recorded_at_utc=now(), original_processes=rows, recorded_process_groups=sorted(groups),
                group_members=group_members, safe_to_inspect=not any(r['same_identity_live'] for r in rows) and not group_members)


def filename(row):
    return f"{row['model_name']}_{row['model_hash']}.pkl"


def call_analysis(case, state, calls):
    counts = collections.Counter()
    by_key = collections.defaultdict(lambda: collections.Counter())
    by_family = collections.defaultdict(lambda: collections.Counter())
    pairs, malformed = [], []
    for number, row in enumerate(calls, 1):
        kind = 'external_seed' if row['from_seed_cache'] else ('create' if row['estimator_creations_during_call'] else 'reuse')
        counts[kind] += 1
        by_key[filename(row)][kind] += 1
        by_key[filename(row)]['calls'] += 1
        by_family[f"{row['cluster']}/{row['method']}"][kind] += 1
        by_family[f"{row['cluster']}/{row['method']}"]['calls'] += 1
        if row['estimator_creations_during_call'] not in (0, 1):
            malformed.append(dict(line=number, reason='unexpected estimator creation count'))
        if row['model_name'].endswith('_kernel_count'):
            previous = calls[number - 2] if number > 1 else None
            valid = (previous is not None and previous['model_name'] == row['model_name'][:-13]
                     and previous['cluster'] == row['cluster'] and previous['input_file'] == row['input_file']
                     and previous['method'] == row['method'] and previous['features'] == row['features']
                     and row['target'].endswith('.kernel_count') and not previous['target'].endswith('.kernel_count'))
            pair = dict(duration_line=number - 1, count_line=number, count_file=filename(row), valid=valid)
            if previous:
                pair['duration_file'] = filename(previous)
            pairs.append(pair)
            if not valid:
                malformed.append(dict(line=number, reason='nonadjacent or inconsistent duration/count pair'))
    result = dict(case=case, completed_rows=len(calls), call_counts=dict(counts),
                  counts_by_cluster_method={k: dict(v) for k, v in sorted(by_family.items())},
                  counts_by_filename={k: dict(v) for k, v in sorted(by_key.items())},
                  count_pairs=pairs, malformed_records=malformed,
                  unique_recorded_filenames=len(by_key), active_fit=state.get('active_fit'),
                  state_counters={k: state.get(k) for k in ('completed_fit_calls', 'estimator_fits_started', 'missing_key_fit_calls', 'seeded_cache_load_calls', 'seeded_keys_refit')})
    result['completed_row_counter_matches'] = len(calls) == state['completed_fit_calls']
    result['started_minus_completed_creation_calls'] = state['estimator_fits_started'] - counts['create']
    return result


def capture():
    telemetry_bytes = (EXECUTION / 'startup_telemetry03.json').read_bytes()
    telemetry = json.loads(telemetry_bytes)
    identity = original_processes(telemetry)
    save(OUT / 'process_identity_before_capture04.json', identity)
    if not identity['safe_to_inspect']:
        raise RuntimeError('An original PID/start identity or recorded process group is live; stop inspection')
    sources = [
        ('execution/startup_telemetry03.json', EXECUTION / 'startup_telemetry03.json', telemetry_bytes),
        ('execution/acceptance_readiness04.md', EXECUTION / 'acceptance_readiness04.md', None),
        ('execution/start_normal_init03.sh', EXECUTION / 'start_normal_init03.sh', None),
        ('root/run_recovery_init01.py', ROOT / 'run_recovery_init01.py', None),
        ('root/frozen_manifest02.json', ROOT / 'frozen_manifest02.json', None),
        ('audit/audit_partial_cache04.py', Path(__file__).resolve(), None),
    ]
    for case in CASES:
        for rel in ('external_terminal03.json', 'launch_start03.json', 'launch03.log', 'normal_init02.log',
                    'normal_init02/state01.json', 'normal_init02/fit_calls.jsonl', 'normal_init02/command.json',
                    'normal_init02/seed_receipt01.json', 'commands02/normal_command.json', 'normal_init02/exception.txt'):
            sources.append((f'root/{case}/{rel}', ROOT / case / rel, None))
    index = []
    for relative, source, preloaded in sources:
        if not source.exists():
            index.append(dict(source=str(source), relative_copy=relative, present=False))
            continue
        info = source.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > 16 * 1024**2:
            raise RuntimeError(f'Not a bounded regular small record: {source} ({info.st_size} bytes)')
        data = source.read_bytes() if preloaded is None else preloaded
        destination = OUT / 'records' / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('xb') as stream:
            stream.write(data)
        index.append(dict(source=str(source), relative_copy=relative, present=True, bytes=len(data), sha256=sha(data)))
    save(OUT / 'record_sha_index04.json', index)
    summaries = []
    for case in CASES:
        terminal = json.loads(read_copy(f'root/{case}/external_terminal03.json'))
        launch = json.loads(read_copy(f'root/{case}/launch_start03.json'))
        state = json.loads(read_copy(f'root/{case}/normal_init02/state01.json'))
        calls = [json.loads(line) for line in read_copy(f'root/{case}/normal_init02/fit_calls.jsonl').splitlines()]
        analysis = call_analysis(case, state, calls)
        analysis.update(terminal=terminal, native_status=state['status'], normal_initialization_complete=state['normal_initialization_complete'],
                        normal_admission='TIMED_OUT' if terminal['actual_exit_code'] == 124 else 'FAILED',
                        external_launch_log_matches=json.loads(read_copy(f'root/{case}/launch03.log')) == terminal,
                        terminal_launch_identity_matches=terminal['supervisor_pid'] == launch['supervisor']['pid'] and terminal['timeout_pid'] == launch['timeout']['pid'],
                        address_space_limit_bytes=launch['address_space_limit_bytes'],
                        registered_roles=state.get('registered_roles'), roles=state.get('roles'),
                        command_matches_frozen=json.loads(read_copy(f'root/{case}/normal_init02/command.json')) == json.loads(read_copy(f'root/{case}/commands02/normal_command.json')),
                        command_sha_matches_state=sha(read_copy(f'root/{case}/normal_init02/command.json')) == state['command_sha256'],
                        initializer_final_json_present=False,
                        original_exception_present=(OUT / 'records/root' / case / 'normal_init02/exception.txt').exists())
        summaries.append(analysis)
        save(OUT / case / 'call_audit04.json', analysis)
    print(json.dumps(dict(task_id=TASK, phase='capture', original_pids=len(identity['original_processes']),
                          process_groups_empty=not identity['group_members'], small_records_copied=sum(r['present'] for r in index),
                          cases=[{k: s[k] for k in ('case', 'completed_rows', 'call_counts', 'unique_recorded_filenames', 'normal_admission', 'started_minus_completed_creation_calls')} for s in summaries]), indent=2))


def plain(value):
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if hasattr(value, 'item'):
        return value.item()
    raise TypeError(f'Unsupported metadata value type: {type(value)}')


def model_metadata(model):
    fields = vars(model)
    identity_marker = fields.get('_frontier_measurement_identity')
    identity = json.loads(identity_marker) if identity_marker is not None else None
    lookup = fields.get('_frontier_exact_lookup')
    exact_keys = sorted([list(map(float, key)) for key in lookup]) if isinstance(lookup, dict) else None
    support = fields.get('_frontier_moe_curve_support')
    physical = fields.get('_frontier_moe_physical_rows')
    return dict(class_name=f'{type(model).__module__}.{type(model).__qualname__}',
                model_hash=fields.get('_frontier_model_hash'), features=plain(fields.get('_frontier_feature_names')),
                target=fields.get('_frontier_target_col'), cache_model_name=fields.get('_frontier_cache_model_name'),
                measurement_identity=identity, measurement_identity_marker=identity_marker,
                layer_cache_identity=fields.get('_frontier_layer_cache_identity'),
                exact_keys=exact_keys, exact_key_count=len(lookup) if isinstance(lookup, dict) else None,
                exact_lookup_is_mapping=isinstance(lookup, dict),
                exact_lookup_values_finite=all(math.isfinite(float(v)) for v in lookup.values()) if isinstance(lookup, dict) else None,
                curve_support=(dict(class_name=f'{type(support).__module__}.{type(support).__qualname__}',
                                    model_hash=vars(support).get('model_hash'), measurement_identity=vars(support).get('measurement_identity'),
                                    gathered_width=plain(vars(support).get('gathered_width')), source_local=plain(vars(support).get('source_local')))
                               if support is not None else None),
                physical_row_metadata_present=physical is not None,
                physical_row_metadata_count=len(physical) if physical is not None else None,
                attached_count_present='_frontier_kernel_count_model' in fields,
                frontier_attribute_names=sorted(k for k in fields if k.startswith('_frontier_')))


def metadata(case):
    telemetry = json.loads(read_copy('execution/startup_telemetry03.json'))
    identity = original_processes(telemetry)
    save(OUT / case / 'process_identity_before_metadata04.json', identity)
    if not identity['safe_to_inspect']:
        raise RuntimeError('Original process identity/group still live; no pickle read allowed')
    calls = [json.loads(line) for line in read_copy(f'root/{case}/normal_init02/fit_calls.jsonl').splitlines()]
    call_audit = json.loads((OUT / case / 'call_audit04.json').read_bytes())
    by_file = collections.defaultdict(list)
    for number, row in enumerate(calls, 1):
        by_file[filename(row)].append((number, row))
    cache = ROOT / case / 'normal_init02/cache'
    files = sorted(cache.glob('*.pkl'))
    index, markers, failures = [], [], []
    for path in files:
        item = dict(name=path.name, original_path=str(path), bytes=path.lstat().st_size)
        try:
            if not stat.S_ISREG(path.lstat().st_mode):
                raise ValueError('Published pickle is not a regular file')
            raw = path.read_bytes()
            item['sha256'] = sha(raw)
            stream = io.BytesIO(raw)
            model = pickle.load(stream)
            if stream.read(1):
                raise ValueError('Trailing bytes after pickle object')
            meta = model_metadata(model)
            meta.update(name=path.name, completed_record_lines=[n for n, _ in by_file[path.name]], failures=[])
            for number, row in by_file[path.name]:
                for attribute, expected in (('model_hash', row['model_hash']), ('features', row['features']), ('target', row['target'])):
                    if meta[attribute] != expected:
                        meta['failures'].append(dict(line=number, field=attribute, recorded=expected, stored=meta[attribute]))
                identity_fields = meta['measurement_identity'] or {}
                if 'measurement_type' in identity_fields and identity_fields['measurement_type'] != row['method']:
                    meta['failures'].append(dict(line=number, field='measurement_type', recorded=row['method'], stored=identity_fields['measurement_type']))
                if 'cluster_type' in identity_fields and identity_fields['cluster_type'] != row['cluster']:
                    meta['failures'].append(dict(line=number, field='cluster_type', recorded=row['cluster'], stored=identity_fields['cluster_type']))
                if meta['cache_model_name'] is not None and meta['cache_model_name'] != row['model_name']:
                    meta['failures'].append(dict(line=number, field='cache_model_name', recorded=row['model_name'], stored=meta['cache_model_name']))
            if not by_file[path.name]:
                meta['failures'].append(dict(reason='No completed row for published file'))
            if meta['model_hash'] is None or not path.name.endswith(f"_{meta['model_hash']}.pkl"):
                meta['failures'].append(dict(reason='Filename/hash correspondence failed'))
            if not meta['features'] or not meta['target'] or not meta['exact_lookup_is_mapping'] or not meta['exact_lookup_values_finite']:
                meta['failures'].append(dict(reason='Missing or malformed feature/target/exact lookup markers'))
            count = vars(model).get('_frontier_kernel_count_model')
            if count is not None:
                meta['attached_count'] = model_metadata(count)
                meta['attached_count_operator_name'] = vars(count).get('_frontier_operator_name')
            markers.append(meta)
            if meta['failures']:
                failures.append(dict(name=path.name, errors=meta['failures']))
            del model, raw, stream
            gc.collect()
        except Exception as error:
            failure = dict(name=path.name, error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
            failures.append(failure)
            print(json.dumps(failure), flush=True)
        index.append(item)
    save(OUT / case / 'pkl_sha_index04.json', index)
    save(OUT / case / 'model_markers04.json', markers)
    by_meta = {m['name']: m for m in markers}
    unique_pairs = {(p['duration_file'], p['count_file']) for p in call_audit['count_pairs'] if p['valid']}
    pair_rows = []
    for duration_name, count_name in sorted(unique_pairs):
        duration, count = by_meta.get(duration_name), by_meta.get(count_name)
        row = dict(duration_file=duration_name, count_file=count_name, failures=[])
        if duration is None or count is None:
            row.update(classification='INCOMPLETE_STORED_PAIR')
            row['failures'].append('One or both stored models missing/unreadable')
        else:
            row['classification'] = 'MOE_PERSISTED_PAIR' if duration_name.startswith('moe_') else 'GENERIC_KERNEL_GAP_PAIR'
            for field in ('features', 'measurement_identity', 'exact_keys'):
                row[field + '_equal'] = duration[field] == count[field]
                if duration[field] != count[field]:
                    row['failures'].append(field + ' differ')
            row['targets_distinct'] = duration['target'] != count['target'] and count['target'].endswith('.kernel_count')
            if not row['targets_distinct']:
                row['failures'].append('Invalid duration/count target distinction')
            row['duration_attached_count_present'] = duration['attached_count_present']
            if row['classification'] == 'MOE_PERSISTED_PAIR':
                attached = duration.get('attached_count')
                if attached is None:
                    row['failures'].append('MoE duration lacks persisted attached count model')
                else:
                    row['attached_count_matches_standalone'] = all(attached[field] == count[field] for field in ('model_hash', 'features', 'target', 'measurement_identity', 'exact_keys'))
                    if not row['attached_count_matches_standalone']:
                        row['failures'].append('Attached count markers differ from standalone count file')
            else:
                row['attachment_interpretation'] = 'Generic kernel_gap attaches after the time pickle is stored; absent attachment is expected, not corruption'
        pair_rows.append(row)
    completed_names = set(by_file)
    actual_names = {i['name'] for i in index}
    leftovers = []
    for base in (cache, ROOT / case / 'normal_init02/joblib'):
        for path in sorted(base.rglob('*')):
            if path.is_dir() or path in files:
                continue
            info = path.lstat()
            leftovers.append(dict(path=str(path), bytes=info.st_size, mode=oct(info.st_mode),
                                  kind='model_lock' if path.name.endswith('_model_lock.file') else 'partial_or_other_file'))
    errors = [p for p in pair_rows if p['failures']]
    result = dict(task_id=TASK, case=case, inspected_at_utc=now(), normal_admission=call_audit['normal_admission'],
                  partial_cache_verdict='PASS' if not failures and not errors and actual_names == completed_names and not call_audit['malformed_records'] else 'FAIL',
                  files=len(index), total_bytes=sum(i['bytes'] for i in index), deserialized=len(markers),
                  all_file_sha_recorded=all('sha256' in i for i in index), completed_unique_filenames=len(completed_names),
                  completed_rows_without_published_file=sorted(completed_names - actual_names),
                  published_files_without_completed_row=sorted(actual_names - completed_names),
                  marker_failures=failures, stored_pair_failures=errors, unique_stored_pairs=len(pair_rows),
                  stored_pair_counts=dict(collections.Counter(p['classification'] for p in pair_rows)),
                  pending_active_fit=call_audit['active_fit'], uncompleted_creation_calls=call_audit['started_minus_completed_creation_calls'],
                  non_pkl_files=leftovers, candidate_seed_names=sorted(actual_names - {f['name'] for f in failures}),
                  candidate_seed_names_are_not_copy_authorization=True,
                  environment=dict(python=sys.version, executable=sys.executable, cwd=str(Path.cwd()), PYTHONPATH=os.getenv('PYTHONPATH'),
                                   RLIMIT_AS=list(resource.getrlimit(resource.RLIMIT_AS))),
                  restrictions=dict(fit=False, predict=False, manager_instantiated=False, source_cache_written=False, pkl_copied=False, network=False, gpu=False),
                  identity_limit='Completed rows do not store requested measurement identity or raw df hash. Pair identities and method/cluster fields are checked where present; recorded frozen launch/options/source assertions are trusted, not recomputed.')
    save(OUT / case / 'stored_pairs04.json', pair_rows)
    save(OUT / case / 'cache_report04.json', result)
    print(json.dumps({k: result[k] for k in ('task_id', 'case', 'normal_admission', 'partial_cache_verdict', 'files', 'total_bytes', 'deserialized',
                                           'unique_stored_pairs', 'stored_pair_counts', 'completed_rows_without_published_file', 'published_files_without_completed_row',
                                           'uncompleted_creation_calls')}, indent=2), flush=True)
    if failures or errors:
        print(json.dumps(dict(marker_failures=failures, stored_pair_failures=errors), indent=2), flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['capture']:
        capture()
    elif len(sys.argv) == 3 and sys.argv[1] == 'metadata' and sys.argv[2] in CASES:
        metadata(sys.argv[2])
    else:
        raise SystemExit('Usage: audit_partial_cache04.py capture | metadata h200_32 | metadata h200_64')
