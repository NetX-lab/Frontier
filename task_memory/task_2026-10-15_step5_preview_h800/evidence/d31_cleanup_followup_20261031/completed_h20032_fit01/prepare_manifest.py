"""Record the completed H20032 CSV allowlist without modifying source files."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import platform
import stat
import sys


OUT = Path(__file__).resolve().parent
REPO = Path('/data/ycfeng/Frontier/.worktrees/step5-preview')
TASK = REPO / 'task_memory/task_2026-10-15_step5_preview_h800'
ORIGINAL = Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01')
RUN = ORIGINAL / 'results/item2b_h20032_decode_kernel_only_20261030_01'
ROOT = RUN / 'analysis01/KERNEL_ONLY'
SUPPORT = Path('/data/ycfeng/tmp/d31_decode_support_20261031_01')
INDEX = SUPPORT / 'h200_32/model_index'
PRIOR = Path('/data/ycfeng/tmp/d31_cleanup_20261031_151432_900566')


def now():
    return datetime.now(timezone.utc).isoformat()


def load(filename):
    return json.loads(filename.read_text())


def save(name, value):
    with (OUT / name).open('x') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def metadata(filename):
    value = filename.lstat()
    return dict(path=str(filename), device=value.st_dev, inode=value.st_ino,
                size=value.st_size, allocated_bytes=value.st_blocks * 512,
                mtime_ns=value.st_mtime_ns, ctime_ns=value.st_ctime_ns,
                mode=value.st_mode, links=value.st_nlink,
                uid=value.st_uid, gid=value.st_gid)


def fingerprint(filename):
    value = metadata(filename)
    assert value['size'] < 16 * 1024 * 1024
    value['sha256'] = hashlib.sha256(filename.read_bytes()).hexdigest()
    return value


def unchanged(value):
    current = metadata(Path(value['path']))
    assert all(current[key] == value[key] for key in current), value['path']


def part_key(part):
    return part['method'], part['operator'], part['model_hash']


started = now()
before = load(OUT / 'lstat_before.json')
receipt = load(RUN / 'collection.json')
assert receipt['status'] == 'ANALYSIS_COMPLETE'
assert receipt['analysis_exit_code'] == 0
assert receipt['analysis_finished_at_utc'] == '2026-10-31T08:04:20.771281+00:00'
assert receipt['creator'] == 'i-fengyicheng'
assert receipt['platform_status']['phase'] == 'Succeeded'
summary_path = Path(receipt['analysis_summary'])
assert summary_path == RUN / 'analysis01/summary.json'
summary = load(summary_path)
parts = summary['partitions']
assert len(parts) == 63 and all(part['fitted'] for part in parts)
assert all(part['method'] == 'KERNEL_ONLY' for part in parts)
assert load(ROOT / 'partitions.json') == parts
expected = [ROOT / f'admitted_{index:02d}_{part["operator"]}.csv'
            for index, part in enumerate(parts, 1)]
assert sorted(ROOT.glob('admitted_*.csv')) == expected
assert [row['path'] for row in before['files']] == [str(p) for p in expected]
assert len({(row['device'], row['inode']) for row in before['files']}) == 63
for directory in (ROOT, *ROOT.parents):
    assert stat.S_ISDIR(directory.lstat().st_mode), str(directory)

# Join the existing deletion journals in memory, without visiting deleted paths.
old_index_path = PRIOR / 'prior_deletions.json'
old_index = load(old_index_path)
deletion_sources = []
deleted = set()
for name in old_index['source_ledgers']:
    filename = Path(name)
    records = [json.loads(line) for line in filename.read_text().splitlines() if line]
    if filename.name == 'followup02_receipt.jsonl':
        selection = next(row for row in records if row['record'] == 'selection')
        batch = [selection['candidates'][row['selection_index']]['path']
                 for row in records if row['record'] == 'deleted']
    else:
        batch = [row['path'] for row in records]
    assert len(batch) == len(set(batch)) and not deleted.intersection(batch)
    deleted.update(batch)
    deletion_sources.append(dict(**fingerprint(filename), deleted_count=len(batch)))
assert len(deleted) == 576 and deleted == set(old_index['excluded_paths'])
latest_journal = TASK / 'evidence/d31_cleanup_followup_20261031/historical_tests01/deleted_files.jsonl'
last_batch = [json.loads(line)['path'] for line in latest_journal.read_text().splitlines() if line]
assert len(last_batch) == len(set(last_batch)) == 12
assert not deleted.intersection(last_batch)
deleted.update(last_batch)
deletion_sources.append(dict(**fingerprint(latest_journal), deleted_count=len(last_batch)))
assert len(deleted) == 588 and not deleted.intersection(str(p) for p in expected)

# Preserve all prior protections except the exact consideration scope authorized now.
protection_path = PRIOR / 'protected_before.json'
protections = load(protection_path)
overlaps = []
for row in protections:
    if any(p.is_relative_to(row['path']) for p in expected):
        overlaps.append(row)
assert [row['path'] for row in overlaps] == [str(ORIGINAL)]
assert metadata(ORIGINAL)['device'] == overlaps[0]['device']
assert metadata(ORIGINAL)['inode'] == overlaps[0]['inode']

analysis_source = ORIGINAL / 'moe_curve_analysis01.py'
coverage_source = SUPPORT / 'moe_curve_coverage01.py'
source_files = [fingerprint(p) for p in (
    REPO / 'tests/integration/step5_pd/moe_curve_analysis.py', analysis_source,
    REPO / 'tests/integration/step5_pd/moe_curve_coverage.py', coverage_source,
    SUPPORT / 'continue_support02.py')]
assert source_files[0]['sha256'] == source_files[1]['sha256'] == receipt['source_entry_sha256']
assert source_files[2]['sha256'] == source_files[3]['sha256']
actual_repo = Path(receipt['analysis_cwd'])
for relative in (
        'frontier/execution_time_predictor/prediction_family_trainers.py',
        'frontier/execution_time_predictor/prediction_model_registry.py',
        'frontier/execution_time_predictor/moe_operator_curves.py',
        'frontier/execution_time_predictor/cache_io.py'):
    left, right = fingerprint(REPO / relative), fingerprint(actual_repo / relative)
    assert left['sha256'] == right['sha256']
    source_files.extend((left, right))

consumer_receipt_path = SUPPORT / 'h200_32/command_receipt.json'
consumer_receipt = load(consumer_receipt_path)
consumer_sources = load(SUPPORT / 'h200_32/model_sources.json')
index_summary = load(INDEX / 'summary.json')
indexed_parts = {part_key(p): p for p in index_summary['partitions']}
assert all(indexed_parts[part_key(part)] == part for part in parts)
assert consumer_receipt['entry_sha256'] == source_files[3]['sha256']
for option in ('--analysis-dir', '--cache-root'):
    assert consumer_receipt['command'][consumer_receipt['command'].index(option) + 1] == str(INDEX)
summary_fingerprint = fingerprint(summary_path)
selected_source = next(row for row in consumer_sources['sources'] if row['run_id'] == receipt['run_id'])
assert selected_source['summary'] == str(summary_path)
assert selected_source['sha256'] == summary_fingerprint['sha256']

reproduction_inputs = []
for row in receipt['files']:
    value = metadata(Path(row['path']))
    assert value['size'] == row['bytes']
    assert summary['input_csv_sha256'][row['path']] == row['sha256']
    value.update(role='Original raw native measurement CSV; protected',
                 recorded_sha256=row['sha256'], recorded_rows=row['rows'],
                 recorded_cloud_path=row['cloud_path'],
                 checksum_evidence='Original collection and completed analysis agree; not recomputed in this preparation')
    reproduction_inputs.append(value)
for option, role in (('--train-inputs', 'Frozen training input inventory'),
                     ('--heldout-inputs', 'Frozen evaluation-only input inventory'),
                     ('--predictor-options', 'Original predictor options')):
    filename = Path(receipt['analysis_command'][receipt['analysis_command'].index(option) + 1])
    reproduction_inputs.append(dict(**fingerprint(filename), role=role + '; protected'))
reproduction_inputs.append(dict(**fingerprint(RUN / 'analysis01/predictor_config.json'),
                               role='Resolved predictor configuration; protected'))

protected_files = [fingerprint(RUN / 'collection.json'), summary_fingerprint,
                   fingerprint(ROOT / 'partitions.json'),
                   fingerprint(INDEX / 'summary.json'),
                   fingerprint(SUPPORT / 'h200_32/model_sources.json')]
protected_files.extend(reproduction_inputs)
protected_files.extend(source_files)
candidates = []
for number, (filename, part, first) in enumerate(zip(expected, parts, before['files']), 1):
    value = metadata(filename)
    assert value == first
    assert stat.S_ISREG(value['mode']) and value['links'] == 1
    assert value['size'] > 0 and value['allocated_bytes'] > 0
    assert value['mtime_ns'] <= int(datetime.fromisoformat(receipt['analysis_finished_at_utc']).timestamp() * 1e9)
    cache = ROOT / 'cache' / f'{part["operator"]}_{part["model_hash"]}.pkl'
    link = INDEX / 'KERNEL_ONLY/cache' / cache.name
    cache_record, link_record = metadata(cache), metadata(link)
    assert stat.S_ISREG(cache_record['mode']) and cache_record['size'] > 0
    assert stat.S_ISLNK(link_record['mode']) and link.readlink() == cache
    assert (link.stat().st_dev, link.stat().st_ino) == (cache_record['device'], cache_record['inode'])
    assert (cache_record['device'], cache_record['inode']) != (value['device'], value['inode'])
    protected_files.extend((cache_record, dict(**link_record, target=str(cache))))
    value.update(mtime_utc=datetime.fromtimestamp(value['mtime_ns'] / 1e9, timezone.utc).isoformat(),
                 partition_number=number, operator=part['operator'], method=part['method'],
                 model_hash=part['model_hash'], admitted_train_rows=part['admitted_train_rows'],
                 moe_layer_ids=part['moe_layer_ids'], gathered_physical_rows=part['gathered_physical_rows'],
                 role='Quality-filtered training CSV for one completed original H20032 DECODE fit partition',
                 reason='Original fit completed successfully; held-out evaluation finished; sole identified support consumer loads the separately retained fitted PKL via its model index and never reads this CSV',
                 partition_receipt=str(summary_path) + f'#/partitions/{number - 1}',
                 protected_model_path=str(cache), protected_consumer_link=str(link),
                 reproduction_inputs=[row['path'] for row in reproduction_inputs],
                 reproduction_script=str(analysis_source),
                 prior_deleted_path_overlap=False)
    candidates.append(value)

assert len(candidates) == 63
assert sorted(ROOT.glob('admitted_*.csv')) == expected
for row in candidates:
    unchanged(row)
for row in protected_files:
    unchanged(row)
assert load(RUN / 'collection.json') == receipt
final_at = now()
elapsed = (datetime.fromisoformat(final_at) - datetime.fromisoformat(before['timestamp_utc'])).total_seconds()
assert elapsed > 0
logical = sum(row['size'] for row in candidates)
allocated = sum(row['allocated_bytes'] for row in candidates)

save('completion_receipt.json', receipt)
save('prior_deletion_exclusion.json', dict(
    source_ledgers=deletion_sources, union_count=len(deleted), excluded_paths=sorted(deleted),
    candidate_overlap=[], candidate_overlap_count=0, deleted_paths_statted=False,
    initial_576_index=fingerprint(old_index_path)))
save('consumer_evidence.json', dict(
    observed_at_utc=final_at, command_receipt_path=str(consumer_receipt_path),
    command_receipt=consumer_receipt, model_sources=consumer_sources,
    completed_decode_summary=summary_fingerprint,
    total_index_partitions=len(index_summary['partitions']),
    matched_decode_partitions=63, verified_exact_decode_model_symlinks=63,
    source_files=source_files, protected_file_records=protected_files,
    no_admitted_csv_use='Source dataflow: continuation consumes completed summary and cache PKLs; coverage unpickles model_index PKLs and registers in-memory models. The cache registry path does not re-open training CSVs.',
    scope_limit='No global process scan, pickle deserialization, coverage query, or model-content verification. The sole-consumer assertion is supplied by the main-agent follow-up.'))
manifest = dict(
    status='PREPARED_FOR_MAIN_AGENT_REVIEW', prepared_at_utc=final_at,
    preparation_started_at_utc=started, exact_scope_root=str(ROOT),
    candidate_count=63, candidate_logical_bytes=logical,
    candidate_allocated_bytes=allocated, potential_reclaim_bytes=allocated,
    potential_reclaim_gib=allocated / 2**30, candidates=candidates,
    deletion_executed=False, deleted_files=0, execution_authorized_by_this_manifest=False,
    authority=dict(
        source='Main-agent follow-up in the current user message',
        exact_scope_decision='Parent narrows the prior blanket protection for consideration to exactly these now-completed H20032 admitted_*.csv intermediates, based on existing explicit user authorization to remove unused task test files.',
        remaining_protection='All other original-root contents remain protected, especially raw CSVs, .pkl, native stage, summaries and every H20064 file.',
        preparation_only='Prepare a FRESH exact manifest after confirming original H20032 completion, but do not delete yet.',
        historical_exclusion=str(OUT.parent / 'candidate_manifest.json'),
        original_protection=fingerprint(protection_path),
        historical_ancestor_exception=overlaps,
        nonancestor_protection_overlap=0,
        main_agent_review_and_followup_required_before_deletion=True),
    completion=dict(receipt_path=str(RUN / 'collection.json'),
                    saved_receipt=str(OUT / 'completion_receipt.json'),
                    status=receipt['status'], exit_code=receipt['analysis_exit_code'],
                    finished_at_utc=receipt['analysis_finished_at_utc'],
                    fitted_partitions=63, summary=summary_fingerprint,
                    platform_state_source='Existing local collection receipt only; no platform access',
                    fitter_exit='Main-agent follow-up reports PID3996963 exited naturally; no process controls or process scan performed'),
    stability=dict(first_lstat_snapshot=str(OUT / 'lstat_before.json'),
                   first_at_utc=before['timestamp_utc'], final_at_utc=final_at,
                   interval_seconds=elapsed, path_count_before=63, path_count_final=63,
                   all_lstat_fields_equal=True, unique_inodes=63,
                   single_link_regular_files=63, symlink_components=0,
                   allocation_rule='st_blocks * 512',
                   candidate_content_read=False, candidate_content_hashed=False),
    previous_deletions=dict(count=588, exact_path_overlap=0,
                            evidence=str(OUT / 'prior_deletion_exclusion.json'),
                            prior_paths_statted=False, prior_actions_repeated=False),
    downstream_consumption=dict(evidence=str(OUT / 'consumer_evidence.json'),
                                matched_partition_models=63, exact_model_symlinks_verified=63,
                                admitted_csv_dependency=False, original_caches_remain_protected=True),
    reproduction=dict(inputs=reproduction_inputs, script=str(analysis_source),
                      source_sha256=receipt['source_entry_sha256'],
                      original_command=receipt['analysis_command'], original_cwd=receipt['analysis_cwd'],
                      method='KERNEL_ONLY', role='DECODE', expected_samples=20, max_cv=0.05,
                      semantics='Reapply the inspected partition/feature selection and sample/CV admission to the retained raw training CSV under the frozen inputs and original options. Held-out inputs remain evaluation only.',
                      limit='Reproducibility is established from source and retained inputs; no fit, regeneration or byte-for-byte CSV reproduction was run. Do not run the provenance command against existing output.'),
    protected_scope=dict(
        original_root_except_exact_candidates=str(ORIGINAL),
        consumer_root=str(SUPPORT), cache_root=str(ROOT / 'cache'),
        raw_root=str(RUN / 'artifacts'),
        native_stage=str(Path(reproduction_inputs[2]['path']).parents[2]),
        h20064='Every H20064 path remains protected; none was scanned, read, selected or modified.',
        directories='No directory is a candidate',
        unknown_paths='Any path absent from candidates remains protected'),
    environment=dict(python=sys.version, executable=sys.executable, host=platform.node(),
                     cwd=str(REPO), conda_environment_changed=False),
    operations=dict(csv_content_reads=0, pickle_content_reads=0, fits=0, support_queries=0,
                    producer_actions=0, gpu_operations=0, cloud_operations=0,
                    git_operations=0, repository_edits=0, deletions=0,
                    source_directory_scans='Only immediate admitted_*.csv matches under exact H20032 scope root; dependency paths came from source/receipts',
                    output_directory=str(OUT)),
    limitations=['The allocation sum is potential reclaim, not an observed filesystem free-space change.',
                 'Snapshot stability is point-in-time metadata evidence; main agent must revalidate exact paths and identities before any later execution.',
                 'No global unknown-consumer or open-file scan was performed; downstream nonuse is bounded to the identified source path and main-agent sole-consumer statement.'])
save('candidate_manifest.json', manifest)
save('validation.json', dict(
    status='PASS', timestamp_utc=final_at, candidate_count=63,
    logical_bytes=logical, allocated_bytes=allocated, stable_interval_seconds=elapsed,
    completed_fit=True, all_partitions_fitted=True, expected_partition_paths_match=True,
    stable_exact_lstat=True, single_link_regular_files=63, unique_inodes=63,
    source_copies_match=True, decode_model_symlinks_verified=63,
    original_summary_hash_matches_consumer=True, prior_deleted_paths_joined=588,
    prior_path_overlap=0, protected_path_checks=len(protected_files),
    only_historical_original_ancestor_overlap=True,
    protection_narrowing_from_current_message=True, deletions=0,
    commands=[f'python3 -B {OUT / "prepare_manifest.py"}'],
    script=fingerprint(Path(__file__).resolve())))
print(json.dumps(dict(status=manifest['status'], manifest=str(OUT / 'candidate_manifest.json'),
                     count=63, allocated_bytes=allocated, logical_bytes=logical,
                     potential_reclaim_gib=allocated / 2**30, stable_seconds=elapsed,
                     source_model_links=63, prior_path_overlap=0, deleted_files=0), indent=2))
