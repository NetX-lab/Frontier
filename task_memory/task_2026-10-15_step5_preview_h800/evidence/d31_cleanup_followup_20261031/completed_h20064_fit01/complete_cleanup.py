"""Retire only completed H20064 admitted CSV intermediates, exactly once."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import platform
import stat
import sys

REPO = Path('/data/ycfeng/Frontier/.worktrees/step5-preview')
TASK = REPO / 'task_memory/task_2026-10-15_step5_preview_h800'
EVIDENCE = TASK / 'evidence/d31_cleanup_followup_20261031/completed_h20064_fit01'
WORK = Path(__file__).parent
ROOT = Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01/results/item2b_h20064_decode_kernel_only_20261030_01')
SCOPE = ROOT / 'analysis01/KERNEL_ONLY'
CONSUMER = Path('/data/ycfeng/tmp/d31_decode_support_20261031_01/h200_64')


def stamp():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metadata(path):
    value = path.lstat()
    row = dict(path=str(path), device=value.st_dev, inode=value.st_ino,
               size=value.st_size, allocated_bytes=value.st_blocks * 512,
               mtime_ns=value.st_mtime_ns, ctime_ns=value.st_ctime_ns,
               mode=value.st_mode, links=value.st_nlink, uid=value.st_uid, gid=value.st_gid)
    if stat.S_ISLNK(value.st_mode):
        row['target'] = os.readlink(path)
    return row


def save(name, value):
    with (EVIDENCE / name).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def process(pid):
    path = Path('/proc') / str(pid)
    row = dict(pid=pid, exists=path.exists())
    if row['exists']:
        row['cmdline'] = (path / 'cmdline').read_text().replace('\0', ' ')
        row['start_ticks'] = (path / 'stat').read_text().rsplit(')', 1)[1].split()[19]
    return row


started = stamp()
preparation = json.loads((EVIDENCE / 'preparation.json').read_text())
prior_collection = json.loads((EVIDENCE / 'collection_preparation.json').read_text())
receipt_path = ROOT / 'collection.json'
receipt = json.loads(receipt_path.read_text())
assert receipt['status'] == 'ANALYSIS_COMPLETE' and receipt['analysis_exit_code'] == 0
assert receipt['platform_status']['phase'] == 'Succeeded' and receipt['creator'] == 'i-fengyicheng'
for key in ['run_id', 'job_name', 'source_entry_sha256', 'files', 'analysis_command', 'analysis_started_at_utc']:
    assert receipt[key] == prior_collection[key], key
assert receipt['run_id'] == ROOT.name and preparation['exact_scope_root'] == str(SCOPE)
assert not Path('/proc/982724').exists() and not Path('/proc/982722').exists()
assert not (EVIDENCE / 'deletion_receipt.jsonl').exists(), 'Never replay a completed or partial deletion'
source_use = json.loads((EVIDENCE / 'source_use.json').read_text())
for source in source_use['sources']:
    assert digest(Path(source['path'])) == source['sha256'], source['path']
assert source_use['consumer_reopens_admitted_csv'] is False

summary_path = ROOT / 'analysis01/summary.json'
summary = json.loads(summary_path.read_text())
parts = summary['partitions']
assert len(parts) == preparation['expected_final_partitions_from_user'] == 49
assert all(part['fitted'] and part['method'] == 'KERNEL_ONLY' for part in parts)
for raw in receipt['files']:
    assert summary['input_csv_sha256'][raw['path']] == raw['sha256']
    assert Path(raw['path']).stat().st_size == raw['bytes']
for name in ['observations.csv', 'heldout_predictions.csv', 'heldout_pairs.csv', 'predictor_config.json']:
    assert (ROOT / 'analysis01' / name).is_file(), name

index_path = CONSUMER / 'model_index/summary.json'
index = json.loads(index_path.read_text())
sources_path = CONSUMER / 'model_sources.json'
model_sources = json.loads(sources_path.read_text())
matched_source = [row for row in model_sources['sources'] if row['run_id'] == ROOT.name]
assert len(matched_source) == 1
assert matched_source[0]['summary'] == str(summary_path)
assert matched_source[0]['sha256'] == digest(summary_path)
assert not model_sources['models_refitted'] and not model_sources['heldout_rows_promoted']
support_receipt = json.loads((CONSUMER / 'command_receipt.json').read_text())
assert support_receipt['case'] == 'h200_64'
excluded = set(json.loads((EVIDENCE / 'prior_deletion_exclusion.json').read_text())['paths'])
assert len(excluded) == 652
candidates, model_paths, links = [], [], []
reproduction_inputs = [row['path'] for row in receipt['files']]
reproduction_inputs += [row['path'] for row in preparation['frozen_input_metadata']]
reproduction_inputs += [str(ROOT / 'analysis01/predictor_config.json'), source_use['sources'][0]['path']]
for number, part in enumerate(parts, 1):
    candidate = SCOPE / f'admitted_{number:02d}_{part["operator"]}.csv'
    row = metadata(candidate)
    assert candidate.parent == SCOPE and candidate.resolve() == candidate
    assert stat.S_ISREG(row['mode']) and row['links'] == 1
    assert str(candidate) not in excluded
    model = SCOPE / 'cache' / f'{part["operator"]}_{part["model_hash"]}.pkl'
    assert model.is_file() and model.stat().st_size > 0
    link = CONSUMER / 'model_index/KERNEL_ONLY/cache' / model.name
    assert link.is_symlink() and link.resolve() == model
    match = [item for item in index['partitions'] if item['method'] == part['method']
             and item['operator'] == part['operator'] and item['model_hash'] == part['model_hash']]
    assert len(match) == 1 and match[0] == part
    candidates.append(dict(row, partition_number=number, operator=part['operator'],
                           protected_model_path=str(model), protected_consumer_link=str(link),
                           reproduction_inputs=reproduction_inputs))
    model_paths.append(str(model))
    links.append(link)
selected_paths = {row['path'] for row in candidates}
assert len(set(model_paths)) == len(parts) == len(selected_paths)
assert selected_paths == {str(path) for path in SCOPE.glob('admitted_*.csv')}
assert len(list((SCOPE / 'cache').glob('*.pkl'))) == 98

protected = {}
for base, directories, files in os.walk(ROOT, followlinks=False):
    for name in files:
        path = Path(base) / name
        if str(path) not in selected_paths:
            protected[str(path)] = metadata(path)
for path in [*links, index_path, sources_path, *map(Path, reproduction_inputs)]:
    protected[str(path)] = metadata(path)
processes_before = [process(pid) for pid in [982724, 982722, 3634682, 2504783, support_receipt['support_pid']]]
consumer_before = next(row for row in processes_before if row['pid'] == 2504783)
consumer_prepared = next(row for row in preparation['processes'] if row['pid'] == 2504783)
assert consumer_before['exists'] and consumer_before['start_ticks'] == consumer_prepared['start_ticks']
assert consumer_before['cmdline'] == consumer_prepared['cmdline']

manifest = dict(status='READY_FOR_EXACT_DELETION', prepared_at_utc=stamp(),
    main_agent_completion_notice_received=True, exact_scope_root=str(SCOPE),
    candidate_count=len(candidates), candidates=candidates,
    candidate_allocated_bytes=sum(row['allocated_bytes'] for row in candidates),
    candidate_logical_bytes=sum(row['size'] for row in candidates),
    completion=dict(receipt_path=str(receipt_path), sha256=digest(receipt_path),
                    finished_at_utc=receipt['analysis_finished_at_utc'], status=receipt['status'],
                    exit_code=receipt['analysis_exit_code'], summary_path=str(summary_path),
                    summary_sha256=digest(summary_path), fitted_partitions=len(parts)),
    downstream_consumption=dict(matched_model_paths=model_paths, exact_model_links=len(links),
                                index_path=str(index_path), index_sha256=digest(index_path),
                                source_use_path=str(EVIDENCE / 'source_use.json')),
    protected=list(protected.values()), processes_before=processes_before,
    previous_deletions=dict(count=652, overlap_count=0, paths_statted=False, scripts_replayed=False),
    reconstruction='Retained original raw CSVs, frozen input JSONs, predictor options and original analysis source recreate the intermediates if ever needed; no regeneration was performed.',
    environment=dict(python=sys.executable, version=platform.python_version(), cwd=str(Path.cwd()),
                     virtual_memory_limit_kib=31457280, timeout_seconds=60),
    authority='User explicitly authorized this exact completed H20064 lifecycle slice and has now notified original completion.')
save('candidate_manifest.json', manifest)
save('completion_receipt.json', receipt)
save('consumer_evidence.json', dict(model_sources=model_sources, support_receipt=support_receipt,
    source_sha256_rechecked=True, exact_links_verified=len(links), processes=processes_before))

for row in protected.values():
    assert metadata(Path(row['path'])) == row, row['path']
for row in candidates:
    current = metadata(Path(row['path']))
    assert all(row[key] == value for key, value in current.items()), row['path']
assert receipt == json.loads(receipt_path.read_text())
assert not Path('/proc/982724').exists() and not Path('/proc/982722').exists()

deleted = []
with (EVIDENCE / 'deletion_receipt.jsonl').open('x') as journal:
    for row in candidates:
        path = Path(row['path'])
        current = metadata(path)
        assert all(row[key] == value for key, value in current.items()), str(path)
        path.unlink()
        deletion = dict(path=str(path), logical_bytes=row['size'],
                        allocated_bytes=row['allocated_bytes'], unlinked_at_utc=stamp())
        deleted.append(deletion)
        journal.write(json.dumps(deletion) + '\n')
        journal.flush()
        os.fsync(journal.fileno())
assert all(not Path(row['path']).exists() for row in candidates)
assert not list(SCOPE.glob('admitted_*.csv'))
for row in protected.values():
    assert metadata(Path(row['path'])) == row, row['path']
assert receipt == json.loads(receipt_path.read_text())
processes_after = [process(row['pid']) for row in processes_before]
for before, after in zip(processes_before, processes_after):
    if after['exists']:
        assert before['exists'] and after['start_ticks'] == before['start_ticks']
        assert after['cmdline'] == before['cmdline']
result = dict(status='PASS', started_at_utc=started, finished_at_utc=stamp(),
    deleted_files=len(deleted), removed_allocated_bytes=sum(row['allocated_bytes'] for row in deleted),
    removed_logical_bytes=sum(row['logical_bytes'] for row in deleted), deleted_paths=[row['path'] for row in deleted],
    protected_files_verified=len(protected), raw_files_retained=2,
    retained_model_files=len(list((SCOPE / 'cache').glob('*.pkl'))),
    retained_cache_files=len(list((SCOPE / 'cache').iterdir())), exact_consumer_links_verified=len(links),
    original_inputs_retained=True, analysis_outputs_retained=True, completion_receipt_unchanged=True,
    source_inspection_passed=True, processes_before=processes_before, processes_after=processes_after,
    process_control_operations=0, gpu_operations=0, cloud_operations=0, raw_hash_runs=0,
    fit_runs=0, support_query_runs=0, previous_deletions_replayed=0, prior_deleted_path_count=652,
    candidate_manifest=str(EVIDENCE / 'candidate_manifest.json'),
    accounting='Sum of pre-unlink st_blocks * 512 for the exact49 single-link regular files; no host-wide free-space delta claim.',
    collector_note='Original collector3634682 was already absent on the first completion-notice check; this cleanup issued no process-control operation.',
    main_documents_modified=False, git_stage_or_commit=False)
save('result.json', result)
print(json.dumps({key:result[key] for key in ['status', 'deleted_files', 'removed_allocated_bytes',
    'removed_logical_bytes', 'protected_files_verified', 'retained_model_files', 'exact_consumer_links_verified']}))
