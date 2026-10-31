"""Delete only the four archived raw files and seven completed width64 copies."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

from archive_followup import WORK, ROOT, SOURCE_BASES, REMOTE, digest, identity, now, save, upload

INSPECTOR = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_storage_cleanup_current_20261031/cleanup_current.py')

def read(name):
    return json.loads((WORK / name).read_text())

def index():
    plan, archive, remote = read('plan.json'), read('archive_receipt.json'), read('raw_cloud_verification.json')
    assert archive['status'] == 'COMPLETE' and remote['status'] == 'PASS'
    archived = {r['local_path']: r for r in archive['files']}
    assert set(archived) == {r['path'] for r in plan['upload_files']}
    for r in plan['upload_files']:
        match = archived[r['path']]
        assert match['sha256'] == r['sha256'] and match['bytes'] == r['identity']['bytes']
        assert match['status'] == 'SHA256_VERIFIED' and identity(r['path']) == r['identity']
    raw_verified = {r['path']: r for r in remote['files']}
    rows = []
    for row in plan['raw_candidates']:
        match = raw_verified[row['path']]
        assert row['sha256'] == match['sha256'] and row['bytes'] == match['bytes']
        assert identity(row['path']) == row['identity']
        rows.append({**row, 'cloud_verification': match})
    for row in plan['admitted_candidates']:
        assert identity(row['path']) == row['identity']
        rows.append(row)
    protected, active_cache = {}, []
    for name, expected in plan['protected'].items():
        if Path(name).is_relative_to(ROOT / 'models01'):
            active_cache.append(dict(path=name, before=expected, at_index=identity(name),
                policy='Retain; the authorized active fit may update its own cache contents.'))
        else:
            assert identity(name) == expected, name
            protected[name] = expected
    state64 = json.loads((ROOT / 'h20064_models_state01.json').read_text())
    assert digest(state64['entry']) == state64['entry_sha256']
    assert state64['command'][state64['command'].index('--input-receipt') + 1] == str(ROOT / 'h200_64/decode/moe_kernel_only.csv.receipt.json')
    state32 = json.loads((ROOT / 'remaining_models_state01.json').read_text())
    consumers = dict(h20064={k: state64[k] for k in ('status', 'pid', 'child_pid', 'command', 'entry_sha256')},
        other_fits=[{k: r[k] for k in ('case', 'role', 'method', 'status', 'command')} for r in state32['runs']],
        source_evidence='Current H20064 runner hash matches launch state; load_generation/load_case use compact JSON/CSV and fit_case reads the gzip, copies/loads pkl caches, and never opens original raw or admitted CSV. H20032 runner launch points to H20032 receipt and output only; no H20032 deletion candidates.',
        current_h20064_source=state64['entry'], relevant_lines='load_generation 105-141, load_case 144-188, fit_case 283-355')
    save('restoration_index.json', dict(status='READY_BEFORE_DELETE', written_at_utc=now(), files=rows,
        archives=archive['files'], protected=protected, active_cache=active_cache, consumers=consumers,
        previous_index=str(ROOT / 'storage_archive01/raw_restoration_index01.json'),
        active_gzip_count=6, original_raw_reuploaded=False,
        restore='Download each verified remote_path via ssh shai-ycfeng to a NEW task scratch path; verify exact byte count and SHA256 before use. archives records map every archived source to its actual remote path. Restore original raw from its original cloud path, not by expanding the qualified subset gzip. Do not overwrite active files. Admitted CSVs are disposable derived copies and are not byte-for-byte archived.',
        limitations='Point-in-time local process visibility; no promise about later newly launched readers. Final receipt follows this index. Historical manifest/export completion raw-preserved fields describe their timestamps. Current fitting/admission results are outside this storage operation.'))
    print('RESTORATION_INDEX_READY', len(rows), flush=True)

def inspect():
    index = read('restoration_index.json')
    spec = importlib.util.spec_from_file_location('previous_process_inspector', INSPECTOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    roots = [r['path'] for r in index['files']]
    roots += [str(base / 'artifacts') for base in SOURCE_BASES.values()]
    roots += [str(base.parent.parent / 'moe_curve_analysis01.py') for base in SOURCE_BASES.values()]
    roots += [str(ROOT / 'h20064_decode_preparation01/export_assembly.py')]
    module.ROOTS = roots
    module.launcher = lambda pid: {'not_inspected': True}
    module.inspect_processes()

def remove():
    index = read('restoration_index.json')
    verified_index = read('restoration_index_archive.json')
    assert verified_index['sha256'] == digest(WORK / 'restoration_index.json')
    assert verified_index['status'] == 'SHA256_VERIFIED'
    assert not (WORK / 'deletion_receipt.json').exists()
    command = ['timeout', '60s', 'sudo', '-n', '/usr/bin/python3', '-B', str(Path(__file__)), 'inspect']
    result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=65)
    snapshot = json.loads(result.stdout)
    save('process_snapshot.json', snapshot)
    assert snapshot['inspector_uid'] == 0 and not snapshot['denied'] and not snapshot['references'], 'Retain all candidates if reader visibility is incomplete or a reference exists'
    for path, before in index['protected'].items():
        assert identity(path) == before, path
    assert all(Path(r['path']).is_file() for r in index['active_cache'])
    for row in index['files']:
        assert identity(row['path']) == row['identity'] and row['identity']['links'] == 1
    deleted = []
    before_fs = os.statvfs(WORK)
    with (WORK / 'deleted_files.jsonl').open('x') as journal:
        for row in index['files']:
            assert (datetime.now(timezone.utc) - datetime.fromisoformat(snapshot['timestamp_utc'])).total_seconds() < 60
            path = Path(row['path'])
            assert path.is_relative_to('/data/ycfeng/tmp') and identity(path) == row['identity']
            argv = ['/bin/rm', '--', str(path)]
            result = subprocess.run(argv, capture_output=True, text=True, check=True, timeout=10)
            assert not path.exists()
            record = dict(path=str(path), kind=row['kind'], bytes=row['identity']['bytes'],
                allocated_bytes=row['identity']['allocated_bytes'], deleted_at_utc=now(), command=argv, returncode=result.returncode)
            journal.write(json.dumps(record) + '\n'); journal.flush(); os.fsync(journal.fileno())
            deleted.append(record)
    unchanged = all(identity(p) == v for p, v in index['protected'].items())
    assert unchanged
    active_cache_present = all(Path(r['path']).is_file() for r in index['active_cache'])
    assert active_cache_present
    after_fs = os.statvfs(WORK)
    save('deletion_receipt.json', dict(status='COMPLETE', finished_at_utc=now(), deleted=deleted,
        released_logical_bytes=sum(r['bytes'] for r in deleted),
        released_allocated_bytes=sum(r['allocated_bytes'] for r in deleted),
        protected_files_unchanged=unchanged, protected_file_count=len(index['protected']),
        active_cache_files_present=active_cache_present, active_cache_file_count=len(index['active_cache']),
        active_gzip_count_preserved=6, restoration_index_sha256=digest(WORK / 'restoration_index.json'),
        process_command=command, process_snapshot=str(WORK / 'process_snapshot.json'),
        before_available_bytes=before_fs.f_bavail * before_fs.f_frsize,
        after_available_bytes=after_fs.f_bavail * after_fs.f_frsize,
        released_bytes_basis='Sum of single-link deleted files st_blocks*512; shared filesystem free-space delta is not the released-byte claim.',
        no_gpu_operations=True, no_repository_edits=True))
    print('DELETED', len(deleted), 'logical_bytes', sum(r['bytes'] for r in deleted),
          'allocated_bytes', sum(r['allocated_bytes'] for r in deleted), flush=True)

if __name__ == '__main__':
    {'index': index, 'inspect': inspect, 'remove': remove}[sys.argv[1]]()
