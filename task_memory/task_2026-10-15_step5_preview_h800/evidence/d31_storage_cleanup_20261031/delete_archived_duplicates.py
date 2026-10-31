"""Remove only two completed fidelity directories' verified archive duplicates."""
import datetime
import hashlib
import json
import os
import stat
import subprocess
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parent
SCRATCH = Path('/data/ycfeng/tmp')
ROOTS = {'d31_fidelity_da', 'd31_fidelity_dbc2'}

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def disk():
    value = os.statvfs(SCRATCH)
    return {'timestamp': now(), 'available_bytes': value.f_bavail * value.f_frsize,
            'free_bytes': value.f_bfree * value.f_frsize,
            'total_bytes': value.f_blocks * value.f_frsize,
            'available_inodes': value.f_favail}

def confirm_file(row):
    path = Path(row['path'])
    assert path.resolve() == path and path.is_relative_to(SCRATCH)
    assert path.relative_to(SCRATCH).parts[0] in ROOTS
    assert path.suffix == '.jsonl' and '/cases/' in str(path) and '/metrics/' in str(path)
    assert not any('cache' in part.lower() or part == '.git' for part in path.parts)
    value = path.lstat()
    assert stat.S_ISREG(value.st_mode) and value.st_nlink == 1
    assert (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns) == (
        row['device'], row['inode'], row['bytes'], row['mtime_ns'], row['ctime_ns']), str(path)

index = json.loads((EVIDENCE / 'restoration_index.json').read_text())
assert index['written_before_delete'] and index['verification']['all_member_sha256_match']
rows = index['local_files']
assert len(rows) == 192
# Check immutable metadata first; matching file hashes were recorded before remote verification.
for row in rows:
    confirm_file(row)
command = ['sudo', '-n', '/usr/bin/python3', str(EVIDENCE / 'inspect_processes.py')]
result = subprocess.run(command, capture_output=True, check=True, timeout=60)
(EVIDENCE / 'process_check_before_archived_delete.log').write_bytes(result.stdout + result.stderr)
snapshot_bytes = (EVIDENCE / 'active_references_root.json').read_bytes()
(EVIDENCE / 'active_references_before_archived_delete.json').write_bytes(snapshot_bytes)
snapshot = json.loads(snapshot_bytes)
assert snapshot['inspector_uid'] == 0 and not snapshot['denied']
for proc in snapshot['processes_with_path_references']:
    for reference in proc['references']:
        value = reference['path'].removesuffix(' (deleted)')
        for name in ROOTS:
            root = str(SCRATCH / name)
            assert value != root and not value.startswith(root + '/'), (proc['pid'], value)
plan = {'timestamp': now(), 'files': rows, 'restoration_index': 'restoration_index.json',
        'process_snapshot': 'active_references_before_archived_delete.json',
        'reason': 'Completed historical fidelity outputs; two exact task report roots; '
        'all local bytes match members of the freshly verified prior personal archive.',
        'disk_before': disk()}
(EVIDENCE / 'archived_deletion_plan.json').write_text(json.dumps(plan, indent=2) + '\n')
removed = []
with (EVIDENCE / 'archived_deleted_files.jsonl').open('x') as journal:
    for row in rows:
        confirm_file(row)
        subprocess.run(['rm', '--', row['path']], check=True)
        assert not Path(row['path']).exists()
        deleted = {**row, 'deleted_at': now(), 'disposition': 'verified_archived_duplicate'}
        journal.write(json.dumps(deleted) + '\n')
        journal.flush()
        removed.append(deleted)
receipt = {'timestamp': now(), 'files_removed': len(removed),
           'removed_logical_bytes': sum(row['bytes'] for row in removed),
           'freed_allocated_bytes': sum(row['allocated_bytes'] for row in removed),
           'disk_before': plan['disk_before'], 'disk_after': disk(), 'files': removed,
           'restoration_index': 'restoration_index.json',
           'limitation': 'Shared filesystem free-space delta is not exclusive to cleanup.'}
(EVIDENCE / 'archived_deletion_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
print('REMOVED_FILES', receipt['files_removed'])
print('LOGICAL_BYTES', receipt['removed_logical_bytes'])
print('FREED_ALLOCATED_BYTES', receipt['freed_allocated_bytes'])
print('DISK_AVAILABLE_BEFORE', receipt['disk_before']['available_bytes'])
print('DISK_AVAILABLE_AFTER', receipt['disk_after']['available_bytes'])
