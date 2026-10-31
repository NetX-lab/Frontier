"""Delete only the completed, superseded D(b/c) fidelity test ledgers."""
import datetime
import json
import os
import stat
import subprocess
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parent
ROOT = Path('/data/ycfeng/tmp/d31_fidelity_dbc')

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def disk():
    value = os.statvfs(ROOT.parent)
    return {'timestamp': now(), 'available_bytes': value.f_bavail * value.f_frsize,
            'free_bytes': value.f_bfree * value.f_frsize,
            'total_bytes': value.f_blocks * value.f_frsize,
            'available_inodes': value.f_favail}

snapshot = json.loads((EVIDENCE / 'active_references_root.json').read_text())
assert snapshot['inspector_uid'] == 0 and not snapshot['denied']
assert (datetime.datetime.now(datetime.timezone.utc) -
        datetime.datetime.fromisoformat(snapshot['timestamp'])).total_seconds() < 120
for proc in snapshot['processes_with_path_references']:
    for reference in proc['references']:
        value = reference['path'].removesuffix(' (deleted)')
        assert value != str(ROOT) and not value.startswith(str(ROOT) + '/'), (proc['pid'], value)
rows = [row for row in json.loads((EVIDENCE / 'large_files.json').read_text())
        if row['root'] == ROOT.name and Path(row['path']).suffix == '.jsonl'
        and '/cases/' in row['path'] and '/metrics/' in row['path']]
assert len(rows) == 96
for row in rows:
    path = Path(row['path'])
    assert path.resolve() == path and path.is_relative_to(ROOT)
    assert not any('cache' in part.lower() or part == '.git' for part in path.parts)
    value = path.lstat()
    assert stat.S_ISREG(value.st_mode) and value.st_nlink == 1
    assert (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns) == (
        row['device'], row['inode'], row['bytes'], row['mtime_ns'], row['ctime_ns']), str(path)
plan = {'timestamp': now(), 'reason': 'Superseded completed D(b/c) test attempt; '
        'test_report_2026-10-26_profiler_mixed_padded_rows.md:74-76 documents copied '
        'output_dir mismatches and replacement by the fresh d31_fidelity_dbc2 run. '
        'Retain comparison summaries, metrics CSV/JSON, source metadata and all caches.',
        'archive_required': False, 'process_snapshot': 'active_references_root.json',
        'files': rows, 'disk_before': disk()}
(EVIDENCE / 'obsolete_deletion_plan.json').write_text(json.dumps(plan, indent=2) + '\n')
removed = []
with (EVIDENCE / 'obsolete_deleted_files.jsonl').open('x') as journal:
    for row in rows:
        path = Path(row['path'])
        value = path.lstat()
        assert (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns) == (
            row['device'], row['inode'], row['bytes'], row['mtime_ns'], row['ctime_ns'])
        subprocess.run(['rm', '--', str(path)], check=True)
        assert not path.exists()
        deleted = {**row, 'deleted_at': now(), 'disposition': 'obsolete_superseded_test_output'}
        journal.write(json.dumps(deleted) + '\n')
        journal.flush()
        removed.append(deleted)
receipt = {'timestamp': now(), 'files_removed': len(removed),
           'removed_logical_bytes': sum(row['bytes'] for row in removed),
           'freed_allocated_bytes': sum(row['allocated_bytes'] for row in removed),
           'disk_before': plan['disk_before'], 'disk_after': disk(),
           'files': removed, 'limitation': 'Shared filesystem free-space delta is not exclusive to cleanup.'}
(EVIDENCE / 'obsolete_deletion_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
print('REMOVED_FILES', receipt['files_removed'])
print('LOGICAL_BYTES', receipt['removed_logical_bytes'])
print('FREED_ALLOCATED_BYTES', receipt['freed_allocated_bytes'])
print('DISK_AVAILABLE_BEFORE', receipt['disk_before']['available_bytes'])
print('DISK_AVAILABLE_AFTER', receipt['disk_after']['available_bytes'])
