"""Remove only the fixed, archive-verified completed-fidelity ledger duplicates."""
import datetime
import json
import os
import stat
import subprocess
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parent
ROOT = Path('/data/ycfeng/tmp/d31_fidelity_dde')
index = json.loads((EVIDENCE / 'restoration_index.json').read_text())
rows = index['local_files']
assert index['written_before_delete'] and len(rows) == 96
assert index['verification']['verified_members'] == 1065
snapshot = json.loads((EVIDENCE / 'active_references_before_delete.json').read_text())
assert snapshot['inspector_uid'] == 0 and not snapshot['denied']
now = datetime.datetime.now(datetime.timezone.utc)
assert (now - datetime.datetime.fromisoformat(snapshot['timestamp'])).total_seconds() < 60
references = [(proc['pid'], ref) for proc in snapshot['processes_with_path_references']
              for ref in proc['references']
              if Path(ref['path'].removesuffix(' (deleted)')).is_relative_to(ROOT)]
assert not references, references
for row in json.loads((EVIDENCE / 'protected_launchers_before.json').read_text()):
    if row['pid'] in [1352257, 1468449]:
        proc = Path('/proc') / str(row['pid'])
        assert proc.exists(), row['pid']
        assert (proc / 'stat').read_text().rsplit(')', 1)[1].split()[19] == row['stat_starttime']
protected = json.loads((EVIDENCE / 'protected_files_before.json').read_text())
assert all(Path(row['path']).exists() for row in protected)

def unchanged(row):
    path = Path(row['path'])
    assert path.is_relative_to(ROOT) and path.suffix == '.jsonl'
    assert '/cases/' in str(path) and '/metrics/' in str(path) and row['bytes'] >= 1048576
    assert not any(Path(row['path']).is_relative_to(Path(item['path'])) for item in protected)
    assert not any('cache' in part.lower() for part in path.parts)
    for parent in [path, *path.parents]:
        assert not parent.is_symlink(), str(parent)
    value = path.lstat()
    assert stat.S_ISREG(value.st_mode) and value.st_nlink == 1
    assert all(getattr(value, field) == row[key] for field, key in
               [('st_dev', 'device'), ('st_ino', 'inode'), ('st_size', 'bytes'),
                ('st_blocks', 'blocks'), ('st_mtime_ns', 'mtime_ns'), ('st_ctime_ns', 'ctime_ns')]
               if key != 'blocks')
    assert value.st_blocks * 512 == row['allocated_bytes']

for row in rows:
    unchanged(row)

def disk():
    value = os.statvfs(ROOT)
    return {'timestamp_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'available_bytes': value.f_bavail * value.f_frsize,
            'free_bytes': value.f_bfree * value.f_frsize}

receipt = {'status': 'IN_PROGRESS', 'files_planned': len(rows), 'files_removed': 0,
           'removed_logical_bytes': 0, 'freed_allocated_bytes': 0,
           'active_candidate_references': 0, 'protected_path_overlap': 0,
           'disk_before_delete': disk(), 'command_template': ['/bin/rm', '--', '<exact indexed path>']}
try:
    with (EVIDENCE / 'deleted_files.jsonl').open('x') as journal:
        for row in rows:
            unchanged(row)
            subprocess.run(['/bin/rm', '--', row['path']], check=True, timeout=5)
            assert not Path(row['path']).exists()
            journal.write(json.dumps(row) + '\n')
            journal.flush()
            os.fsync(journal.fileno())
            receipt['files_removed'] += 1
            receipt['removed_logical_bytes'] += row['bytes']
            receipt['freed_allocated_bytes'] += row['allocated_bytes']
    receipt['status'] = 'PASS'
finally:
    receipt['disk_after_delete'] = disk()
    (EVIDENCE / 'deletion_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
print('REMOVED', receipt['files_removed'], 'LOGICAL', receipt['removed_logical_bytes'],
      'ALLOCATED', receipt['freed_allocated_bytes'])
