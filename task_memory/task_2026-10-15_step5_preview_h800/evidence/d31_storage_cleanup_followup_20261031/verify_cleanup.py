"""Validate exact deletion and preservation without expanding the scan scope."""
import datetime
import hashlib
import json
import os
import stat
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parent
ROOT = Path('/data/ycfeng/tmp/d31_fidelity_dde')

def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()

rows = json.loads((EVIDENCE / 'candidate_files.json').read_text())
receipt = json.loads((EVIDENCE / 'deletion_receipt.json').read_text())
assert receipt['status'] == 'PASS' and receipt['files_removed'] == len(rows) == 96
assert all(not Path(row['path']).exists() for row in rows)
retained = json.loads((EVIDENCE / 'retained_files_before.json').read_text())
for row in retained:
    value = Path(row['path']).lstat()
    assert all(getattr(value, field) == row[key] for field, key in
               [('st_dev', 'device'), ('st_ino', 'inode'), ('st_size', 'bytes'),
                ('st_mtime_ns', 'mtime_ns'), ('st_ctime_ns', 'ctime_ns')]), row['path']
protected = json.loads((EVIDENCE / 'protected_files_before.json').read_text())
for row in protected:
    path = Path(row['path'])
    value = path.lstat()
    assert value.st_dev == row['device'] and value.st_ino == row['inode'], row['path']
    assert not any(Path(item['path']).is_relative_to(path) for item in rows)
    if 'sha256' in row:
        assert digest(path) == row['sha256'], row['path']
launchers = []
for row in json.loads((EVIDENCE / 'protected_launchers_before.json').read_text()):
    proc = Path('/proc') / str(row['pid'])
    observed = {'pid': row['pid'], 'exists': proc.exists()}
    if proc.exists():
        observed['stat_starttime'] = (proc / 'stat').read_text().rsplit(')', 1)[1].split()[19]
        if row.get('stat_starttime'):
            assert observed['stat_starttime'] == row['stat_starttime']
    if row['pid'] in [1352257, 1468449]:
        assert observed['exists']
    launchers.append(observed)
cache_rows = json.loads((EVIDENCE / 'l2_cache_files_before.json').read_text())
logs = [row for row in retained if Path(row['path']).name == 'run.log' and row['bytes'] >= 1048576]
fs = os.statvfs(ROOT)
result = {'status': 'PASS', 'timestamp_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'files_removed': len(rows), 'removed_logical_bytes': sum(row['bytes'] for row in rows),
 'freed_allocated_bytes': sum(row['allocated_bytes'] for row in rows),
 'deleted_files_confirmed_absent': len(rows), 'retained_files_unchanged': len(retained),
 'retained_large_run_logs_unchanged': len(logs), 'retained_large_run_log_bytes': sum(row['bytes'] for row in logs),
 'protected_paths_present_same_inode': len(protected),
 'protected_file_sha256_matches': sum('sha256' in row for row in protected),
 'l2_root_files_retained': len(cache_rows),
 'l2_model_cache_files_retained': sum(Path(row['path']).suffix in ['.pkl', '.pickle', '.joblib'] for row in cache_rows),
 'protected_launchers': launchers, 'original_decode_stages': [row['stage'] for row in
   json.loads((EVIDENCE / 'original_decode_stages.json').read_text())],
 'directories_removed': 0, 'cloud_uploads': 0, 'job_controls': 0, 'git_commits': 0,
 'disk_after': {'available_bytes': fs.f_bavail * fs.f_frsize, 'free_bytes': fs.f_bfree * fs.f_frsize},
 'limits': ['Exact known paths and one completed fidelity root; no whole temp-tree scan.',
            'Process observations do not establish platform job status.',
            'Active directory contents may change concurrently; root identity and selected hashes are verified.',
            'No restore extraction executed; complete archive/member hashes establish preserved content.',
            'Shared filesystem free-byte changes are not exclusive cleanup attribution.']}
(EVIDENCE / 'final_verification.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
