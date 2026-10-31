"""Verify exact deletion counts, retained files and protected-root exclusion."""
import datetime
import json
import os
import platform
import stat
import subprocess
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parent
SCRATCH = Path('/data/ycfeng/tmp')
ROOTS = {'d31_fidelity_dbc', 'd31_fidelity_da', 'd31_fidelity_dbc2'}
PROTECTED = ['d31_direct_profiling_20261031_01', 'd31_l2_linear_20261030_01',
             'd31_h20032_supplement_20261030_01', 'd31_h20064_supplement_20261030_01',
             'd31_inventory_20261030', 'd31_gpu_direct_20261031_01', 'd31_item2b_env_20261029']
receipts = [json.loads((EVIDENCE / name).read_text()) for name in (
    'obsolete_deletion_receipt.json', 'archived_deletion_receipt.json')]
deleted = [row for receipt in receipts for row in receipt['files']]
paths = {row['path'] for row in deleted}
assert len(paths) == len(deleted) == 288
for row in deleted:
    path = Path(row['path'])
    assert not path.exists()
    assert path.relative_to(SCRATCH).parts[0] in ROOTS
    assert path.suffix == '.jsonl' and '/cases/' in str(path) and '/metrics/' in str(path)
    assert not any('cache' in part.lower() or part == '.git' for part in path.parts)
retained = []
for row in json.loads((EVIDENCE / 'large_files.json').read_text()):
    if row['root'] not in ROOTS or row['path'] in paths:
        continue
    value = Path(row['path']).lstat()
    assert (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns) == (
        row['device'], row['inode'], row['bytes'], row['mtime_ns'], row['ctime_ns']), row['path']
    retained.append(row)
assert len(retained) == 204 and all(Path(row['path']).name == 'run.log' for row in retained)
protected = []
for name in PROTECTED:
    root = SCRATCH / name
    assert root.is_dir() and not any(path.startswith(str(root) + '/') for path in paths)
    value = root.stat()
    protected.append({'path': str(root), 'exists': True, 'device': value.st_dev,
                      'inode': value.st_ino, 'deletion_paths_inside': 0})
summary_files = []
for name in ROOTS:
    root = SCRATCH / name
    assert root.is_dir()
    for directory, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = [name for name in dirs if '.git' != name and not Path(directory, name).is_symlink()]
        for name in files:
            path = Path(directory, name)
            if path.name in {'comparison.json', 'summary.json', 'request_metrics.csv', 'system_metrics.json'}:
                summary_files.append({'path': str(path), 'bytes': path.stat().st_size})
    assert any(path.name == 'comparison.json' for path in root.glob('*.json')), str(root)
value = os.statvfs(SCRATCH)
disk = {'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'available_bytes': value.f_bavail * value.f_frsize,
        'free_bytes': value.f_bfree * value.f_frsize,
        'total_bytes': value.f_blocks * value.f_frsize,
        'available_inodes': value.f_favail}
(EVIDENCE / 'disk_after.json').write_text(json.dumps(disk, indent=2) + '\n')
result = {'status': 'PASS', 'host': platform.node(), 'files_removed': len(deleted),
          'removed_logical_bytes': sum(row['bytes'] for row in deleted),
          'freed_allocated_bytes': sum(row['allocated_bytes'] for row in deleted),
          'deleted_files_confirmed_absent': len(deleted),
          'retained_large_run_logs_unchanged': len(retained),
          'retained_large_run_log_bytes': sum(row['bytes'] for row in retained),
          'retained_summary_and_metric_files': len(summary_files),
          'protected_roots': protected, 'retained_files': retained,
          'retained_summaries': summary_files, 'disk_after': disk,
          'limits': 'Protected directories may receive concurrent profiling outputs. '
          'This operation issued rm only for the 288 recorded files in three old test roots; '
          'all caches, predictor options, source/stages, worktrees and unrelated directories are outside the allowlist.'}
(EVIDENCE / 'final_verification.json').write_text(json.dumps(result, indent=2) + '\n')
print('PASS', len(deleted), result['removed_logical_bytes'], result['freed_allocated_bytes'])
print('RETAINED_LARGE_LOGS_UNCHANGED', len(retained), result['retained_large_run_log_bytes'])
print('RETAINED_SUMMARY_METRIC_FILES', len(summary_files))
print('DISK_AVAILABLE_AFTER', disk['available_bytes'])
