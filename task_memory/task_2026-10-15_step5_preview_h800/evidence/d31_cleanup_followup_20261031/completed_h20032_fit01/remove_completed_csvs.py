"""Remove only the reviewed completed-fit CSV intermediates."""
from pathlib import Path
from datetime import datetime, timezone
import json
import os
import stat

root = Path('/data/ycfeng/tmp/d31_decode_completed_cleanup_20261031_01/completed01')
manifest = json.loads((root / 'candidate_manifest.json').read_text())
receipt = json.loads(Path(manifest['completion']['receipt_path']).read_text())
assert receipt['status'] == 'ANALYSIS_COMPLETE' and receipt['analysis_exit_code'] == 0
assert not Path('/proc/3996963').exists(), 'Original fitter must have exited'
scope = Path(manifest['exact_scope_root'])
expected = Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01/results/item2b_h20032_decode_kernel_only_20261030_01/analysis01/KERNEL_ONLY')
assert scope == expected
candidates = manifest['candidates']
assert len(candidates) == 63 and len({r['path'] for r in candidates}) == 63
assert {str(p) for p in scope.glob('admitted_*.csv')} == {r['path'] for r in candidates}
fields = {'device': 'st_dev', 'inode': 'st_ino', 'size': 'st_size', 'mtime_ns': 'st_mtime_ns',
          'ctime_ns': 'st_ctime_ns', 'mode': 'st_mode', 'links': 'st_nlink'}
protected = {}
for row in candidates:
    path = Path(row['path'])
    assert path.parent == scope and path.resolve() == path
    info = path.lstat()
    assert stat.S_ISREG(info.st_mode) and info.st_nlink == 1
    assert all(getattr(info, attr) == row[key] for key, attr in fields.items())
    assert info.st_blocks * 512 == row['allocated_bytes']
    model, link = Path(row['protected_model_path']), Path(row['protected_consumer_link'])
    assert model.is_file() and link.is_symlink() and link.resolve() == model
    for dependency in [model, link, *map(Path, row['reproduction_inputs'])]:
        protected[str(dependency)] = dependency.lstat()
started = datetime.now(timezone.utc).isoformat()
deleted = []
with (root / 'deletion_receipt.jsonl').open('x') as journal:
    for row in candidates:
        path = Path(row['path'])
        info = path.lstat()
        assert all(getattr(info, attr) == row[key] for key, attr in fields.items())
        os.unlink(path)
        deleted.append({'path': str(path), 'allocated_bytes': row['allocated_bytes'], 'size': row['size']})
        journal.write(json.dumps(deleted[-1]) + '\n')
        journal.flush()
for path, before in protected.items():
    after = Path(path).lstat()
    assert all(getattr(before, attr) == getattr(after, attr) for attr in fields.values())
assert all(not Path(row['path']).exists() for row in candidates)
assert receipt == json.loads(Path(manifest['completion']['receipt_path']).read_text())
result = {'started_at_utc': started, 'finished_at_utc': datetime.now(timezone.utc).isoformat(),
          'status': 'PASS', 'deleted_files': len(deleted),
          'removed_allocated_bytes': sum(r['allocated_bytes'] for r in deleted),
          'removed_logical_bytes': sum(r['size'] for r in deleted), 'protected_files_verified': len(protected),
          'original_raw_files_retained': True, 'models_retained': True,
          'prior_deleted_files_repeated': 0, 'cloud_operations': 0, 'gpu_control_operations': 0,
          'authorization': 'User request to directly remove unused task test files; completed-fit intermediates only',
          'retained_reproduction_manifest': str(root / 'candidate_manifest.json')}
(root / 'deletion_result.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
