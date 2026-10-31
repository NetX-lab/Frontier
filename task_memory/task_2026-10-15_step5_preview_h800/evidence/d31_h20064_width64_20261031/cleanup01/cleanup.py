"""Remove eight completed D31 CPU fixtures after a scoped local-use check."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
TARGET = Path('/data/ycfeng/tmp/d31_pytest/gating_metadata_20261031_01')
REPO = Path('/data/ycfeng/Frontier/.worktrees/step5-preview')
TASK = REPO / 'task_memory/task_2026-10-15_step5_preview_h800'
LOG = Path('/data/ycfeng/tmp/d31_gating_live_domain_20261031_01/metadata_tests01.log')
PATHS = [TARGET / f'test_automatic_position_traini{i}' / name
         for i in range(4) for name in ('linear_op.csv', 'moe.csv')]


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def identity(path):
    s = path.lstat()
    return dict(device=s.st_dev, inode=s.st_ino, mode=s.st_mode,
                links=s.st_nlink, logical_bytes=s.st_size,
                allocated_bytes=s.st_blocks * 512,
                mtime_ns=s.st_mtime_ns, ctime_ns=s.st_ctime_ns)


def save(value):
    with (ROOT / 'receipt.json').open('w') as f:
        json.dump(value, f, indent=2)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())


def inspect():
    references, denied = [], []
    count = 0
    def record(pid, field, value):
        if str(TARGET) in value:
            references.append(dict(pid=pid, field=field, target_root=str(TARGET)))
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        count += 1
        for field in ('cwd', 'exe', 'cmdline', 'fd', 'maps'):
            try:
                p = proc / field
                if field in ('cwd', 'exe'):
                    record(int(proc.name), field, os.readlink(p))
                elif field == 'fd':
                    for fd in p.iterdir():
                        try:
                            record(int(proc.name), field, os.readlink(fd))
                        except (FileNotFoundError, ProcessLookupError):
                            pass
                else:
                    record(int(proc.name), field, p.read_bytes().decode(errors='replace'))
            except PermissionError:
                denied.append(dict(pid=int(proc.name), field=field))
            except (FileNotFoundError, ProcessLookupError):
                pass
    print(json.dumps(dict(timestamp_utc=now(), inspector_uid=os.getuid(),
                         processes_seen=count, references=references, denied=denied,
                         environments_read=False, process_control=False)))


def remove():
    assert not (ROOT / 'receipt.json').exists(), 'Receipt already exists; inspect before any continuation.'
    snapshot = json.loads((ROOT / 'process_snapshot.json').read_text())
    assert snapshot['inspector_uid'] == 0
    assert not snapshot['references'] and not snapshot['denied']
    age = (datetime.datetime.now(datetime.timezone.utc) - datetime.datetime.fromisoformat(snapshot['timestamp_utc'])).total_seconds()
    assert 0 <= age < 60, f'Process snapshot age is {age}s'
    assert '14 passed' in LOG.read_text()
    previous = [
        Path('/data/ycfeng/tmp/d31_role_baseline_restore_20261031_01/restored_baseline_deletion_receipt.json'),
        Path('/data/ycfeng/tmp/d31_input_binding_20261031_01/pytest_cleanup01.json'),
        Path('/data/ycfeng/tmp/d31_cleanup_20261031_151432_900566/deletion_receipt.json'),
    ]
    preserved = [LOG, TARGET / 'test_explicit_source_input_par0/moe_inputs.json',
                 REPO / 'tests/unit/test_moe_profiling_output_metadata.py',
                 REPO / 'tests/integration/step5_measured_compute_fixture.py']
    before = {str(p): dict(identity=identity(p), sha256=digest(p)) for p in preserved}
    rows = []
    for p in PATHS:
        assert p.resolve() == p, f'Symlink component: {p}'
        s = identity(p)
        assert stat.S_ISREG(s['mode']) and s['links'] == 1 and s['logical_bytes'] > 1024 * 1024
        rows.append(dict(path=str(p), identity=s, sha256=digest(p),
                         reason='Disposable CPU-generated fixture from completed 14/14 metadata tests. MoE fixtures intentionally omit or invalidate routing input.',
                         remote_verification=None, restoration_index=None,
                         archive_disposition='Not applicable: no native measurements or retained evidence; deterministic test fixture only.'))
    receipt = dict(status='PREPARED', prepared_at_utc=now(),
                   scope='Eight regular CSV files in four completed D31 pytest cases; no directory removal.',
                   command='ulimit -Sv 31457280; timeout 60s /usr/bin/python3 -B /data/ycfeng/tmp/d31_cleanup_width64_20261031_01/cleanup.py remove',
                   python=sys.version, completion_evidence=str(LOG),
                   report=str(TASK / 'test_report_2026-10-31_item2b_gating_live_domain.md'),
                   ownership_source=str(REPO / 'tests/unit/test_moe_profiling_output_metadata.py') + ':175-212',
                   prior_receipts=[dict(path=str(p), sha256=digest(p)) for p in previous],
                   process_snapshot=snapshot, process_snapshot_age_seconds=age,
                   inspected_roots=[str(TARGET), '/data/ycfeng/tmp/d31_pytest/role_inputs02',
                                    '/data/ycfeng/tmp/d31_pytest/moe_selection_20261030_analysis01',
                                    '/data/ycfeng/tmp/d31_pytest/moe_selection_final08'],
                   excluded=['Active width64 root', 'Original profiling sources and selected fit caches',
                             'Git worktrees and other-session files', 'All preexisting baselines',
                             'Prior deleted paths', 'Historical test logs', 'Smaller fixtures'],
                   files=rows, deleted=[], preserved_before=before,
                   cloud_operations=0, platform_operations=0, repository_edits=0,
                   directories_deleted=0, broad_filesystem_scans=0,
                   limitation='Local-use evidence is a point-in-time snapshot. Allocation totals use st_blocks; shared disk-space changes are not exclusive attribution.')
    save(receipt)
    for row in rows:
        p = Path(row['path'])
        assert p.resolve() == p and identity(p) == row['identity']
        command = ['/bin/rm', '--', str(p)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=10)
        assert result.returncode == 0, result.stderr
        assert not p.exists() and not p.is_symlink()
        receipt['deleted'].append(dict(path=str(p), command=command, unlinked_at_utc=now()))
        save(receipt)
    assert {str(p): dict(identity=identity(p), sha256=digest(p)) for p in preserved} == before
    receipt.update(status='PASS', completed_at_utc=now(),
                   deleted_files=len(rows), deleted_logical_bytes=sum(r['identity']['logical_bytes'] for r in rows),
                   deleted_allocated_bytes=sum(r['identity']['allocated_bytes'] for r in rows),
                   all_selected_paths_absent=True, preserved_files_verified=len(preserved),
                   restoration_index=None, remote_verification=None)
    save(receipt)
    print(json.dumps({k: receipt[k] for k in ('status', 'deleted_files', 'deleted_logical_bytes', 'deleted_allocated_bytes', 'preserved_files_verified')}))


if __name__ == '__main__':
    {'inspect': inspect, 'remove': remove}[sys.argv[1]]()
