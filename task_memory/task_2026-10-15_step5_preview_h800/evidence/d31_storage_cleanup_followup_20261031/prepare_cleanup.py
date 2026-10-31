"""Build a fixed deletion proposal with local SHA256 and preserved-path evidence."""
import datetime
import hashlib
import json
import os
import stat
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parent
TASK = EVIDENCE.parent.parent
PRIOR = EVIDENCE.parent / 'd31_storage_cleanup_20261031'
ROOT = Path('/data/ycfeng/tmp/d31_fidelity_dde')

def write(name, value):
    (EVIDENCE / name).write_text(json.dumps(value, indent=2) + '\n')

def facts(path):
    value = path.lstat()
    return {'path': str(path), 'bytes': value.st_size, 'allocated_bytes': value.st_blocks * 512,
            'device': value.st_dev, 'inode': value.st_ino, 'links': value.st_nlink,
            'mode': value.st_mode, 'mtime_ns': value.st_mtime_ns, 'ctime_ns': value.st_ctime_ns}

def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()

def safe_path(path):
    assert path.is_relative_to(ROOT) and '/cases/' in str(path) and '/metrics/' in str(path)
    assert path.suffix == '.jsonl' and path.stat().st_size >= 1048576
    for ancestor in [path, *path.parents]:
        assert not ancestor.is_symlink(), str(ancestor)
    assert not any('cache' in component.lower() for component in path.parts)

inventory = json.loads((PRIOR / 'large_files.json').read_text())
selected = [row for row in inventory if row['root'] == ROOT.name and row['path'].endswith('.jsonl')
            and '/cases/' in row['path'] and '/metrics/' in row['path']]
assert len(selected) == 96
archive_members = json.loads((PRIOR / 'preferred_archive_members.json').read_text())
lookup = {(row['key_bytes'], row['key_sha256']): row for row in reversed(archive_members)}
rows = []
for old in selected:
    path = Path(old['path'])
    safe_path(path)
    before = facts(path)
    assert stat.S_ISREG(before['mode']) and before['links'] == 1
    assert all(before[key] == old[key] for key in ['bytes', 'device', 'inode', 'mtime_ns', 'ctime_ns'])
    sha256 = digest(path)
    assert before == facts(path), str(path)
    member = lookup.get((before['bytes'], sha256))
    assert member is not None, str(path)
    assert member['archive'] == '/mnt/ws-jfs/ycfeng/step5_archives/local_space_20261030_01/d31_item4_family_fidelity.tar.gz'
    before.update(sha256=sha256, restoration={key: member[key] for key in
                  ['archive', 'archive_sha256', 'member', 'sha256', 'bytes']})
    rows.append(before)
write('candidate_files.json', rows)
write('deletion_plan.json', {'files': len(rows), 'logical_bytes': sum(row['bytes'] for row in rows),
     'allocated_bytes': sum(row['allocated_bytes'] for row in rows), 'root': str(ROOT),
     'attribution': 'test_report_2026-10-26_h200_profile_plan.md, completed fresh baseline/candidate 77/77 identical',
     'scope': 'Only existing prior-inventory JSONL ledgers; no directories, caches, logs or summaries'})
retained = []
for directory, dirs, files in os.walk(ROOT, followlinks=False):
    assert len(retained) < 20000
    dirs[:] = [name for name in dirs if not Path(directory, name).is_symlink() and 'cache' not in name.lower()]
    for name in files:
        path = Path(directory, name)
        if str(path) not in {row['path'] for row in rows} and not path.is_symlink():
            retained.append(facts(path))
write('retained_files_before.json', retained)
ready = json.loads(Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01/ready_packages01.json').read_text())
protected = {row['path'] for row in json.loads((PRIOR / 'final_verification.json').read_text())['protected_roots']}
protected.update(['/data/ycfeng/tmp/d31_source_event_probe_20261031_01',
 '/data/ycfeng/tmp/d31_prefill_source_followup_20261031_01',
 '/data/ycfeng/tmp/d31_item2b_analysis_20261029', '/data/ycfeng/tmp/d31_moe_stages_20261030',
 '/data/ycfeng/tmp/d31_item2b_curves_20261030',
 '/data/ycfeng/tmp/stepmind-env', str(TASK), str(TASK.parent.parent / '.git')])
for package in ready['packages']:
    protected.update([package['stage'], package['ops'], package['source']['repository']])
    protected.add(str(Path(package['stage']) / 'manifest.json'))
    for name in ['profile_artifacts/moe_inputs_train.json', 'profile_artifacts/moe_inputs_heldout.json']:
        path = Path(package['stage']) / name
        if path.is_file():
            protected.add(str(path))
protection = []
for name in sorted(protected):
    path = Path(name)
    assert path.exists(), name
    assert not any(Path(row['path']).is_relative_to(path) for row in rows)
    row = facts(path)
    if path.is_file() and path.stat().st_size <= 4 * 1024 * 1024:
        row['sha256'] = digest(path)
    protection.append(row)
write('protected_files_before.json', protection)
write('original_decode_stages.json', [package for package in ready['packages'] if 'moe_decode' in package['label']])
launchers = []
for pid in [1352257, 1468449]:
    proc = Path('/proc') / str(pid)
    assert proc.exists(), pid
    cmd = (proc / 'cmdline').read_bytes().decode(errors='replace').split('\x00')
    paths = [arg for arg in cmd if arg.startswith('/data/ycfeng/tmp/')]
    launchers.append({'pid': pid, 'stat_starttime': (proc / 'stat').read_text().rsplit(')',1)[1].split()[19],
                     'command_paths': paths, 'cwd': os.readlink(proc / 'cwd')})
write('protected_launchers_before.json', launchers)
fs = os.statvfs(ROOT)
write('disk_before.json', {'timestamp_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
     'available_bytes': fs.f_bavail * fs.f_frsize, 'free_bytes': fs.f_bfree * fs.f_frsize})
print('MATCHED', len(rows), 'LOGICAL', sum(row['bytes'] for row in rows),
      'ALLOCATED', sum(row['allocated_bytes'] for row in rows))
print('RETAINED', len(retained), 'PROTECTED', len(protection), 'LAUNCHERS', len(launchers))
