"""Extend protection for the newly submitted diagnostic and existing L2 trainer caches."""
import hashlib
import json
import os
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parent
rows = json.loads((EVIDENCE / 'protected_files_before.json').read_text())
selected = json.loads((EVIDENCE / 'candidate_files.json').read_text())
paths = {Path(row['path']) for row in rows}
paths.update([Path('/data/ycfeng/tmp/d31_source_event_probe_20261031_02'),
             Path('/data/ycfeng/tmp/d31_source_event_probe_20261031_02/stage'),
             Path('/data/ycfeng/tmp/d31_source_event_probe_20261031_02/stage/manifest.json'),
             Path('/data/ycfeng/tmp/d31_l2_trainer_consumption_20261031_01'),
             Path('/data/ycfeng/tmp/step5_d31_profiles_20261026')])
cache_root = Path('/data/ycfeng/tmp/d31_l2_trainer_consumption_20261031_01')
cache_paths = []
for directory, dirs, files in os.walk(cache_root, followlinks=False):
    dirs[:] = [name for name in dirs if not Path(directory, name).is_symlink()]
    for name in files:
        path = Path(directory, name)
        if path.is_file() and not path.is_symlink():
            cache_paths.append(path)
            assert len(cache_paths) <= 4096
paths.update(cache_paths)
launchers = []
for pid in [1352257, 1468449, 1965600, 1965603]:
    proc = Path('/proc') / str(pid)
    if not proc.exists():
        assert pid in [1965600, 1965603], pid
        launchers.append({'pid': pid, 'exists': False, 'observation': 'Process absent; no job status inferred or job control performed'})
        continue
    cmd = (proc / 'cmdline').read_bytes().decode(errors='replace').split('\x00')
    command_paths = [arg for arg in cmd if arg.startswith('/data/ycfeng/tmp/')]
    launchers.append({'pid': pid, 'exists': True, 'stat_starttime': (proc / 'stat').read_text().rsplit(')', 1)[1].split()[19],
                     'command_paths': command_paths, 'cwd': os.readlink(proc / 'cwd')})
    for value in command_paths:
        if Path(value).exists():
            paths.add(Path(value))
protected = []
for path in sorted(paths):
    assert path.exists(), str(path)
    assert not any(Path(row['path']).is_relative_to(path) for row in selected)
    value = path.lstat()
    row = {'path': str(path), 'bytes': value.st_size, 'allocated_bytes': value.st_blocks * 512,
           'device': value.st_dev, 'inode': value.st_ino, 'links': value.st_nlink,
           'mode': value.st_mode, 'mtime_ns': value.st_mtime_ns, 'ctime_ns': value.st_ctime_ns}
    if path.is_file() and value.st_size <= 4 * 1024 * 1024:
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        row['sha256'] = digest.hexdigest()
    protected.append(row)
(EVIDENCE / 'protected_files_before.json').write_text(json.dumps(protected, indent=2) + '\n')
(EVIDENCE / 'protected_launchers_before.json').write_text(json.dumps(launchers, indent=2) + '\n')
(EVIDENCE / 'l2_cache_files_before.json').write_text(json.dumps([row for row in protected if row['path'] in {str(path) for path in cache_paths}], indent=2) + '\n')
print('PROTECTED', len(protected), 'L2_ROOT_FILES', len(cache_paths), 'LAUNCHERS', len(launchers))
