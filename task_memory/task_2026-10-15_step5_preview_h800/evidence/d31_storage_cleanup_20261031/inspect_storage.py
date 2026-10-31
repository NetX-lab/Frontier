"""Inspect only D31 roots with exact current-task references; never mutate scratch."""
import datetime
import json
import os
import platform
import re
import stat
import sys
from pathlib import Path

REPO = Path('/data/ycfeng/Frontier/.worktrees/step5-preview')
TASK = REPO / 'task_memory/task_2026-10-15_step5_preview_h800'
EVIDENCE = TASK / 'evidence/d31_storage_cleanup_20261031'
SCRATCH = Path('/data/ycfeng/tmp')
PRESERVED = {
    'd31_direct_profiling_20261031_01', 'd31_gpu_direct_20261031_01',
    'd31_l2_linear_20261030_01', 'd31_h20032_supplement_20261030_01',
    'd31_h20064_supplement_20261030_01', 'd31_inventory_20261030',
    'd31_item2b_env_20261029',
}

def write(name, value):
    (EVIDENCE / name).write_text(json.dumps(value, indent=2) + '\n')

def disk():
    value = os.statvfs(SCRATCH)
    return {'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'host': platform.node(), 'python': sys.version, 'executable': sys.executable,
            'total_bytes': value.f_blocks * value.f_frsize,
            'available_bytes': value.f_bavail * value.f_frsize,
            'free_bytes': value.f_bfree * value.f_frsize,
            'available_inodes': value.f_favail}

write('disk_before.json', disk())
refs = {}
for document in sorted(TASK.glob('*.md')):
    for number, line in enumerate(document.read_text().splitlines(), 1):
        for match in re.finditer(r'/data/ycfeng/tmp/([A-Za-z0-9_.-]+)([^\s`"<>]*?)?(?=[\s`"<>]|$)', line):
            name = match.group(1)
            if name.startswith('d31'):
                refs.setdefault(name, []).append({'document': str(document.relative_to(REPO)),
                                                 'line': number, 'text': line[:1400]})
write('task_references.json', refs)
results = []
large = []
for entry in sorted(os.scandir(SCRATCH), key=lambda item: item.name):
    if not entry.name.startswith('d31') or not entry.is_dir(follow_symlinks=False):
        continue
    row = {'name': entry.name, 'path': entry.path, 'task_references': len(refs.get(entry.name, []))}
    if entry.name in PRESERVED:
        row['decision'] = 'preserved_explicitly_or_active_operations'
    elif entry.name not in refs:
        row['decision'] = 'not_walked_no_exact_task_reference'
    else:
        count = total = allocated = 0
        cache_count = cache_bytes = 0
        excluded = []
        for directory, dirs, files in os.walk(entry.path, followlinks=False):
            blocked = [name for name in dirs if name in {'.git', 'clean16d83e79'} or
                       'cache' in name.lower() or name.startswith('clean') or
                       Path(directory, name).is_symlink()]
            for name in blocked:
                dirs.remove(name)
                excluded.append(str(Path(directory, name)))
            for name in files:
                path = Path(directory, name)
                value = path.lstat()
                if not stat.S_ISREG(value.st_mode):
                    continue
                if 'cache' in name.lower() or path.suffix in {'.pkl', '.pickle', '.joblib', '.so', '.whl'}:
                    cache_count += 1
                    cache_bytes += value.st_size
                    continue
                count += 1
                total += value.st_size
                allocated += value.st_blocks * 512
                if value.st_size >= 1048576:
                    large.append({'path': str(path), 'root': entry.name,
                                  'bytes': value.st_size, 'allocated_bytes': value.st_blocks * 512,
                                  'device': value.st_dev, 'inode': value.st_ino,
                                  'links': value.st_nlink, 'mtime_ns': value.st_mtime_ns,
                                  'ctime_ns': value.st_ctime_ns})
        row.update(decision='metadata_only_exact_task_reference', files=count, bytes=total,
                   allocated_bytes=allocated, excluded_directories=excluded,
                   preserved_binary_files=cache_count, preserved_binary_bytes=cache_bytes)
    results.append(row)
write('scoped_inventory.json', results)
write('large_files.json', sorted(large, key=lambda item: item['bytes'], reverse=True))
for row in sorted(results, key=lambda item: item.get('bytes', 0), reverse=True):
    if row.get('bytes', 0) >= 1048576:
        print(row['name'], row['files'], row['bytes'], row['decision'])
print('LARGE_FILES', len(large), 'BYTES', sum(row['bytes'] for row in large))
print('PRESERVED', [row['name'] for row in results if row['decision'].startswith('preserved')])
print('UNOWNED_ROOTS_NOT_WALKED', sum(row['decision'].startswith('not_walked') for row in results))
