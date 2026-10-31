"""Read process path references only; never read credentials or control processes."""
import datetime
import json
import os
import sys
import re
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parent
processes = []
denied = []
count = 0
for proc in Path('/proc').iterdir():
    if not proc.name.isdigit():
        continue
    count += 1
    row = {'pid': int(proc.name), 'references': [], 'denied_fields': []}
    try:
        status = (proc / 'status').read_text()
        row['uid'] = int(next(line for line in status.splitlines() if line.startswith('Uid:')).split()[1])
    except (OSError, StopIteration):
        row['uid'] = None
    for field in ('cwd', 'exe'):
        try:
            value = os.readlink(proc / field)
            if '/data/ycfeng/tmp/' in value or 'step5' in value:
                row['references'].append({'kind': field, 'path': value})
        except PermissionError:
            row['denied_fields'].append(field)
        except (FileNotFoundError, ProcessLookupError):
            pass
    try:
        for arg in (proc / 'cmdline').read_bytes().decode(errors='replace').split('\x00'):
            for match in re.finditer(r'/data/ycfeng/tmp/[A-Za-z0-9_./-]+', arg):
                row['references'].append({'kind': 'command_path', 'path': match.group(0)})
    except PermissionError:
        row['denied_fields'].append('cmdline')
    except (FileNotFoundError, ProcessLookupError):
        pass
    try:
        for fd in (proc / 'fd').iterdir():
            try:
                value = os.readlink(fd)
                if '/data/ycfeng/tmp/' in value:
                    row['references'].append({'kind': 'open_file', 'path': value})
            except PermissionError:
                row['denied_fields'].append('fd_link')
            except (FileNotFoundError, ProcessLookupError):
                pass
    except PermissionError:
        row['denied_fields'].append('fd')
    except (FileNotFoundError, ProcessLookupError):
        pass
    try:
        for line in (proc / 'maps').read_text(errors='replace').splitlines():
            fields = line.split(maxsplit=5)
            if len(fields) > 5 and '/data/ycfeng/tmp/' in fields[5]:
                row['references'].append({'kind': 'mapped_file', 'path': fields[5]})
    except PermissionError:
        row['denied_fields'].append('maps')
    except (FileNotFoundError, ProcessLookupError):
        pass
    if row['references']:
        processes.append(row)
    if row['denied_fields']:
        denied.append({'pid': row['pid'], 'uid': row['uid'], 'fields': sorted(set(row['denied_fields']))})
value = {'timestamp': datetime.datetime.now(datetime.timezone.utc).isoformat(),
         'inspector_uid': os.getuid(), 'processes_seen': count,
         'denied': denied, 'processes_with_path_references': processes,
         'limitation': 'Point-in-time snapshot; environments not read; future launches are not observable.'}
name = 'active_references_root.json' if os.getuid() == 0 else 'active_references_user.json'
if len(sys.argv) > 1:
    name = sys.argv[1]
(EVIDENCE / name).write_text(json.dumps(value, indent=2) + '\n')
print('PROCESS_SNAPSHOT', count, 'DENIED', len(denied), 'INSPECTOR_UID', os.getuid())
print('D31_ROOTS', sorted({row['path'].split('/data/ycfeng/tmp/', 1)[1].split('/', 1)[0]
                         for proc in processes for row in proc['references']
                         if '/data/ycfeng/tmp/d31' in row['path']}))
