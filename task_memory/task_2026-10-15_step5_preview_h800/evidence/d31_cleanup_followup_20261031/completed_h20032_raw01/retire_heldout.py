"""Retire the single verified local held-out duplicate; never replay this script."""
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import subprocess

EVIDENCE = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_cleanup_followup_20261031/completed_h20032_raw01')
inspection = json.loads((EVIDENCE / 'inspection.json').read_text())
selected = [r for r in inspection['raw'] if r['decision'] == 'RETIRE_LOCAL_DUPLICATE']
assert len(selected) == 1
selected = selected[0]
candidate = Path(selected['path'])
assert candidate == Path(inspection['scope']) / 'artifacts/heldout/moe/compute/h200/stepfun-ai/Step-5-Preview/moe_kernel_only.csv'
assert selected['fresh_local_sha256'] == selected['sha256']
assert selected['remote_stat']['size'] == selected['bytes']
assert not (EVIDENCE / 'deletion_receipt.jsonl').exists()


def stat(path):
    item = path.lstat()
    result = dict(path=str(path), device=item.st_dev, inode=item.st_ino,
                  size=item.st_size, allocated_bytes=item.st_blocks * 512,
                  mtime_ns=item.st_mtime_ns, ctime_ns=item.st_ctime_ns,
                  mode=item.st_mode, links=item.st_nlink, uid=item.st_uid, gid=item.st_gid)
    if path.is_symlink():
        result['target'] = os.readlink(path)
    return result


def check_preserved():
    checked = []
    for record in inspection['inventory'] + inspection['protected_external']:
        if record['path'] == str(candidate):
            continue
        assert stat(Path(record['path'])) == record, record['path']
        checked.append(record['path'])
    return len(set(checked))


scan = '''import json,os,sys
from pathlib import Path
matches=[];denied=[];inspected=0
for p in Path('/proc').iterdir():
 if not p.name.isdigit():continue
 try:
  for fd in (p/'fd').iterdir():
   try:
    target=os.readlink(fd)
    if target==sys.argv[1] or target==sys.argv[1]+' (deleted)':matches.append(dict(pid=int(p.name),fd=fd.name,target=target))
   except FileNotFoundError:pass
  inspected+=1
 except PermissionError:denied.append(int(p.name))
 except FileNotFoundError:pass
print(json.dumps(dict(euid=os.geteuid(),inspected_processes=inspected,matches=matches,denied=denied)))
'''
scan_command = ['sudo', '-n', '/usr/bin/python3', '-c', scan, str(candidate)]
fd_check = json.loads(subprocess.run(scan_command, capture_output=True, text=True, check=True, timeout=30).stdout)
assert fd_check['euid'] == 0 and not fd_check['matches'] and not fd_check['denied']
preserved_before = check_preserved()
assert stat(candidate) == selected['stat']
processes = []
for original in inspection['processes']:
    path = Path('/proc') / str(original['pid'])
    current = dict(pid=original['pid'], exists=path.exists())
    if path.exists():
        current['start_ticks'] = (path / 'stat').read_text().rsplit(')', 1)[1].split()[19]
        current['cmdline'] = (path / 'cmdline').read_text().replace('\0', ' ')
        assert original['exists'] and current['start_ticks'] == original['start_ticks']
        assert current['cmdline'] == original['cmdline']
    processes.append(current)
with (EVIDENCE / 'deletion_receipt.jsonl').open('x') as journal:
    before = dict(event='VALIDATED_BEFORE_UNLINK', at_utc=datetime.now(timezone.utc).isoformat(),
                  candidate=selected, fd_check=fd_check, scan_command=scan_command,
                  preserved_files=preserved_before, processes=processes)
    journal.write(json.dumps(before) + '\n')
    journal.flush()
    os.fsync(journal.fileno())
    assert stat(candidate) == selected['stat']
    candidate.unlink()
    after = dict(event='UNLINKED', at_utc=datetime.now(timezone.utc).isoformat(), path=str(candidate),
                 logical_bytes=selected['bytes'], allocated_bytes=selected['stat']['allocated_bytes'])
    journal.write(json.dumps(after) + '\n')
    journal.flush()
    os.fsync(journal.fileno())
assert not candidate.exists()
preserved_after = check_preserved()
assert preserved_before == preserved_after
result = dict(status='PASS', at_utc=datetime.now(timezone.utc).isoformat(), deleted_count=1,
              logical_bytes=selected['bytes'], allocated_bytes=selected['stat']['allocated_bytes'],
              deleted_paths=[str(candidate)], recovery_cloud_path=selected['cloud_path'],
              recovery_ssh_host='shai-ycfeng', recovery_ssh_path=selected['remote_path'],
              verified_sha256=selected['sha256'], prior_full_remote_hash_reused=True,
              unchanged_scope_files=len(inspection['inventory']) - 1,
              unchanged_distinct_protected_files=preserved_after,
              retained=[r for r in inspection['raw'] if r['decision'] != 'RETIRE_LOCAL_DUPLICATE'],
              protected_processes=processes, processes_controlled=0, cloud_mutations=0,
              uploads=0, previous_deletions_replayed=0, main_documents_modified=False,
              git_stage_or_commit_performed=False,
              accounting='Sum of pre-unlink st_blocks * 512 for one single-link regular file; no host-wide free-space delta claim.')
with (EVIDENCE / 'result.json').open('x') as stream:
    json.dump(result, stream, indent=2)
    stream.write('\n')
    stream.flush()
    os.fsync(stream.fileno())
print(json.dumps({k: result[k] for k in ['status', 'deleted_count', 'allocated_bytes', 'logical_bytes', 'unchanged_distinct_protected_files']}))
