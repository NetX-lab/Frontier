"""Inspect only the completed H20032 raw-file retirement candidates."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import platform
import subprocess
import sys

REPO = Path('/data/ycfeng/Frontier/.worktrees/step5-preview')
TASK = REPO / 'task_memory/task_2026-10-15_step5_preview_h800'
EVIDENCE = TASK / 'evidence/d31_cleanup_followup_20261031/completed_h20032_raw01'
ROOT = Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01/results/item2b_h20032_decode_kernel_only_20261030_01')
WORK = Path(__file__).parent
PRIOR = TASK / 'evidence/d31_cleanup_followup_20261031/completed_h20032_fit01'
SUPPORT = Path('/data/ycfeng/tmp/d31_decode_support_20261031_01/h200_32')
REVIEW = TASK / 'evidence/d31_item2b_decode_collection_20261031/h20032_review01/review_draft.md'


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def stat(path):
    item = path.lstat()
    result = dict(path=str(path), device=item.st_dev, inode=item.st_ino,
                  size=item.st_size, allocated_bytes=item.st_blocks * 512,
                  mtime_ns=item.st_mtime_ns, ctime_ns=item.st_ctime_ns,
                  mode=item.st_mode, links=item.st_nlink, uid=item.st_uid, gid=item.st_gid)
    if path.is_symlink():
        result['target'] = os.readlink(path)
    return result


def save(name, value):
    with (EVIDENCE / name).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


EVIDENCE.mkdir(parents=True, exist_ok=True)
collection = json.loads((ROOT / 'collection.json').read_text())
support = json.loads((SUPPORT / 'command_receipt.json').read_text())
assert collection['status'] == 'ANALYSIS_COMPLETE' and collection['analysis_exit_code'] == 0
assert support['status'] == 'SUPPORT_ANALYSIS_COMPLETE' and support['exit_code'] == 0
assert REVIEW.read_text().startswith('Independent Codex review') and 'Review complete.' in REVIEW.read_text()
previous = json.loads((PRIOR / 'consumer_evidence.json').read_text())
previous_raw = {r['path']: r for r in previous['protected_file_records'] if '/artifacts/' in r['path']}
raw = []
for record in collection['files']:
    path = Path(record['path'])
    assert path.is_relative_to(ROOT) and not path.is_symlink()
    current = stat(path)
    assert all(current[k] == previous_raw[str(path)][k] for k in current)
    assert current['size'] == record['bytes'] and current['links'] == 1
    heldout = '/artifacts/heldout/' in str(path)
    row = dict(record, stat=current, prior_stat_match=True,
               decision='RETIRE_LOCAL_DUPLICATE' if heldout else 'RETAIN_LOCAL_TRAINING_SOURCE',
               remote_path=record['cloud_path'].replace('/mnt/codesign-exp/ycfeng/', '/mnt/ws-jfs/ycfeng/', 1))
    if heldout:
        row['fresh_local_sha256'] = digest(path)
        assert row['fresh_local_sha256'] == record['sha256']
        row['reason'] = 'Evaluation-only raw CSV: original fit, support and independent review complete; retained outputs/models suffice for the current consumer. Original cloud copy is the recovery source.'
    else:
        row['reason'] = 'Production profile assembly/publication remains pending; the existing position-cyclic predictor reads a MoE CSV before using the training path. Retain the original training source for that next step; no replacement production CSV or concrete publication command is established in this finite check.'
    raw.append(row)
assert len(raw) == 2
remote_paths = [r['remote_path'] for r in raw]
remote_code = '''import json,os,pwd,socket,stat
from pathlib import Path
paths = PATHS
rows=[]
for name in paths:
 p=Path(name)
 assert p.is_relative_to('/mnt/ws-jfs/ycfeng') and p.resolve().is_relative_to('/mnt/ws-jfs/ycfeng')
 s=p.lstat()
 assert stat.S_ISREG(s.st_mode)
 rows.append(dict(path=name,resolved=str(p.resolve()),device=s.st_dev,inode=s.st_ino,size=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns,mode=s.st_mode,uid=s.st_uid,gid=s.st_gid))
print(json.dumps(dict(host=socket.gethostname(),user=pwd.getpwuid(os.geteuid()).pw_name,uid=os.geteuid(),files=rows)))
'''.replace('PATHS', repr(remote_paths))
command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', 'shai-ycfeng',
           'ulimit -Sv 31457280; timeout 60s python3 -']
remote_evidence = json.loads((EVIDENCE / 'remote_metadata.json').read_text())
assert remote_evidence['command'] == command and remote_evidence['stdin'] == remote_code
remote_result = remote_evidence['result']
for row, remote_file in zip(raw, remote_result['files']):
    assert row['remote_path'] == remote_file['path']
    assert row['bytes'] == remote_file['size']
    assert remote_file['mtime_ns'] < int(datetime.fromisoformat(collection['finished_at_utc']).timestamp() * 1e9)
    row['remote_stat'] = remote_file

inventory = []
for base, directories, files in os.walk(ROOT, followlinks=False):
    for name in sorted(files):
        inventory.append(stat(Path(base) / name))
assert len([r for r in inventory if r['size'] >= 100 * 1024 * 1024]) == 2
extra = [ROOT / 'collection.json', SUPPORT / 'command_receipt.json', SUPPORT / 'model_sources.json',
         SUPPORT / 'model_index/summary.json', REVIEW]
args = collection['analysis_command']
for flag in ['--train-inputs', '--heldout-inputs', '--predictor-options']:
    extra.append(Path(args[args.index(flag) + 1]))
for p in (SUPPORT / 'model_index/KERNEL_ONLY/cache').iterdir():
    if p.is_symlink() and str(p.resolve()).startswith(str(ROOT) + '/'):
        extra.append(p)
protected = [stat(p) for p in extra]
sources = [ROOT / 'collection.json', PRIOR / 'completion_receipt.json',
           SUPPORT / 'command_receipt.json', REVIEW,
           REPO / 'tests/integration/step5_pd/moe_curve_analysis.py',
           REPO / 'frontier/execution_time_predictor/prediction_family_trainers.py',
           Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01/collect_completed04.py'),
           Path('/data/ycfeng/tmp/d31_decode_support_20261031_01/continue_support02.py')]
source_hashes = [dict(stat(p), sha256=digest(p)) for p in sources]
processes = []
for pid in [3996963, 971950, 982724, 3634682, 2504783]:
    p = Path('/proc') / str(pid)
    item = dict(pid=pid, exists=p.exists())
    if p.exists():
        item.update(cmdline=(p / 'cmdline').read_text().replace('\0', ' '),
                    start_ticks=(p / 'stat').read_text().rsplit(')', 1)[1].split()[19])
    processes.append(item)
assert not processes[0]['exists'] and not processes[1]['exists']
assert all(r['exists'] for r in processes[2:])
candidate = next(r for r in raw if r['decision'] == 'RETIRE_LOCAL_DUPLICATE')
matches, denied, inspected = [], [], 0
for p in Path('/proc').iterdir():
    if not p.name.isdigit():
        continue
    try:
        for fd in (p / 'fd').iterdir():
            try:
                target = os.readlink(fd)
                if target == candidate['path'] or target == candidate['path'] + ' (deleted)':
                    matches.append(dict(pid=int(p.name), fd=fd.name, target=target))
            except FileNotFoundError:
                pass
        inspected += 1
    except PermissionError:
        denied.append(int(p.name))
    except FileNotFoundError:
        pass
root_scan = json.loads((EVIDENCE / 'root_fd_check.json').read_text())
assert root_scan['candidate'] == candidate['path'] and root_scan['euid'] == 0
assert not root_scan['matches'] and not root_scan['denied'] and not matches
save('inspection.json', dict(observed_at_utc=datetime.now(timezone.utc).isoformat(),
     scope=str(ROOT), prior_deleted_path_count=651, previous_deletion_scripts_executed=False,
     python=sys.executable, python_version=platform.python_version(), cwd=str(Path.cwd()),
     euid=os.geteuid(), raw=raw, inventory=inventory, protected_external=protected,
     source_hashes=source_hashes, processes=processes,
     open_fds=dict(inspected_processes=inspected, matches=matches, denied=denied,
                   root_fd_check=root_scan),
     fit_finished_at_utc=collection['analysis_finished_at_utc'],
     support_finished_at_utc=support['finished_at_utc'],
     review_path=str(REVIEW), planned_delete_count=1,
     planned_allocated_bytes=candidate['stat']['allocated_bytes']))
save('collection_receipt.json', collection)
save('support_receipt.json', support)
print(json.dumps(dict(status='PREPARED', files=len(inventory), delete_count=1,
                      allocated_bytes=candidate['stat']['allocated_bytes'],
                      retain_train_bytes=raw[0]['bytes'], open_fds=matches,
                      inaccessible_processes=denied, evidence=str(EVIDENCE))))
