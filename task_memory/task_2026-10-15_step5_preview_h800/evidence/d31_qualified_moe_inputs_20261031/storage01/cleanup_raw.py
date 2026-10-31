"""Remove only five explicitly authorized raw inputs after qualified replacement checks."""

import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shlex
import stat
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path('/data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01')
WORK = ROOT / 'storage_archive01'
INDEX = WORK / 'raw_restoration_index01.json'
RECEIPT = WORK / 'raw_deletion01.json'
INSPECTOR = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_storage_cleanup_current_20261031/cleanup_current.py')


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    with path.open('w') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def small_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(path):
    value = path.lstat()
    return dict(device=value.st_dev, inode=value.st_ino, mode=value.st_mode,
                links=value.st_nlink, logical_bytes=value.st_size,
                allocated_bytes=value.st_blocks * 512,
                mtime_ns=value.st_mtime_ns, ctime_ns=value.st_ctime_ns)


def prepare():
    assert not INDEX.exists() and not RECEIPT.exists()
    export = json.loads((ROOT / 'export_state01.json').read_text())
    assert export['status'] == 'COMPLETE' and len(export['completed']) == 5
    assert not Path('/proc/2970315').exists()
    rows, protected = [], {}
    for entry in export['completed']:
        target = Path(entry['target'])
        assert target.is_relative_to(ROOT) and target.suffixes[-2:] == ['.csv', '.gz']
        source = entry['raw_source']
        raw = Path(source['path'])
        assert raw.is_relative_to(Path('/data/ycfeng/tmp')) and raw.resolve() == raw
        assert '/artifacts/train/moe/' in str(raw) and raw.suffix == '.csv'
        assert 'width64' not in str(raw)
        consumer_path = target.with_suffix('.consumer.json')
        consumer = json.loads(consumer_path.read_text())
        receipt_path = target.with_suffix('.receipt.json')
        receipt = json.loads(receipt_path.read_text())
        assert consumer['status'] == 'PASS' and consumer['target'] == str(target)
        assert consumer['target_sha256'] == entry['target_sha256']
        assert consumer['source_receipt_sha256'] == small_hash(receipt_path)
        assert receipt['raw_source'] == source
        metadata = identity(raw)
        assert stat.S_ISREG(metadata['mode']) and metadata['links'] == 1
        assert metadata['logical_bytes'] == source['bytes']
        exported = datetime.fromisoformat(entry['finished_at_utc']).timestamp()
        assert max(metadata['mtime_ns'], metadata['ctime_ns']) / 1e9 < exported
        collection_path = Path(entry['observations']).parent.parent / 'collection.json'
        collection = json.loads(collection_path.read_text())
        assert source in collection['files'] and collection['status'] == 'ANALYSIS_COMPLETE'
        assert collection['analysis_exit_code'] == 0
        original_root = collection_path.parents[2]
        collector_name = 'collect_completed04.py' if entry['role'] == 'DECODE' else 'collect_completed01.py'
        collector = original_root / collector_name
        collector_source = collector.read_text()
        assert 'assert cloud_hash==local_hash' in collector_source
        remote = source['cloud_path'].replace('/mnt/codesign-exp/ycfeng/', '/mnt/ws-jfs/ycfeng/', 1)
        assert remote.startswith('/mnt/ws-jfs/ycfeng/')
        rows.append(dict(
            path=str(raw), identity=metadata, sha256=source['sha256'],
            remote_path=remote, cloud_path=source['cloud_path'],
            target=str(target), target_sha256=entry['target_sha256'],
            original_collection_path=str(collection_path), original_collection=collection,
            original_collection_sha256=small_hash(collection_path),
            original_cloud_full_hash_evidence=dict(collector=str(collector),
                collector_sha256=small_hash(collector), equality_check='assert cloud_hash==local_hash',
                full_file=True, collected_sha256=source['sha256'],
                collected_at_utc=collection['finished_at_utc']),
            exporter_receipt=str(receipt_path), exporter_receipt_sha256=small_hash(receipt_path),
            exporter_raw_hash_checked=True, exporter_finished_at_utc=entry['finished_at_utc'],
            consumer_path=str(consumer_path), consumer_sha256=small_hash(consumer_path),
            consumer_pass_at_utc=consumer['finished_at_utc'],
        ))
        for p in (target, receipt_path, consumer_path, Path(entry['observations']), collection_path):
            protected[str(p)] = identity(p)
    code = '''import json,pathlib,stat,sys
paths=json.loads(sys.argv[1]); result={}
for name in paths:
 p=pathlib.Path(name)
 assert p.is_relative_to(pathlib.Path('/mnt/ws-jfs/ycfeng')) and p.resolve()==p
 s=p.stat(); assert stat.S_ISREG(s.st_mode)
 result[name]=dict(bytes=s.st_size,device=s.st_dev,inode=s.st_ino,mode=s.st_mode,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns)
print(json.dumps(result))'''
    command = ['timeout', '80s', 'ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
               'shai-ycfeng', 'bash -c ' + shlex.quote('set -eu\nulimit -Sv 31457280\ntimeout 60s python3 -c ' +
               shlex.quote(code) + ' ' + shlex.quote(json.dumps([r['remote_path'] for r in rows])))]
    result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=90)
    remote = json.loads(result.stdout)
    for row in rows:
        row['remote_metadata'] = remote[row['remote_path']]
        assert row['remote_metadata']['bytes'] == row['identity']['logical_bytes']
        collected = datetime.fromisoformat(row['original_collection']['finished_at_utc']).timestamp()
        assert row['remote_metadata']['mtime_ns'] / 1e9 <= collected
    save(INDEX, dict(status='PREPARED', prepared_at_utc=now(), files=rows,
         protected=protected, remote_metadata_command=command,
         remote_metadata_checked_at_utc=now(), original_raw_reuploaded=False,
         authority='Latest explicit user instruction permits exactly the five completed raw_source.path files after all specified replacement, archive, recovery and inactivity conditions.',
         restore='Download each original remote_path to a NEW scratch path, then check its exact bytes and SHA256 before use; never overwrite an active input.'))
    print(json.dumps(dict(status='PREPARED', candidates=len(rows), logical_bytes=sum(r['identity']['logical_bytes'] for r in rows))))


def inspect():
    spec = importlib.util.spec_from_file_location('previous_storage_inspector', INSPECTOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOTS = [r['path'] for r in json.loads(INDEX.read_text())['files']]
    module.launcher = lambda pid: {'not_inspected': True}
    module.inspect_processes()


def remove():
    assert not RECEIPT.exists(), 'Existing deletion receipt must not be replayed.'
    index = json.loads(INDEX.read_text())
    archive = json.loads((ROOT / 'cloud_archive01.json').read_text())
    assert archive['status'] == 'COMPLETE' and len(archive['completed']) == 5
    archived = {r['local_path']: r for r in archive['files']}
    command = ['timeout', '60s', 'sudo', '-n', '/usr/bin/python3', '-B', str(Path(__file__)), 'inspect']
    result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=70)
    snapshot = json.loads(result.stdout)
    save(WORK / 'raw_process_snapshot01.json', snapshot)
    assert snapshot['inspector_uid'] == 0
    receipt = dict(status='CHECKING', started_at_utc=now(), deleted=[], retained=[],
                   restoration_index=str(INDEX), process_command=command,
                   process_snapshot=str(WORK / 'raw_process_snapshot01.json'),
                   released_logical_bytes=0, released_allocated_bytes=0)
    save(RECEIPT, receipt)
    for row in index['files']:
        path = Path(row['path'])
        if snapshot['denied'] or any(r['path'] == str(path) for r in snapshot['references']):
            receipt['retained'].append(dict(path=str(path), reason='Active reference or incomplete process visibility'))
            save(RECEIPT, receipt)
            continue
        assert 0 <= (datetime.now(timezone.utc) - datetime.fromisoformat(snapshot['timestamp_utc'])).total_seconds() < 60
        assert path.resolve() == path and identity(path) == row['identity']
        target = row['target']
        current = archived[target]
        sidecar = str(Path(target).with_suffix('.receipt.json'))
        assert current['status'] == archived[sidecar]['status'] == 'SHA256_VERIFIED'
        assert current['sha256'] == row['target_sha256']
        assert archived[sidecar]['sha256'] == row['exporter_receipt_sha256']
        assert small_hash(Path(row['consumer_path'])) == row['consumer_sha256']
        assert small_hash(Path(row['exporter_receipt'])) == row['exporter_receipt_sha256']
        assert json.loads(Path(row['consumer_path']).read_text())['status'] == 'PASS'
        removal = ['/bin/rm', '--', str(path)]
        subprocess.run(removal, check=True, capture_output=True, text=True, timeout=10)
        assert not path.exists() and not path.is_symlink()
        receipt['deleted'].append(dict(path=str(path), command=removal, deleted_at_utc=now(),
                                       identity=row['identity'], sha256=row['sha256'],
                                       cloud_path=row['cloud_path']))
        receipt['released_logical_bytes'] += row['identity']['logical_bytes']
        receipt['released_allocated_bytes'] += row['identity']['allocated_bytes']
        save(RECEIPT, receipt)
    assert all(identity(Path(p)) == value for p, value in index['protected'].items())
    receipt.update(status='PASS' if not receipt['retained'] else 'RETAINED_UNCERTAIN',
                   finished_at_utc=now(), deleted_file_count=len(receipt['deleted']),
                   retained_file_count=len(receipt['retained']), protected_files_verified=len(index['protected']),
                   original_raw_reuploaded=False, prior_cleanup_repeated=False,
                   directories_deleted=0, process_control=False, gpu_operations=False)
    save(RECEIPT, receipt)
    print(json.dumps({k:receipt[k] for k in ('status','deleted_file_count','retained_file_count',
        'released_logical_bytes','released_allocated_bytes','protected_files_verified')}))


if __name__ == '__main__':
    {'prepare': prepare, 'inspect': inspect, 'remove': remove}[sys.argv[1]]()
