"""Archive the five completed D31 gzip inputs and receipts without changing them."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import stat
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path('/data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01')
WORK = ROOT / 'storage_archive01'
STATE = ROOT / 'cloud_archive01.json'
REMOTE = '/mnt/ws-jfs/ycfeng/frontier/step5_profiling/d31_qualified_moe_inputs_20261031_01'
CLOUD = REMOTE.replace('/mnt/ws-jfs/ycfeng', '/mnt/codesign-exp/ycfeng', 1)
EXPECTED = (
    'h200_32/prefill/moe.csv.gz',
    'h200_32/prefill/moe_kernel_only.csv.gz',
    'h200_32/decode/moe_kernel_only.csv.gz',
    'h200_64/prefill/moe.csv.gz',
    'h200_64/prefill/moe_kernel_only.csv.gz',
)
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
       '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=3', 'shai-ycfeng']


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    temporary = WORK / (path.name + '.writing')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def journal(value):
    with (WORK / 'commands.jsonl').open('a') as stream:
        stream.write(json.dumps(value) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def run(argv, *, stdin=None, seconds=60):
    started = now()
    result = subprocess.run(argv, stdin=stdin, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, timeout=seconds)
    journal(dict(started_at_utc=started, finished_at_utc=now(), argv=argv,
                 returncode=result.returncode, stdout=result.stdout.decode(),
                 stderr=result.stderr.decode()))
    if result.returncode:
        raise RuntimeError(f'Command failed ({result.returncode}); see commands.jsonl')
    return result.stdout.decode()


def remote(command, *, stdin=None, seconds=60):
    script = 'set -eu\nulimit -Sv 31457280\n' + command
    return run(SSH + ['bash -c ' + shlex.quote(script)], stdin=stdin, seconds=seconds)


def identity(path):
    assert path.is_relative_to(ROOT)
    for component in (path, *path.parents):
        if component == ROOT.parent:
            break
        assert not component.is_symlink(), str(component)
    value = path.stat()
    assert stat.S_ISREG(value.st_mode), str(path)
    return dict(device=value.st_dev, inode=value.st_ino, bytes=value.st_size,
                mtime_ns=value.st_mtime_ns, ctime_ns=value.st_ctime_ns)


def update(state):
    verified = [r for r in state['files'] if r['status'] == 'SHA256_VERIFIED']
    state['verified_file_count'] = len(verified)
    state['verified_gzip_count'] = sum(r['kind'] == 'gzip' for r in verified)
    state['verified_receipt_count'] = sum(r['kind'] == 'receipt' for r in verified)
    state['verified_bytes'] = sum(r['bytes'] for r in verified)
    state['uploaded_file_count'] = sum(r['action'] == 'UPLOADED' for r in verified)
    state['uploaded_bytes'] = sum(r['bytes'] for r in verified if r['action'] == 'UPLOADED')
    state['updated_at_utc'] = now()
    cleanup = WORK / 'cleanup01.json'
    if cleanup.exists():
        state['cleanup'] = json.loads(cleanup.read_text())
    save(STATE, state)


def archive_file(state, path, expected_hash, expected_bytes, kind, receipt_path):
    rel = str(path.relative_to(ROOT))
    before = identity(path)
    assert before['bytes'] == expected_bytes, rel
    recorded = next((r for r in state['files'] if r['relative_path'] == rel), None)
    if recorded:
        assert recorded['status'] == 'SHA256_VERIFIED'
        assert recorded['sha256'] == expected_hash and recorded['bytes'] == expected_bytes
        assert recorded['local_identity_after'] == before
        return

    destination = REMOTE + '/' + rel
    quoted = shlex.quote(destination)
    exists = remote(f'if [ -e {quoted} ] || [ -L {quoted} ]; then printf EXISTS; else printf ABSENT; fi').strip()
    action = 'REUSED_EXISTING'
    if exists == 'ABSENT':
        # Exclusive creation preserves both verified uploads and interrupted copies.
        copier = (
            'import os,pathlib,shutil,sys; '
            'p=pathlib.Path(sys.argv[1]); root=pathlib.Path(sys.argv[2]); '
            'assert p.is_relative_to(root); '
            'assert root.resolve()==root; '
            'p.parent.mkdir(parents=True,exist_ok=True); '
            'assert p.parent.resolve()==p.parent; '
            'fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o644); '
            'out=os.fdopen(fd,"wb"); '
            'shutil.copyfileobj(sys.stdin.buffer,out,1024*1024); '
            'out.flush(); os.fsync(out.fileno()); out.close()'
        )
        print(f'UPLOADING {rel} {expected_bytes}', flush=True)
        with path.open('rb') as source:
            remote('timeout 1800s python3 -c ' + shlex.quote(copier) + ' ' +
                   quoted + ' ' + shlex.quote(REMOTE), stdin=source, seconds=1830)
        action = 'UPLOADED'
    else:
        assert exists == 'EXISTS'
        prior_commands = [json.loads(line) for line in (WORK / 'commands.jsonl').read_text().splitlines()]
        if any(r['returncode'] == 0 and 'shutil.copyfileobj' in r['argv'][-1]
               and destination in r['argv'][-1] for r in prior_commands):
            action = 'UPLOADED'

    verify_command = (
        f'test ! -L {quoted}\ntest -f {quoted}\n'
        f'stat -c %s -- {quoted}\nset -o pipefail\n'
        f'timeout 300s dd if={quoted} bs=8M status=none | timeout 300s sha256sum'
    )
    output = remote(verify_command, seconds=330).splitlines()
    remote_size, remote_hash = int(output[0]), output[1].split()[0]
    assert remote_size == expected_bytes and remote_hash == expected_hash, rel
    after = identity(path)
    assert after == before, f'Local input changed during upload: {rel}'
    state['files'].append(dict(
        relative_path=rel, local_path=str(path), remote_path=destination,
        cloud_path=CLOUD + '/' + rel, kind=kind, bytes=expected_bytes,
        sha256=remote_hash, expected_sha256=expected_hash,
        expected_sha256_source=str(receipt_path) if kind == 'gzip' else 'local receipt bytes',
        status='SHA256_VERIFIED', action=action, verified_at_utc=now(),
        verification_command=verify_command, local_identity_before=before,
        local_identity_after=after, local_preserved=True,
    ))
    update(state)
    print(f'VERIFIED {rel} {expected_bytes} {remote_hash}', flush=True)


def main():
    WORK.mkdir(exist_ok=True)
    with (WORK / 'archive.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = json.loads(STATE.read_text()) if STATE.exists() else dict(
            status='WAITING_FOR_EXPORT', started_at_utc=now(),
            local_root=str(ROOT), ssh_host='shai-ycfeng', remote_root=REMOTE,
            cloud_root=CLOUD, expected_gzip_files=list(EXPECTED),
            expected_total_file_count=10, files=[], completed=[],
            local_inputs_preserved=True, exporter_pid=2970315,
            python=sys.version, executable=sys.executable,
        )
        assert state['remote_root'] == REMOTE and state['expected_gzip_files'] == list(EXPECTED)
        if not state.get('destination_initialized'):
            initialize = (
                'import os,pathlib,sys; p=pathlib.Path(sys.argv[1]); '
                'assert p.is_relative_to(pathlib.Path("/mnt/ws-jfs/ycfeng")); '
                'assert p.parent.resolve()==p.parent; p.mkdir(); '
                'os.chown(p,int(os.environ["SUDO_UID"]),int(os.environ["SUDO_GID"]))'
            )
            remote('sudo -n python3 -c ' + shlex.quote(initialize) + ' ' + shlex.quote(REMOTE))
            state['destination_initialized'] = True
            state['destination_created_at_utc'] = now()
        update(state)
        try:
            while True:
                try:
                    export = json.loads((ROOT / 'export_state01.json').read_text())
                except json.JSONDecodeError:
                    # The exporter rewrites this small JSON in place after each receipt.
                    if not Path('/proc/2970315').exists():
                        raise
                    time.sleep(15)
                    continue
                entries = {str(Path(r['target']).relative_to(ROOT)): r for r in export['completed']}
                assert set(entries) <= set(EXPECTED)
                state['export_status'] = export['status']
                state['export_completed_count'] = len(entries)
                for rel in EXPECTED:
                    if rel not in entries or rel in state['completed']:
                        continue
                    entry = entries[rel]
                    assert entry['status'] == 'EXPORTED_FIELDS_VERIFIED'
                    target = ROOT / rel
                    receipt_path = target.with_suffix('.receipt.json')
                    receipt_before = identity(receipt_path)
                    receipt_bytes = receipt_path.read_bytes()
                    receipt = json.loads(receipt_bytes)
                    assert all(receipt.get(k) == v for k, v in entry.items())
                    archive_file(state, target, receipt['target_sha256'],
                                 receipt['compressed_bytes'], 'gzip', receipt_path)
                    assert receipt_before == identity(receipt_path)
                    archive_file(state, receipt_path, hashlib.sha256(receipt_bytes).hexdigest(),
                                 len(receipt_bytes), 'receipt', receipt_path)
                    assert receipt_before == identity(receipt_path)
                    state['completed'].append(rel)
                    update(state)
                if len(state['completed']) == len(EXPECTED):
                    for record in state['files']:
                        assert identity(Path(record['local_path'])) == record['local_identity_after']
                    state['status'] = 'COMPLETE'
                    state.pop('error', None)
                    state['finished_at_utc'] = now()
                    update(state)
                    print(json.dumps({k: state[k] for k in (
                        'status', 'verified_file_count', 'verified_bytes', 'uploaded_file_count',
                        'uploaded_bytes', 'verified_gzip_count', 'verified_receipt_count')}), flush=True)
                    return
                if not Path('/proc/2970315').exists():
                    raise RuntimeError('Exporter exited before all five completion records were available')
                state['status'] = 'WAITING_FOR_EXPORT'
                update(state)
                time.sleep(15)
        except Exception as error:
            state['status'] = 'FAILED'
            state['error'] = f'{type(error).__name__}: {error}'
            update(state)
            raise


if __name__ == '__main__':
    main()
