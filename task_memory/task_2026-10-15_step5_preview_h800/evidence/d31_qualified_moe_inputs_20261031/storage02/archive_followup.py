"""Archive the sixth D31 input and record the eleven authorized cleanup paths."""
import concurrent.futures
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import stat
import sys
from datetime import datetime, timezone

ROOT = Path('/data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01')
WORK = ROOT / 'storage_archive02'
REMOTE = '/mnt/ws-jfs/ycfeng/frontier/step5_profiling/d31_qualified_moe_inputs_20261031_01'
PREVIOUS = ROOT / 'storage_archive01/archive.py'
TARGET = ROOT / 'h200_64/decode/moe_kernel_only.csv.gz'
SHA = 'e584e06e00976cb40204e2fe979f29354199a97976192d984ea846bbdab86f14'
BYTES = 1152427928
SOURCE_BASES = {
    'original': Path('/data/ycfeng/tmp/d31_direct_profiling_20261031_01/results/item2b_h20064_decode_kernel_only_20261030_01'),
    'width64': Path('/data/ycfeng/tmp/d31_h20064_width64_20261031_01/results/item2b_h20064_decode_width64_20261031_01'),
}

def now():
    return datetime.now(timezone.utc).isoformat()

def save(name, value):
    with (WORK / name).open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def identity(path):
    path = Path(path)
    assert (path.is_relative_to('/data/ycfeng/tmp') or path == Path(
        '/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_qualified_moe_inputs_20261031/export_qualified_frames01.py'))
    assert path.resolve() == path
    s = path.lstat()
    assert stat.S_ISREG(s.st_mode)
    return dict(device=s.st_dev, inode=s.st_ino, mode=s.st_mode, links=s.st_nlink,
                bytes=s.st_size, allocated_bytes=s.st_blocks * 512,
                mtime_ns=s.st_mtime_ns, ctime_ns=s.st_ctime_ns)

def archive_module():
    spec = importlib.util.spec_from_file_location('storage01_archive', PREVIOUS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.WORK = WORK
    return module

def upload(row):
    path = Path(row['path'])
    assert identity(path) == row['identity']
    module = archive_module()
    module.ROOT = path.parent
    module.REMOTE = str(Path(row['remote_path']).parent)
    module.CLOUD = module.REMOTE.replace('/mnt/ws-jfs/ycfeng/', '/mnt/codesign-exp/ycfeng/', 1)
    state = {'files': []}
    module.archive_file(state, path, row['sha256'], row['identity']['bytes'], row['kind'], path)
    assert identity(path) == row['identity']
    result = state['files'][0]
    result['expected_sha256_source'] = row.get('hash_source', 'Local SHA256 before upload')
    return result

def prepare():
    manifest_path = ROOT / 'h20064_decode_preparation01/manifest.json'
    manifest = json.loads(manifest_path.read_text())
    receipt_path = TARGET.with_suffix('.receipt.json')
    receipt = json.loads(receipt_path.read_text())
    consumer_path = TARGET.with_suffix('.consumer.json')
    consumer = json.loads(consumer_path.read_text())
    assert receipt['status'] == 'EXPORTED_FIELDS_VERIFIED'
    assert receipt['target'] == consumer['target'] == str(TARGET)
    assert receipt['target_sha256'] == consumer['target_sha256'] == SHA
    assert receipt['compressed_bytes'] == BYTES == TARGET.stat().st_size
    assert consumer['status'] == 'PASS' and consumer['complete_physical_contract']
    assert consumer['source_receipt_sha256'] == digest(receipt_path)
    assert receipt['manifest'] == {'path': str(manifest_path), 'sha256': digest(manifest_path)}
    assert receipt['heldout_rows_promoted'] == consumer['heldout_rows_promoted'] == 0
    before = identity(TARGET)
    assert digest(TARGET) == SHA and identity(TARGET) == before
    files, raw, admitted, protected = {}, [], [], {}

    def add(path, remote_path, kind, expected=None):
        path = Path(path)
        meta = identity(path)
        value = digest(path) if path != TARGET else SHA
        assert not expected or value == expected, str(path)
        assert meta == identity(path)
        files[str(path)] = dict(path=str(path), remote_path=remote_path, kind=kind,
                                sha256=value, identity=meta)
        protected[str(path)] = meta

    for path, kind in [(TARGET, 'gzip'), (receipt_path, 'receipt'), (consumer_path, 'consumer')]:
        add(path, REMOTE + '/' + str(path.relative_to(ROOT)), kind)
    for path in sorted(manifest_path.parent.iterdir()):
        assert path.is_file() and path.stat().st_size < 10000000
        add(path, REMOTE + '/' + str(path.relative_to(ROOT)), 'preparation_evidence')
    assert {s['name'] for s in manifest['sources']} == set(SOURCE_BASES)
    for source in manifest['sources']:
        base = SOURCE_BASES[source['name']]
        assert Path(source['collection']['path']) == base / 'collection.json'
        collection = json.loads((base / 'collection.json').read_text())
        summary = json.loads(Path(source['summary']['path']).read_text())
        assert collection['status'] == 'ANALYSIS_COMPLETE' and collection['analysis_exit_code'] == 0
        assert all(p['fitted'] for p in summary['partitions'])
        for key in ('collection', 'summary', 'observations', 'train_inputs', 'heldout_inputs', 'heldout_predictions'):
            ref = source[key]
            dest = REMOTE + '/storage_archive02/recovery/' + source['name'] + '/' + key + Path(ref['path']).suffix
            add(ref['path'], dest, 'source_recovery', ref['sha256'])
        for split in ('train', 'heldout'):
            ref = source['raw_' + split]
            path = base / 'artifacts' / split / 'moe/compute/h200/stepfun-ai/Step-5-Preview/moe_kernel_only.csv'
            assert ref['path'] == str(path) and ref in collection['files']
            assert summary['input_csv_sha256'][str(path)] == ref['sha256']
            meta = identity(path)
            assert meta['bytes'] == ref['bytes'] and meta['links'] == 1
            assert max(meta['mtime_ns'], meta['ctime_ns']) / 1e9 < datetime.fromisoformat(collection['analysis_finished_at_utc']).timestamp()
            if split == 'train':
                match = next(s for s in receipt['source_generations'] if s['source'] == source['name'])
                assert match['sha256'] == ref['sha256']
            remote = ref['cloud_path'].replace('/mnt/codesign-exp/ycfeng/', '/mnt/ws-jfs/ycfeng/', 1)
            assert remote.startswith('/mnt/ws-jfs/ycfeng/')
            raw.append(dict(**ref, identity=meta, kind='raw', source=source['name'], split=split,
                            remote_path=remote, source_collection=source['collection'],
                            local_hash_evidence='Completed analysis input_csv_sha256; unchanged inode timestamps since analysis; training raw also checked by final exporter'))
        analysis = base / 'analysis01'
        for p in (analysis / 'KERNEL_ONLY/cache').glob('*.pkl'):
            protected[str(p)] = identity(p)
        for p in [analysis / 'KERNEL_ONLY/partitions.json', analysis / 'predictor_config.json']:
            add(p, REMOTE + '/storage_archive02/recovery/' + source['name'] + '/' + p.name, 'source_recovery')
        command = collection['analysis_command']
        for flag in ('--predictor-options',):
            p = Path(command[command.index(flag) + 1])
            if str(p) not in files:
                add(p, REMOTE + '/storage_archive02/recovery/' + p.name, 'source_recovery')
        p = Path(next(v for v in command if v.endswith('/moe_curve_analysis01.py')))
        add(p, REMOTE + '/storage_archive02/recovery/' + source['name'] + '/' + p.name, 'recovery_source')
        if source['name'] == 'width64':
            operators = ['moe_gating_linear', 'moe_gating_routing_topk', 'moe_input_quantize',
                         'moe_grouped_gemm', 'moe_gating_linear', 'moe_gating_routing_topk', 'moe_grouped_gemm']
            assert len(summary['partitions']) == len(operators)
            for i, (operator, part) in enumerate(zip(operators, summary['partitions']), 1):
                p = analysis / 'KERNEL_ONLY' / f'admitted_{i:02d}_{operator}.csv'
                assert part['operator'] == operator and part['fitted']
                meta = identity(p)
                assert meta['links'] == 1
                assert max(meta['mtime_ns'], meta['ctime_ns']) / 1e9 < datetime.fromisoformat(collection['analysis_finished_at_utc']).timestamp()
                admitted.append(dict(path=str(p), identity=meta, kind='admitted', source='width64',
                    partition_index=i, operator=operator, fitted=part['fitted'], model_hash=part['model_hash'],
                    reason='Completed analysis partition CSV; generated by admitted.to_csv; current qualified runner uses gzip and existing caches',
                    recovery='Disposable derived file, no exact archive promised. Original raw, frozen inputs, analysis source/config, observations and fitted caches retained or archived. No regeneration or refit performed.'))
    for key in ('exporter_reference', 'consumer_verifier'):
        ref = manifest[key]
        add(ref['path'], REMOTE + '/storage_archive02/recovery/' + Path(ref['path']).name, 'recovery_source', ref['sha256'])
    old_archive = json.loads((ROOT / 'cloud_archive01.json').read_text())
    for row in old_archive['files']:
        p = Path(row['local_path'])
        protected[str(p)] = identity(p)
        if row['kind'] == 'gzip':
            p = p.with_suffix('.consumer.json')
            protected[str(p)] = identity(p)
    for p in (ROOT / 'models01').rglob('*.pkl'):
        protected[str(p)] = identity(p)
    assert len(raw) == 4 and len(admitted) == 7
    assert not set(r['path'] for r in raw + admitted) & set(protected)
    save('plan.json', dict(created_at_utc=now(), status='PREPARED', python=sys.version,
        executable=sys.executable, virtual_memory_limit_kib=31457280,
        archive_reused_source=str(PREVIOUS), archive_reused_source_sha256=digest(PREVIOUS),
        upload_files=list(files.values()), raw_candidates=raw, admitted_candidates=admitted,
        protected=protected, protected_dynamic_roots=[str(ROOT / 'models01')],
        authority='Latest user instruction explicitly permits archival and exact deletion of superseded task old/new H20064 raw and unused admitted CSV after cloud verification, recovery mapping, and reader check.',
        scope='Only these eleven candidates; no whole-disk rescan, no GPU operations, no source/task docs edits.',
        dependencies='Archive and raw cloud check may run in parallel -> durable restoration index -> fresh reader check -> exact rm -> receipt',
        original_manifest_status=manifest['status'], final_export_status=receipt['status'], consumer_status=consumer['status']))
    print(json.dumps(dict(upload_files=len(files), raw_files=len(raw), admitted_files=len(admitted),
        raw_bytes=sum(r['identity']['bytes'] for r in raw), admitted_bytes=sum(r['identity']['bytes'] for r in admitted))), flush=True)

def archive():
    plan = json.loads((WORK / 'plan.json').read_text())
    records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for result in pool.map(upload, plan['upload_files']):
            records.append(result)
            with (WORK / 'verified_files.jsonl').open('a') as stream:
                stream.write(json.dumps(result) + '\n'); stream.flush(); os.fsync(stream.fileno())
    save('archive_receipt.json', dict(status='COMPLETE', finished_at_utc=now(), ssh_host='shai-ycfeng',
        remote_root=REMOTE, files=records, verified_file_count=len(records),
        verified_bytes=sum(r['bytes'] for r in records), local_inputs_preserved=True))
    print('ARCHIVE_COMPLETE', len(records), sum(r['bytes'] for r in records), flush=True)

def verify_raw():
    plan = json.loads((WORK / 'plan.json').read_text())
    def verify(row):
        module = archive_module()
        quoted = shlex.quote(row['remote_path'])
        command = (f'test ! -L {quoted}\ntest -f {quoted}\nstat -c %s -- {quoted}\nset -o pipefail\n'
                   f'timeout 300s dd if={quoted} bs=8M status=none | timeout 300s sha256sum')
        values = module.remote(command, seconds=330).splitlines()
        assert int(values[0]) == row['bytes'] and values[1].split()[0] == row['sha256']
        return dict(path=row['path'], remote_path=row['remote_path'], bytes=int(values[0]),
                    sha256=values[1].split()[0], verified_at_utc=now(), verification_command=command)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        records = list(pool.map(verify, plan['raw_candidates']))
    save('raw_cloud_verification.json', dict(status='PASS', files=records, finished_at_utc=now(),
        full_file_hashes=True, raw_reuploaded=False))
    print('RAW_CLOUD_VERIFIED', len(records), sum(r['bytes'] for r in records), flush=True)

if __name__ == '__main__':
    {'prepare': prepare, 'archive': archive, 'verify-raw': verify_raw}[sys.argv[1]]()
