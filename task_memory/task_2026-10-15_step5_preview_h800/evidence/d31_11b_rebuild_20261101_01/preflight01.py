"""Verify immutable local inputs and prepare the five KERNEL_ONLY rebuilds."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

NEW = Path('/data/ycfeng/tmp/d31_11b_rebuild_20261101_01')
RAW = Path('/data/ycfeng/tmp/d31_raw_restore_20261101_01/raw/frontier/step5_profiling')
CLEAN = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-11b-rebuild')
EVIDENCE = Path(__file__).resolve().parent
PY = '/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python'
GENERATIONS = (
    ('item2b_h20032_prefill_kernel_only_20261030_01', 'h200_32', 'PREFILL'),
    ('item2b_h20032_decode_kernel_only_20261030_01', 'h200_32', 'DECODE'),
    ('item2b_h20064_prefill_kernel_only_20261030_01', 'h200_64', 'PREFILL'),
    ('item2b_h20064_decode_kernel_only_20261030_01', 'h200_64', 'DECODE'),
    ('item2b_h20064_decode_width64_20261031_01', 'h200_64', 'DECODE'),
)


def fingerprint(path):
    digest, newlines, size = hashlib.sha256(), 0, 0
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
            newlines += block.count(b'\n')
            size += len(block)
    return dict(path=str(path), sha256=digest.hexdigest(), bytes=size, line_rows=newlines - 1)


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def main():
    assert Path(sys.executable).resolve() == Path(PY).resolve()
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CLEAN, text=True).strip()
    assert head == 'fb55acce1f0ae735493ceff82967d435dd88baf9'
    assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=CLEAN, text=True).strip()
    assert not NEW.exists(), 'Use a new output root; do not overwrite an earlier rebuild'
    NEW.mkdir()
    (NEW / 'scripts').mkdir()
    memory = subprocess.check_output(['free', '-g'], text=True)
    available_kib = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                             if line.startswith('MemAvailable:')))
    assert available_kib >= 75 * 1024 * 1024, 'Five 30-GiB-limited analyses require an adequate host memory reserve'
    restore_path = Path('/data/ycfeng/tmp/d31_raw_restore_20261101_01/restore01.json')
    restore = json.loads(restore_path.read_text())
    assert restore['status'] == 'PASS'
    restored = {record['local_path']: record for record in restore['records']}
    records = []
    for generation, case, role in GENERATIONS:
        width64 = 'width64' in generation
        prior_root = Path('/data/ycfeng/tmp/d31_h20064_width64_20261031_01/results' if width64
                          else '/data/ycfeng/tmp/d31_direct_profiling_20261031_01/results')
        prior_path = prior_root / generation / 'collection.json'
        prior = json.loads(prior_path.read_text())
        argv = prior['analysis_command']
        assert prior['run_id'] == generation and prior['analysis_exit_code'] == 0
        assert argv[argv.index('--role') + 1] == role
        assert argv[argv.index('--methods') + 1:] == ['KERNEL_ONLY']
        assert argv[argv.index('--dp-size') + 1] == ('2' if case == 'h200_32' else '4')
        stage = (Path('/data/ycfeng/tmp/d31_h20064_width64_20261031_01/native01/stage/profile_artifacts') if width64
                 else Path('/data/ycfeng/tmp') / ('d31_' + case.replace('_', '') + '_supplement_20261030_01')
                 / 'stages' / (role.lower() + '_kernel_only') / 'stage/profile_artifacts')
        refs = {}
        for split in ('train', 'heldout'):
            path = Path(argv[argv.index('--' + split + '-inputs') + 1])
            assert path == stage / ('moe_inputs_' + split + '.json')
            refs[split] = fingerprint(path)
        options = Path(argv[argv.index('--predictor-options') + 1])
        assert options == Path('/data/ycfeng/tmp/step5_d31_profiles_20261026/options05') / ('predictor_options_' + case + '_host.json')
        artifacts = NEW / 'artifacts' / generation
        files, raw_checks = [], []
        assert len(prior['files']) == 2
        for source in prior['files']:
            assert source['method'] == 'KERNEL_ONLY'
            split = 'train' if '/train/moe/' in source['path'] else 'heldout'
            relative = Path(split) / 'moe/compute/h200/stepfun-ai/Step-5-Preview/moe_kernel_only.csv'
            path = RAW / generation / relative if split == 'train' or role == 'DECODE' else Path(source['path'])
            actual = fingerprint(path)
            assert actual['sha256'] == source['sha256'] and actual['bytes'] == source['bytes']
            assert actual['line_rows'] == source['rows'] == source['expected_rows']
            if str(path) in restored:
                receipt = restored[str(path)]
                assert receipt['status'] == 'PASS' and receipt['actual_sha256'] == actual['sha256']
            target = artifacts / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(path)
            files.append(dict(source, path=str(target)))
            raw_checks.append(dict(actual, expected_sha256=source['sha256'], expected_rows=source['rows'],
                                   linked_path=str(target), status='PASS'))
        command = list(argv)
        command[5] = str(CLEAN / 'tests/integration/step5_pd/moe_curve_analysis.py')
        command[command.index('--artifacts-root') + 1] = str(artifacts)
        command[command.index('--output-dir') + 1] = str(NEW / 'results' / generation / 'analysis01')
        command[command.index('--training-jobs'):command.index('--training-jobs')] = [
            '--single-kernel-median-ms', '0.010', '--single-kernel-max-std-ms', '0.001']
        collection = dict(prior)
        for name in ('analysis_pid', 'analysis_exit_code', 'analysis_started_at_utc', 'analysis_finished_at_utc'):
            collection.pop(name, None)
        collection.update(status='REBUILD_PREPARED', files=files, analysis_command=command,
                          analysis_cwd=str(CLEAN), analysis_summary=str(NEW / 'results' / generation / 'analysis01/summary.json'),
                          rebuild_source_commit=head, rebuild_original_collection=fingerprint(prior_path),
                          rebuild_started_at_utc=datetime.now(timezone.utc).isoformat())
        root = NEW / 'results' / generation
        root.mkdir(parents=True)
        save(root / 'collection.json', collection)
        records.append(dict(generation=generation, case=case, role=role, prior_collection=str(prior_path),
                            original_analysis_command=argv, analysis_command=command, inputs=refs,
                            predictor_options=fingerprint(options), files=raw_checks))
    manifest = dict(status='PASS', clean_head=head, clean_worktree=str(CLEAN), python=sys.version,
                    free_g=memory, mem_available_kib=available_kib, generations=records,
                    scope='Five KERNEL_ONLY generations only; no CUDA_EVENT rebuild',
                    native_runs=0, cloud_operations=0, raw_files_changed=0,
                    created_at_utc=datetime.now(timezone.utc).isoformat())
    save(NEW / 'preflight01.json', manifest)
    save(EVIDENCE / 'preflight01.json', manifest)
    print(json.dumps(dict(status='PASS', generations=len(records), csv_files=sum(len(r['files']) for r in records),
                          verified_bytes=sum(f['bytes'] for r in records for f in r['files']),
                          free_g=memory, manifest=str(NEW / 'preflight01.json')), indent=2))


if __name__ == '__main__':
    main()
