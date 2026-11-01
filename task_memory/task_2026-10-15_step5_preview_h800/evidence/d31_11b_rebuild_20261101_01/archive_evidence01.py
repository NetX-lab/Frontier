"""Retain selected rebuild metadata, observations and logs, never raw CSVs or caches."""
import hashlib
import json
from pathlib import Path
import subprocess

NEW = Path('/data/ycfeng/tmp/d31_11b_rebuild_20261101_01')
EVIDENCE = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_11b_rebuild_20261101_01')
CLEAN = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-11b-rebuild')


def main():
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=CLEAN, text=True).strip() == 'fb55acce1f0ae735493ceff82967d435dd88baf9'
    assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=CLEAN, text=True).strip()
    paths = []
    for generation in json.loads((NEW / 'preflight01.json').read_text())['generations']:
        root = NEW / 'results' / generation['generation']
        paths += [root / 'collection.json', root / 'analysis01.log']
        paths += [root / 'analysis01' / name for name in ('summary.json', 'observations.csv', 'heldout_predictions.csv')]
    for case in ('h200_32', 'h200_64'):
        for role in ('prefill', 'decode'):
            inputs = NEW / 'qualified_inputs01' / case / role
            paths += [inputs / name for name in ('moe_kernel_only.csv.receipt.json', 'moe_kernel_only.csv.consumer.json')]
            models = NEW / 'models01' / case / role / 'KERNEL_ONLY'
            paths += [models / name for name in ('summary.json', 'heldout_predictions.csv', 'cache_sources.json')]
    assembly = NEW / 'qualified_inputs01/h20064_decode_preparation01'
    paths += [assembly / name for name in ('manifest.json', 'quality_failures.json', 'partition_identity.json')]
    paths += list(NEW.glob('*.log'))
    paths += list((NEW / 'case_runs01').glob('*/*/*.log'))
    paths += list((NEW / 'case_runs01').glob('*/*/execution01.json'))
    records = []
    for source in paths:
        relative = source.relative_to(NEW)
        target = EVIDENCE / 'retained' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        content = source.read_bytes()
        with target.open('xb') as stream:
            stream.write(content)
        records.append(dict(source=str(source), evidence=str(target), bytes=len(content),
                            sha256=hashlib.sha256(content).hexdigest()))
    result = dict(status='PASS', clean_head='fb55acce1f0ae735493ceff82967d435dd88baf9', clean_worktree_unchanged=True,
                  files=records, selected_bytes=sum(row['bytes'] for row in records), raw_csv_copies=0, cache_copies=0)
    with (EVIDENCE / 'retained_index01.json').open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print('EVIDENCE_RETAINED', len(records), result['selected_bytes'])


if __name__ == '__main__':
    main()
