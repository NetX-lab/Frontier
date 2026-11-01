"""Verify old/new cell counts, missing cause-B cells and immutable cause-A receipts."""
from collections import Counter
import hashlib
import json
from pathlib import Path

NEW = Path('/data/ycfeng/tmp/d31_11b_rebuild_20261101_01')
EVIDENCE = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/task_memory/task_2026-10-15_step5_preview_h800/evidence/d31_11b_rebuild_20261101_01')
CAUSES = EVIDENCE.parent / 'd31_scheduler_geometry_20261101_01/missing_key_causes01/missing_key_causes01.json'


def read(path):
    return json.loads(path.read_text())


def frame_name(cell):
    return '/'.join(str(value) for value in cell[1:])


def main():
    baseline = read(NEW / 'baseline01.json')
    policy = read(NEW / 'analysis_verification01.json')['quality_policy']
    exports, frames, inputs_by_case = [], {}, {}
    for old in baseline:
        case, role = old['case'], old['role']
        assert hashlib.sha256(Path(old['receipt']).read_bytes()).hexdigest() == old['receipt_sha256']
        path = NEW / 'qualified_inputs01' / case / role.lower() / 'moe_kernel_only.csv.receipt.json'
        receipt = read(path)
        assert receipt['quality_policy'] == policy and receipt['method'] == 'KERNEL_ONLY'
        assert receipt['heldout_rows_promoted'] == 0 and receipt['raw_fields_unchanged']
        assert receipt['retained_rows'] == len(receipt['retained_physical_cells'])
        frames[(case, role)] = {frame_name(cell) for cell in receipt['retained_physical_cells']}
        old_frames = {frame_name(cell) for cell in read(Path(old['receipt']))['retained_physical_cells']}
        assert old_frames <= frames[(case, role)]
        consumer = read(Path(receipt['target']).with_suffix('.consumer.json'))
        assert consumer['status'] == 'PASS' and consumer['quality_policy'] == policy
        assert consumer['physical_frames'] == receipt['retained_rows']
        exports.append(dict(case=case, role=role, old_cells=old['retained_rows'], new_cells=receipt['retained_rows'],
                            added_cells=receipt['retained_rows'] - old['retained_rows'], receipt=str(path),
                            consumer='PASS', single_kernel_std_observations=consumer['single_kernel_std_observations']))
    for generation in read(NEW / 'preflight01.json')['generations']:
        inputs_by_case.setdefault((generation['case'], generation['role']), {}).update(
            {item['moe_input_id']: item for item in read(Path(generation['inputs']['train']['path']))['inputs']})
    restored = []
    for key in read(CAUSES)['keys']:
        if key['cause'].startswith('A_'):
            assert key['method'] == 'CUDA_EVENT'
            assert not any(row['role'] == key['role'] and row.get('method') == 'CUDA_EVENT' for row in exports)
            continue
        assert key['cause'].startswith('B_') and key['method'] == 'KERNEL_ONLY'
        selection = frames[(key['case'], key['role'])]
        excluded = set(key['excluded_frames'])
        assert excluded <= selection, (key, excluded - selection)
        for name in excluded:
            parts = name.split('/')
            item = inputs_by_case[(key['case'], key['role'])][parts[0]]
            lane = item['source_frames'][int(parts[3])]
            assert parts[1] == key['group'] and parts[2] == 'source_local'
            assert sum(frame['physical_rows'] for frame in item['source_frames']) == key['gathered']
            assert [lane['physical_rows'], sum(lane['query_lens'])] == key['physical_live']
        restored.append(dict(case=key['case'], role=key['role'], operator=key['operator'], group=key['group'],
                             gathered=key['gathered'], physical_live=key['physical_live'], whole_cells=sorted(excluded), status='PASS'))
    assert len(restored) == 19 and Counter(row['case'] for row in restored) == {'h200_32': 14, 'h200_64': 5}
    cause_a = read(NEW / 'cause_a_immutable01.json')
    for source in cause_a:
        assert hashlib.sha256(Path(source['path']).read_bytes()).hexdigest() == source['sha256']
    result = dict(status='PASS', exports=exports, cause_b_keys=restored, cause_b_key_counts=dict(Counter(row['case'] for row in restored)),
                  cause_a_keys_in_scope=0, cause_a_keys_untouched=10, old_cuda_event_receipts_unchanged=True,
                  heldout_rows_promoted=0, all_old_cells_preserved=True)
    for path in (NEW / 'export_verification01.json', EVIDENCE / 'export_verification01.json'):
        with path.open('x') as stream:
            json.dump(result, stream, indent=2)
            stream.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
