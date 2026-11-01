"""Export reviewed complete qualified frames, retaining every native CSV field."""
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

csv.field_size_limit(sys.maxsize)
ROOT = Path('/data/ycfeng/tmp/d31_11a_native_qualification_20261101_02/h200_32/scripts')
OUT = Path('/data/ycfeng/tmp/d31_11a_native_qualification_20261101_02/h200_32/qualified_inputs02')


def cell(row, method_key):
    return (row[method_key], row['moe_input_id'], row['moe_layer_ids'], row['moe_frame_scope'],
            int(float(row['moe_source_lane_id'])),
            int(float(row['moe_ep_rank'])) if row['moe_ep_rank'] else None)


def fields_digest(value, row):
    value.update(json.dumps(row, ensure_ascii=False, separators=(',', ':')).encode())
    value.update(b'\n')


def export(result):
    analysis = Path(result['observations']).parent
    collection = json.loads((analysis.parent / 'collection.json').read_text())
    quality_policy = json.loads((analysis / 'summary.json').read_text())['quality_policy']
    command = collection['analysis_command']
    train_path = Path(command[command.index('--train-inputs') + 1])
    heldout_path = Path(command[command.index('--heldout-inputs') + 1])
    train_ids = {x['moe_input_id'] for x in json.loads(train_path.read_text())['inputs']}
    heldout_ids = {x['moe_input_id'] for x in json.loads(heldout_path.read_text())['inputs']}
    assert not train_ids & heldout_ids
    groups = defaultdict(list)
    with (analysis / 'observations.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['split'] == 'train':
                groups[cell(row, 'method')].append(row)
    keep = {key for key, rows in groups.items() if all(row['admitted'] == 'True' for row in rows)}
    assert len(keep) == result['joint_qualified_cells']
    method = next(iter(groups))[0]
    paths = [item for item in collection['files']
             if '/train/moe/' in item['path'] and item['method'] == method]
    assert len(paths) == 1
    source = paths[0]
    target = OUT / result['case'] / result['role'].lower() / ('moe_kernel_only.csv.gz' if method == 'KERNEL_ONLY' else 'moe.csv.gz')
    target.parent.mkdir(parents=True, exist_ok=True)
    assert not target.exists()
    source_hash = hashlib.sha256()
    field_hash = hashlib.sha256()
    seen = set()
    retained = []
    with Path(source['path']).open(newline='') as stream, gzip.open(target, 'xt', newline='', compresslevel=3) as output:
        def lines():
            for line in stream:
                source_hash.update(line.encode())
                yield line
        reader = csv.reader(lines())
        header = next(reader)
        writer = csv.writer(output, lineterminator='\n')
        writer.writerow(header)
        for values in reader:
            assert len(values) == len(header)
            row = dict(zip(header, values))
            key = cell(row, 'measurement_type')
            assert key in groups and key not in seen
            assert row['moe_input_id'] in train_ids and row['moe_input_id'] not in heldout_ids
            seen.add(key)
            if key in keep:
                writer.writerow(values)
                fields_digest(field_hash, values)
                retained.append(key)
    assert seen == set(groups)
    assert source_hash.hexdigest() == source['sha256']
    read_hash = hashlib.sha256()
    read_keys = []
    with gzip.open(target, 'rt', newline='') as stream:
        reader = csv.reader(stream)
        assert next(reader) == header
        for values in reader:
            fields_digest(read_hash, values)
            read_keys.append(cell(dict(zip(header, values)), 'measurement_type'))
    assert read_hash.hexdigest() == field_hash.hexdigest() and read_keys == retained
    output_hash = hashlib.sha256(target.read_bytes()).hexdigest()
    record = dict(case=result['case'], role=result['role'], method=method, run_id=result['run_id'],
        status='EXPORTED_FIELDS_VERIFIED', quality_policy=quality_policy, raw_source=source, observations=result['observations'],
        observation_sha256=result['observation_sha256'], target=str(target), target_sha256=output_hash,
        compressed_bytes=target.stat().st_size, source_rows=len(seen), retained_rows=len(retained),
        rejected_rows=len(seen)-len(retained), retained_field_sequence_sha256=field_hash.hexdigest(),
        retained_physical_cells=retained, raw_fields_unchanged=True, heldout_rows_promoted=0,
        models_refitted=False, numerical_models_reused=False, price_publication=False,
        canonical_position_schedule_coverage=False, finished_at_utc=datetime.now(timezone.utc).isoformat())
    receipt = target.with_suffix('.receipt.json')
    receipt.write_text(json.dumps(record, indent=2) + '\n')
    print('EXPORTED', result['case'], result['role'], method, len(retained), target.stat().st_size, flush=True)
    return record


def main():
    OUT.mkdir(exist_ok=False)
    plan = json.loads((ROOT / 'frame_admission02.json').read_text())
    selected = [r for r in plan['results'] if not (r['case'] == 'h200_64' and r['role'] == 'DECODE')]
    records = []
    for item in selected:
        records.append(export(item))
        (OUT / 'export_state01.json').write_text(json.dumps(dict(
            status='COMPLETE' if len(records) == len(selected) else 'EXPORTING',
            completed=[{k:v for k,v in row.items() if k != 'retained_physical_cells'} for row in records],
            pending_h20064_decode=True, price_publication=False), indent=2) + '\n')


if __name__ == '__main__':
    main()
