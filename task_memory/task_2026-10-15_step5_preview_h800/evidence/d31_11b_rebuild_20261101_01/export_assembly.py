"""Export the frozen H20064 DECODE selection only after parent review."""
from datetime import datetime, timezone
import csv
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

OUT = Path('/data/ycfeng/tmp/d31_11b_rebuild_20261101_01/qualified_inputs01/h20064_decode_preparation01')
csv.field_size_limit(sys.maxsize)


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def main():
    manifest_path = OUT / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    assert manifest['status'] == 'PREPARED_NOT_EXPORTED'
    reference = manifest['exporter_reference']
    assert digest(Path(reference['path'])) == reference['sha256']
    spec = importlib.util.spec_from_file_location('existing_frame_export', reference['path'])
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    target = Path(manifest['target'])
    receipt_path = target.with_suffix('.receipt.json')
    assert not target.exists() and not receipt_path.exists()
    sources = []
    for source in manifest['sources']:
        for name in ('collection', 'summary', 'observations', 'train_inputs', 'heldout_inputs', 'heldout_predictions'):
            ref = source[name]
            assert digest(Path(ref['path'])) == ref['sha256'], (source['name'], name)
        assert json.loads(Path(source['summary']['path']).read_text())['quality_policy'] == manifest['quality_policy']
        raw = source['raw_train']
        assert Path(raw['path']).stat().st_size == raw['bytes']
        with Path(source['observations']['path']).open(newline='') as stream:
            all_cells = {exporter.cell(row, 'method') for row in csv.DictReader(stream) if row['split'] == 'train'}
        train = json.loads(Path(source['train_inputs']['path']).read_text())
        sources.append((source, all_cells, {x['moe_input_id']: x for x in train['inputs']}))
    header = manifest['sources'][0]['csv_header']
    assert all(x[0]['csv_header'] == header for x in sources)
    target.parent.mkdir(parents=True, exist_ok=True)
    expected_fields, retained, raw_results = hashlib.sha256(), [], []
    with gzip.open(target, 'xt', newline='', compresslevel=3) as output:
        writer = csv.writer(output, lineterminator='\n')
        writer.writerow(header)
        for source, all_cells, train in sources:
            keep = {tuple(x) for x in source['retained_physical_cells']}
            seen, written, raw_hash = set(), set(), hashlib.sha256()
            with Path(source['raw_train']['path']).open(newline='') as stream:
                def lines():
                    for line in stream:
                        raw_hash.update(line.encode())
                        yield line
                reader = csv.reader(lines())
                assert next(reader) == header
                for values in reader:
                    assert len(values) == len(header)
                    row = dict(zip(header, values))
                    key = exporter.cell(row, 'measurement_type')
                    assert key in all_cells and key not in seen
                    seen.add(key)
                    if key not in keep:
                        continue
                    width = int(row['gathered_physical_rows'])
                    assert (width == 64) == (source['name'] == 'width64')
                    assert json.loads(row['routing_input']) == train[row['moe_input_id']]
                    assert json.loads(row['native_facts'])['shared']['profile_generation'] == source['generation']
                    writer.writerow(values)
                    exporter.fields_digest(expected_fields, values)
                    retained.append(key)
                    written.add(key)
            assert seen == all_cells and written == keep
            assert raw_hash.hexdigest() == source['raw_train']['sha256']
            raw_results.append(dict(source=source['name'], generation=source['generation'],
                source_rows=len(seen), retained_rows=len(written), sha256=raw_hash.hexdigest()))
    actual_fields, read_keys = hashlib.sha256(), []
    with gzip.open(target, 'rt', newline='') as stream:
        reader = csv.reader(stream)
        assert next(reader) == header
        for values in reader:
            exporter.fields_digest(actual_fields, values)
            read_keys.append(exporter.cell(dict(zip(header, values)), 'measurement_type'))
    assert actual_fields.hexdigest() == expected_fields.hexdigest() and read_keys == retained
    assert len(retained) == len(set(retained)) == manifest['counts']['retained_physical_frames']
    result = dict(status='EXPORTED_FIELDS_VERIFIED', case='h200_64', role='DECODE', method='KERNEL_ONLY',
        quality_policy=manifest['quality_policy'],
        target=str(target), target_sha256=digest(target), compressed_bytes=target.stat().st_size,
        manifest=dict(path=str(manifest_path), sha256=digest(manifest_path)),
        source_generations=raw_results, retained_rows=len(retained), retained_physical_cells=retained,
        retained_field_sequence_sha256=actual_fields.hexdigest(), raw_fields_unchanged=True,
        quality_failures=manifest['quality_failures'], heldout_rows_promoted=0,
        models_refitted=False, numerical_models_reused=False, numerical_accuracy_verified=False,
        price_publication=False, canonical_position_schedule_coverage=False,
        finished_at_utc=datetime.now(timezone.utc).isoformat())
    with receipt_path.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print('EXPORTED_FIELDS_VERIFIED', len(retained), target, flush=True)


if __name__ == '__main__':
    main()
