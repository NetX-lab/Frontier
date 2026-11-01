"""Check the existing consumer's result against the per-generation manifest."""
import hashlib
import json
from pathlib import Path

OUT = Path('/data/ycfeng/tmp/d31_11b_rebuild_20261101_01/qualified_inputs01/h20064_decode_preparation01')


def main():
    manifest_path = OUT / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    target = Path(manifest['target'])
    receipt_path = target.with_suffix('.receipt.json')
    receipt = json.loads(receipt_path.read_text())
    consumer_path = target.with_suffix('.consumer.json')
    consumer = json.loads(consumer_path.read_text())
    assert consumer['status'] == 'PASS' and consumer['case'] == 'h200_64'
    assert consumer['role'] == 'DECODE' and consumer['method'] == 'KERNEL_ONLY'
    assert consumer['target'] == receipt['target'] == str(target)
    assert consumer['target_sha256'] == receipt['target_sha256']
    assert consumer['source_receipt_sha256'] == hashlib.sha256(receipt_path.read_bytes()).hexdigest()
    assert receipt['manifest']['sha256'] == hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    expected = {}
    for part in manifest['partitions']:
        key = (part['key'][1], part['key'][2], part['key'][3])
        identity = json.dumps(part['measurement_identity'], sort_keys=True, separators=(',', ':'))
        expected[key] = (part['counts']['selected_observations'], hashlib.sha256(identity.encode()).hexdigest())
    actual = {(p['operator'], p['layer'], p['gathered_width']):
        (p['selected_rows'], p['measurement_identity_sha256']) for p in consumer['partitions']}
    assert len(consumer['partitions']) == len(actual) == len(expected) == 49
    assert actual == expected
    assert consumer['physical_frames'] == manifest['counts']['retained_physical_frames']
    assert consumer['applicable_observations'] == manifest['counts']['retained_observations']
    result = dict(status='PASS', partitions=49, physical_frames=consumer['physical_frames'],
        applicable_observations=consumer['applicable_observations'], complete_measurement_identities_match=True,
        manifest=str(manifest_path), consumer=str(consumer_path), models_refitted=False,
        model_support_checked=False, heldout_numerical_evaluation=False)
    with (OUT / 'partition_identity.json').open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
