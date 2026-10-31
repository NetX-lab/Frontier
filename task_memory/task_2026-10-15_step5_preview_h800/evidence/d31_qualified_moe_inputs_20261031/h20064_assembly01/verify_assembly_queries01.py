"""Reproduce selected old/new-generation observations before any assembled-input fit."""
from collections import Counter
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENTRY = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/moe_qualified_models.py')
spec = importlib.util.spec_from_file_location('qualified_models', ENTRY)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
receipt = ROOT / 'h200_64/decode/moe_kernel_only.csv.receipt.json'
case = runner.load_case(receipt)
manifest = runner.read(case.receipt['manifest']['path'])
consumer = runner.read(ROOT / 'h20064_decode_preparation01/partition_identity.json')
assert consumer['status'] == 'PASS' and consumer['partitions'] == len(manifest['partitions'])
for entry in manifest['partitions']:
    method, operator, layer, width = entry['key']
    key = (operator, layer, width, entry['native_binding'])
    model = runner.original_model(case, key)
    assert model._frontier_layer_cache_identity == entry['selected_layer_cache_identity']
    reference = entry['baseline_model_cache']
    assert runner.digest(reference['path']) == reference['sha256']
counts, generations = Counter(), Counter()
for row in case.observations:
    key = runner.partition_key(row)
    generation = runner.partition_origin(case, key).collection['run_id']
    generations[generation] += 1
    counts['rows'] += 1
    counts['quality_rejected'] += row['observation_admitted'] == 'False'
    model = runner.original_model(case, key)
    try:
        result = runner.heldout_query(case, row, model)
    except ValueError as error:
        assert row['domain_membership'] == 'rejected', (generation, row, str(error))
        assert str(error) == row['prediction_error'], (generation, row, str(error))
        counts['reproduced_rejections'] += 1
        continue
    assert row['domain_membership'] == 'inside'
    for field, value in result.items():
        expected = row[field]
        if isinstance(value, float):
            expected = float(expected)
        elif value is None:
            expected = None if expected == '' else expected
        elif isinstance(value, bool):
            expected = {'True': True, 'False': False}[expected]
        assert value == expected, (generation, row['moe_input_id'], field, value, expected)
    counts['reproduced_predictions'] += 1
assert counts['rows'] == sum(entry['heldout_rows'] for entry in manifest['partitions']) == 1176
assert counts['quality_rejected'] == sum(entry['heldout_quality_rejected'] for entry in manifest['partitions']) == 31
report = dict(status='PASS', counts=dict(counts), generations=dict(generations),
    selected_partitions=len(case.parts), original_width64_rows_selected=0,
    selected_layer_identities_match=True, exact_prediction_equality=True,
    fitting_performed=False, entry_sha256=runner.digest(ENTRY),
    manifest_sha256=runner.digest(case.receipt['manifest']['path']),
    finished_at_utc=datetime.now(timezone.utc).isoformat())
with (ROOT / 'assembly_query_reproduction01.json').open('x') as stream:
    json.dump(report, stream, indent=2)
    stream.write('\n')
print(json.dumps(report, indent=2), flush=True)
