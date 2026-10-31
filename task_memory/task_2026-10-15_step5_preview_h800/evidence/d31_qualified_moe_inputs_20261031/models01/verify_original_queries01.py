"""Check reconstructed queries against frozen original predictions without fitting."""
import importlib.util
import json
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path('/data/ycfeng/tmp/d31_qualified_moe_inputs_20261031_01')
ENTRY = Path('/data/ycfeng/Frontier/.worktrees/step5-preview/tests/integration/step5_pd/moe_qualified_models.py')
spec = importlib.util.spec_from_file_location('qualified_models', ENTRY)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
results = []
for path in sorted(ROOT.glob('h200_*/*/*.receipt.json')):
    case = runner.load_case(path)
    counts = dict(rows=0, reproduced_predictions=0, reproduced_rejections=0, unavailable=0, quality_rejected=0)
    for row in case.observations:
        counts['rows'] += 1
        counts['quality_rejected'] += row['observation_admitted'] == 'False'
        model = runner.original_model(case, runner.partition_key(row))
        if model is None:
            assert row['domain_membership'] == 'unavailable'
            counts['unavailable'] += 1
            continue
        try:
            actual = runner.heldout_query(case, row, model)
        except ValueError as error:
            assert row['domain_membership'] == 'rejected', (path, row, str(error))
            assert str(error) == row['prediction_error'], (path, row, str(error))
            counts['reproduced_rejections'] += 1
            continue
        assert row['domain_membership'] == 'inside', (path, row)
        for name, value in actual.items():
            expected = row[name]
            if isinstance(value, float):
                expected = float(expected)
            elif value is None:
                expected = None if expected == '' else expected
            elif isinstance(value, bool):
                expected = {'True': True, 'False': False}[expected]
            assert value == expected, (path, row['moe_input_id'], name, value, expected)
        counts['reproduced_predictions'] += 1
    result = dict(receipt=str(path), **counts)
    results.append(result)
    print(json.dumps(result), flush=True)
assert sum(x['rows'] for x in results) == 1134
assert sum(x['quality_rejected'] for x in results) == 60
report = dict(status='PASS', entry=str(ENTRY), entry_sha256=runner.digest(ENTRY),
    cases=results, fitting_performed=False, exact_prediction_equality=True,
    finished_at_utc=datetime.now(timezone.utc).isoformat())
(ROOT / 'original_query_reproduction01.json').write_text(json.dumps(report, indent=2) + '\n')
