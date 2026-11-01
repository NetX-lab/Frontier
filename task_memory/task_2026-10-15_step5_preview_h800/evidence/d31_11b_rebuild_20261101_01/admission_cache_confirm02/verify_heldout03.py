"""Recompute saved heldout arithmetic and consume the exact missing-key receipts."""

from collections import Counter
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

B = Path('/data/ycfeng/tmp/d31_11b_rebuild_20261101_01')
OUT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def main():
    started = time.monotonic()
    exports = read(B / 'export_verification01.json')
    assert exports['status'] == 'PASS'
    assert len(exports['cause_b_keys']) == 19 and all(row['status'] == 'PASS' for row in exports['cause_b_keys'])
    assert exports['cause_a_keys_in_scope'] == 0 and exports['cause_a_keys_untouched'] == 10
    assert exports['old_cuda_event_receipts_unchanged']
    case_keys = Counter(row['case'] for row in exports['cause_b_keys'])
    assert dict(case_keys) == dict(h200_64=5, h200_32=14)
    rows = []
    for case in ('h200_32', 'h200_64'):
        for role in ('prefill', 'decode'):
            summary_path = B / 'models01' / case / role / 'KERNEL_ONLY/summary.json'
            summary = read(summary_path)
            prediction_path = summary_path.parent / 'heldout_predictions.csv'
            with prediction_path.open(newline='') as stream:
                predictions = list(csv.DictReader(stream))
            errors = []
            for row in predictions:
                assert row['domain_membership'] == 'inside'
                actual, predicted = float(row['actual_ms']), float(row['predicted_ms'])
                assert math.isfinite(actual) and actual > 0 and math.isfinite(predicted) and predicted > 0
                absolute, relative = abs(predicted - actual), abs(predicted - actual) / abs(actual)
                assert math.isclose(absolute, float(row['absolute_error_ms']), rel_tol=1e-12, abs_tol=1e-15)
                assert math.isclose(relative, float(row['relative_error']), rel_tol=1e-12, abs_tol=1e-15)
                assert float(row['predicted_kernel_count']) == float(row['actual_kernel_count'])
                errors.append((relative, absolute, actual, predicted, row))
            worst = max(errors, key=lambda value: value[0])
            assert math.isclose(worst[0], summary['maximum_qualified_relative_error'], rel_tol=1e-12)
            rows.append(dict(case=case, role=role.upper(), observations=len(predictions),
                maximum_relative_error=worst[0], worst_actual_ms=worst[2], worst_prediction_ms=worst[3],
                worst_absolute_error_ms=worst[1], operator=worst[4]['operator'],
                input_id=worst[4]['moe_input_id'], source=str(prediction_path), count_mismatches=0))
    assert sum(row['observations'] for row in rows) == 2058
    result = dict(task_id='D31.11b-admission-cache-confirm02', status='PASS',
        finished_at_utc=datetime.now(timezone.utc).isoformat(), families=rows,
        cause_b_keys=dict(case_keys), cause_b_recovered_keys=19, cause_a_new_keys=0,
        cause_a_unchanged_keys=10, relative_error_undefined_for_zero_actual=True,
        global_actual_position_coverage='UNVERIFIED', wall_seconds=time.monotonic() - started,
        fits=0, cache_writes=0, raw_csv_reads=0)
    with (OUT / 'numerical_check03.json').open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
