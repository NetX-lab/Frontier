import csv
import json
import math
import statistics
import sys
from pathlib import Path

csv.field_size_limit(sys.maxsize)
ROOT = Path('/data/ycfeng/tmp/d31_prefill_device_activity_20261101_02')
indexes = {item['case']: item for item in json.loads((ROOT / 'cloud_sha25602.json').read_text())}
records = []
for case, expected in [('h200_32', (36, 72)), ('h200_64', (72, 144))]:
    index = {item['path']: item for item in indexes[case]['files']}
    for split, count in zip(('train', 'heldout'), expected):
        path = ROOT / 'collected02' / case / split / 'moe/compute/h200/stepfun-ai/Step-5-Preview/moe.csv'
        seen = set()
        with path.open() as handle:
            for ordinal, row in enumerate(csv.DictReader(handle)):
                receipt = json.loads(row['device_activity_receipt'])
                assert receipt['schema_version'] == 'moe.device_activity.v1'
                assert receipt['skipped_uncorrelated_activity_count'] == 0
                trace = str(Path(split) / 'moe' / receipt['trace_file'])
                assert trace in index and trace not in seen, trace
                seen.add(trace)
                samples = receipt['samples']
                assert len(samples) == 20
                assert [sample['ordinal'] for sample in samples] == list(range(20))
                assert [sample['annotation'] for sample in samples] == [f'moe_iteration/{i}' for i in range(20)]
                for operator in receipt['operator_annotations']:
                    prefix = f'time_stats.{operator}.'
                    times = [sample['operator_times_ms'][operator] for sample in samples]
                    assert all(math.isfinite(value) and value > 0 for value in times)
                    values = dict(min=min(times), max=max(times), mean=statistics.mean(times),
                                  median=statistics.median(times), std=statistics.pstdev(times), count=len(times))
                    for statistic, value in values.items():
                        actual = float(row[prefix + 'device_activity_' + statistic])
                        assert math.isclose(actual, value, rel_tol=1e-10, abs_tol=1e-12), (case, split, ordinal, operator, statistic)
                    kernels = int(float(row[prefix + 'kernel_count']))
                    assert kernels > 0
                    assert all(sample['operator_kernel_counts'][operator] == kernels for sample in samples)
                    assert float(row[prefix + 'count']) == 20
                records.append(dict(case=case, split=split, csv_row=ordinal, trace_file=trace,
                                    trace_sha256=index[trace]['sha256'], samples=20,
                                    operator_count=len(receipt['operator_annotations']),
                                    skipped_uncorrelated_activity_count=0))
        assert len(seen) == count, (case, split, len(seen), count)
        assert len([name for name in index if name.startswith(split + '/moe/profiler_traces/')]) == count
        print(case, split, count, 'RECEIPTS_PASS')
result = dict(status='PASS', physical_cells=len(records), paired_samples=sum(item['samples'] for item in records),
              raw_traces_retained_in_cloud=True, records=records)
(ROOT / 'native_receipt_verification02.json').write_text(json.dumps(result, indent=2) + '\n')
print('NATIVE_RECEIPTS_PASS', result['physical_cells'], result['paired_samples'])
