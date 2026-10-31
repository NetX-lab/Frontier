"""Derive the six authorized launch comparisons from local selected trace slices."""
from pathlib import Path
from decimal import Decimal
import csv
import hashlib
import json
import platform

root = Path(__file__).resolve().parent
sources = [root / 'trace_slices01.json', root / 'memory_slices02.json']
trace_slices, memory_slices = [json.loads(path.read_text()) for path in sources]
expected = [
    ('profiler_trace_e344dfd2.json', '355ea2ca366b79851aa9a12a65e1df911790d5ba945b59088719bc569daeb492', [10, 11, 12], Decimal('2564664020000')),
    ('profiler_trace_3d55773b.json', '6ccdd7b20dffc50f8233111909dcb05da2352c888a0d1558335b50c24d406514', [7, 8, 9], Decimal('2564664710000')),
]
assert len(trace_slices['traces']) == len(memory_slices['traces']) == len(expected)

def number(value):
    return Decimal(str(value))

def finish(event):
    return number(event['ts']) + number(event.get('dur', 0))

def text(value):
    return format(value, '.3f')

rows, waits = [], []
for trace, memory, (filename, digest, calls, reference) in zip(trace_slices['traces'], memory_slices['traces'], expected):
    assert Path(trace['path']).name == filename
    assert trace['path'] == memory['path'] and trace['sha256'] == memory['sha256'] == digest
    assert [call['active_call'] for call in trace['selected_calls']] == calls
    assert [call['active_call'] for call in memory['selected_calls']] == calls
    for call, extra in zip(trace['selected_calls'], memory['selected_calls']):
        gemm, launch = call['gemm_kernel'], call['gemm_launch']
        eviction = sorted(extra['eviction_device_events'], key=lambda event: event['ts'])
        cast, memset, reduction = eviction
        assert [event['cat'] for event in eviction] == ['kernel', 'gpu_memset', 'kernel']
        assert 'unrolled_elementwise_kernel' in cast['name'] and 'reduce_kernel' in reduction['name']
        assert launch['name'] == 'cudaLaunchKernelExC'
        assert gemm['name'] == 'void fp32_router_gemm_kernel<__nv_bfloat16, 128, 1, 1, 352, 4096, 1>(float*, __nv_bfloat16 const*, float const*)'
        assert gemm['args']['correlation'] == launch['args']['correlation']
        assert gemm['args']['External id'] == launch['args']['External id']
        assert gemm['args']['grid'] == [352, 1, 1] and gemm['args']['block'] == [128, 1, 1]
        assert gemm['args']['registers per thread'] == 62 and gemm['args']['shared memory'] == 16
        assert all((event['args']['device'], event['args']['context'], event['args']['stream']) == (0, 1, 7)
                   for event in call['selected_gpu_events'] + extra['selected_gpu_memory_events'])
        assert len(call['selected_gpu_events']) == 15
        assert call['selected_wait_events'] == []
        assert extra['same_stream_predecessor'] == reduction
        assert extra['device_activities_overlapping_gemm'] == [reduction]
        assert all(event['cat'] == 'kernel' for event in extra['device_activities_overlapping_gemm'])
        route = [event for event in call['selected_gpu_events'] if number(event['ts']) > number(gemm['ts'])]
        assert len(route) == 12
        next_route = min(route, key=lambda event: event['ts'])
        copies = sorted((event for event in extra['selected_gpu_memory_events'] if event['cat'] == 'gpu_memcpy'), key=lambda event: event['ts'])
        assert len(copies) == 2 and all(event['args']['bytes'] == 32 for event in copies)
        assert memset['args']['bytes'] == 4
        assert all(number(event['ts']) > finish(gemm) for event in copies)
        row = {
            'trace': filename, 'trace_sha256': digest, 'active_call': call['active_call'], 'is_outlier': call['is_outlier'],
            'reference_ts_us': text(reference), 'device': 0, 'context': 1, 'stream': 7,
            'host_pid': launch['pid'], 'host_tid': launch['tid'], 'gemm_correlation': gemm['args']['correlation'],
            'gemm_external_id': gemm['args']['External id'], 'kernel_name': gemm['name'],
            'eviction_cpu_start_ts_us': text(number(call['eviction_cpu']['ts'])),
            'eviction_cpu_duration_us': text(number(call['eviction_cpu']['dur'])),
            'eviction_cast_start_ts_us': text(number(cast['ts'])), 'eviction_cast_end_ts_us': text(finish(cast)),
            'eviction_cast_duration_us': text(number(cast['dur'])),
            'eviction_memset_start_ts_us': text(number(memset['ts'])), 'eviction_memset_duration_us': text(number(memset['dur'])),
            'eviction_reduce_start_ts_us': text(number(reduction['ts'])), 'eviction_reduce_end_ts_us': text(finish(reduction)),
            'eviction_reduce_duration_us': text(number(reduction['dur'])),
            'eviction_device_span_us': text(finish(reduction) - number(cast['ts'])),
            'gemm_launch_start_ts_us': text(number(launch['ts'])), 'gemm_launch_end_ts_us': text(finish(launch)),
            'gemm_launch_duration_us': text(number(launch['dur'])),
            'gemm_start_ts_us': text(number(gemm['ts'])), 'gemm_end_ts_us': text(finish(gemm)),
            'gemm_duration_us': text(number(gemm['dur'])),
            'gemm_start_minus_launch_end_us': text(number(gemm['ts']) - finish(launch)),
            'gemm_start_minus_reduction_end_us': text(number(gemm['ts']) - finish(reduction)),
            'gemm_launch_end_minus_reduction_end_us': text(finish(launch) - finish(reduction)),
            'gemm_start_offset_us': text(number(gemm['ts']) - reference),
            'gemm_launch_offset_us': text(number(launch['ts']) - reference),
            'reduction_start_offset_us': text(number(reduction['ts']) - reference),
            'reduction_end_offset_us': text(finish(reduction) - reference),
            'linear_cpu_scope_duration_us': text(number(call['linear_scope']['dur'])),
            'first_routing_kernel_start_ts_us': text(number(next_route['ts'])),
            'first_routing_kernel_start_minus_gemm_end_us': text(number(next_route['ts']) - finish(gemm)),
            'first_routing_memcpy_start_ts_us': text(number(copies[0]['ts'])),
            'second_routing_memcpy_start_ts_us': text(number(copies[1]['ts'])),
            'recorded_kernel_overlap_count': 1, 'recorded_memory_overlap_count': 0, 'neighborhood_wait_count': 0,
        }
        rows.append(row)
    lower = min(number(call['eviction_cpu']['ts']) for call in trace['selected_calls'])
    upper = max(max(finish(event) for event in call['selected_gpu_events']) for call in trace['selected_calls'])
    for event in memory['trace_wait_events']:
        assert event['name'] == 'cudaDeviceSynchronize'
        assert finish(event) < lower or number(event['ts']) > upper
        waits.append({'trace': filename, 'name': event['name'], 'start_ts_us': text(number(event['ts'])),
                      'duration_us': text(number(event['dur'])), 'end_ts_us': text(finish(event)),
                      'relation_to_selected_neighborhoods': 'before' if finish(event) < lower else 'after'})

for name, records in [('launch_neighborhoods01.csv', rows), ('synchronize_events01.csv', waits)]:
    with (root / name).open('x', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

receipt = {
    'status': 'PASS', 'purpose': 'Offline evidence derivation only; no trace, SSH, GPU or platform access.',
    'python_version': platform.python_version(), 'inputs': [
        {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()} for path in sources],
    'trace_count': 2, 'selected_call_count': len(rows), 'outlier_call_count': sum(row['is_outlier'] for row in rows),
    'same_device_context_stream': [0, 1, 7], 'gemm_kernel_count_per_linear_scope': 1,
    'selected_kernel_count_per_neighborhood': 15, 'routing_kernel_count_per_neighborhood': 12,
    'recorded_memory_overlap_count': 0, 'selected_neighborhood_wait_count': 0,
    'all_trace_synchronize_count': len(waits), 'all_trace_synchronizes_outside_selected_neighborhoods': True,
    'timestamp_arithmetic': 'Decimal(str(selected JSON number)); ts/dur in microseconds, no displayTimeUnit rescaling.',
    'formulas': {'eviction_device_span_us': 'reduction.ts + reduction.dur - cast.ts',
                 'gemm_start_minus_launch_end_us': 'gemm.ts - launch.ts - launch.dur',
                 'gemm_start_minus_reduction_end_us': 'gemm.ts - reduction.ts - reduction.dur',
                 'first_routing_kernel_start_minus_gemm_end_us': 'first_routing_kernel.ts - gemm.ts - gemm.dur'},
}
(root / 'comparison_receipt01.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt, indent=2))
for row in rows:
    print(row['trace'], row['active_call'], {key: row[key] for key in
        ['gemm_duration_us', 'eviction_device_span_us', 'gemm_launch_duration_us',
         'gemm_start_minus_launch_end_us', 'gemm_start_minus_reduction_end_us',
         'first_routing_kernel_start_minus_gemm_end_us']})
