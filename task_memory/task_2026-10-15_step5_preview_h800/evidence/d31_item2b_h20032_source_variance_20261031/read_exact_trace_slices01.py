"""Read two exact retained traces and export selected launch neighborhoods only."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import resource

resource.setrlimit(resource.RLIMIT_AS, (30 * 1024**3, 30 * 1024**3))
base = Path('/mnt/ws-jfs/ycfeng/frontier/step5_profiling/item2b_source_event_probe_20261031_02/diagnostic/h20032_all_dummy_source/profiler_traces')
specifications = [
    ('profiler_trace_e344dfd2.json', '355ea2ca366b79851aa9a12a65e1df911790d5ba945b59088719bc569daeb492', 11),
    ('profiler_trace_3d55773b.json', '6ccdd7b20dffc50f8233111909dcb05da2352c888a0d1558335b50c24d406514', 8),
]
argument_keys = {'External id', 'correlation', 'stream', 'device', 'context', 'cbid',
    'grid', 'block', 'registers per thread', 'shared memory', 'blocks per SM',
    'warps per SM', 'Input Dims', 'Input type', 'Concrete Inputs',
    'Sequence number', 'Record function id', 'name'}

def end(event):
    return float(event['ts']) + float(event.get('dur', 0))

def compact(event):
    return {**{key: event[key] for key in ('name', 'cat', 'ph', 'ts', 'dur', 'pid', 'tid') if key in event},
            'args': {key: value for key, value in event.get('args', {}).items() if key in argument_keys}}

def contained(event, scope):
    return 'dur' in event and event['ts'] > scope['ts'] and end(event) < end(scope)

results = []
for filename, expected_hash, target_call in specifications:
    path = base / filename
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == expected_hash, (path, digest)
    trace = json.loads(raw)
    events = trace['traceEvents']
    kernels = sorted((event for event in events if event.get('cat') == 'kernel' and 'dur' in event), key=lambda event: event['ts'])
    kernel_by_correlation = {event.get('args', {}).get('correlation'): event for event in kernels if 'correlation' in event.get('args', {})}
    runtime = sorted((event for event in events if event.get('cat') in ('cuda_runtime', 'cuda_driver') and 'dur' in event), key=lambda event: event['ts'])
    cpu = sorted((event for event in events if event.get('cat') == 'cpu_op' and 'dur' in event), key=lambda event: event['ts'])
    linear = sorted((event for event in events if event.get('cat') == 'user_annotation' and event.get('name') == 'vidur_moe_gating_linear'), key=lambda event: event['ts'])
    routing = sorted((event for event in events if event.get('cat') == 'user_annotation' and event.get('name') == 'vidur_moe_gating_routing_topk'), key=lambda event: event['ts'])
    assert len(linear) == len(routing) == 20
    def matched(scope):
        launches = [event for event in runtime if contained(event, scope) and event.get('args', {}).get('correlation') in kernel_by_correlation]
        assigned = [kernel_by_correlation[event['args']['correlation']] for event in launches]
        return launches, assigned
    all_durations = []
    for scope in linear:
        launches, assigned = matched(scope)
        assert len(assigned) == 1
        all_durations.append(float(assigned[0]['dur']))
    selected = []
    for call_number in (target_call - 1, target_call, target_call + 1):
        index = call_number - 1
        scope = linear[index]
        route = routing[index]
        previous_route = routing[index - 1]
        launches, assigned = matched(scope)
        launch, gemm = launches[0], assigned[0]
        preceding_begin = end(previous_route)
        preceding_end = float(scope['ts'])
        preceding_cpu = [event for event in cpu if event['ts'] >= preceding_begin and end(event) <= preceding_end]
        sums = [event for event in preceding_cpu if event['name'] == 'aten::sum']
        assert sums, (path, call_number, 'no preceding eviction sum')
        outer_sums = [event for event in sums if not any(other is not event and other['ts'] <= event['ts'] and end(other) >= end(event) and (other['ts'] < event['ts'] or end(other) > end(event)) for other in sums)]
        assert len(outer_sums) == 1, (path, call_number, len(outer_sums))
        eviction = outer_sums[0]
        eviction_launches = [event for event in runtime if contained(event, eviction) and event.get('args', {}).get('correlation') in kernel_by_correlation]
        eviction_kernels = [kernel_by_correlation[event['args']['correlation']] for event in eviction_launches]
        assert eviction_kernels, (path, call_number, 'eviction has no correlated kernels')
        route_launches, route_kernels = matched(route)
        assert len(route_kernels) == 12
        stream = gemm.get('args', {}).get('stream')
        device = gemm.get('args', {}).get('device')
        same_stream = [event for event in kernels if event is not gemm and event.get('args', {}).get('stream') == stream and event.get('args', {}).get('device') == device and event['ts'] < gemm['ts']]
        predecessor = max(same_stream, key=lambda event: event['ts']) if same_stream else None
        overlaps = [event for event in kernels if event is not gemm and event['ts'] < end(gemm) and end(event) > gemm['ts']]
        gpu_begin = min(float(event['ts']) for event in eviction_kernels + [gemm])
        gpu_end = max(end(event) for event in route_kernels + [gemm])
        gpu_slice = [event for event in kernels if event['ts'] < gpu_end and end(event) > gpu_begin]
        host_begin, host_end = float(eviction['ts']), end(route)
        runtime_slice = [event for event in runtime if event['ts'] < host_end and end(event) > host_begin]
        cpu_slice = [event for event in cpu if event['ts'] < host_end and end(event) > host_begin]
        selected.append(dict(
            active_call=call_number, is_outlier=call_number == target_call,
            previous_routing_scope=compact(previous_route), linear_scope=compact(scope), routing_scope=compact(route),
            eviction_cpu=compact(eviction), eviction_launches=[compact(event) for event in eviction_launches],
            eviction_kernels=[compact(event) for event in eviction_kernels],
            gemm_launch=compact(launch), gemm_kernel=compact(gemm),
            same_stream_predecessor=compact(predecessor) if predecessor else None,
            kernels_overlapping_gemm=[compact(event) for event in overlaps],
            preceding_cpu_events=[compact(event) for event in preceding_cpu],
            selected_host_cpu_events=[compact(event) for event in cpu_slice],
            selected_host_cuda_events=[compact(event) for event in runtime_slice],
            selected_gpu_events=[compact(event) for event in gpu_slice],
            selected_wait_events=[compact(event) for event in runtime_slice if any(token in event['name'].lower() for token in ('wait', 'synchroniz'))],
            intervals_us=dict(
                gemm_start_minus_launch_end=float(gemm['ts']) - end(launch),
                gemm_start_minus_last_eviction_end=float(gemm['ts']) - max(end(event) for event in eviction_kernels),
                gemm_launch_start_minus_eviction_launch_end=float(launch['ts']) - max(end(event) for event in eviction_launches),
                gemm_start_minus_same_stream_predecessor_end=float(gemm['ts']) - end(predecessor) if predecessor else None,
                linear_scope_start_minus_eviction_cpu_end=float(scope['ts']) - end(eviction),
                eviction_cpu_duration=float(eviction['dur']),
                eviction_device_span=max(end(event) for event in eviction_kernels) - min(float(event['ts']) for event in eviction_kernels),
            ),
        ))
    metadata = {key: value for key, value in trace.items() if key in ('schemaVersion', 'displayTimeUnit', 'baseTimeNanoseconds')}
    process_names = [compact(event) for event in events if event.get('ph') == 'M' and event.get('name') in ('process_name', 'thread_name', 'process_labels')]
    results.append(dict(path=str(path), sha256=digest, bytes=len(raw), target_active_call=target_call,
        trace_metadata=metadata, total_events=len(events), category_counts=dict(Counter(event.get('cat', '<absent>') for event in events)),
        trace_gpu_streams=sorted({str((event.get('args', {}).get('device'), event.get('args', {}).get('stream'))) for event in kernels}),
        trace_wait_counts=dict(Counter(event['name'] for event in runtime if any(token in event['name'].lower() for token in ('wait', 'synchroniz')))),
        process_and_thread_names=process_names, all_linear_kernel_durations_us=all_durations,
        selected_calls=selected))
print(json.dumps(dict(status='EXACT_TWO_TRACE_SLICES', memory_limit_bytes=30 * 1024**3,
    timestamp_unit='microseconds, retained trace timestamps; displayTimeUnit does not rescale ts/dur', traces=results), indent=2))
