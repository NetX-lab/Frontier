"""Check the association parser on one real native paired trace with positive and negative controls."""
import copy, json, sys, types
sys.path.insert(0, '/data/ycfeng/Frontier/.worktrees/step5-d31-curves-16d83e7')
sys.modules.setdefault('torch', types.ModuleType('torch'))  # CPU host: find_children does not use torch
from frontier.profiling.utils.record_function_tracer import RecordFunctionTracer
from attribute_trace01 import STREAM_MARKER, annotation_name, associate

BASE = json.load(open('fixtures/real_paired_trace.json'))['traceEvents']
FIND = lambda trace, event: RecordFunctionTracer.find_children(None, trace, event)
LINEAR, TOPK = 'moe_gating_linear', 'moe_gating_routing_topk'
COUNTS = {LINEAR: 1, TOPK: 12}
SAMPLES = {LINEAR: [0.004] * 20, TOPK: [0.03] * 20}
STREAM = [0, 94000000]


def streams():
    return {op: [dict(enter=STREAM, exit=STREAM) for _ in range(20)] for op in SAMPLES}


def parse(name):
    """Native paired scopes carry no ordinal; number them in start order."""
    if name == annotation_name(STREAM_MARKER, 0):
        return STREAM_MARKER, 0
    if not isinstance(name, str) or not name.startswith('vidur_'):
        return None
    operator = name[len('vidur_'):]
    ORDINALS[operator] = ORDINALS.get(operator, -1) + 1
    return operator, ORDINALS[operator]


def kernel_of(events, launch):
    return [e for e in events if e.get('cat') == 'kernel' and e['args'].get('correlation') == launch['args'].get('correlation')]


def scopes(events, operator):
    return sorted((e for e in events if e.get('cat') == 'user_annotation' and e['name'] == 'vidur_' + operator), key=lambda e: e['ts'])


def launches_in(events, scope):
    return sorted((e for e in events if e.get('cat') == 'cuda_runtime' and e['ts'] > scope['ts']
                   and e['ts'] + e['dur'] < scope['ts'] + scope['dur'] and (e['pid'], e['tid']) == (scope['pid'], scope['tid'])),
                  key=lambda e: e['ts'])


def with_marker(events):
    """Wrap the four tracer priming launches, which precede every vidur scope, in the stream-marker annotation."""
    events = copy.deepcopy(events)
    first = min(scopes(events, LINEAR) + scopes(events, TOPK), key=lambda e: e['ts'])
    primes = sorted((e for e in events if e.get('cat') == 'cuda_runtime' and e['name'] == 'cudaLaunchKernel'
                     and (e['pid'], e['tid']) == (first['pid'], first['tid']) and e['ts'] < first['ts']
                     and any(k['name'].startswith('void at::native::vectorized_elementwise') for k in kernel_of(events, e))),
                    key=lambda e: e['ts'])
    assert len(primes) == 4, len(primes)
    start, end = primes[0]['ts'] - 0.5, primes[-1]['ts'] + primes[-1]['dur'] + 0.5
    events.append(dict(ph='X', cat='user_annotation', name=annotation_name(STREAM_MARKER, 0), pid=first['pid'],
                       tid=first['tid'], ts=start, dur=end - start, args={}))
    return events


def run(events, samples=SAMPLES, counts=COUNTS, sample_streams=None, marker=STREAM):
    ORDINALS.clear()
    return associate(events, samples, counts, FIND, sample_streams or streams(), marker, parse)


def verdicts(result):
    return {op: r['verdict'] for op, r in result['operators'].items()}


def reasons(result, operator):
    return ' | '.join(result['operators'][operator]['reasons'])


ORDINALS = {}
MARKED = with_marker(BASE)
good = run(MARKED)
assert good['binding']['bound'] == (0, 7) and good['binding']['marker_kernels'] == 4, good['binding']
assert verdicts(good) == {LINEAR: 'ASSOCIATED', TOPK: 'ASSOCIATED'}, {op: reasons(good, op)[:300] for op in SAMPLES}
assert all(r['associated'] and not r['reasons'] for op in SAMPLES for r in good['operators'][op]['rows'])
summary = {op: dict(kernels=sorted({r['kernel_count'] for r in good['operators'][op]['rows']}),
                    other=sorted({r['other_device_activities'] for r in good['operators'][op]['rows']}),
                    span=good['operators'][op]['summary']['span_us']['median'],
                    gap=good['operators'][op]['summary']['internal_gap_us']['median'],
                    launch_gap=good['operators'][op]['rows'][0]['cpu_launch_end_to_start_gaps_us'][:3]) for op in SAMPLES}
print(json.dumps(summary))
controls = {}


def control(name, events=None, expected=None, needle='', **kwargs):
    result = run(MARKED if events is None else events, **kwargs)
    assert verdicts(result) == expected, (name, verdicts(result), {op: reasons(result, op)[:400] for op in SAMPLES})
    failing = [op for op, v in expected.items() if v == 'UNVERIFIED']
    assert all(needle in reasons(result, op) for op in failing), (name, {op: reasons(result, op)[:400] for op in failing})
    controls[name] = 'PASS'
    return result


BOTH = {LINEAR: 'UNVERIFIED', TOPK: 'UNVERIFIED'}
ONLY_LINEAR = {LINEAR: 'UNVERIFIED', TOPK: 'ASSOCIATED'}
ONLY_TOPK = {LINEAR: 'ASSOCIATED', TOPK: 'UNVERIFIED'}

events = copy.deepcopy(MARKED)
memcpy = next(e for e in launches_in(events, scopes(events, TOPK)[0]) if e['name'] == 'cudaMemcpyAsync')
del memcpy['args']['correlation']
control('missing_memcpy_correlation', events, ONLY_TOPK, 'cudaMemcpyAsync has no correlation')

events = copy.deepcopy(MARKED)
first, second = [kernel_of(events, e)[0] for e in launches_in(events, scopes(events, TOPK)[0])
                 if e['name'] == 'cudaLaunchKernel'][:2]
second['ts'] = first['ts'] + first['dur'] / 2
control('overlap', events, ONLY_TOPK, 'overlapping device activity')

events = copy.deepcopy(MARKED)
del kernel_of(events, launches_in(events, scopes(events, LINEAR)[0])[-1])[0]['args']['stream']
control('missing_stream_identity', events, ONLY_LINEAR, 'without device/stream identity')

events = copy.deepcopy(MARKED)
scope = scopes(events, LINEAR)[0]
kernel = kernel_of(events, next(e for e in launches_in(events, scope) if 'Launch' in e['name']))[0]
assert kernel['ts'] > scope['ts'], 'fixture kernel must start after its host scope'
middle = (scope['ts'] + kernel['ts']) / 2
foreign = dict(kernel, ts=middle, dur=min(0.1, (kernel['ts'] - middle) / 2), args=dict(kernel['args'], correlation=99999991))
events.append(foreign)
control('unowned_activity_without_launch', events, ONLY_LINEAR, 'unowned device activities')
events.append(dict(ph='X', cat='cuda_runtime', name='cudaLaunchKernel', pid=scope['pid'], tid=scope['tid'],
                   ts=scope['ts'] - 2.0, dur=0.5, args=dict(correlation=99999991)))
control('activity_enqueued_before_scope', events, {LINEAR: 'ASSOCIATED', TOPK: 'ASSOCIATED'})

events = copy.deepcopy(MARKED)
launch = next(e for e in launches_in(events, scopes(events, LINEAR)[0]) if 'Launch' in e['name'])
launch['ts'] = scopes(events, LINEAR)[0]['ts'] - 0.1
control('crossing_boundary', events, ONLY_LINEAR, 'cross the annotation boundary')

mismatched = streams()
mismatched[LINEAR][5] = dict(enter=[0, 1], exit=STREAM)
control('event_stream_mismatch', None, ONLY_LINEAR, 'differs from marker stream', sample_streams=mismatched)
result = control('marker_missing', BASE, BOTH, 'binding: 0 stream-marker annotations')
assert all(not r['associated'] and r['reasons'][0].startswith('binding:') for op in SAMPLES for r in result['operators'][op]['rows'])
control('marker_stream_not_captured', None, BOTH, 'no captured torch stream', marker=None)

events = copy.deepcopy(MARKED)
marker = next(e for e in events if e.get('name') == annotation_name(STREAM_MARKER, 0))
for launch in launches_in(events, marker):
    for activity in kernel_of(events, launch):
        activity['args']['device'] = 1
control('marker_device_mismatch', events, BOTH, 'differs from torch device')

control('native_count_mismatch', None, ONLY_LINEAR, 'native paired', counts={LINEAR: 2, TOPK: 12})
events = copy.deepcopy(MARKED)
alias = next(e for e in launches_in(events, scopes(events, LINEAR)[0]) if 'Launch' in e['name'])
events.append(dict(alias))
control('duplicate_launch_alias', events, ONLY_LINEAR, 'launch aliases')
control('sample_count_mismatch', None, ONLY_LINEAR, 'do not match 21 samples', samples={LINEAR: [0.004] * 21, TOPK: [0.03] * 20})
events = copy.deepcopy(MARKED)
scope = scopes(events, LINEAR)[0]
kernel = kernel_of(events, next(e for e in launches_in(events, scope) if 'Launch' in e['name']))[0]
launch_ts = {e['args']['correlation']: e['ts'] for e in events
             if e.get('cat') in ('cuda_runtime', 'cuda_driver') and 'correlation' in (e.get('args') or {})}
bound = (kernel['args']['device'], kernel['args']['stream'])
window_end = min(e['ts'] for e in events if e.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset')
                 and (e['args'].get('device'), e['args'].get('stream')) == bound
                 and launch_ts.get(e['args'].get('correlation'), -1) >= scope['ts'] + scope['dur'])
span_end = kernel['ts'] + kernel['dur']
assert window_end - span_end > 0.3, window_end - span_end
events.append(dict(kernel, cat='gpu_memcpy', name='Memcpy DtoD (Device -> Device)', ts=span_end + 0.1, dur=0.1,
                   args=dict(kernel['args'], correlation=99999992)))
result = control('trailing_orphan_memcpy', events, ONLY_LINEAR, 'unowned device activities')
assert not result['operators'][LINEAR]['rows'][0]['associated'] and result['operators'][LINEAR]['rows'][1]['associated']
import importlib.util
spec = importlib.util.spec_from_file_location('reviewed02_trace', 'reviewed02/attribute_trace01.py')
reviewed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reviewed)
ORDINALS.clear()
missed = reviewed.associate(events, SAMPLES, COUNTS, FIND, streams(), STREAM, parse)
assert missed['operators'][LINEAR]['verdict'] == 'ASSOCIATED', 'control must expose the reviewed02 defect'
controls['trailing_orphan_memcpy_on_reviewed02'] = 'ASSOCIATED (defect reproduced)'

events = copy.deepcopy(MARKED)
linear_launch = next(e for e in launches_in(events, scopes(events, LINEAR)[0]) if 'Launch' in e['name'])
topk_launch = next(e for e in launches_in(events, scopes(events, TOPK)[0]) if 'Launch' in e['name'])
topk_launch['args']['correlation'] = linear_launch['args']['correlation']
result = control('shared_correlation', events, BOTH, 'shared by')
for op in SAMPLES:
    rows = result['operators'][op]['rows']
    assert not rows[0]['associated'] and any('shared by' in r for r in rows[0]['reasons']), (op, rows[0]['reasons'])
    assert rows[1]['associated'], (op, rows[1]['reasons'])
print(json.dumps(controls))
print('FIXTURE_CHECK PASS')
