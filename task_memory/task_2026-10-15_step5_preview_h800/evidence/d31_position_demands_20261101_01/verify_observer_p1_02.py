"""Direct fault injection of the unchanged observer wrappers; no Simulator or fit."""
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import inspect
from io import StringIO
import json
from pathlib import Path
import sys
import textwrap
from types import SimpleNamespace

from frontier.execution_time_predictor.shared_prediction_model_manager import ExecutionTimePredictionModelManager
from frontier.execution_time_predictor.sklearn_moe_execution_time_predictor import SklearnMoEExecutionTimePredictor
from frontier.profiling.moe.inputs import MoERoutingProfileInput, MoESourceFrame

ROOT = Path(__file__).resolve().parent
ENTRY = ROOT / 'observe_runtime01.py'
source = ENTRY.read_text()
tree = ast.parse(source)
names = ('observe', 'refuse_fit', 'record_load', 'record_position', 'record_operator')
definitions = {node.name: node for node in ast.walk(tree)
               if isinstance(node, ast.FunctionDef) and node.name in names}
assert set(definitions) == set(names)
body = """def build(originals, loads, forwards, operators, save):
    state = dict(status='RUNNING', cache_load_calls=0, successful_position_calls=0,
        successful_operator_calls=0, observed_forward_groups=0, first_rejection=None,
        observation_verified=True, recording_failures=[], position_prices_executed=False,
        canonical_position_schedule_coverage=False)
    current = {}
    groups, queries, indices = set(), set(), {}
    inputs = {'PREFILL': [], 'DECODE': []}
    methods = Counter()
    case = 'h200_32'
"""
body += '\n'.join(textwrap.indent(ast.unparse(definitions[name]), '    ') for name in names)
body += """
    def current_context():
        return dict(current)
    return SimpleNamespace(state=state, load=record_load, position=record_position,
        operator=record_operator, observe=observe, refuse_fit=refuse_fit,
        current_context=current_context, queries=queries, inputs=inputs)
"""
namespace = dict(Counter=Counter, json=json, MoERoutingProfileInput=MoERoutingProfileInput,
                 MoESourceFrame=MoESourceFrame, SimpleNamespace=SimpleNamespace)
exec(compile(body, str(ENTRY) + ':extracted_wrappers', 'exec'), namespace)
build = namespace['build']
checks = []

class FaultStream(StringIO):
    def __init__(self, fault=None):
        super().__init__()
        self.fault = fault
    def write(self, value):
        if self.fault == 'write':
            raise OSError('injected recording write failure')
        return super().write(value)
    def flush(self):
        if self.fault == 'flush':
            raise OSError('injected recording flush failure')
        return super().flush()
    def close(self):
        if self.fault == 'close':
            raise OSError('injected recording close failure')
        return super().close()

predictor = SimpleNamespace(_cluster_type=SimpleNamespace(name='DECODE'),
    _active_measurement_type=SimpleNamespace(value='KERNEL_ONLY'),
    _replica_config=SimpleNamespace(attn_tensor_parallel_size=8),
    _step5_layer_metadata=SimpleNamespace(attention_spec=SimpleNamespace(global_layer_id=3)),
    _step5_ffn_costs={'moe_grouped_gemm': dict(duration_ms=1.25, kernel_count=2)})
frames = tuple(SimpleNamespace(lane_id=index, intervals=(SimpleNamespace(length=1, start=6153),),
    physical_rows=16, gating_runtime_context='standalone_legacy', graph_mode='FULL',
    forward_group_id=41, source_batch_id=index + 7) for index in range(2))
lane = SimpleNamespace(ep_id=9, local_token_counts=tuple(range(22)),
    routing_source=SimpleNamespace(policy_id='position_cyclic', source_lanes=frames,
        gathered_physical_rows=32, live_rows=2))
position_kwargs = dict(layer_id=3, include_attention=True, include_stage_owned=True, pipeline_stage=0)
operator_kwargs = dict(context={}, native_binding={'selected_native_metadata': {'native': 'observed'}},
    gathered_width=32, ordered_counts=lane.local_token_counts, all_dummy=False)
load_args = (predictor, 'operator', [1], ['num_tokens'], 'duration', None, {'cluster_type': 'decode'}, False, None)

def check(name, call_kind, *, stream_fault=None, save_fault=False, original_error=False, context_fault=False):
    calls = Counter()
    model = SimpleNamespace(_frontier_model_hash='observed')
    expected = (model, 1.0) if call_kind == 'load' else (object() if call_kind == 'position' else 1.25)
    rejection = ValueError('original strict binding rejection') if original_error else None
    def original(*args, **kwargs):
        calls['original'] += 1
        if rejection is not None:
            raise rejection
        return expected
    def save():
        if save_fault:
            raise OSError('injected recording save failure')
    stream = FaultStream(stream_fault)
    observer = build((None, original, original, original), stream, stream, stream, save)
    if call_kind == 'load' and save_fault:
        observer.state['cache_load_calls'] = 19
    observer.state['canonical_position_schedule_coverage'] = bool(stream_fault or save_fault or context_fault)
    if call_kind == 'load':
        invoke = lambda: observer.load(*load_args)
    elif call_kind == 'position':
        selected_lane = SimpleNamespace(ep_id=lane.ep_id, local_token_counts=lane.local_token_counts,
            routing_source=SimpleNamespace(**vars(lane.routing_source))) if context_fault else lane
        if context_fault:
            selected_lane.routing_source.policy_id = 'recording_source_failure'
        invoke = lambda: observer.position(predictor, None, selected_lane, **position_kwargs)
    else:
        selected_predictor = SimpleNamespace(**vars(predictor)) if context_fault else predictor
        if context_fault:
            selected_predictor._step5_layer_metadata = object()
        invoke = lambda: observer.operator(selected_predictor, 'moe_grouped_gemm',
            {'num_tokens': 32}, **operator_kwargs)
    try:
        actual = invoke()
    except Exception as error:
        assert rejection is not None and error is rejection, (name, type(error).__name__, str(error))
    else:
        assert rejection is None and actual is expected, name
    assert calls['original'] == 1, name
    has_recording_fault = bool(stream_fault or save_fault or context_fault)
    if has_recording_fault:
        assert observer.state['recording_failures'], name
        assert not observer.state['observation_verified'], name
        assert not observer.state['canonical_position_schedule_coverage'], name
    else:
        assert not observer.state['recording_failures'], name
    if original_error and call_kind in ('position', 'operator'):
        retained = observer.state['first_rejection']
        assert retained['exception_type'] == 'ValueError' and retained['error'] == str(rejection), name
        if call_kind == 'position':
            assert retained['rejection_kind'] == 'position_binding', name
            assert 'operator' not in retained and not observer.queries, name
            context = retained['position_call']
            assert context['layer_id'] == 3 and context['ep_rank'] == 9, name
            assert context['ordered_local_counts'] == list(lane.local_token_counts), name
            assert context['graph_modes'] == ['FULL', 'FULL'] and context['source_physical_rows'] == [16, 16], name
    assert observer.current_context() == {}, name
    checks.append(dict(name=name, status='PASS', original_delegations=calls['original'],
                       recording_failures=len(observer.state['recording_failures'])))

for kind in ('load', 'position', 'operator'):
    check(kind + '_success', kind)
    check(kind + '_original_exception', kind, original_error=True)
    for fault in ('write', 'flush'):
        if kind != 'operator' or fault != 'flush':
            check(kind + '_return_with_' + fault + '_failure', kind, stream_fault=fault)
        if kind != 'load':
            check(kind + '_original_exception_with_' + fault + '_failure', kind,
                  stream_fault=fault, original_error=True)
    if kind != 'operator':
        check(kind + '_return_with_save_failure', kind, save_fault=True)
    if kind != 'load':
        check(kind + '_original_exception_with_save_failure', kind, save_fault=True, original_error=True)
        check(kind + '_return_with_context_failure', kind, context_fault=True)
        check(kind + '_original_exception_with_context_failure', kind, context_fault=True, original_error=True)

nested_calls = Counter()
nested_error = ValueError('original operator support rejection')
observer = None
def nested_operator(*args, **kwargs):
    nested_calls['operator'] += 1
    raise nested_error
def nested_position(*args, **kwargs):
    nested_calls['position'] += 1
    return observer.operator(predictor, 'moe_grouped_gemm', {'num_tokens': 32}, **operator_kwargs)
observer = build((None, None, nested_position, nested_operator), StringIO(), StringIO(), StringIO(), lambda: None)
try:
    observer.position(predictor, None, lane, **position_kwargs)
except Exception as error:
    assert error is nested_error
else:
    raise AssertionError('Nested original exception not preserved')
assert nested_calls == dict(position=1, operator=1)
assert observer.state['first_rejection']['rejection_kind'] == 'operator'
assert observer.state['first_rejection']['position_call']['ep_rank'] == 9
assert observer.current_context() == {}
checks.append(dict(name='nested_original_operator_rejection_not_overwritten', status='PASS'))
observer.state.update(status='COMPLETE', canonical_position_schedule_coverage=True)
observer.observe('stream_close', FaultStream('close').close)
assert observer.state['status'] == 'UNVERIFIED'
assert not observer.state['canonical_position_schedule_coverage']
checks.append(dict(name='late_stream_close_failure_invalidates_coverage', status='PASS'))

methods = dict(refuse_fit=ExecutionTimePredictionModelManager._create_estimator_and_params,
    record_load=ExecutionTimePredictionModelManager._fit_single_model,
    record_position=SklearnMoEExecutionTimePredictor._predict_step5_position_execution,
    record_operator=SklearnMoEExecutionTimePredictor._predict_step5_ffn_operator)
for name, method in methods.items():
    wrapper = definitions[name]
    actual = [arg.arg for arg in wrapper.args.posonlyargs + wrapper.args.args + wrapper.args.kwonlyargs]
    expected = list(inspect.signature(method).parameters)
    assert actual == expected, (name, actual, expected)
    checks.append(dict(name=name + '_production_signature', parameters=expected, status='PASS'))
compile(source, str(ENTRY), 'exec')
compile((ROOT / 'consume_normal_init01.py').read_text(), str(ROOT / 'consume_normal_init01.py'), 'exec')
checks.append(dict(name='observer_and_consumer_syntax', status='PASS'))
result = dict(status='PASS', verified_at_utc=datetime.now(timezone.utc).isoformat(),
    purpose='BOUNDED_OBSERVER_P1_FAULT_INJECTION', entry=str(ENTRY),
    entry_sha256=hashlib.sha256(ENTRY.read_bytes()).hexdigest(),
    verification_script=str(Path(__file__)), python=sys.version, checks=checks,
    passed=len(checks), simulator_executed=False, fits_executed=False,
    limit='Constructed wrapper faults; not actual position coverage or initialization evidence')
(ROOT / 'verification_p1_02.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(dict(status=result['status'], passed=result['passed'], entry_sha256=result['entry_sha256'])))
