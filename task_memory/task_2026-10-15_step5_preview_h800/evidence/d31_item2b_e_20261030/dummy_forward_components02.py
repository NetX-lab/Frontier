"""CPU-only D31 diagnostic: observe the first mixed and all-dummy forward.

No predictor values, descriptors, graph policies, or scheduler behavior are changed.
The existing trace is replayed until all four dummy stages of ordinal 1 finish.
"""
import dataclasses
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
import time

REPO = Path('/data/ycfeng/Frontier/.worktrees/step5-d31-e-candidate02-20261030')
ROOT = Path('/data/ycfeng/tmp/d31_item2b_e_20261030')
SOURCE_CACHE = Path('/data/ycfeng/tmp/d31_diag/wave_frontier2/h200_64_wave/cache')
TRACE = Path('/data/ycfeng/tmp/d31_diag/wave_frontier/trace16.csv')
OPTIONS = Path('/data/ycfeng/tmp/step5_d31_profiles_20261026/options05/predictor_options_h200_64_host_wave.json')
OUT = ROOT / sys.argv[1] if len(sys.argv) > 1 else ROOT / 'actual_des'
OUT.mkdir(exist_ok=True)
if not (OUT / 'cache').exists():
    shutil.copytree(SOURCE_CACHE, OUT / 'cache')
sys.path.insert(0, str(REPO))
from tests.integration.step5_pd.frontier_workload import command
from frontier.entities.batch import DummyForwardBatch
from frontier.scheduler.cluster_scheduler.base_cluster_scheduler import BaseClusterScheduler
from frontier.scheduler.utils import dp_dummy_forward as dummy
from frontier.events.prefill_sync_event import PrefillSyncEvent
from frontier.events.batch_stage_end_event import BatchStageEndEvent
from frontier.types import ClusterType

stream = (OUT / 'components.jsonl').open('w')
def write(kind, **row):
    stream.write(json.dumps(dict(kind=kind, **row), default=str) + '\n')
    stream.flush()

def descriptor(batch):
    names = ('forward_start_descriptor', 'mrv2_dummy_descriptor', 'decode_cuda_graph_metadata', 'dp_forward_shape')
    out = {}
    for name in names:
        value = getattr(batch, name, None)
        if value is not None:
            out[name] = dataclasses.asdict(value) if dataclasses.is_dataclass(value) else str(value)
    return out

def identity(batch):
    return dict(batch_id=batch.id, lane=getattr(batch, '_stage_owner_replica_local_id', None),
                dummy=isinstance(batch, DummyForwardBatch),
                ordinal=batch.forward_index if isinstance(batch, DummyForwardBatch) else None,
                group=getattr(getattr(batch, 'forward_start_descriptor', None), 'group_id', None))

def execution(stage):
    layer = stage.layer_execution_times[0]
    return dict(op_times_ms=dict(stage.op_times),
                attention_ms=stage.get_single_layer_attention_scope_time(),
                layer_attention_ms=layer.get_single_layer_attention_scope_time(),
                post_attention_ms=stage.get_single_layer_post_attention_time(),
                kernel_gap_ms=layer.kernel_gap_time if hasattr(layer, 'kernel_gap_time') else None,
                embedding_ms=stage.embedding_time, embedding_allreduce_ms=stage.embedding_allreduce_time,
                input_cast_ms=stage.input_cast_time,
                attention_component=dataclasses.asdict(layer.attention_time_component),
                communication_component=dataclasses.asdict(layer.communication_time_component))

retained_predictor = None
retained_dummy = None
retained_waves = []

observed_predictors = set()
original_layer = dummy._predict_layer
def predict_layer(scheduler, stage_id, batch, layer_id):
    global retained_predictor, retained_dummy
    predictor = scheduler._predictor
    if scheduler._cluster_type == ClusterType.PREFILL and id(predictor) not in observed_predictors:
        observed_predictors.add(id(predictor))
        original_stage = predictor.predict_stage_execution_time
        def observe_stage(source, stage_id, cluster_type=None, **kwargs):
            result = original_stage(source, stage_id, cluster_type, **kwargs)
            layer_id = kwargs.get('layer_id')
            if (isinstance(source, DummyForwardBatch) and source.forward_index == 1
                    and kwargs.get('include_ffn', True)
                    and layer_id is not None and not predictor._model_config.is_moe_layer(layer_id)):
                write('dense_ffn', **identity(source), layer=layer_id,
                      measurement=str(predictor._active_measurement_type),
                      post_attention_ms=result.get_single_layer_post_attention_time())
            return result
        predictor.predict_stage_execution_time = observe_stage
    if scheduler._cluster_type == ClusterType.PREFILL and batch.forward_index == 1:
        retained_predictor, retained_dummy = scheduler._predictor, batch
    result = original_layer(scheduler, stage_id, batch, layer_id)
    if scheduler._cluster_type == ClusterType.PREFILL:
        write('attention', **identity(batch), layer=layer_id,
              measurement=str(scheduler._predictor._active_measurement_type),
              step_measurement=str(scheduler._predictor._step_measurement_type),
              descriptor=descriptor(batch), **execution(result))
    return result
dummy._predict_layer = predict_layer

original_start = dummy.start_dummy_forward
# The event's call site imports this function during event handling.
def start(scheduler, time, replica_id, stage_id, batch):
    result = original_start(scheduler, time, replica_id, stage_id, batch)
    if scheduler._cluster_type == ClusterType.PREFILL:
        write('stage_start', **identity(batch), t=time, launch_start=batch._forward_launch_start_time,
              host_delay=batch._forward_start_host_delay, descriptor=descriptor(batch))
    return result
dummy.start_dummy_forward = start

original_ready = PrefillSyncEvent.handle_event
def ready(self, scheduler, metrics_store):
    if self._cluster_type == ClusterType.PREFILL:
        write('pre_moe_ready', **identity(self._batch), layer=self._layer_id,
              t=self.time, attention_s=self._stage_execution_time)
    return original_ready(self, scheduler, metrics_store)
PrefillSyncEvent.handle_event = ready

original_plan = BaseClusterScheduler._prepare_moe_ep_wave_plan
def plan(self, **kwargs):
    capture = self._cluster_type == ClusterType.PREFILL
    if capture:
        kwargs['capture_lane_timings'] = True
    result = original_plan(self, **kwargs)
    if capture:
        phases = ('pre_dispatch', 'dispatch', 'routed_compute', 'combine', 'post_combine')
        if all(isinstance(b, DummyForwardBatch) and b.forward_index == 1 for b in result.wave_inputs.source_batches.values()):
            retained_waves.append((kwargs['layer_id'], result.phase_times.lane_records))
        records = []
        for record in result.phase_times.lane_records:
            layer = record.execution_time.layer_execution_times[0]
            ops = {phase: list(layer.moe_phase_operator_times(phase)) for phase in phases}
            gaps = {phase: layer.moe_phase_kernel_gap_time(phase) for phase in phases}
            records.append(dict(ep_id=record.ep_id, descriptor=descriptor(record.batch),
                                routed_tokens=record.batch.lane_workload.routed_token_count,
                                local_token_counts=record.batch.lane_workload.local_token_counts,
                                pre_routing_tokens=record.batch.moe_pre_routing_effective_total_tokens,
                                phases=ops, gaps_ms=gaps, operator_costs=layer._step5_ffn_operator_costs))
        times = result.phase_times._asdict()
        times.pop('lane_records')
        write('moe_wave', group=result.wave_inputs.step_id, layer=kwargs['layer_id'],
              t=kwargs['time'], end=result.timing.wave_end_time_s,
              source=[dict(**identity(b), descriptor=descriptor(b)) for b in result.wave_inputs.source_batches.values()],
              measurement=str(self._predictor._active_measurement_type),
              step_measurement=str(self._predictor._step_measurement_type),
              times_ms=times, lanes=records)
    return result
BaseClusterScheduler._prepare_moe_ep_wave_plan = plan

class ProbeComplete(Exception):
    pass
completed = set()
original_end = BatchStageEndEvent.handle_event
def end(self, scheduler, metrics_store):
    if self._cluster_type == ClusterType.PREFILL and isinstance(self._batch, DummyForwardBatch):
        write('stage_end', **identity(self._batch), t=self.time, exec_s=self._batch_stage.execution_time)
        if self._batch.forward_index == 1:
            completed.add(self._replica_local_id)
            if len(completed) == 4:
                raise ProbeComplete()
    return original_end(self, scheduler, metrics_store)
BatchStageEndEvent.handle_event = end

engine = json.loads((REPO / 'tests/integration/step5_pd/canonical_run_h200.json').read_text())['engine']
argv = command('h200_64', engine, TRACE, OUT, json.loads(OPTIONS.read_text()), True)
argv = argv[argv.index('frontier.main') + 1:]
(OUT / 'command.json').write_text(json.dumps(argv, indent=2) + '\n')
write('environment', python=sys.version, executable=sys.executable, source=str(REPO),
      trace=str(TRACE), options=str(OPTIONS), stop='four PREFILL dummy ordinal=1 stage ends')
sys.argv = ['frontier.main', *argv]
started = time.monotonic()
try:
    runpy.run_module('frontier.main', run_name='__main__')
except ProbeComplete:
    write('complete', wall_s=time.monotonic()-started, lanes=sorted(completed))
    print('PASS: first all-dummy group completed; components recorded', flush=True)
    if len(sys.argv) > 0 and os.environ.get('D31_QUERY_FAMILIES') == '1':
        from family_queries import query_families
        query_families(retained_predictor, retained_dummy, retained_waves, OUT)
finally:
    stream.close()
