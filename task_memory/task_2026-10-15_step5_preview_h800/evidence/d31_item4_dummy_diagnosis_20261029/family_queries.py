"""Reprice recorded all-dummy shapes after the DES diagnostic has stopped.

KERNEL_ONLY is a counterfactual table selection, not a simulator correction.
No per-step native duration is passed to a predictor.
"""
import dataclasses
import json
from frontier.types import MeasurementType, ClusterType

PHASES = ('pre_dispatch', 'dispatch', 'routed_compute', 'combine', 'post_combine')

def layer_row(stage):
    layer = stage.layer_execution_times[0]
    out = dict(op_times_ms=dict(stage.op_times),
               attention_ms=stage.get_single_layer_attention_scope_time(),
               post_attention_ms=stage.get_single_layer_post_attention_time(),
               kernel_gap_ms=layer.kernel_gap_time,
               input_cast_ms=stage.input_cast_time,
               final_residual_ms=stage.final_residual_time,
               attention=dataclasses.asdict(layer.attention_time_component),
               ffn=dataclasses.asdict(layer.moe_or_mlp_time_component),
               communication=dataclasses.asdict(layer.communication_time_component),
               residual=dataclasses.asdict(layer._residual_time))
    if layer._is_moe:
        out['phases'] = {phase: list(layer.moe_phase_operator_times(phase)) for phase in PHASES}
        out['gaps_ms'] = {phase: layer.moe_phase_kernel_gap_time(phase) for phase in PHASES}
    return out

def query_families(predictor, dummy, waves, out):
    select = predictor._select_measurement_type_for_batch
    with (out / 'family_queries.jsonl').open('w') as stream:
        def write(**row):
            stream.write(json.dumps(row, default=str) + '\n')
        try:
            for family in (MeasurementType.CUDA_EVENT, MeasurementType.KERNEL_ONLY):
                predictor._select_measurement_type_for_batch = lambda batch: family
                for layer_id in range(predictor._model_config.num_layers):
                    dense = not predictor._model_config.is_moe_layer(layer_id)
                    stage = predictor.predict_stage_execution_time(
                        dummy, 0, ClusterType.PREFILL, layer_id=layer_id,
                        num_layers=1, include_ffn=dense)
                    write(family=family.value, scope='attention_and_dense' if dense else 'attention',
                          layer=layer_id, **layer_row(stage))
                for layer_id, records in waves:
                    groups = {}
                    for record in records:
                        batch = record.batch
                        key = (batch.lane_workload.local_token_counts,
                               batch.moe_pre_routing_effective_total_tokens)
                        groups.setdefault(key, []).append(record)
                    for records_group in groups.values():
                        batch = records_group[0].batch
                        stage = predictor.predict_stage_execution_time(
                            batch, 0, ClusterType.PREFILL, layer_id=layer_id,
                            num_layers=1, include_attention=False)
                        write(family=family.value, scope='moe', layer=layer_id,
                              ep_ids=[record.ep_id for record in records_group],
                              routed_tokens=batch.lane_workload.routed_token_count,
                              local_token_counts=batch.lane_workload.local_token_counts,
                              pre_routing_tokens=batch.moe_pre_routing_effective_total_tokens,
                              **layer_row(stage))
        finally:
            predictor._select_measurement_type_for_batch = select
    print('PASS: unchanged shapes repriced from CUDA_EVENT and KERNEL_ONLY operator tables', flush=True)
