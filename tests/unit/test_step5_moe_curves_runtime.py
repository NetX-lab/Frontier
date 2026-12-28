"""Actual P/D curve callers on source-valid, explicitly unadmitted CPU observations."""

import json
from collections import Counter
from copy import copy, deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest

from frontier.config import global_vars, ReplicaConfig, ClusterConfig, MetricsConfig, VllmV1SchedulerConfig
from frontier.entities import Batch, Request
from frontier.entities.batch import DummyForwardBatch
from frontier.execution_time_predictor.moe_dataset_training import position_moe_operator_facts
from frontier.execution_time_predictor.shared_prediction_model_manager import ExecutionTimePredictionModelManager
from frontier.execution_time_predictor.random_forrest_execution_time_predictor import RandomForrestExecutionTimePredictor
from frontier.execution_time_predictor.sklearn_moe_execution_time_predictor import SklearnMoEExecutionTimePredictor
from frontier.moe_ep_workload import materialize_layer_ep_workload, build_contiguous_expert_ownership
from frontier.moe_load_imbalance import moe_native_binding_context, moe_operator_curve_features
from frontier.moe_routing_policy import SourceLaneRouting, WaveRoutingSource, TokenInterval
from frontier.profiling.moe.inputs import MoERoutingProfileInput, MoESourceFrame
from frontier.profiling.collectives.vllm_forward_collectives import step5_dispatch_row, bytes_per_row
from frontier.operators.families import get_comm_operator
from frontier.scheduler.utils.batch_builders import build_virtual_global_batch
from frontier.scheduler.utils.ep_wave_inputs import dp_forward_shape, prepare_ep_wave_inputs
from frontier.scheduler.utils.forward_start_agreement import bind_forward_start
from frontier.scheduler.utils.layer_workload import materialize_layer_workload
from frontier.provenance import AdmissionPolicy
from frontier.types import ClusterType, MeasurementType
from tests.helpers.provenance_fixtures import stage_existing_test_files
from tests.unit.test_moe_prediction_coverage import curve_rows
from tests.unit.test_step5_measured_ffn import _config, _tables, _metadata
from tests.unit.test_step5_measured_training import _row, _write
from tests.unit.test_measured_cc_backend_step5 import _backend, _row as comm_row, _dp_row


def _source(dp, contexts):
    return WaveRoutingSource('position_cyclic', tuple(SourceLaneRouting(
        lane, lane, -1, 1, 'FULL', 'standalone_legacy', 8,
        len(contexts) if lane == 0 else 0,
        tuple(TokenInterval(c, 1) for c in contexts) if lane == 0 else ()) for lane in range(dp)), dp * 8)


def _lane(source, layer=3, rank=0):
    ep = len(source.source_lanes) * 8
    return materialize_layer_ep_workload(policy_id='position_cyclic', routing_source=source,
        target_replica_id=0, global_layer_id=layer, routing_token_count=source.gathered_physical_rows,
        router_topk=8, total_expert_num=352, moe_expert_parallel_size=ep,
        expert_to_ep=build_contiguous_expert_ownership(352, ep)).lane(rank)


def _observations(templates, replica):
    """Regenerate declared CPU observations for each native group and source."""
    rows = []
    model, dp = replica.model_config, replica.attn_dp
    for positions in ((6160,) * 4, (6161,) * 4, ()):
        source = _source(dp, positions)
        routing = MoERoutingProfileInput('CPU_OBSERVATION_' + str(positions), tuple(
            MoESourceFrame(s.lane_id, tuple(i.length for i in s.intervals),
                tuple(i.start for i in s.intervals), s.physical_rows, s.gating_runtime_context)
            for s in source.source_lanes), source.gathered_physical_rows, 'operator_curves')
        for group, group_rows in templates.groupby('moe_layer_ids'):
            layer = int(group.split('-')[0])
            for scope, rank in [('source_local', i) for i in range(dp)] + [('dp_gathered', i) for i in range(dp * 8)]:
                template = group_rows.loc[group_rows.moe_frame_scope.eq(scope)].iloc[0].to_dict()
                local = source.source_lanes[rank if scope == 'source_local' else rank // 8]
                count = _lane(source, layer, rank).local_token_counts if scope == 'dp_gathered' else None
                physical = source.gathered_physical_rows if count is not None else local.physical_rows
                live = source.live_rows if count is not None else local.live_rows
                row = dict(template, num_tokens=physical, expert_parallel_size=dp * 8,
                    live_routing_token_count=live, masked_routing_token_count=physical-live,
                    moe_source_lane_id=local.lane_id, moe_ep_rank=rank if count is not None else None,
                    routing_input=json.dumps(routing.to_json()), moe_input_id=routing.moe_input_id,
                    gathered_physical_rows=source.gathered_physical_rows, graph_mode='full')
                contracts = json.loads(row['typed_operator_contracts'])
                row['typed_operator_contracts'] = json.dumps({name: model.get_model_architecture_profile().resolve_layer_contract(
                    model, layer_id=layer, operator_name=name, moe_tp_size=1,
                    expert_parallel_size=dp * 8).typed_metadata_identity() for name in contracts})
                native = json.loads(row['native_context'])
                for name in ('activation_layout', 'scale_layout', 'source_activation_layout', 'source_scale_layout'):
                    if native[name] is not None:
                        native[name]['shape'][0] = 8 if name.startswith('source_') else source.gathered_physical_rows
                if count is not None:
                    native['native_padding']['num_tokens_post_padded'] = sum((n+15)//16*16 for n in count)
                    row['num_tokens_post_padded'] = native['native_padding']['num_tokens_post_padded']
                    row.update(moe_operator_curve_features(physical_rows=physical,
                        expert_token_counts=count, hidden_dim=model.embedding_dim,
                        expert_hidden_dim=int(row['expert_hidden_dim']), router_topk=8),
                        expert_token_counts=json.dumps(count))
                row.update(native_context=json.dumps(native), native_binding=json.dumps(moe_native_binding_context(native),
                    sort_keys=True, separators=(',', ':')))
                for name in contracts:
                    row[f'time_stats.{name}.median'] = .05 + (.001 * sum(count) if count is not None else .002 * live)
                    row[f'time_stats.{name}.device_activity_median'] = row[f'time_stats.{name}.median']
                    if count is not None and source.live_rows == 0:
                        row[f'time_stats.{name}.median'] = .09
                    row[f'time_stats.{name}.kernel_count'] = (7 if any(count) else 2 if source.live_rows == 0 else 1) if count is not None else 3
                rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture(params=[2, 4])
def runtime(request, curve_rows, tmp_path, monkeypatch):
    old_replica, templates, _ = curve_rows
    dp = request.param
    for key, value in [('VLLM_VERSION', 'step-5-preview'),
                       ('SYS_ARCH', 'pd-disaggregation'), ('SIMULATION_MODE', 'offline'),
                       ('DECODE_CUDA_GRAPH_MODE', 'full_and_piecewise'), ('USE_CUDA_GRAPH', False),
                       ('KV_CONNECTOR', 'none'), ('CUDAGRAPH_CAPTURE_SIZES', [8, 16, 32])]:
        monkeypatch.setattr(global_vars, key, value)
    replica = ReplicaConfig(model_name='stepfun-ai/Step-5-Preview', device='h800', network_device='h800_dgx',
        attn_tensor_parallel_size=8, attn_dp=dp, moe_tensor_parallel_size=1, moe_expert_parallel_size=dp*8,
        moe_routing_distribution_type='position_cyclic', moe_all2all_backend='allgather_reducescatter',
        attention_backend='STEP5_DSA', kv_cache_dtype='auto')
    replica.cluster_num_replicas = dp
    model = replica.model_config
    scheduler = VllmV1SchedulerConfig(block_size=16, max_model_len=8192, batch_size_cap=8,
        max_tokens_in_batch=32, long_prefill_token_threshold=32, enable_chunked_prefill=True)
    observations = _observations(templates, replica)
    families = {}
    from tests.unit import test_step5_measured_ffn as ffn
    for method in (MeasurementType.KERNEL_ONLY, MeasurementType.CUDA_EVENT):
        directory = tmp_path / method.value
        directory.mkdir()
        with monkeypatch.context() as patch:
            patch.setattr(ffn, '_metadata', lambda m: {**_metadata(m), 'measurement_type': method.value})
            linear, moe = _tables(directory, model, token_counts=(4, 16, 32),
                expert_parallel_size=dp*8, include_stage_boundaries=True)
        current = observations.copy()
        current['measurement_type'] = method.value
        current.to_csv(moe, index=False)
        stage_existing_test_files(
            [moe],
            producer_family='moe',
            measurement_family=method.value,
            vllm_version_label='step-5-preview',
        )
        attention_dir = directory / 'attention'
        attention_dir.mkdir()
        attention = _write(attention_dir, [_row(model, layer,
            query=16 if method is MeasurementType.KERNEL_ONLY else (1,)*4,
            context=6160 if method is MeasurementType.KERNEL_ONLY else (6160,)*4,
            graph_mode='none' if method is MeasurementType.KERNEL_ONLY else 'full',
            phase='prefill' if method is MeasurementType.KERNEL_ONLY else 'decode') for layer in range(92)], method)
        families[method] = (linear, moe, attention)
    gap = tmp_path / 'gap.csv'
    pd.DataFrame(dict(execution_mode=['eager', 'cuda_graph'], num_tensor_parallel_workers=[8, 8],
        kernel_gap_us=[1., 2.])).to_csv(gap, index=False)
    stage_existing_test_files(
        [gap],
        producer_family='kernel_gap',
        measurement_family='CUDA_EVENT',
        vllm_version_label='step-5-preview',
    )
    config = _config()
    config._admission_policy = AdmissionPolicy(allow_development_only=True)
    config.skip_cpu_overhead_modeling = True
    config.prediction_max_tokens_per_request = config.prediction_max_prefill_chunk_size = 32
    config.prediction_max_batch_size = 8
    config.linear_op_input_file, config.moe_input_file, config.atten_input_file = map(str, families[MeasurementType.CUDA_EVENT])
    config.linear_op_kernel_only_input_file, config.moe_kernel_only_input_file, config.atten_kernel_only_input_file = map(str, families[MeasurementType.KERNEL_ONLY])
    config.kernel_gap_input_file = str(gap)
    comm = [{**comm_row(size, time_us), 'cuda_graph': graph}
            for size, time_us in ((1, 1), (2**24, 2)) for graph in (False, True)]
    for fp8 in (None, model.quantization_config.weight_block_size[1]):
        width = bytes_per_row(*step5_dispatch_row(
            model.embedding_dim, 8, model.torch_dtype, fp8, model.get_model_architecture_profile(),
        ))
        comm += [_dp_row('all_gatherv', [8]*dp, width, 10, graph) for graph in (False, True)]
    # The combine width does not depend on the dispatch quantization.
    comm += [_dp_row('reduce_scatterv', [8]*dp, model.embedding_dim*2, 20, graph) for graph in (False, True)]
    backend = _backend(tmp_path, comm)
    metrics = MetricsConfig(output_dir=str(tmp_path/'metrics'), cache_dir=str(tmp_path/'runtime_cache'),
        write_metrics=False, enable_chrome_trace=False)
    clusters = {role: ClusterConfig(replica_config=replica, replica_scheduler_config=scheduler,
        execution_time_predictor_config=config, cc_backend_config=backend.config, cluster_type=role)
        for role in (ClusterType.PREFILL, ClusterType.DECODE)}
    manager = ExecutionTimePredictionModelManager(clusters, metrics)
    aggregate = SimpleNamespace(prefill_replica_config=replica, decode_replica_config=replica,
        prefill_cluster_num_replicas=dp, decode_cluster_num_replicas=dp)
    predictors = {}
    for role in clusters:
        predictors[role] = RandomForrestExecutionTimePredictor(predictor_config=config, replica_config=replica,
            replica_scheduler_config=scheduler, metrics_config=metrics, cluster_config=aggregate,
            model_manager=manager, cluster_type=role, actual_replica_ids=list(range(dp)), cc_backend=backend)
    return predictors, replica, manager, backend


def _batch(lane):
    return SimpleNamespace(id='CPU_CURVE_QUERY', size=4, requests=[], is_idle=False,
        total_num_tokens=lane.routed_token_count, num_prefill_tokens=0, num_decode_tokens=4,
        lane_workload=lane, get_effective_total_tokens_rounded=lambda role: 8,
        get_effective_total_tokens_for_compute=lambda role: 8,
        get_decode_cuda_graph_runtime_mode=lambda: 'FULL',
        dp_forward_shape=SimpleNamespace(num_tokens_across_dp=(8,)*len(lane.routing_source.source_lanes), cuda_graph=True))


def _scheduled_lane(predictor, replica, role, positions, *, layer=3, rank=0):
    source_batches = {lane: DummyForwardBatch(0, 0, 1) for lane in range(replica.attn_dp)}
    if positions:
        prefill_tokens = 7168 if role is ClusterType.PREFILL else 6144
        requests = [Request(0, prefill_tokens, 1024, num_processed_tokens=context)
                    for context in positions]
        source_batches[0] = Batch(0, requests, [1] * len(positions), is_moe=True,
            num_context_tokens=list(positions),
            request_is_decoding=[role is ClusterType.DECODE] * len(positions))
    bind_forward_start(list(source_batches.values()), group_id=1, request_capacity=8,
                       capture_sizes=global_vars.get_cudagraph_capture_sizes())
    wave = prepare_ep_wave_inputs(source_batches=source_batches, batch=source_batches[0],
        step_id_getter=lambda batch: batch.forward_start_descriptor.group_id,
        aggregate_batch_builder=build_virtual_global_batch, cluster_type=role)
    scheduler = SimpleNamespace(_config=SimpleNamespace(replica_config=replica),
        _cluster_type=role, _predictor=predictor)
    workload = materialize_layer_workload(scheduler=scheduler, batch=wave.aggregate_batch,
        target_replica_id=0, global_layer_id=layer, source_batches=source_batches)
    assert workload.routing_token_count == replica.attn_dp * 8
    assert workload.live_routing_token_count == len(positions)
    assert workload.padding_row_count == replica.attn_dp * 8 - len(positions)
    assert sum(workload.global_per_expert_tokens.values()) == len(positions) * replica.router_topk
    source = workload.routing_source
    assert tuple(lane.physical_rows for lane in source.source_lanes) == (8,) * replica.attn_dp
    assert source.source_lanes[0].intervals == tuple(TokenInterval(context, 1) for context in positions)
    assert all(not lane.intervals and lane.live_rows == 0 for lane in source.source_lanes[1:])
    batch = wave.sample_batch
    batch.dp_forward_shape = dp_forward_shape(wave, replica.attn_dp)
    return workload.lane(rank), batch


def test_actual_shared_pd_constructors_and_both_results_use_unseen_curves(runtime):
    predictors, replica, manager, backend = runtime
    for role, predictor in predictors.items():
        assert isinstance(predictor, SklearnMoEExecutionTimePredictor)
        lane, batch = _scheduled_lane(predictor, replica, role, (6160, 6160, 6161, 6161))
        for method in (MeasurementType.KERNEL_ONLY, MeasurementType.CUDA_EVENT):
            if not predictor._should_enable_compute_measurement_family(method):
                continue
            predictor._activate_measurement_type(method)
            predictor._step_measurement_type = MeasurementType.KERNEL_ONLY
            for repeat in range(2):
                execution = predictor._predict_layer_with_kernel_gap(predictor._get_execution_time_internal,
                    batch, 0, lane_workload=lane, include_attention=False, include_stage_owned=False, layer_id=3)
                component = predictor.predict_moe_layer_time(batch, 3, role, lane_workload=lane)
                for result, operators in ((execution, execution.moe_operator_times), (component, component.operator_times)):
                    costs = result._step5_ffn_operator_costs
                    assert costs['moe_grouped_gemm']['moe_prediction_coverage'] == 'operator_curves'
                    assert not costs['moe_grouped_gemm']['exact_lookup']
                    assert costs['moe_grouped_gemm']['kernel_count'] == 7
                    assert not costs['post_attention_layernorm']['exact_lookup']
                    assert 'moe_shuffling' not in operators.op_times
                    assert operators.op_times['step5_ffn_merge'] == costs['step5_ffn_merge']['duration_ms']
                assert component.operator_times.op_times == execution.moe_operator_times.op_times
                assert execution.communication_operator_times.op_times['step5_moe_dispatch'] == .01
                assert execution.communication_operator_times.op_times['step5_moe_combine'] == .02
                costs = execution._step5_ffn_operator_costs
                phases = ('pre_dispatch', 'dispatch', 'routed_compute', 'combine', 'post_combine')
                observed = Counter(name for phase in phases
                    for kind, name, value in execution.moe_phase_operator_times(phase) if value > 0)
                assert observed == Counter({name: 1 for name in
                    (*costs, *execution.communication_operator_times.op_times)})
                assert dict((name, value) for kind, name, value in
                    execution.moe_phase_operator_times('routed_compute') if value > 0) == {
                        'moe_grouped_gemm': costs['moe_grouped_gemm']['duration_ms']}
                assert sum(execution._moe_phase_time(phase) for phase in phases) == pytest.approx(
                    sum(cost['duration_ms'] for cost in costs.values())
                    + sum(execution.communication_operator_times.op_times.values()) + execution.kernel_gap_time)
                if method is MeasurementType.KERNEL_ONLY:
                    compute_count = sum(c['kernel_count'] for c in costs.values())
                    comm_count = sum(get_comm_operator(name).kernel_count for name, value in
                        execution.communication_operator_times.op_times.items() if value > 0)
                    assert execution.kernel_gap_time == pytest.approx(.002 * (compute_count + comm_count))
                    assert execution.moe_phase_kernel_gap_time('routed_compute') == pytest.approx(.002 * (
                        7 + get_comm_operator('step5_moe_combine').kernel_count))
                    assert execution.moe_phase_kernel_gap_time('post_combine') == pytest.approx(.002 * (
                        costs['step5_ffn_merge']['kernel_count']
                        + get_comm_operator('moe_tensor_parallel_allreduce').kernel_count))
                    assert execution.moe_phase_kernel_gap_time('dispatch') == 0
                    assert execution.moe_phase_kernel_gap_time('combine') == 0
                else:
                    assert execution.kernel_gap_time == 0

        predictor._activate_measurement_type(MeasurementType.KERNEL_ONLY)
        for layer in (3, 88):
            with predictor._step5_measured_layer(layer):
                calls = []
                predict = predictor._predict_step5_ffn_operator
                def observe(name, query, **kwargs):
                    calls.append((name, dict(query)))
                    return predict(name, query, **kwargs)
                with pytest.MonkeyPatch.context() as patch:
                    patch.setattr(predictor, '_predict_step5_ffn_operator', observe)
                    for positions, rank in (((6160,)*4, 0), ((6160,)*4, replica.moe_expert_parallel_size-1), ((), 0)):
                        observed = _lane(_source(replica.attn_dp, positions), layer=layer, rank=rank)
                        calls.clear()
                        operators, _ = predictor._step5_curve_operator_times(_batch(observed), observed)
                        queries = dict(calls)
                        local = observed.routing_source.source_lanes[rank // 8]
                        assert queries['moe_gating_linear'] == {'num_tokens': 8, 'live_routing_token_count': local.live_rows}
                        assert queries['moe_gating_routing_topk'] == {
                            'num_tokens': 8, 'live_routing_token_count': local.live_rows}
                        if layer == 3:
                            assert queries['moe_input_quantize'] == queries['moe_gating_routing_topk']
                        assert operators.op_times['moe_gating_linear'] > 0
                        assert predictor._step5_ffn_costs['moe_gating_linear']['kernel_count'] == 3
                    unsupported = _lane(_source(replica.attn_dp, (6160,)*3), layer=layer)
                    calls.clear()
                    with pytest.raises(ValueError, match='exact physical/live'):
                        predictor._step5_curve_operator_times(_batch(unsupported), unsupported)
                    assert calls[:2] == [
                        ('moe_gating_linear', {'num_tokens': 8, 'live_routing_token_count': 3}),
                        ('moe_gating_routing_topk', {'num_tokens': 8, 'live_routing_token_count': 3})]
                    source = _source(replica.attn_dp, (6160,)*4)
                    lanes = list(source.source_lanes)
                    lanes[0] = replace(lanes[0], physical_rows=7)
                    lanes[1] = replace(lanes[1], physical_rows=9)
                    unsupported = _lane(replace(source, source_lanes=tuple(lanes)), layer=layer)
                    physical_batch = _batch(unsupported)
                    physical_batch.dp_forward_shape.num_tokens_across_dp = tuple(s.physical_rows for s in lanes)
                    calls.clear()
                    with pytest.raises(ValueError, match='exact physical/live'):
                        predictor._step5_curve_operator_times(physical_batch, unsupported)
                    assert calls == [('moe_gating_linear', {'num_tokens': 7, 'live_routing_token_count': 4})]
        for positions, rank in (((), 0), ((6160,)*4, replica.moe_expert_parallel_size-1)):
            empty, empty_batch = _scheduled_lane(predictor, replica, role, positions, rank=rank)
            result = predictor.predict_moe_layer_time(empty_batch, 3, role, lane_workload=empty)
            expected = 1 if positions else 2
            assert result._step5_ffn_operator_costs['moe_grouped_gemm']['kernel_count'] == expected
            assert result._step5_ffn_operator_costs['moe_grouped_gemm']['duration_ms'] == (.05 if positions else .09)
            with predictor._counting_kernels() as counts:
                predictor.predict_moe_layer_time(empty_batch, 3, role, lane_workload=empty)
            assert counts.operators['moe_grouped_gemm'] == expected
            assert result._step5_ffn_operator_costs['moe_grouped_gemm']['exact_lookup']
        for positions, rank, error in (((6160,)*3, 0, 'exact physical/live'),
                                       ((6162,)*4, 1, 'outside the measured ordered-count domain')):
            unsupported = _lane(_source(replica.attn_dp, positions), rank=rank)
            with pytest.raises(ValueError, match=error):
                predictor.predict_moe_layer_time(_batch(unsupported), 3, role, lane_workload=unsupported)
        broken = _batch(lane)
        broken.dp_forward_shape.num_tokens_across_dp = (7,)*replica.attn_dp
        with pytest.raises(ValueError, match='DP forward rows'):
            predictor.predict_moe_layer_time(broken, 3, role, lane_workload=lane)
        broken = _batch(lane)
        broken.dp_forward_shape.cuda_graph = False
        with pytest.raises(ValueError, match='DP graph mode'):
            predictor.predict_moe_layer_time(broken, 3, role, lane_workload=lane)
        group = predictor._step5_routed_layer_group(3)
        model, binding = predictor._step5_native_expert_models('kernel_only', group)[0]
        assert binding['selected_native_metadata']['prediction_cluster_type'] == str(role)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(backend, '_dp_curves', {key: value for key, value in backend._dp_curves.items() if not key[4]})
            with pytest.raises(ValueError, match='DP topology/layout/graph-mode'):
                predictor._validate_step5_curve_dispatch(model, binding)
        conflicting = deepcopy(binding)
        conflicting['native_context']['quant_dtype'] = None
        with pytest.raises(ValueError, match='input quantization'):
            predictor._validate_step5_curve_dispatch(model, conflicting)

        # Register a second measured identity at the same width. Selection must
        # fail before reusing even a previously cached prediction of this query.
        alternative = copy(model)
        alternative._frontier_model_hash = 'CPU_AMBIGUOUS_NATIVE_BINDING'
        alternative_identity = deepcopy(manager._measurement_identity(model))
        alternative_context = json.loads(alternative_identity['native_context'])
        alternative_context['backend'] = 'second_cpu_backend'
        alternative_identity['native_context'] = json.dumps(alternative_context)
        alternative._frontier_measurement_identity = manager._canonical_measurement_identity(alternative_identity)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(manager, '_active_measurement_type', MeasurementType.KERNEL_ONLY)
            patch.setattr(manager, '_active_training_cluster_type', role, raising=False)
            registry = manager._contract_model_registry('kernel_only')
            precision_registry = manager._contract_precision_registry('kernel_only')
            cluster_models = manager._cluster_models_store()
            cluster_precision = manager._cluster_precision_store()
            patch.setattr(manager, '_trained_models_kernel_only_by_contract', dict(registry))
            patch.setattr(manager, '_models_by_precision_kernel_only_by_contract',
                {precision: dict(models) for precision, models in precision_registry.items()})
            patch.setattr(manager, '_cluster_models_by_family',
                {key: dict(models) for key, models in cluster_models.items()}, raising=False)
            patch.setattr(manager, '_cluster_precision_models_by_family',
                {key: dict(models) for key, models in cluster_precision.items()}, raising=False)
            manager._store_model_precision('moe_grouped_gemm',
                alternative_identity['operator_precision'], alternative)
            candidates = predictor._step5_native_expert_models('kernel_only', group)
            assert len(candidates) == 2
            with pytest.raises(ValueError, match='one unique measured native binding'):
                predictor.predict_moe_layer_time(batch, 3, role, lane_workload=lane)
            with pytest.raises(ValueError, match='one unique measured native binding'):
                predictor._get_execution_time_internal(batch, 0, lane_workload=lane,
                    include_attention=False, include_stage_owned=False, layer_id=3)
