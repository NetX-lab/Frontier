"""Exercise both real loading paths with constant operator tables instead of fitting regressors."""
import ast
from functools import partial
from pathlib import Path

import pytest

from frontier.config import (
    ClusterConfig, MetricsConfig, ReplicaConfig, SimulationConfig, SyntheticRequestGeneratorConfig,
    VllmV1SchedulerConfig, global_vars,
)
from frontier.config.graph_policy import GraphPolicy
from frontier.config.replica_scheduler_config import (
    BaseReplicaSchedulerConfig, resolve_replica_scheduler_config,
    supports_phase_aware_thinking_profile, uses_vllm_v1_engine_scheduler,
)
from frontier.config.vllm_versions import resolve_model_runner
from frontier.entities import Batch, DummyForwardBatch, Replica, Request
from frontier.entities.batch import SpecDecodeBatchMetadata
from frontier.execution_time_predictor import shared_prediction_model_manager as shared
from frontier.execution_time_predictor import sklearn_execution_time_predictor as standalone
from frontier.execution_time_predictor.execution_time_predictor_registry import ExecutionTimePredictorRegistry
from frontier.execution_time_predictor.forward_measurement_families import forward_families
from frontier.execution_time_predictor.required_compute_inputs import MissingComputeInputsError, required_compute_inputs
from frontier.scheduler.replica_scheduler.replica_scheduler_registry import ReplicaSchedulerRegistry
from frontier.scheduler.replica_scheduler.vllm_v1_engine_replica_scheduler import VLLMv1EngineReplicaScheduler
from frontier.scheduler.utils.forward_start_agreement import ForwardDispatch, bind_forward_start
from frontier.types import ClusterType, MeasurementType, ReplicaSchedulerType
from tests.helpers.provenance_fixtures import stage_existing_test_files
from tests.unit.test_decode_output_placeholders import _complete_prefill
from tests.unit.test_forward_graph_policy import isolated_config
from tests.unit.test_required_compute_inputs import _KIND_TO_FAMILY, cluster
from tests.unit.test_spec_decode_predictor_verify_prefill_path import _DummyPredictor
from tests.unit.test_vllm_v1_final_prefill_token_reservation import _ClusterScheduler, _two_round_request

E, K = MeasurementType.CUDA_EVENT, MeasurementType.KERNEL_ONLY
P, D, M = ClusterType.PREFILL, ClusterType.DECODE, ClusterType.MONOLITHIC
PROJECTIONS = ('input_layernorm', 'attn_pre_proj', 'attn_post_proj', 'attn_rope')
ATTENTION = ('attn_decode', 'attn_prefill', 'attn_kv_cache_save')


def _load_tables(loader, tmp_path, monkeypatch, role, c, compute, attention, *, two=False):
    replica, cfg = c.replica_config, c.execution_time_predictor_config
    vllm_spec = getattr(c, '_vllm_spec', None)
    version_label = vllm_spec.label if vllm_spec is not None else global_vars.get_vllm_version()
    for mod in (shared, standalone):
        monkeypatch.setattr(mod, 'uses_two_stream_eager_pricing', lambda *a, **kw: two)
    for suffix in ('', '_kernel_only'):
        for field in ('linear_op','atten','moe'):
            setattr(cfg, f'{field}{suffix}_input_file', str(tmp_path / f'{field}{suffix}.csv'))
    staged_by_family = {}
    for entry in required_compute_inputs(role, replica, cfg, compute, attention, vllm_spec=vllm_spec):
        model = replica.model_config
        Path(entry.path).write_text('value,profiling_precision,model_arch,model_architecture_profile,quant_signature,measurement_type\n'
            f'{10 if entry.measurement_type == E else 1},FP16,{model.model_arch},'
            f'{model.get_model_architecture_profile().profile_id},none,{entry.measurement_type.name}\n')
        staged_by_family.setdefault(_KIND_TO_FAMILY[entry.kind], []).append(entry.path)
    for producer_family, paths in staged_by_family.items():
        stage_existing_test_files(
            paths,
            producer_family=producer_family,
            vllm_version_label=version_label,
            device_sku=replica.device,
        )
    def fit(path, names):
        price = float(Path(path).read_text().splitlines()[1].split(',')[0])
        return {op: price for op in names}
    def manager_attention(self, role, rep, cfg, limits, linear, attn, **kwargs):
        models = fit(attn, ATTENTION)
        if linear is not None:
            models.update(fit(linear, PROJECTIONS))
        self._legacy_model_registry(self._measurement_family_name(self._active_measurement_type)).update(models)
        return models
    Manager = shared.ExecutionTimePredictionModelManager
    monkeypatch.setattr(Manager, '_train_attn_models_for_cluster', manager_attention)
    def manager_cpu(self, *a, **kw):
        models = {'forward_launch': 10 if self._active_measurement_type == E else 1}
        self._legacy_model_registry(self._measurement_family_name(self._active_measurement_type)).update(models)
        return models
    monkeypatch.setattr(Manager, '_train_cpu_overhead_models_for_cluster', manager_cpu)
    for name in ('ffn', 'residual'):
        monkeypatch.setattr(Manager, f'_train_{name}_models_for_cluster', lambda *a, **kw: {})
    monkeypatch.setattr(_DummyPredictor, '_train_compute_models', lambda p: fit(p._compute_input_file, PROJECTIONS))
    monkeypatch.setattr(_DummyPredictor, '_train_attention_layer_models', lambda p: fit(p._attention_input_file, ATTENTION))
    monkeypatch.setattr(_DummyPredictor, '_train_cpu_overhead_models', lambda p: {'forward_launch': 10 if p._active_measurement_type == E else 1})
    monkeypatch.setattr(_DummyPredictor, '_predict_from_models', lambda p: {
        name: ({(1,): value} if name == 'forward_launch' else {
            '_on_demand_prediction': True, '_feature_names': (), 'value': value,
        })
        for name, value in p._models.items()})
    m = MetricsConfig(cache_dir=str(tmp_path/'cache'), output_dir=str(tmp_path/'metrics'))
    manager = Manager({role: c}, m, vllm_spec=vllm_spec) if loader == 'shared' else None
    # Use the simulator's cluster-to-predictor factory with constant-table training.
    def predictor(**kwargs):
        for field in ('cluster_config', 'actual_replica_ids'):
            kwargs.pop(field)
        return _DummyPredictor(**kwargs)
    monkeypatch.setitem(ExecutionTimePredictorRegistry._registry, cfg.get_type(), predictor)
    p = ExecutionTimePredictorRegistry.get_for_cluster(role, c, metrics_config=m, model_manager=manager)
    costs = p._operator_costs
    costs._time_for_features = lambda name, *a, **kw: costs._predictions[name]['value']
    costs._get_prediction_for_features = costs._time_for_features
    p._attention_decode_batching_overhead_fraction = p._attention_prefill_batching_overhead_fraction = 0.
    return p


@pytest.fixture(params=['shared', 'standalone'])
def measured_loader(request, tmp_path, monkeypatch):
    return partial(_load_tables, request.param, tmp_path, monkeypatch)


@pytest.fixture(params=['shared', 'standalone'])
def load(request, tmp_path, monkeypatch):
    def build(role, compute, attention, *, two=False, mode='piecewise', dp=1, draft=0,
              sizes=(12,), cap=4, budget=12, moe=False, dummy=False, version='v0.28.0', method='eagle', backend=None, role_limits=None):
        monkeypatch.setattr(global_vars, 'VLLM_VERSION', version)
        monkeypatch.setattr(global_vars, 'SYS_ARCH', 'co-location' if role == M else 'pd-disaggregation')
        monkeypatch.setattr(global_vars, 'DECODE_CUDA_GRAPH_MODE', mode)
        monkeypatch.setattr(global_vars, 'CUDAGRAPH_CAPTURE_SIZES', list(sizes))
        c = cluster(tmp_path, moe=moe)
        replica, cfg, limits = c.replica_config, c.execution_time_predictor_config, c.replica_scheduler_config
        if moe:
            replica.model_config.architectures = ("Qwen2MoeForCausalLM",)
        limits.batch_size_cap, limits.max_tokens_in_batch = cap, budget
        if role_limits:
            c.decode_replica_scheduler_config_batch_size_cap, c.decode_replica_scheduler_config_max_tokens_in_batch = role_limits
            cfg.prediction_max_tokens_per_request = 1
        if backend:
            from tests.unit.test_forward_graph_policy import target
            c.replica_config = replica = target(tmp_path, backend=backend, sizes=sizes, method=method)
            mode = replica.resolved_decode_cuda_graph_mode
        replica.attn_dp = dp
        replica.speculative_decoding_config.enabled = bool(draft)
        replica.speculative_decoding_config.method = method
        replica.speculative_decoding_config.num_speculative_tokens = draft
        replica.model_runner = resolve_model_runner(version, replica)
        replica.resolved_decode_cuda_graph_mode = mode
        cfg.enable_dummy_mode = dummy
        p = _load_tables(request.param, tmp_path, monkeypatch, role, c, compute, attention, two=two)
        return p, ForwardDispatch(replica.model_runner, mode, sizes, role_limits[0] if role_limits else cap, 1 + draft)
    return build


def rows(*shape):
    reqs = [Request(0, 16, 1024, num_processed_tokens=0 if s=='p' else 64) for s in shape]
    for r,s in zip(reqs,shape):
        r._is_prefill_complete = s != 'p'
    tokens = [{'p':2,'v':3,'n':1,'z':1}[s] for s in shape]
    b = Batch(0,reqs,tokens,is_moe=False)
    drafts = [2 if s=='v' else 0 for s in shape]
    verify = [0 if row in ('p', 'z') else 1 + draft for row, draft in zip(shape, drafts)]
    b.spec_decode_metadata = SpecDecodeBatchMetadata('eagle', drafts, verify, drafts,
        [0]*len(shape), [1+d for d in drafts], True)
    return b


@pytest.mark.parametrize('role,shape,two,ordinary,pre,dec,missing', [
    (M,'vn',False,K,10,10,((E,'attn_prefill'),(E,'attn_decode'),(E,'attn_kv_cache_save'))),
    (M,'vv',False,K,10,0,((E,'attn_prefill'),(E,'attn_kv_cache_save'))),
    (M,'nn',False,K,0,10,((E,'attn_decode'),(E,'attn_kv_cache_save'))),
    (M,'nz',False,K,0,10,((E,'attn_decode'),(E,'attn_kv_cache_save'))),
    (M,'zz',False,K,0,10,((E,'attn_decode'),(E,'attn_kv_cache_save'))),
    (D,'vv',False,K,10,0,((E,'attn_prefill'),(E,'attn_kv_cache_save'))),
    (D,'vn',False,K,10,10,((E,'attn_prefill'),(E,'attn_decode'),(E,'attn_kv_cache_save'))),
    (M,'pv',True,K,10,0,((E,'attn_prefill'),(E,'attn_kv_cache_save'))),
    (M,'pv',False,E,10,0,((E,'attn_prefill'),(E,'attn_kv_cache_save'))),
    (M,'pn',True,K,1,10,((K,'attn_prefill'),(E,'attn_decode'),(E,'attn_kv_cache_save'))),
])
def test_piecewise_row_inputs(load, role, shape, two, ordinary, pre, dec, missing):
    p, dispatch = load(role, (K,) if two or role == D else (E,K), (E,K), two=two, draft=2)
    b = rows(*shape)
    dispatch.snapshot(b)
    bind_forward_start([b],group_id=1)
    assert b.get_decode_cuda_graph_runtime_mode() == 'PIECEWISE'
    assert p._activate_measurement_type_for_batch(b) == ordinary
    tables = {E: p._operator_costs._tables[E], K: p._operator_costs._tables[K]}
    def price():
        t = p.predict_attention_layer_time(b,0,role)
        op = 1 if ordinary == K else 10
        assert (t.attention_prefill_execution_time, t.attention_decode_execution_time, t.attention_kv_cache_save_execution_time) == (pre,dec,10)
        assert (t.attention_layer_pre_proj_execution_time,t.attention_layer_post_proj_execution_time,t.attention_rope_execution_time,t.attn_norm_time) == (op,)*4
    price()
    for family,name in missing:
        saved = tables[family].pop(name)
        pattern = name.replace('attn_', '(attn_|attention )').replace('_','[ _]')
        if name == 'attn_decode':
            pattern = f'({pattern}|mixed prefill\\+decode)'
        with pytest.raises(ValueError, match=pattern):
            price()
        tables[family][name] = saved
        price()


@pytest.mark.parametrize('role,dp,moe,two,cap,budget,sizes,draft,method,compute,attn,expected', [
    (P,1,False,False,2,4,(4,),0,'eagle',(E,),(E,),E),
    (D,1,False,False,1,1,(1,),0,'eagle',(K,),(K,),K),
    (D,2,True,False,4,4,(1,),0,'eagle',(E,K),(E,K),E),
    (P,2,True,False,2,4,(4,),1,'ngram',(E,K),(E,K),K),
    (P,1,False,True,2,4,(4,),0,'eagle',(K,),(K,),K),
    (P,2,True,False,2,6,(2,),2,'eagle',(E,),(E,),E),
])
def test_admission_reads_reachable_tables_and_activates_operator(load, role,dp,moe,two,cap,budget,sizes,draft,method,compute,attn,expected):
    p, dispatch = load(role, compute,attn,dp=dp,moe=moe,two=two,cap=cap,budget=budget,sizes=sizes,draft=draft,method=method)
    assert dispatch.runner.name == ('V1' if method == 'ngram' else 'V2')
    assert {family for family, predictions in ((E, p._operator_costs._tables[E]), (K, p._operator_costs._tables[K]))
            if 'attn_pre_proj' in predictions} == set(compute)
    real = rows('p') if role == P else rows(*('nn' if dp==2 else 'n'))
    real.spec_decode_metadata = None
    batches = [real] if dp==1 else [real, DummyForwardBatch(0,0,0,query_len=1+draft)]
    for b in batches:
        dispatch.snapshot(b)
    bind_forward_start(batches,group_id=1)
    priced = batches[-1]
    assert p._activate_measurement_type_for_batch(priced) == expected
    assert p._get_attention_layer_pre_proj_execution_time(priced) == (10 if expected == E else 1)
    if two:
        p._config.skip_cpu_overhead_modeling = False
        assert p._step_measurement_type == E
        assert p._get_forward_launch_time(real, 0) == 10


def test_dummy_mode_needs_no_event_or_kernel_inputs(load):
    p, dispatch = load(M,(),(),draft=2,dummy=True)
    b = rows('v','n')
    dispatch.snapshot(b)
    bind_forward_start([b],group_id=1)
    assert p.predict_attention_layer_time(b,0,M).total_time() > 0


@pytest.mark.parametrize('backend,sizes,physical,method', [
    ('FLASH_ATTN',(6,),'FULL','eagle'), ('FLASHINFER',(6,),'PIECEWISE','eagle'),
    ('FLASH_ATTN',(2,),'NONE','eagle'), ('FLASHINFER',(2,),'NONE','eagle'),
    ('FLASHINFER',(2,),'NONE','ngram'),
])
def test_resolved_target_attention_and_both_loaders(load,backend,sizes,physical,method):
    # A DECODE lane can also issue a partial-width verification, so PIECEWISE
    # attention is reachable even when this uniform batch selects FULL.
    p, dispatch = load(D,(K,),(E,K),backend=backend,sizes=sizes,draft=2,method=method,
        budget=6,cap=2,mode='full_and_piecewise')
    real = rows('v')
    dispatch.snapshot(real)
    bind_forward_start([real],group_id=1)
    assert real.forward_start_descriptor.graph_mode == physical
    assert p._activate_measurement_type_for_batch(real) == K
    assert 'attn_prefill' in p._operator_costs._tables[E] and 'attn_pre_proj' not in p._operator_costs._tables[E]


def test_v1_full_decode_nixl_first_tail_needs_no_eager_dummy_table(monkeypatch):
    monkeypatch.setattr(global_vars, 'KV_CONNECTOR', 'nixl')
    # An unlisted MoE takes upstream V1. Every one-token first tail is uniform
    # under this runner, so all reachable cohorts at cap one stay FULL.
    replica = ReplicaConfig(model_name='qwen2_moe_example', device='h200', attn_dp=2)
    replica.model_config.architectures = ('Qwen3MoeForCausalLM',)
    monkeypatch.setattr(global_vars, 'VLLM_VERSION', 'v0.28.0')
    monkeypatch.setattr(global_vars, 'SYS_ARCH', 'pd-disaggregation')
    monkeypatch.setattr(global_vars, 'CUDAGRAPH_CAPTURE_SIZES', [1])
    replica.resolved_decode_cuda_graph_mode = 'full_decode_only'
    assert resolve_model_runner('v0.28.0',replica).name == 'V1'
    families = forward_families(D, replica, VllmV1SchedulerConfig(batch_size_cap=1,max_tokens_in_batch=1), E, False)
    assert families.compute == families.attention == families.cpu == (K,)


@pytest.mark.parametrize("base_cap,role_cap,family", [(1, 2, E), (2, 1, K)])
def test_decode_override_selects_only_tables_its_dummy_can_use(load, base_cap, role_cap, family):
    files = (E, K) if family == E else (K,)
    p, dispatch = load(D, files, files, dp=2, moe=True, sizes=(1,), cap=base_cap,
                       budget=3, role_limits=(role_cap, 4))
    assert p._replica_scheduler_config.batch_size_cap == role_cap
    assert p._max_tokens == 4
    assert p._forward_families.compute == p._forward_families.attention == files
    real, dummy = rows(*('n' * role_cap)), DummyForwardBatch(0, 0, 0)
    real.spec_decode_metadata = None
    for batch in (real, dummy):
        dispatch.snapshot(batch)
    bind_forward_start([real, dummy], group_id=1)
    assert dummy.forward_start_descriptor.graph_mode == ('NONE' if family == E else 'PIECEWISE')
    assert p._activate_measurement_type_for_batch(dummy) == family
    assert p._get_attention_layer_pre_proj_execution_time(dummy) == (10 if family == E else 1)


def _modern_role_config(tmp_path, role, scheduler, mode, *, prefill_scheduler=None, **simulation_options):
    dp = 1 if role == M else 2
    replica = ReplicaConfig(
        model_name='meta-llama/Llama-2-7b-hf' if role == M else 'qwen2_moe_example',
        device='h200', network_device='h200_dgx', attn_dp=dp, moe_expert_parallel_size=dp,
    )
    roles = {} if role == M else dict(prefill_cluster_num_replicas=1, decode_cluster_num_replicas=1,
                                      prefill_replica_scheduler_config_type=prefill_scheduler)
    cluster_config = ClusterConfig(replica_config=replica, replica_scheduler_config=scheduler, **roles)
    SimulationConfig(cluster_config=cluster_config, vllm_version='v0.28.0',
                     sys_arch='co-location' if role == M else 'pd-disaggregation', enable_parallel_clusters=False,
                     decode_cuda_graph_mode=mode, cudagraph_capture_sizes=[4],
                     metrics_config=MetricsConfig(output_dir=str(tmp_path), write_metrics=False), **simulation_options)
    config = cluster_config.get_cluster_configs_for_disaggregation()[role]
    config.execution_time_predictor_config.skip_cpu_overhead_modeling = True
    return config


def _scheduler_lanes(role, config, predictor):
    limits = resolve_replica_scheduler_config(config, role)
    generator = SyntheticRequestGeneratorConfig()
    replica = Replica(config.replica_config, generator, role)
    cluster_scheduler = _ClusterScheduler(replica.id, replica.num_pipeline_stages)
    cluster_scheduler.on_replica_batch_scheduled = lambda *args: None
    lanes = [ReplicaSchedulerRegistry.get(
        limits.get_type(), replica_config=config.replica_config, replica_scheduler_config=limits,
        request_generator_config=generator, replica=replica, predictor=predictor,
        cluster_scheduler=cluster_scheduler, cluster_type=role, replica_local_id=rank,
    ) for rank in range(config.replica_config.attn_dp)]
    cluster_scheduler.get_replica_scheduler = lambda replica_id, rank: lanes[rank]
    return lanes


def _assert_price(predictor, batch, role, family):
    assert predictor._activate_measurement_type_for_batch(batch) == family
    timing = predictor.predict_attention_layer_time(batch, 0, role)
    assert timing.attention_layer_pre_proj_execution_time == (10 if family == E else 1)


@pytest.mark.parametrize('base_cap,hidden_cap,waiting,mode,width,family', [
    (1, 4, False, 'NONE', 1, E), (1, 4, True, 'NONE', 1, E), (4, 1, True, 'FULL', 4, K),
])
def test_thinking_phase_uses_engine_capture_capacity(
        measured_loader, tmp_path, base_cap, hidden_cap, waiting, mode, width, family):
    limits = VllmV1SchedulerConfig(batch_size_cap=base_cap, max_tokens_in_batch=4,
                                   enable_phase_aware_thinking_profile=True,
                                   hidden_phase_batch_size_cap=hidden_cap, hidden_phase_max_tokens_in_batch=1)
    config = _modern_role_config(tmp_path, M, limits, 'full_decode_only')
    files = (E,) if family == E else (E, K)
    p = measured_loader(M, config, files, files)
    lane, = _scheduler_lanes(M, config, p)
    ordinary = Request(0, 2, 8)
    lane.add_request(ordinary)
    prefill, = lane.on_schedule(0)
    prefill.on_batch_end(0.01, M)
    lane.on_batch_end(prefill)
    if waiting:
        lane.add_request(_two_round_request(0.1, hidden_prompt=16, final_prompt=16))
    # on_schedule refreshes the phase and attaches the engine's local graph decision.
    batch, = lane.on_schedule(0.15)
    assert lane._active_iteration_round_class == ('hidden' if waiting else None)
    assert lane._max_num_running_reqs == (hidden_cap if waiting else base_cap)
    assert batch.requests == [ordinary] and batch.num_tokens == [1]
    bind_forward_start([batch], group_id=1)
    desc = batch.forward_start_descriptor
    assert (desc.graph_mode, desc.num_tokens) == (mode, width)
    _assert_price(p, batch, M, family)


def test_thinking_profile_applies_only_to_home_roles():
    assert {role for role in ClusterType if supports_phase_aware_thinking_profile(role)} == {M, P}


@pytest.mark.parametrize('phase', ['hidden', 'final'])
@pytest.mark.parametrize('role', [M, P])
def test_larger_thinking_phase_can_exceed_the_capture_grid(tmp_path, monkeypatch, role, phase):
    limits = VllmV1SchedulerConfig(batch_size_cap=4, max_tokens_in_batch=4, enable_phase_aware_thinking_profile=True,
                                   **{f'{phase}_phase_batch_size_cap': 8, f'{phase}_phase_max_tokens_in_batch': 8})
    config = _modern_role_config(tmp_path, role, limits, 'full_decode_only')
    # Prefill already requires event tables on these roles. Observe the uniform
    # peer widths too, so the assertion distinguishes expanded bounds from base.
    dispatch = GraphPolicy.dispatch
    uniform = {}

    def record(policy, tokens, sizes, query_len, capacity, runner, **kwargs):
        decision = dispatch(policy, tokens, sizes, query_len, capacity, runner, **kwargs)
        if query_len == 1:
            uniform[tokens] = (capacity, decision)
        return decision

    monkeypatch.setattr(GraphPolicy, 'dispatch', record)
    families = forward_families(role, config.replica_config, limits, E, False)
    assert uniform[4] == (4, ('FULL', 4))
    assert uniform[8] == (4, ('NONE', 8))
    assert families.compute == families.attention == families.cpu == (E, K)


def test_thinking_decode_uses_only_kernel_inputs_at_base_limits(measured_loader, tmp_path):
    limits = VllmV1SchedulerConfig(
        batch_size_cap=4, max_tokens_in_batch=4, num_blocks=100, enable_phase_aware_thinking_profile=True,
        hidden_phase_batch_size_cap=8, hidden_phase_max_tokens_in_batch=8,
        final_phase_batch_size_cap=8, final_phase_max_tokens_in_batch=8,
    )
    config = _modern_role_config(tmp_path, D, limits, 'full_decode_only', enable_thinking_mode=True, thinking_depth=2)
    assert global_vars.get_kv_connector() == 'none'
    predictor = measured_loader(D, config, (K,), (K,))
    families = forward_families(D, config.replica_config, limits, E, False)
    assert families.compute == families.attention == families.cpu == (K,)

    real_lane, peer = _scheduler_lanes(D, config, predictor)
    for _ in range(8):
        real_lane.add_request(_complete_prefill(_two_round_request(0, hidden_prompt=2, final_prompt=2)))
    real, = real_lane.on_schedule(0)
    assert real_lane._active_iteration_round_class is None
    assert real_lane._max_num_running_reqs == real_lane._max_num_scheduled_tokens == 4
    assert real.num_tokens == [1, 1, 1, 1]
    dummy, = peer.on_schedule(0)
    assert isinstance(dummy, DummyForwardBatch)
    bind_forward_start([real, dummy], group_id=1)
    for batch in (real, dummy):
        descriptor = batch.forward_start_descriptor
        assert (descriptor.graph_mode, descriptor.num_tokens) == ('FULL', 4)
        _assert_price(predictor, batch, D, K)


@pytest.mark.parametrize('scheduler', [ReplicaSchedulerType.SJ2Q_FASTSERVE_LITE, ReplicaSchedulerType.VLLM_V1])
def test_prefill_engine_loads_and_prices_its_dp_dummy(measured_loader, tmp_path, scheduler):
    limits = VllmV1SchedulerConfig(batch_size_cap=4, max_tokens_in_batch=8)
    config = _modern_role_config(tmp_path, P, limits, 'piecewise', prefill_scheduler=scheduler.name.lower())
    with pytest.raises(MissingComputeInputsError, match='atten_kernel_only.csv'):
        measured_loader(P, config, (E, K), (E,))
    p = measured_loader(P, config, (E, K), (E, K))
    # Probe two DP waves: the larger real prefill vetoes capture for both lanes;
    # the smaller fits and its synthetic peer must use the kernel tables.
    for tokens, mode, dummy_family in [(5, 'NONE', E), (2, 'PIECEWISE', K)]:
        real_lane, peer = _scheduler_lanes(P, config, p)
        assert type(real_lane) is ReplicaSchedulerRegistry.get_class(scheduler)
        real_lane.add_request(Request(0, tokens, 3, session_id=7))
        real = real_lane._get_next_batch()
        assert real.num_tokens == [tokens] and peer._runs_dp_dummy_passes
        dummy, = peer._issue_dummy_pass(0)
        assert isinstance(dummy, DummyForwardBatch)
        bind_forward_start([real, dummy], group_id=1)
        assert real.forward_start_descriptor.graph_mode == dummy.forward_start_descriptor.graph_mode == mode
        assert dummy.forward_start_descriptor.num_tokens == (4 if mode == 'PIECEWISE' else 1)
        _assert_price(p, real, P, E)
        _assert_price(p, dummy, P, dummy_family)


@pytest.mark.parametrize('scheduler', [None, *ReplicaSchedulerType])
def test_scheduler_capability_matches_registered_engine(monkeypatch, scheduler):
    monkeypatch.setattr(global_vars, 'VLLM_VERSION', 'v0.28.0')
    replica = ReplicaConfig(model_name='meta-llama/Llama-2-7b-hf', device='h200')
    if scheduler is None:
        assert not uses_vllm_v1_engine_scheduler(None)
        assert forward_families(M, replica, None, E, False) is None
        return
    config = BaseReplicaSchedulerConfig.create_from_type(scheduler)
    is_v1_engine = issubclass(ReplicaSchedulerRegistry.get_class(scheduler), VLLMv1EngineReplicaScheduler)
    assert uses_vllm_v1_engine_scheduler(scheduler) is is_v1_engine
    assert uses_vllm_v1_engine_scheduler(config) is is_v1_engine
    assert (forward_families(M, replica, config, E, False) is not None) is is_v1_engine


@pytest.mark.parametrize('version,arch,role,model', [
    ('v0.10.2', 'co-location', M, 'meta-llama/Llama-2-7b-hf'),
    ('v0.28.0', 'pd-af-disaggregation', P, 'qwen2_moe_example'),
    ('v0.28.0', 'pd-disaggregation', ClusterType.DECODE_FFN, 'qwen2_moe_example'),
    ('step-5-preview', 'co-location', M, 'stepfun-ai/Step-5-Preview'),
    ('v0.28.0', 'co-location', M, 'deepseek-ai/DeepSeek-V4-Flash'),
])
def test_generic_forward_families_leave_specialized_policies_alone(monkeypatch, version, arch, role, model):
    monkeypatch.setattr(global_vars, 'VLLM_VERSION', version)
    monkeypatch.setattr(global_vars, 'SYS_ARCH', arch)
    replica = ReplicaConfig(model_name=model, device='h200')
    assert forward_families(role, replica, VllmV1SchedulerConfig(), E, False) is None


def test_predictors_import_config_resolver_from_defining_module():
    from frontier.scheduler.utils.replica_config import resolve_replica_scheduler_config as compat_resolver

    assert compat_resolver is resolve_replica_scheduler_config
    package = Path(shared.__file__).parent
    for filename in ('execution_time_predictor_registry.py', 'shared_prediction_model_manager.py'):
        imports = [node.module for node in ast.walk(ast.parse((package / filename).read_text()))
                   if isinstance(node, ast.ImportFrom) and any(name.name == 'resolve_replica_scheduler_config'
                                                              for name in node.names)]
        assert imports == ['frontier.config.replica_scheduler_config']


@pytest.mark.parametrize('order', [
    ((D, False), (P, True)),
    ((P, True), (D, False)),
])
def test_split_attention_signatures_avoid_refits_and_projection_leakage(tmp_path, monkeypatch, order):
    """P1-2 / P3-2: core-only and full attention roles share core models under strict admission without leakage."""
    import pandas as pd

    from frontier.config.vllm_versions import get_vllm_simulator_spec
    from frontier.execution_time_predictor import prediction_family_trainers as pft
    from frontier.provenance.admission import AdmissionPolicy

    c = cluster(tmp_path)
    replica, cfg, limits = c.replica_config, c.execution_time_predictor_config, c.replica_scheduler_config
    linear_path = tmp_path / "linear_op.csv"
    attn_path = tmp_path / "attention.csv"
    linear_path.write_text("stub_v1\n")
    attn_path.write_text("stub_v1\n")
    stage_existing_test_files(
        [linear_path],
        producer_family="linear_op",
        vllm_version_label="v0.28.0",
        device_sku=replica.device,
        measurement_family="cuda_event",
    )
    stage_existing_test_files(
        [attn_path],
        producer_family="attention",
        vllm_version_label="v0.28.0",
        device_sku=replica.device,
        measurement_family="cuda_event",
    )

    manager = object.__new__(shared.ExecutionTimePredictionModelManager)
    manager._all_dummy_mode = False
    manager._active_measurement_type = E
    manager._vllm_spec = get_vllm_simulator_spec("v0.28.0")
    manager._admission_policy = AdmissionPolicy.strict(expected_vllm_version="v0.28.0")
    manager._admission_snapshot = None
    manager._has_explicit_admission_policy = True
    manager._uniformity_digest = None
    manager._cluster_configs = {P: c, D: c}
    manager._two_stream_eager_clusters = frozenset()
    manager._get_measurement_types_for_cluster = lambda *_a, **_kw: (E,)
    manager._cluster_models_by_family = {}
    manager._cluster_precision_models_by_family = {}
    manager._signature_model_bindings = {}
    manager._step5_kernel_gap_file_sha256 = {}
    manager._trained_models_eager = {}
    manager._trained_models_device_event = {}
    manager._trained_models_kernel_only = {}
    manager._models_by_precision_eager = {}
    manager._models_by_precision_device_event = {}
    manager._models_by_precision_kernel_only = {}
    manager._model_profiling_precision_eager = {}
    manager._model_profiling_precision_device_event = {}
    manager._model_profiling_precision_kernel_only = {}
    manager._trained_models_eager_by_contract = {}
    manager._trained_models_device_event_by_contract = {}
    manager._trained_models_kernel_only_by_contract = {}
    manager._models_by_precision_eager_by_contract = {}
    manager._models_by_precision_device_event_by_contract = {}
    manager._models_by_precision_kernel_only_by_contract = {}

    core_df = pd.DataFrame({
        "kv_cache_size": [64], "prefill_chunk_size": [16], "batch_size": [1],
        "is_prefill": [True], "is_true_mixed_batch": [False], "total_tokens": [16],
        "time_stats.attn_kv_cache_save.median": [1.0],
        "time_stats.attn_prefill.median": [2.0],
        "time_stats.attn_decode.median": [0.5],
    })
    linear_df = pd.DataFrame({"num_tokens": [16], "time_stats.input_layernorm.median": [0.1]})
    train_calls = []

    def fake_train_single_model(*, model_name, **kwargs):
        train_calls.append((kwargs["training_context"]["raw_cluster_type"], model_name))
        model = object()
        manager._store_model_precision(model_name, "FP16", model)
        return model

    monkeypatch.setattr(manager, "_load_linear_op_df", lambda *a, **kw: linear_df)
    monkeypatch.setattr(manager, "_load_attention_df", lambda *a, **kw: core_df)
    monkeypatch.setattr(manager, "_train_single_model", fake_train_single_model)
    monkeypatch.setattr(pft, "dense_attention_rows", lambda df: df)
    monkeypatch.setattr(
        pft,
        "dense_attention_kernel_fits",
        lambda df, mt: [
            {"model_name": "attn_prefill", "df": df, "feature_cols": ["kv_cache_size"], "target_col": "time_stats.attn_prefill.median"},
            {"model_name": "attn_decode", "df": df, "feature_cols": ["kv_cache_size"], "target_col": "time_stats.attn_decode.median"},
        ],
    )
    monkeypatch.setattr(global_vars, "KV_CONNECTOR", "none")

    trained_signatures = set()
    for role, include_projections in order:
        with manager._cluster_training_scope(role):
            manager._train_attn_models_for_cluster(
                role,
                replica,
                cfg,
                limits,
                str(linear_path) if include_projections else None,
                str(attn_path),
                trained_signatures,
            )

    # Core attention models trained exactly once across both roles; projections trained only once for PREFILL.
    core_trained = [name for _, name in train_calls if name in ATTENTION]
    proj_trained = [(role, name) for role, name in train_calls if name in PROJECTIONS]
    assert sorted(core_trained) == sorted(ATTENTION)
    assert proj_trained == [(P, op) for op in PROJECTIONS]

    # DECODE (core-only) receives core bindings only — zero projection leakage; PREFILL receives both.
    decode_models = set(manager.get_models_for_cluster(D)["eager"])
    prefill_models = set(manager.get_models_for_cluster(P)["eager"])
    assert decode_models == set(ATTENTION)
    assert prefill_models == set(ATTENTION) | set(PROJECTIONS)

    # Changing only linear_op.csv provenance retrains projections while reusing core attention.
    train_calls.clear()
    linear_path.write_text("stub_v2_linear\n")
    stage_existing_test_files(
        [linear_path],
        producer_family="linear_op",
        vllm_version_label="v0.28.0",
        device_sku=replica.device,
        measurement_family="cuda_event",
    )
    with manager._cluster_training_scope(P):
        manager._train_attn_models_for_cluster(
            P, replica, cfg, limits, str(linear_path), str(attn_path), trained_signatures,
        )
    assert [name for _, name in train_calls] == list(PROJECTIONS)

    # Changing only attention.csv provenance retrains core attention while reusing projections.
    train_calls.clear()
    attn_path.write_text("stub_v2_attention\n")
    stage_existing_test_files(
        [attn_path],
        producer_family="attention",
        vllm_version_label="v0.28.0",
        device_sku=replica.device,
        measurement_family="cuda_event",
    )
    with manager._cluster_training_scope(P):
        manager._train_attn_models_for_cluster(
            P, replica, cfg, limits, str(linear_path), str(attn_path), trained_signatures,
        )
    assert sorted(name for _, name in train_calls) == sorted(ATTENTION)


def test_standalone_piecewise_spec_decode_trains_kv_cache_save_without_compute_family(
    tmp_path, monkeypatch
):
    """P1-1: standalone PIECEWISE speculative decoding trains attn_kv_cache_save inside attention-only family."""
    from frontier.config.vllm_versions import get_vllm_simulator_spec

    monkeypatch.setattr(global_vars, "VLLM_VERSION", "v0.28.0")
    monkeypatch.setattr(global_vars, "SYS_ARCH", "pd-disaggregation")
    monkeypatch.setattr(global_vars, "DECODE_CUDA_GRAPH_MODE", "piecewise")
    monkeypatch.setattr(global_vars, "CUDAGRAPH_CAPTURE_SIZES", [12])

    c = cluster(tmp_path, moe=False)
    replica, cfg, limits = c.replica_config, c.execution_time_predictor_config, c.replica_scheduler_config
    limits.batch_size_cap, limits.max_tokens_in_batch = 4, 12
    replica.speculative_decoding_config.enabled = True
    replica.speculative_decoding_config.method = "eagle"
    replica.speculative_decoding_config.num_speculative_tokens = 2
    replica.model_runner = resolve_model_runner("v0.28.0", replica)
    replica.resolved_decode_cuda_graph_mode = "piecewise"
    c._vllm_spec = get_vllm_simulator_spec("v0.28.0")

    for suffix in ("", "_kernel_only"):
        for field in ("linear_op", "atten", "moe"):
            setattr(cfg, f"{field}{suffix}_input_file", str(tmp_path / f"{field}{suffix}.csv"))

    # Write real-schema CSVs for DECODE PIECEWISE spec-decode: compute=(KERNEL_ONLY,), attention=(CUDA_EVENT, KERNEL_ONLY).
    model = replica.model_config
    profile_id = model.get_model_architecture_profile().profile_id
    staged = {}
    for entry in required_compute_inputs(D, replica, cfg, (K,), (E, K), vllm_spec=c._vllm_spec):
        val = 10.0 if entry.measurement_type == E else 1.0
        if entry.kind == "attention":
            header = (
                "n_embd,n_q_head,n_kv_head,block_size,num_tensor_parallel_workers,"
                "kv_cache_size,prefill_chunk_size,batch_size,is_prefill,is_true_mixed_batch,"
                "total_tokens,time_stats.attn_kv_cache_save.median,time_stats.attn_prefill.median,"
                "time_stats.attn_decode.median,profiling_precision,model_arch,"
                "model_architecture_profile,quant_signature,measurement_type\n"
            )
            row = (
                f"{model.embedding_dim},{model.num_q_heads},{model.num_kv_heads},{limits.block_size},"
                f"{replica.attn_tensor_parallel_size},64,2,2,True,True,4,{val},{val},{val},FP16,"
                f"{model.model_arch},{profile_id},none,{entry.measurement_type.name}\n"
            )
        else:
            header = (
                "n_head,n_kv_head,n_embd,n_expanded_embd,use_gated_mlp,vocab_size,num_tensor_parallel_workers,"
                "num_tokens,time_stats.input_layernorm.median,"
                "time_stats.attn_pre_proj.median,time_stats.attn_post_proj.median,"
                "time_stats.attn_rope.median,time_stats.post_attention_layernorm.median,"
                "time_stats.mlp_up_proj.median,time_stats.mlp_down_proj.median,"
                "time_stats.mlp_act.median,time_stats.add.median,"
                "time_stats.emb.median,time_stats.lm_head_linear.median,"
                "profiling_precision,model_arch,model_architecture_profile,quant_signature,measurement_type\n"
            )
            row = (
                f"{model.num_q_heads},{model.num_kv_heads},{model.embedding_dim},{model.mlp_hidden_dim},"
                f"{model.use_gated_mlp},{model.vocab_size},{replica.attn_tensor_parallel_size},4,"
                f"{val},{val},{val},{val},{val},{val},{val},{val},{val},{val},{val},"
                f"FP16,{model.model_arch},{profile_id},none,{entry.measurement_type.name}\n"
            )
        Path(entry.path).write_text(header + row)
        staged.setdefault(_KIND_TO_FAMILY[entry.kind], []).append(entry.path)
    for producer_family, paths in staged.items():
        stage_existing_test_files(
            paths, producer_family=producer_family, vllm_version_label="v0.28.0", device_sku=replica.device,
        )

    # Stub only estimator fitting and prediction cache generation; exercise real _train_attention_layer_models!
    trained_by_family = {E: [], K: []}

    def fake_train_model(self, model_name, df, feature_cols, target_col, **kwargs):
        trained_by_family[self._active_measurement_type].append(model_name)
        return float(df[target_col].iloc[0])

    monkeypatch.setattr(_DummyPredictor, "_train_model", fake_train_model)
    monkeypatch.setattr(_DummyPredictor, "_train_cpu_overhead_models", lambda p: {})
    monkeypatch.setattr(_DummyPredictor, "_predict_from_models", lambda p: {
        name: {"_on_demand_prediction": True, "_feature_names": (), "value": value}
        for name, value in p._models.items()
    })
    monkeypatch.setattr(standalone, "dense_attention_kernel_fits", lambda df, mt: [
        {"model_name": "attn_prefill", "df": df, "feature_cols": ["kv_cache_size"], "target_col": "time_stats.attn_prefill.median"},
        {"model_name": "attn_decode", "df": df, "feature_cols": ["kv_cache_size"], "target_col": "time_stats.attn_decode.median"},
    ])
    monkeypatch.setattr(standalone, "uses_two_stream_eager_pricing", lambda *a, **kw: False)

    m = MetricsConfig(cache_dir=str(tmp_path / "cache"), output_dir=str(tmp_path / "metrics"))

    def predictor(**kwargs):
        for field in ("cluster_config", "actual_replica_ids"):
            kwargs.pop(field)
        return _DummyPredictor(**kwargs)

    monkeypatch.setitem(ExecutionTimePredictorRegistry._registry, cfg.get_type(), predictor)
    p = ExecutionTimePredictorRegistry.get_for_cluster(D, c, metrics_config=m, model_manager=None)
    costs = p._operator_costs
    costs._time_for_features = lambda name, *a, **kw: costs._predictions[name]["value"]
    costs._get_prediction_for_features = costs._time_for_features
    p._attention_decode_batching_overhead_fraction = p._attention_prefill_batching_overhead_fraction = 0.0

    # CUDA_EVENT skipped _train_compute_models, yet _train_attention_layer_models still trained attn_kv_cache_save.
    assert "attn_kv_cache_save" in trained_by_family[E]
    assert "attn_pre_proj" not in trained_by_family[E]
    assert "attn_kv_cache_save" in p._operator_costs._tables[E]
    b = rows("v", "n")
    ForwardDispatch(replica.model_runner, "piecewise", (12,), 4, 3).snapshot(b)
    bind_forward_start([b], group_id=1)
    t = p.predict_attention_layer_time(b, 0, D)
    assert t.attention_kv_cache_save_execution_time == pytest.approx(10.0)


def test_shared_two_stream_registers_compute_and_attention_profiling_metadata(tmp_path, monkeypatch):
    """P2-2: shared two-stream predictor registers metadata for KERNEL_ONLY compute/attention despite CUDA_EVENT active."""
    monkeypatch.setattr(global_vars, "VLLM_VERSION", "v0.28.0")
    monkeypatch.setattr(global_vars, "SYS_ARCH", "co-location")
    monkeypatch.setattr(global_vars, "DECODE_CUDA_GRAPH_MODE", "piecewise")
    monkeypatch.setattr(global_vars, "CUDAGRAPH_CAPTURE_SIZES", [12])

    c = cluster(tmp_path, moe=False)
    replica, cfg, limits = c.replica_config, c.execution_time_predictor_config, c.replica_scheduler_config
    limits.batch_size_cap, limits.max_tokens_in_batch = 4, 12
    replica.model_runner = resolve_model_runner("v0.28.0", replica)
    replica.resolved_decode_cuda_graph_mode = "piecewise"

    recorded_meta_reads = []
    orig_reg = standalone.SklearnExecutionTimePredictor._register_profiling_metadata_from_file

    def spy_reg(self, file_path, operation_names):
        recorded_meta_reads.append((self._active_measurement_type, Path(file_path).name))
        return orig_reg(self, file_path, operation_names)

    monkeypatch.setattr(
        standalone.SklearnExecutionTimePredictor,
        "_register_profiling_metadata_from_file",
        spy_reg,
    )
    p = _load_tables("shared", tmp_path, monkeypatch, M, c, (K,), (K,), two=True)
    assert (K, "linear_op_kernel_only.csv") in recorded_meta_reads
    assert (K, "atten_kernel_only.csv") in recorded_meta_reads
    assert all(mt == K for mt, _ in recorded_meta_reads)
    assert p._active_measurement_type == E


def test_shared_mixed_family_does_not_overwrite_event_precision_with_kernel_only(
    tmp_path, monkeypatch
):
    """P2-2 R2: registering profiling metadata selects one family per group so KERNEL_ONLY never overwrites CUDA_EVENT precision."""
    from frontier.config.vllm_versions import get_vllm_simulator_spec

    monkeypatch.setattr(global_vars, "VLLM_VERSION", "v0.28.0")
    monkeypatch.setattr(global_vars, "SYS_ARCH", "co-location")
    monkeypatch.setattr(global_vars, "DECODE_CUDA_GRAPH_MODE", "full_and_piecewise")
    monkeypatch.setattr(global_vars, "CUDAGRAPH_CAPTURE_SIZES", [4])

    c = cluster(tmp_path, moe=False)
    replica, cfg, limits = c.replica_config, c.execution_time_predictor_config, c.replica_scheduler_config
    limits.batch_size_cap, limits.max_tokens_in_batch = 4, 16
    replica.model_runner = resolve_model_runner("v0.28.0", replica)
    replica.resolved_decode_cuda_graph_mode = "full_and_piecewise"
    c._vllm_spec = get_vllm_simulator_spec("v0.28.0")

    for suffix in ("", "_kernel_only"):
        for field in ("linear_op", "atten", "moe"):
            setattr(cfg, f"{field}{suffix}_input_file", str(tmp_path / f"{field}{suffix}.csv"))

    # Event CSVs report FP16; kernel-only CSVs report FP8 (2x approximation speedup if mistakenly overwritten).
    model = replica.model_config
    profile_id = model.get_model_architecture_profile().profile_id
    staged = {}
    for entry in required_compute_inputs(M, replica, cfg, (E, K), (E, K), vllm_spec=c._vllm_spec):
        precision = "FP16" if entry.measurement_type == E else "FP8"
        val = 10.0 if entry.measurement_type == E else 1.0
        Path(entry.path).write_text(
            "value,profiling_precision,model_arch,model_architecture_profile,quant_signature,measurement_type\n"
            f"{val},{precision},{model.model_arch},{profile_id},none,{entry.measurement_type.name}\n"
        )
        staged.setdefault(_KIND_TO_FAMILY[entry.kind], []).append(entry.path)
    for producer_family, paths in staged.items():
        stage_existing_test_files(
            paths, producer_family=producer_family, vllm_version_label="v0.28.0", device_sku=replica.device,
        )

    for mod in (shared, standalone):
        monkeypatch.setattr(mod, "uses_two_stream_eager_pricing", lambda *a, **kw: False)

    def fit(path, names):
        price = float(Path(path).read_text().splitlines()[1].split(",")[0])
        return {op: price for op in names}

    def manager_attention(self, role, rep, cfg_arg, lim, linear, attn, **kwargs):
        models = fit(attn, ATTENTION)
        if linear is not None:
            models.update(fit(linear, PROJECTIONS))
        self._legacy_model_registry(self._measurement_family_name(self._active_measurement_type)).update(models)
        return models

    Manager = shared.ExecutionTimePredictionModelManager
    monkeypatch.setattr(Manager, "_train_attn_models_for_cluster", manager_attention)
    monkeypatch.setattr(Manager, "_train_cpu_overhead_models_for_cluster", lambda *a, **kw: {})
    for name in ("ffn", "residual"):
        monkeypatch.setattr(Manager, f"_train_{name}_models_for_cluster", lambda *a, **kw: {})
    monkeypatch.setattr(_DummyPredictor, "_predict_from_models", lambda p: {
        name: {"_on_demand_prediction": True, "_feature_names": (), "value": value}
        for name, value in p._models.items()
    })

    m = MetricsConfig(cache_dir=str(tmp_path / "cache"), output_dir=str(tmp_path / "metrics"))
    manager = Manager({M: c}, m, vllm_spec=c._vllm_spec)

    def predictor(**kwargs):
        for field in ("cluster_config", "actual_replica_ids"):
            kwargs.pop(field)
        return _DummyPredictor(**kwargs)

    monkeypatch.setitem(ExecutionTimePredictorRegistry._registry, cfg.get_type(), predictor)
    p = ExecutionTimePredictorRegistry.get_for_cluster(M, c, metrics_config=m, model_manager=manager)
    costs = p._operator_costs
    costs._time_for_features = lambda name, *a, **kw: costs._predictions[name]["value"]
    costs._get_prediction_for_features = costs._time_for_features
    p._attention_decode_batching_overhead_fraction = p._attention_prefill_batching_overhead_fraction = 0.0

    # The event (CUDA_EVENT, FP16) tables are the default family, so their precision metadata must win:
    # the kernel-only FP8 metadata must not install an approximation factor that rescales event-path prices.
    from frontier.config.quantization_manager import get_quantization_manager

    quant_manager = get_quantization_manager()
    for op_name in ("attn_kv_cache_save", "attn_pre_proj", "attn_post_proj", "attn_rope"):
        assert quant_manager.get_compute_speedup_factor(op_name, M) == pytest.approx(1.0)
        assert quant_manager.adjust_compute_time(op_name, 10.0, M) == pytest.approx(10.0)
    assert p._active_measurement_type == E
