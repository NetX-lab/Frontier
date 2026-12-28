"""Target-attention capability, runner dispatch and admission, not native drafter admission."""

import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Optional, get_type_hints
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from frontier.config import global_vars
from frontier.config.config import (ClusterConfig, MetricsConfig, OrcaSchedulerConfig, ReplicaConfig, SimulationConfig,
                                    SpeculativeDecodingConfig, VllmV1SchedulerConfig)
from frontier.config import graph_policy as policies
from frontier.config.flat_dataclass import create_flat_dataclass
from frontier.config.model_config import BaseModelConfig, _expert_count
from frontier.config.vllm_versions import ModelRunner, UPSTREAM_V2, STEP_V2, resolve_model_runner
from frontier.entities import Batch, DummyForwardBatch, Request
from frontier.scheduler.replica_scheduler.faster_transformer_replica_scheduler import FasterTransformerReplicaScheduler
from frontier.scheduler.replica_scheduler.sarathi_replica_scheduler import SarathiReplicaScheduler
from frontier.scheduler.replica_scheduler.vllm_v1_engine_replica_scheduler import VLLMv1EngineReplicaScheduler
from frontier.scheduler.utils.forward_start_agreement import ForwardDispatch, bind_forward_start
from frontier.types import ClusterType, MeasurementType


@pytest.fixture(autouse=True)
def isolated_config(monkeypatch):
    # SimulationConfig initializes process-wide settings. Restore the caller's
    # settings even when a negative case fails midway through construction.
    for name, value in vars(global_vars).items():
        if name.isupper():
            monkeypatch.setattr(global_vars, name, value)
    global_vars.reset_global_vars()


def target(tmp_path, *, backend='FLASH_ATTN', device='h200', version='v0.28.0',
           model='meta-llama/Llama-2-7b-hf', kv='auto', block=16, dtype='float16', head=None,
           mode='full_and_piecewise', method='eagle', sizes=(6,), draft=2, cap=128):
    replica = ReplicaConfig(model_name=model, device=device, attention_backend=backend,
        kv_cache_dtype=kv, speculative_decoding_config=SpeculativeDecodingConfig(
            enabled=True, method=method, num_speculative_tokens=draft))
    replica.model_config.torch_dtype = dtype
    if head is not None:
        replica.model_config.head_dim = head
    SimulationConfig(cluster_config=ClusterConfig(replica_config=replica,
        replica_scheduler_config=VllmV1SchedulerConfig(block_size=block, batch_size_cap=cap)),
        metrics_config=MetricsConfig(output_dir=str(tmp_path), write_metrics=False),
        vllm_version=version, decode_cuda_graph_mode=mode, cudagraph_capture_sizes=list(sizes),
        allow_spec_decode_cuda_graph_diagnostic=True)
    return replica


@pytest.mark.parametrize('device', ['h200', 'h800'])
@pytest.mark.parametrize('backend,resolved,physical', [('FLASH_ATTN','full_and_piecewise','FULL'),
                                                       ('FLASHINFER','piecewise','PIECEWISE')])
@pytest.mark.parametrize('dtype,kv', [('float16',None),('float16','auto'),('bfloat16','bfloat16')])
def test_target_attention_eligible(tmp_path, device, backend, resolved, physical, dtype, kv):
    r = target(tmp_path, device=device, backend=backend, block=128, dtype=dtype, kv=kv)
    assert r.resolved_decode_cuda_graph_mode == resolved
    batch = DummyForwardBatch(0, 0, 0, query_len=3)
    ForwardDispatch(r.model_runner, resolved, (6,), 4, 3).snapshot(batch)
    bind_forward_start([batch], group_id=0)
    assert (batch.forward_start_descriptor.graph_mode, batch.forward_start_descriptor.num_tokens) == (physical,6)
    assert not batch.requests and batch.request_owned_token_count == 0


@pytest.mark.parametrize('settings,conditions', [
    ({'backend':'FLASHINFER','model':'microsoft/phi-2'}, ['FLASHINFER','model=', 'head_dim=80']),
    ({'kv':'fp8_e5m2'}, ['FLASH_ATTN', "kv_cache_dtype='fp8_e5m2'"]),
    ({'kv':'bfloat16'}, ['FLASH_ATTN', 'kv_cache_dtype=']),
    ({'backend':'FLASHINFER','kv':'bfloat16'}, ['FLASHINFER', 'kv_cache_dtype=']),
    ({'block':24}, ['FLASH_ATTN', 'block_size=24']),
    ({'block':0}, ['FLASH_ATTN', 'block_size=0']),
    ({'head':264}, ['FLASH_ATTN', 'head_dim=264']),
    ({'head':65}, ['FLASH_ATTN', 'head_dim=65']),
    ({'dtype':'float32'}, ['FLASH_ATTN', 'torch_dtype=']),
    ({'version':'step-5-preview'}, ['step-5-preview','FLASH_ATTN','h200']),
    ({'backend':None}, ['v0.28.0','None','h200']),
    ({'device':'mi355x','mode':'piecewise'}, ['CUDA_EVENT','mi355x']),
])
def test_target_attention_rejects_each_failed_condition(tmp_path,settings,conditions):
    with pytest.raises(ValueError) as exc:
        target(tmp_path, **settings)
    assert all(c in str(exc.value) for c in conditions), str(exc.value)


@pytest.mark.parametrize('method', ['ngram','eagle'])
@pytest.mark.parametrize('backend', ['FLASH_ATTN','FLASHINFER'])
def test_multi_token_target_with_no_full_bucket(tmp_path, method, backend):
    if method == 'ngram' and backend == 'FLASH_ATTN':
        with pytest.raises(ValueError,match='uniform query length 3'):
            target(tmp_path, method=method, backend=backend, sizes=(2,))
    else:
        r = target(tmp_path, method=method, backend=backend, sizes=(2,))
        assert r.model_runner.name == ('V1' if method == 'ngram' else 'V2')
        assert policies.graph_policy(r.resolved_decode_cuda_graph_mode).dispatch(3,[2],3,2,r.model_runner,decode_width=3) == ('NONE',3)


@pytest.mark.parametrize('runner,sizes,mode,width,rows', [
    (UPSTREAM_V2,(6,),'FULL',6,2),(UPSTREAM_V2,(7,),'PIECEWISE',7,None),
    (UPSTREAM_V2,(4,6),'PIECEWISE',4,None),(STEP_V2,(4,6),'FULL',6,2),
    (UPSTREAM_V2,(2,),'NONE',3,1),(ModelRunner('V1','query_length'),(7,),'FULL',3,1),
])
def test_speculative_real_and_dummy_bind_physical_width_only(runner,sizes,mode,width,rows):
    req = Request(0, 5, 9, num_processed_tokens=6)
    req._is_prefill_complete = True
    batch = Batch(0,[req],[3],is_moe=True)
    dummy = DummyForwardBatch(0,0,0,query_len=3)
    dispatch = ForwardDispatch(runner,'full_and_piecewise',sizes,2,3)
    for b in [batch,dummy]:
        dispatch.snapshot(b)
    bind_forward_start([batch,dummy],group_id=4)
    for b in [batch,dummy]:
        d = b.forward_start_descriptor
        assert (d.graph_mode,d.num_tokens,d.num_reqs) == (mode,width,rows)
    assert batch.requests == [req] and dummy.requests == [] and dummy.request_owned_token_count == 0


@pytest.mark.parametrize('key', ['num_experts','moe_num_experts','n_routed_experts','num_local_experts'])
@pytest.mark.parametrize('count', [0,1,8,2.5,True])
def test_normalized_expert_admission(key,count):
    if type(count) != int:
        with pytest.raises(ValueError,match=key):
            _expert_count({key:count}, 'hf')
    else:
        assert _expert_count({key:count}, 'hf') == count
        if count == 1:
            with pytest.raises(ValueError,match='num_experts=1'):
                replace(BaseModelConfig.create_from_name('meta-llama/Llama-2-7b-hf'),num_experts=count)


@pytest.mark.parametrize('fields,name', [({'num_experts':2,'num_local_experts':4},'Conflicting'),
    ({'block_configs':[{'block_type':'moe','n_routed_experts':4}]},'block_configs'),
    ({'num_experts':0,'block_configs':[{'block_type':'moe','n_routed_experts':4}]},'block_configs')])
def test_ambiguous_expert_counts_fail(fields,name):
    with pytest.raises(ValueError,match=name):
        _expert_count(fields,'hf')


@pytest.mark.parametrize("fields", [{}, {"block_configs": None}, {"block_configs": []},
    {"block_configs": [{"block_type": "moe", "n_routed_experts": 4}]},
    {"num_experts": 0, "block_configs": [{"block_type": "moe", "n_routed_experts": 4}]}])
def test_hf_loader_distinguishes_no_blocks_from_block_only_experts(tmp_path, monkeypatch, fields):
    model = json.loads(Path("data/config/models/Llama-3.2-1B-Instruct.json").read_text())
    directory = tmp_path / "data/config/models"
    directory.mkdir(parents=True)
    (directory / "fixture.json").write_text(json.dumps({**model, **fields}))
    monkeypatch.chdir(tmp_path)
    if fields.get("block_configs"):
        with pytest.raises(ValueError, match="Expert count only in block_configs.*fixture"):
            BaseModelConfig.create_from_name("fixture")
    else:
        replica_model = BaseModelConfig.create_from_name("fixture")
        assert not replica_model.is_moe and replica_model.num_experts == 0


def test_replica_runner_accessors_advertise_the_resolved_policy_type():
    prop = ReplicaConfig.model_runner
    assert get_type_hints(prop.fget)["return"] == Optional[ModelRunner]
    assert get_type_hints(prop.fset)["value"] == Optional[ModelRunner]


@pytest.mark.parametrize('version,arch,moe,gdn,device,method,pp,expected', [
    ('v0.10.2','Qwen2MoeForCausalLM',True,0,'cuda',None,1,'V1'),
    ('v0.28.0','LlamaForCausalLM',False,0,'cuda',None,1,'V2'),
    ('v0.28.0','Hybrid',False,1,'cuda',None,1,'V1'),
    ('v0.28.0','Qwen3MoeForCausalLM',True,0,'cuda',None,1,'V1'),
    ('v0.28.0','DeepseekV4ForCausalLM',True,0,'rocm',None,1,'V1'),
    ('v0.28.0','DeepseekV4ForCausalLM',True,0,'cuda',None,1,'V2'),
    ('v0.28.0','Qwen2MoeForCausalLM',True,0,'cuda','eagle3',2,'V1'),
    ('v0.28.0','Qwen2MoeForCausalLM',True,0,'cuda','qwen3_moe_mtp',2,'V2'),
    ('step-5-preview','Qwen3MoeForCausalLM',True,0,'cuda','medusa',1,'V1'),
    ('step-5-preview','Qwen3MoeForCausalLM',True,0,'cuda','qwen3_moe_mtp',1,'V2'),
])
def test_target_runner_not_drafter_support(version,arch,moe,gdn,device,method,pp,expected):
    r = SimpleNamespace(model_config=SimpleNamespace(architectures=[arch],is_moe=moe,get_num_gdn_layers=lambda:gdn),
        device_config=SimpleNamespace(gpu_platform=device),num_pipeline_stages=pp,
        speculative_decoding_config=SimpleNamespace(enabled=bool(method),method=method))
    assert resolve_model_runner(version,r).name == expected


def test_coloc_spec_dec_offline_ntokens4_bypasses_target_table(tmp_path, monkeypatch):
    import os
    import subprocess
    from tests.e2e.refactor_fidelity.cases import build_cases
    from tests.e2e.refactor_fidelity.reference_flag_tables import _parse_simulation_config

    class UnreachableTable(dict):
        def __contains__(self, key):
            pytest.fail(f"requested NONE consulted target attention for {key}")

    monkeypatch.setattr(policies, '_MULTI_TOKEN_FULL', UnreachableTable())
    case = next(c for c in build_cases() if c.case_id == 'coloc_spec_dec_offline_ntokens4')
    argv, shim = tmp_path / 'argv', tmp_path / 'python'
    shim.write_text('#!/bin/sh\nprintf "%s\\0" "$@" > "$T11_ARGV"\n')
    shim.chmod(0o700)
    subprocess.run(['bash', case.script, '--', *case.extra_args], check=True, env={
        **os.environ, **case.env, 'T11_ARGV': str(argv), 'PYTHON_BIN': str(shim),
        'METRICS_OUTPUT_DIR': str(tmp_path),
    })
    args = argv.read_bytes().decode().rstrip('\0').split('\0')
    assert args[:2] == ['-m', 'frontier.main']
    cfg, _ = _parse_simulation_config(args[2:], tmp_path, case.case_id)
    replica = cfg.cluster_config.replica_config
    assert replica.speculative_decoding_config.num_speculative_tokens + 1 == 5
    assert cfg.decode_cuda_graph_mode == replica.resolved_decode_cuda_graph_mode == 'none'


@pytest.mark.parametrize('runner,widths,expected', [
    (ModelRunner('V1','query_length'), (3,9), (4,9)), (UPSTREAM_V2, (3,9), (3,9)),
    (ModelRunner('V1','query_length'), (2,3), (4,4)), (UPSTREAM_V2,(2,3),(4,4)),
])
def test_operator_and_ep_wave_use_the_same_agreed_width(runner,widths,expected):
    from frontier.scheduler.utils.ep_wave_inputs import prepare_ep_wave_inputs
    role = ClusterType.PREFILL
    def make(width):
        return Batch(0, [Request(0, 32, 8)], [width], is_moe=True)
    lanes = {lane: make(width) for lane,width in enumerate(widths)}
    for b in lanes.values():
        ForwardDispatch(runner, 'piecewise', (4,8), 16).snapshot(b)
    bind_forward_start(lanes.values(),group_id=7)
    assert tuple(b.get_effective_total_tokens_for_compute(role) for b in lanes.values()) == expected
    wave = prepare_ep_wave_inputs(source_batches=lanes,batch=lanes[0],cluster_type=role,
        step_id_getter=lambda b: 7, aggregate_batch_builder=lambda b,n,p: make(n))
    assert wave.lane_compute_tokens == dict(enumerate(expected))
    assert wave.aggregate_batch.get_effective_total_tokens_for_compute(role) == sum(expected)


@pytest.mark.parametrize('key', ['num_experts','moe_num_experts','n_routed_experts','num_local_experts'])
@pytest.mark.parametrize('count',[0,1,8])
def test_hf_loader_selects_dense_or_moe_after_normalizing(tmp_path,monkeypatch,key,count):
    import json
    from pathlib import Path
    spec = json.loads(Path('data/config/models/Llama-3.2-1B-Instruct.json').read_text())
    spec.update({key:count,'moe_intermediate_size':1024,'num_experts_per_tok':2})
    monkeypatch.chdir(tmp_path)
    root = Path('data/config/models')
    root.mkdir(parents=True)
    (root/'fixture.json').write_text(json.dumps(spec))
    if count == 1:
        with pytest.raises(ValueError,match='num_experts=1'):
            BaseModelConfig._create_from_hf_json('fixture')
    else:
        model = BaseModelConfig._create_from_hf_json('fixture')
        assert (model.is_moe,model.num_experts) == (count > 1,count)


@pytest.mark.parametrize('version,method,mode',[('step-5-preview','medusa','PIECEWISE'),('v0.28.0','ngram','FULL')])
def test_modern_v1_equal_lengths_with_a_prefilling_row(version,method,mode):
    replica = ReplicaConfig(model_name='qwen2_moe_example',speculative_decoding_config=SpeculativeDecodingConfig(
        enabled=True, method=method, num_speculative_tokens=2))
    runner = resolve_model_runner(version,replica)
    assert runner.name == 'V1'
    decode = Request(0,16,32,num_processed_tokens=18)
    decode._is_prefill_complete = True
    b = Batch(0,[Request(0,16,32),decode],[3,3],is_moe=True)
    ForwardDispatch(runner,'full_and_piecewise',(6,),2,3).snapshot(b)
    bind_forward_start([b],group_id=3)
    assert b.forward_start_descriptor.graph_mode == mode
    assert b.decode_cuda_graph_metadata.original_decode_batch_size == 1
    replica.speculative_decoding_config.enabled = False
    assert resolve_model_runner(version,replica).name == 'V2'


def test_unlisted_hf_model_with_eligible_attention_geometry(tmp_path, monkeypatch):
    import json
    from pathlib import Path

    fields = json.loads(Path('data/config/models/Llama-3.2-1B-Instruct.json').read_text())
    fields.update(model_type='gpt_oss', architectures=['GptOssForCausalLM'],
                  num_attention_heads=64, num_key_value_heads=8, head_dim=64, hidden_size=4096)
    folder = tmp_path / 'data/config/models'
    folder.mkdir(parents=True)
    (folder / 'openai__gpt-oss-20b.json').write_text(json.dumps(fields))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError) as exc:
        target(tmp_path, model='openai/gpt-oss-20b')
    assert str(exc.value) == "Unsupported FLASH_ATTN target attention: model='openai/gpt-oss-20b'"


@pytest.mark.parametrize('version,method', [('v0.10.2', None), ('step-5-preview','medusa')])
def test_measured_step_rejects_v1_at_configuration_before_loading(tmp_path, version, method):
    replica = ReplicaConfig(model_name='stepfun-ai/Step-5-Preview', device='h800',
        attention_backend='STEP5_DSA', speculative_decoding_config=SpeculativeDecodingConfig(
            enabled=bool(method), method=method or 'eagle', num_speculative_tokens=2))
    with pytest.raises(ValueError, match='Measured step5_attention requires the V2 model runner'):
        SimulationConfig(vllm_version=version, cluster_config=ClusterConfig(replica_config=replica),
            decode_cuda_graph_mode='none', metrics_config=MetricsConfig(output_dir=str(tmp_path)))


@pytest.mark.parametrize('dp', [1, 2])
def test_dense_prefill_lanes_price_their_local_capture_at_arrival(monkeypatch, dp):
    import logging
    from frontier.events.batch_stage_end_event import BatchStageEndEvent
    from frontier.events.replica_stage_schedule_event import ReplicaStageScheduleEvent

    monkeypatch.setattr(global_vars, 'SYS_ARCH', 'pd-disaggregation')
    role = ClusterType.PREFILL
    replica = ReplicaConfig(model_name='meta-llama/Llama-2-7b-hf', device='h200', attn_dp=dp)
    dispatch = ForwardDispatch(resolve_model_runner('v0.28.0', replica), 'full_and_piecewise', (4, 8), 8)
    observed = []

    def predict(batch, _stage, *, cluster_type, num_layers):
        width = batch.get_effective_total_tokens_for_compute(cluster_type)
        assert batch.forward_start_descriptor.graph_mode == 'PIECEWISE'
        observed.append(width)
        return SimpleNamespace(model_time=width / 1000, total_time=width / 1000,
                               forward_launch_stall_time=lambda _: 0.)

    predictor = SimpleNamespace(_num_layers_per_pipeline_stage=1, predict_stage_execution_time=predict)
    cluster = SimpleNamespace(_replica_dp_size=dp, get_replica=lambda _: SimpleNamespace(is_moe=False))
    metrics = SimpleNamespace(on_replica_stage_schedule=lambda *_: None)
    for lane, (tokens, width) in enumerate([(3, 4), (5, 8)][:dp]):
        batch = Batch(0, [Request(0, 16, 4)], [tokens], is_moe=False)
        batch.decode_cuda_graph_metadata = dispatch.snapshot(batch)
        arrival = .1 + lane * .002
        stage = SimpleNamespace(_execution_time_predictor=predictor, is_last_stage=True)
        event = ReplicaStageScheduleEvent(arrival, 0, 0, role, lane)
        [end] = event._schedule_popped_batch(metrics, batch, stage, cluster, 0, None, logging.getLogger(__name__))
        assert isinstance(end, BatchStageEndEvent) and end.time == pytest.approx(arrival + width / 1000)
    assert observed == [4, 8][:dp]


def test_qwen2_moe_v2_first_nixl_tail_then_steady_decode():
    from tests.unit.test_dsv4_dp_sync import decode_lane

    replica = ReplicaConfig(model_name='qwen2_moe_example', device='h200')
    runner = resolve_model_runner('v0.28.0', replica)
    assert runner.name == 'V2'
    dispatch = ForwardDispatch(runner, 'full_and_piecewise', (4,), 4)
    for batch, expected in ((decode_lane(0, first_tails=1), 'PIECEWISE'), (decode_lane(1), 'FULL')):
        dispatch.snapshot(batch)
        bind_forward_start([batch], group_id=1)
        assert batch.forward_start_descriptor.graph_mode == expected
        assert batch.request_is_decoding == [True]


def test_upstream_v2_redispatches_at_shared_width_after_non_eager_vote():
    # At width three upstream V2 picks the closer PIECEWISE bucket. At six
    # the uniform FULL descriptor fits exactly, even on the former small lane.
    dummy = DummyForwardBatch(0, 0, 0, query_len=3)
    requests = [Request(0, 4, 16, num_processed_tokens=8) for _ in range(2)]
    for request in requests:
        request._is_prefill_complete = True
    real = Batch(0, requests, [3, 3], is_moe=True)
    dispatch = ForwardDispatch(UPSTREAM_V2, 'full_and_piecewise', (4, 6), 2, 3)
    assert [dispatch.snapshot(b).runtime_mode for b in (dummy, real)] == ['PIECEWISE', 'FULL']
    bind_forward_start([dummy, real], group_id=1)
    for batch in (dummy, real):
        desc = batch.forward_start_descriptor
        assert (desc.graph_mode, desc.num_tokens, desc.num_reqs) == ('FULL', 6, 2)
    assert dummy.request_owned_token_count == 0


@pytest.mark.parametrize('version,mode,physical,width,stages', [
    ('v0.28.0', 'piecewise', 'PIECEWISE', 4, 1),
    ('v0.28.0', 'full_and_piecewise', 'PIECEWISE', 4, 2),
    ('v0.28.0', 'none', 'NONE', 3, 1),
    ('v0.10.2', 'full_decode_only', None, 3, 1),
])
def test_dp1_v1_prefill_prices_the_physical_width(monkeypatch, version, mode, physical, width, stages):
    from frontier.events.prefill_sync_event import PrefillSyncEvent
    from frontier.events.replica_stage_schedule_event import ReplicaStageScheduleEvent
    from frontier.scheduler.replica_scheduler.vllm_v1_iteration_policy import IterationSchedulingPolicy
    from frontier.scheduler.utils.ep_wave_inputs import prepare_ep_wave_inputs
    from tests.unit.test_spec_decode_predictor_verify_prefill_path import _DummyPredictor

    role = ClusterType.PREFILL
    monkeypatch.setattr(global_vars, 'SYS_ARCH', 'pd-disaggregation')
    replica = ReplicaConfig(model_name='Qwen3-235B-A22B', device='h200', num_pipeline_stages=stages)
    replica.model_runner = resolve_model_runner(version, replica)
    replica.resolved_decode_cuda_graph_mode = mode
    assert replica.model_runner.name == 'V1' and replica.attn_dp == 1
    lane = SimpleNamespace(_replica_config=replica, _cluster_type=role,
                           _cudagraph_capture_sizes=[4, 8], _max_num_running_reqs=8)
    request = Request(0, 3, 2)
    batch = Batch(0, [request], [3], is_moe=True)
    batch.decode_cuda_graph_metadata = IterationSchedulingPolicy._build_decode_cuda_graph_metadata(lane, batch)
    batch.on_schedule(0., role)

    # Exercise the real projection getter while replacing the fitted model with a feature probe.
    predictor = _DummyPredictor.__new__(_DummyPredictor)
    predictor._cluster_type = role
    predictor._num_layers_per_pipeline_stage = 1
    predictor._operator_costs = SimpleNamespace(time_ms=Mock(return_value=1.))

    def predict_stage(batch, *args, **kwargs):
        ms = predictor._get_attention_layer_pre_proj_execution_time(batch)
        return SimpleNamespace(forward_preparation_time=0., forward_launch_time=0.,
                               get_single_layer_attention_scope_time=lambda: ms)

    predictor.predict_stage_execution_time = predict_stage
    stage = SimpleNamespace(_execution_time_predictor=predictor)
    cluster = SimpleNamespace(get_replica=lambda _: replica.model_config, _replica_dp_size=1)
    descriptor = None
    for stage_id in range(stages):
        event = ReplicaStageScheduleEvent(.1 + stage_id, 0, stage_id, role, 0)
        [sync] = event._schedule_popped_batch(None, batch, stage, cluster, 0, None, logging.getLogger(__name__))
        assert isinstance(sync, PrefillSyncEvent)
        predictor._operator_costs.time_ms.assert_called_once_with('attn_pre_proj', width)
        predictor._operator_costs.time_ms.reset_mock()
        if stage_id == 0:
            descriptor = batch.forward_start_descriptor
        else:
            assert batch.forward_start_descriptor is descriptor
        if physical is None:
            assert descriptor is None
        else:
            assert (descriptor.graph_mode, descriptor.num_tokens) == (physical, width)

    wave = prepare_ep_wave_inputs(source_batches={0: batch}, batch=batch, cluster_type=role,
                                  step_id_getter=lambda b: b.id, aggregate_batch_builder=None)
    assert wave.lane_compute_tokens == {0: width}
    assert wave.aggregate_batch.get_effective_total_tokens_for_compute(role) == width
    assert batch.request_owned_token_count == wave.total_step_tokens == 3
    batch.on_batch_end(sync.time, role)
    assert request.num_processed_tokens == 3


def test_measured_step_engine_rejects_empty_capture_grid(monkeypatch):
    """P2-3: measured Step engine fails closed like bind_forward_start when no capture sizes fit."""
    from frontier.config.vllm_versions import get_vllm_simulator_spec
    from frontier.scheduler.replica_scheduler.vllm_v1_iteration_policy import IterationSchedulingPolicy

    monkeypatch.setattr(global_vars, "VLLM_VERSION", "v0.10.2")
    step_spec = get_vllm_simulator_spec("step-5-preview")
    replica = ReplicaConfig(model_name="stepfun-ai/Step-5-Preview", device="h200")
    replica.model_runner = resolve_model_runner(step_spec, replica)
    replica.resolved_decode_cuda_graph_mode = "full_and_piecewise"
    lane = SimpleNamespace(
        _replica_config=replica,
        _vllm_spec=step_spec,
        _cluster_type=ClusterType.DECODE,
        _cudagraph_capture_sizes=[],
        _max_num_running_reqs=8,
        _predictor=SimpleNamespace(uses_step5_role_measurement_families=True),
    )
    req = Request(0, 4, 4, num_processed_tokens=4)
    req._is_prefill_complete = True
    batch = Batch(0, [req], [1], is_moe=True)
    with pytest.raises(ValueError, match="vLLM step-5-preview"):
        IterationSchedulingPolicy._build_decode_cuda_graph_metadata(lane, batch)


@pytest.mark.parametrize('shape,mode,width', [
    ([5], 'NONE', 5), ([3, 1, 1], 'NONE', 5), ([3, 3], 'FULL', 6), ([1, 1, 1], 'PIECEWISE', 4),
])
def test_upstream_v2_nearest_capture_bucket(tmp_path, shape, mode, width):
    replica = target(tmp_path, sizes=(4, 8), cap=2)
    assert replica.model_runner == UPSTREAM_V2
    requests = [Request(0, 8, 16, num_processed_tokens=0 if len(shape) == 1 else 9) for _ in shape]
    batch = Batch(0, requests, shape, is_moe=False)
    dispatch = ForwardDispatch(replica.model_runner, replica.resolved_decode_cuda_graph_mode, (4, 8), 2, 3)
    local = dispatch.snapshot(batch)
    assert (local.runtime_mode, local.padded_total_tokens) == (mode, width)
    bind_forward_start([batch], group_id=1)
    assert (batch.forward_start_descriptor.graph_mode, batch.forward_start_descriptor.num_tokens) == (mode, width)


def test_upstream_v2_capture_capacity_and_mode_ceiling():
    policy = policies.graph_policy('full_and_piecewise')
    # One request cannot capture two three-token rows: only the 4 and 8 buckets exist.
    assert policy.dispatch(5, (4, 8), None, 1, UPSTREAM_V2, decode_width=3) == ('PIECEWISE', 8)
    # With two requests a FULL/6 bucket exists, even when the caller vetoes FULL.
    assert policy.dispatch(6, (4, 8), 3, 2, UPSTREAM_V2, decode_width=3, max_mode='PIECEWISE') == ('NONE', 6)
    assert policy.dispatch(6, (4, 6, 8), 3, 2, UPSTREAM_V2, decode_width=3, max_mode='PIECEWISE') == ('PIECEWISE', 6)


def test_full_only_bucket_requires_eager_family_for_mixed_decode_peer(monkeypatch):
    from frontier.execution_time_predictor.forward_measurement_families import forward_families

    # Isolate family selection for a generic MoE lane: a mixed five-token peer
    # vetoes the dummy's capture unless the six-token bucket also has PIECEWISE.
    replica = ReplicaConfig(model_name='qwen2_moe_example', device='h200', attn_dp=2,
                            speculative_decoding_config=SpeculativeDecodingConfig(
                                enabled=True, method='eagle', num_speculative_tokens=2))
    replica.resolved_decode_cuda_graph_mode = 'full_and_piecewise'
    monkeypatch.setattr(global_vars, 'VLLM_VERSION', 'v0.28.0')
    monkeypatch.setattr(global_vars, 'SYS_ARCH', 'pd-disaggregation')
    scheduler = VllmV1SchedulerConfig(batch_size_cap=2, max_tokens_in_batch=8)
    event, kernel = MeasurementType.CUDA_EVENT, MeasurementType.KERNEL_ONLY
    for sizes, expected in [([4, 8], (event, kernel)), ([4, 6, 8], (kernel,))]:
        monkeypatch.setattr(global_vars, 'CUDAGRAPH_CAPTURE_SIZES', sizes)
        families = forward_families(ClusterType.DECODE, replica, scheduler, event, two_stream=False)
        assert families.cpu == families.compute == expected


def _pdd_speculative_graph_target(tmp_path, base, **role_overrides):
    replica = ReplicaConfig(model_name='meta-llama/Llama-2-7b-hf', device='h200', attention_backend='FLASH_ATTN',
                            speculative_decoding_config=SpeculativeDecodingConfig(
                                enabled=True, method='ngram', num_speculative_tokens=2))
    cluster = ClusterConfig(replica_config=replica, replica_scheduler_config=base,
                            prefill_cluster_num_replicas=1, decode_cluster_num_replicas=1, **role_overrides)
    SimulationConfig(cluster_config=cluster, sys_arch='pd-disaggregation', enable_parallel_clusters=False,
                     metrics_config=MetricsConfig(output_dir=str(tmp_path), write_metrics=False),
                     vllm_version='v0.28.0', decode_cuda_graph_mode='full_and_piecewise',
                     cudagraph_capture_sizes=[4, 8], allow_spec_decode_cuda_graph_diagnostic=True)
    return [(role.model_runner, role.resolved_decode_cuda_graph_mode)
            for role in (cluster.prefill_replica_config, cluster.decode_replica_config)]


def test_role_scheduler_type_controls_graph_admission(tmp_path):
    control = _pdd_speculative_graph_target(tmp_path, VllmV1SchedulerConfig())
    assert control == [(ModelRunner('V1', 'query_length'), 'full_and_piecewise')] * 2
    assert _pdd_speculative_graph_target(tmp_path, OrcaSchedulerConfig(),
                                         prefill_replica_scheduler_config_type='vllm_v1',
                                         decode_replica_scheduler_config_type='vllm_v1') == control


def test_role_prefill_budget_rejected_during_graph_admission(tmp_path):
    base = VllmV1SchedulerConfig(final_prefill_reserved_tokens=4)
    _pdd_speculative_graph_target(tmp_path, base)
    with pytest.raises(ValueError, match=r'final_prefill_reserved_tokens must be below .*budget \(4\)'):
        _pdd_speculative_graph_target(tmp_path, base, prefill_replica_scheduler_config_max_tokens_in_batch=4)


@pytest.mark.parametrize('prefill_scheduler,expected_prefill_class', [
    ('faster_transformer', FasterTransformerReplicaScheduler),
    ('sarathi', SarathiReplicaScheduler),
    ('vllm_v1', VLLMv1EngineReplicaScheduler),
])
def test_speculative_pdd_completes_with_role_schedulers(tmp_path, prefill_scheduler, expected_prefill_class):
    from frontier.simulator import Simulator

    trace = tmp_path / 'trace.csv'
    trace.write_text('arrived_at,num_prefill_tokens,num_decode_tokens\n0.5,8,8\n')
    flat = create_flat_dataclass(SimulationConfig)(
        vllm_version='v0.28.0', sys_arch='pd-disaggregation', simulation_mode='online', enable_parallel_clusters=False,
        cluster_config_prefill_cluster_num_replicas=1, cluster_config_decode_cluster_num_replicas=1,
        cluster_config_prefill_replica_scheduler_config_type=prefill_scheduler,
        cluster_config_decode_replica_scheduler_config_type='vllm_v1',
        replica_config_model_name='meta-llama/Llama-2-7b-hf', replica_config_device='h200',
        replica_config_network_device='h200_dgx', replica_config_attention_backend='FLASH_ATTN',
        speculative_decoding_config_enabled=True, speculative_decoding_config_method='ngram',
        speculative_decoding_config_num_speculative_tokens=2, allow_spec_decode_cuda_graph_diagnostic=True,
        decode_cuda_graph_mode='full_and_piecewise', cudagraph_capture_sizes=[4, 8],
        cc_backend_config_type='analytical', random_forrest_execution_time_predictor_config_enable_dummy_mode=True,
        request_generator_config_type='trace_replay', trace_request_generator_config_trace_file=str(trace),
        metrics_config_output_dir=str(tmp_path / 'metrics'), metrics_config_cache_dir=str(tmp_path / 'cache'),
        metrics_config_write_metrics=False, metrics_config_enable_chrome_trace=False,
    )
    config = flat.reconstruct_original_dataclass()
    config.__flat_config__ = flat
    sim = Simulator(config)
    for role, expected in [(ClusterType.PREFILL, expected_prefill_class), (ClusterType.DECODE, VLLMv1EngineReplicaScheduler)]:
        lane, = sim.scheduler.get_cluster_scheduler(role)._replica_schedulers.values()
        assert type(lane) is expected
    sim.run()
    request, = sim._all_requests
    assert request.completed and request.spec_decode_enabled
    assert request.num_processed_decode_tokens == request.num_decode_tokens == 8


@pytest.mark.parametrize('block', [
    {'block_type': 'moe', 'n_routed_experts': 8},
    {'block_type': 'moe', 'num_experts': 8},
    {'block_type': 'moe', 'moe_num_experts': 8},
    {'block_type': 'moe', 'num_local_experts': 8},
    {'block_type': 'moe', 'num_experts': False},
    {'block_type': 'moe'},
    {'block_type': 'dense', 'num_local_experts': 8},
])
def test_nested_block_configs_expert_aliases_fail_closed_without_top_level_count(block):
    """F02 / P2-3: any nested block_configs MoE or expert-count alias without top-level count fails closed."""
    from frontier.config.model_config import _expert_count

    with pytest.raises(ValueError, match="block_configs"):
        _expert_count({"block_configs": [block]}, "synthetic.json")
    assert _expert_count({"num_experts": 8, "block_configs": [block]}, "synthetic.json") == 8


@pytest.mark.parametrize('role,config_mode,runtime_mode,expected_count', [
    (ClusterType.PREFILL, 'full_and_piecewise', 'PIECEWISE', 1),
    (ClusterType.PREFILL, 'piecewise', 'NONE', 1),
    (ClusterType.PREFILL, 'none', 'NONE', 0),
    (ClusterType.DECODE, 'none', 'NONE', 0),
    (ClusterType.MONOLITHIC, 'none', 'NONE', 0),
    (ClusterType.DECODE, 'full_and_piecewise', 'FULL', 1),
])
def test_cuda_graph_activation_records_include_prefill_and_skip_eager_none(
    role, config_mode, runtime_mode, expected_count
):
    """F04 / P1-4: PREFILL emits activation records when graphs are configured; config_mode='none' emits none."""
    from frontier.entities.batch import DecodeCudaGraphMetadata
    from frontier.execution_time_predictor.sklearn_execution_time_predictor import (
        SklearnExecutionTimePredictor,
    )
    from frontier.types import MeasurementType

    predictor = object.__new__(SklearnExecutionTimePredictor)
    batch = Batch(0, [Request(0.0, 8, 2)], [8], is_moe=False)
    batch.decode_cuda_graph_metadata = DecodeCudaGraphMetadata(
        config_mode=config_mode,
        runtime_mode=runtime_mode,
        is_mixed_batch=True,
        original_total_tokens=8,
        padded_total_tokens=8,
        original_decode_batch_size=0,
        padded_decode_batch_size=0,
    )
    records = predictor._build_cuda_graph_activation_records(batch, MeasurementType.CUDA_EVENT, role)
    assert len(records) == expected_count
    if expected_count:
        assert records[0]["cluster_role"] == role.name
        assert records[0]["config_mode"] == config_mode
        assert records[0]["runtime_mode"] == runtime_mode
