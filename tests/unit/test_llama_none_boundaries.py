"""Structural tests only: all prices and counts in this file are test inputs."""
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

from frontier.config import MetricsConfig, RandomForrestExecutionTimePredictorConfig, ReplicaConfig, VllmV1SchedulerConfig, global_vars
from frontier.config.quantization_manager import QuantizationManager
from frontier.config.vllm_versions import get_vllm_simulator_spec
from frontier.entities import Batch, Request
from frontier.execution_time_predictor.random_forrest_execution_time_predictor import RandomForrestExecutionTimePredictor
from frontier.operators.families import LLAMA_BOUNDARY_NORMS
from frontier.scheduler.replica_scheduler.vllm_v1_iteration_policy import IterationSchedulingPolicy
from frontier.types import ClusterType, MeasurementType

ROLE = ClusterType.MONOLITHIC
FIRST, INTERIOR, TERMINAL = LLAMA_BOUNDARY_NORMS
LAYER_OPS = ('attn_pre_proj', 'attn_post_proj', 'mlp_up_proj', 'mlp_down_proj',
             'post_attention_layernorm', 'attn_rope', 'mlp_act', 'attn_prefill', 'attn_kv_cache_save')


@pytest.fixture
def predictor(tmp_path, monkeypatch, request):
    monkeypatch.setattr(global_vars, 'SYS_ARCH', 'co-location')
    monkeypatch.setattr(global_vars, 'DECODE_CUDA_GRAPH_MODE', 'full_and_piecewise')
    monkeypatch.setattr(global_vars, 'QUANTIZATION_MANAGER', None)
    monkeypatch.setattr(QuantizationManager, '_instance', None)
    model_name, tp = getattr(request, 'param', ('llama3.1-8b', 1))
    replica = ReplicaConfig(model_name=model_name, attn_tensor_parallel_size=tp, device='h200', network_device='h200_dgx')
    replica.cluster_num_replicas = 1
    replica._vllm_spec = get_vllm_simulator_spec('v0.28.0')
    p = RandomForrestExecutionTimePredictor(
        RandomForrestExecutionTimePredictorConfig(enable_dummy_mode=True, skip_cpu_overhead_modeling=True),
        replica, VllmV1SchedulerConfig(), MetricsConfig(output_dir=str(tmp_path), cache_dir=str(tmp_path)),
        cluster_type=ROLE,
    )
    p._enable_dummy_mode = p._config.enable_dummy_mode = False
    for family in (MeasurementType.CUDA_EVENT, MeasurementType.KERNEL_ONLY):
        p._operator_costs.set_family(family, {}, dict.fromkeys((*LAYER_OPS, 'attn_decode', 'input_layernorm', *LLAMA_BOUNDARY_NORMS), {}))
    return p


def dispatch(source, replica, expected):
    policy = IterationSchedulingPolicy()
    policy._cluster_type = ROLE
    policy._replica_config = replica
    policy._cudagraph_capture_sizes = [1, 8, 256]
    source.decode_cuda_graph_metadata = policy._build_decode_cuda_graph_metadata(source)
    assert source.get_decode_cuda_graph_runtime_mode() == expected
    return source


def batch(predictor, mode='NONE'):
    decode = mode == 'FULL'
    tokens = 1 if decode else (512 if mode == 'NONE' else 8)
    request = Request(0., 512, 8, num_processed_tokens=512 if decode else 0)
    request._is_prefill_complete = decode
    result = Batch(0, [request], [tokens], is_moe=False, request_is_decoding=[decode],
                   num_context_tokens=[512 if decode else 0])
    return dispatch(result, predictor._replica_config, mode)


def predict(p, source):
    return p.predict_stage_execution_time(source, 0, ROLE, num_layers=32)


@pytest.mark.parametrize('kernel_only', [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_stage_sensitivity_and_kernel_counts(predictor, kernel_only, mixed):
    p = predictor
    p._two_stream_eager_pricing = kernel_only
    gap = .125
    p._kernel_gap_ms = {'eager': gap, 'cuda_graph': 2.}
    source = batch(p)
    multiplicities = {FIRST: 1, INTERIOR: 31, TERMINAL: 1, **dict.fromkeys(LAYER_OPS, 32),
                      'input_layernorm': 0, 'emb': 0, 'final_residual': 0}
    if mixed:
        decode = Request(0., 512, 128, num_processed_tokens=515)
        decode._is_prefill_complete = True
        source = Batch(0, [decode, Request(0., 4096, 128)], [1, 4095], is_moe=False,
                       request_is_decoding=[True, False], num_context_tokens=[515, 0])
        dispatch(source, p._replica_config, 'NONE')
        multiplicities['attn_decode'] = 32
    counts = {name: i for i, name in enumerate(multiplicities, 1)}
    unit_change = None

    def price(name, work):
        if name in LLAMA_BOUNDARY_NORMS:
            assert work == source.total_num_tokens
        if kernel_only:
            count_model = SimpleNamespace(_frontier_operator_name=name, _frontier_exact_lookup={(512,): counts[name]})
            p._record_kernel_count(name, SimpleNamespace(_frontier_kernel_count_model=count_model), (512,), ('num_tokens',))
        return 1. + (name == unit_change)

    with patch.object(p._operator_costs, 'time_ms', side_effect=price):
        stage = predict(p, source)
        assert stage.global_layer_ids == tuple(range(32))
        assert [FIRST in layer.op_times for layer in stage.layer_execution_times] == [True] + [False] * 31
        assert [INTERIOR in layer.op_times for layer in stage.layer_execution_times] == [False] + [True] * 31
        assert all(TERMINAL not in layer.op_times for layer in stage.layer_execution_times)
        assert stage.stage_execution_time.global_layer_id == 31
        assert stage.stage_execution_time.op_times[TERMINAL] == 1.
        assert stage.final_residual_kernel_gap_time == (counts[TERMINAL] * gap if kernel_only else 0.)
        assert stage.model_time_ms == sum(n * (1. + (gap * counts[k] if kernel_only else 0.)) for k, n in multiplicities.items())
        for unit_change, expected in multiplicities.items():
            assert predict(p, source).model_time_ms - stage.model_time_ms == expected


def test_terminal_owner_preserves_once_per_stage_host_time(predictor):
    with patch.object(predictor._operator_costs, 'time_ms', return_value=1.), \
         patch.object(predictor, '_get_schedule_time', side_effect=[3., 7.]):
        stage = predict(predictor, batch(predictor))
    assert stage.schedule_time == 3.
    assert stage.final_residual_time == 1.
    assert stage.op_times[TERMINAL] == 1.


@pytest.mark.parametrize('mode', ['FULL', 'PIECEWISE'])
def test_captured_batch_uses_existing_prices(predictor, mode):
    with patch.object(predictor._operator_costs, 'time_ms', side_effect=lambda name, _: 2. if name == 'input_layernorm' else 1.) as reads:
        stage = predict(predictor, batch(predictor, mode))
    assert stage.attn_norm_time == 64.
    assert stage.final_residual_time == 0.
    assert not set(LLAMA_BOUNDARY_NORMS).intersection(call.args[0] for call in reads.call_args_list)


@pytest.mark.parametrize('predictor', [('llama3.1-8b', 2), ('qwen3-a3b-30b-moe', 1)], indirect=True)
def test_other_layout_or_model_never_selects_native_targets(predictor):
    assert not predictor._uses_llama_boundary_norms(batch(predictor))
    assert not set(LLAMA_BOUNDARY_NORMS).intersection(predictor._get_compute_model_names())


@pytest.mark.parametrize('missing', LLAMA_BOUNDARY_NORMS)
def test_missing_none_price_names_the_target(predictor, missing):
    lookup = predictor._operator_costs.time_ms
    with patch.object(predictor._operator_costs, 'time_ms', side_effect=lambda name, work: lookup(name, work) if name == missing else 1.):
        predictor._operator_costs.set_family(MeasurementType.CUDA_EVENT, {}, dict.fromkeys(LAYER_OPS, {}))
        with pytest.raises(ValueError, match=missing):
            predict(predictor, batch(predictor))


@pytest.mark.parametrize("family", [MeasurementType.CUDA_EVENT, MeasurementType.KERNEL_ONLY])
def test_native_columns_train_and_materialize(predictor, monkeypatch, family):
    p = predictor
    p._two_stream_eager_pricing = family is MeasurementType.KERNEL_ONLY
    p._kernel_gap_ms = {"eager": .125, "cuda_graph": 2.}
    p._activate_measurement_type(family)
    model = p._model_config
    row = dict(num_tensor_parallel_workers=1, num_tokens=512, n_head=model.num_q_heads, n_kv_head=model.num_kv_heads,
               n_embd=model.embedding_dim, n_expanded_embd=model.mlp_hidden_dim, use_gated_mlp=model.use_gated_mlp,
               vocab_size=model.vocab_size, model_arch=model.model_arch, model_architecture_profile='generic',
               quant_signature=model.get_quant_signature(), profiling_precision='BF16', measurement_type=family.value)
    prices = dict(zip(LLAMA_BOUNDARY_NORMS, (3., 5., 7.)))
    row.update({f'time_stats.{name}.median': price for name, price in prices.items()})
    counts = dict(zip(prices, (1, 2, 3)))
    if family is MeasurementType.KERNEL_ONLY:
        row.update({f"time_stats.{name}.kernel_count": n for name, n in counts.items()})
    # Supply an in-memory test input at the admitted reader; keep model/TP filtering,
    # precision registration, RF training, cache materialization and lookup real.
    monkeypatch.setattr(p, '_read_input_file', lambda path: pd.DataFrame([row]))
    monkeypatch.setattr(p, '_get_attention_model_names', lambda: [])
    p._max_tokens = 512
    models = p._train_compute_models()
    assert set(models) == set(prices)
    p._models = models
    predictions = p._predict_for_compute_models()
    p._operator_costs.set_family(family, models, predictions)
    p._operator_costs.use_measurement_type(family)
    with p._counting_kernels() as observed:
        assert {name: p._operator_costs.time_ms(name, 512) for name in prices} == prices
    assert observed.operators == (counts if family is MeasurementType.KERNEL_ONLY else {})
