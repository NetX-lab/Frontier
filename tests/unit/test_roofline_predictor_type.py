"""The roofline predictor type: its config, and the settings a roofline run rejects at start-up."""

from __future__ import annotations

import json
import sys
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import frontier.simulator as simulator_module
from frontier.config import (
    RooflineExecutionTimePredictorConfig, SimulationConfig, get_quantization_manager, global_vars,
)
from frontier.execution_time_predictor.execution_time_predictor_registry import (
    ExecutionTimePredictorRegistry,
)
from frontier.execution_time_predictor.roofline_execution_time_predictor import (
    validate_roofline_run,
)
from frontier.simulator import Simulator
from frontier.types import ClusterType, KVCacheTransferType, M2NTransferType
from tests.helpers.provenance_fixtures import write_external_qualified_receipt
from tests.unit.test_simulator_transfer_predictor_lifecycle import _capture_simulator_argv

REPO_ROOT = Path(__file__).resolve().parents[2]
DENSE_CO_LOCATION = "examples/architecture/co-location/offline/dense_model_basic.sh"
MOE_CO_LOCATION = "examples/architecture/co-location/offline/moe_model_basic.sh"
MOE_SPEC_DECODE = "examples/architecture/co-location/offline/moe_spec_dec.sh"
MOE_PDD = "examples/architecture/pdd/offline/moe_model_basic.sh"
MOE_PDAF = "examples/architecture/pd-af-disagg/offline/moe_model_basic.sh"
DUMMY_MODE_FLAG = "--random_forrest_execution_time_predictor_config_enable_dummy_mode"
# A table path of the trained predictor types; a roofline run must not read it.
ABSENT_TABLE = (
    "--random_forrest_execution_time_predictor_config_linear_op_input_file",
    "/nonexistent/linear_op.csv",
)


@pytest.fixture(autouse=True)
def reset_simulation_globals():
    global_vars.reset_global_vars()
    yield
    global_vars.reset_global_vars()


def _roofline_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    relative_script: str,
    settings: dict[str, str] | None = None,
    switches: tuple[str, ...] = (),
) -> SimulationConfig:
    """Config of an example run with the predictor type switched to roofline.

    ``settings`` replaces or adds flags with a value; ``switches`` adds flags without one.
    """
    argv = [
        argument
        for argument in _capture_simulator_argv(tmp_path, REPO_ROOT / relative_script)
        if argument != DUMMY_MODE_FLAG
    ]
    for flag, value in (settings or {}).items():
        if flag in argv:
            argv[argv.index(flag) + 1] = value
        else:
            argv += [flag, value]
    argv += ["--execution_time_predictor_config_type", "roofline", *ABSENT_TABLE, *switches]
    monkeypatch.setattr(sys, "argv", ["frontier.main", *argv])
    return SimulationConfig.create_from_cli_args()


def test_roofline_config_has_no_setting_of_a_trained_predictor() -> None:
    assert [field.name for field in fields(RooflineExecutionTimePredictorConfig)] == [
        "kernel_launch_time_ms",
        "compute_efficiency",
        "memory_efficiency",
    ]
    config = RooflineExecutionTimePredictorConfig()
    assert config.enable_dummy_mode is False
    assert config.skip_cpu_overhead_modeling is True


@pytest.mark.parametrize(
    ("relative_script", "cluster_types"),
    (
        (DENSE_CO_LOCATION, {ClusterType.MONOLITHIC}),
        (MOE_PDD, {ClusterType.PREFILL, ClusterType.DECODE}),
        (MOE_PDAF, {ClusterType.PREFILL, ClusterType.DECODE_ATTN, ClusterType.DECODE_FFN}),
    ),
)
def test_roofline_run_of_an_example_passes_the_start_up_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    relative_script: str,
    cluster_types: set[ClusterType],
) -> None:
    config = _roofline_config(tmp_path, monkeypatch, relative_script)
    cluster_configs = config.get_clusters()

    assert set(cluster_configs) == cluster_types
    for cluster_config in cluster_configs.values():
        assert isinstance(
            cluster_config.execution_time_predictor_config, RooflineExecutionTimePredictorConfig
        )
    validate_roofline_run(config, cluster_configs)


def test_embedded_multi_token_prediction_head_passes_the_start_up_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _roofline_config(
        tmp_path,
        monkeypatch,
        MOE_SPEC_DECODE,
        {
            "--speculative_decoding_config_method": "qwen3_next_mtp",
            "--speculative_decoding_config_mtp_n_predict": "2",
            "--speculative_decoding_config_mtp_num_layers": "1",
        },
    )
    validate_roofline_run(config, config.get_clusters())


EMBEDDED_MTP_HEAD = {
    "--speculative_decoding_config_method": "qwen3_next_mtp",
    "--speculative_decoding_config_mtp_n_predict": "2",
    "--speculative_decoding_config_mtp_num_layers": "1",
}
# Gated delta network layers and FP4 experts. The memory planner counts FP4 weights at two
# bytes, which no listed device holds, so the run names its block count.
GDN_MODEL = {
    "--replica_config_model_name": "Qwen3.8-2.4T-A95B-Quark-MXFP4",
    "--replica_config_device": "h200",
    "--replica_config_network_device": "h200_dgx",
    "--replica_config_attn_tensor_parallel_size": "8",
    "--replica_config_moe_tensor_parallel_size": "8",
    "--replica_config_moe_expert_parallel_size": "1",
    "--vllm_v1_scheduler_config_num_blocks_mode": "explicit",
    "--vllm_v1_scheduler_config_num_blocks": "4096",
}
# DeepSeek-V4 as its reference cases of vLLM v0.28.0 run it: 8 ranks per attention lane,
# 4 lanes, and the 256 experts spread over all 32 ranks.
DSV4_MODEL = {
    "--vllm_version": "v0.28.0",
    "--replica_config_model_name": "deepseek-ai/DeepSeek-V4-Flash",
    "--replica_config_device": "h200",
    "--replica_config_network_device": "h200_dgx",
    "--replica_config_attn_tensor_parallel_size": "8",
    "--replica_config_attn_dp": "4",
    "--replica_config_moe_tensor_parallel_size": "1",
    "--replica_config_moe_expert_parallel_size": "32",
    "--replica_config_total_expert_num": "256",
    "--replica_config_router_topk": "6",
    "--replica_config_attention_backend": "FLASHMLA_SPARSE_DSV4",
    "--replica_config_kv_cache_dtype": "fp8",
    "--replica_config_indexer_kv_cache_dtype": "fp8",
    "--replica_config_moe_all2all_backend": "allgather_reducescatter",
    "--decode_cuda_graph_mode": "none",
    "--vllm_v1_scheduler_config_num_blocks_mode": "explicit",
    "--vllm_v1_scheduler_config_num_blocks": "256",
    "--vllm_v1_scheduler_config_block_size": "256",
    "--vllm_v1_scheduler_config_max_model_len": "256",
}
# Step-5-Preview as its H200 workload case runs it: 8 ranks per attention lane, 2 lanes,
# and the 352 experts spread over all 16 ranks of each role.
STEP5_MODEL = {
    "--vllm_version": "step-5-preview",
    "--cluster_scheduler_config_type": "vllm_load_balancing",
    "--replica_config_model_name": "stepfun-ai/Step-5-Preview",
    "--replica_config_device": "h200",
    "--replica_config_network_device": "h200_dgx",
    "--replica_config_attn_dp": "2",
    "--replica_config_attention_backend": "STEP5_DSA",
    "--replica_config_kv_cache_dtype": "auto",
    "--analytical_kv_cache_transfer_config_kv_connector": "nixl",
    "--decode_cuda_graph_mode": "full_and_piecewise",
    "--vllm_v1_scheduler_config_block_size": "16",
    "--vllm_v1_scheduler_config_max_model_len": "7168",
    "--vllm_v1_scheduler_config_max_tokens_in_batch": "8192",
    "--vllm_v1_scheduler_config_long_prefill_token_threshold": "0",
    "--vllm_v1_scheduler_config_num_blocks_mode": "memory_planner",
    "--vllm_v1_scheduler_config_num_blocks": "0",
    "--vllm_v1_scheduler_config_gpu_memory_utilization": "0.92",
    **{
        f"--cluster_config_{role}_replica_config_{field}": value
        for role in ("prefill", "decode")
        for field, value in (
            ("device", "h200"),
            ("attn_tensor_parallel_size", "8"),
            ("moe_tensor_parallel_size", "1"),
            ("moe_expert_parallel_size", "16"),
            ("total_expert_num", "352"),
            ("router_topk", "8"),
        )
    },
}
STEP5_SWITCHES = ("--no-vllm_v1_scheduler_config_enable_chunked_prefill",)


def test_a_model_with_gated_delta_network_layers_passes_the_start_up_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _roofline_config(tmp_path, monkeypatch, MOE_CO_LOCATION, GDN_MODEL)

    validate_roofline_run(config, config.get_clusters())


@pytest.mark.parametrize(
    ("relative_script", "settings", "named_setting"),
    (
        (DENSE_CO_LOCATION, {"--cc_backend_config_type": "vidur"},
         "cc_backend_config type of the MONOLITHIC cluster=vidur"),
        (MOE_PDD, {"--cluster_config_decode_cc_backend_config_type": "measured"},
         "cc_backend_config type of the DECODE cluster=measured"),
        (MOE_CO_LOCATION, {"--replica_config_model_name": "deepseek-v3"},
         "operator family latent_mla_attention"),
        (MOE_SPEC_DECODE, {"--speculative_decoding_config_method": "ngram"},
         "speculative_decoding_config method=ngram"),
        (MOE_SPEC_DECODE, {**EMBEDDED_MTP_HEAD, "--replica_config_num_pipeline_stages": "2"},
         "num_pipeline_stages=2 on the MONOLITHIC cluster"),
        (DENSE_CO_LOCATION, {"--roofline_execution_time_predictor_config_compute_efficiency": "2"},
         "compute_efficiency"),
        (DENSE_CO_LOCATION, {"--roofline_execution_time_predictor_config_memory_efficiency": "0"},
         "memory_efficiency"),
        (DENSE_CO_LOCATION, {"--roofline_execution_time_predictor_config_kernel_launch_time_ms": "-1"},
         "kernel_launch_time_ms"),
    ),
)
def test_start_up_check_names_the_rejected_setting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    relative_script: str,
    settings: dict[str, str],
    named_setting: str,
) -> None:
    config = _roofline_config(tmp_path, monkeypatch, relative_script, settings)

    with pytest.raises(ValueError, match=named_setting):
        validate_roofline_run(config, config.get_clusters())


def test_start_up_check_rejects_skipped_padding_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _roofline_config(
        tmp_path, monkeypatch, MOE_CO_LOCATION, switches=("--replica_config_moe_skip_padding",)
    )

    with pytest.raises(ValueError, match="moe_skip_padding=True on the MONOLITHIC cluster"):
        validate_roofline_run(config, config.get_clusters())


def test_start_up_check_rejects_a_measured_proposer_latency_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = tmp_path / "proposer_latency.json"
    profile.write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "method": "qwen3_next_mtp",
                        "model_name": "Phi-tiny-MoE-instruct",
                        "attn_tp_size": 4,
                        "num_speculative_tokens": 2,
                        "spec_verify_request_count": 1,
                        "latency_ms": 1.0,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    write_external_qualified_receipt(
        profile,
        artifact_kind="proposer_profile",
        vllm_version_label="v0.10.2",
        device_sku="h100",
    )
    config = _roofline_config(
        tmp_path,
        monkeypatch,
        MOE_SPEC_DECODE,
        {
            "--speculative_decoding_config_method": "qwen3_next_mtp",
            "--speculative_decoding_config_mtp_n_predict": "2",
            "--speculative_decoding_config_mtp_num_layers": "1",
            "--speculative_decoding_config_decode_draft_proposer_latency_profile_file": str(profile),
        },
    )

    with pytest.raises(ValueError, match="decode_draft_proposer_latency_profile_file"):
        validate_roofline_run(config, config.get_clusters())


@pytest.mark.parametrize(
    ("config_field", "transfer_type", "named_setting"),
    (
        ("kv_cache_transfer_config", KVCacheTransferType.MEASURED,
         "kv_cache_transfer_config type=measured"),
        ("m2n_transfer_config", M2NTransferType.EMPIRICAL, "m2n_transfer_config type=empirical"),
    ),
)
def test_start_up_check_rejects_a_transfer_type_outside_its_table(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config_field: str,
    transfer_type,
    named_setting: str,
) -> None:
    # No command line reaches these two states today: vLLM v0.10.2 has no measured KV
    # transfer, and the M2N transfer has one config type.
    config = _roofline_config(tmp_path, monkeypatch, MOE_PDAF)
    setattr(config, config_field, SimpleNamespace(get_type=lambda: transfer_type))

    with pytest.raises(ValueError, match=named_setting):
        validate_roofline_run(config, config.get_clusters())


def test_role_calibration_scale_is_rejected_with_the_roofline_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    role_scale = "prefill_execution_time_predictor_config_attn_decode_calibration_scale"

    with pytest.raises(ValueError, match=role_scale):
        _roofline_config(
            tmp_path, monkeypatch, MOE_PDD, {f"--cluster_config_{role_scale}": "1.1"}
        ).get_clusters()


def test_simulator_rejects_a_roofline_run_before_it_builds_a_cluster(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _roofline_config(
        tmp_path, monkeypatch, DENSE_CO_LOCATION, {"--cc_backend_config_type": "vidur"}
    )
    cluster = Mock()
    monkeypatch.setattr(simulator_module, "Cluster", cluster)

    with pytest.raises(ValueError, match="cc_backend_config type of the MONOLITHIC cluster=vidur"):
        Simulator(config)

    cluster.assert_not_called()


def _trap_measured_cc_reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    import builtins
    import os
    from frontier.cc_backend.backends import measured_cc_backend as measured_cc_module

    calls: list[str] = []
    real_open = builtins.open
    profiling_root = os.path.abspath(str(REPO_ROOT / "data/profiling"))

    def fail_measured_init(*args, **kwargs):
        calls.append("MeasuredCCBackend.__init__")
        raise AssertionError("MeasuredCCBackend must not be constructed")

    def trap_open(file, *args, **kwargs):
        if isinstance(file, (str, bytes, os.PathLike)):
            resolved = os.path.abspath(os.fsdecode(file))
            if (
                resolved == profiling_root
                or resolved.startswith(profiling_root + os.sep)
                or resolved.endswith(os.sep + "summary.csv")
            ):
                calls.append(f"open:{resolved}")
                raise AssertionError(f"Measured table must not be opened: {resolved}")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(measured_cc_module.MeasuredCCBackend, "__init__", fail_measured_init)
    monkeypatch.setattr(builtins, "open", trap_open)
    return calls


def test_start_up_check_allows_collective_sim_htsim_without_measured_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _trap_measured_cc_reads(monkeypatch)
    config = _roofline_config(
        tmp_path,
        monkeypatch,
        DENSE_CO_LOCATION,
        {
            "--cc_backend_config_type": "collective_sim",
            "--collective_sim_cc_backend_config_single_server_price_source": "htsim",
        },
    )

    validate_roofline_run(config, config.get_clusters())
    assert calls == []


def test_start_up_check_rejects_collective_sim_measured_single_cluster(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _trap_measured_cc_reads(monkeypatch)
    cluster = Mock()
    monkeypatch.setattr(simulator_module, "Cluster", cluster)
    config = _roofline_config(
        tmp_path,
        monkeypatch,
        DENSE_CO_LOCATION,
        {
            "--cc_backend_config_type": "collective_sim",
            "--collective_sim_cc_backend_config_single_server_price_source": "measured",
        },
    )

    with pytest.raises(
        ValueError,
        match="collective_sim_cc_backend_config single_server_price_source of the MONOLITHIC cluster=measured",
    ):
        validate_roofline_run(config, config.get_clusters())

    with pytest.raises(
        ValueError,
        match="collective_sim_cc_backend_config single_server_price_source of the MONOLITHIC cluster=measured",
    ):
        Simulator(config)

    cluster.assert_not_called()
    assert calls == []


def test_start_up_check_rejects_collective_sim_measured_role_override_in_multi_cluster(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace as dc_replace
    from frontier.cc_backend.cc_backend_config import CollectiveSimCCBackendConfig

    calls = _trap_measured_cc_reads(monkeypatch)
    config = _roofline_config(
        tmp_path,
        monkeypatch,
        MOE_PDD,
        {
            "--cc_backend_config_type": "analytical",
            "--cluster_config_decode_cc_backend_config_type": "collective_sim",
        },
    )
    cluster_configs = config.get_clusters()
    decode_cc = cluster_configs[ClusterType.DECODE].cc_backend_config
    assert isinstance(decode_cc, CollectiveSimCCBackendConfig)
    cluster_configs[ClusterType.DECODE] = dc_replace(
        cluster_configs[ClusterType.DECODE],
        cc_backend_config=dc_replace(decode_cc, single_server_price_source="measured"),
    )

    with pytest.raises(
        ValueError,
        match="collective_sim_cc_backend_config single_server_price_source of the DECODE cluster=measured",
    ):
        validate_roofline_run(config, cluster_configs)

    assert calls == []


def test_simulator_builds_no_model_manager_for_a_roofline_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class PredictorConstructionReached(Exception):
        pass

    config = _roofline_config(tmp_path, monkeypatch, MOE_PDD)
    model_manager = Mock()
    monkeypatch.setattr(simulator_module, "ExecutionTimePredictionModelManager", model_manager)
    monkeypatch.setattr(
        ExecutionTimePredictorRegistry, "get", Mock(side_effect=PredictorConstructionReached)
    )

    with pytest.raises(PredictorConstructionReached):
        Simulator(config)

    model_manager.assert_not_called()


@pytest.mark.parametrize(
    ('device', 'message'),
    [('h800', 'H800 has no peak arithmetic rate for precision FP16'),
     ('rtx_pro_6000', 'RTX_PRO_6000 has no peak arithmetic rate for precision FP16')],
)
def test_missing_device_rate_stops_predictor_construction(tmp_path, monkeypatch, device, message):
    config = _roofline_config(tmp_path, monkeypatch, DENSE_CO_LOCATION, {'--replica_config_device': device})
    with pytest.raises(ValueError, match=message):
        Simulator(config)


def test_unverified_quantized_experts_stop_predictor_construction(tmp_path, monkeypatch):
    from frontier.config.model_config import QuantizationConfig

    config = _roofline_config(tmp_path, monkeypatch, MOE_CO_LOCATION, {'--replica_config_device': 'h200'})
    config.cluster_config.replica_config.model_config.quantization_config = QuantizationConfig(
        quant_method='fp8', activation_scheme='static',
    )
    with pytest.raises(ValueError, match="FP8 product with activation_scheme='static'"):
        Simulator(config)


def test_missing_operator_stops_predictor_construction(tmp_path, monkeypatch):
    from frontier.operator_work.roofline.operators import ROOFLINE_OPERATORS

    monkeypatch.delitem(ROOFLINE_OPERATORS, 'mlp_act')
    config = _roofline_config(tmp_path, monkeypatch, DENSE_CO_LOCATION)
    with pytest.raises(ValueError, match="'mlp_act' has no roofline work model"):
        Simulator(config)


@pytest.mark.parametrize(('method', 'tp'), [('qwen3_next_mtp', 1), ('qwen3_moe_mtp', 4)])
def test_embedded_mtp_linear_times_use_measured_tp_rule(tmp_path, monkeypatch, method, tp):
    from frontier.config import get_quantization_manager
    from frontier.operator_work.roofline.dimensions import OperatorDimensions
    from frontier.operator_work.roofline.operators import roofline_work
    from frontier.operator_work.roofline.work import roofline_time_ms
    from frontier.spec_decode.mtp_registry import get_target_embedded_mtp_runtime_policy

    config = _roofline_config(tmp_path, monkeypatch, MOE_SPEC_DECODE, {
        '--speculative_decoding_config_method': method,
        '--speculative_decoding_config_mtp_n_predict': '2',
        '--speculative_decoding_config_mtp_num_layers': '1',
        '--replica_config_attn_tensor_parallel_size': str(tp),
        '--replica_config_moe_tensor_parallel_size': str(tp),
        '--replica_config_moe_expert_parallel_size': '1',
    })
    role = ClusterType.MONOLITHIC
    predictor = Simulator(config)._predictors[role]
    policy = get_target_embedded_mtp_runtime_policy(method)
    for name in (policy['fusion_op_name'], policy['lm_head_op_name']):
        assert predictor._get_linear_op_tp_key(name) == tp
        dimensions = OperatorDimensions(predictor._model_config, tp, get_quantization_manager().get_precision(name, role))
        expected = roofline_time_ms(roofline_work(name, dimensions, 3), predictor._replica_config.device_config)
        assert predictor._get_named_linear_op_execution_time(op_name=name, num_tokens=3) == expected


def test_moe_predictor_prices_one_domain_chunk_and_rejects_the_next_token(tmp_path, monkeypatch):
    from frontier.entities import Batch, Request

    config = _roofline_config(tmp_path, monkeypatch, MOE_CO_LOCATION, {
        '--replica_config_attn_tensor_parallel_size': '1', '--replica_config_moe_tensor_parallel_size': '1',
        '--replica_config_moe_expert_parallel_size': '1',
    })
    role = ClusterType.MONOLITHIC
    sim = Simulator(config)
    predictor = sim._predictors[role]
    replica_id = next(iter(sim._clusters[role].replicas))

    def price(tokens):
        batch = Batch(replica_id, [Request(0, tokens, 2)], [tokens], is_moe=True)
        return predictor.predict_moe_layer_time(batch, 0, role)

    assert price(32768).moe_grouped_gemm_time > 0
    with pytest.raises(ValueError, match=r'moe_(?:shuffling|grouped_gemm).*32768 tokens; the EP domain has 32769 tokens'):
        price(32769)


def test_dense_stage_prices_batch_at_operator_precision_and_excludes_measured_host_time(tmp_path, monkeypatch):
    from frontier.config import get_quantization_manager
    from frontier.config.model_config import QuantizationConfig
    from frontier.config.precision_type import PrecisionType
    from frontier.entities import Batch, Request
    from frontier.operator_work.attention import KVCacheSaveWork, attention_work_of_batch
    from frontier.operator_work.roofline.dimensions import OperatorDimensions
    from frontier.operator_work.roofline.operators import roofline_work
    from frontier.operator_work.roofline.work import RooflineSettings, roofline_time_ms

    config = _roofline_config(tmp_path, monkeypatch, DENSE_CO_LOCATION, {
        '--replica_config_device': 'h200', '--replica_config_model_name': 'llama2_7b_dense_example',
        '--replica_config_num_pipeline_stages': '2', '--roofline_execution_time_predictor_config_kernel_launch_time_ms': '0.003',
        '--roofline_execution_time_predictor_config_compute_efficiency': '0.5',
        '--roofline_execution_time_predictor_config_memory_efficiency': '0.75',
    })
    config.cluster_config.replica_config.model_config.quantization_config = QuantizationConfig(
        quant_method='fp8', activation_scheme='dynamic',
    )
    role = ClusterType.MONOLITHIC
    sim = Simulator(config)
    predictor = sim._predictors[role]
    batch = Batch(next(iter(sim._clusters[role].replicas)), [Request(0, 8, 2)], [8], is_moe=False)
    stage = predictor.predict_stage_execution_time(batch, 0, role)
    model, device = predictor._model_config, predictor._replica_config.device_config
    assert get_quantization_manager().get_precision('mlp_up_proj', role) is PrecisionType.FP8
    for name, counts, actual in (
        ('mlp_up_proj', 8, stage.mlp_layer_up_proj_execution_time),
        ('attn_pre_proj', 8, stage.attention_pre_proj_time),
        ('attn_kv_cache_save', KVCacheSaveWork(8, 1, 0), stage.attention_kv_cache_save_execution_time),
        ('attn_prefill', attention_work_of_batch(batch), stage.attention_prefill_execution_time),
    ):
        dimensions = OperatorDimensions(model, 2, get_quantization_manager().get_precision(name, role))
        expected = roofline_time_ms(roofline_work(name, dimensions, counts), device, RooflineSettings(0.003, 0.5, 0.75))
        assert actual == expected, name
    assert stage.pipeline_parallel_communication_time > 0
    assert stage.pp_stage_boundary_handoff_time == stage.pp_receiver_head_runtime_time == 0
    assert stage.pp_producer_send_path_runtime_time == stage.pp_prefill_consumer_active_runtime_time == 0
    assert stage.schedule_time == stage.sampler_e2e_time == stage.prepare_inputs_e2e_time == 0
    assert stage.forward_launch_time == stage.process_model_outputs_time == stage.ray_comm_time == 0
    assert predictor._kernel_gap_ms is None


def test_cache_extract_is_priced_at_the_precision_of_the_cache_save(tmp_path, monkeypatch):
    from frontier.attention.families import DENSE_ATTENTION_KV_CACHE_EXTRACT
    from frontier.operator_work.roofline.dimensions import OperatorDimensions
    from frontier.operator_work.roofline.operators import roofline_work
    from frontier.operator_work.roofline.work import roofline_time_ms

    assert DENSE_ATTENTION_KV_CACHE_EXTRACT.precision_name() == 'attn_kv_cache_save'
    predictor = Simulator(_roofline_config(tmp_path, monkeypatch, MOE_PDD))._predictors[ClusterType.PREFILL]
    replica = predictor._replica_config
    dimensions = OperatorDimensions(
        predictor._model_config, replica.attn_tensor_parallel_size,
        get_quantization_manager().get_precision('attn_kv_cache_save', ClusterType.PREFILL),
    )
    expected = roofline_time_ms(roofline_work('attn_kv_cache_extract', dimensions, 8), replica.device_config)
    assert predictor._operator_costs.time_ms('attn_kv_cache_extract', 8) == expected > 0


def test_gdn_layer_times_are_the_roofline_times_of_its_three_scopes(tmp_path, monkeypatch):
    from frontier.attention.gdn.features import GDNBatchFeatures
    from frontier.config.precision_type import PrecisionType
    from frontier.entities import Batch, Request
    from frontier.operator_work.roofline.dimensions import OperatorDimensions
    from frontier.operator_work.roofline.operators import roofline_work
    from frontier.operator_work.roofline.work import roofline_time_ms

    role = ClusterType.MONOLITHIC
    sim = Simulator(_roofline_config(tmp_path, monkeypatch, MOE_CO_LOCATION, GDN_MODEL))
    predictor = sim._predictors[role]
    replica = predictor._replica_config
    batch = Batch(next(iter(sim._clusters[role].replicas)), [Request(0, 8, 2)], [8], is_moe=True)
    features = GDNBatchFeatures.from_batch(batch)

    def expected(name):
        dimensions = OperatorDimensions(
            predictor._model_config,
            replica.attn_tensor_parallel_size,
            get_quantization_manager().get_precision(name, role),
        )
        return roofline_time_ms(roofline_work(name, dimensions, features), replica.device_config)

    layer = predictor._gdn_predictor.predict_attention_time(batch, norm_time_ms=0.25)

    assert features.phase == "prefill"
    assert layer.attention_layer_pre_proj_execution_time == expected("gdn_input_projections") > 0
    assert layer.attention_prefill_execution_time == expected("gdn_core_prefill") > 0
    assert layer.attention_layer_post_proj_execution_time == expected("gdn_output_projection") > 0
    assert layer.attention_decode_execution_time == 0
    assert layer.attn_norm_time == 0.25
    # The FP4 experts and the single-precision recurrence add no rate the device lacks.
    assert get_quantization_manager().get_precision("moe_grouped_gemm", role) is PrecisionType.FP4
    assert predictor.predict_stage_execution_time(batch, 0, role).total_time > 0


def test_deepseek_v4_passes_the_start_up_check(tmp_path, monkeypatch):
    config = _roofline_config(tmp_path, monkeypatch, MOE_CO_LOCATION, DSV4_MODEL)

    validate_roofline_run(config, config.get_clusters())


def test_step5_passes_the_start_up_check(tmp_path, monkeypatch):
    config = _roofline_config(tmp_path, monkeypatch, MOE_PDD, STEP5_MODEL, STEP5_SWITCHES)

    validate_roofline_run(config, config.get_clusters())


def test_start_up_check_rejects_routing_from_measured_expert_rows(tmp_path, monkeypatch):
    config = _roofline_config(
        tmp_path,
        monkeypatch,
        MOE_PDD,
        {**STEP5_MODEL, "--replica_config_moe_routing_distribution_type": "position_cyclic"},
        STEP5_SWITCHES,
    )

    with pytest.raises(
        ValueError, match="moe_routing_distribution_type=position_cyclic on the PREFILL cluster"
    ):
        validate_roofline_run(config, config.get_clusters())


@pytest.mark.parametrize("compute_efficiency", [1.0, 0.01], ids=["memory", "arithmetic"])
def test_step5_routed_layers_price_the_same_lane_at_their_expert_precision(tmp_path, monkeypatch, compute_efficiency):
    from frontier.config.precision_type import PrecisionType
    from frontier.entities import Batch, Request
    from frontier.moe_ep_workload import materialize_balanced_ep_workload
    from frontier.operator_work.grouped_gemm import lane_routed_rows_of_ep_lane
    from frontier.operator_work.roofline.dimensions import OperatorDimensions
    from frontier.operator_work.roofline.operators import roofline_work
    from frontier.operator_work.roofline.work import RooflineSettings, roofline_time_ms

    settings = RooflineSettings(kernel_launch_time_ms=0.01, compute_efficiency=compute_efficiency)
    config = _roofline_config(tmp_path, monkeypatch, MOE_PDD, {
        **STEP5_MODEL,
        "--roofline_execution_time_predictor_config_compute_efficiency": str(compute_efficiency),
        "--roofline_execution_time_predictor_config_kernel_launch_time_ms": str(settings.kernel_launch_time_ms),
    }, STEP5_SWITCHES)
    role = ClusterType.PREFILL
    sim = Simulator(config)
    predictor = sim._predictors[role]
    replica = predictor._replica_config
    tokens = 2048
    batch = Batch(next(iter(sim._clusters[role].replicas)), [Request(0, tokens, 4)], [tokens], is_moe=True)
    lane = materialize_balanced_ep_workload(
        routing_token_count=tokens, router_topk=replica.router_topk, total_expert_num=replica.total_expert_num,
        moe_expert_parallel_size=replica.moe_expert_parallel_size,
    ).lane(0)
    expected_ms = {}
    for precision, kernels in ((PrecisionType.FP8, 6), (PrecisionType.BF16, 4)):
        dimensions = OperatorDimensions(replica.model_config, replica.moe_tensor_parallel_size, precision)
        work = roofline_work("moe_grouped_gemm", dimensions, lane_routed_rows_of_ep_lane(lane))
        assert work.arithmetic_precision is precision and work.launched_kernels == kernels
        expected_ms[precision] = roofline_time_ms(work, replica.device_config, settings)
    assert expected_ms[PrecisionType.FP8] != expected_ms[PrecisionType.BF16]
    for layer in (3, 88, 89, 90, 87):
        times = predictor.predict_moe_layer_time(batch, layer, role, lane_workload=lane)
        assert times.moe_grouped_gemm_time == expected_ms[PrecisionType.FP8 if layer < 88 else PrecisionType.BF16]


def test_step5_layer_is_priced_scope_by_scope_from_its_metadata(tmp_path, monkeypatch):
    from frontier.attention.families import STEP5_ATTENTION_FAMILY
    from frontier.entities import Batch, Request
    from frontier.execution_time_predictor.step5_cost import step5_layer_metadata
    from frontier.operator_work.roofline.dimensions import OperatorDimensions
    from frontier.operator_work.roofline.operators import roofline_work
    from frontier.operator_work.roofline.step5_attention import Step5AttentionWork
    from frontier.operator_work.roofline.work import roofline_time_ms
    from frontier.scheduler.utils.forward_start_agreement import ForwardStartDescriptor

    role = ClusterType.PREFILL
    sim = Simulator(_roofline_config(tmp_path, monkeypatch, MOE_PDD, STEP5_MODEL, STEP5_SWITCHES))
    predictor = sim._predictors[role]
    replica_id = next(iter(sim._clusters[role].replicas))
    batch = Batch(replica_id, [Request(0, 2048, 4)], [2048], is_moe=True)
    # The attention lanes of a replica agree on one forward start before a layer is priced.
    batch.forward_start_descriptor = ForwardStartDescriptor(
        group_id=0, graph_mode="NONE", num_tokens=2048, num_reqs=None,
        uniform_token_count=None, max_query_len=2048,
    )
    workload = predictor._step5_attention_workload(batch)
    device = predictor._replica_config.device_config

    for layer_id, variant in ((0, "swa"), (3, "sparse_gqa")):
        metadata = step5_layer_metadata(predictor, layer_id)
        assert metadata.attention_spec.variant_id == variant
        times = predictor._predict_step5_attention_time(batch, layer_id).operator_times.op_times
        scopes = dict(metadata.attention_scopes(workload))
        for operator in STEP5_ATTENTION_FAMILY.e2e_trace_ops():
            if operator.name not in scopes:
                assert times[operator.name] == 0.0, (variant, operator.name)
                continue
            dimensions = OperatorDimensions(
                predictor._model_config, 8, get_quantization_manager().get_precision(operator.name, role)
            )
            counts = Step5AttentionWork(metadata, workload, operator.name, scopes[operator.name])
            expected = roofline_time_ms(roofline_work(operator.name, dimensions, counts), device)
            assert times[operator.name] == expected > 0, (variant, operator.name)
    assert predictor.predict_stage_execution_time(batch, 0, role).total_time > 0


def test_dsv4_attention_scopes_are_priced_at_the_compression_ratio_of_the_layer_variant(
    tmp_path, monkeypatch
):
    from frontier.attention.dsv4_features import build_dsv4_features
    from frontier.operator_work.roofline.deepseek_v4_attention import DeepSeekV4AttentionWork
    from frontier.operator_work.roofline.dimensions import OperatorDimensions
    from frontier.operator_work.roofline.operators import roofline_work
    from frontier.operator_work.roofline.work import roofline_time_ms

    role = ClusterType.MONOLITHIC
    predictor = Simulator(_roofline_config(tmp_path, monkeypatch, MOE_CO_LOCATION, DSV4_MODEL))._predictors[role]
    model, costs = predictor._model_config, predictor._operator_costs
    ratios = {
        layer.variant_id: max(1, model.compress_ratios[layer.global_layer_id])
        for layer in model.get_layer_attention_specs()
    }
    assert sorted(ratios.values()) == [1, 4, 128]

    for variant, ratio in ratios.items():
        features = build_dsv4_features(
            [100], [300], [False], variant=variant, compress_ratio=ratio,
            sliding_window=model.sliding_window, index_topk=model.index_topk, padded_rows=104,
        )
        scopes = ("dsv4_fused_qkv_projection", "dsv4_sparse_attention", "dsv4_output_projection")
        times = costs.dsv4_attention_times(
            features, variant=variant, graph_runtime_mode="none", plans_tile_schedule=True, scopes=scopes
        )
        for scope in scopes:
            dimensions = OperatorDimensions(
                model, 1 if scope == "dsv4_fused_qkv_projection" else 8,
                get_quantization_manager().get_precision(scope, role),
            )
            expected = roofline_time_ms(
                roofline_work(scope, dimensions, DeepSeekV4AttentionWork(features, ratio)),
                predictor._replica_config.device_config,
            )
            assert times.cost_ms[scope] == expected > 0, (variant, scope)
        assert times.gap_ms == dict.fromkeys(scopes, 0.0)


def test_dsv4_hooks_outside_attention_return_roofline_times_without_a_kernel_count(tmp_path, monkeypatch):
    from frontier.operator_work.grouped_gemm import LaneRoutedRows
    from frontier.operator_work.roofline.operators import roofline_work
    from frontier.operator_work.roofline.precisions import OperatorPrecisions
    from frontier.operator_work.roofline.work import RooflineSettings, roofline_time_ms

    role = ClusterType.MONOLITHIC
    predictor = Simulator(_roofline_config(tmp_path, monkeypatch, MOE_CO_LOCATION, DSV4_MODEL))._predictors[role]
    model, costs = predictor._model_config, predictor._operator_costs
    device = predictor._replica_config.device_config
    precisions = OperatorPrecisions(model, get_quantization_manager(), role)

    def expected(name, tp, counts):
        return roofline_time_ms(roofline_work(name, precisions.dimensions(name, tp), counts), device)

    stream_scope = costs.dsv4_operator("dsv4_mhc_first_pre", 16, 1)
    assert stream_scope.time_ms == expected("dsv4_mhc_first_pre", 1, 16) > 0
    assert stream_scope.kernel_count is None
    assert costs.dsv4_operator("dsv4_lm_head", 4, 8).time_ms == expected("dsv4_lm_head", 8, 4) > 0
    assert costs.dsv4_gate("moe_gating_linear", 16).time_ms == expected("moe_gating_linear", 1, 16) > 0

    # One of 32 EP lanes: 16 tokens with 6 experts each in the domain, 3 routed rows on 2 local experts.
    lane = SimpleNamespace(
        moe_expert_parallel_size=32, global_token_counts=[96], routed_token_count=3,
        local_token_counts=[2, 1, 0, 0, 0, 0, 0, 0],
    )
    rows = LaneRoutedRows(
        expert_parallel_size=32, domain_routed_rows=96, local_routed_rows=3, active_local_experts=2
    )
    assert costs.dsv4_grouped_gemm(lane).time_ms == (
        expected("moe_shuffling", 1, rows) + expected("moe_grouped_gemm", 1, rows)
    )

    launch_time = RooflineSettings().kernel_launch_time_ms
    assert costs.dsv4_engine_step("dsv4_logits_gather", None).time_ms == launch_time
    assert costs.dsv4_block_table_writes(None).time_ms == launch_time
    assert costs.dsv4_multi_stream_threshold() == 1024
