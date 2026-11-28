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
from frontier.config import RooflineExecutionTimePredictorConfig, SimulationConfig, global_vars
from frontier.execution_time_predictor.execution_time_predictor_registry import (
    ExecutionTimePredictorRegistry,
)
from frontier.execution_time_predictor.roofline_execution_time_predictor import (
    validate_roofline_run,
)
from frontier.simulator import Simulator
from frontier.types import ClusterType, KVCacheTransferType, M2NTransferType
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


GDN_MODEL = {
    "--replica_config_model_name": "Qwen3.8-2.4T-A95B-Quark-MXFP4",
    "--replica_config_attn_tensor_parallel_size": "2",
    "--replica_config_moe_tensor_parallel_size": "2",
    "--replica_config_moe_expert_parallel_size": "1",
}


@pytest.mark.parametrize(
    ("relative_script", "settings", "named_setting"),
    (
        (DENSE_CO_LOCATION, {"--cc_backend_config_type": "vidur"},
         "cc_backend_config type of the MONOLITHIC cluster=vidur"),
        (MOE_PDD, {"--cluster_config_decode_cc_backend_config_type": "measured"},
         "cc_backend_config type of the DECODE cluster=measured"),
        (DENSE_CO_LOCATION, {"--vllm_version": "v0.28.0"}, "vllm_version=v0.28.0"),
        (MOE_CO_LOCATION, GDN_MODEL, "gated delta network layers"),
        (MOE_CO_LOCATION, {"--replica_config_model_name": "stepfun-ai/Step-5-Preview"},
         "operator family step5_attention"),
        (MOE_CO_LOCATION, {"--replica_config_model_name": "deepseek-ai/DeepSeek-V4-Flash"},
         "operator family deepseek_v4_attention"),
        (MOE_SPEC_DECODE, {"--speculative_decoding_config_method": "ngram"},
         "speculative_decoding_config method=ngram"),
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
