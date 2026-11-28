"""The roofline predictor type: operator times from device peak rates, without profiling tables."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Collection, Mapping

from frontier.operator_work.roofline.operators import FAMILIES_WITHOUT_ROOFLINE_WORK
from frontier.operator_work.roofline.work import RooflineSettings
from frontier.spec_decode.mtp_registry import is_target_embedded_mtp_method
from frontier.types import CCBackendType, ClusterType, KVCacheTransferType, M2NTransferType

if TYPE_CHECKING:
    from frontier.config import (
        ClusterConfig,
        RooflineExecutionTimePredictorConfig,
        SimulationConfig,
    )

# The types of each other timing model that read no measured table. A type added
# later stays rejected in a roofline run until it is entered here.
_COMMUNICATION_BACKEND_TYPES = (
    CCBackendType.ANALYTICAL,
    CCBackendType.ASTRA_SIM_ANALYTICAL,
    CCBackendType.COLLECTIVE_SIM,
)
_KV_CACHE_TRANSFER_TYPES = (KVCacheTransferType.ANALYTICAL,)
_M2N_TRANSFER_TYPES = (M2NTransferType.ANALYTICAL,)
# The vLLM versions whose launched kernels the roofline work functions follow.
_VLLM_VERSIONS = ("v0.10.2",)


def roofline_settings(predictor_config: RooflineExecutionTimePredictorConfig) -> RooflineSettings:
    return RooflineSettings(
        kernel_launch_time_ms=predictor_config.kernel_launch_time_ms,
        compute_efficiency=predictor_config.compute_efficiency,
        memory_efficiency=predictor_config.memory_efficiency,
    )


def _require_allowed(setting: str, selected: Any, allowed: Collection[Any]) -> None:
    if selected not in allowed:
        raise ValueError(
            f"{setting}={selected} is not available with execution_time_predictor_config "
            f"type roofline; allowed: {', '.join(str(value) for value in allowed)}"
        )


def validate_roofline_run(
    simulation_config: SimulationConfig,
    cluster_configs: Mapping[ClusterType, ClusterConfig],
) -> None:
    """Stop a roofline run that selects measured timing or work without a roofline model.

    Reads configuration only, so it runs before any part of the run is built.
    All clusters share one model config.
    """
    # Building the settings rejects a term outside its range.
    roofline_settings(simulation_config.cluster_config.execution_time_predictor_config)
    for cluster_type, cluster_config in cluster_configs.items():
        _require_allowed(
            f"cc_backend_config type of the {cluster_type.name} cluster",
            cluster_config.cc_backend_config.get_type(),
            _COMMUNICATION_BACKEND_TYPES,
        )
        speculative_decoding = cluster_config.replica_config.speculative_decoding_config
        if not speculative_decoding.enabled:
            continue
        if not is_target_embedded_mtp_method(speculative_decoding.method):
            raise ValueError(
                f"speculative_decoding_config method={speculative_decoding.method} has no roofline "
                f"work model; a roofline run prices only multi-token-prediction heads embedded in "
                f"the target model"
            )
        if speculative_decoding.decode_draft_proposer_latency_profile_file:
            raise ValueError(
                "speculative_decoding_config decode_draft_proposer_latency_profile_file is a "
                "measured latency profile and cannot be set with execution_time_predictor_config "
                "type roofline"
            )

    model_config = next(iter(cluster_configs.values())).replica_config.model_config
    if model_config.get_num_gdn_layers() > 0:
        raise ValueError(
            f"Model {model_config.get_name()} has gated delta network layers, which have no "
            f"roofline work model"
        )
    for family_id in sorted({spec.family_id for spec in model_config.get_layer_attention_specs()}):
        if family_id in FAMILIES_WITHOUT_ROOFLINE_WORK:
            raise ValueError(
                f"Model {model_config.get_name()} uses operator family {family_id}, which has no "
                f"roofline work model: {FAMILIES_WITHOUT_ROOFLINE_WORK[family_id]}"
            )

    _require_allowed("vllm_version", simulation_config.vllm_version, _VLLM_VERSIONS)
    _require_allowed(
        "kv_cache_transfer_config type",
        simulation_config.kv_cache_transfer_config.get_type(),
        _KV_CACHE_TRANSFER_TYPES,
    )
    _require_allowed(
        "m2n_transfer_config type",
        simulation_config.m2n_transfer_config.get_type(),
        _M2N_TRANSFER_TYPES,
    )
