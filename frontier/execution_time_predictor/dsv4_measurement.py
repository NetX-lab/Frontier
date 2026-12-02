"""Measurement and host-time contract of the DeepSeek-V4 operator route."""

from pathlib import Path

from frontier.attention.model_binding import resolve_runtime_attention_family
from frontier.attention.families import DEEPSEEK_V4_ATTENTION_FAMILY
from frontier.attention.deepseek_v4 import DeepSeekV4CoverageError
from frontier.execution_time_predictor.measurement_input_paths import resolve_measurement_input_paths
from frontier.types import MeasurementType


def dsv4_measurement_type(model_config):
    """V4 uses kernel-only tables in every role and runtime graph mode."""
    if resolve_runtime_attention_family(model_config) is DEEPSEEK_V4_ATTENTION_FAMILY:
        return MeasurementType.KERNEL_ONLY
    return None


def validate_dsv4_host_time(
    config, replica_config, *, cluster_type=None, overrides=None,
    vllm_version=None, vllm_spec=None,
):
    if config.skip_cpu_overhead_modeling or config.enable_dummy_mode:
        return
    if dsv4_measurement_type(replica_config.model_config) is None:
        return
    paths = {
        resolve_measurement_input_paths(
            config, family, device=replica_config.device,
            model=replica_config.model_config.get_name(), network_device=replica_config.network_device,
            cluster_type=cluster_type, overrides=overrides,
            vllm_version=vllm_version,
            vllm_spec=(
                vllm_spec
                if vllm_spec is not None
                else getattr(config, "_vllm_spec", None)
                or getattr(replica_config, "_vllm_spec", None)
            ),
        ).cpu_overhead
        for family in (MeasurementType.CUDA_EVENT, MeasurementType.KERNEL_ONLY)
    }
    present = sorted(path for path in paths if path and Path(path).exists())
    if present:
        raise DeepSeekV4CoverageError(
            f"V4 host time is the explicit zero, but CPU overhead tables exist at {present}. "
            "Pass --random_forrest_execution_time_predictor_config_skip_cpu_overhead_modeling "
            "to ignore them."
        )
