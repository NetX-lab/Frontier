"""Resolution of the settings the selected vLLM version decides.

A value the run gives is only checked against the selected version; an unset
setting takes the version's default where its component is active. A rejected
combination stops at the guard that owns it, never at a substituted value.
"""

import re
import sys

import pytest

from frontier.config import global_vars
from frontier.config.config import (
    ClusterConfig,
    MetricsConfig,
    ReplicaConfig,
    SimulationConfig,
    SpeculativeDecodingConfig,
    VllmV1SchedulerConfig,
)
from frontier.config.graph_policy import CAPTURE_SIZE_RULES
from frontier.config.kv_cache_transfer_config import AnalyticalKVCacheTransferConfig
from frontier.config.utils import dataclass_to_dict
from frontier.config.vllm_versions import (
    DEFAULT_VLLM_VERSION,
    VLLM_VERSIONS,
    profiling_data_dir,
    registered_variant,
    setting_values,
)
from frontier.scheduler.replica_scheduler.vllm_dp_busy_loop import DP_FINISH_CHECKS
from frontier.scheduler.utils.vllm_dp_load_balancer import PLACEMENT_RULES, VllmDPLoadBalancer

DENSE_MODEL = "llama2_7b_dense_example"
MOE_MODEL = "Qwen3-30B-A3B-tiny"
#: The versions that admit the settings v0.10.2 does not.
NEWER_VERSIONS = ["v0.28.0", "step-5-preview"]


@pytest.fixture(autouse=True)
def reset_simulation_globals():
    global_vars.reset_global_vars()
    yield
    global_vars.reset_global_vars()


def _co_location(tmp_path, *, replica=None, **changes):
    """The smallest co-location run, where the decode CUDA Graph mode is active."""
    return SimulationConfig(
        cluster_config=ClusterConfig(
            replica_config=replica or ReplicaConfig(model_name=DENSE_MODEL),
            replica_scheduler_config=VllmV1SchedulerConfig(),
        ),
        metrics_config=MetricsConfig(output_dir=str(tmp_path), write_metrics=False),
        **changes,
    )


def _pd_disaggregation(tmp_path, **changes):
    """The smallest sequential PDD run, where the KV connector is active."""
    return SimulationConfig(
        sys_arch="pd-disaggregation",
        enable_parallel_clusters=False,
        cluster_config=ClusterConfig(
            prefill_cluster_num_replicas=1,
            decode_cluster_num_replicas=1,
            replica_config=ReplicaConfig(model_name=DENSE_MODEL),
            replica_scheduler_config=VllmV1SchedulerConfig(),
        ),
        metrics_config=MetricsConfig(output_dir=str(tmp_path), write_metrics=False),
        **changes,
    )


def test_version_table_declares_one_shape_for_every_version():
    assert DEFAULT_VLLM_VERSION in VLLM_VERSIONS
    for label, version in VLLM_VERSIONS.items():
        assert version.label == label
        assert set(version.settings) == {
            "decode_cuda_graph_mode",
            "kv_connector",
            "moe_all2all_backend",
        }
        for setting in version.settings.values():
            assert setting.default in setting.allowed
        assert profiling_data_dir(label) == f"data/profiling/vllm/{label}"
    # A variant appears here once a component reads it, so this is the set of
    # components that select their behavior by version today.
    assert {
        component for version in VLLM_VERSIONS.values() for component in version.variants
    } == {"cudagraph_capture_sizes", "dp_finish_check", "dp_placement", "nixl_read_completion",
          "model_runner", "nixl_submission", "v2_row_rule"}
    registries = {
        "cudagraph_capture_sizes": CAPTURE_SIZE_RULES,
        "dp_finish_check": DP_FINISH_CHECKS,
        "dp_placement": PLACEMENT_RULES,
    }
    for component, registry in registries.items():
        # A variant is named after its behavior, never after a version.
        assert not set(registry) & set(VLLM_VERSIONS)
        for version in VLLM_VERSIONS.values():
            assert version.variants[component] in registry
    assert setting_values("decode_cuda_graph_mode") == (
        "none",
        "full_decode_only",
        "piecewise",
        "full_and_piecewise",
    )


def test_unknown_version_names_the_known_versions(tmp_path):
    with pytest.raises(ValueError, match=re.escape(
        "vllm_version='v0.42.0' is not a known version; known versions: "
        "v0.10.2, v0.28.0, step-5-preview."
    )):
        _co_location(tmp_path, vllm_version="v0.42.0")


@pytest.mark.parametrize("build", [_co_location, _pd_disaggregation])
def test_default_version_keeps_the_decode_mode_off(tmp_path, build):
    config = build(tmp_path)
    assert config.vllm_version == "v0.10.2"
    assert config.decode_cuda_graph_mode == "none"
    assert global_vars.get_vllm_version() == "v0.10.2"


@pytest.mark.parametrize("vllm_version", NEWER_VERSIONS)
@pytest.mark.parametrize("build", [_co_location, _pd_disaggregation])
def test_newer_version_resolves_the_engine_decode_mode(tmp_path, build, vllm_version):
    config = build(tmp_path, vllm_version=vllm_version)
    assert config.decode_cuda_graph_mode == "full_and_piecewise"
    assert global_vars.get_vllm_version() == vllm_version


@pytest.mark.parametrize("vllm_version,mode", [
    ("v0.10.2", "none"),
    ("v0.10.2", "full_decode_only"),
    ("v0.10.2", "piecewise"),
    ("v0.28.0", "none"),
    ("step-5-preview", "piecewise"),
    ("step-5-preview", "full_and_piecewise"),
])
def test_explicit_decode_mode_is_kept(tmp_path, vllm_version, mode):
    config = _co_location(tmp_path, vllm_version=vllm_version, decode_cuda_graph_mode=mode)
    assert config.decode_cuda_graph_mode == mode


def test_decode_mode_outside_the_version_stops(tmp_path):
    with pytest.raises(ValueError, match=re.escape(
        "decode_cuda_graph_mode='full_and_piecewise' is not available in vLLM "
        "v0.10.2; allowed: 'none', 'full_decode_only', 'piecewise'."
    )):
        _co_location(tmp_path, decode_cuda_graph_mode="full_and_piecewise")


@pytest.mark.parametrize("vllm_version", list(VLLM_VERSIONS))
@pytest.mark.parametrize("use_cuda_graph", [False, True])
def test_architecture_without_decode_graphs_leaves_the_mode_off(vllm_version, use_cuda_graph):
    """PD-AF captures its steps through use_cuda_graph and keeps the mode off."""
    config = object.__new__(SimulationConfig)
    config.vllm_version = vllm_version
    config.decode_cuda_graph_mode = None
    config.sys_arch = "pd-af-disaggregation"
    config.use_cuda_graph = use_cuda_graph

    assert config._resolve_decode_cuda_graph_mode() == "none"


def test_nixl_needs_a_version_that_has_it(tmp_path):
    with pytest.raises(ValueError, match=re.escape(
        "kv_connector='nixl' is not available in vLLM v0.10.2; "
        "allowed: 'none', 'p2p_nccl'."
    )):
        _pd_disaggregation(
            tmp_path,
            kv_cache_transfer_config=AnalyticalKVCacheTransferConfig(kv_connector="nixl"),
        )


@pytest.mark.parametrize("vllm_version", NEWER_VERSIONS)
def test_newer_version_admits_nixl_and_reports_its_reads_at_engine_steps(tmp_path, vllm_version):
    config = _pd_disaggregation(
        tmp_path,
        vllm_version=vllm_version,
        kv_cache_transfer_config=AnalyticalKVCacheTransferConfig(kv_connector="nixl"),
    )
    assert config.kv_cache_transfer_config.kv_connector == "nixl"
    assert global_vars.get_kv_connector() == "nixl"
    assert global_vars.get_vllm_variant("nixl_read_completion") == "engine_step"


@pytest.mark.parametrize("vllm_version", list(VLLM_VERSIONS))
def test_connector_and_transfer_type_are_not_rewritten(tmp_path, vllm_version):
    config = _pd_disaggregation(
        tmp_path,
        vllm_version=vllm_version,
        kv_cache_transfer_config=AnalyticalKVCacheTransferConfig(kv_connector="p2p_nccl"),
    )
    assert config.kv_cache_transfer_config.kv_connector == "p2p_nccl"
    assert config.kv_cache_transfer_config.get_name() == "analytical"
    assert global_vars.get_kv_connector() == "p2p_nccl"


@pytest.mark.parametrize("vllm_version", list(VLLM_VERSIONS))
def test_connector_outside_pdd_stops_at_the_architecture_guard(tmp_path, vllm_version):
    with pytest.raises(ValueError, match=re.escape(
        "kv_connector='p2p_nccl' prices the KV extract of PDD prefill steps; "
        "sys_arch='co-location' has none."
    )):
        _co_location(
            tmp_path,
            vllm_version=vllm_version,
            kv_cache_transfer_config=AnalyticalKVCacheTransferConfig(kv_connector="p2p_nccl"),
        )


def test_moe_all2all_backend_needs_a_version_that_has_it(tmp_path):
    with pytest.raises(ValueError, match=re.escape(
        "moe_all2all_backend='allgather_reducescatter' is not available in "
        "vLLM v0.10.2; allowed: None."
    )):
        _co_location(
            tmp_path,
            replica=ReplicaConfig(
                model_name=MOE_MODEL, moe_all2all_backend="allgather_reducescatter",
            ),
        )


@pytest.mark.parametrize("vllm_version", NEWER_VERSIONS)
def test_newer_version_admits_the_moe_all2all_backend(tmp_path, vllm_version):
    config = _co_location(
        tmp_path,
        vllm_version=vllm_version,
        replica=ReplicaConfig(
            model_name=MOE_MODEL, moe_all2all_backend="allgather_reducescatter",
        ),
    )
    assert config.cluster_config.replica_config.moe_all2all_backend == (
        "allgather_reducescatter"
    )


def _speculative_replica():
    return ReplicaConfig(
        model_name=DENSE_MODEL,
        speculative_decoding_config=SpeculativeDecodingConfig(enabled=True),
    )


@pytest.mark.parametrize("vllm_version", NEWER_VERSIONS)
def test_speculative_decoding_stops_at_its_own_guard(tmp_path, vllm_version):
    """The resolved mode reaches the existing guard; resolution picks no other value."""
    with pytest.raises(ValueError, match=re.escape(
        "Speculative decoding currently requires decode_cuda_graph_mode='none'."
    )):
        _co_location(tmp_path, vllm_version=vllm_version, replica=_speculative_replica())


@pytest.mark.parametrize("vllm_version", NEWER_VERSIONS)
def test_speculative_decoding_runs_with_the_explicit_mode_its_guard_requires(
    tmp_path, vllm_version,
):
    config = _co_location(
        tmp_path,
        vllm_version=vllm_version,
        decode_cuda_graph_mode="none",
        replica=_speculative_replica(),
    )
    assert config.decode_cuda_graph_mode == "none"


@pytest.mark.parametrize("capture_sizes", [None, [8, 16]])
def test_deepseek_v4_takes_the_newer_default_mode_with_or_without_a_list(
    tmp_path, capture_sizes,
):
    """Without a list, the engine builds the version's default capture sizes."""
    config = _co_location(
        tmp_path,
        vllm_version="step-5-preview",
        cudagraph_capture_sizes=capture_sizes,
        replica=ReplicaConfig(model_name="deepseek-ai/DeepSeek-V4-Flash"),
    )
    assert config.decode_cuda_graph_mode == "full_and_piecewise"
    assert config.cudagraph_capture_sizes == capture_sizes


def test_cli_and_direct_construction_resolve_the_same_config(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "frontier.main",
        "--vllm_version", "step-5-preview",
        "--metrics_config_output_dir", str(tmp_path / "cli"),
        "--no-metrics_config_write_metrics",
    ])
    from_cli = SimulationConfig.create_from_cli_args()
    assert from_cli.decode_cuda_graph_mode == "full_and_piecewise"

    global_vars.reset_global_vars()
    direct = SimulationConfig(
        vllm_version="step-5-preview",
        metrics_config=MetricsConfig(
            output_dir=str(tmp_path / "direct"), write_metrics=False,
        ),
    )
    from_cli_dict = dataclass_to_dict(from_cli)
    direct_dict = dataclass_to_dict(direct)
    # The two runs keep their own metrics directory and run identity.
    from_cli_dict["metrics_config"] = direct_dict["metrics_config"]
    assert from_cli_dict == direct_dict


def test_an_unknown_variant_name_stops_with_the_allowed_names():
    with pytest.raises(ValueError, match=re.escape(
        "Unknown dp_placement variant 'v0.28.0'; allowed: weighted_waiting, inflight_floor."
    )):
        VllmDPLoadBalancer(2, placement_variant="v0.28.0")
    with pytest.raises(ValueError, match=re.escape(
        "Unknown cudagraph_capture_sizes variant 'v0.10.2'; allowed: explicit_only, "
        "token_grid, token_grid_and_decode_widths."
    )):
        registered_variant("cudagraph_capture_sizes", "v0.10.2", CAPTURE_SIZE_RULES)
