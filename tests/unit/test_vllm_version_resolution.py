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
    FORWARD_START_MIN_VLLM_VERSION,
    VLLM_VERSIONS,
    VllmSimulatorSpec,
    get_vllm_simulator_spec,
    parse_vllm_version,
    parse_vllm_version_tuple,
    profiling_data_dir,
    registered_variant,
    resolve_model_runner,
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
          "model_runner", "multi_token_full_attention", "nixl_submission", "v2_row_rule"}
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



def test_vllm_simulator_spec_and_unset_active_resolution() -> None:
    import copy
    import pickle

    from frontier.config.vllm_versions import (
        UNSET,
        VLLM_SPECS,
        VLLM_VERSIONS,
        VllmSimulatorSpec,
        VllmVersion,
        get_vllm_simulator_spec,
        resolve_setting,
    )

    assert VllmVersion is VllmSimulatorSpec
    assert VLLM_SPECS is VLLM_VERSIONS
    assert repr(UNSET) == "UNSET"
    assert copy.copy(UNSET) is UNSET
    assert copy.deepcopy(UNSET) is UNSET
    assert pickle.loads(pickle.dumps(UNSET)) is UNSET

    with pytest.raises(ValueError, match="not a known version"):
        get_vllm_simulator_spec("unknown-version")

    assert resolve_setting("v0.10.2", "decode_cuda_graph_mode", UNSET, active=True) == "none"
    assert (
        resolve_setting("v0.28.0", "decode_cuda_graph_mode", UNSET, active=True)
        == "full_and_piecewise"
    )
    assert (
        resolve_setting("step-5-preview", "decode_cuda_graph_mode", UNSET, active=True)
        == "full_and_piecewise"
    )
    assert resolve_setting("v0.28.0", "decode_cuda_graph_mode", UNSET, active=False) == "none"
    assert (
        resolve_setting(
            "v0.28.0",
            "decode_cuda_graph_mode",
            UNSET,
            active=False,
            inactive_value="piecewise",
        )
        == "piecewise"
    )

    # Explicit None is rejected for decode_cuda_graph_mode (UNSET != None).
    with pytest.raises(ValueError, match="decode_cuda_graph_mode=None"):
        resolve_setting("v0.28.0", "decode_cuda_graph_mode", None, active=True)

    # Explicit None is valid for moe_all2all_backend even when active=True or active=False.
    assert resolve_setting("v0.28.0", "moe_all2all_backend", None, active=True) is None
    assert resolve_setting("v0.28.0", "moe_all2all_backend", UNSET, active=False) is None

    # Explicit invalid value is still rejected when active=False so version validation wins.
    with pytest.raises(ValueError, match="full_and_piecewise"):
        resolve_setting("v0.10.2", "decode_cuda_graph_mode", "full_and_piecewise", active=False)


def test_known_deviations_and_private_vllm_spec_on_simulation_config(tmp_path) -> None:
    import copy
    import inspect

    from frontier.config import MetricsConfig, SimulationConfig, global_vars
    from frontier.config.flat_dataclass import create_flat_dataclass
    from frontier.config.utils import dataclass_to_dict
    from frontier.config.vllm_versions import (
        VLLM_SPECS,
        KnownDeviation,
        get_vllm_simulator_spec,
    )

    for label, spec in VLLM_SPECS.items():
        assert spec.known_deviations, f"{label} should declare known_deviations"
        for deviation in spec.known_deviations:
            assert isinstance(deviation, KnownDeviation)
            assert deviation.component
            assert deviation.summary
            assert deviation.doc_path

    global_vars.reset_global_vars()
    try:
        cfg = SimulationConfig(
            vllm_version="v0.28.0",
            metrics_config=MetricsConfig(output_dir=str(tmp_path / "out"), write_metrics=False),
        )
        assert cfg._vllm_spec is get_vllm_simulator_spec("v0.28.0")
        assert "_vllm_spec" not in inspect.signature(SimulationConfig.__init__).parameters
        assert "_vllm_spec" not in dataclass_to_dict(cfg)
        flat_cls = create_flat_dataclass(SimulationConfig)
        assert "_vllm_spec" not in flat_cls.__dataclass_fields__
        cfg_copy = copy.deepcopy(cfg)
        assert cfg_copy._vllm_spec is not None
        assert cfg_copy._vllm_spec.label == "v0.28.0"
    finally:
        global_vars.reset_global_vars()


def test_vllm_versions_and_calibration_presets_import_pure_cpu_in_subprocess() -> None:
    import os
    import subprocess
    import sys
    from pathlib import Path

    repo_root = str(Path(__file__).resolve().parents[2])
    script = """
import sys

BLOCKED = (
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "torch",
    "fasteners",
    "plotly",
    "wandb",
    "frontier.profiling",
)


class Blocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "frontier.config":
            raise ImportError(f"must not import package {fullname}")
        for prefix in BLOCKED:
            if fullname == prefix or fullname.startswith(prefix + "."):
                raise ImportError(f"blocked import {fullname}")
        return None


sys.meta_path.insert(0, Blocker())

import importlib.util
from pathlib import Path

for mod_name, rel_path in (
    ("frontier.config.calibration_presets", "frontier/config/calibration_presets.py"),
    ("frontier.config.vllm_versions", "frontier/config/vllm_versions.py"),
):
    spec = importlib.util.spec_from_file_location(mod_name, Path(rel_path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)

presets = sys.modules["frontier.config.calibration_presets"]
vv = sys.modules["frontier.config.vllm_versions"]
assert presets.collective_scaling_preset("step-5-preview") == {"decode_dp_allgather": 1.05}
assert vv.VLLM_VERSIONS["step-5-preview"].collective_scaling_factors == {
    "decode_dp_allgather": 1.05
}
assert vv.resolve_setting("v0.28.0", "decode_cuda_graph_mode", vv.UNSET, active=True) == "full_and_piecewise"
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_root
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        env=env,
        check=True,
    )


@pytest.mark.parametrize("raw,expected_tuple", [
    ("0.10.2", (0, 10, 2)),
    ("v0.10.2", (0, 10, 2)),
    ("0.12.0", (0, 12, 0)),
    ("0.13", (0, 13, 0)),
    ("0.13.0", (0, 13, 0)),
    ("v0.13.0rc1", (0, 13, 0)),
    ("0.13.0.dev1", (0, 13, 0)),
    ("0.24.0", (0, 24, 0)),
    ("0.28.0+cu128", (0, 28, 0)),
    ("0.1.dev22912+g8224bb82f", (0, 1, 0)),
])
def test_parse_vllm_version_tuple_valid_inputs(raw, expected_tuple):
    assert parse_vllm_version_tuple(raw) == expected_tuple
    assert parse_vllm_version(raw).epoch == 0


@pytest.mark.parametrize("invalid", [
    "",
    "   ",
    "step-5-preview",
    "v",
    "1",
    "0.13.0.1",
    "1!0.13.0",
    "0.13foo",
    None,
])
def test_parse_vllm_version_rejects_invalid_strings(invalid):
    with pytest.raises(ValueError):
        parse_vllm_version_tuple(invalid)


@pytest.mark.parametrize("installed,upstream,expected_tuple,expected_agreement", [
    ("0.10.2", None, (0, 10, 2), False),
    ("0.12.0", None, (0, 12, 0), False),
    ("0.13.0.dev1", None, (0, 13, 0), False),
    ("0.13.0rc1", None, (0, 13, 0), False),
    ("0.13.0", None, (0, 13, 0), True),
    ("0.13", None, (0, 13, 0), True),
    ("0.17.0", None, (0, 17, 0), True),
    ("0.24.0", None, (0, 24, 0), True),
    ("0.28.0", None, (0, 28, 0), True),
    ("0.1.dev22912+g8224bb82f", "0.28.0", (0, 28, 0), True),
    ("0.1.dev22912+g8224bb82f", None, (0, 1, 0), False),
])
def test_forward_start_version_cutoff_gate(installed, upstream, expected_tuple, expected_agreement):
    from dataclasses import replace

    assert FORWARD_START_MIN_VLLM_VERSION == (0, 13, 0)
    base = get_vllm_simulator_spec("v0.10.2")
    spec = replace(base, installed_version=installed, upstream_version=upstream)
    assert spec.parsed_upstream_version == expected_tuple
    assert spec.uses_forward_start_agreement is expected_agreement


def test_builtin_specs_and_empty_upstream_version_fail_closed():
    from dataclasses import replace

    assert get_vllm_simulator_spec("v0.10.2").uses_forward_start_agreement is False
    assert get_vllm_simulator_spec("v0.28.0").uses_forward_start_agreement is True
    step_spec = get_vllm_simulator_spec("step-5-preview")
    assert step_spec.installed_version == "0.1.dev22912+g8224bb82f"
    assert step_spec.upstream_version == "0.28.0"
    assert step_spec.parsed_upstream_version == (0, 28, 0)
    assert step_spec.uses_forward_start_agreement is True

    with pytest.raises(ValueError):
        replace(step_spec, upstream_version="")
    with pytest.raises(ValueError):
        replace(step_spec, upstream_version="not-a-version")


def test_resolve_model_runner_across_version_cutoff():
    from dataclasses import replace

    replica = ReplicaConfig(model_name=DENSE_MODEL)
    base_old = get_vllm_simulator_spec("v0.10.2")
    spec_012 = replace(base_old, installed_version="0.12.0", upstream_version=None)
    spec_013 = replace(base_old, installed_version="0.13.0", upstream_version=None)
    assert resolve_model_runner(spec_012, replica).row_rule == "request_phase"
    runner_013 = resolve_model_runner(spec_013, replica)
    assert (runner_013.name, runner_013.row_rule) == ("V1", "query_length")

    # Unknown model_runner variant must fail closed even below 0.13.0.
    bad_old = replace(base_old, variants={**base_old.variants, "model_runner": "bogus"})
    with pytest.raises(ValueError, match="Unknown model_runner variant"):
        resolve_model_runner(bad_old, replica)


def test_pr81_new_variants_fail_closed_via_registered_variant(monkeypatch):
    """P2-4: v2_row_rule and nixl_submission validate every declared version and fail closed on unknown keys."""
    from dataclasses import replace

    from frontier.scheduler.replica_scheduler.vllm_v1_nixl_reads import _NIXL_SUBMISSION_DEFERRED
    from frontier.config.vllm_versions import _V2_ROW_RULES, registered_variant
    from tests.unit.test_nixl_read_completion import _batch, _lane, _read

    for version in ("v0.28.0", "step-5-preview"):
        spec = get_vllm_simulator_spec(version)
        assert registered_variant("v2_row_rule", spec.variant("v2_row_rule"), _V2_ROW_RULES) in _V2_ROW_RULES
        assert registered_variant("nixl_submission", spec.variant("nixl_submission"), _NIXL_SUBMISSION_DEFERRED) in (False, True)

    v2_replica = ReplicaConfig(model_name="deepseek-ai/DeepSeek-V4-Flash")
    bad_v2 = replace(
        get_vllm_simulator_spec("v0.28.0"),
        variants={**get_vllm_simulator_spec("v0.28.0").variants, "v2_row_rule": "bogus_rule"},
    )
    with pytest.raises(ValueError, match="Unknown v2_row_rule variant"):
        resolve_model_runner(bad_v2, v2_replica)

    monkeypatch.setattr(global_vars, "KV_CONNECTOR", "nixl")
    bad_nixl = replace(
        get_vllm_simulator_spec("step-5-preview"),
        variants={**get_vllm_simulator_spec("step-5-preview").variants, "nixl_submission": "bogus_sub"},
    )
    lane = _lane(depth=2)
    lane._vllm_spec = bad_nixl
    batch = _batch(1)
    lane.register_nixl_read(_read(1, 1.0))
    lane._issue_connector_outputs([batch], 0.1, zero_output=False)
    with pytest.raises(ValueError, match="Unknown nixl_submission variant"):
        lane.on_connector_forward(batch, 0.1, 0.005)


def test_h800_collective_calibration_and_simai_known_deviations_registered() -> None:
    from pathlib import Path

    from frontier.config.vllm_versions import VLLM_SPECS

    repo_root = Path(__file__).resolve().parents[2]
    for label in ("v0.28.0", "step-5-preview"):
        by_component = {d.component: d for d in VLLM_SPECS[label].known_deviations}
        assert "collective_sim_h800_calibration" in by_component
        h800 = by_component["collective_sim_h800_calibration"]
        for token in ("833/990", "84.14%", "500/573", "333/417", "38.63%", "588/402"):
            assert token in h800.summary
        assert h800.doc_path == f"docs/general/vllm-{label}.md"
        assert (repo_root / h800.doc_path).is_file()

    for label, spec in VLLM_SPECS.items():
        by_component = {d.component: d for d in spec.known_deviations}
        assert "simai_cc_backend" in by_component, f"{label} missing simai_cc_backend deviation"
        simai = by_component["simai_cc_backend"]
        assert simai.doc_path == "docs/cli/README.md"
        assert (repo_root / simai.doc_path).is_file()
