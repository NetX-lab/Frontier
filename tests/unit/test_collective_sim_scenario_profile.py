"""A named collective-sim scenario profile supplies the hardware fields a run leaves unset.

Precedence per field: the native htsim default, then the named profile, then an
explicit Frontier value. Without a profile every hardware field is sent with its
previous default, so those scenarios do not change. The resolution checks call
the native `Scenario.from_dict` and skip without the collective-sim submodule.
The price checks run native prediction with the htsim run replaced by its result,
so no check runs the simulator binary.
"""

import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from frontier.cc_backend.backends.collective_sim_cc_backend import CollectiveSimCCBackend
from frontier.cc_backend.cc_backend_config import CollectiveSimCCBackendConfig
from frontier.types import ClusterType

ROOT = Path(__file__).resolve().parents[2]
needs_htsim = pytest.mark.skipif(
    not (ROOT / "frontier/cc_backend/backends/collective-sim/python/collective_sim_core").is_dir(),
    reason="the collective-sim submodule is not checked out",
)
HARDWARE_SECTIONS = ("topology", "network", "intra_server")
PREVIOUS_DEFAULTS = {
    "topology": {"kind": "rail", "spines": 8, "servers_per_tor": 16, "paths": 8, "podsize": 0,
                 "tor_down": 16, "tor_up": 0, "fattree_oversub": 1, "latency_ns": 800,
                 "switch_latency_ns": 800},
    "network": {"linkspeed_mbps": 400000, "mtu": 9216, "q": 256, "cwnd": 64},
    "intra_server": {"model": "legacy_fabric", "nvlink_one_way_bw_GBps": 450.0, "nvlink_latency_us": 0.5,
                     "nvlink_efficiency": 0.8, "nvlink_allreduce_launch_overhead_us": 50.0},
}


@pytest.fixture
def scenarios(monkeypatch):
    calls = []
    monkeypatch.setattr(CollectiveSimCCBackend, "_predict_collective_time",
                        lambda self, scenario: calls.append(scenario) or 1.0)
    return calls


@pytest.fixture
def without_htsim(monkeypatch, tmp_path):
    monkeypatch.setattr(CollectiveSimCCBackend, "_resolve_collective_sim_repo_root", lambda self: tmp_path)
    core = SimpleNamespace(unique_dims=tuple, validate_placement_order=lambda order, sizes: None)
    monkeypatch.setattr(CollectiveSimCCBackend, "_load_collective_sim_core", lambda self: core)


def _ep16_pod(tmp_path, **config):
    """TP=8 x DP=2 over two 8-GPU servers; the EP16 group spans both."""
    config = CollectiveSimCCBackendConfig(
        cluster_servers=2, cluster_gpus_per_server=8,
        parallel_tp=8, parallel_cp=1, parallel_dp=2, parallel_ep=1,
        runtime_num_replicas=1, runtime_num_pipeline_stages=1,
        runtime_attn_tensor_parallel_size=8, runtime_attn_dp=2,
        runtime_moe_tensor_parallel_size=1, runtime_moe_expert_parallel_size=16,
        runner_out_dir=str(tmp_path / "runner"), **config,
    )
    return CollectiveSimCCBackend(config, ClusterType.DECODE, "h800", "h800_dgx", 16)


def _sent(backend, scenarios):
    backend.predict_allgather(65536, 16, comm_domain="EP")
    return scenarios[-1]


def _resolved(backend, scenarios):
    return backend._collective_sim.Scenario.from_dict(_sent(backend, scenarios))


def test_without_a_profile_every_hardware_field_is_sent_with_its_previous_default(
        tmp_path, scenarios, without_htsim):
    sent = _sent(_ep16_pod(tmp_path), scenarios)
    assert "scenario_profile" not in sent
    assert json.dumps({s: sent[s] for s in HARDWARE_SECTIONS}) == json.dumps(PREVIOUS_DEFAULTS)
    sent = _sent(_ep16_pod(tmp_path, network_linkspeed_mbps=800000), scenarios)
    assert sent["network"] == {**PREVIOUS_DEFAULTS["network"], "linkspeed_mbps": 800000}


def test_with_a_profile_only_the_fields_a_run_sets_are_sent(tmp_path, scenarios, without_htsim):
    sent = _sent(_ep16_pod(tmp_path, scenario_profile="h800_rail"), scenarios)
    assert sent["scenario_profile"] == "h800_rail"
    assert [sent[s] for s in HARDWARE_SECTIONS] == [{}, {}, {}]
    sent = _sent(_ep16_pod(tmp_path, scenario_profile="h800_rail", network_q=256,
                           intra_server_model="legacy_fabric"), scenarios)
    assert [sent[s] for s in HARDWARE_SECTIONS] == [{}, {"q": 256}, {"model": "legacy_fabric"}]


@pytest.mark.parametrize("profile", [None, "h800_rail"])
def test_an_explicit_hardware_value_reaches_the_scenario_as_given(tmp_path, scenarios, without_htsim, profile):
    # Frontier passes these on as given and the htsim scenario check rejects bad ones;
    # a cast here would turn -0.5 into 0 and True into 1 before that check.
    sent = _sent(_ep16_pod(tmp_path, scenario_profile=profile, topology_latency_ns=-0.5,
                           network_q=True, nvlink_latency_us=2), scenarios)
    given = [sent["topology"]["latency_ns"], sent["network"]["q"], sent["intra_server"]["nvlink_latency_us"]]
    assert json.dumps(given) == "[-0.5, true, 2]"


@needs_htsim
def test_an_explicit_value_overrides_the_profile_built_for_the_pod(tmp_path, scenarios):
    resolved = _resolved(_ep16_pod(tmp_path, scenario_profile="h800_rail", nvlink_one_way_bw_GBps=300.0),
                         scenarios)
    assert resolved.intra_server.model == "nvlink_analytic"
    assert (resolved.intra_server.nvlink_one_way_bw_GBps, resolved.intra_server.nvlink_latency_us) == (300.0, 0.6)
    assert resolved.topology.servers_per_tor == 2
    assert (resolved.network.q, resolved.network.cwnd) == (64, 32)


@needs_htsim
@pytest.mark.parametrize("network, cwnd", [
    ({}, 32),
    ({"network_linkspeed_mbps": 800000}, 128),
    ({"network_linkspeed_mbps": 800000, "network_cwnd": 40}, 40),
])
def test_the_window_follows_an_overriding_link_speed_unless_it_is_set(tmp_path, scenarios, network, cwnd):
    assert _resolved(_ep16_pod(tmp_path, scenario_profile="h800_rail", **network), scenarios).network.cwnd == cwnd


@needs_htsim
def test_the_launch_overhead_estimate_reads_the_resolved_scenario(tmp_path):
    def estimate(**config):
        return _ep16_pod(tmp_path, **config).estimate_intra_server_allreduce_launch_overhead_ms(
            num_devices=8, comm_domain="ATTN_TP")

    # One 8-GPU server: 2 * (8 - 1) steps at the profile's 50 us.
    assert estimate(scenario_profile="h800_rail") == pytest.approx(14 * 50.0 / 1000.0)
    assert estimate(scenario_profile="h800_rail", nvlink_allreduce_launch_overhead_us=3.0) == pytest.approx(
        14 * 3.0 / 1000.0)
    assert estimate(scenario_profile="h800_rail", intra_server_model="legacy_fabric") == 0.0
    assert estimate() == 0.0


@needs_htsim
@pytest.mark.parametrize(("overhead", "rejected"), [
    *[(overhead, "^intra_server.nvlink_allreduce_launch_overhead_us must be a finite number, got ")
      for overhead in (True, "3", float("nan"))],
    # A finite overhead whose launch term overflows.
    (1e308, "^the intra_server terms give a non-finite NVLink time, got inf ms$"),
])
def test_the_launch_overhead_estimate_rejects_what_native_prediction_rejects(tmp_path, monkeypatch, overhead,
                                                                             rejected):
    # A regression would run htsim, which writes idmap.txt into the current directory.
    monkeypatch.chdir(tmp_path)
    backend = _ep16_pod(tmp_path, scenario_profile="h800_rail", nvlink_allreduce_launch_overhead_us=overhead)
    with pytest.raises(ValueError, match=rejected):
        backend.predict_allreduce(65536, 8, comm_domain="ATTN_TP", cuda_graph=False)
    with pytest.raises(ValueError, match=rejected):
        backend.estimate_intra_server_allreduce_launch_overhead_ms(num_devices=8, comm_domain="ATTN_TP")
    valid = _ep16_pod(tmp_path, scenario_profile="h800_rail", nvlink_allreduce_launch_overhead_us=3.0)
    assert valid.estimate_intra_server_allreduce_launch_overhead_ms(
        num_devices=8, comm_domain="ATTN_TP") == pytest.approx(14 * 3.0 / 1000.0)


def _local_allreduce_pod(tmp_path, bw_GBps, efficiency):
    """An 8-GPU ATTN_TP all-reduce priced by NVLink transfer alone."""
    return _ep16_pod(tmp_path, intra_server_model="nvlink_analytic", nvlink_one_way_bw_GBps=bw_GBps,
                     nvlink_efficiency=efficiency, nvlink_latency_us=0.0, nvlink_allreduce_launch_overhead_us=0.0)


# The htsim run of that all-reduce finishes all its flows, and prediction discards its
# makespan for a group inside one server.
LOCAL_ALLREDUCE_RUN = {"expected_flows": 896, "finished_flows": 896, "makespan_us": 162.959}


def _replace_the_htsim_run(monkeypatch, backend):
    runs = []
    predictor = importlib.import_module(f"{backend._collective_sim.__name__}.predictor")
    monkeypatch.setattr(predictor, "run_htsim_runner",
                        lambda **kwargs: runs.append(kwargs) or dict(LOCAL_ALLREDUCE_RUN))
    return runs


@needs_htsim
# 2 * 7/8 of 65536 bytes per rank, at 45 kB/s and at 1 GB/s.
@pytest.mark.parametrize(("bw_GBps", "efficiency", "price_ms"), [
    (450.0, 1e-7, 114688 / 45e3 * 1e3), (1e303, 1e-303, 114688 / 1e9 * 1e3)])
def test_a_local_allreduce_is_priced_at_the_bandwidth_times_the_efficiency_on_every_call(
        tmp_path, monkeypatch, bw_GBps, efficiency, price_ms):
    backend = _local_allreduce_pod(tmp_path, bw_GBps, efficiency)
    runs = _replace_the_htsim_run(monkeypatch, backend)
    # The second call reads the cached price.
    assert [backend.predict_allreduce(65536, 8, comm_domain="ATTN_TP", cuda_graph=False)
            for _ in range(2)] == [pytest.approx(price_ms, rel=1e-12)] * 2
    assert len(runs) == 1


@needs_htsim
def test_a_local_transfer_time_beyond_float_range_is_rejected_on_every_call(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    backend = _local_allreduce_pod(tmp_path, 450.0, 1e-314)
    for _ in range(2):
        with pytest.raises(ValueError, match="^the intra_server terms give a non-finite NVLink time, got inf ms$"):
            backend.predict_allreduce(65536, 8, comm_domain="ATTN_TP", cuda_graph=False)


@needs_htsim
def test_the_h200_profile_is_selected_through_the_profile_option(tmp_path, scenarios):
    intra_server = _resolved(_ep16_pod(tmp_path, scenario_profile="h200_rail"), scenarios).intra_server
    assert (intra_server.model, intra_server.nvlink_one_way_bw_GBps) == ("nvlink_analytic", 450.0)


def test_an_omitted_flag_and_an_explicit_previous_default_stay_distinct_through_the_cli(tmp_path):
    args = [
        "--sys_arch", "pd-disaggregation", "--no-enable_parallel_clusters",
        "--cluster_config_prefill_cluster_num_replicas", "1",
        "--cluster_config_decode_cluster_num_replicas", "1",
        "--random_forrest_execution_time_predictor_config_enable_dummy_mode",
        "--vllm_v1_scheduler_config_num_blocks", "128",
        "--cc_backend_config_type", "collective_sim",
        "--collective_sim_cc_backend_config_scenario_profile", "h200_rail",
        "--collective_sim_cc_backend_config_network_q", "256",
        "--cluster_config_decode_cc_backend_config_nvlink_allreduce_launch_overhead_us", "50.0",
        "--metrics_config_output_dir", str(tmp_path / "metrics"),
        "--no-metrics_config_write_metrics",
    ]
    code = """
import json
from frontier.config import SimulationConfig
c = SimulationConfig.create_from_cli_args().cluster_config
fields = ("scenario_profile", "network_q", "network_cwnd", "intra_server_model", "nvlink_allreduce_launch_overhead_us")
print(json.dumps([[getattr(config, f) for f in fields] for config in (
    c.cc_backend_config, c._create_cc_backend_config_for_cluster("prefill"),
    c._create_cc_backend_config_for_cluster("decode"))]))
"""
    result = subprocess.run(
        [sys.executable, "-c", code, *args], cwd=ROOT,
        env=dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1"),
        capture_output=True, text=True, check=True,
    )
    assert json.loads(result.stdout.splitlines()[-1]) == [
        ["h200_rail", 256, None, None, None],
        ["h200_rail", 256, None, None, None],
        ["h200_rail", 256, None, None, 50.0],
    ]
