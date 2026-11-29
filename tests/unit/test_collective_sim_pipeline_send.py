"""A pipeline send is one flow from its stage to the next on the simulated network.

TP8 x PP4 on four servers puts one stage on each server. With two servers under
each ToR, the send from stage 1 to stage 2 is the only one that leaves its ToR,
so it is the slowest of the three. This module runs the built collective-sim
binary.
"""

from pathlib import Path

import pytest

from frontier.cc_backend.cc_backend_config import CollectiveSimCCBackendConfig
from frontier.types import ClusterType


BACKEND_ROOT = (
    Path(__file__).resolve().parents[2]
    / "frontier/cc_backend/backends/collective-sim"
)
if not (BACKEND_ROOT / "sim/datacenter/htsim_ndp").is_file():
    pytest.skip(
        "The optional collective-sim backend must be initialized and built: "
        "git submodule update --init frontier/cc_backend/backends/collective-sim "
        "&& make -C frontier/cc_backend/backends/collective-sim/sim",
        allow_module_level=True,
    )

GPUS_PER_SERVER = 8
NUM_STAGES = 4
PAYLOAD_BYTES = 8192


def _pipeline(tmp_path):
    from frontier.cc_backend.backends.collective_sim_cc_backend import (
        CollectiveSimCCBackend,
    )

    config = CollectiveSimCCBackendConfig(
        cluster_servers=NUM_STAGES,
        cluster_gpus_per_server=GPUS_PER_SERVER,
        parallel_tp=GPUS_PER_SERVER,
        parallel_cp=NUM_STAGES,
        parallel_dp=1,
        parallel_ep=1,
        runtime_num_replicas=1,
        runtime_num_pipeline_stages=NUM_STAGES,
        runtime_attn_tensor_parallel_size=GPUS_PER_SERVER,
        runtime_attn_dp=1,
        runtime_moe_tensor_parallel_size=1,
        runtime_moe_expert_parallel_size=GPUS_PER_SERVER,
        runner_out_dir=str(tmp_path / "runner"),
        topology_servers_per_tor=2,
    )
    return CollectiveSimCCBackend(
        config, ClusterType.DECODE, "h800", "h800_dgx", GPUS_PER_SERVER * NUM_STAGES
    )


def test_only_the_send_that_leaves_its_tor_pays_the_extra_hops(tmp_path, monkeypatch):
    backend = _pipeline(tmp_path)
    runs = []
    native = backend._collective_sim.predict_collective_time
    monkeypatch.setattr(
        backend._collective_sim,
        "predict_collective_time",
        lambda scenario, repo_root: runs.append(native(scenario, repo_root=repo_root)) or runs[-1],
    )

    prices = [
        backend.predict_send_recv(PAYLOAD_BYTES, comm_domain="PP", source_stage=stage)
        for stage in range(NUM_STAGES - 1)
    ]

    payloads = [run["raw_runner_payload"] for run in runs]
    assert [payload["participant_ranks"] for payload in payloads] == [[0, 8], [8, 16], [16, 24]]
    assert all(
        payload["p2p"] == {"src_index": 0, "dst_index": 1, "direction": "0->1"}
        and (payload["expected_flows"], payload["finished_flows"]) == (1, 1)
        and payload["tm_total_bytes"] == PAYLOAD_BYTES
        for payload in payloads
    )
    assert prices[0] == pytest.approx(prices[2])
    assert prices[1] > prices[0]
