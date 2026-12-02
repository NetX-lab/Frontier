"""The run end time and the heartbeat interval reach htsim as configured, so htsim's own checks read them.

htsim takes only an integer number of microseconds as the end of a run and an integer number
of seconds >= 0 as the heartbeat interval. A cast in Frontier would change a bad value before
those checks: -0.5 would become a 0 us end time, True a 1 us run and "5" a 5 s interval.
This module runs the built collective-sim binary.
"""

from pathlib import Path
import re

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

PAYLOAD_BYTES = 8192


def _dp_send(out_dir, end_us=20_000_000, **runner_fields):
    """TP=8 x DP=2 over two 8-GPU servers; the ATTN_DP send crosses servers."""
    from frontier.cc_backend.backends.collective_sim_cc_backend import (
        CollectiveSimCCBackend,
    )

    config = CollectiveSimCCBackendConfig(
        cluster_servers=2,
        cluster_gpus_per_server=8,
        parallel_tp=8,
        parallel_cp=1,
        parallel_dp=2,
        parallel_ep=1,
        runtime_num_replicas=1,
        runtime_num_pipeline_stages=1,
        runtime_attn_tensor_parallel_size=8,
        runtime_attn_dp=2,
        runtime_moe_tensor_parallel_size=1,
        runtime_moe_expert_parallel_size=16,
        runner_out_dir=str(out_dir),
        runner_end_us=end_us,
        **runner_fields,
    )
    return CollectiveSimCCBackend(config, ClusterType.DECODE, "h800", "h800_dgx", 16)


@pytest.mark.parametrize("end_us", [-0.5, True, 7.0, 0, False, ""])
def test_an_end_time_htsim_cannot_take_is_rejected_before_the_run(tmp_path, monkeypatch, end_us):
    # A regression would run htsim, which writes idmap.txt into the current directory.
    monkeypatch.chdir(tmp_path)
    rejected = re.escape(f"Error: end_us must be an integer in 1..{2**31 - 1} us, ") + ".*" + re.escape(
        f"got {end_us!r}.")
    with pytest.raises(RuntimeError, match=rejected):
        _dp_send(tmp_path / "runner", end_us).predict_send_recv(PAYLOAD_BYTES, comm_domain="ATTN_DP")
    assert not (tmp_path / "runner" / "tm.cm").exists()


def test_an_integer_end_time_after_the_send_finishes_leaves_its_price(tmp_path, monkeypatch):
    # The htsim run writes idmap.txt into the current directory.
    monkeypatch.chdir(tmp_path)
    prices = [_dp_send(tmp_path / str(end_us), end_us).predict_send_recv(PAYLOAD_BYTES, comm_domain="ATTN_DP")
              for end_us in (7, 20_000_000)]
    assert prices[0] == prices[1] > 0


@pytest.mark.parametrize("heartbeat_s", ["5", 5.0, "", False])
def test_a_heartbeat_interval_htsim_cannot_take_is_rejected_before_the_run(tmp_path, monkeypatch, heartbeat_s):
    # A regression would run htsim, which writes idmap.txt into the current directory.
    monkeypatch.chdir(tmp_path)
    rejected = re.escape(f"Error: heartbeat_s must be an integer >= 0 s; got {heartbeat_s!r}.")
    with pytest.raises(RuntimeError, match=rejected):
        _dp_send(tmp_path / "runner", runner_heartbeat_s=heartbeat_s).predict_send_recv(
            PAYLOAD_BYTES, comm_domain="ATTN_DP")
    assert not (tmp_path / "runner" / "tm.cm").exists()
