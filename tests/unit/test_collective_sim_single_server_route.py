"""With htsim selected, a collective whose ranks all sit in one server takes the measured price.

`single_server_price_source="measured"` routes such a group to the measured
tables at `summary_csv_path`; every group that crosses servers still goes to
htsim. The native htsim predictor is replaced by a recorder, so these checks
run without the optional collective-sim build.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from frontier.cc_backend import MeasuredCCBackend, MeasuredCCOutOfRangeError
from frontier.cc_backend.backends.collective_sim_cc_backend import CollectiveSimCCBackend
from frontier.cc_backend.cc_backend_config import (
    CollectiveSimCCBackendConfig,
    MeasuredCCBackendConfig,
    collective_scaling_key,
)
from frontier.operators.sequence_parallel_moe import measured_collective_time
from frontier.operators.spec import CollectiveImplementation
from frontier.types import ClusterType

ROOT = Path(__file__).resolve().parents[2]
TP_TABLE = ROOT / "data/profiling/vllm/v0.28.0/network/h800_dgx/summary.csv"
DP_TABLE = ROOT / "data/profiling/vllm/step-5-preview/network/h800_dgx/summary.csv"
HTSIM_MS = 7.0
GPUS_PER_SERVER = 8


@pytest.fixture
def htsim_calls(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(CollectiveSimCCBackend, "_resolve_collective_sim_repo_root", lambda self: tmp_path)
    monkeypatch.setattr(
        CollectiveSimCCBackend, "_load_collective_sim_predictor",
        lambda self: lambda scenario, repo_root: calls.append(scenario) or {"predicted_time_ms": HTSIM_MS},
    )
    return calls


def _htsim(tmp_path, *, servers, attn_tp, attn_dp, table, factors=None, **config):
    config = CollectiveSimCCBackendConfig(
        cluster_servers=servers, cluster_gpus_per_server=GPUS_PER_SERVER,
        parallel_tp=attn_tp, parallel_cp=1, parallel_dp=attn_dp, parallel_ep=1,
        runtime_num_replicas=1, runtime_num_pipeline_stages=1,
        runtime_attn_tensor_parallel_size=attn_tp, runtime_attn_dp=attn_dp,
        runtime_moe_tensor_parallel_size=1, runtime_moe_expert_parallel_size=attn_tp * attn_dp,
        runner_out_dir=str(tmp_path / "runner"), summary_csv_path=str(table),
        collective_scaling_factors=factors, **config,
    )
    return CollectiveSimCCBackend(config, ClusterType.DECODE, "h800", "h800_dgx", attn_tp * attn_dp)


def _measured(table, factors=None):
    return MeasuredCCBackend(
        MeasuredCCBackendConfig(summary_csv_path=str(table), collective_scaling_factors=factors),
        ClusterType.DECODE, "h800", "h800_dgx", GPUS_PER_SERVER,
    )


def _tp_pod(tmp_path, source="measured", **config):
    """TP=8 x DP=4 over four servers: each TP group is one server, the EP group spans all four."""
    return _htsim(tmp_path, servers=4, attn_tp=8, attn_dp=4, table=TP_TABLE,
                  single_server_price_source=source, **config)


def _smallest_size(measured, key):
    return next(d["byte_range"][0] for d in measured.describe_curves() if d["key"] == key)


@pytest.mark.parametrize("operation, op, graph", [
    ("allreduce", "all_reduce", False),
    ("allreduce", "all_reduce", True),
    ("allgather", "all_gather", None),
    ("reduce_scatter", "reduce_scatter", None),
])
def test_one_server_groups_take_the_measured_price(tmp_path, htsim_calls, operation, op, graph):
    measured = _measured(TP_TABLE)
    size = _smallest_size(measured, (op, "tp", 8, graph))
    graph_kwargs = {} if graph is None else {"cuda_graph": graph}
    predict = f"predict_{operation}"
    routed = getattr(_tp_pod(tmp_path), predict)(size, 8, comm_domain="ATTN_TP", **graph_kwargs)
    assert routed == getattr(measured, predict)(size, 8, comm_domain="ATTN_TP", **graph_kwargs)
    assert htsim_calls == []


@pytest.mark.parametrize("operation", ["allgather", "reduce_scatter"])
@pytest.mark.parametrize("graph", [False, True])
def test_one_server_dp_rows_take_the_measured_price(tmp_path, htsim_calls, operation, graph):
    """TP=4 x DP=2 in one server: the two DP ranks share a server."""
    measured = _measured(DP_TABLE)
    op = {"allgather": "all_gatherv", "reduce_scatter": "reduce_scatterv"}[operation]
    key = next(d["key"] for d in measured.describe_curves()
               if d["key"][:3] == (op, "dp", 2) and d["key"][4:6] == (graph, False))
    row_bytes = key[3]
    size = _smallest_size(measured, key)
    tokens = size // row_bytes if op == "all_gatherv" else size // row_bytes // 2
    backend = _htsim(tmp_path, servers=1, attn_tp=4, attn_dp=2, table=DP_TABLE,
                     single_server_price_source="measured")
    routed = backend.predict_dp_rows(operation, (tokens, tokens), row_bytes, graph, "ATTN_DP")
    assert routed == measured.predict_dp_rows(operation, (tokens, tokens), row_bytes, graph, "ATTN_DP")
    assert htsim_calls == []


def test_a_cross_server_group_still_goes_to_htsim(tmp_path, htsim_calls):
    backend = _tp_pod(tmp_path)
    assert backend.measured_backend_for("EP", 32) is None
    assert backend.predict_allgather(395264, 32, comm_domain="EP") == HTSIM_MS
    assert len(htsim_calls) == 1


def test_the_default_source_keeps_htsim_for_one_server_groups(tmp_path, htsim_calls):
    backend = _tp_pod(tmp_path, source="htsim")
    assert CollectiveSimCCBackendConfig().single_server_price_source == "htsim"
    assert backend.measured_backend_for("ATTN_TP", 8) is None
    assert backend.predict_allreduce(8192, 8, comm_domain="ATTN_TP", cuda_graph=False) == HTSIM_MS
    assert len(htsim_calls) == 1


def test_a_scaling_factor_applies_once_on_both_call_paths(tmp_path, htsim_calls):
    factors = {collective_scaling_key(ClusterType.DECODE, "ATTN_TP", "allreduce"): 1.5}
    unscaled = _measured(TP_TABLE)
    size = _smallest_size(unscaled, ("all_reduce", "tp", 8, False))
    raw = unscaled.predict_allreduce(size, 8, comm_domain="ATTN_TP", cuda_graph=False)
    backend = _tp_pod(tmp_path, factors=factors)
    assert backend.predict_allreduce(size, 8, comm_domain="ATTN_TP", cuda_graph=False) == pytest.approx(1.5 * raw)
    operator = SimpleNamespace(
        sp_rows_builder=None, collective_implementation=CollectiveImplementation.GROUP_COORDINATOR_DIM0,
        resolve_collective_alias=lambda ctx: "allreduce", num_devices=lambda ctx: 8,
        resolve_comm_domain=lambda ctx: "ATTN_TP",
    )
    assert measured_collective_time(operator, None, backend, size, cuda_graph=False) == pytest.approx(1.5 * raw)
    assert measured_collective_time(operator, None, _tp_pod(tmp_path / "htsim", source="htsim"), size) is None
    assert htsim_calls == []


def test_a_one_server_group_outside_the_tables_raises(tmp_path, htsim_calls):
    measured = _measured(TP_TABLE)
    largest = next(d["byte_range"][1] for d in measured.describe_curves()
                   if d["key"] == ("all_reduce", "tp", 8, False))
    backend = _tp_pod(tmp_path)
    with pytest.raises(MeasuredCCOutOfRangeError):
        backend.predict_allreduce(largest + 1, 8, comm_domain="ATTN_TP", cuda_graph=False)
    with pytest.raises(MeasuredCCOutOfRangeError):
        backend.predict_all_to_all(8192, 8, comm_domain="ATTN_TP")
    assert htsim_calls == []


def test_a_measured_group_pays_no_nvlink_launch_overhead(tmp_path, htsim_calls):
    config = dict(intra_server_model="nvlink_analytic", nvlink_allreduce_launch_overhead_us=3.0)
    measured = _tp_pod(tmp_path, **config)
    htsim = _tp_pod(tmp_path / "htsim", source="htsim", **config)
    assert measured.estimate_intra_server_allreduce_launch_overhead_ms(num_devices=8, comm_domain="ATTN_TP") == 0.0
    assert htsim.estimate_intra_server_allreduce_launch_overhead_ms(num_devices=8, comm_domain="ATTN_TP") > 0.0


def test_an_unknown_source_is_rejected():
    with pytest.raises(ValueError, match="single_server_price_source"):
        CollectiveSimCCBackendConfig(single_server_price_source="nccl")


def test_the_table_path_defaults_to_the_measured_backend_template():
    assert CollectiveSimCCBackendConfig().summary_csv_path == MeasuredCCBackendConfig().summary_csv_path
