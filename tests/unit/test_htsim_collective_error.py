"""Row-to-call mapping of the htsim collective error tool; needs no htsim binary."""

import csv
import hashlib
from collections import Counter
from pathlib import Path

import pytest

from frontier.cc_backend.backends.measured_cc_backend import _COLLECTIVE_CURVES
from frontier.cc_backend.cc_backend_config import CollectiveSimCCBackendConfig
from tests.comparison.calibration.htsim_collective_error import (
    CALL_SITE, CPU_ROW, FEWER_RAILS_ROW, SINGLE_ACTIVE_ROW, UNEQUAL_EP_ROW,
    DispatchShapeSource, map_row, parse_settings, pod_config, serving_rails,
)

REPO = Path(__file__).resolve().parents[2]


def _row(op, group, group_size, tokens, max_input_bytes, *, call="", graph=False,
         scenario="eager_uniform", rails="", ranks=""):
    return dict(op=op, group=group, group_size=str(group_size), tokens_per_dp_rank=tokens,
                max_input_bytes=str(max_input_bytes), call=call or f"{op}_call",
                cuda_graph=str(graph), scenario=scenario, last_entry_median_us="10.0",
                concurrent_dp_rails=rails, participating_ranks=ranks)


def test_call_site_selects_the_curves_the_measured_backend_prices():
    for curve, (alias, domain) in CALL_SITE.items():
        assert curve in {value for (key_alias, key_domain, _), value in _COLLECTIVE_CURVES.items()
                         if (key_alias, key_domain) == (alias, domain)}


@pytest.mark.parametrize(("row", "method", "arguments", "pod", "note"), [
    (_row("all_reduce", "tp", 8, "4/4", 8192, graph=True), "predict_allreduce",
     dict(data_size_bytes=8192, num_devices=8, comm_domain="ATTN_TP", cuda_graph=True), (8, 2), ""),
    (_row("all_gather", "tp", 8, "4/4/4/4", 4096), "predict_allgather",
     dict(data_size_bytes=4096, num_devices=8, comm_domain="ATTN_TP"), (8, 4), ""),
    (_row("reduce_scatter", "tp", 8, "4/4/4/4", 4096), "predict_reduce_scatter",
     dict(data_size_bytes=4096, num_devices=8, comm_domain="ATTN_TP"), (8, 4), ""),
    (_row("sp_all_gather", "tp", 8, "4/4", 2048), "predict_allgather",
     dict(data_size_bytes=2048, num_devices=8, comm_domain="ATTN_TP"), (8, 2), ""),
    (_row("sp_reduce_scatter", "tp", 8, "4/4", 2048), "predict_reduce_scatter",
     dict(data_size_bytes=2048, num_devices=8, comm_domain="ATTN_TP"), (8, 2), ""),
    (_row("all_gather", "tp", 8, "1/1", 226240, call="logits_all_gather"), "predict_allgather",
     dict(data_size_bytes=226240, num_devices=8, comm_domain="ATTN_TP"), (8, 2), ""),
    (_row("all_gatherv", "ep", 32, "8/2/2/2", 33056), "predict_allgather",
     dict(data_size_bytes=33056, num_devices=32, comm_domain="MOE_EP"), (8, 4), UNEQUAL_EP_ROW),
    (_row("reduce_scatterv", "ep", 16, "4/4", 131072), "predict_reduce_scatter",
     dict(data_size_bytes=131072, num_devices=16, comm_domain="MOE_EP"), (8, 2), ""),
    (_row("all_reduce", "tp", 8, "1/1/1/1", 8192, scenario="eager_single_active_t1"),
     "predict_allreduce",
     dict(data_size_bytes=8192, num_devices=8, comm_domain="ATTN_TP", cuda_graph=False), (8, 4),
     SINGLE_ACTIVE_ROW),
    (_row("all_gatherv", "dp", 2, "8192/2048", 8192 * 100, rails="8", ranks="/".join(map(str, range(16)))),
     "predict_dp_rows",
     dict(operation="allgather", rows=(8192, 2048), row_bytes=100, cuda_graph=False,
          comm_domain="ATTN_DP"), (8, 2), ""),
    (_row("reduce_scatterv", "dp", 4, "8/8/8/8", 32 * 64, graph=True, rails="8",
          ranks="/".join(map(str, range(32)))),
     "predict_dp_rows",
     dict(operation="reduce_scatter", rows=(8, 8, 8, 8), row_bytes=64, cuda_graph=True,
          comm_domain="ATTN_DP"), (8, 4), ""),
])
def test_row_maps_to_the_predictor_call(row, method, arguments, pod, note):
    call = map_row(2, row, {"dp": 8}, DispatchShapeSource(Path("synthetic.csv"), ""))
    assert (call.method, call.arguments, call.pod, call.note) == (method, arguments, pod, note)


@pytest.mark.parametrize(("row", "note"), [
    (_row("cpu_all_reduce", "dp", 4, "1/1/1/1", 48, rails="1"), CPU_ROW),
    (_row("all_gatherv", "dp", 2, "64/64", 64 * 100, rails="1", ranks="0/8"), FEWER_RAILS_ROW),
])
def test_rows_the_measured_backend_never_reads_are_listed(row, note):
    call = map_row(2, row, {"dp": 8}, DispatchShapeSource(Path("synthetic.csv"), ""))
    assert (call.method, call.pod, call.note) == (None, None, note)


@pytest.mark.parametrize(("version", "network_device", "expected"), [
    ("v0.28.0", "h200_dgx", {"uniform": 330, "predict_allgather_group": 54}),
    ("v0.28.0", "h800_dgx", {"uniform": 785, "predict_allgather_group": 78, CPU_ROW: 108}),
    ("step-5-preview", "h200_dgx",
     {"uniform": 2580, "predict_dp_rows": 828, CPU_ROW: 306, FEWER_RAILS_ROW: 90}),
    ("step-5-preview", "h800_dgx",
     {"uniform": 2412, "predict_dp_rows": 774, CPU_ROW: 288, FEWER_RAILS_ROW: 90}),
])
def test_every_checked_in_row_is_priced_or_listed(version, network_device, expected):
    path = REPO / f"data/profiling/vllm/{version}/network/{network_device}/summary.csv"
    with open(path, newline="") as stream:
        rows = list(csv.DictReader(stream))
    rails = serving_rails(rows)
    kinds = Counter()
    source = DispatchShapeSource(path, hashlib.sha256(path.read_bytes()).hexdigest())
    for line, row in enumerate(rows, 2):
        call = map_row(line, row, rails, source)
        kinds[call.note if call.method is None else
              call.method if call.method in {"predict_dp_rows", "predict_allgather_group"} else "uniform"] += 1
    assert dict(kinds) == expected


def test_pod_layout_comes_from_the_cluster_materializer(tmp_path):
    config = pod_config(CollectiveSimCCBackendConfig(runner_out_dir=str(tmp_path)), (8, 4), "h200_dgx")
    assert (config.cluster_servers, config.cluster_gpus_per_server, config.parallel_tp,
            config.parallel_dp, config.parallel_ep, config.runtime_attn_dp,
            config.runtime_moe_expert_parallel_size) == (4, 8, 8, 4, 1, 4, 32)
    assert config.runner_out_dir == str(tmp_path / "monolithic")


def test_settings_are_typed_by_the_field_defaults():
    assert parse_settings(["nchannels=4", "nvlink_one_way_bw_GBps=200", "intra_server_model=nvlink_analytic",
                           "collective_use_triggers=false"]) == dict(
        nchannels=4, nvlink_one_way_bw_GBps=200.0, intra_server_model="nvlink_analytic",
        collective_use_triggers=False)


@pytest.mark.parametrize("assignment", ["nchannels", "no_such_field=1", "collective_use_triggers=0"])
def test_malformed_settings_are_rejected(assignment):
    with pytest.raises(ValueError, match="--set"):
        parse_settings([assignment])
