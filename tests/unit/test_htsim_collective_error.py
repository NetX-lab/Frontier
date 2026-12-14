"""Row-to-call mapping of the htsim collective error tool; needs no htsim binary."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from frontier.cc_backend.backends.measured_cc_backend import _COLLECTIVE_CURVES
from frontier.cc_backend.cc_backend_config import CollectiveSimCCBackendConfig
from tests.comparison.calibration.htsim_collective_error import (
    CALL_SITE, CPU_ROW, FEWER_RAILS_ROW, SINGLE_ACTIVE_ROW, INTRA_SERVER_ROW,
    DispatchShapeSource, gate_references, physical_call, map_row, parse_settings, pod_config, serving_rails, summarize,
)

REPO = Path(__file__).resolve().parents[2]


def _row(op, group, group_size, tokens, max_input_bytes, *, call="", graph=False,
         scenario="eager_uniform", rails="", ranks=""):
    row = dict(op=op, group=group, group_size=str(group_size), tokens_per_dp_rank=tokens,
                max_input_bytes=str(max_input_bytes), call=call or f"{op}_call",
                cuda_graph=str(graph), scenario=scenario, last_entry_median_us="10.0",
                concurrent_dp_rails=rails, participating_ranks=ranks)
    if group == "dp" and op != "cpu_all_reduce":
        tp = len(ranks.split("/")) // group_size
        row.update(group_ranks=json.dumps([list(range(i, tp * group_size, tp)) for i in range(tp)]))
    return row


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
    (_row("reduce_scatterv", "ep", 16, "4/4", 131072), "predict_reduce_scatter",
     dict(data_size_bytes=131072, num_devices=16, comm_domain="MOE_EP"), (8, 2), ""),
    (_row("all_reduce", "tp", 8, "1/1/1/1", 8192, scenario="eager_single_active_t1"),
     "predict_allreduce",
     dict(data_size_bytes=8192, num_devices=8, comm_domain="ATTN_TP", cuda_graph=False), (8, 4),
     SINGLE_ACTIVE_ROW),

])
def test_row_maps_to_the_predictor_call(row, method, arguments, pod, note):
    call = map_row(2, row, {"dp": 8}, DispatchShapeSource(Path("h200_dgx/synthetic.csv"), ""))
    assert (call.method, call.arguments, call.pod, call.note) == (method, arguments, pod, note)


@pytest.mark.parametrize(("row", "note"), [
    (_row("cpu_all_reduce", "dp", 4, "1/1/1/1", 48, rails="1"), CPU_ROW),
    (_row("all_gatherv", "dp", 2, "64/64", 64 * 100, rails="1", ranks="0/8"), FEWER_RAILS_ROW),
])
def test_rows_the_measured_backend_never_reads_are_listed(row, note):
    call = map_row(2, row, {"dp": 8}, DispatchShapeSource(Path("h200_dgx/synthetic.csv"), ""))
    assert (call.method, call.pod, call.note) == (None, None, note)


@pytest.mark.parametrize("version,device,total,slices,methods,median_count", [
    ("v0.28.0", "h200_dgx", 384, dict(intra_server=180, t26=24, t27=180), (12, 12, 180), 3),
    ("v0.28.0", "h800_dgx", 971, dict(intra_server=647, host=108, t26=84, t27=132), (48, 48, 120), 0),
    ("step-5-preview", "h200_dgx", 3804, dict(intra_server=2580, host=306, fewer_rails=90, t27=828), (0, 0, 828), 6),
    ("step-5-preview", "h800_dgx", 3564, dict(intra_server=2412, host=288, fewer_rails=90, t27=774), (0, 0, 774), 0),
])
def test_all_8723_rows_have_a_gate_or_an_exclusion(version, device, total, slices, methods, median_count):
    path = REPO / f"data/profiling/vllm/{version}/network/{device}/summary.csv"
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    rails = serving_rails(rows)
    source = DispatchShapeSource(path, hashlib.sha256(path.read_bytes()).hexdigest())
    calls = [(row, map_row(line, row, rails, source, True)) for line, row in enumerate(rows, 2)]
    assert len(calls) == total and Counter(c.gate_slice for _, c in calls) == slices
    cross = [c for _, c in calls if c.method]
    assert Counter(c.method for c in cross) == Counter(dict(zip(
        ("predict_allgather_group", "predict_reduce_scatter", "predict_ranked_collective"), methods)))
    for _, call in calls:
        if call.method:
            assert call.placement == "cross_server"
        else:
            assert call.note == {"intra_server": INTRA_SERVER_ROW, "host": CPU_ROW, "fewer_rails": FEWER_RAILS_ROW}[call.gate_slice]
    splits, medians = gate_references(version, device, calls)
    keys = [physical_call(version, device, c) for c in cross]
    assert {splits[k] for k in keys} == {"fit", "held-out"}
    assert sum(k in medians for k in keys) == median_count
    if median_count:
        assert list(medians.values()) == pytest.approx([78.27039957046509 if version == "v0.28.0" else 101.15360021591187])


@pytest.mark.parametrize("op,widths,types,rows,graph", [
    ("all_gatherv", (4096, 8, 8), "bfloat16;float32;int32", (7, 2), False),
    ("all_gatherv", (4096, 8, 8, 32), "float8_e4m3fn;float32;int32;float32", (4,)*4, True),
    ("reduce_scatterv", (4096,), "bfloat16", (6, 1), False),
])
def test_step_serving_rails_keep_each_tensor(op, widths, types, rows, graph):
    sizes = {"bfloat16": 2, "float32": 4, "int32": 4, "float8_e4m3fn": 1}
    layout = tuple(c * sizes[t] for c, t in zip(widths, types.split(";")))
    gather = op == "all_gatherv"
    row = _row(op, "dp", len(rows), "/".join(map(str, rows)), sum(layout) * (max(rows) if gather else sum(rows)),
               rails="8", ranks="/".join(map(str, range(8*len(rows)))), graph=graph)
    row.update(columns="/".join(map(str, widths)), dtypes=types, max_output_bytes=sum(layout)*(sum(rows) if gather else max(rows)))
    call = map_row(2, row, {"dp": 8}, DispatchShapeSource(Path("h200_dgx/synthetic.csv"), ""))
    assert call.method == "predict_ranked_collective" and call.arguments == dict(operation="allgather" if gather else "reduce_scatter",
        rank_tensor_bytes=tuple(tuple(n*w for w in layout) for n in rows), num_devices=len(rows), comm_domain="ATTN_DP", cuda_graph=graph)


def test_refused_cross_server_row_stays_in_the_gate():
    identity = dict(version="v0.28.0", network_device="h200_dgx", gate_slice="t27", split="held-out", op="reduce_scatterv",
                    group="ep", group_size=16, cuda_graph=True, lanes="equal", method="predict_ranked_collective")
    [op] = summarize([dict(identity, priced=True, gate_relative_error=.05), dict(identity, priced=False)], .1)
    assert (op["rows"], op["unpriced"], op["rows_within_target"], op["share_within_target"], op["every_row_within_target"]) == (2, 1, 1, .5, False)


def test_summarize_operations_median_count_excludes_partial_and_unpriced_groups():
    base = dict(version="v0.28.0", network_device="h800_dgx", gate_slice="t27", split="held-out",
                group="ep", group_size=16, cuda_graph=True, lanes="equal", method="predict_ranked_collective")
    results = [
        dict(base, op="cpu_all_reduce", method="", priced=False, gate_relative_error=""),
        dict(base, op="all_gatherv", priced=True, gate_relative_error=0.02),
        *[dict(base, op="all_gatherv", priced=False, gate_relative_error="") for _ in range(9)],
        *[dict(base, op="all_reduce", priced=False, gate_relative_error="") for _ in range(2)],
        dict(base, op="reduce_scatterv", priced=True, gate_relative_error=0.02),
        dict(base, op="reduce_scatterv", priced=True, gate_relative_error=0.06),
    ]
    operations = summarize(results, 0.10)
    by_op = {op["op"]: op for op in operations}
    assert set(by_op) == {"all_gatherv", "all_reduce", "reduce_scatterv"}
    assert by_op["all_gatherv"]["share_within_target"] == 0.1
    assert by_op["all_gatherv"]["median_abs_relative_error"] == 0.02
    assert by_op["all_gatherv"]["median_within_target"] is False
    assert by_op["all_reduce"]["median_abs_relative_error"] == ""
    assert by_op["all_reduce"]["median_within_target"] is False
    assert by_op["reduce_scatterv"]["median_abs_relative_error"] == pytest.approx(0.04)
    assert by_op["reduce_scatterv"]["median_within_target"] is True
    assert sum(op["median_within_target"] for op in operations) == 1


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
