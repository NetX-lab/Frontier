"""Measured collective lookup and coverage on the step-5-preview summaries.

Configuration selection, factory registration and the curve contract shared
with the v0.28.0 summaries are covered by `test_measured_cc_backend.py`. This
module exercises what the Step measurements reach: CUDA-graph-keyed all-reduce
curves, uneven DP-rank rows as samples, and per-rank DP row pricing.
"""

import csv
import math
from pathlib import Path

import pytest

from frontier.cc_backend import (
    MeasuredCCBackend,
    MeasuredCCBackendConfig,
    MeasuredCCOutOfRangeError,
)
from frontier.types import ClusterType
from tests.helpers.provenance_fixtures import stage_existing_test_files

ROOT = Path(__file__).resolve().parents[2]


# One summary pools the TP8 DP2 and DP4 jobs; the column job tells their rows apart.
STEP_H800 = ROOT / "data/profiling/vllm/step-5-preview/network/h800_dgx/summary.csv"


def _row(size=100, time_us=10.0):
    return dict(
        scenario="eager_uniform_t8_r1", call="embedding_all_reduce",
        op="all_reduce", group="tp", group_size=8, tokens_per_dp_rank="8/8/8/8",
        max_input_bytes=size, max_output_bytes=size, last_entry_median_us=time_us,
        median_us=9999.0, cuda_graph=False, launch_median_us=9999.0, concurrent_dp_rails="",
    )


def _dp_row(op, tokens, row_bytes, time_us, cuda_graph=False, rails=8):
    gather = op == "all_gatherv"
    return dict(
        _row(time_us=time_us), call=f"moe_{op}", op=op, group="dp", group_size=len(tokens),
        tokens_per_dp_rank="/".join(map(str, tokens)), cuda_graph=cuda_graph,
        max_input_bytes=(max(tokens) if gather else sum(tokens)) * row_bytes,
        max_output_bytes=(sum(tokens) if gather else max(tokens)) * row_bytes,
        concurrent_dp_rails=rails,
    )


def _backend(tmp_path, rows):
    path = tmp_path / "summary.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    stage_existing_test_files(
        [path],
        producer_family="collectives",
        measurement_family="CUDA_EVENT",
        vllm_version_label="step-5-preview",
    )
    return MeasuredCCBackend(
        MeasuredCCBackendConfig(summary_csv_path=str(path)),
        ClusterType.PREFILL, "h800", "h800_dgx", 32,
    )


@pytest.mark.parametrize("size,expected", [(100, .01), (200, .02), (400, .04)])
def test_lookup_and_log_log_interpolation(tmp_path, size, expected):
    backend = _backend(tmp_path, [_row(), _row(400, 40.0)])
    assert backend.predict_comm_cost(
        "allreduce", data_size_bytes=size, num_devices=8, comm_domain="ATTN_TP",
        cluster_type=ClusterType.DECODE, cuda_graph=False,
    ) == pytest.approx(expected)
    assert not hasattr(backend, "estimate_intra_server_allreduce_launch_overhead_ms")


@pytest.mark.parametrize("size", [-1, 0, 99, 401])
def test_outside_range_is_typed_without_extrapolation(tmp_path, size):
    backend = _backend(tmp_path, [_row(), _row(400, 40.0)])
    with pytest.raises(MeasuredCCOutOfRangeError) as caught:
        backend.predict_allreduce(size, 8, comm_domain="ATTN_TP", cuda_graph=False)
    assert caught.value.curve_key == ("all_reduce", "tp", 8, False)
    assert caught.value.requested_bytes == size
    assert caught.value.covered_range == (100, 400)


@pytest.mark.parametrize("operation,domain,size", [
    ("allreduce", "ATTN_TP", 16), ("allreduce", "MOE_TP", 8),
    ("allgather", "ATTN_TP", 8), ("all_to_all", "EP", 32),
    ("broadcast", "ATTN_TP", 8), ("allreduce", "DP", 4),
    ("allreduce", None, 8),
])
def test_unknown_curve_is_typed(tmp_path, operation, domain, size):
    backend = _backend(tmp_path, [_row()])
    graph = {"cuda_graph": False} if operation == "allreduce" else {}
    with pytest.raises(MeasuredCCOutOfRangeError) as caught:
        backend.predict_comm_cost(
            operation, data_size_bytes=100, num_devices=size, comm_domain=domain, **graph,
        )
    assert caught.value.covered_range is None
    with pytest.raises(MeasuredCCOutOfRangeError):
        backend.predict_send_recv(100, comm_domain="PP", source_stage=0)


@pytest.mark.parametrize("operation,domain,op,group,devices", [
    ("allreduce", "ATTN_TP", "all_reduce", "tp", 8),
    ("allgather", "ATTN_TP", "all_gather", "tp", 8),
    ("reduce_scatter", "ATTN_TP", "reduce_scatter", "tp", 8),
    ("allgather", "EP", "all_gatherv", "ep", 32),
    ("allgather", "MOE_EP", "all_gatherv", "ep", 32),
    ("reduce_scatter", "EP", "reduce_scatterv", "ep", 32),
    ("reduce_scatter", "MOE_EP", "reduce_scatterv", "ep", 32),
])
def test_domain_mapping(tmp_path, operation, domain, op, group, devices):
    row = _row()
    row.update(op=op, group=group, group_size=devices)
    backend = _backend(tmp_path, [row])
    graph = {"cuda_graph": False} if operation == "allreduce" else {}
    assert backend.predict_comm_cost(
        operation, data_size_bytes=100, num_devices=devices, comm_domain=domain, **graph,
    ) == .01
    assert backend.describe_curves()[0]["key"] == (op, group, devices, False if graph else None)


def test_all_reduce_splits_graph_modes_and_pools_calls_and_passes(tmp_path):
    rows = [_row(), _row(100, 20), _row(100, 60), _row(100, 80)]
    rows[1].update(cuda_graph=True)
    rows[2].update(call="dense_layer_all_reduce")
    rows[3].update(call="dense_layer_all_reduce", cuda_graph=True)
    for i, row in enumerate(rows):
        row["pass"] = i % 2
    backend = _backend(tmp_path, rows)
    assert backend.predict_allreduce(100, 8, comm_domain="ATTN_TP", cuda_graph=False) == .035
    assert backend.predict_allreduce(100, 8, comm_domain="ATTN_TP", cuda_graph=True) == .05
    description = backend.describe_curves()[0]
    assert description["key"] == ("all_reduce", "tp", 8, False)
    assert description["point_count"] == 1
    assert description["calls"] == ("dense_layer_all_reduce", "embedding_all_reduce")
    assert description["source_files"] == (str(tmp_path / "summary.csv"),)
    assert description["time_range_us"] == (35, 35)
    assert description["loo_absolute_relative_error"]["median"] is None
    # Collectives priced without a graph mode pool both modes.
    for row in rows:
        row.update(op="all_gather", call=row["call"].replace("all_reduce", "all_gather"))
    backend = _backend(tmp_path, rows)
    assert backend.predict_allgather(100, 8, comm_domain="ATTN_TP") == .04
    assert [c["key"] for c in backend.describe_curves()] == [("all_gather", "tp", 8, None)]


def test_cpu_rows_stay_out_and_logits_get_their_own_curve(tmp_path):
    rows = [_row(), _row(100, 2000), _row(100, 3000)]
    rows[1].update(group="dp", op="cpu_all_reduce", call="dp_batch_sync_all_reduce")
    rows[2].update(op="all_gather", call="logits_all_gather")
    backend = _backend(tmp_path, rows)
    assert [c["key"] for c in backend.describe_curves()] == [
        ("all_reduce", "tp", 8, False), ("logits_all_gather", "tp", 8, None),
    ]
    assert backend.predict_allreduce(100, 8, comm_domain="ATTN_TP", cuda_graph=False) == .01


def test_uneven_tp_rows_are_samples_at_their_group_payload(tmp_path):
    # The one-row TP groups of a 64/1/1/1 measurement extend the curve below
    # the smallest balanced payload; its 64-row groups join the balanced point.
    uneven = dict(scenario="eager_uneven_t64_one", tokens_per_dp_rank="64/1/1/1")
    rows = [_row(), {**_row(100, 30.0), **uneven}, {**_row(25, 5.0), **uneven}]
    backend = _backend(tmp_path, rows)
    (curve,) = backend.describe_curves()
    assert curve["byte_range"] == (25, 100)
    assert backend.predict_allreduce(25, 8, comm_domain="ATTN_TP", cuda_graph=False) == .005
    assert backend.predict_allreduce(100, 8, comm_domain="ATTN_TP", cuda_graph=False) == .02


def test_uneven_dispatch_uses_caller_supplied_largest_rank_bytes(tmp_path):
    rows = [_row(), _row(400, 40)]
    for row in rows:
        row.update(op="all_gatherv", group="ep", group_size=32)
    backend = _backend(tmp_path, rows)
    rank_bytes = [100, 100, 100, 400]
    assert backend.predict_allgather(max(rank_bytes), 32, comm_domain="EP") == .04
    # K2 owns row geometry and must use the same typed error before a uniform
    # reduce-scatter lookup when unequal SP rows select the per-root NCCL kernel.
    error = MeasuredCCOutOfRangeError(
        ("reduce_scatterv", "ep", 32), sum(rank_bytes), (100, 400),
        reason="unequal SP rows select an unmeasured combine kernel",
    )
    assert "unmeasured combine kernel" in str(error)


def test_nonmonotone_points_are_logged_not_smoothed(tmp_path, monkeypatch):
    from frontier.cc_backend.backends.measured_cc_backend import logger

    warnings = []
    monkeypatch.setattr(logger, "warning", lambda *args: warnings.append(args))
    backend = _backend(tmp_path, [_row(), _row(200, 5), _row(400, 40)])
    assert backend.predict_allreduce(200, 8, comm_domain="ATTN_TP", cuda_graph=False) == .005
    assert "Non-monotone measured collective" in warnings[0][0]
    loo = backend.describe_curves()[0]["loo_absolute_relative_error"]
    assert loo == pytest.approx({"point_count": 1, "median": 3.0, "p90": 3.0, "max": 3.0})


def test_conflicting_call_meanings_are_rejected(tmp_path):
    rows = [_row(), _row(200, 20)]
    rows[1]["op"] = "all_gather"
    with pytest.raises(ValueError, match="ambiguous call"):
        _backend(tmp_path, rows)


def test_several_heavy_lanes_are_their_own_family(tmp_path):
    """Spreading the same rows over more heavy ranks is a different curve."""
    rows = [
        _dp_row("all_gatherv", (8, 8, 1, 1), 4288, 200.0),
        _dp_row("all_gatherv", (15, 1, 1, 1), 4288, 150.0),
        _dp_row("all_gatherv", (8, 8, 2, 2), 4288, 230.0),
        _dp_row("reduce_scatterv", (8, 8, 1, 1), 8192, 90.0),
        _dp_row("reduce_scatterv", (15, 1, 1, 1), 8192, 70.0),
    ]
    backend = _backend(tmp_path, rows)
    assert {c["key"][6] for c in backend.describe_curves()} == {
        (2, (1, 1)), (1, (1, 1, 1)), (2, (2, 2))}
    gather = lambda rows: backend.predict_dp_rows(
        "allgather", rows, 4288, False, comm_domain="ATTN_DP")
    scatter = lambda rows: backend.predict_dp_rows(
        "reduce_scatter", rows, 8192, False, comm_domain="ATTN_DP")
    # Same gathered rows and same scattered bytes, two and one heavy rank.
    assert gather((8, 8, 1, 1)) == .2
    assert gather((15, 1, 1, 1)) == .15
    assert scatter((8, 8, 1, 1)) == .09
    assert scatter((15, 1, 1, 1)) == .07
    # Wider light ranks are measured separately, and rank order does not matter.
    assert gather((8, 8, 2, 2)) == .23
    assert gather((1, 8, 1, 8)) == .2
    assert scatter((1, 8, 1, 8)) == .09
    # Three heavy ranks were never measured, whatever their rows add up to.
    with pytest.raises(MeasuredCCOutOfRangeError, match=r"\(3, \(1,\)\)"):
        gather((6, 6, 6, 1))


@pytest.mark.parametrize("change", [
    {"op": "all_gatherv"}, {"group_size": 1}, {"max_input_bytes": 0},
    {"last_entry_median_us": 0}, {"last_entry_median_us": "nan"},
    {"last_entry_median_us": "inf"}, {"cuda_graph": "yes"},
])
def test_invalid_measured_rows_are_rejected(tmp_path, change):
    row = _row()
    row.update(change)
    with pytest.raises(ValueError):
        _backend(tmp_path, [row])


def test_missing_columns_and_no_curves_fail(tmp_path):
    critical_path_only = _row()
    del critical_path_only["last_entry_median_us"]
    with pytest.raises(ValueError, match="missing columns.*last_entry_median_us"):
        _backend(tmp_path, [critical_path_only])
    row = _row()
    row.update(group="dp", op="cpu_all_reduce")
    with pytest.raises(ValueError, match="no device collective curves"):
        _backend(tmp_path, [row])
    with pytest.raises(FileNotFoundError):
        MeasuredCCBackend(
            MeasuredCCBackendConfig(summary_csv_path=str(tmp_path / "missing.csv")),
            ClusterType.DECODE, "h800", "h800_dgx", 32,
        )


def test_dp_rows_select_layout_graph_mode_and_row_pattern(tmp_path):
    rows = [
        _dp_row("all_gatherv", (1, 1), 4288, 50.0, cuda_graph=True),
        _dp_row("all_gatherv", (4, 4), 4288, 80.0, cuda_graph=True),
        _dp_row("all_gatherv", (4, 4), 4288, 60.0),
        _dp_row("all_gatherv", (16, 16), 4288, 90.0),
        _dp_row("all_gatherv", (4, 4), 8256, 70.0),
        _dp_row("all_gatherv", (16, 16), 8256, 100.0),
        _dp_row("all_gatherv", (16, 1), 4288, 120.0),
        _dp_row("all_gatherv", (9, 8), 4288, 130.0),
        _dp_row("all_gatherv", (16, 8), 4288, 160.0),
        dict(_dp_row("all_gatherv", (16, 16), 4288, 900.0, rails=1), scenario="eager_one_rail_t16"),
        _dp_row("reduce_scatterv", (4, 4), 8192, 30.0),
        _dp_row("reduce_scatterv", (16, 16), 8192, 60.0),
        _dp_row("reduce_scatterv", (8, 1), 8192, 40.0),
        _dp_row("reduce_scatterv", (8, 4), 8192, 55.0),
        _dp_row("reduce_scatterv", (16, 4), 8192, 70.0),
    ]
    backend = _backend(tmp_path, rows)
    keys = {c["key"]: c["byte_range"] for c in backend.describe_curves()}
    assert keys == {
        ("all_gatherv", "dp", 2, 4288, True, False, (2, ())): (4288, 17152),
        ("all_gatherv", "dp", 2, 4288, False, False, (2, ())): (17152, 68608),
        ("all_gatherv", "dp", 2, 8256, False, False, (2, ())): (33024, 132096),
        ("all_gatherv", "dp", 2, 4288, False, True, (1, (1,))): (17 * 4288, 17 * 4288),
        ("all_gatherv", "dp", 2, 4288, False, True, (1, (8,))): (17 * 4288, 24 * 4288),
        ("reduce_scatterv", "dp", 2, 8192, False, False, (2, ())): (65536, 262144),
        ("reduce_scatterv", "dp", 2, 8192, False, True, (1, (1,))): (8 * 8192, 8 * 8192),
        ("reduce_scatterv", "dp", 2, 8192, False, True, (1, (4,))): (8 * 8192, 16 * 8192),
    }
    gather = lambda rows, row_bytes, graph=False: backend.predict_dp_rows(
        "allgather", rows, row_bytes, graph, comm_domain="ATTN_DP")
    scatter = lambda rows: backend.predict_dp_rows(
        "reduce_scatter", rows, 8192, False, comm_domain="ATTN_DP")
    assert gather((4, 4), 4288, graph=True) == .08
    assert gather((4, 4), 4288) == .06
    assert gather((16, 16), 4288) == .09
    assert gather((4, 4), 8256) == .07
    assert gather((12, 12), 4288) == pytest.approx(.06 * (12 / 4) ** (math.log(1.5) / math.log(4)))
    # Unequal rows are priced per row family, so the same gathered rows and the
    # same busiest link cost what their own spread over the ranks measured.
    assert gather((16, 1), 4288) == .12
    assert gather((9, 8), 4288) == .13
    assert scatter((8, 1)) == .04
    assert scatter((8, 4)) == .055
    # The family ignores which rank holds which rows, and interpolates only inside itself.
    assert gather((1, 16), 4288) == .12
    assert scatter((4, 16)) == .07
    assert scatter((16, 16)) == .06
    assert gather((12, 8), 4288) == pytest.approx(
        .13 * (20 / 17) ** (math.log(160 / 130) / math.log(24 / 17)))
    # No curve for an unmeasured spread, and no extrapolation inside a family.
    for args in [((16, 16), 4288, True), ((4, 1), 4288, False), ((4, 4), 4096, False),
                 ((16, 2), 4288, False), ((20, 1), 4288, False)]:
        with pytest.raises(MeasuredCCOutOfRangeError):
            gather(*args)
    with pytest.raises(MeasuredCCOutOfRangeError) as caught:
        backend.predict_allgather(4 * 4288, 2, comm_domain="ATTN_DP")
    assert caught.value.covered_range is None


@pytest.mark.parametrize("change", [
    {"max_output_bytes": 1}, {"max_input_bytes": 4288 * 16 + 1},
    {"tokens_per_dp_rank": "16/1/1"},
])
def test_inconsistent_dp_rows_are_rejected(tmp_path, change):
    row = _dp_row("all_gatherv", (16, 1), 4288, 120.0)
    row.update(change)
    with pytest.raises(ValueError, match="inconsistent DP rows"):
        _backend(tmp_path, [row])


def _step_medians(path, call, tokens, cuda_graph):
    return [
        float(row["last_entry_median_us"]) for row in csv.DictReader(path.open())
        if row["call"] == call and row["tokens_per_dp_rank"] == tokens
        and row["cuda_graph"] == cuda_graph and row["concurrent_dp_rails"] == "8"
    ]


def test_step_h800_curves_match_measured_medians_and_coverage():
    from statistics import median

    backend = MeasuredCCBackend(
        MeasuredCCBackendConfig(summary_csv_path=str(STEP_H800)),
        ClusterType.PREFILL, "h800", "h800_dgx", 16,
    )
    coverage = {c["key"]: (c["point_count"], c["byte_range"]) for c in backend.describe_curves()}
    assert {key: value for key, value in coverage.items() if len(key) < 7 or not key[5]} == {
        # The one-row TP groups of uneven eager measurements give the 8192-byte point.
        ("all_reduce", "tp", 8, False): (13, (8192, 67117056)),
        ("all_reduce", "tp", 8, True): (10, (8192, 512 * 8192)),
        ("logits_all_gather", "tp", 8, None): (10, (32224, 512 * 32224)),
        ("all_gatherv", "dp", 2, 4288, False, False, (2, ())): (12, (16 * 4288, 8193 * 4288)),
        ("all_gatherv", "dp", 2, 4288, True, False, (2, ())): (10, (4288, 512 * 4288)),
        ("all_gatherv", "dp", 2, 8256, False, False, (2, ())): (12, (16 * 8256, 8193 * 8256)),
        ("all_gatherv", "dp", 2, 8256, True, False, (2, ())): (10, (8256, 512 * 8256)),
        ("reduce_scatterv", "dp", 2, 8192, False, False, (2, ())): (12, (32 * 8192, 16386 * 8192)),
        ("reduce_scatterv", "dp", 2, 8192, True, False, (2, ())): (10, (2 * 8192, 1024 * 8192)),
        ("all_gatherv", "dp", 4, 4288, False, False, (4, ())): (12, (16 * 4288, 8193 * 4288)),
        ("all_gatherv", "dp", 4, 4288, True, False, (4, ())): (10, (4288, 512 * 4288)),
        ("all_gatherv", "dp", 4, 8256, False, False, (4, ())): (12, (16 * 8256, 8193 * 8256)),
        ("all_gatherv", "dp", 4, 8256, True, False, (4, ())): (10, (8256, 512 * 8256)),
        ("reduce_scatterv", "dp", 4, 8192, False, False, (4, ())): (12, (64 * 8192, 32772 * 8192)),
        ("reduce_scatterv", "dp", 4, 8192, True, False, (4, ())): (10, (4 * 8192, 2048 * 8192)),
    }
    # Graph replays pad every lane to the widest, so only eager rows are unequal.
    unequal = {key: value for key, value in coverage.items() if len(key) == 7 and key[5]}
    assert not any(key[4] for key in unequal)
    # One curve per row family. The one-row dummy lane is the serving prefill shape and
    # carries five points; the measured ratio shapes price only themselves.
    family = lambda group_size: {
        (key[0], key[3], key[6]): value for key, value in unequal.items() if key[2] == group_size}
    assert family(2) == {
        ("all_gatherv", 4288, (1, (1,))): (4, (257 * 4288, 8193 * 4288)),
        ("all_gatherv", 4288, (1, (64,))): (4, (320 * 4288, 8256 * 4288)),
        ("all_gatherv", 4288, (1, (128,))): (2, (384 * 4288, 640 * 4288)),
        ("all_gatherv", 4288, (1, (256,))): (1, (768 * 4288, 768 * 4288)),
        ("all_gatherv", 4288, (1, (512,))): (1, (2560 * 4288, 2560 * 4288)),
        ("all_gatherv", 4288, (1, (1024,))): (1, (3072 * 4288, 3072 * 4288)),
        ("all_gatherv", 4288, (1, (2048,))): (1, (10240 * 4288, 10240 * 4288)),
        ("all_gatherv", 4288, (1, (4096,))): (1, (12288 * 4288, 12288 * 4288)),
        ("all_gatherv", 8256, (1, (1,))): (4, (257 * 8256, 8193 * 8256)),
        ("all_gatherv", 8256, (1, (64,))): (4, (320 * 8256, 8256 * 8256)),
        ("all_gatherv", 8256, (1, (128,))): (2, (384 * 8256, 640 * 8256)),
        ("all_gatherv", 8256, (1, (256,))): (1, (768 * 8256, 768 * 8256)),
        ("all_gatherv", 8256, (1, (512,))): (1, (2560 * 8256, 2560 * 8256)),
        ("all_gatherv", 8256, (1, (1024,))): (1, (3072 * 8256, 3072 * 8256)),
        ("all_gatherv", 8256, (1, (2048,))): (1, (10240 * 8256, 10240 * 8256)),
        ("all_gatherv", 8256, (1, (4096,))): (1, (12288 * 8256, 12288 * 8256)),
        ("reduce_scatterv", 8192, (1, (1,))): (4, (256 * 8192, 8192 * 8192)),
        ("reduce_scatterv", 8192, (1, (64,))): (4, (256 * 8192, 8192 * 8192)),
        ("reduce_scatterv", 8192, (1, (128,))): (2, (256 * 8192, 512 * 8192)),
        ("reduce_scatterv", 8192, (1, (256,))): (1, (512 * 8192, 512 * 8192)),
        ("reduce_scatterv", 8192, (1, (512,))): (1, (2048 * 8192, 2048 * 8192)),
        ("reduce_scatterv", 8192, (1, (1024,))): (1, (2048 * 8192, 2048 * 8192)),
        ("reduce_scatterv", 8192, (1, (2048,))): (1, (8192 * 8192, 8192 * 8192)),
        ("reduce_scatterv", 8192, (1, (4096,))): (1, (8192 * 8192, 8192 * 8192)),
    }
    # With four lanes the measured families are one, two or three heavy lanes beside
    # one-row lanes, and one heavy lane beside the three measured light-lane spreads.
    assert family(4) == {
        ("all_gatherv", 4288, (1, (1, 1, 1))): (4, (259 * 4288, 8195 * 4288)),
        ("all_gatherv", 4288, (1, (1, 64, 128))): (1, (449 * 4288, 449 * 4288)),
        ("all_gatherv", 4288, (1, (1, 128, 256))): (1, (897 * 4288, 897 * 4288)),
        ("all_gatherv", 4288, (1, (1, 512, 1024))): (1, (3585 * 4288, 3585 * 4288)),
        ("all_gatherv", 4288, (1, (1, 2048, 4096))): (1, (14337 * 4288, 14337 * 4288)),
        ("all_gatherv", 4288, (1, (64, 64, 64))): (4, (448 * 4288, 8384 * 4288)),
        ("all_gatherv", 4288, (2, (1, 1))): (4, (514 * 4288, 16386 * 4288)),
        ("all_gatherv", 4288, (3, (1,))): (4, (769 * 4288, 24577 * 4288)),
        ("all_gatherv", 8256, (1, (1, 1, 1))): (4, (259 * 8256, 8195 * 8256)),
        ("all_gatherv", 8256, (1, (1, 64, 128))): (1, (449 * 8256, 449 * 8256)),
        ("all_gatherv", 8256, (1, (1, 128, 256))): (1, (897 * 8256, 897 * 8256)),
        ("all_gatherv", 8256, (1, (1, 512, 1024))): (1, (3585 * 8256, 3585 * 8256)),
        ("all_gatherv", 8256, (1, (1, 2048, 4096))): (1, (14337 * 8256, 14337 * 8256)),
        ("all_gatherv", 8256, (1, (64, 64, 64))): (4, (448 * 8256, 8384 * 8256)),
        ("all_gatherv", 8256, (2, (1, 1))): (4, (514 * 8256, 16386 * 8256)),
        ("all_gatherv", 8256, (3, (1,))): (4, (769 * 8256, 24577 * 8256)),
        ("reduce_scatterv", 8192, (1, (1, 1, 1))): (4, (258 * 8192, 8194 * 8192)),
        ("reduce_scatterv", 8192, (1, (1, 64, 128))): (1, (448 * 8192, 448 * 8192)),
        ("reduce_scatterv", 8192, (1, (1, 128, 256))): (1, (896 * 8192, 896 * 8192)),
        ("reduce_scatterv", 8192, (1, (1, 512, 1024))): (1, (3584 * 8192, 3584 * 8192)),
        ("reduce_scatterv", 8192, (1, (1, 2048, 4096))): (1, (14336 * 8192, 14336 * 8192)),
        ("reduce_scatterv", 8192, (1, (64, 64, 64))): (4, (384 * 8192, 8320 * 8192)),
        ("reduce_scatterv", 8192, (2, (1, 1))): (4, (513 * 8192, 16385 * 8192)),
        ("reduce_scatterv", 8192, (3, (1,))): (4, (768 * 8192, 24576 * 8192)),
    }
    # TP all-reduce points pool every call and scenario of both jobs at equal bytes within one graph mode.
    tp_b64 = lambda graph: [
        float(row["last_entry_median_us"]) for row in csv.DictReader(STEP_H800.open())
        if row["op"] == "all_reduce" and row["max_input_bytes"] == str(64 * 8192)
        and row["cuda_graph"] == graph
    ]
    tp = lambda graph: backend.predict_allreduce(64 * 8192, 8, comm_domain="ATTN_TP", cuda_graph=graph)
    assert tp(True) == median(tp_b64("True")) / 1000
    assert tp(False) == median(tp_b64("False")) / 1000
    dp = lambda op, rows, row_bytes, graph=False: backend.predict_dp_rows(
        op, rows, row_bytes, graph, comm_domain="ATTN_DP")
    fp8_one_prompt = _step_medians(STEP_H800, "moe_dispatch_all_gatherv_fp8", "8192/1", "False")
    assert dp("allgather", (8192, 1), 4288) == median(fp8_one_prompt) / 1000
    graph_decode = _step_medians(STEP_H800, "moe_combine_reduce_scatterv", "64/64", "True")
    assert dp("reduce_scatter", (64, 64), 8192, graph=True) == median(graph_decode) / 1000
    # Combines of one busiest-link load keep their own measured median. 256/1, 256/64 and
    # 256/128 all load the link with 256 rows, and their pooled median mispriced 256/1 by 25%.
    pooled = [
        time for other in (1, 64, 128) for time in _step_medians(
            STEP_H800, "moe_combine_reduce_scatterv", f"256/{other}", "False")
    ]
    for other in (1, 64, 128):
        own = _step_medians(STEP_H800, "moe_combine_reduce_scatterv", f"256/{other}", "False")
        assert dp("reduce_scatter", (256, other), 8192) == median(own) / 1000
    assert median(pooled) / 1000 / dp("reduce_scatter", (256, 1), 8192) == pytest.approx(1.254, abs=5e-4)
    # A short prompt beside a dummy pass has no measured per-root Reduce coverage.
    with pytest.raises(MeasuredCCOutOfRangeError, match="covered_range=.2097152, 67108864"):
        dp("reduce_scatter", (100, 1), 8192)
    # A prompt pair of different lengths is an unmeasured spread, not a nearby curve.
    with pytest.raises(MeasuredCCOutOfRangeError, match=r"\(1, \(3000,\)\)"):
        dp("reduce_scatter", (6128, 3000), 8192)


# D28 maxima of the relative change of a TP all-reduce or logits point when both
# jobs pool, rounded up.
POOLING_BOUNDS = {"h200_dgx": 0.0048865, "h800_dgx": 0.0093391}


@pytest.mark.parametrize("network_device", sorted(POOLING_BOUNDS))
def test_pooled_summary_keeps_each_jobs_dp_curves_and_tp_sizes(tmp_path, network_device):
    """Each job alone gives the pooled DP curves exactly and TP points within the pooling bound."""

    path = ROOT / f"data/profiling/vllm/step-5-preview/network/{network_device}/summary.csv"
    rows = list(csv.DictReader(path.open(newline="")))
    load = lambda source: MeasuredCCBackend(
        MeasuredCCBackendConfig(summary_csv_path=str(source)), ClusterType.PREFILL,
        network_device.split("_")[0], network_device, 16,
    )
    pooled = load(path)
    jobs = dict.fromkeys(row["job"] for row in rows)
    assert len(jobs) == 2
    deviations = []
    job_sources = {}
    for job in jobs:
        job_dir = tmp_path / job.replace("/", "_")
        job_dir.mkdir(parents=True, exist_ok=True)
        source = job_dir / f"{job}.csv"
        job_sources[job] = source
        with source.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])[1:], extrasaction="ignore")
            writer.writeheader()
            writer.writerows(row for row in rows if row["job"] == job)
        stage_existing_test_files(
            [source],
            producer_family="collectives",
            measurement_family="CUDA_EVENT",
            vllm_version_label="step-5-preview",
            device_sku=network_device.split("_")[0],
        )
        alone = load(source)
        assert {key[1] for key in alone._curves} == {"tp"}
        for key, curve in alone._curves.items():
            points = dict(zip(pooled._curves[key].sizes, pooled._curves[key].times_us))
            assert set(curve.sizes) == set(points)
            deviations += [abs(points[size] / time - 1) for size, time in zip(curve.sizes, curve.times_us)]
        assert alone._dp_curves == {key: pooled._dp_curves[key] for key in alone._dp_curves}
    assert pooled._dp_curves.keys() == {
        key for job in jobs for key in load(job_sources[job])._dp_curves
    }
    assert max(deviations) <= POOLING_BOUNDS[network_device]


@pytest.mark.parametrize("group_size", [2, 4])
def test_every_measured_unequal_shape_prices_its_own_median(group_size):
    """Each measured spread of rows is its own curve point, in any rank order."""
    from statistics import median

    backend = MeasuredCCBackend(
        MeasuredCCBackendConfig(summary_csv_path=str(STEP_H800)),
        ClusterType.PREFILL, "h800", "h800_dgx", 8 * group_size,
    )
    api = {"all_gatherv": "allgather", "reduce_scatterv": "reduce_scatter"}
    measured = {}
    for row in csv.DictReader(STEP_H800.open()):
        tokens = tuple(int(value) for value in row["tokens_per_dp_rank"].split("/"))
        if (row["group"] != "dp" or row["op"] == "cpu_all_reduce" or len(tokens) != group_size
                or row["concurrent_dp_rails"] != "8" or min(tokens) == max(tokens)):
            continue
        gather = row["op"] == "all_gatherv"
        divisor = max(tokens) if gather else sum(tokens)
        row_bytes = int(row["max_input_bytes"]) // divisor
        key = (api[row["op"]], tokens, row_bytes, row["cuda_graph"] == "True")
        measured.setdefault(key, []).append(float(row["last_entry_median_us"]))
    assert len(measured) == {2: 45, 4: 60}[group_size]
    for (operation, tokens, row_bytes, graph), times in measured.items():
        expected = median(times) / 1000
        assert backend.predict_dp_rows(
            operation, tokens, row_bytes, graph, "ATTN_DP") == expected
        assert backend.predict_dp_rows(
            operation, tokens[::-1], row_bytes, graph, "ATTN_DP") == expected
