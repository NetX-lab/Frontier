"""With htsim selected, a collective whose ranks all sit in one server takes the measured price.

`single_server_price_source="measured"` routes such a group to the measured
tables at `summary_csv_path`; every group that crosses servers still goes to
htsim. The native htsim predictor is replaced by a recorder, so these checks
run without the optional collective-sim build.
"""

import csv
import json
from dataclasses import replace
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
from frontier.operators.families import get_comm_operator
from frontier.operators.sequence_parallel_moe import measured_collective_time
from frontier.operators.spec import CollectiveImplementation
from frontier.types import ClusterType
from tests.unit.test_comm_operator_families import _comm_context, _predictor
from tests.unit.test_measured_cc_backend import _row

ROOT = Path(__file__).resolve().parents[2]
TP_TABLE = ROOT / "data/profiling/vllm/v0.28.0/network/h800_dgx/summary.csv"
DP_TABLE = ROOT / "data/profiling/vllm/step-5-preview/network/h800_dgx/summary.csv"
HTSIM_MS = 7.0
GPUS_PER_SERVER = 8


@pytest.fixture
def htsim_calls(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(CollectiveSimCCBackend, "_resolve_collective_sim_repo_root", lambda self: tmp_path)
    # Without a scenario profile the resolved hardware sections are the explicit ones.
    collective_sim = SimpleNamespace(
        unique_dims=tuple,  # these stand-in scenarios use the full canonical placement
        validate_placement_order=lambda order, sizes: None,
        predict_collective_time=lambda scenario, repo_root: calls.append(scenario) or {"predicted_time_ms": HTSIM_MS},
        # The stand-in's launch-term estimate accepts every scenario, as its prediction does, and
        # adds the configured launch term once.
        estimate_intra_server_allreduce_launch_overhead_us=lambda scenario: (
            scenario["intra_server"]["nvlink_allreduce_launch_overhead_us"]),
    )
    monkeypatch.setattr(CollectiveSimCCBackend, "_load_collective_sim_core", lambda self: collective_sim)
    return calls


def _htsim(tmp_path, *, servers, attn_tp, attn_dp, table, factors=None, pp=1,
           gpus_per_server=GPUS_PER_SERVER, **config):
    config = CollectiveSimCCBackendConfig(
        cluster_servers=servers, cluster_gpus_per_server=gpus_per_server,
        parallel_tp=attn_tp, parallel_cp=pp, parallel_dp=attn_dp, parallel_ep=1,
        runtime_num_replicas=1, runtime_num_pipeline_stages=pp,
        runtime_attn_tensor_parallel_size=attn_tp, runtime_attn_dp=attn_dp,
        runtime_moe_tensor_parallel_size=1, runtime_moe_expert_parallel_size=attn_tp * attn_dp,
        runner_out_dir=str(tmp_path / "runner"), summary_csv_path=str(table),
        collective_scaling_factors=factors, **config,
    )
    return CollectiveSimCCBackend(config, ClusterType.DECODE, "h800", "h800_dgx", attn_tp * attn_dp * pp)


def _measured(table, factors=None, num_devices=GPUS_PER_SERVER):
    return MeasuredCCBackend(
        MeasuredCCBackendConfig(summary_csv_path=str(table), collective_scaling_factors=factors),
        ClusterType.DECODE, "h800", "h800_dgx", num_devices,
    )


def _tp_pod(tmp_path, source="measured", **config):
    """TP=8 x DP=4 over four servers: each TP group is one server, the EP group spans all four."""
    return _htsim(tmp_path, servers=4, attn_tp=8, attn_dp=4, table=TP_TABLE,
                  single_server_price_source=source, **config)


def _smallest_size(measured, key):
    return next(d["byte_range"][0] for d in measured.describe_curves() if d["key"] == key)


def _write_table(path, rows, *, device_sku="h800"):
    from tests.helpers.provenance_fixtures import stage_existing_test_files

    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=dict.fromkeys(key for row in rows for key in row))
        writer.writeheader()
        writer.writerows(rows)
    stage_existing_test_files([path], producer_family="collectives", measurement_family="CUDA_EVENT", device_sku=device_sku)
    return path


def _dp_case(measured, operation, graph):
    """The smallest measured DP=2 equal-row call of an operation: its rows and row bytes."""
    op = {"allgather": "all_gatherv", "reduce_scatter": "reduce_scatterv"}[operation]
    key = next(d["key"] for d in measured.describe_curves()
               if d["key"][:3] == (op, "dp", 2) and d["key"][4:6] == (graph, False))
    row_bytes = key[3]
    size = _smallest_size(measured, key)
    tokens = size // row_bytes if op == "all_gatherv" else size // row_bytes // 2
    return (tokens, tokens), row_bytes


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
@pytest.mark.parametrize("gpus_per_server, attn_tp", [(8, 4), (16, 8)])
def test_cross_server_dp_measurements_do_not_price_a_one_server_dp_group(
        tmp_path, htsim_calls, operation, graph, gpus_per_server, attn_tp):
    """Every DP row of the Step table ran across two eight-GPU nodes, so none prices a DP=2 group
    in one server, even in a sixteen-GPU server where the same rank ids would share it."""
    measured = _measured(DP_TABLE)
    rows, row_bytes = _dp_case(measured, operation, graph)
    backend = _htsim(tmp_path, servers=1, attn_tp=attn_tp, attn_dp=2, table=DP_TABLE,
                     gpus_per_server=gpus_per_server, single_server_price_source="measured")
    with pytest.raises(MeasuredCCOutOfRangeError):
        backend.predict_dp_rows(operation, rows, row_bytes, graph, "ATTN_DP")
    assert measured.predict_dp_rows(operation, rows, row_bytes, graph, "ATTN_DP") > 0.0
    assert htsim_calls == []


@pytest.mark.parametrize("operation", ["allgather", "reduce_scatter"])
@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("gpus_per_server, attn_tp", [(8, 4), (4, 2)])
def test_one_server_dp_rows_take_the_measured_price(
        tmp_path, htsim_calls, operation, graph, gpus_per_server, attn_tp):
    """The Step DP=2 serving rows, recorded as if TP=4 x DP=2 had run in one eight-GPU node.

    They price the DP=2 group of a four-GPU pod too: a row is placed on the node it was measured on.
    """
    with DP_TABLE.open(newline="") as stream:
        rows = [dict(row, group_ranks=json.dumps([[0, 4], [1, 5], [2, 6], [3, 7]]),
                     concurrent_dp_rails="4", participating_ranks="0/1/2/3/4/5/6/7")
                for row in csv.DictReader(stream)
                if row["group"] == "dp" and row["group_size"] == "2" and row["concurrent_dp_rails"] == "8"]
    table = _write_table(tmp_path / "summary.csv", rows)
    measured = _measured(table, num_devices=attn_tp * 2)
    dp_rows, row_bytes = _dp_case(measured, operation, graph)
    backend = _htsim(tmp_path, servers=1, attn_tp=attn_tp, attn_dp=2, table=table,
                     gpus_per_server=gpus_per_server, single_server_price_source="measured")
    routed = backend.predict_dp_rows(operation, dp_rows, row_bytes, graph, "ATTN_DP")
    assert routed == measured.predict_dp_rows(operation, dp_rows, row_bytes, graph, "ATTN_DP")
    assert htsim_calls == []


def test_the_route_follows_rank_placement_not_the_domain_name(tmp_path, htsim_calls):
    """TP=4 x DP=2 in one server: the EP=8 group is the whole server, so it takes the measured price."""
    row = dict(_row(), op="all_gatherv", group="ep", group_size=8, group_ranks=json.dumps([list(range(8))]))
    table = _write_table(tmp_path / "summary.csv", [row])
    backend = _htsim(tmp_path, servers=1, attn_tp=4, attn_dp=2, table=table,
                     single_server_price_source="measured")
    assert backend.predict_allgather(100, 8, comm_domain="EP") == _measured(table).predict_allgather(
        100, 8, comm_domain="EP")
    assert htsim_calls == []


@pytest.mark.parametrize("group_ranks", [json.dumps([[0, 1, 2, 3, 8, 9, 10, 11]]), ""])
def test_a_row_not_known_to_sit_in_one_server_prices_no_one_server_group(tmp_path, htsim_calls, group_ranks):
    """An EP=8 row whose ranks span two servers, or that records no ranks, stays out of the one-server tables."""
    ep_row = dict(_row(), call="ep_all_gatherv", op="all_gatherv", group="ep", group_size=8, group_ranks=group_ranks)
    table = _write_table(tmp_path / "summary.csv", [_row(), ep_row])
    backend = _htsim(tmp_path, servers=1, attn_tp=4, attn_dp=2, table=table,
                     single_server_price_source="measured")
    with pytest.raises(MeasuredCCOutOfRangeError):
        backend.predict_allgather(100, 8, comm_domain="EP")
    assert _measured(table).predict_allgather(100, 8, comm_domain="EP") > 0.0
    assert htsim_calls == []


def test_a_table_measured_only_across_servers_leaves_no_one_server_price(tmp_path, htsim_calls):
    """With one cross-server DP row the route still builds: a spanning send goes to htsim, a
    singleton stays free and a one-server group raises."""
    with DP_TABLE.open(newline="") as stream:
        row = next(row for row in csv.DictReader(stream)
                   if row["group"] == "dp" and row["concurrent_dp_rails"] == "8")
    table = _write_table(tmp_path / "summary.csv", [row])
    backend = _htsim(tmp_path, servers=2, attn_tp=8, attn_dp=1, pp=2, table=table,
                     single_server_price_source="measured")
    assert backend.predict_send_recv(8192, comm_domain="PP", source_stage=0) == HTSIM_MS
    assert backend.predict_allreduce(8192, 1, comm_domain="ATTN_TP", cuda_graph=False) == 0.0
    with pytest.raises(MeasuredCCOutOfRangeError):
        backend.predict_allreduce(8192, 8, comm_domain="ATTN_TP", cuda_graph=False)
    assert len(htsim_calls) == 1


def test_a_table_without_device_rows_is_still_rejected(tmp_path, htsim_calls):
    with DP_TABLE.open(newline="") as stream:
        row = next(row for row in csv.DictReader(stream) if row["op"] == "cpu_all_reduce")
    table = _write_table(tmp_path / "summary.csv", [row])
    with pytest.raises(ValueError, match="no device collective curves"):
        _htsim(tmp_path, servers=1, attn_tp=4, attn_dp=2, table=table, single_server_price_source="measured")


def test_serving_rails_come_from_the_whole_table(tmp_path, htsim_calls):
    """A one-rail one-server row does not become a serving price when the table measured eight rails."""
    with DP_TABLE.open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream)
                if row["op"] == "all_gatherv" and row["group_size"] == "2"]
    serving = next(row for row in rows if row["concurrent_dp_rails"] == "8")
    one_rail = dict(next(row for row in rows if row["concurrent_dp_rails"] == "1"),
                    group_ranks="[[0, 4]]", participating_ranks="0/4")
    graph = one_rail["cuda_graph"] == "True"
    dp_rows, row_bytes = _dp_case(_measured(_write_table(tmp_path / "one_rail.csv", [one_rail])),
                                  "allgather", graph)
    backend = _htsim(tmp_path, servers=1, attn_tp=4, attn_dp=2,
                     table=_write_table(tmp_path / "summary.csv", [serving, one_rail]),
                     single_server_price_source="measured")
    with pytest.raises(MeasuredCCOutOfRangeError):
        backend.predict_dp_rows("allgather", dp_rows, row_bytes, graph, "ATTN_DP")
    assert htsim_calls == []


def test_a_rail_count_that_contradicts_its_group_list_is_rejected(tmp_path, htsim_calls):
    """A row that records eight DP rails must list eight groups, or a one-rail timing would pass for a serving price."""
    with DP_TABLE.open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream)
                if row["op"] == "all_gatherv" and row["group_size"] == "2"]
    serving = next(row for row in rows if row["concurrent_dp_rails"] == "8")
    one_rail = dict(next(row for row in rows if row["concurrent_dp_rails"] == "1"),
                    group_ranks="[[0, 4]]", participating_ranks="0/4", concurrent_dp_rails="8")
    table = _write_table(tmp_path / "summary.csv", [serving, one_rail])
    with pytest.raises(ValueError, match="summary.csv:3: group_ranks"):
        _htsim(tmp_path, servers=1, attn_tp=4, attn_dp=2, table=table, single_server_price_source="measured")


@pytest.mark.parametrize("ranks", [
    {"group_ranks": "[]"},
    {"group_ranks": "[[0]]"},
    {"group_ranks": json.dumps([[0] * 8])},
    {"group_ranks": json.dumps([list(range(-8, 0))])},
    {"group_ranks": json.dumps([[rank / 2 for rank in range(8)]])},
    {"group_ranks": json.dumps(["01234567"])},
    {"group_ranks": json.dumps([list(range(8)), list(range(8))])},
    {"group_ranks": json.dumps([list(range(8))]), "participating_ranks": "0/8"},
])
def test_rank_lists_that_do_not_name_a_whole_group_are_rejected(tmp_path, htsim_calls, ranks):
    table = _write_table(tmp_path / "summary.csv", [dict(_row(), **ranks)])
    with pytest.raises(ValueError, match="summary.csv:2: group_ranks"):
        _htsim(tmp_path, servers=1, attn_tp=4, attn_dp=2, table=table, single_server_price_source="measured")


@pytest.mark.parametrize("ranks", [
    {"group_ranks": "["},
    {"group_ranks": json.dumps([list(range(8))]), "participating_ranks": "0/x"},
])
def test_unreadable_rank_fields_name_their_line_in_the_file(tmp_path, htsim_calls, ranks):
    from tests.helpers.provenance_fixtures import stage_existing_test_files

    table = _write_table(tmp_path / "summary.csv", [dict(_row(), **ranks)])
    table.write_text(table.read_text().replace("\n", "\n\n", 1))
    stage_existing_test_files([table], producer_family="collectives", measurement_family="CUDA_EVENT")
    with pytest.raises(ValueError, match="summary.csv:3: unreadable group_ranks"):
        _htsim(tmp_path, servers=1, attn_tp=4, attn_dp=2, table=table, single_server_price_source="measured")


def test_a_row_measured_across_servers_is_validated_before_it_is_set_aside(tmp_path, htsim_calls):
    with DP_TABLE.open(newline="") as stream:
        row = next(row for row in csv.DictReader(stream)
                   if row["group"] == "dp" and row["concurrent_dp_rails"] == "8")
    table = _write_table(tmp_path / "summary.csv", [dict(row, max_output_bytes="1")])
    with pytest.raises(ValueError, match="summary.csv:2: inconsistent DP rows"):
        _measured(table)
    with pytest.raises(ValueError, match="summary.csv:2: inconsistent DP rows"):
        _htsim(tmp_path, servers=1, attn_tp=4, attn_dp=2, table=table, single_server_price_source="measured")


def test_a_held_out_row_measured_across_servers_is_no_coverage(tmp_path, htsim_calls):
    row = dict(_row(), scenario="eager_single_active_t8_r1", group_ranks=json.dumps([[0, 1, 2, 3, 8, 9, 10, 11]]))
    table = _write_table(tmp_path / "summary.csv", [row])
    with pytest.raises(ValueError, match="no device collective curves"):
        _htsim(tmp_path, servers=1, attn_tp=4, attn_dp=2, table=table, single_server_price_source="measured")


def test_a_table_error_names_its_line_in_the_file(tmp_path, htsim_calls):
    spanning = dict(_row(), group_ranks=json.dumps([[0, 1, 2, 3, 8, 9, 10, 11]]))
    table = _write_table(tmp_path / "summary.csv", [spanning, _row(size=200, time_us=0.0)])
    table.write_text(table.read_text().replace("\n", "\n\n", 1))
    from tests.helpers.provenance_fixtures import stage_existing_test_files
    stage_existing_test_files([table], producer_family="collectives", measurement_family="CUDA_EVENT")
    with pytest.raises(ValueError, match="summary.csv:4: invalid measured row"):
        _htsim(tmp_path, servers=1, attn_tp=4, attn_dp=2, table=table, single_server_price_source="measured")


PP_SEND = get_comm_operator("pipeline_parallel_send_recv")


def _send_through_predictor(backend, stage):
    """The registered pipeline send, priced from `stage` by a predictor over `backend`."""
    predictor = _predictor()
    predictor._cc_backend = backend
    return predictor._predict_comm_operator_with_context(PP_SEND, replace(_comm_context(), pipeline_stage=stage))


TP4_PP4_ON_TWO_SERVERS = dict(servers=2, attn_tp=4, attn_dp=1, pp=4)
# Each stage fills one of four servers, so every send between stages crosses servers.
# With two servers under each ToR, only the send from stage 1 to stage 2 leaves its ToR.
TP8_PP4_ON_FOUR_SERVERS = dict(servers=4, attn_tp=8, attn_dp=1, pp=4, topology_servers_per_tor=2)
TP8_DP2_ON_TWO_SERVERS = dict(servers=2, attn_tp=8, attn_dp=2)


@pytest.mark.parametrize("layout, stage, ranks, one_server", [
    (TP4_PP4_ON_TWO_SERVERS, 0, [0, 4], True),
    (TP4_PP4_ON_TWO_SERVERS, 1, [4, 8], False),
    (TP4_PP4_ON_TWO_SERVERS, 2, [8, 12], True),
    (TP8_PP4_ON_FOUR_SERVERS, 0, [0, 8], False),
    (TP8_PP4_ON_FOUR_SERVERS, 1, [8, 16], False),
    (TP8_PP4_ON_FOUR_SERVERS, 2, [16, 24], False),
])
def test_a_pipeline_send_is_placed_between_its_own_stages(tmp_path, htsim_calls, layout, stage, ranks, one_server):
    """Under both sources and on both call paths, the send from `stage` goes to the first rank of `stage + 1`."""
    htsim = _htsim(tmp_path / "htsim", table=TP_TABLE, **layout)
    assert _send_through_predictor(htsim, stage) == HTSIM_MS
    assert htsim.predict_send_recv(8192, comm_domain="PP", source_stage=stage) == HTSIM_MS
    measured = _htsim(tmp_path / "measured", table=TP_TABLE, single_server_price_source="measured", **layout)
    if one_server:
        with pytest.raises(MeasuredCCOutOfRangeError):
            _send_through_predictor(measured, stage)
        with pytest.raises(MeasuredCCOutOfRangeError):
            measured.predict_send_recv(8192, comm_domain="PP", source_stage=stage)
    else:
        assert _send_through_predictor(measured, stage) == HTSIM_MS
        assert measured.predict_send_recv(8192, comm_domain="PP", source_stage=stage) == HTSIM_MS
    assert [scenario["collective"]["participant_ranks"] for scenario in htsim_calls] == [ranks] * (
        2 if one_server else 4)


@pytest.mark.parametrize("source", ["htsim", "measured"])
def test_the_predictor_names_a_missing_pipeline_stage_before_any_measured_table(tmp_path, htsim_calls, source):
    """Stage 0 of TP4 x PP4 sits in one server, so the measured source would otherwise look up its table."""
    pipeline = _htsim(tmp_path / "pp", table=TP_TABLE, single_server_price_source=source, **TP4_PP4_ON_TWO_SERVERS)
    with pytest.raises(ValueError, match="a pipeline send needs the stage it leaves from"):
        _send_through_predictor(pipeline, None)
    data_parallel = _predictor()
    data_parallel._cc_backend = _htsim(tmp_path / "dp", table=TP_TABLE, single_server_price_source=source,
                                       **TP8_DP2_ON_TWO_SERVERS)
    assert data_parallel.predict_p2p_time(8192, ClusterType.DECODE, comm_domain="DP") == HTSIM_MS
    assert [scenario["collective"]["participant_ranks"] for scenario in htsim_calls] == [[0, 8]]


def test_the_four_server_pipeline_puts_two_servers_under_each_tor(tmp_path, htsim_calls):
    backend = _htsim(tmp_path, table=TP_TABLE, **TP8_PP4_ON_FOUR_SERVERS)
    assert backend.predict_send_recv(8192, comm_domain="PP", source_stage=1) == HTSIM_MS
    assert [(scenario["topology"]["servers_per_tor"], scenario["collective"]["participant_ranks"])
            for scenario in htsim_calls] == [(2, [8, 16])]


def test_each_stage_pair_is_its_own_native_prediction(tmp_path, htsim_calls):
    backend = _htsim(tmp_path, table=TP_TABLE, **TP4_PP4_ON_TWO_SERVERS)
    for stage in (0, 1, 2, 0, 1):
        assert backend.predict_send_recv(8192, comm_domain="PP", source_stage=stage) == HTSIM_MS
    assert [scenario["collective"]["participant_ranks"] for scenario in htsim_calls] == [[0, 4], [4, 8], [8, 12]]


@pytest.mark.parametrize("source", ["htsim", "measured"])
def test_a_pipeline_send_needs_a_next_stage_and_its_own_stage(tmp_path, htsim_calls, source):
    backend = _htsim(tmp_path / "pp4", table=TP_TABLE, single_server_price_source=source, **TP4_PP4_ON_TWO_SERVERS)
    for stage in (3, -1, 0.5, True):
        with pytest.raises(ValueError, match=f"pipeline stage {stage!r} does not send in a 4-stage pipeline"):
            backend.predict_send_recv(8192, comm_domain="PP", source_stage=stage)
    with pytest.raises(ValueError, match="needs the stage it leaves from"):
        backend.predict_send_recv(8192, comm_domain="PP")
    one_stage = _htsim(tmp_path / "pp1", servers=1, attn_tp=8, attn_dp=1, table=TP_TABLE,
                       single_server_price_source=source)
    for stage in (0, -1):
        with pytest.raises(ValueError, match=f"pipeline stage {stage} does not send in a 1-stage pipeline"):
            one_stage.predict_send_recv(8192, comm_domain="PP", source_stage=stage)
    assert htsim_calls == []


@pytest.mark.parametrize("source", ["htsim", "measured"])
def test_only_a_send_on_the_pp_domain_needs_a_stage(tmp_path, htsim_calls, source):
    """Another call on the PP domain starts at the first stage; a send on another domain takes no stage."""
    pipeline = _htsim(tmp_path / "pp", table=TP_TABLE, single_server_price_source=source, **TP8_PP4_ON_FOUR_SERVERS)
    assert pipeline.predict_allgather(8192, 2, comm_domain="PP") == HTSIM_MS
    data_parallel = _htsim(tmp_path / "dp", table=TP_TABLE, single_server_price_source=source,
                           **TP8_DP2_ON_TWO_SERVERS)
    assert data_parallel.predict_send_recv(8192, comm_domain="DP") == HTSIM_MS
    assert [scenario["collective"]["participant_ranks"] for scenario in htsim_calls] == [[0, 8], [0, 8]]


@pytest.mark.parametrize("source", ["htsim", "measured"])
@pytest.mark.parametrize("selectors", [
    dict(p2p_direction="1->0"), dict(p2p_direction="bidir"), dict(p2p_src_index=1, p2p_dst_index=0),
])
def test_a_pipeline_send_is_one_forward_flow_whatever_the_p2p_selectors(
    tmp_path, htsim_calls, source, selectors,
):
    """Selectors for another flow are rejected before the price source is chosen; other sends keep them."""
    pipeline = _htsim(tmp_path / "pp", table=TP_TABLE, single_server_price_source=source,
                      **TP4_PP4_ON_TWO_SERVERS, **selectors)
    for stage in (0, 1):
        with pytest.raises(ValueError, match="one flow from its stage to the next"):
            pipeline.predict_send_recv(8192, comm_domain="PP", source_stage=stage)
    data_parallel = _htsim(tmp_path / "dp", table=TP_TABLE, single_server_price_source=source,
                           **TP8_DP2_ON_TWO_SERVERS, **selectors)
    assert data_parallel.predict_send_recv(8192, comm_domain="DP") == HTSIM_MS
    [scenario] = htsim_calls
    assert {key: scenario["collective"][key] for key in selectors} == selectors


@pytest.mark.parametrize("source", ["htsim", "measured"])
@pytest.mark.parametrize("src, dst", [(0.5, 1.5), (0.0, 1.0), (False, True)])
def test_a_pipeline_send_compares_its_selectors_as_given(tmp_path, htsim_calls, source, src, dst):
    """Indices that are not whole ints would stand for the forward pair later; they are rejected as given."""
    pipeline = _htsim(tmp_path, table=TP_TABLE, single_server_price_source=source,
                      **TP4_PP4_ON_TWO_SERVERS, p2p_src_index=src, p2p_dst_index=dst)
    with pytest.raises(ValueError, match=f"got p2p_src_index={src!r}, p2p_dst_index={dst!r}"):
        pipeline.predict_send_recv(8192, comm_domain="PP", source_stage=1)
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
    ctx = SimpleNamespace(pipeline_stage=None)
    assert measured_collective_time(operator, ctx, backend, size, cuda_graph=False) == pytest.approx(1.5 * raw)
    assert measured_collective_time(operator, ctx, _tp_pod(tmp_path / "htsim", source="htsim"), size) is None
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


def test_with_the_nvlink_hop_model_a_cross_server_group_gets_the_same_htsim_call(tmp_path, htsim_calls):
    config = dict(intra_server_model="nvlink_analytic", nvlink_allreduce_launch_overhead_us=3.0)
    measured = _measured(TP_TABLE)
    size = _smallest_size(measured, ("all_reduce", "tp", 8, False))
    routed = _tp_pod(tmp_path, **config)
    assert routed.predict_allreduce(size, 8, comm_domain="ATTN_TP", cuda_graph=False) == measured.predict_allreduce(
        size, 8, comm_domain="ATTN_TP", cuda_graph=False)
    htsim = _tp_pod(tmp_path, source="htsim", **config)
    for backend in (routed, htsim):
        assert backend.predict_allgather(395264, 32, comm_domain="EP") == HTSIM_MS
        assert backend.predict_reduce_scatter(16384, 32, comm_domain="EP") == HTSIM_MS
    assert len(htsim_calls) == 4
    assert htsim_calls[:2] == htsim_calls[2:]
    assert routed.estimate_intra_server_allreduce_launch_overhead_ms(num_devices=32, comm_domain="EP") == (
        htsim.estimate_intra_server_allreduce_launch_overhead_ms(num_devices=32, comm_domain="EP"))


def test_an_unknown_source_is_rejected():
    with pytest.raises(ValueError, match="single_server_price_source"):
        CollectiveSimCCBackendConfig(single_server_price_source="nccl")


def test_the_table_path_defaults_to_the_measured_backend_template():
    assert CollectiveSimCCBackendConfig().summary_csv_path == MeasuredCCBackendConfig().summary_csv_path
