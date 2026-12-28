"""The Frontier rank operand matches physical shards and the backend prices it once."""
import json
from math import lcm
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from frontier.cc_backend.backends.measured_cc_backend import MeasuredCCOutOfRangeError
from frontier.execution_time_predictor.step5_moe_curves import _validate_cross_server_dp_admission
from frontier.operators.families import get_comm_operator
from frontier.operators.sequence_parallel_moe import supports_ranked_collectives
from frontier.scheduler.utils.ep_wave_inputs import DPForwardShape
from frontier.types import ClusterType
from tests.unit.test_collective_scaling_factors import backend as fixed_backend
from tests.unit.test_collective_sim_single_server_route import TP_TABLE, _htsim, _write_table
from tests.unit.test_comm_operator_families import _predictor
from tests.unit.test_dsv4_source_execution import RecordingCCBackend
from tests.unit.test_ep_dispatch_group import BINARY, DISPATCH, SIZES
from tests.unit.test_measured_cc_backend_step5 import _dp_row, _row as _measured_row
from tests.unit.test_moe_all2all_backend import _pricer
from tests.unit.test_sequence_parallel_moe_comm import context

SUBMODULE = BINARY.parents[2] / "python/collective_sim_core"
needs_collective_sim = pytest.mark.skipif(not SUBMODULE.is_dir(), reason="initialize collective-sim")


def cross(tmp_path, **settings):
    return _htsim(tmp_path, servers=2, attn_tp=8, attn_dp=2, table=TP_TABLE, **settings)


def record(backend, monkeypatch):
    runner = Mock(return_value={"predicted_time_ms": 2.5})  # raw_runner_payload is optional
    monkeypatch.setattr(backend._collective_sim, "predict_collective_time", runner)
    return runner


@needs_collective_sim
def test_rank_order_graph_and_tensor_boundaries_are_distinct_lru_keys(tmp_path, monkeypatch):
    backend = cross(tmp_path, prediction_cache_size=2, factors={"decode_dp_allgather": 3.0})
    run = record(backend, monkeypatch)
    a, b = (16, 32), (8, 4)
    for payload, graph in [((a, b), False), ((a, b), True), ((a, b), True), ((b, a), False), ((a, b), False)]:
        assert backend.predict_ranked_collective("allgather", payload, 2, comm_domain="ATTN_DP", cuda_graph=graph) == 7.5
    assert list(backend._prediction_cache) == [
        ("allgather", payload, False, "DP", (0, 8), (8, 1, 2, 1)) for payload in ((b, a), (a, b))]
    assert [c.args[0]["collective"]["rank_tensor_bytes"] for c in run.call_args_list] == [(a, b), (a, b), (b, a), (a, b)]
    for call in run.call_args_list:
        spec = call.args[0]["collective"]
        assert "tensor_bytes" not in spec and "participant_ranks" not in spec and spec["domain_dims"] == ["DP"]
    stats = backend.get_runtime_stats()
    assert (stats["calls"], stats["resident_keys"], stats["hits"], stats["misses"], stats["evictions"], stats["runner_launches"]) == (5, 2, 1, 4, 2, 4)
    assert not hasattr(backend, "_distinct_keys")
    assert stats["total_wall_s"] >= stats["cold_runner_wall_s"] > 0
    for extra in range(1, 8):
        backend.predict_ranked_collective("allgather", ((extra * 16, 32), (8, 4)), 2, comm_domain="ATTN_DP", cuda_graph=False)
    assert len(backend._prediction_cache) == 2
    assert backend.get_runtime_stats()["resident_keys"] == 2


@needs_collective_sim
def test_scalar_dp_combine_and_ranked_api_share_one_unscaled_price(tmp_path, monkeypatch):
    backend = cross(tmp_path, factors={"decode_dp_reduce_scatter": 2})
    run = record(backend, monkeypatch)
    assert backend.predict_dp_rows("reduce_scatter", (4, 1), 8192, True, "ATTN_DP") == 5
    assert backend.predict_ranked_collective("reduce_scatter", ((32768,), (8192,)), 2,
                                             comm_domain="ATTN_DP", cuda_graph=True) == 5
    with pytest.raises(NotImplementedError, match="per-tensor"):
        backend.predict_dp_rows("allgather", (4, 1), 4288, True, "ATTN_DP")
    run.assert_called_once()
    assert run.call_args.args[0]["collective"]["kind"] == "reducescatter"


@needs_collective_sim
def test_allreduce_separates_graph_mode_without_a_synthetic_charge(tmp_path, monkeypatch):
    backend = cross(tmp_path)
    run = record(backend, monkeypatch)
    for mode in (False, True, True):
        assert backend.predict_allreduce(256, 2, comm_domain="ATTN_DP", cuda_graph=mode) == 2.5
    assert run.call_count == 2 and {key[:3] for key in backend._prediction_cache} == {
        ("allreduce", 256, False), ("allreduce", 256, True)}


@needs_collective_sim
def test_singleton_and_invalid_ranked_operands_leave_all_stats_unchanged(tmp_path):
    backend = cross(tmp_path, nchannels=16)
    before = backend.get_prediction_cache_stats(), backend.get_runtime_stats()
    assert backend.predict_ranked_collective("allgather", ((100,),), 1, comm_domain="EP") == 0
    for payload in ((), ((1,),), ((True,), (1,)), ((8,), (0, 1))):
        with pytest.raises(ValueError, match="rank_tensor_bytes"):
            backend.predict_ranked_collective("allgather", payload, 2, comm_domain="EP")
    with pytest.raises(ValueError, match="one-plan bound"):
        backend.predict_ranked_collective("allgather", ((8,) * 11,) * 2, 2, comm_domain="ATTN_DP")
    assert (backend.get_prediction_cache_stats(), backend.get_runtime_stats()) == before


@needs_collective_sim
@pytest.mark.parametrize("domain", ["ATTN_DP", "DP", " dp "])
def test_measured_uniform_dp_uses_graph_curve_and_never_runs_unequal_or_uncovered(tmp_path, monkeypatch, domain):
    groups = json.dumps([[0, 4], [1, 5], [2, 6], [3, 7]])
    table = _write_table(tmp_path / "measured.csv", [
        dict(_dp_row("all_gatherv", [2, 2], width, us, graph, rails=4), group_ranks=groups)
        for width, graph, us in ((8256, True, 30), (8256, False, 10), (4288, False, 20))
    ])
    backend = _htsim(tmp_path, servers=1, attn_dp=2, attn_tp=4, table=table, single_server_price_source="measured",
                     allgather_model="hierarchical", factors={"decode_dp_allgather": 2})
    runner = record(backend, monkeypatch)
    one = (8192, 32, 32)
    two = tuple(2*v for v in one)
    for graph, expected in ((True, .060), (False, .020)):
        assert backend.predict_ranked_collective("allgather", (two, two), 2, comm_domain=domain, cuda_graph=graph) == expected
        assert backend.predict_dp_rows("allgather", (2, 2), 8256, graph, domain) == expected
    with pytest.raises(MeasuredCCOutOfRangeError):
        backend.predict_ranked_collective("allgather", (one, one), 2, comm_domain=domain)
    # A scalar divisible by both recorded DP row widths cannot identify the measured tensor layout.
    ambiguous = (lcm(8256, 4288),)
    with pytest.raises(MeasuredCCOutOfRangeError, match="ambiguous.*4288.*8256"):
        backend.predict_ranked_collective("allgather", (ambiguous, ambiguous), 2, comm_domain=domain)
    with pytest.raises(MeasuredCCOutOfRangeError, match="zero"):
        backend.predict_ranked_collective("allgather", ((16512, 0),) * 2, 2, comm_domain=domain, cuda_graph=True)
    with pytest.raises(NotImplementedError, match="Unequal measured"):
        backend.predict_ranked_collective("allgather", (one, two), 2, comm_domain=domain)
    assert backend.ranked_collective_diagnostics("allgather", (two, two), 2, comm_domain=domain) == {}
    runner.assert_not_called()


@needs_collective_sim
def test_measured_uniform_dp_reduce_scatter_aliases_graph_and_ambiguous_widths(tmp_path, monkeypatch):
    groups = json.dumps([[0, 4], [1, 5], [2, 6], [3, 7]])
    table = _write_table(tmp_path / "measured_rs.csv", [
        dict(_dp_row("reduce_scatterv", tokens, width, us, graph, rails=4), group_ranks=groups)
        for tokens, width, graph, us in (
            ([3, 3], 4096, True, 12),
            ([4, 4], 4096, True, 18),
            ([2, 2], 8192, True, 30),
            ([2, 2], 8192, False, 10),
            ([4, 4], 8192, False, 20),
        )
    ])
    backend = _htsim(
        tmp_path, servers=1, attn_dp=2, attn_tp=4, table=table, single_server_price_source="measured",
        reducescatter_model="hierarchical", factors={"decode_dp_reduce_scatter": 2},
    )
    runner = record(backend, monkeypatch)
    for domain in ("ATTN_DP", "DP"):
        for size, graph, expected in [(16384, False, .020), (32768, False, .040), (12288, True, .024)]:
            assert backend.predict_ranked_collective(
                "reduce_scatter", ((size,),) * 2, 2, comm_domain=domain, cuda_graph=graph) == pytest.approx(expected)
        with pytest.raises(MeasuredCCOutOfRangeError, match="ambiguous.*4096.*8192") as error:
            backend.predict_ranked_collective("reduce_scatter", ((16384,),) * 2, 2, comm_domain=domain, cuda_graph=True)
        assert error.value.requested_bytes == 32768
        with pytest.raises(MeasuredCCOutOfRangeError, match="no measured coverage"):
            backend.predict_ranked_collective("reduce_scatter", ((0,),) * 2, 2, comm_domain=domain, cuda_graph=True)
    runner.assert_not_called()


@needs_collective_sim
def test_measured_uniform_non_dp_keeps_curve_lookup_and_zero_size_behavior(tmp_path, monkeypatch):
    ep_groups = json.dumps([list(range(8))])
    tp_groups = json.dumps([[0, 1, 2, 3], [4, 5, 6, 7]])
    table = _write_table(tmp_path / "measured_non_dp.csv", [
        dict(_measured_row(8256, 40.0), call="ep_all_gatherv", op="all_gatherv", group="ep",
             group_size=8, group_ranks=ep_groups),
        dict(_measured_row(8192, 25.0), call="ep_reduce_scatterv", op="reduce_scatterv", group="ep",
             group_size=8, group_ranks=ep_groups),
        dict(_measured_row(4096, 15.0), call="tp_all_gather", op="all_gather", group="tp",
             group_size=4, group_ranks=tp_groups),
        dict(_measured_row(4096, 12.0), call="tp_reduce_scatter", op="reduce_scatter", group="tp",
             group_size=4, group_ranks=tp_groups),
    ])
    backend = _htsim(
        tmp_path, servers=1, attn_dp=2, attn_tp=4, table=table, single_server_price_source="measured",
        factors={},
    )
    runner = record(backend, monkeypatch)
    for graph in (False, True):
        for domain in ("EP", "MOE_EP", " ep "):
            assert backend.predict_ranked_collective(
                "allgather", ((8192, 32, 32),) * 8, 8, comm_domain=domain, cuda_graph=graph) == pytest.approx(.040)
            assert backend.predict_ranked_collective(
                "reduce_scatter", ((1024,),) * 8, 8, comm_domain=domain, cuda_graph=graph) == pytest.approx(.025)
        assert backend.predict_ranked_collective(
            "allgather", ((4096,),) * 4, 4, comm_domain="ATTN_TP", cuda_graph=graph) == pytest.approx(.015)
        assert backend.predict_ranked_collective(
            "reduce_scatter", ((1024,),) * 4, 4, comm_domain="ATTN_TP", cuda_graph=graph) == pytest.approx(.012)
    with pytest.raises(MeasuredCCOutOfRangeError, match="no measured coverage") as zero_err:
        backend.predict_ranked_collective("allgather", ((0,),) * 8, 8, comm_domain="EP")
    assert zero_err.value.requested_bytes == 0 and zero_err.value.covered_range == (8256, 8256)
    with pytest.raises(MeasuredCCOutOfRangeError, match="no measured coverage") as oob_err:
        backend.predict_ranked_collective("allgather", ((1024,),) * 8, 8, comm_domain="EP")
    assert oob_err.value.requested_bytes == 1024 and oob_err.value.covered_range == (8256, 8256)
    with pytest.raises(NotImplementedError, match="Unequal measured"):
        backend.predict_ranked_collective("allgather", ((8256,),) * 7 + ((4096,),), 8, comm_domain="EP")
    # Zero-width components and unsupported multi-tensor layouts must fail closed instead of summing.
    for domain, n, payload in (
        ("EP", 8, ((8256, 0),) * 8),
        ("EP", 8, ((8192, 0, 32),) * 8),
        ("EP", 8, ((0, 0),) * 8),
        ("ATTN_TP", 4, ((4096, 0),) * 4),
    ):
        with pytest.raises(MeasuredCCOutOfRangeError, match="zero tensor component"):
            backend.predict_ranked_collective("allgather", payload, n, comm_domain=domain)
    for op, domain, n, payload in (
        ("allgather", "ATTN_TP", 4, ((2048, 2048),) * 4),
        ("allgather", "EP", 8, ((4128, 4128),) * 8),
        ("reduce_scatter", "ATTN_TP", 4, ((512, 512),) * 4),
        ("reduce_scatter", "EP", 8, ((512, 512),) * 8),
    ):
        with pytest.raises(MeasuredCCOutOfRangeError):
            backend.predict_ranked_collective(op, payload, n, comm_domain=domain)
    runner.assert_not_called()


@needs_collective_sim
def test_measured_single_server_tp_alias_and_dp_tensor_count_and_row_validation(tmp_path, monkeypatch):
    tp_groups = json.dumps([[0, 1, 2, 3]])
    dp_groups = json.dumps([[0, 4], [1, 5], [2, 6], [3, 7]])
    tp_table = _write_table(tmp_path / "measured_tp.csv", [
        dict(_measured_row(4096, 18.0), call="tp_all_reduce", op="all_reduce", group="tp",
             group_size=4, cuda_graph="False", group_ranks=tp_groups),
        dict(_measured_row(4096, 15.0), call="tp_all_gather", op="all_gather", group="tp",
             group_size=4, group_ranks=tp_groups),
        dict(_measured_row(4096, 12.0), call="tp_reduce_scatter", op="reduce_scatter", group="tp",
             group_size=4, group_ranks=tp_groups),
    ])
    from frontier.cc_backend.backends.collective_sim_cc_backend import CollectiveSimCCBackend
    from frontier.cc_backend.cc_backend_config import CollectiveSimCCBackendConfig

    # Static layout (no runtime parallelism metadata) makes comm_domain="TP" unambiguous.
    tp_cfg = CollectiveSimCCBackendConfig(
        cluster_servers=1, cluster_gpus_per_server=4,
        parallel_tp=4, parallel_cp=1, parallel_dp=1, parallel_ep=1,
        runner_out_dir=str(tmp_path / "runner_tp"),
        summary_csv_path=str(tp_table),
        single_server_price_source="measured",
        collective_scaling_factors={},
    )
    tp_backend = CollectiveSimCCBackend(tp_cfg, ClusterType.DECODE, "h800", "h800_dgx", 4)
    tp_runner = record(tp_backend, monkeypatch)
    for domain in ("TP", " tp ", "ATTN_TP"):
        assert tp_backend.predict_allreduce(4096, 4, comm_domain=domain, cuda_graph=False) == pytest.approx(.018)
        assert tp_backend.predict_allgather(4096, 4, comm_domain=domain) == pytest.approx(.015)
        assert tp_backend.predict_allgather_group((2048, 2048), 4, comm_domain=domain) == pytest.approx(.015)
        assert tp_backend.predict_reduce_scatter(4096, 4, comm_domain=domain) == pytest.approx(.012)
        assert tp_backend.predict_ranked_collective("allgather", ((4096,),) * 4, 4, comm_domain=domain) == pytest.approx(.015)
        assert tp_backend.predict_ranked_collective("reduce_scatter", ((1024,),) * 4, 4, comm_domain=domain) == pytest.approx(.012)
    with pytest.raises(MeasuredCCOutOfRangeError) as moe_err:
        tp_backend.predict_ranked_collective("allgather", ((4096,),) * 4, 4, comm_domain="MOE_TP")
    assert moe_err.value.covered_range is None
    ffn_backend = CollectiveSimCCBackend(tp_cfg, ClusterType.DECODE_FFN, "h800", "h800_dgx", 4)
    with pytest.raises(MeasuredCCOutOfRangeError) as ffn_err:
        ffn_backend.predict_ranked_collective("allgather", ((4096,),) * 4, 4, comm_domain="TP")
    assert ffn_err.value.covered_range is None
    tp_runner.assert_not_called()

    dp_table = _write_table(tmp_path / "measured_dp_shapes.csv", [
        dict(_dp_row("all_gatherv", [2, 2], 8256, 20, False, rails=4), group_ranks=dp_groups),
        dict(_dp_row("reduce_scatterv", [2, 2], 8192, 10, False, rails=4), group_ranks=dp_groups),
    ])
    dp_backend = _htsim(
        tmp_path, servers=1, attn_dp=2, attn_tp=4, table=dp_table,
        single_server_price_source="measured", factors={},
    )
    dp_runner = record(dp_backend, monkeypatch)
    # 2-tensor DP allgather and multi-tensor DP reduce_scatter must fail closed instead of aliasing.
    with pytest.raises(MeasuredCCOutOfRangeError, match="tensor count"):
        dp_backend.predict_ranked_collective("allgather", ((8256, 8256),) * 2, 2, comm_domain="ATTN_DP")
    with pytest.raises(MeasuredCCOutOfRangeError, match="multi-tensor reduce_scatter"):
        dp_backend.predict_ranked_collective("reduce_scatter", ((8192, 8192),) * 2, 2, comm_domain="ATTN_DP")
    # predict_dp_rows validates domain, exact integer rows (no bools/negatives), and positive exact integer row_bytes.
    for bad_call in (
        ("allgather", (2, 2), 8256, False, "ATTN_TP"),
        ("allgather", (), 8256, False, "ATTN_DP"),
        ("allgather", (True, 2), 8256, False, "ATTN_DP"),
        ("allgather", (-1, 2), 8256, False, "ATTN_DP"),
        ("allgather", (2, 2), 0, False, "ATTN_DP"),
        ("allgather", (2, 2), True, False, "ATTN_DP"),
    ):
        with pytest.raises(ValueError):
            dp_backend.predict_dp_rows(*bad_call)
    dp_runner.assert_not_called()


@needs_collective_sim
def test_one_server_htsim_ranked_dp_rejected_by_pricing_and_diagnostics(tmp_path, monkeypatch):
    backend = _htsim(
        tmp_path, servers=1, attn_dp=2, attn_tp=4, table=TP_TABLE, single_server_price_source="htsim",
    )
    runner = record(backend, monkeypatch)
    for method in (backend.predict_ranked_collective, backend.ranked_collective_diagnostics):
        with pytest.raises(NotImplementedError, match="complete cross-server"):
            method("reduce_scatter", ((4096,),) * 2, 2, comm_domain="DP")
    runner.assert_not_called()


@pytest.mark.parametrize("backend", [Mock(), SimpleNamespace(), RecordingCCBackend(), fixed_backend(ClusterType.DECODE, {})])
def test_only_class_declared_ranked_backends_opt_in(backend):
    backend.predict_ranked_collective = Mock()
    assert not supports_ranked_collectives(backend)


@needs_collective_sim
@pytest.mark.parametrize("layer,dispatch_bytes", [(88, 8256), (3, 4288)], ids=["bf16", "fp8"])
def test_step_predictor_prices_unequal_dp_rows_on_one_server(tmp_path, monkeypatch, layer, dispatch_bytes):
    rows = (6, 1)
    groups = json.dumps([[0, 4], [1, 5], [2, 6], [3, 7]])
    table = _write_table(tmp_path / "measured.csv", [
        dict(_dp_row("all_gatherv", rows, dispatch_bytes, 25, rails=4), group_ranks=groups),
        dict(_dp_row("reduce_scatterv", rows, 8192, 10, rails=4), group_ranks=groups),
    ])
    pricer = _pricer(layer)
    backend = pricer._cc_backend = _htsim(
        tmp_path, servers=1, attn_tp=4, attn_dp=2, table=table, single_server_price_source="measured",
        factors={"decode_dp_allgather": 2, "decode_dp_reduce_scatter": 3},
    )
    runner = record(backend, monkeypatch)
    times = pricer._predict_dp_dispatch_combine_times(SimpleNamespace(dp_forward_shape=DPForwardShape(rows, False)))
    assert times[DISPATCH] == backend.predict_dp_rows("allgather", rows, dispatch_bytes, False, "ATTN_DP") == .050
    assert times["expert_parallel_alltoall_combine"] == backend.predict_dp_rows(
        "reduce_scatter", rows, 8192, False, "ATTN_DP") == .030
    runner.assert_not_called()


@needs_collective_sim
@pytest.mark.parametrize("layer,widths", [(3, (4096, 32, 32, 128)), (88, (8192, 32, 32))])
def test_step_predictor_keeps_native_tensor_layout(tmp_path, monkeypatch, layer, widths):
    pricer = _pricer(layer)  # has no _cluster_type
    backend = pricer._cc_backend = cross(tmp_path)
    run = record(backend, monkeypatch)
    pricer._predict_dp_dispatch_combine_times(SimpleNamespace(dp_forward_shape=DPForwardShape((6, 1), False)))
    specs = [call.args[0]["collective"] for call in run.call_args_list]
    assert [c["rank_tensor_bytes"] for c in specs] == [(tuple(x*6 for x in widths), widths), ((49152,), (8192,))]


@needs_collective_sim
@pytest.mark.parametrize("name,graph,lanes", [(DISPATCH, False, [65, 8, 1, 16]),
    ("expert_parallel_alltoall_combine", False, [65, 8, 1, 16]), (DISPATCH, True, [8]*4),
    ("expert_parallel_alltoall_combine", True, [8]*4)])
def test_ep_predictor_expands_dp_then_tp(tmp_path, monkeypatch, name, graph, lanes):
    ctx = context(lanes[0], lanes=lanes)
    predictor = _predictor()
    backend = predictor._cc_backend = _htsim(tmp_path, servers=4, attn_dp=4, attn_tp=8, table=TP_TABLE)
    monkeypatch.setattr(predictor, "_replays_cuda_graph", lambda batch: graph)
    run = record(backend, monkeypatch)
    assert predictor._predict_comm_operator_with_context(get_comm_operator(name), ctx) == 2.5
    spec = run.call_args.args[0]["collective"]
    widths = SIZES if name == DISPATCH else SIZES[:1]
    assert spec["rank_tensor_bytes"] == tuple(tuple(((n+7)//8)*w for w in widths) for n in lanes for _ in range(8))
    assert spec["participant_ranks"] == list(range(32)) and next(iter(backend._prediction_cache))[2] == graph


@needs_collective_sim
@pytest.mark.parametrize("model", ["ring_steps", "hierarchical"])
def test_ep_combine_uniform_replay_keeps_graph_key_and_scalar_shard(tmp_path, monkeypatch, model):
    predictor = _predictor()
    backend = predictor._cc_backend = _htsim(
        tmp_path, servers=4, attn_dp=4, attn_tp=8, table=TP_TABLE,
        reducescatter_model=model, factors={"decode_ep_reduce_scatter": 2},
    )
    run = record(backend, monkeypatch)
    combine = get_comm_operator("expert_parallel_alltoall_combine")
    for graph in (False, True, True):
        monkeypatch.setattr(predictor, "_replays_cuda_graph", lambda batch: graph)
        assert predictor._predict_comm_operator_with_context(combine, context(8, lanes=[8] * 4)) == 5
    assert run.call_count == 2
    assert {key[:3] for key in backend._prediction_cache} == {
        ("reducescatter", SIZES[0], False), ("reducescatter", SIZES[0], True)}
    assert backend.ranked_collective_diagnostics(
        "reduce_scatter", ((SIZES[0],),) * 32, 32, comm_domain="EP", cuda_graph=True) == {}

    for shards in (((1,),) * 31 + ((2,),), ((1, 1),) * 32, ((0,),) * 32):
        with pytest.raises(ValueError, match="rank_tensor_bytes requires nccl_ring"):
            backend.predict_ranked_collective("reduce_scatter", shards, 32, comm_domain="EP", cuda_graph=True)
    assert run.call_count == 2


@needs_collective_sim
def test_step_admission_checks_resolved_dp_ranks(tmp_path):
    _validate_cross_server_dp_admission(cross(tmp_path), 2)
    for backend in (cross(tmp_path, placement_order="DP,TP,CP,EP"), cross(tmp_path, allgather_model="hierarchical"), Mock()):
        with pytest.raises(ValueError, match="resolved cross-server DP"):
            _validate_cross_server_dp_admission(backend, 2)


@pytest.mark.skipif(not BINARY.is_file(), reason="requires built collective-sim")
def test_native_dp_reduce_runs_all_eight_rails(tmp_path, monkeypatch):
    backend = cross(tmp_path, runner_stop_on_finished=True)
    native = backend._collective_sim.predict_collective_time
    receipts = []

    def capture(*args, **kwargs):
        result = native(*args, **kwargs)
        receipts.append(result["raw_runner_payload"])
        return result

    monkeypatch.setattr(backend._collective_sim, "predict_collective_time", capture)
    assert backend.predict_dp_rows("reduce_scatter", (5, 1), 8192, False, "ATTN_DP") > 0
    receipt, = receipts
    assert receipt["expected_flows"] == receipt["finished_flows"] > 0
    assert receipt["rank_tensor_bytes"] == [[40960], [8192]] and receipt["tm_total_bytes"] == 8 * (40960 + 8192)
