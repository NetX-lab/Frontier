"""Measured collective lookup, coverage, pooling and opt-in configuration."""

import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from frontier.cc_backend import (
    CCBackendFactory,
    MeasuredCCBackend,
    MeasuredCCBackendConfig,
    MeasuredCCOutOfRangeError,
)
from frontier.cc_backend.cc_backend_config import AnalyticalCCBackendConfig
from frontier.config import AnalyticalKVCacheTransferConfig, ClusterConfig, global_vars
from frontier.config.cluster_role_config import _get_cc_backend_configs
from frontier.entities.cluster import Cluster
from frontier.provenance.admission import AdmissionError
from frontier.types import CCBackendType, ClusterType
from tests.helpers.provenance_fixtures import stage_existing_test_files

ROOT = Path(__file__).resolve().parents[2]
GLM_H800 = ROOT / "data/profiling/vllm/v0.28.0/network/h800_dgx/summary.csv"


@pytest.fixture
def v028_version(monkeypatch):
    """Resolve the default summary template to the v0.28.0 release, whose summary is checked in."""
    monkeypatch.setattr(global_vars, "VLLM_VERSION", "v0.28.0")


def _row(size=100, time_us=10.0):
    return dict(
        scenario="eager_uniform_t8_r1", call="embedding_all_reduce",
        op="all_reduce", group="tp", group_size=8,
        max_input_bytes=size, max_output_bytes=size, last_entry_median_us=time_us,
        median_us=9999.0, cuda_graph=False, tokens_per_dp_rank="8/8",
        launch_median_us=9999.0,
    )


def _backend(tmp_path, rows):
    path = tmp_path / "summary.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=dict.fromkeys(key for row in rows for key in row))
        writer.writeheader()
        writer.writerows(rows)
    stage_existing_test_files([path], producer_family="collectives", measurement_family="CUDA_EVENT")
    return MeasuredCCBackend(
        MeasuredCCBackendConfig(summary_csv_path=str(path)),
        ClusterType.PREFILL, "h800", "h800_dgx", 32,
    )


def _combine(backend, size, devices, rows, comm_domain):
    from frontier.operators.spec import CollectiveImplementation

    return backend.predict_operator_collective(
        "reduce_scatter", CollectiveImplementation.GROUP_COORDINATOR_DIM0,
        size, devices, comm_domain, rows,
    )


def _unequal_ep_row(time_us=339.5, *, dispatch=False):
    row = _row(3440640, time_us)
    row.update(
        scenario="eager_single_active_t256_r1", call="moe_combine_reduce_scatterv",
        op="reduce_scatterv", group="ep", group_size=32,
        tokens_per_dp_rank="256/1/1/1", max_output_bytes=393216,
        kernels="ncclDevKernel_Reduce_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<4096ul>)",
    )
    if dispatch:
        row.update(call="moe_dispatch_all_gatherv", op="all_gatherv",
                   max_input_bytes=395264, max_output_bytes=3458560,
                   kernels="ncclDevKernel_AllGatherV_RING_LL(args)")
    return row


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
    assert backend.describe_curves()[0]["key"] == (op, group, devices, False if op == "all_reduce" else None)


def test_all_reduce_keys_graph_mode_other_collectives_pool_both_and_host_time_is_ignored(tmp_path):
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
    for row in rows:
        row.update(op="all_gather", call=row["call"].replace("all_reduce", "all_gather"))
    backend = _backend(tmp_path, rows)
    assert backend.predict_allgather(100, 8, comm_domain="ATTN_TP") == .04
    assert [c["key"] for c in backend.describe_curves()] == [("all_gather", "tp", 8, None)]


def test_collective_implementations_keep_their_own_curves(tmp_path):
    from frontier.operators.spec import CollectiveImplementation

    rows = [_row(100, time_us) for time_us in (10.0, 20.0, 30.0)]
    for row, (op, call) in zip(rows, [("all_gather", "moe_layer_input_all_gather"),
                                      ("sp_all_gather", "sp_moe_layer_input_all_gather"),
                                      ("all_gather", "logits_all_gather")]):
        row.update(op=op, call=call)
    backend = _backend(tmp_path, rows)
    query = lambda implementation: backend.predict_operator_collective(
        "allgather", implementation, 100, 8, "ATTN_TP")
    assert query(CollectiveImplementation.GROUP_COORDINATOR_DIM0) == .01
    assert query(CollectiveImplementation.VLLM_SEQUENCE_PARALLEL) == .02
    assert query(CollectiveImplementation.GROUP_COORDINATOR_LAST_DIM) == .03
    # A missing implementation stops; it never falls back to another one.
    backend = _backend(tmp_path, rows[:1])
    for implementation in (CollectiveImplementation.VLLM_SEQUENCE_PARALLEL,
                           CollectiveImplementation.GROUP_COORDINATOR_LAST_DIM):
        with pytest.raises(MeasuredCCOutOfRangeError) as caught:
            query(implementation)
        assert caught.value.covered_range is None


def test_uneven_and_cpu_holdouts_stay_out_and_logits_get_separate_curve(tmp_path):
    rows = [_row(), _row(100, 1000), _row(100, 2000), _row(100, 3000)]
    rows[1]["scenario"] = "eager_single_active_t64_r1"
    rows[2].update(group="dp", op="cpu_all_reduce", call="dp_batch_sync_all_reduce")
    rows[3].update(op="all_gather", call="logits_all_gather")
    backend = _backend(tmp_path, rows)
    assert len(backend.describe_curves()) == 2
    assert len(backend.describe_holdouts()) == 1
    assert backend.predict_allreduce(100, 8, comm_domain="ATTN_TP", cuda_graph=False) == .01


def test_uneven_dispatch_uses_exact_ordered_rows_and_caller_supplied_bytes(tmp_path):
    from frontier.operators.spec import CollectiveImplementation

    uniform = _row(395264, 40)
    uniform.update(op="all_gatherv", group="ep", group_size=32)
    backend = _backend(tmp_path, [uniform, _unequal_ep_row(60, dispatch=True)])
    args = ("allgather", CollectiveImplementation.GROUP_COORDINATOR_DIM0)
    assert backend.predict_operator_collective(*args, 395264, 32, "EP", (32, 1, 1, 1)) == .06
    assert backend.predict_allgather(395264, 32, comm_domain="EP") == .04
    for size, rows in [(395265, (32, 1, 1, 1)), (395264, (1, 32, 1, 1))]:
        with pytest.raises(MeasuredCCOutOfRangeError, match="no exact collective measurement"):
            backend.predict_operator_collective(*args, size, 32, "EP", rows)


@pytest.mark.parametrize("domain", ["EP", "MOE_EP"])
def test_unequal_combine_exact_match_pools_samples_without_changing_uniform_curve(tmp_path, domain):
    uniform = _row(3440640, 133.8)
    uniform.update(op="reduce_scatterv", group="ep", group_size=32)
    rows = [uniform, *[_unequal_ep_row(t) for t in (339.0, 339.5, 340.0)]]
    rows[-1].update(scenario="eager_single_active_t256_r2")
    for i, row in enumerate(rows):
        row["pass"] = i
    backend = _backend(tmp_path, rows)
    assert _combine(backend, 3440640, 32, (32, 1, 1, 1), comm_domain=domain) == .3395
    assert backend.predict_reduce_scatter(3440640, 32, comm_domain=domain) == .1338
    assert backend.describe_curves()[0]["point_count"] == 1


@pytest.mark.parametrize("size,rows,devices,domain", [
    (3440641, (32, 1, 1, 1), 32, "EP"),
    (3440640, (31, 2, 1, 1), 32, "EP"),
    (3440640, (1, 32, 1, 1), 32, "EP"),
    (3440640, (32, 1, 1, 1), 16, "EP"),
    (3342336, (16, 16, 1, 1), 32, "EP"),
])
def test_unequal_combine_requires_exact_ordered_rows_bytes_and_group(tmp_path, size, rows, devices, domain):
    backend = _backend(tmp_path, [_row(), _unequal_ep_row()])
    with pytest.raises(MeasuredCCOutOfRangeError, match="unequal SP rows") as caught:
        _combine(backend, size, devices, rows, comm_domain=domain)
    assert caught.value.requested_bytes == size
    assert str(rows) in caught.value.reason


def test_unequal_rows_outside_the_ep_combine_curve_use_no_exact_entry(tmp_path):
    backend = _backend(tmp_path, [_row(), _unequal_ep_row()])
    with pytest.raises(MeasuredCCOutOfRangeError) as caught:
        _combine(backend, 3440640, 32, (32, 1, 1, 1), comm_domain="ATTN_TP")
    assert caught.value.curve_key == ("reduce_scatter", "tp", 32, None)


@pytest.mark.parametrize("change", [
    {"kernels": ""},
    {"kernels": "ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL(args)"},
    {"kernels": "ncclDevKernel_Reduce_Sum_f32_RING_LL(args)"},
    {"kernels": "ncclDevKernel_Reduce_Sum_bf16_RING_LL(args);ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL(args)"},
    {"tokens_per_dp_rank": "256/1/1"},
    {"tokens_per_dp_rank": "256/0/1/1"}, {"group_size": 31},
    {"max_input_bytes": 3440641}, {"max_output_bytes": 393217},
    {"max_input_bytes": 840, "max_output_bytes": 96},
])
def test_invalid_retained_unequal_combine_kernel_or_shape_is_rejected(tmp_path, change):
    row = _unequal_ep_row()
    row.update(change)
    with pytest.raises(ValueError, match="retained SP collective"):
        _backend(tmp_path, [_row(), row])


@pytest.mark.parametrize("change", [
    {"kernels": "ncclDevKernel_AllGather_RING_LL(args)"},
    {"max_input_bytes": 395265},
    {"max_output_bytes": 3458561},
])
def test_invalid_retained_unequal_dispatch_kernel_or_shape_is_rejected(tmp_path, change):
    row = _unequal_ep_row(dispatch=True)
    row.update(change)
    with pytest.raises(ValueError, match="retained SP collective"):
        _backend(tmp_path, [_row(), row])


@pytest.mark.parametrize("dispatch", [False, True])
def test_equal_sp_holdout_stays_out_of_exact_and_uniform_samples(tmp_path, dispatch):
    row = _unequal_ep_row(1000, dispatch=dispatch)
    row.update(tokens_per_dp_rank="1/2/7/8", scenario="eager_single_active_t8_r8",
               max_input_bytes=393216, max_output_bytes=12288,
               kernels="ncclDevKernel_ReduceScatter_Sum_bf16_RING_LL(args)")
    if dispatch:
        row.update(max_input_bytes=12352, max_output_bytes=395264,
                   kernels="ncclDevKernel_AllGather_RING_LL(args)")
    backend = _backend(tmp_path, [_row(), row])
    assert len(backend.describe_curves()) == 1
    assert len(backend.describe_holdouts()) == 1
    assert not backend._exact_sp_times
    with pytest.raises(MeasuredCCOutOfRangeError):
        if dispatch:
            from frontier.operators.spec import CollectiveImplementation

            backend.predict_operator_collective("allgather", CollectiveImplementation.GROUP_COORDINATOR_DIM0,
                                                12352, 32, "EP", (1, 1, 1, 1))
        else:
            _combine(backend, 393216, 32, (1, 1, 1, 1), comm_domain="EP")


def test_unequal_combine_does_not_interpolate_between_nonmonotone_points(tmp_path):
    small = _unequal_ep_row(525.3)
    small.update(tokens_per_dp_rank="128/1/1/1", scenario="eager_single_active_t128_r1",
                 max_input_bytes=1867776, max_output_bytes=196608)
    backend = _backend(tmp_path, [_row(), small, _unequal_ep_row()])
    assert _combine(backend, 1867776, 32, (16, 1, 1, 1), "EP") == .5253
    assert _combine(backend, 3440640, 32, (32, 1, 1, 1), "EP") == .3395
    with pytest.raises(MeasuredCCOutOfRangeError):
        _combine(backend, 2654208, 32, (24, 1, 1, 1), "EP")


def test_logit_option_b_uses_hidden_state_curve(tmp_path):
    rows = [_row(), _row(400, 40), _row(200, 2000)]
    for row in rows:
        row.update(op="all_gather", call="moe_layer_input_all_gather")
    rows[-1]["call"] = "logits_all_gather"
    backend = _backend(tmp_path, rows)
    assert backend.describe_curves()[0]["point_count"] == 2
    assert backend.predict_allgather(200, 8, comm_domain="ATTN_TP") == pytest.approx(.02)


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


def test_a_repeated_sample_is_rejected_and_the_jobs_of_one_summary_pool(tmp_path):
    rows = [_row(), _row(100, 30.0)]
    with pytest.raises(ValueError, match=r"lines 2 and 3 repeat the measured sample .*'max_input_bytes': '100'"):
        _backend(tmp_path, rows)
    for job, row in zip(("tp8_dp2", "tp8_dp4"), rows):
        row["job"] = job
    backend = _backend(tmp_path, rows)
    assert backend.predict_allreduce(100, 8, comm_domain="ATTN_TP", cuda_graph=False) == .02


@pytest.mark.parametrize("change", [
    {"op": "all_gatherv"}, {"group_size": 1}, {"max_input_bytes": 0},
    {"last_entry_median_us": 0}, {"last_entry_median_us": "nan"},
    {"last_entry_median_us": "inf"}, {"cuda_graph": "yes"}, {"tokens_per_dp_rank": ""},
])
def test_invalid_measured_rows_are_rejected(tmp_path, change):
    row = _row()
    row.update(change)
    with pytest.raises(ValueError):
        _backend(tmp_path, [row])


def test_missing_columns_and_no_curves_fail(tmp_path):
    with pytest.raises(ValueError, match="missing columns"):
        _backend(tmp_path, [{"median_us": 1}])
    row = _row()
    row.update(group="dp", op="cpu_all_reduce")
    with pytest.raises(ValueError, match="no device collective curves"):
        _backend(tmp_path, [row])
    with pytest.raises((FileNotFoundError, AdmissionError)):
        MeasuredCCBackend(
            MeasuredCCBackendConfig(summary_csv_path=str(tmp_path / "missing.csv")),
            ClusterType.DECODE, "h800", "h800_dgx", 32,
        )


@pytest.mark.parametrize("config_class", _get_cc_backend_configs()[1:])
def test_cluster_selection_uses_config_type(tmp_path, monkeypatch, config_class):
    seen = {}
    sentinel = object()

    def create(**kwargs):
        seen.update(kwargs)
        return sentinel

    monkeypatch.setattr(CCBackendFactory, "create", create)
    # Replica materialization is covered by the existing layout tests. This
    # isolates selection, including the internal aiconfigurator configuration.
    cluster = object.__new__(Cluster)
    cluster._config = SimpleNamespace(cc_backend_config=config_class(), replica_config=None)
    cluster._cluster_type = ClusterType.DECODE
    assert cluster._initialize_cc_backend() is sentinel
    assert seen["backend_type"] == config_class.get_type()


@pytest.mark.parametrize("role", ["prefill", "decode", "decode_attn", "decode_ffn"])
def test_role_selection_preserves_measured_path_and_defaults(role):
    base = MeasuredCCBackendConfig(summary_csv_path="/curves/summary.csv")
    config = object.__new__(ClusterConfig)
    config.cc_backend_config = base
    assert config._create_cc_backend_config_for_cluster(role) == base
    setattr(config, f"{role}_cc_backend_config_type", "measured")
    assert config._create_cc_backend_config_for_cluster(role) == base
    config.cc_backend_config = AnalyticalCCBackendConfig()
    assert isinstance(config._create_cc_backend_config_for_cluster(role), MeasuredCCBackendConfig)


def test_config_cli_factory_and_path_template(tmp_path, v028_version):
    args = [
        "--sys_arch", "pd-disaggregation", "--no-enable_parallel_clusters",
        "--cluster_config_prefill_cluster_num_replicas", "1",
        "--cluster_config_decode_cluster_num_replicas", "1",
        "--random_forrest_execution_time_predictor_config_enable_dummy_mode",
        "--vllm_v1_scheduler_config_num_blocks", "128",
        "--cc_backend_config_type", "measured",
        "--measured_cc_backend_config_summary_csv_path", "{profiling_data_dir}/{NETWORK_DEVICE}/summary.csv",
        "--cluster_config_prefill_cc_backend_config_type", "measured",
        "--cluster_config_decode_cc_backend_config_type", "measured",
        "--metrics_config_output_dir", str(tmp_path / "metrics"),
        "--no-metrics_config_write_metrics",
    ]
    code = """
import json
from frontier.config import SimulationConfig
c = SimulationConfig.create_from_cli_args().cluster_config
print(json.dumps([c.cc_backend_config.get_name(), c.cc_backend_config.summary_csv_path,
    c._create_cc_backend_config_for_cluster('prefill').get_name(),
    c._create_cc_backend_config_for_cluster('decode').get_name()]))
"""
    result = subprocess.run(
        [sys.executable, "-c", code, *args], cwd=ROOT,
        env=dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1"),
        capture_output=True, text=True, check=True,
    )
    assert json.loads(result.stdout.splitlines()[-1]) == [
        "measured", "{profiling_data_dir}/{NETWORK_DEVICE}/summary.csv", "measured", "measured",
    ]
    backend = CCBackendFactory.create_from_str(
        "measured", MeasuredCCBackendConfig(), ClusterType.DECODE, "h800", "h800_dgx", 32,
    )
    assert isinstance(backend, MeasuredCCBackend)
    assert CCBackendType.MEASURED.value == 6
    assert CCBackendFactory.is_registered(CCBackendType.MEASURED)
    assert "measured" in CCBackendFactory.get_available_backends()


def test_checked_in_curves_match_producer_medians_and_ranges(v028_version):
    backend = MeasuredCCBackend(
        MeasuredCCBackendConfig(), ClusterType.PREFILL, "h800", "h800_dgx", 32,
    )
    rows = list(csv.DictReader(GLM_H800.open()))
    assert len(rows) == 971
    expected = {
        ("all_reduce", "tp", 8, False): (12, (12288, 100663296)),
        ("all_reduce", "tp", 8, True): (10, (12288, 6291456)),
        ("all_gather", "tp", 8, None): (12, (12288, 25165824)),
        ("reduce_scatter", "tp", 8, None): (11, (98304, 100663296)),
        ("all_gatherv", "ep", 32, None): (11, (12352, 12648448)),
        ("reduce_scatterv", "ep", 32, None): (11, (393216, 402653184)),
        ("logits_all_gather", "tp", 8, None): (10, (38720, 19824640)),
    }
    assert {c["key"]: (c["point_count"], c["byte_range"]) for c in backend.describe_curves()} == expected
    assert [c["key"] for c in backend.describe_curves() if "logits_all_gather" in c["calls"]] == [
        ("logits_all_gather", "tp", 8, None),
    ]
    from statistics import median
    times = [float(r["last_entry_median_us"]) for r in rows if r["op"] == "all_gatherv"
             and "single_active" not in r["scenario"] and int(r["max_input_bytes"]) == 12352]
    assert backend.predict_allgather(12352, 32, comm_domain="EP") == median(times) / 1000
    # Maximum measured prefill rows; a larger dispatch cannot silently extrapolate.
    assert math.isfinite(backend.predict_allgather(12648448, 32, comm_domain="EP"))
    with pytest.raises(MeasuredCCOutOfRangeError):
        backend.predict_allgather(12648448 + 12352, 32, comm_domain="EP")
    # R=512 logits remain inside the hidden-state byte range under option B.
    assert math.isfinite(backend.predict_allgather(19824640, 8, comm_domain="ATTN_TP"))


def test_retained_unequal_samples_preserve_all_uniform_curves_and_predictions(tmp_path, v028_version):
    rows = list(csv.DictReader(GLM_H800.open()))
    baseline = _backend(tmp_path, [r for r in rows if "single_active" not in r["scenario"]])
    backend = MeasuredCCBackend(
        MeasuredCCBackendConfig(), ClusterType.PREFILL, "h800", "h800_dgx", 32,
    )
    assert backend.describe_curves() == [dict(c, source_files=(backend._source_path,))
                                         for c in baseline.describe_curves()]
    assert backend._curves == baseline._curves
    for key, curve in baseline._curves.items():
        op, group, devices, cuda_graph = key
        alias = {"all_reduce": "allreduce", "all_gather": "allgather",
                 "all_gatherv": "allgather", "reduce_scatterv": "reduce_scatter"}.get(op, op)
        domain = "EP" if group == "ep" else "ATTN_TP"
        sizes = [*curve.sizes, *[(a + b) // 2 for a, b in zip(curve.sizes, curve.sizes[1:])]]
        for size in sizes:
            if op == "logits_all_gather":
                from frontier.operators.spec import CollectiveImplementation

                args = ("allgather", CollectiveImplementation.GROUP_COORDINATOR_LAST_DIM,
                        size, devices, domain)
                assert backend.predict_operator_collective(*args) == baseline.predict_operator_collective(*args)
                continue
            args = dict(data_size_bytes=size, num_devices=devices, comm_domain=domain)
            if alias == "allreduce":
                args["cuda_graph"] = cuda_graph
            assert backend.predict_comm_cost(alias, **args) == baseline.predict_comm_cost(alias, **args)


def test_checked_in_unequal_ep_samples_match_producer_medians(v028_version):
    from collections import defaultdict
    from dataclasses import replace
    from statistics import median
    from frontier.config.parallel_semantics import sequence_parallel_moe_token_widths
    from frontier.model_architectures import ModelArchitectureProfile
    from frontier.operators.sequence_parallel_moe import ep_workload
    from frontier.operators.spec import CollectiveImplementation

    backend = MeasuredCCBackend(
        MeasuredCCBackendConfig(), ClusterType.PREFILL, "h800", "h800_dgx", 32,
    )
    sp_profile = replace(
        ModelArchitectureProfile.generic(),
        replicate_shared_expert_in_sequence_parallel=True,
    )
    model = SimpleNamespace(
        embedding_dim=6144,
        num_experts_per_tok=8,
        get_model_architecture_profile=lambda: sp_profile,
    )
    calls = {"all_gatherv": ("expert_parallel_alltoall_dispatch", "allgather"),
             "reduce_scatterv": ("expert_parallel_alltoall_combine", "reduce_scatter")}
    samples = defaultdict(list)
    with GLM_H800.open() as stream:
        for row in csv.DictReader(stream):
            if "single_active" not in row["scenario"] or row["op"] not in calls:
                continue
            raw_tokens = tuple(int(value) for value in row["tokens_per_dp_rank"].split("/"))
            widths = sequence_parallel_moe_token_widths(raw_tokens, 8)
            if len(set(widths.local_tokens)) == 1:
                continue
            name, _ = calls[row["op"]]
            prefix = ("ncclDevKernel_AllGatherV_" if row["op"] == "all_gatherv"
                      else "ncclDevKernel_Reduce_Sum_bf16_")
            assert prefix in row["kernels"]
            size = int(row["max_input_bytes"])
            assert size == ep_workload(name, model, model.num_experts_per_tok, widths)["data_size_bytes"]
            expected_output = (widths.gathered_tokens * (size // max(widths.local_tokens))
                               if row["op"] == "all_gatherv"
                               else max(widths.local_tokens) * (size // widths.gathered_tokens))
            assert int(row["max_output_bytes"]) == expected_output
            samples[((row["op"], "ep", 32, None), widths.local_tokens, size)].append(
                float(row["last_entry_median_us"]))
    assert sum(len(times) for times in samples.values()) == 60
    assert len(samples) == len(backend._exact_sp_times) == 18
    for op, (_, alias) in calls.items():
        assert {rows for (key, rows, size) in samples if key[0] == op} == {
            (x, 1, 1, 1) for x in (4, 8, 16, 32, 64, 128, 256, 512, 1024)
        }
        for (key, sp_rows, size), times in samples.items():
            if key[0] == op:
                assert backend.predict_operator_collective(
                    alias, CollectiveImplementation.GROUP_COORDINATOR_DIM0,
                    size, 32, "EP", sp_rows,
                ) == median(times) / 1000


def test_v028_nixl_fitted_values_stay_explicit_without_changing_global_defaults():
    fitted = AnalyticalKVCacheTransferConfig(
        network_bandwidth_gbps=126.2,
        network_latency_ms=0.0647,
    )
    assert fitted.network_bandwidth_gbps == 126.2
    assert fitted.network_latency_ms == 0.0647
    default = AnalyticalKVCacheTransferConfig()
    assert default.network_bandwidth_gbps == 100
    assert default.network_latency_ms == 0.1
    rows = list(csv.DictReader((ROOT / "data/profiling/vllm/v0.28.0/network/h800_dgx/nixl_summary.csv").open()))
    assert len(rows) == 186
    errors = []
    for row in rows:
        if int(row["active_pairs"]) != 8:
            continue
        inflight = int(row["requests_in_flight"])
        measured_ms = float(row["complete_median_us"]) / inflight / 1000
        predicted_ms = .0647 + int(row["bytes_per_reader"]) / inflight / (126.2 * 1e9 / 8 / 1000)
        errors.append(predicted_ms / measured_ms - 1)
    assert min(errors) >= -.04
    assert max(errors) <= .024
