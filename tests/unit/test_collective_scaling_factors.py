"""A collective's predicted time is multiplied once by the factor of its role, domain and operation."""
import csv
from types import SimpleNamespace

import pytest

from frontier.cc_backend import MeasuredCCBackend
from frontier.cc_backend.base_cc_backend import BaseCCBackend
from frontier.cc_backend.cc_backend_config import (
    COLLECTIVE_DOMAIN_LABELS,
    COLLECTIVE_OPERATIONS,
    COLLECTIVE_SCALING_KEYS,
    AnalyticalCCBackendConfig,
    AstraSimAnalyticalCCBackendConfig,
    MeasuredCCBackendConfig,
    VidurCCBackendConfig,
    collective_scaling_key,
)
from frontier.config import global_vars
from frontier.config.cluster_config import ClusterConfig
from frontier.config.vllm_versions import VLLM_VERSIONS
from frontier.operators.sequence_parallel_moe import measured_collective_time
from frontier.operators.spec import CollectiveImplementation
from frontier.types import ClusterType
from tests.unit.test_measured_cc_backend import _row, _unequal_ep_row

RAW_MS = {
    "allreduce": 1.0, "allgather": 2.0, "broadcast": 3.0,
    "send_recv": 4.0, "reduce_scatter": 5.0, "all_to_all": 6.0,
}


class FixedTimeBackend(BaseCCBackend):
    """Returns one fixed unscaled time per operation."""

    def _predict_allreduce(self, data_size_bytes, num_devices, cluster_type=None,
                           comm_domain=None, *, cuda_graph):
        return RAW_MS["allreduce"]

    def _predict_allgather(self, data_size_bytes, num_devices, cluster_type=None, comm_domain=None):
        return RAW_MS["allgather"]

    def _predict_broadcast(self, data_size_bytes, num_devices, cluster_type=None, comm_domain=None):
        return RAW_MS["broadcast"]

    def _predict_send_recv(self, data_size_bytes, cluster_type=None, comm_domain=None, *, source_stage):
        return RAW_MS["send_recv"]

    def _predict_reduce_scatter(self, data_size_bytes, num_devices, cluster_type=None,
                                comm_domain=None):
        return RAW_MS["reduce_scatter"]

    def _predict_all_to_all(self, data_size_bytes, num_devices, cluster_type=None, comm_domain=None):
        return RAW_MS["all_to_all"]

    def _predict_dp_rows(self, operation, rows, row_bytes, cuda_graph, comm_domain):
        return RAW_MS[operation]


def backend(cluster_type, factors=None):
    config = (AnalyticalCCBackendConfig() if factors is None
              else AnalyticalCCBackendConfig(collective_scaling_factors=factors))
    return FixedTimeBackend(config, cluster_type, "h200", "h200_dgx", 16)


@pytest.fixture
def version(monkeypatch):
    def select(label):
        monkeypatch.setattr(global_vars, "VLLM_VERSION", label)
    return select


def test_only_the_step_version_declares_a_factor():
    assert {label: dict(entry.collective_scaling_factors) for label, entry in VLLM_VERSIONS.items()} == {
        "v0.10.2": {}, "v0.28.0": {}, "step-5-preview": {"decode_dp_allgather": 1.05}}
    for entry in VLLM_VERSIONS.values():
        assert set(entry.collective_scaling_factors) <= COLLECTIVE_SCALING_KEYS


def test_unset_table_reads_the_version_and_a_given_table_replaces_it(version):
    decode_dp_allgather = (ClusterType.DECODE, "ATTN_DP", "allgather")
    assert AnalyticalCCBackendConfig().collective_scaling_factors is None
    for label, factor in (("v0.10.2", 1.0), ("v0.28.0", 1.0), ("step-5-preview", 1.05)):
        version(label)
        assert AnalyticalCCBackendConfig().collective_scaling_factor(*decode_dp_allgather) == factor
    given = AnalyticalCCBackendConfig(collective_scaling_factors={"prefill_tp_allreduce": 1.1})
    assert given.collective_scaling_factors == {"prefill_tp_allreduce": 1.1}
    assert given.collective_scaling_factor(ClusterType.PREFILL, "ATTN_TP", "allreduce") == 1.1
    assert given.collective_scaling_factor(*decode_dp_allgather) == 1.0
    empty = AnalyticalCCBackendConfig(collective_scaling_factors={})
    assert empty.collective_scaling_factors == {}
    assert empty.collective_scaling_factor(*decode_dp_allgather) == 1.0


@pytest.mark.parametrize("factors, message", [
    ({"decode_allgather": 1.1}, "unknown keys"),
    ({"decode_dp_all_reduce": 1.1}, "unknown keys"),
    ({"decode_attn_dp_allgather": 1.1, "dp_allgather": 1.1}, "unknown keys"),
    ({"decode_dp_allgather": 0.0}, "finite and positive"),
    ({"decode_dp_allgather": -1.0}, "finite and positive"),
    ({"decode_dp_allgather": float("inf")}, "finite and positive"),
])
def test_invalid_factors_fail(factors, message):
    with pytest.raises(ValueError, match=message):
        AnalyticalCCBackendConfig(collective_scaling_factors=factors)


def test_each_role_domain_and_operation_has_its_own_key():
    labels = set(COLLECTIVE_DOMAIN_LABELS.values())
    triples = [(role, label, operation) for role in ClusterType
               for label in labels for operation in COLLECTIVE_OPERATIONS]
    assert len(COLLECTIVE_SCALING_KEYS) == len(triples)
    assert collective_scaling_key(ClusterType.DECODE, "ATTN_DP", "allgather") == "decode_dp_allgather"
    assert collective_scaling_key(ClusterType.DECODE_ATTN, "DP", "allgather") == (
        "decode_attn_dp_allgather")


def test_every_public_prediction_scales_once_by_its_key():
    calls = {
        "allreduce": ("ATTN_TP", dict(data_size_bytes=8, num_devices=8, cuda_graph=False)),
        "allgather": ("ATTN_DP", dict(data_size_bytes=8, num_devices=8)),
        "broadcast": ("TP", dict(data_size_bytes=8, num_devices=8)),
        "send_recv": ("PP", dict(data_size_bytes=8, source_stage=0)),
        "reduce_scatter": ("ATTN_DP", dict(data_size_bytes=8, num_devices=8)),
        "all_to_all": ("EP", dict(data_size_bytes=8, num_devices=8)),
    }
    factors = {collective_scaling_key(ClusterType.DECODE, domain, operation): 1.1 + 0.1 * index
               for index, (operation, (domain, _)) in enumerate(calls.items())}
    cc = backend(ClusterType.DECODE, factors)
    for operation, (domain, kwargs) in calls.items():
        expected = RAW_MS[operation] * factors[collective_scaling_key(ClusterType.DECODE, domain, operation)]
        assert getattr(cc, "predict_" + operation)(comm_domain=domain, **kwargs) == expected
        assert cc.predict_comm_cost(operation, comm_domain=domain, **kwargs) == expected
    assert cc.predict_expert_parallel_communication(
        num_tokens=4, embedding_dim=16, router_topk=2, num_devices=8) == 6.0 * factors["decode_ep_all_to_all"]
    for operation in ("allgather", "reduce_scatter"):
        assert cc.predict_dp_rows(operation, (3, 1), 16, False, "ATTN_DP") == (
            RAW_MS[operation] * factors[f"decode_dp_{operation}"])


def test_step_version_scales_only_the_decode_dp_allgather(version):
    version("step-5-preview")
    decode = backend(ClusterType.DECODE)
    assert decode.predict_dp_rows("allgather", (3, 1), 16, False, "ATTN_DP") == 2.0 * 1.05
    assert decode.predict_allgather(data_size_bytes=8, num_devices=8, comm_domain="DP") == 2.0 * 1.05
    assert decode.predict_allgather(data_size_bytes=8, num_devices=8, comm_domain="ATTN_TP") == 2.0
    assert decode.predict_dp_rows("reduce_scatter", (3, 1), 16, False, "ATTN_DP") == 5.0
    assert decode.predict_allreduce(
        data_size_bytes=8, num_devices=8, comm_domain="ATTN_TP", cuda_graph=True) == 1.0
    for role in (ClusterType.MONOLITHIC, ClusterType.PREFILL, ClusterType.DECODE_ATTN,
                 ClusterType.DECODE_FFN):
        assert backend(role).predict_dp_rows("allgather", (3, 1), 16, False, "ATTN_DP") == 2.0


@pytest.mark.parametrize("label", ["v0.10.2", "v0.28.0"])
def test_other_versions_scale_nothing(version, label):
    version(label)
    for role in ClusterType:
        cc = backend(role)
        assert cc.predict_dp_rows("allgather", (3, 1), 16, False, "ATTN_DP") == 2.0
        assert cc.predict_allgather(data_size_bytes=8, num_devices=8, comm_domain="DP") == 2.0


def test_explicit_empty_table_disables_the_step_factor(version):
    version("step-5-preview")
    cc = backend(ClusterType.DECODE, {})
    assert cc.predict_dp_rows("allgather", (3, 1), 16, False, "ATTN_DP") == 2.0


def test_explicit_table_scales_another_version(version):
    version("v0.28.0")
    cc = backend(ClusterType.DECODE, {"decode_dp_allgather": 1.5})
    assert cc.predict_dp_rows("allgather", (3, 1), 16, False, "ATTN_DP") == 2.0 * 1.5


def test_call_without_domain_is_unscaled_and_unknown_domain_fails():
    cc = backend(ClusterType.DECODE, {"decode_dp_allgather": 2.0})
    assert cc.predict_allgather(data_size_bytes=8, num_devices=8) == 2.0
    with pytest.raises(ValueError, match="Unknown communication domain"):
        cc.predict_allgather(data_size_bytes=8, num_devices=8, comm_domain="ATTN_EP")


def test_measured_sequence_parallel_collective_scales_once(tmp_path):
    uniform = _row(395264, 40)
    uniform.update(op="all_gatherv", group="ep", group_size=32)
    rows = [uniform, _unequal_ep_row(60, dispatch=True)]
    path = tmp_path / "summary.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=dict.fromkeys(key for row in rows for key in row))
        writer.writeheader()
        writer.writerows(rows)
    from tests.helpers.provenance_fixtures import stage_existing_test_files
    stage_existing_test_files([path], producer_family="collectives", measurement_family="CUDA_EVENT")
    factors = {collective_scaling_key(ClusterType.PREFILL, "EP", "allgather"): 2.0}
    cc = MeasuredCCBackend(
        MeasuredCCBackendConfig(summary_csv_path=str(path), collective_scaling_factors=factors),
        ClusterType.PREFILL, "h800", "h800_dgx", 32,
    )
    implementation = CollectiveImplementation.GROUP_COORDINATOR_DIM0
    local_tokens = (32, 1, 1, 1)
    assert cc._predict_operator_collective("allgather", implementation, 395264, 32, "EP", local_tokens) == .06
    operator = SimpleNamespace(
        sp_rows_builder=lambda ctx: local_tokens, collective_implementation=implementation,
        resolve_collective_alias=lambda ctx: "allgather", num_devices=lambda ctx: 32,
        resolve_comm_domain=lambda ctx: "EP",
    )
    assert measured_collective_time(operator, SimpleNamespace(pipeline_stage=None), cc, 395264) == .06 * 2.0
    assert cc.predict_allgather(395264, 32, comm_domain="EP") == .04 * 2.0


@pytest.mark.parametrize("config_class", [AnalyticalCCBackendConfig, VidurCCBackendConfig,
                                          AstraSimAnalyticalCCBackendConfig, MeasuredCCBackendConfig])
@pytest.mark.parametrize("role", ["prefill", "decode", "decode_attn", "decode_ffn"])
@pytest.mark.parametrize("factors", [None, {}, {"decode_dp_allgather": 1.25, "prefill_tp_allreduce": 1.1}])
def test_every_role_holds_its_own_copy_of_the_base_factors(config_class, role, factors):
    cluster = ClusterConfig(cc_backend_config=config_class(collective_scaling_factors=factors))
    role_factors = cluster._create_cc_backend_config_for_cluster(role).collective_scaling_factors
    assert role_factors == factors
    assert factors is None or role_factors is not cluster.cc_backend_config.collective_scaling_factors



def test_calibration_presets_are_single_source_of_truth_and_valid() -> None:
    import math

    from frontier.cc_backend.cc_backend_config import (
        COLLECTIVE_SCALING_KEYS,
        AnalyticalCCBackendConfig,
    )
    from frontier.config.calibration_presets import (
        CALIBRATION_PRESETS,
        calibration_preset,
        collective_scaling_preset,
    )
    from frontier.config.vllm_versions import VLLM_VERSIONS
    from frontier.types import ClusterType

    assert set(CALIBRATION_PRESETS) == set(VLLM_VERSIONS)
    for label, entry in VLLM_VERSIONS.items():
        preset = calibration_preset(label)
        assert preset.label == label
        factors = collective_scaling_preset(label)
        assert set(factors) <= COLLECTIVE_SCALING_KEYS
        assert all(
            isinstance(v, float) and math.isfinite(v) and v > 0 for v in factors.values()
        )
        assert dict(entry.collective_scaling_factors) == factors
        factors["decode_dp_allgather"] = 999.0
        assert collective_scaling_preset(label) == dict(entry.collective_scaling_factors)

    with pytest.raises(ValueError, match="not a known version"):
        calibration_preset("unknown-version")

    global_vars.reset_global_vars()
    try:
        global_vars.set_vllm_version("step-5-preview")
        assert (
            AnalyticalCCBackendConfig().collective_scaling_factor(
                ClusterType.DECODE, "DP", "allgather"
            )
            == 1.05
        )
        assert (
            AnalyticalCCBackendConfig().collective_scaling_factor(
                ClusterType.DECODE, "ATTN_DP", "allgather"
            )
            == 1.05
        )
        global_vars.set_vllm_version("v0.28.0")
        assert (
            AnalyticalCCBackendConfig().collective_scaling_factor(
                ClusterType.DECODE, "DP", "allgather"
            )
            == 1.0
        )
    finally:
        global_vars.reset_global_vars()
