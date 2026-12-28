"""The optional simulator must receive the correct collective and byte count."""

import subprocess
import sys

import pytest

from frontier.cc_backend import CCBackendFactory, SimAICCBackendConfig, SimaiCCBackendConfig
from frontier.cc_backend.backends import simai_cc_backend as simai
from frontier.config import SimulationConfig
from frontier.config.flat_dataclass import create_flat_dataclass
from frontier.types import CCBackendType, ClusterType


def create(devices=8, factors=None):
    return CCBackendFactory.create(
        backend_type=CCBackendType.SIMAI,
        config=SimaiCCBackendConfig(collective_scaling_factors=factors),
        cluster_type=ClusterType.MONOLITHIC, device_type="h800",
        network_device="h800_dgx", num_devices=devices,
    )


def test_missing_simulator(monkeypatch, tmp_path):
    monkeypatch.setattr(simai, "_BINARY", tmp_path / "missing")
    with pytest.raises(FileNotFoundError, match="build_frontier.sh"):
        create()


def test_simai_payloads_and_scope(monkeypatch):
    calls = []

    def simulate(*key):
        calls.append(key)
        return 0.25

    monkeypatch.setattr(simai, "_BINARY", simai.Path(simai.sys.executable))
    monkeypatch.setattr(simai, "_simulate", simulate)
    backend = create()
    assert backend.predict_allreduce(8192, 2, cuda_graph=False) == 0.25
    assert backend.predict_allreduce(8192, 2, cuda_graph=True) == 0.25
    assert backend.predict_allgather(2048, 4) == 0.25
    assert backend.predict_reduce_scatter(8192, 8) == 0.25
    assert backend.predict_allgather(64, 1) == 0
    assert backend.predict_allgather(0, 2) == 0
    with pytest.raises(NotImplementedError):
        backend.predict_allgather_group([4, 8], 2)
    with pytest.raises(NotImplementedError):
        backend.predict_allgather(64, 2, comm_domain="ATTN_DP")
    with pytest.raises(ValueError):
        backend.predict_reduce_scatter(65, 8)
    with pytest.raises(ValueError):
        backend.predict_allgather(4, 16)
    for domain in ("ATTN_DP", "MLP_TP"):
        with pytest.raises(NotImplementedError):
            backend.predict_allgather(0, 2, comm_domain=domain)
    with pytest.raises(NotImplementedError):
        create(16)
    with pytest.raises(NotImplementedError):
        backend.predict_allgather(0, 6)
    for size in (8, 4095, 4097, 4104):
        with pytest.raises(ValueError, match="ring stripes"):
            backend.predict_allreduce(size, 8, cuda_graph=False)
    assert calls == [("ALLREDUCE", 2, 8192), ("ALLGATHER", 4, 8192), ("REDUCESCATTER", 8, 8192)]


@pytest.mark.parametrize("value", ["nan", "0", "-1", "inf", "12.5"])
def test_forward_time(tmp_path, value):
    path = tmp_path / "results.csv"
    path.write_text(f"header\nlayer_name,fwd exposed comm,fwd total comm\nfrontier,8,{value}\n")
    if value == "12.5":
        assert simai._read_duration_ms(path) == 0.0125
    else:
        with pytest.raises(ValueError):
            simai._read_duration_ms(path)


@pytest.mark.skipif(not simai._BINARY.is_file(), reason="optional SimAI binary")
def test_real_simai():
    backend = create()
    assert backend.predict_allreduce(8192, 2, cuda_graph=False) > 0
    assert backend.predict_allgather(2048, 4) > 0
    assert backend.predict_reduce_scatter(8192, 8) > 0


def test_simai_cli_flag_prefix_and_backwards_compat_alias(monkeypatch):
    assert SimAICCBackendConfig is SimaiCCBackendConfig
    flat_cls = create_flat_dataclass(SimulationConfig)
    field_names = set(flat_cls.__dataclass_fields__)
    assert "simai_cc_backend_config_collective_scaling_factors" in field_names
    assert "simai_cc_backend_config_cache_dir" in field_names
    assert not any(name.startswith("sim_aicc_backend_config_") for name in field_names)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "frontier",
            "--cc_backend_config_type",
            "simai",
            "--simai_cc_backend_config_collective_scaling_factors",
            '{"monolithic_tp_allreduce": 1.25}',
        ],
    )
    cfg = flat_cls.create_from_cli_args().reconstruct_original_dataclass()
    assert isinstance(cfg.cluster_config.cc_backend_config, SimaiCCBackendConfig)
    assert cfg.cluster_config.cc_backend_config.collective_scaling_factors == {
        "monolithic_tp_allreduce": 1.25
    }


def test_simai_domain_normalization_and_scaling(monkeypatch):
    monkeypatch.setattr(simai, "_BINARY", simai.Path(simai.sys.executable))
    monkeypatch.setattr(simai, "_simulate", lambda *key: 0.25)
    backend = create(factors={"monolithic_tp_allreduce": 2.0})
    for domain in ("tp", " tp ", "attn_tp", "MOE_TP"):
        assert backend.predict_allreduce(8192, 2, comm_domain=domain, cuda_graph=False) == pytest.approx(0.5)
    for bad_domain in (" dp ", "   ", "MLP_TP", 123):
        with pytest.raises(NotImplementedError):
            backend.predict_allreduce(8192, 2, comm_domain=bad_domain, cuda_graph=False)


def test_simai_simulate_passes_timeout_and_wraps_timeout_expired(monkeypatch, tmp_path):
    inputs = tmp_path / "inputs"
    (inputs / "config").mkdir(parents=True)
    (inputs / "config/SimAI.conf").write_text("dummy\n")
    monkeypatch.setattr(simai, "_INPUTS", inputs)
    seen_timeouts = []

    def fake_run(*args, **kwargs):
        seen_timeouts.append(kwargs.get("timeout"))
        raise subprocess.TimeoutExpired(cmd=args[0], timeout=kwargs["timeout"])

    monkeypatch.setattr(simai.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="SimAI failed"):
        simai._simulate("ALLREDUCE", 2, 8192)
    assert seen_timeouts == [simai._SUBPROCESS_TIMEOUT_S]
