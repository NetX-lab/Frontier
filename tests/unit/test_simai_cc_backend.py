"""The optional simulator must receive the correct collective and byte count."""

import pytest

from frontier.cc_backend import CCBackendFactory, SimAICCBackendConfig
from frontier.cc_backend.backends import simai_cc_backend as simai
from frontier.types import CCBackendType, ClusterType


def create(devices=8):
    return CCBackendFactory.create(
        backend_type=CCBackendType.SIMAI, config=SimAICCBackendConfig(),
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
