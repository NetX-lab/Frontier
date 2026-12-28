"""Tensor-parallel collective timing with SimAI's ns-3 simulator."""

import csv
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from frontier.cc_backend.base_cc_backend import BaseCCBackend
from frontier.cc_backend.cc_backend_factory import CCBackendFactory
from frontier.cc_backend.cc_backend_config import COLLECTIVE_DOMAIN_LABELS
from frontier.logger import init_logger
from frontier.types import CCBackendType

logger = init_logger(__name__)
_ROOT = Path(__file__).resolve().with_name("simai")
_INPUTS = _ROOT / "astra-sim-alibabacloud" / "inputs"
# Workload.cc rounds every positive forward message below 4 KiB up to 4 KiB.
_MIN_FORWARD_BYTES = 4096
_BINARY = _ROOT / "bin" / "SimAI_simulator"
# SimAI topology generator arguments for an H800 DGX rail.
_H800_LINKS = ("-gt", "H800", "-bw", "200Gbps", "-nvbw", "1600Gbps")
_SUBPROCESS_TIMEOUT_S = 300


def _read_duration_ms(path: Path) -> float:
    """Read only the forward collective, excluding synthetic compute and exposed time."""
    with path.open(newline="") as stream:
        rows = csv.reader(stream)
        for header in rows:
            if header and header[0] == "layer_name":
                row = next(rows, [])
                if row and row[0] == "frontier":
                    duration_us = float(row[header.index("fwd total comm")])
                    if math.isfinite(duration_us) and duration_us > 0:
                        return duration_us / 1000.0
                break
    raise ValueError("SimAI did not report a positive forward collective duration")


def _simulate(operation: str, ranks: int, total_bytes: int) -> float:
    # SimAI uses fixed output names. Concurrent runs must never share a directory.
    with TemporaryDirectory(prefix="frontier-simai-") as tmp:
        run = Path(tmp)
        workload = run / "workload.txt"
        workload.write_text(
            f"HYBRID_TRANSFORMER_FWD_IN_BCKWD model_parallel_NPU_group: {ranks} "
            f"ep: 1 pp: 1 vpp: 1 ga: 1 all_gpus: {ranks} checkpoints: 0 "
            "checkpoint_initiates: 0 pp_comm 0\n1\n"
            f"frontier -1 1 {operation} {total_bytes} 1 NONE 0 1 NONE 0 100\n"
        )
        config = (_INPUTS / "config/SimAI.conf").read_text()
        (run / "SimAI.conf").write_text(config.replace("/etc/astra-sim/simulation/", ""))
        for name in ("flow1.txt", "trace1.txt"):
            (run / name).write_text("0\n")
        try:
            subprocess.run(
                [sys.executable, _INPUTS / "topo/gen_Topo_Template.py", "--ro",
                 "-g", str(ranks), "-gps", str(ranks), *_H800_LINKS],
                cwd=run, check=True, capture_output=True, text=True,
                timeout=_SUBPROCESS_TIMEOUT_S,
            )
            topology, = run.glob("Rail_Opti_*")
            # The pinned SimCCL auto-PAT path can crash on small collectives.
            subprocess.run(
                [_BINARY, "-t", "1", "-w", workload, "-n", topology, "-c", "SimAI.conf"],
                cwd=run, env={**os.environ, "SIMAI_PAT_ENABLE": "0"},
                check=True, capture_output=True, text=True,
                timeout=_SUBPROCESS_TIMEOUT_S,
            )
            return _read_duration_ms(run / "ncclFlowModel_EndToEnd.csv")
        except (
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired,
            OSError,
            ValueError,
            IndexError,
        ) as exc:
            detail = str(exc)
            if isinstance(exc, subprocess.CalledProcessError):
                detail += f" {exc.stderr[-1000:]} {exc.stdout[-1000:]}"
            raise RuntimeError(
                f"SimAI failed for {operation} with {ranks} ranks and {total_bytes} bytes: {detail}"
            ) from exc


class SimAICCBackend(BaseCCBackend):
    """Simulate uniform TP operations on a single H800 node."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.device_type != "h800" or self.network_device != "h800_dgx":
            raise ValueError("SimAI requires device h800 and network_device h800_dgx")
        if self.num_devices > 8:
            raise NotImplementedError("SimAI requires one H800 node per replica")
        if not _BINARY.is_file() or not os.access(_BINARY, os.X_OK):
            raise FileNotFoundError(
                "SimAI binary missing. Initialize the simai submodule with SimCCL "
                "and ns-3-alibabacloud, then run scripts/build_frontier.sh in it."
            )
        self._durations = {}

    def _price(self, operation, size, ranks, domain):
        if type(ranks) is not int or type(size) is not int:
            raise ValueError("SimAI requires integer ranks and bytes")
        self._validate_num_devices(ranks, operation)
        if ranks > self.num_devices:
            raise ValueError("SimAI group exceeds the configured number of devices")
        self._validate_data_size(size)
        if domain is not None:
            normalized = domain.strip().upper() if isinstance(domain, str) else None
            if COLLECTIVE_DOMAIN_LABELS.get(normalized) != "tp":
                raise NotImplementedError(f"SimAI does not support communication domain {domain!r}")
        if ranks not in (1, 2, 4, 8):
            raise NotImplementedError("SimAI supports only single-node TP2, TP4 and TP8")
        if ranks == 1 or size == 0:
            return 0.0
        if operation == "REDUCESCATTER" and size % ranks:
            raise ValueError("SimAI ReduceScatter requires equal output shards")
        total = size * ranks if operation == "ALLGATHER" else size
        # The pinned SimCCL local ring divides by both ranks and channels.
        if total < _MIN_FORWARD_BYTES or total % (ranks * ranks):
            raise ValueError(
                f"SimAI requires at least {_MIN_FORWARD_BYTES} total bytes and "
                f"equal ring stripes (a multiple of {ranks * ranks} bytes)"
            )
        key = operation, ranks, total
        if key not in self._durations:
            duration = _simulate(*key)
            logger.info("SimAI ns-3 %s ranks=%d bytes=%d duration_ms=%g", *key, duration)
            self._durations[key] = duration
        return self._durations[key]

    def _predict_allreduce(self, data_size_bytes, num_devices, cluster_type=None,
                           comm_domain=None, *, cuda_graph):
        return self._price("ALLREDUCE", data_size_bytes, num_devices, comm_domain)

    def _predict_allgather(self, data_size_bytes, num_devices, cluster_type=None, comm_domain=None):
        return self._price("ALLGATHER", data_size_bytes, num_devices, comm_domain)

    def _predict_reduce_scatter(self, data_size_bytes, num_devices, cluster_type=None, comm_domain=None):
        return self._price("REDUCESCATTER", data_size_bytes, num_devices, comm_domain)

    def _predict_allgather_group(self, tensor_bytes, num_devices, cluster_type=None, comm_domain=None):
        sizes = self._allgather_sizes(tensor_bytes)
        if len(sizes) != 1:
            raise NotImplementedError("SimAI cannot represent grouped AllGather")
        return self._predict_allgather(sizes[0], num_devices, cluster_type, comm_domain)

    def _predict_broadcast(self, data_size_bytes, num_devices, cluster_type=None, comm_domain=None):
        raise NotImplementedError("SimAI does not support broadcast")

    def _predict_send_recv(self, data_size_bytes, cluster_type=None, comm_domain=None, *, source_stage):
        raise NotImplementedError("SimAI does not support pipeline transfers")

    def _predict_all_to_all(self, data_size_bytes, num_devices, cluster_type=None, comm_domain=None):
        raise NotImplementedError("SimAI does not support all-to-all")


CCBackendFactory.register(CCBackendType.SIMAI, SimAICCBackend)
