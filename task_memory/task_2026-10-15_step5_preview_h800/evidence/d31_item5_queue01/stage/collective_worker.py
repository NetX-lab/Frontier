"""Run one prepared collective-only phase of the D31 DP4 burst recovery.

This task-local launcher reuses the existing Step communication worker for node
identity, source/runtime/output preparation and per-phase cross-node exits. It
never constructs or runs the native dispatch probe, and it reports collective
execution rather than native-layer qualification.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import socket
import tempfile
import time
from pathlib import Path

# Load the shared worker from this repository by file path. The runtime image can
# provide a regular top-level ``tests`` package that shadows the repository's
# namespace package, so an ambient ``from tests...`` import is not reliable.
REPO_ROOT = Path(__file__).resolve().parents[3]
WORKER_PATH = REPO_ROOT / "tests/integration/step5_comm/worker.py"
WORKER_SPEC = importlib.util.spec_from_file_location("step5_comm_worker", WORKER_PATH)
if WORKER_SPEC is None or WORKER_SPEC.loader is None:
    raise ImportError(f"Cannot load the shared Step5 worker from {WORKER_PATH}")
worker = importlib.util.module_from_spec(WORKER_SPEC)
WORKER_SPEC.loader.exec_module(worker)

COLLECTIVE_PHASE = "collective"
CLOUD_ROOT = "/mnt/codesign-exp/ycfeng/frontier/step5_comm"


def image_source_evidence() -> dict:
    """Report the four installed-source receipts written by inspect_image.py."""
    stage = Path(__file__).resolve().parent
    expected = stage / "expected_image_sources.json"
    receipts = sorted(stage.glob("image_source_node_*.json"))
    status = "UNVERIFIED"
    if expected.is_file() and len(receipts) == 4:
        rows = [json.loads(path.read_text()) for path in receipts]
        if all(row.get("status") == "PASS" for row in rows):
            status = "PASS"
    return {"status": status, "expected": str(expected), "advisory_only": True,
            "receipts": [str(path) for path in receipts]}


def run_collective_job(job: dict, node: dict, output: Path, coordination: Path,
                       deadline: float) -> dict:
    """Run only the prepared collective command and retain explicit node exits."""
    root = Path(job["output_dir"])
    if node["node_rank"] == 0:
        worker.advisory("job", root / "job.json", lambda: job)

    def source_integrity():
        worker.verify_sources(job)
        return {"status": "PASS"}

    source = worker.advisory("source_integrity", output / "source_integrity.json",
                             source_integrity)
    manifest = worker.advisory("manifest", output / "manifest.json",
                               lambda: worker.runtime_manifest(job, node))
    transport_snapshot = worker.advisory(
        "transport_snapshot", output / "transport_snapshot.json",
        lambda: worker.local_module("transport").snapshot())
    image_source = worker.advisory(
        "image_source", output / "image_source.json", image_source_evidence)

    print("STEP5_COMM_START", job["run_id"], manifest.get("host", socket.gethostname()),
          flush=True)
    command = worker.collective_command(job, node)
    module_index = command.index("frontier.profiling.collectives.vllm_collective_benchmark")
    command[module_index - 1:module_index + 1] = [
        str(REPO_ROOT / "tests/integration/step5_comm/queued_replay_diagnostic.py")]
    worker.run_phase(job, node, output, coordination, COLLECTIVE_PHASE, command, deadline)
    print("STEP5_COMM_COLLECTIVES_DONE", job["run_id"], flush=True)

    exits = [json.loads((coordination / f"node_{rank}_{COLLECTIVE_PHASE}_exit.json").read_text())
             for rank in range(node["node_count"])]
    result = {"execution_completed": True, "phase": COLLECTIVE_PHASE,
              "node_exits": exits, "expected": job["expected"],
              "scope": "collective execution only; no native-layer qualification",
              "advisories": {
                  "source_integrity": source.get("status"),
                  "manifest": manifest.get("status"),
                  "transport_snapshot": transport_snapshot.get("status"),
                  "image_source": image_source.get("status")}}
    if node["node_rank"] == 0:
        logs = [root / f"node_{rank}/worker.log" for rank in range(node["node_count"])]
        if node["node_count"] == 1:
            logs = [root / "worker.log"]
        transport_logs = worker.advisory(
            "transport_logs", root / "transport.json",
            lambda: worker.local_module("transport").check_logs(logs, node["node_count"]))
        result["advisories"]["transport_logs"] = transport_logs.get("status")
        worker.advisory("result", root / "result.json", lambda: result)
        print("STEP5_COMM_DONE", json.dumps(result), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    job = json.loads(args.config.read_text())
    root = Path(job["output_dir"]).resolve()
    if not root.is_relative_to(CLOUD_ROOT) or root.name != job["run_id"]:
        raise ValueError("Outputs must remain inside the personal communication run directory")
    node = worker.node_identity(job)
    deadline = time.monotonic() + job["resources"]["timeout_seconds"]
    # Each phase config has its own stage directory, so its coordination is isolated.
    coordination = args.config.resolve().parent / "runtime"
    output = worker.prepare_output(job, node, coordination, deadline)
    print("STEP5_COMM_WORKER_LOG", str(output / "worker.log"), flush=True)
    log = (output / "worker.log").open("w", buffering=1)
    # Keep the platform stdout/stderr before redirecting this worker to its node log.
    worker.PLATFORM_LOG_FD = os.dup(1)
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
    scratch = Path(tempfile.mkdtemp(prefix="step5_comm_"))
    for name in ("HF_HOME", "VLLM_CACHE_ROOT", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR",
                 "FLASHINFER_WORKSPACE_BASE"):
        os.environ[name] = str(scratch / name.lower())
    # Platform NCCL_* variables are inherited unchanged.
    run_collective_job(job, node, output, coordination, deadline)


if __name__ == "__main__":
    main()
