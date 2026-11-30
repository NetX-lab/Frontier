"""Run one StepMind replica of the DeepSeek-V4 EP dispatch-arm measurement.

Every pass starts the collective benchmark under torchrun on all replicas.
The clean pass keeps NCCL's initialization log only. The tuning pass adds the
per-collective tuning log, which perturbs timing, so it writes to its own
directory and is never read as a price.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

VLLM_VERSION = "v0.28.0"


def node_identity(job: dict, env) -> dict:
    """Read the platform rank variables that Steptron's rtorchrun.sh reads."""
    rank, nodes, local = (int(env[key]) for key in ("NODE_RANK", "NODE_COUNT", "PROC_PER_NODE"))
    if nodes != job["resources"]["replica"] or local != job["gpus_per_node"]:
        raise ValueError("Platform NODE_COUNT/PROC_PER_NODE differs from the prepared resources")
    return {"node_rank": rank, "node_count": nodes, "master_addr": env["MASTER_ADDR"]}


def pass_command(job: dict, node: dict, run_pass: dict, benchmark: Path) -> list[str]:
    return [sys.executable, "-m", "torch.distributed.run",
            f"--nproc-per-node={job['gpus_per_node']}", f"--nnodes={node['node_count']}",
            f"--node-rank={node['node_rank']}", f"--master-addr={node['master_addr']}",
            f"--master-port={run_pass['master_port']}",
            "-m", "frontier.profiling.collectives.vllm_collective_benchmark",
            "--vllm_version", VLLM_VERSION, "--config", str(benchmark)]


def pass_benchmark(job: dict, run_pass: dict, output: Path) -> dict:
    return {**job["benchmark"], **run_pass["settings"], "output_dir": str(output)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    job = json.loads(args.config.read_text())
    node = node_identity(job, os.environ)
    root = Path(job["output_dir"])
    root.mkdir(parents=True, exist_ok=True)
    smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True).stdout
    (root / f"node{node['node_rank']}_nvidia_smi.txt").write_text(smi)
    for run_pass in job["passes"]:
        output = root / run_pass["name"]
        output.mkdir(exist_ok=True)
        benchmark = output / f"benchmark_node{node['node_rank']}.json"
        benchmark.write_text(json.dumps(pass_benchmark(job, run_pass, output), indent=1) + "\n")
        env = {**os.environ, **run_pass["envs"], "NCCL_DEBUG_FILE": str(output / "nccl.%h.%p.log")}
        print("PASS", run_pass["name"], "node", node["node_rank"], flush=True)
        subprocess.run(pass_command(job, node, run_pass, benchmark), env=env, check=True)


if __name__ == "__main__":
    main()
