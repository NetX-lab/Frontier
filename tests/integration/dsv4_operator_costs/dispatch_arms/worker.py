"""Run one StepMind replica of the DeepSeek-V4 EP dispatch-arm measurement.

Every pass starts the collective benchmark under torchrun on all replicas.
The clean pass measures the graph sizes and the one-token eager lanes; the
isolated pass measures the eager lane vectors with a 6144-token lane under
the settings of the isolated stage that priced them. Both keep NCCL's
initialization log only. The tuning pass adds the per-collective tuning log,
which perturbs timing, so it writes to its own directory and is never read
as a price.
"""

from __future__ import annotations

import argparse
from contextlib import suppress
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

VLLM_VERSION = "v0.28.0"
BENCHMARK = "frontier.profiling.collectives.vllm_collective_benchmark"
# Rank 0 writes these only after every replica has joined the rendezvous.
BENCHMARK_RESULTS = ("plan.json", "measurements.jsonl", "kernels.jsonl", "summary.csv", "case_manifest.json")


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
            "-m", BENCHMARK, "--vllm_version", VLLM_VERSION, "--config", str(benchmark)]


def pass_benchmark(job: dict, run_pass: dict, output: Path) -> dict:
    identity = {"run_id": job["run_id"], "timing_regime": run_pass["name"],
                "gpus_per_node": job["gpus_per_node"]} if "prices" in job["benchmark"] else {}
    return {**job["benchmark"], **run_pass["settings"], **identity,
            "output_dir": str(output),
            "record_tuning_spans": run_pass["name"] == "tuning"}


def require_fresh_destination(root: Path, job: dict) -> None:
    """Refuse a destination an earlier attempt measured into; the benchmark appends its records."""
    used = [str(root / run_pass["name"] / name) for run_pass in job["passes"]
            for name in BENCHMARK_RESULTS if (root / run_pass["name"] / name).exists()]
    if used:
        raise FileExistsError(f"An earlier attempt wrote {used}; prepare a new output_dir")


def record_inventory(root: Path, node_rank: int) -> None:
    """Save the node's GPU inventory; a failed inventory marks it UNVERIFIED and the run continues."""
    inventory = root / f"node{node_rank}_nvidia_smi.txt"
    try:
        inventory.write_text(subprocess.run(["nvidia-smi"], capture_output=True, text=True,
                                            check=True).stdout)
    except (OSError, subprocess.CalledProcessError) as error:
        print("DISPATCH_ARMS_ADVISORY", "nvidia_smi", repr(error), flush=True)
        with suppress(OSError):
            inventory.write_text(f"UNVERIFIED {error!r}\n")


def list_cases(job: dict) -> None:
    """Print each pass's cases and run settings without a GPU."""
    with tempfile.TemporaryDirectory() as scratch:
        for run_pass in job["passes"]:
            benchmark = Path(scratch) / f"{run_pass['name']}.json"
            output = Path(job["output_dir"]) / run_pass["name"]
            benchmark.write_text(json.dumps(pass_benchmark(job, run_pass, output)))
            print("PASS", run_pass["name"], flush=True)
            subprocess.run([sys.executable, "-m", BENCHMARK, "--vllm_version", VLLM_VERSION,
                            "--config", str(benchmark), "--list-cases"], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--list-cases", action="store_true",
                        help="Print each pass's cases and run settings without a GPU")
    args = parser.parse_args()
    job = json.loads(args.config.read_text())
    if args.list_cases:
        list_cases(job)
        return
    node = node_identity(job, os.environ)
    root = Path(job["output_dir"])
    require_fresh_destination(root, job)
    root.mkdir(parents=True, exist_ok=True)
    record_inventory(root, node["node_rank"])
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
