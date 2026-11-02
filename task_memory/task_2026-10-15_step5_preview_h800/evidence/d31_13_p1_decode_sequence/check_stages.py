"""CPU check of the two prepared D31.13 P1 stages; no platform or GPU calls.

Usage: python check_stages.py <stage repository worktree> <report path>
"""

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

repo = Path(sys.argv[1]).resolve()
report_path = Path(sys.argv[2])
EXPECTED_HEAD = "6a4bcaee"
SCRATCH = Path("/data/ycfeng/tmp/p1_stage_check")
results = []


def record(name, passed, detail=None):
    results.append(dict(check=name, passed=bool(passed), detail=detail))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_stage_worker(stage):
    spec = importlib.util.spec_from_file_location(f"stage_worker_{stage.name}", stage / "collective_worker.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_nodes(module, job, node_count):
    """Run every node's launcher in a thread with the collective subprocess replaced."""
    worker, commands = module.worker, []
    worker.subprocess = SimpleNamespace(run=lambda command: commands.append(command) or SimpleNamespace(returncode=0))
    worker.runtime_manifest = lambda job, node: {"status": "PASS"}
    worker.local_module = lambda name: SimpleNamespace(snapshot=lambda: {"status": "PASS"},
                                                       check_logs=lambda logs, nodes: {"status": "PASS"})
    tmp = Path(tempfile.mkdtemp(prefix="p1_stage_nodes_", dir=SCRATCH))
    job = {**job, "output_dir": str(tmp / job["run_id"])}
    coordination, results_by_rank, errors = tmp / "coordination", {}, {}

    def node_main(rank):
        node = {"node_rank": rank, "node_count": node_count, "gpus_per_node": 8,
                "master_addr": "10.0.0.1", "ranks": list(range(rank * 8, (rank + 1) * 8))}
        try:
            deadline = time.monotonic() + 30
            output = worker.prepare_output(job, node, coordination, deadline)
            (output / "worker.log").write_text("CPU check\n")
            results_by_rank[rank] = module.run_collective_job(job, node, output, coordination, deadline)
        except BaseException as error:  # Report every node's failure, including SystemExit.
            errors[rank] = repr(error)

    threads = [threading.Thread(target=node_main, args=(rank,)) for rank in range(node_count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    root = Path(job["output_dir"])
    return dict(commands=commands, errors=errors, results=results_by_rank,
                result_json=json.loads((root / "result.json").read_text()) if (root / "result.json").is_file() else None)


def check_stage(dp):
    stage = repo / f"task_memory/step5_comm/d31_13_p1_dp{dp}"
    plan = json.loads((stage / "sequence.json").read_text())
    job = json.loads((stage / "decode_sequence/job.json").read_text())
    hashes = json.loads((stage / "sequence_sha256.json").read_text())
    actual = {str(p.relative_to(stage)): sha256(p) for p in sorted(stage.rglob("*"))
              if p.is_file() and p.name != "sequence_sha256.json"}
    record(f"dp{dp}_sequence_hashes_complete", actual == hashes)
    sys.path.insert(0, str(repo))
    from tests.integration.step5_comm.worker import verify_sources
    try:
        verify_sources(job)
        record(f"dp{dp}_job_sources_verified", True)
    except ValueError as error:
        record(f"dp{dp}_job_sources_verified", False, str(error))
    resources = plan["resources"]
    record(f"dp{dp}_allocation", resources["gpu"] == 8 and resources["replica"] == dp
           and resources["preemptible"] is False and resources["positive_tags"] == ["H200"]
           and "custom_resources" not in resources and plan["charged_group"] == "step_main"
           and resources["image"] == plan["image"] == job["image"]
           and resources["mounts"] == ["juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp"]
           and not any(k.startswith("NCCL_") and k not in ("NCCL_DEBUG", "NCCL_DEBUG_SUBSYS")
                       for k in resources["envs"]),
           dict(gpu=resources["gpu"], replica=resources["replica"], envs=resources["envs"]))
    record(f"dp{dp}_timeouts", job["resources"]["timeout_seconds"] == 2400
           and plan["command"].startswith("timeout 2700 bash ") and plan["command"].endswith("/run_sequence.sh"),
           plan["command"])
    record(f"dp{dp}_cloud_output", job["output_dir"] == f"/mnt/codesign-exp/ycfeng/frontier/step5_comm/{job['run_id']}"
           and Path(job["output_dir"]).name == job["run_id"], job["output_dir"])
    benchmark = json.loads(Path(job["benchmark"]).read_text())
    record(f"dp{dp}_benchmark_settings", benchmark["engine"]["data_parallel_size"] == dp
           and (benchmark["warmup_calls"], benchmark["repeats"], benchmark["calls_per_repeat"], benchmark["passes"]) == (3, 30, 5, 3)
           and benchmark["shuffle_seed"] == 20261102 and len(benchmark["grid"]["native_call_names"]) == 10
           and benchmark["grid"]["cuda_graph_batch_sizes"] == [1, 2, 4, 8, 16, 24, 32]
           and (Path(job["benchmark"]).parent / benchmark["decode_sequence"]["template"]).is_file())
    record(f"dp{dp}_expected_counts", job["expected"]["cases"] == 70 and job["expected"]["sequence_cases"] == 11
           and job["expected"]["sequence_profiled_replays"] == 35, job["expected"])
    dry = subprocess.run(["/usr/bin/python3", "-S", str(stage / "submit_sequence.py"), "--dry-run"],
                         capture_output=True, text=True, timeout=60)
    record(f"dp{dp}_dry_run_inert", dry.returncode == 0 and json.loads(dry.stdout) == plan
           and not (stage / "submission_attempt.json").exists(), dry.stderr[-500:])

    module = load_stage_worker(stage)
    with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
        fake = Path(tmp)
        (fake / "expected_image_sources.json").write_text("{}\n")
        module.__file__ = str(fake / "collective_worker.py")
        for rank in range(dp - 1):
            (fake / f"image_source_node_{rank}.json").write_text('{"status": "PASS"}\n')
        partial = module.image_source_evidence(dp)["status"]
        (fake / f"image_source_node_{dp - 1}.json").write_text('{"status": "PASS"}\n')
        complete = module.image_source_evidence(dp)["status"]
    record(f"dp{dp}_image_receipts_per_node", (partial, complete) == ("UNVERIFIED", "PASS"), [partial, complete])
    module = load_stage_worker(stage)
    run = run_nodes(module, job, dp)
    expected_command = module.worker.collective_command(job, {"node_rank": 0, "node_count": dp,
        "gpus_per_node": 8, "master_addr": "10.0.0.1", "ranks": list(range(8))})
    record(f"dp{dp}_launcher_all_nodes", not run["errors"] and len(run["results"]) == dp
           and run["result_json"] is not None and len(run["result_json"]["node_exits"]) == dp,
           dict(errors=run["errors"]))
    record(f"dp{dp}_launcher_runs_only_collective_cli", len(run["commands"]) == dp
           and all("frontier.profiling.collectives.vllm_collective_benchmark" in c
                   and c[-2:] == ["--config", job["benchmark"]] for c in run["commands"])
           and not any("step5_dispatch_probe" in " ".join(c) for c in run["commands"])
           and expected_command[-2:] == ["--config", job["benchmark"]],
           [" ".join(c[-4:]) for c in run["commands"]])


head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
status = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True)
record("source_head", head.startswith(EXPECTED_HEAD), head)
record("source_worktree_clean", status.strip() == "", status)
SCRATCH.mkdir(parents=True, exist_ok=True)
for dp in (4, 2):
    check_stage(dp)
report = dict(repository=str(repo), passed=all(r["passed"] for r in results), checks=results)
report_path.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({"passed": report["passed"], "failed": [r["check"] for r in results if not r["passed"]],
                  "checks": len(results)}, indent=2))
raise SystemExit(0 if report["passed"] else 1)
