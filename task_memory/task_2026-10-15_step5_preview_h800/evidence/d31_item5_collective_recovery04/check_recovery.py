"""CPU verification of the frozen D31 collective-only recovery stage.

This script never starts torchrun and never touches a cloud output path. It
validates the actual benchmark CLI plans, the prepared source/topology
bindings, the driver wrapper, the task-local launcher via real run_phase
coordination with recording subprocesses, and the inert submission dry-run.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from types import SimpleNamespace

sys.dont_write_bytecode = True

REPO = Path("/data/ycfeng/Frontier/.worktrees/step5-d31-collective-dde68f9")
sys.path.insert(0, str(REPO))
STAGE = REPO / "task_memory/step5_comm/d31_item5_collective04"
FROZEN01 = REPO / "task_memory/step5_comm/d31_item5_collective01"
SCRATCH = Path("/data/ycfeng/tmp/d31_item5_collective_recovery04")
PYTHON = "/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python"
TMP = Path("/data/ycfeng/tmp")
LABELS = ["control5", "before5", "single1", "after5"]
EXPECTED = {"control5": (10, 30, 10), "before5": (12, 36, 12),
            "single1": (12, 36, 12), "after5": (12, 36, 12)}
report = {"checks": [], "warnings": []}


def record(name: str, passed: bool, detail) -> None:
    report["checks"].append({"check": name, "status": "PASS" if passed else "FAIL",
                             "detail": detail})
    print(("PASS " if passed else "FAIL ") + name, flush=True)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_static() -> None:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO, text=True)
    record("source_head_unchanged", head == "dde68f925577fed3755217c6b96cd5177f34ea5a", head)
    record("source_worktree_clean", status.strip() == "", status)
    hashes = json.loads((STAGE / "sequence_sha256.json").read_text())
    actual = {str(path.relative_to(STAGE)): sha256(path)
              for path in sorted(STAGE.rglob("*")) if path.is_file()
              and path.name != "sequence_sha256.json"}
    record("sequence_hashes_complete", actual == hashes,
           {"listed": len(hashes), "actual": len(actual),
            "missing": sorted(set(hashes) - set(actual)),
            "extra": sorted(set(actual) - set(hashes))})
    shell_files = ["run_sequence.sh", "run_collective_on_worker.sh", "submit_with_env.sh",
                   *[f"{label}/submit_with_env.sh" for label in LABELS]]
    syntax = {}
    for name in shell_files:
        result = subprocess.run(["bash", "-n", str(STAGE / name)], capture_output=True, text=True)
        syntax[name] = {"returncode": result.returncode, "stderr": result.stderr}
    record("shell_syntax", all(row["returncode"] == 0 for row in syntax.values()), syntax)
    launch_text = "\n".join((STAGE / name).read_text() for name in
                            ("run_sequence.sh", "run_collective_on_worker.sh",
                             "collective_worker.py", "submit_sequence.py"))
    forbidden = [token for token in ("step5_dispatch_probe", "probe_command",
                                     "native_dispatch", "native_dispatch_report")
                 if token in launch_text]
    record("no_native_probe_launch_surface", not forbidden, {"forbidden_tokens": forbidden})
    image_expected = (STAGE / "expected_image_sources.json").read_bytes()
    record("frozen_image_sources_unchanged",
           image_expected == (FROZEN01 / "expected_image_sources.json").read_bytes(),
           {"sha256": sha256(STAGE / "expected_image_sources.json")})
    record("inspect_image_copy_unchanged",
           (STAGE / "inspect_image.py").read_bytes() == (FROZEN01 / "inspect_image.py").read_bytes(),
           {"sha256": sha256(STAGE / "inspect_image.py")})


def check_benchmark_plans() -> None:
    env = {**os.environ, "PYTHONPATH": str(REPO), "PYTHONDONTWRITEBYTECODE": "1",
           "TMPDIR": str(TMP)}
    plans = {}
    for label in LABELS:
        benchmark = STAGE / label / "benchmark.json"
        command = [PYTHON, "-m", "frontier.profiling.collectives.vllm_collective_benchmark",
                   "--config", str(benchmark), "--list-cases"]
        result = subprocess.run(command, cwd=REPO, env=env, text=True,
                                capture_output=True, timeout=30)
        lines = [line for line in result.stdout.splitlines() if line.strip()]
        match = re.fullmatch(r"cases (\d+) passes (\d+) measurements (\d+)", lines[-1]) if lines else None
        cases, rows, kernels = EXPECTED[label]
        plans[label] = {"command": command, "returncode": result.returncode,
                        "stderr": result.stderr, "tail": lines[-1] if lines else None,
                        "case_lines": len(lines) - 1 if lines else 0}
        passed = (result.returncode == 0 and match is not None
                  and int(match.group(1)) == cases and int(match.group(2)) == 3
                  and int(match.group(3)) == rows and len(lines) - 1 == kernels)
        record(f"list_cases_{label}", passed, plans[label])
    report["benchmark_plans"] = plans


def check_prepared(worker) -> None:
    facts = {}
    jobs = {}
    outputs = []
    for label in LABELS:
        job = json.loads((STAGE / label / "job.json").read_text())
        jobs[label] = job
        outputs.append(job["output_dir"])
        worker.validate_topology(job)
        worker.verify_sources(job)
        identities = []
        for rank in range(4):
            env = {"NODE_RANK": str(rank), "NODE_COUNT": "4", "PROC_PER_NODE": "8",
                   "MASTER_ADDR": "10.0.0.1"}
            identities.append(worker.node_identity(job, env))
        commands = [worker.collective_command(job, identity) for identity in identities]
        command_text = "\n".join(" ".join(command) for command in commands)
        passed = (job["run_id"].endswith("_20261029d")
                  and "_20261029c" not in job["output_dir"]
                  and "_20261029a" not in job["output_dir"]
                  and job["image"] ==
                  "hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:"
                  "f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee"
                  and job["expected"]["measurements"] == EXPECTED[label][1]
                  and job["expected"]["kernel_rows"] == EXPECTED[label][2]
                  and all(command[0] == sys.executable for command in commands)
                  and all(command[1:3] == ["-m", "torch.distributed.run"] for command in commands)
                  and all(command[[i for i, c in enumerate(command) if c == "-m"][-1] + 1] ==
                          "frontier.profiling.collectives.vllm_collective_benchmark"
                          for command in commands)
                  and "step5_dispatch_probe" not in command_text
                  and all("--master-port=29610" in command for command in commands)
                  and all(job["benchmark"] in command for command in commands))
        record(f"prepared_topology_and_command_{label}", passed,
               {"run_id": job["run_id"], "output_dir": job["output_dir"],
                "expected": job["expected"], "ranks": [row["ranks"] for row in identities],
                "master_port": [next(c for c in cmd if c.startswith("--master-port="))
                                for cmd in commands]})
        facts[label] = {"source_hashes": len(job["source_hashes"]),
                        "launch_scope": job.get("launch_scope"),
                        "native_probe_execution": job.get("native_probe_execution")}
    normalized = {}
    for label in ("before5", "single1", "after5"):
        benchmark = json.loads((STAGE / label / "benchmark.json").read_text())
        benchmark.pop("calls_per_repeat")
        benchmark.pop("output_dir")
        normalized[label] = benchmark
    record("selected_configs_equal_except_calls_and_output",
           normalized["before5"] == normalized["single1"] == normalized["after5"],
           {"labels": sorted(normalized),
            "equal": normalized["before5"] == normalized["single1"] == normalized["after5"]})
    control = json.loads((STAGE / "control5/benchmark.json").read_text())
    record("control5_is_historical_b16",
           [s["name"] for s in control["grid"]["scenarios"]] == ["graph_decode_b16"]
           and "native_call_names" not in control["grid"]
           and control["calls_per_repeat"] == 5,
           {"scenarios": [s["name"] for s in control["grid"]["scenarios"]],
            "native_call_names": control["grid"].get("native_call_names")})
    sequence = json.loads((STAGE / "sequence.json").read_text())
    record("allocation_and_timeouts",
           sequence["resources"]["replica"] == 4 and sequence["resources"]["gpu"] == 8
           and sequence["resources"]["positive_tags"] == ["H200"]
           and sequence["resources"]["preemptible"] is False
           and sequence["charged_group"] == "step_main"
           and sequence["phase_deadline_seconds"] == 900
           and sequence["outer_timeout_seconds"] == 1800
           and sequence["command"].startswith("timeout 1800 bash "),
           {"resources": sequence["resources"], "command": sequence["command"],
            "phase_deadline_seconds": sequence["phase_deadline_seconds"],
            "outer_timeout_seconds": sequence["outer_timeout_seconds"]})
    nccl = {key: value for key, value in os.environ.items() if key.startswith("NCCL_")}
    record("platform_nccl_environment_preserved",
           not any(key == "NCCL_" for key in sequence["resources"]["envs"])
           and all(name in sequence["resources"]["envs"]
                   for name in ("NCCL_DEBUG", "NCCL_DEBUG_SUBSYS")),
           {"resource_envs": sequence["resources"]["envs"], "host_nccl_keys": sorted(nccl)})
    record("distinct_phase_outputs_and_coordination",
           len(set(outputs)) == 4
           and len({str((STAGE / label).resolve()) for label in LABELS}) == 4,
           {"output_dirs": outputs,
            "coordination_dirs": [f"{label}/runtime" for label in LABELS]})
    report["prepared"] = facts


def check_driver_wrapper() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="d31_wrapper_", dir=TMP))
    env_script = tmp / "bash_env"
    env_script.write_text('test() { if [ "$1" = "-e" ]; then return 0; fi; builtin test "$@"; }\n')
    results = {}
    for driver in ("570.124.06", "580.82.07"):
        producer = ("#!/bin/bash\n"
                    f"printf '%s\\n' '{driver}'\nsleep 0.05\n"
                    f"for i in {{2..8}}; do printf '%s\\n' '{driver}'; done\nexit 0\n")
        downstream = ('#!/bin/bash\necho "$VLLM_ENABLE_CUDA_COMPATIBILITY|$LD_LIBRARY_PATH"\n'
                      'echo "ARGV $*"\nenv | sed -n "/^NCCL_/p"\n')
        bin_dir = tmp / driver.replace(".", "_")
        bin_dir.mkdir()
        for name, text in {"nvidia-smi": producer, "python3": downstream}.items():
            path = bin_dir / name
            path.write_text(text)
            path.chmod(0o755)
        nccl = {name: value for name, value in os.environ.items() if name.startswith("NCCL_")}
        nccl.update(NCCL_IB_HCA="=mlx5_bond100,mlx5_bond101",
                    NCCL_SOCKET_IFNAME="bond0", NCCL_IB_GID_INDEX="3",
                    NCCL_NET_PLUGIN="stepfun")
        env = {**os.environ, "PATH": f"{bin_dir}:/usr/bin:/bin",
               "BASH_ENV": str(env_script), "LD_LIBRARY_PATH": "/existing", **nccl}
        result = subprocess.run(["bash", str(STAGE / "run_collective_on_worker.sh"), "unused.json"],
                                env=env, text=True, capture_output=True, timeout=5)
        expected_dir = ("/usr/local/cuda-13.0/compat" if driver.startswith("570")
                        else "/usr/local/nvidia/lib64")
        enabled = "1" if driver.startswith("570") else "0"
        lines = result.stdout.splitlines()
        passed = (result.returncode == 0 and lines
                  and lines[0] == f"{enabled}|{expected_dir}:/existing"
                  and "collective_worker.py --config unused.json" in lines[1]
                  and dict(line.split("=", 1) for line in lines[2:]) == nccl)
        results[driver] = {"returncode": result.returncode, "stdout": lines,
                           "stderr": result.stderr}
        record(f"driver_recipe_{driver.split('.')[0]}", passed, results[driver])
    bin_dir = tmp / "unsupported"
    bin_dir.mkdir()
    (bin_dir / "nvidia-smi").write_text("#!/bin/bash\necho 550.1\n")
    (bin_dir / "nvidia-smi").chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}:/usr/bin:/bin", "BASH_ENV": str(env_script)}
    result = subprocess.run(["bash", str(STAGE / "run_collective_on_worker.sh"), "unused.json"],
                            env=env, text=True, capture_output=True, timeout=5)
    record("driver_recipe_unsupported", result.returncode == 1
           and "Unsupported observed driver branch" in result.stderr,
           {"returncode": result.returncode, "stderr": result.stderr})


def load_worker():
    spec = importlib.util.spec_from_file_location("d31_collective_worker",
                                                  STAGE / "collective_worker.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_repo_worker():
    """Load the exact shared worker by path, independent of the tests namespace."""
    spec = importlib.util.spec_from_file_location(
        "d31_repo_worker", REPO / "tests/integration/step5_comm/worker.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_launcher_import() -> None:
    """Run the actual launcher and its shared worker under the colliding package."""
    hostile = SCRATCH / "repro/hostile"
    (hostile / "tests/__init__.py").parent.mkdir(parents=True, exist_ok=True)
    (hostile / "tests/__init__.py").write_text(
        '"""Scratch regular package used only to reproduce the launcher import collision."""\n')
    repo_worker = str(REPO / "tests/integration/step5_comm/worker.py")
    repo_transport = str(REPO / "tests/integration/step5_comm/transport.py")
    probe = ("import importlib.util,json\n"
             f"spec=importlib.util.spec_from_file_location('d31_stage04_probe',{str(STAGE / 'collective_worker.py')!r})\n"
             "module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)\n"
             "transport=module.worker.local_module('transport')\n"
             "print(json.dumps({'worker_file':module.worker.__file__,"
             "'transport_file':transport.__file__}))\n")
    attempts = {}
    for interpreter in (PYTHON, "/usr/bin/python3"):
        for hostile_enabled in (False, True):
            pythonpath = f"{REPO}:{hostile}" if hostile_enabled else str(REPO)
            env = {**os.environ, "PYTHONPATH": pythonpath,
                   "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": str(TMP)}
            help_result = subprocess.run(
                [interpreter, str(STAGE / "collective_worker.py"), "--help"],
                cwd=TMP, env=env, text=True, capture_output=True, timeout=60)
            probe_result = subprocess.run([interpreter, "-c", probe], cwd=TMP, env=env,
                                          text=True, capture_output=True, timeout=60)
            observed = json.loads(probe_result.stdout) if probe_result.returncode == 0 else {}
            key = f"{Path(interpreter).name}:hostile={hostile_enabled}"
            attempts[key] = {
                "pythonpath": pythonpath, "interpreter": interpreter,
                "help_command": [interpreter, str(STAGE / "collective_worker.py"), "--help"],
                "help_returncode": help_result.returncode,
                "help_stdout": help_result.stdout,
                "help_stderr": help_result.stderr,
                "probe_command": [interpreter, "-c", probe],
                "probe_returncode": probe_result.returncode,
                "probe_stdout": probe_result.stdout,
                "probe_stderr": probe_result.stderr,
                "worker_file": observed.get("worker_file"),
                "transport_file": observed.get("transport_file")}
            attempts[key]["passed"] = (
                help_result.returncode == 0 and "usage:" in help_result.stdout
                and probe_result.returncode == 0
                and observed.get("worker_file") == repo_worker
                and observed.get("transport_file") == repo_transport)
    record("actual_launcher_import_and_local_module",
           len(attempts) == 4 and all(row["passed"] for row in attempts.values()),
           {"expected_worker": repo_worker, "expected_transport": repo_transport,
            "attempts": attempts})


def _run_nodes(module, job, tmp: Path, failures: dict | None = None,
               patches: dict | None = None):
    """Run four real run_phase coordinations with a recording subprocess."""
    worker = module.worker
    failures = failures or {}
    recorder = []
    local = threading.local()
    phase = job["run_id"]
    original_run = worker.subprocess.run
    original_manifest = worker.runtime_manifest
    original_local_module = worker.local_module
    original_verify = worker.verify_sources

    def fake_run(command, *args, **kwargs):
        recorder.append({"node_rank": local.rank, "command": list(command)})
        return SimpleNamespace(returncode=failures.get(local.rank, 0))

    class FakeTransport:
        @staticmethod
        def snapshot():
            return {"status": "PASS", "advisory_only": True}

        @staticmethod
        def check_logs(logs, nodes):
            return {"status": "PASS", "advisory_only": True, "observed_logs": len(logs)}

    worker.subprocess.run = fake_run
    worker.runtime_manifest = (patches or {}).get(
        "runtime_manifest", lambda job, node: {"status": "PASS", "host": "cpu-check"})
    worker.local_module = (patches or {}).get(
        "local_module", lambda name: FakeTransport)
    if "verify_sources" in (patches or {}):
        worker.verify_sources = patches["verify_sources"]

    tmp.mkdir(parents=True, exist_ok=True)
    root = tmp / "root"
    job = {**job, "output_dir": str(root)}
    coordination = tmp / "coordination"
    errors = {}
    results = {}

    def run_node(rank):
        local.rank = rank
        node = {"node_rank": rank, "node_count": 4, "gpus_per_node": 8,
                "master_addr": "10.0.0.1", "ranks": list(range(rank * 8, (rank + 1) * 8))}
        try:
            deadline = time.monotonic() + 30
            output = worker.prepare_output(job, node, coordination, deadline)
            (output / "worker.log").write_text("CPU recording subprocess\n")
            results[rank] = module.run_collective_job(
                job, node, output, coordination, deadline)
        except BaseException as error:  # noqa: BLE001 - preserve the exact exit
            errors[rank] = error

    try:
        threads = [threading.Thread(target=run_node, args=(rank,)) for rank in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=15)
    finally:
        worker.subprocess.run = original_run
        worker.runtime_manifest = original_manifest
        worker.local_module = original_local_module
        worker.verify_sources = original_verify

    exits = [json.loads((coordination / f"node_{rank}_collective_exit.json").read_text())
             for rank in range(4)
             if (coordination / f"node_{rank}_collective_exit.json").is_file()]
    result_path = root / "result.json"
    result = json.loads(result_path.read_text()) if result_path.is_file() else None
    return {"recorder": recorder, "errors": errors, "results": results,
            "exits": exits, "result": result, "root": root, "coordination": coordination}


def check_launcher_success(module) -> None:
    tmp = Path(tempfile.mkdtemp(prefix="d31_launcher_ok_", dir=TMP))
    all_commands, all_exits, results = [], [], {}
    for label in LABELS:
        job = json.loads((STAGE / label / "job.json").read_text())
        run = _run_nodes(module, job, tmp / label)
        all_commands.extend(run["recorder"])
        all_exits.extend(run["exits"])
        results[label] = {"errors": {str(k): repr(v) for k, v in run["errors"].items()},
                          "exits": run["exits"], "result": run["result"]}
        record(f"launcher_four_nodes_{label}",
               not run["errors"] and len(run["exits"]) == 4
               and all(row["returncode"] == 0 for row in run["exits"])
               and run["result"] is not None
               and all((run["root"] / f"node_{rank}/collective_exit.json").is_file() for rank in range(4))
               and not (run["root"] / "node_0/result.json").exists()
               and run["result"]["execution_completed"] is True
               and len(run["result"]["node_exits"]) == 4
               and "target_topology_qualified" not in run["result"]
               and "cost_data_qualified" not in run["result"]
               and "native_dispatch_status" not in run["result"],
               results[label])
    record("launcher_sixteen_node_exits", len(all_exits) == 16
           and sorted((row["node_rank"], row["returncode"]) for row in all_exits)
           == sorted((rank, 0) for rank in list(range(4)) * 4),
           {"exit_records": len(all_exits)})
    texts = [" ".join(row["command"]) for row in all_commands]
    record("launcher_runs_only_collective_cli", len(all_commands) == 16
           and all("frontier.profiling.collectives.vllm_collective_benchmark" in text
                   for text in texts)
           and not any("step5_dispatch_probe" in text for text in texts),
           {"commands": len(all_commands),
            "first": texts[0] if texts else None})
    report["launcher_success"] = results
    report["launcher_commands"] = all_commands


def check_launcher_abort(module) -> None:
    tmp = Path(tempfile.mkdtemp(prefix="d31_launcher_fail_", dir=TMP))
    job = json.loads((STAGE / "control5/job.json").read_text())
    # Node 2 returns 7; every node must publish its exit record, and the sequence stops.
    run = _run_nodes(module, job, tmp, failures={2: 7})
    first_phase_exits = len(run["exits"])
    aborted = (0 in run["errors"] and isinstance(run["errors"].get(0), SystemExit)
               and run["errors"][0].code == 7)
    later_outputs = sorted(str(path) for path in tmp.rglob("*before5*"))
    record("launcher_nonzero_collective_is_fatal",
           first_phase_exits == 4 and aborted,
           {"exit_records": run["exits"],
            "node_errors": {str(k): repr(v) for k, v in run["errors"].items()}})
    record("launcher_aborts_subsequent_phases",
           aborted and not later_outputs,
           {"aborted_phase": "control5", "later_phase_outputs": later_outputs})
    report["launcher_abort"] = {
        "exit_records": run["exits"],
        "node_errors": {str(k): repr(v) for k, v in run["errors"].items()},
        "next_phase_launched": bool(later_outputs)}


def check_launcher_advisory_faults(module) -> None:
    tmp = Path(tempfile.mkdtemp(prefix="d31_launcher_advisory_", dir=TMP))
    job = json.loads((STAGE / "after5/job.json").read_text())

    def failing_verify(job):
        raise RuntimeError("source advisory fault")

    def failing_manifest(job, node):
        raise RuntimeError("runtime advisory fault")

    def failing_local_module(name):
        raise RuntimeError("transport advisory fault")

    run = _run_nodes(module, job, tmp, patches={
        "verify_sources": failing_verify,
        "runtime_manifest": failing_manifest,
        "local_module": failing_local_module})
    result = run["result"] or {}
    advisories = result.get("advisories", {})
    record("auxiliary_faults_do_not_block_collective",
           not run["errors"] and len(run["exits"]) == 4
           and all(row["returncode"] == 0 for row in run["exits"])
           and advisories.get("source_integrity") == "UNVERIFIED"
           and advisories.get("manifest") == "UNVERIFIED"
           and advisories.get("transport_snapshot") == "UNVERIFIED"
           and advisories.get("image_source") == "UNVERIFIED"
           and result.get("execution_completed") is True,
           {"errors": {str(k): repr(v) for k, v in run["errors"].items()},
            "advisories": advisories, "result": result})
    report["launcher_advisory_faults"] = {
        "errors": {str(k): repr(v) for k, v in run["errors"].items()},
        "advisories": advisories}

    image_check = Path(tempfile.mkdtemp(prefix="d31_image_", dir=TMP))
    shutil.copy2(STAGE / "inspect_image.py", image_check / "inspect_image.py")
    shutil.copy2(STAGE / "expected_image_sources.json",
                 image_check / "expected_image_sources.json")
    env = {**os.environ, "NODE_RANK": "0", "PYTHONDONTWRITEBYTECODE": "1"}
    result2 = subprocess.run([PYTHON, str(image_check / "inspect_image.py")],
                             env=env, text=True, capture_output=True, timeout=10)
    receipt = json.loads((image_check / "image_source_node_0.json").read_text())
    record("image_source_failure_is_advisory_and_exits_zero",
           result2.returncode == 0 and receipt["status"] == "UNVERIFIED"
           and bool(receipt["errors"]),
           {"returncode": result2.returncode, "stdout": result2.stdout,
            "status": receipt["status"], "errors": receipt["errors"]})


def check_dry_run() -> None:
    plan = json.loads((STAGE / "sequence.json").read_text())
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": str(TMP)}
    env.pop("STEPMIND_BACKEND", None)
    result = subprocess.run([PYTHON, str(STAGE / "submit_sequence.py"), "--dry-run"],
                            env=env, text=True, capture_output=True, timeout=20)
    receipt = SCRATCH / "dry_run_20261029d.json"
    receipt.write_text(result.stdout)
    parsed = json.loads(result.stdout) if result.returncode == 0 else None
    record("submit_dry_run_inert", result.returncode == 0 and parsed == plan,
           {"returncode": result.returncode, "stderr": result.stderr,
            "receipt": str(receipt), "matches_sequence": parsed == plan})
    blocked = subprocess.run(
        [PYTHON, "-c",
         "import runpy,sys\n"
         "class Block:\n"
         "    def find_spec(self, fullname, path=None, target=None):\n"
         "        if fullname == 'steptron' or fullname.startswith('steptron.'):\n"
         "            raise RuntimeError('blocked import ' + fullname)\n"
         "        return None\n"
         "sys.meta_path.insert(0, Block())\n"
         f"sys.argv = [{str(STAGE / 'submit_sequence.py')!r}, '--dry-run']\n"
         f"runpy.run_path({str(STAGE / 'submit_sequence.py')!r}, run_name='__main__')\n"],
        env=env, text=True, capture_output=True, timeout=20)
    record("dry_run_does_not_import_steptron",
           blocked.returncode == 0 and blocked.stdout == result.stdout,
           {"returncode": blocked.returncode, "stderr": blocked.stderr})
    report["dry_run"] = {"receipt": str(receipt), "returncode": result.returncode,
                         "matches_sequence": parsed == plan}


def check_frozen_stage_clean() -> None:
    forbidden = []
    for path in STAGE.rglob("*"):
        relative = str(path.relative_to(STAGE))
        name = path.name
        if (name in ("runtime", "submission_attempt.json", "__pycache__")
                or name.endswith(".pyc") or name.endswith(".pending")
                or name.startswith("image_source_node_")):
            forbidden.append(relative)
    record("no_runtime_submission_or_cache_artifacts", not forbidden, forbidden)
    files = sorted(str(path.relative_to(STAGE)) for path in STAGE.rglob("*") if path.is_file())
    report["stage_files"] = files
    report["stage_file_count"] = len(files)



def check_sequence_execution() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="d31_sequence_cpu_", dir=TMP))
    bash_env = tmp / "bash_env"
    bash_env.write_text("python3() { return 1; }\n"
                        "bash() { printf '%s\\n' \"$2\" >> \"$D31_CPU_COMMAND_LOG\"; "
                        "case \"$2\" in *before5/job.json) return \"$D31_CPU_SECOND_EXIT\";; esac; return 0; }\n")
    for code in (0, 7):
        log = tmp / f"commands_{code}.txt"
        result = subprocess.run(["/usr/bin/bash", str(STAGE / "run_sequence.sh")],
                                env={**os.environ, "BASH_ENV": str(bash_env),
                                     "D31_CPU_COMMAND_LOG": str(log), "D31_CPU_SECOND_EXIT": str(code)},
                                text=True, capture_output=True, timeout=10)
        observed = [Path(line).parent.name for line in log.read_text().splitlines()]
        expected = LABELS if code == 0 else LABELS[:2]
        record(f"actual_sequence_shell_exit_{code}", result.returncode == code
               and observed == expected and "advisory_only=1" in result.stderr,
               {"returncode": result.returncode, "observed_phases": observed,
                "image_fault_reported": "advisory_only=1" in result.stderr})


def main() -> None:
    try:
        check_static()
        check_benchmark_plans()
        repo_worker = load_repo_worker()
        check_prepared(repo_worker)
        check_driver_wrapper()
        module = load_worker()
        check_launcher_import()
        check_launcher_success(module)
        check_launcher_abort(module)
        check_sequence_execution()
        check_launcher_advisory_faults(module)
        check_dry_run()
        check_frozen_stage_clean()
    except BaseException:
        report["exception"] = traceback.format_exc()
        report["checks"].append({"check": "unhandled_exception", "status": "FAIL",
                                 "detail": report["exception"]})
    failures = [row for row in report["checks"] if row["status"] != "PASS"]
    report["status"] = "PASS" if not failures else "FAIL"
    output = SCRATCH / "check_recovery_report_20261029d.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print("REPORT", output, report["status"], flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
