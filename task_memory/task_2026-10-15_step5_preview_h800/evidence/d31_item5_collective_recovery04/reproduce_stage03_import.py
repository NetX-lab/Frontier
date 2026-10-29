"""Reproduce the stage03 launcher import failure under an ambient regular tests package.

The probe runs the actual old collective_worker.py with --help. A scratch regular
``tests`` package that has no ``integration`` subpackage is placed after the real
repository on PYTHONPATH, so Python selects it over the repository namespace package.
No GPU runtime or cloud path is touched.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys

REPO = Path("/data/ycfeng/Frontier/.worktrees/step5-d31-collective-dde68f9")
STAGE03 = REPO / "task_memory/step5_comm/d31_item5_collective03"
SCRATCH = Path("/data/ycfeng/tmp/d31_item5_collective_recovery04")
HOSTILE = SCRATCH / "repro/hostile"
PYTHON = "/data/ycfeng/envs/frontier-runtime-py310-d29-20261025/bin/python"
RECEIPT = SCRATCH / "repro/stage03_import_reproduction_20261029d.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def limit_memory() -> None:
    limit = 30 * 1024**3
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))


def main() -> None:
    (HOSTILE / "tests/__init__.py").parent.mkdir(parents=True, exist_ok=True)
    (HOSTILE / "tests/__init__.py").write_text(
        '"""Scratch regular package used only to reproduce the launcher import collision."""\n')
    environment = {**os.environ, "PYTHONPATH": f"{REPO}:{HOSTILE}",
                   "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": "/data/ycfeng/tmp"}
    interpreter_versions = {}
    attempts = {}
    for interpreter in (PYTHON, "/usr/bin/python3"):
        version = subprocess.run([interpreter, "-c", "import sys; print(sys.version)"],
                                 env=environment, text=True, capture_output=True, timeout=60)
        interpreter_versions[interpreter] = version.stdout.strip()
        command = [interpreter, str(STAGE03 / "collective_worker.py"), "--help"]
        result = subprocess.run(command, cwd="/data/ycfeng/tmp", env=environment, text=True,
                                capture_output=True, timeout=60, preexec_fn=limit_memory)
        attempts[interpreter] = {
            "command": command, "cwd": "/data/ycfeng/tmp",
            "returncode": result.returncode, "stdout": result.stdout,
            "stderr": result.stderr,
            "traceback": result.stderr.strip().splitlines()[-2:] if result.stderr else []}
        if result.returncode == 0 or "No module named 'tests.integration'" not in result.stderr:
            raise SystemExit(f"Stage03 import failure was not reproduced with {interpreter}")
    origin = subprocess.run(
        [PYTHON, "-c", "import tests, importlib.util;"
         "spec=importlib.util.find_spec('tests.integration');"
         "print(tests.__file__); print(list(tests.__path__)); print(spec)"],
        cwd="/data/ycfeng/tmp", env=environment, text=True, capture_output=True, timeout=60)
    if origin.returncode:
        raise SystemExit(origin.stderr)
    receipt = {
        "status": "PASS",
        "observed": "ModuleNotFoundError: No module named 'tests.integration'",
        "repository": str(REPO),
        "repository_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "stage03_worker": str(STAGE03 / "collective_worker.py"),
        "stage03_worker_sha256": sha256(STAGE03 / "collective_worker.py"),
        "hostile_package": str(HOSTILE / "tests/__init__.py"),
        "hostile_package_sha256": sha256(HOSTILE / "tests/__init__.py"),
        "pythonpath": environment["PYTHONPATH"],
        "interpreter_versions": interpreter_versions,
        "attempts": attempts,
        "resolved_tests_origin": {
            "command": origin.args, "returncode": origin.returncode,
            "stdout": origin.stdout.splitlines()},
        "gpu_imported": False, "cloud_path_accessed": False,
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"status": receipt["status"], "receipt": str(RECEIPT),
                      "returncodes": {key: row["returncode"]
                                      for key, row in attempts.items()}}, indent=2))


if __name__ == "__main__":
    main()
