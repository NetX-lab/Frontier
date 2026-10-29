"""Prepare the reviewed D31 collective-only recovery stage; no platform calls.

Reuses the frozen benchmark definitions from the failed stage, writes fresh
20261029d run IDs and cloud outputs, and installs a task-local worker that runs
only the existing collective benchmark CLI. The native dispatch probe is never
constructed or executed.
"""

from pathlib import Path
import hashlib
import json
import os
import shlex
import sys

repo = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(repo))
from tests.integration.step5_comm.prepare import prepare
from tests.integration.step5_comm.worker import verify_sources
from tests.integration.step5_comm.submit import resource_arguments

scratch = Path("/data/ycfeng/tmp/d31_item5_collective_recovery04")
templates = scratch / "templates"
definitions = Path("/data/ycfeng/tmp/d31_item5_collective_20261029")
frozen01 = repo / "task_memory/step5_comm/d31_item5_collective01"
sequence = repo / "task_memory/step5_comm/d31_item5_collective04"
image = ("hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:"
         "f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee")
labels = ["control5", "before5", "single1", "after5"]
jobs = []
for label in labels:
    # The saved definitions are the old benchmark plans; only run_id/output changes.
    definition = json.loads((definitions / f"definition_{label}.json").read_text())
    run_id = f"d31_h200_dp4_burst_{label}_20261029d"
    path = sequence / label
    job = prepare(definition, path, run_id, repository=repo)
    verify_sources(job)
    jobs.append(path / "job.json")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Task-local collective-only launcher and existing installed-source inspection.
for name, source in (
        ("collective_worker.py", templates / "collective_worker.py"),
        ("run_collective_on_worker.sh", templates / "run_collective_on_worker.sh"),
        ("inspect_image.py", frozen01 / "inspect_image.py"),
        ("expected_image_sources.json", frozen01 / "expected_image_sources.json")):
    (sequence / name).write_bytes(source.read_bytes())

run_sequence = sequence / "run_sequence.sh"
lines = ["#!/usr/bin/env bash", "set -euo pipefail", "set +x",
         f'STAGE_DIR={shlex.quote(str(sequence))}',
         "export VLLM_MOE_ROUTING_SIMULATION_STRATEGY=position_cyclic",
         '# Installed-source receipts are auxiliary evidence and never block a measurement.',
         'if ! python3 "$STAGE_DIR/inspect_image.py"; then',
         '  echo "D31_IMAGE_SOURCE_SEQUENCE_ERROR advisory_only=1" >&2',
         "fi"]
for label in labels:
    lines.append(shlex.join(["bash", str(sequence / "run_collective_on_worker.sh"),
                             str(sequence / label / "job.json")]))
run_sequence.write_text("\n".join(lines) + "\n")

# A per-phase shared-worker submit path would launch the unrelated native probe.
# Keep the generated files inert and point all execution at run_sequence.sh.
for label in labels:
    launcher = sequence / label / "submit_with_env.sh"
    launcher.write_text(
        "#!/usr/bin/env bash\n"
        f"# {label} is driven only by {sequence}/run_sequence.sh.\n"
        "set -euo pipefail\n"
        'echo "Per-phase shared-worker submission is disabled for the collective-only recovery." >&2\n'
        "exit 2\n")

launcher_hashes = {str(path.relative_to(repo)): sha256(path) for path in (
    sequence / "collective_worker.py", sequence / "run_collective_on_worker.sh",
    sequence / "inspect_image.py", sequence / "expected_image_sources.json",
    run_sequence)}
for label, job_path in zip(labels, jobs):
    job = json.loads(job_path.read_text())
    job["source_hashes"].update(launcher_hashes)
    job["submission_script_sha256"] = sha256(sequence / label / "submit_with_env.sh")
    job["launch_scope"] = "collective_only"
    job["native_probe_execution"] = "not_run"
    job_path.write_text(json.dumps(job, indent=2) + "\n")
    verify_sources(json.loads(job_path.read_text()))

resources = resource_arguments(json.loads(jobs[0].read_text()))
receipt = dict(
    repository=str(repo), sequence=str(sequence), jobs=list(map(str, jobs)), image=image,
    resources=resources, command=shlex.join(["timeout", "1800", "bash", str(run_sequence)]),
    charged_group="step_main", expected_wall_minutes=30, expected_gpu_hours=16,
    expected_measurements=[json.loads(p.read_text())["expected"]["measurements"] for p in jobs],
    expected_kernel_rows=[json.loads(p.read_text())["expected"]["kernel_rows"] for p in jobs],
    expected_node_exits=16, launch_scope="collective_only", native_probe_execution="not_run",
    phase_deadline_seconds=900,
    phase_deadline_semantics=("Bounds each node's wait in worker.run_phase for the four "
                              "collective exit records of that phase. The collective subprocess "
                              "itself has no per-phase shell timeout."),
    outer_timeout_seconds=1800,
    outer_timeout_semantics=("timeout(1) around the entire four-phase sequence. set -e stops "
                             "the sequence at the first nonzero phase."))
(sequence / "sequence.json").write_text(json.dumps(receipt, indent=2) + "\n")

(sequence / "submit_sequence.py").write_text('''"""Submit the frozen four-invocation D31 recovery once; no schema extension."""
import argparse,hashlib,json,os
from pathlib import Path
parser=argparse.ArgumentParser();parser.add_argument("--dry-run",action="store_true");args=parser.parse_args()
root=Path(__file__).resolve().parent
for relative,digest in json.loads((root/"sequence_sha256.json").read_text()).items():
    if hashlib.sha256((root/relative).read_bytes()).hexdigest()!=digest:
        raise ValueError("Frozen sequence changed: "+relative)
plan=json.loads((root/"sequence.json").read_text())
if args.dry_run:
    print(json.dumps(plan,indent=2));raise SystemExit(0)
if os.environ.get("STEPMIND_BACKEND")!="rjob": raise ValueError("Use the personal StepMind environment")
if any(not os.environ.get(k) for k in ("BRAINPP_ACCESS_KEY","BRAINPP_SECRET_KEY")):
    raise ValueError("Personal credentials must be initialized")
with (root/"submission_attempt.json").open("x") as stream:
    json.dump({"sequence":str(root)},stream)
os.chdir(plan["repository"]);os.environ["EXP_ID"]="d31-h200-dp4-burst-1029d"
from steptron.exp.base_exp import ResourceConfig
from steptron.utils.stepmind import spawn_tasks
workers=spawn_tasks(ResourceConfig(**plan["resources"]),command=plan["command"],
                    charged_group=plan["charged_group"],use_image=True,code_mount_point=plan["repository"])
print("JOB_ID",workers.rjob.meta.name,"FINAL_STATUS",workers.poll(),flush=True)
''')
(sequence / "submit_with_env.sh").write_text(
    "#!/usr/bin/env bash\nset -euo pipefail\nset +x\n"
    "source /data/ycfeng/tmp/step5_native_pd_r1/stepmind_env.sh\n"
    f'exec "$STEPMIND_PYTHON" -u {shlex.quote(str(sequence / "submit_sequence.py"))} "$@"\n')
for name in ("run_collective_on_worker.sh", "run_sequence.sh", "submit_with_env.sh"):
    (sequence / name).chmod(0o755)
for path in sequence.rglob("*.py"):
    path.chmod(0o755)

files = sorted(path for path in sequence.rglob("*") if path.is_file())
hashes = {str(path.relative_to(sequence)): sha256(path) for path in files}
(sequence / "sequence_sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")
for relative, digest in hashes.items():
    if sha256(sequence / relative) != digest:
        raise ValueError("Frozen sequence changed before publication: " + relative)
(scratch / "prepared.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps({"sequence": str(sequence),
                  "measurements": receipt["expected_measurements"],
                  "kernel_rows": receipt["expected_kernel_rows"],
                  "gpus": resources["gpu"] * resources["replica"],
                  "preemptible": resources["preemptible"], "files": len(hashes)}, indent=2))
