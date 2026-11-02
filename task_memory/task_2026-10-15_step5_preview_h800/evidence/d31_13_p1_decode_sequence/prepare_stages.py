"""Prepare the two D31.13 P1 decode-sequence GPU stages; no platform calls.

Usage: python prepare_stages.py <clean repository worktree>

Writes one collective-only stage per geometry under
<repository>/task_memory/step5_comm/: DP4 (4 nodes, 32 H200) and DP2 (2 nodes,
16 H200). Each stage runs the existing collective benchmark once with the
decode_sequence mode, through the Item 5 collective04 task-local worker. The
native dispatch probe is never constructed or executed.
"""

from pathlib import Path
import hashlib
import json
import shlex
import sys

repo = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(repo))
from frontier.profiling.collectives.decode_sequence import (
    NATIVE_CALL_NAMES, SENSITIVITY_SCALES, WIDTHS,
)
from tests.integration.step5_comm.prepare import prepare
from tests.integration.step5_comm.submit import resource_arguments
from tests.integration.step5_comm.worker import verify_sources

EVIDENCE = Path(__file__).resolve().parent
TASK = EVIDENCE.parents[1]
ITEM5_DEFINITION = Path("/data/ycfeng/tmp/d31_item5_collective_20261029/definition_control5.json")
ITEM5_STAGE = Path("/data/ycfeng/Frontier/.worktrees/step5-d31-collective-dde68f9/"
                   "task_memory/step5_comm/d31_item5_collective04")
TEMPLATE = (EVIDENCE / "decode_sequence_template_dp4_b16.json").relative_to(EVIDENCE.parents[3])
IMAGE = ("hub.stepfun-inc.com/vllm-openai/vllm-openai@sha256:"
         "f037d9589cf30fe0fa30dfde9c64c9f21060adffc6c63726469f4db67e2451ee")
LABEL = "decode_sequence"
PHASE_TIMEOUT_SECONDS = 2400
OUTER_TIMEOUT_SECONDS = 2700
EXPECTED_WALL_MINUTES = 20
# Sensitivity variants run at each geometry's dominant native lane width.
GEOMETRIES = {4: dict(dominant_width=16, run_id="d31_13_p1_dp4_20261102a", exp_id="d31-13-p1-dp4-1102a"),
              2: dict(dominant_width=32, run_id="d31_13_p1_dp2_20261102a", exp_id="d31-13-p1-dp2-1102a")}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def definition_for(dp: int, dominant_width: int) -> dict:
    item5 = json.loads(ITEM5_DEFINITION.read_text())
    if item5["image"] != IMAGE:
        raise ValueError("Item 5 definition no longer names the Item 5 image")
    definition = {key: item5[key] for key in (
        "engine", "gpus_per_node", "warmup_calls", "repeats", "passes", "calls_per_repeat",
        "rendezvous", "credential_environment")}
    definition["engine"] = {**item5["engine"], "data_parallel_size": dp}
    definition.update(
        description=f"D31.13 P1 DP{dp} decode-sequence collective measurement",
        image=IMAGE, shuffle_seed=20261102,
        resources={**item5["resources"], "replica": dp, "timeout_seconds": PHASE_TIMEOUT_SECONDS},
        grid=dict(cuda_graph_batch_sizes=list(WIDTHS), native_call_names=list(NATIVE_CALL_NAMES)),
        native_probe=dict(layers=[3, 88], tokens_per_dp_rank=[16] * dp),
        decode_sequence=dict(template=str(TEMPLATE), cases=(
            [dict(scenario=f"graph_decode_b{width}") for width in WIDTHS] +
            [dict(scenario=f"graph_decode_b{dominant_width}", spin_scale=spin, expert_gap_scale=expert)
             for spin, expert in SENSITIVITY_SCALES])),
        expected_wall_minutes=EXPECTED_WALL_MINUTES,
        expected_gpu_hours=round(8 * dp * EXPECTED_WALL_MINUTES / 60, 2))
    return definition


def stage_worker() -> str:
    """Item 5 collective04 worker, with image receipts counted per allocated node."""
    text = (ITEM5_STAGE / "collective_worker.py").read_text()
    replacements = [
        ('"""Run one prepared collective-only phase of the D31 DP4 burst recovery.',
         '"""Run one prepared collective-only phase of a Step communication stage.'),
        ('def image_source_evidence() -> dict:\n'
         '    """Report the four installed-source receipts written by inspect_image.py."""',
         'def image_source_evidence(node_count: int) -> dict:\n'
         '    """Report the per-node installed-source receipts written by inspect_image.py."""'),
        ('len(receipts) == 4', 'len(receipts) == node_count'),
        ('"image_source", output / "image_source.json", image_source_evidence)',
         '"image_source", output / "image_source.json",\n'
         '        lambda: image_source_evidence(node["node_count"]))'),
    ]
    for old, new in replacements:
        if text.count(old) != 1:
            raise ValueError(f"Item 5 worker changed near: {old[:60]}")
        text = text.replace(old, new)
    return text


def prepare_stage(dp: int, dominant_width: int, run_id: str, exp_id: str) -> dict:
    sequence = repo / f"task_memory/step5_comm/d31_13_p1_dp{dp}"
    definition = definition_for(dp, dominant_width)
    job_path = sequence / LABEL / "job.json"
    prepare(definition, job_path.parent, run_id, repository=repo)
    (TASK / f"evidence/d31_13_p1_decode_sequence/definition_dp{dp}.json").write_text(
        json.dumps(definition, indent=2) + "\n")

    (sequence / "collective_worker.py").write_text(stage_worker())
    for name in ("run_collective_on_worker.sh", "inspect_image.py", "expected_image_sources.json"):
        (sequence / name).write_bytes((ITEM5_STAGE / name).read_bytes())
    run_sequence = sequence / "run_sequence.sh"
    run_sequence.write_text("\n".join([
        "#!/usr/bin/env bash", "set -euo pipefail", "set +x",
        f"STAGE_DIR={shlex.quote(str(sequence))}",
        # Same routing environment as the Item 5 control stages.
        "export VLLM_MOE_ROUTING_SIMULATION_STRATEGY=position_cyclic",
        "# Installed-source receipts are auxiliary evidence and never block a measurement.",
        'if ! python3 "$STAGE_DIR/inspect_image.py"; then',
        '  echo "D31_IMAGE_SOURCE_SEQUENCE_ERROR advisory_only=1" >&2',
        "fi",
        shlex.join(["bash", str(sequence / "run_collective_on_worker.sh"), str(job_path)])]) + "\n")
    # The generated per-job launcher would start the shared worker and its native
    # probe; this stage runs only through run_sequence.sh.
    (job_path.parent / "submit_with_env.sh").write_text(
        "#!/usr/bin/env bash\n"
        f"# {LABEL} is driven only by {sequence}/run_sequence.sh.\n"
        "set -euo pipefail\n"
        'echo "Per-job shared-worker submission is disabled for the collective-only stage." >&2\n'
        "exit 2\n")

    job = json.loads(job_path.read_text())
    job["source_hashes"].update({str(path.relative_to(repo)): sha256(path) for path in (
        sequence / "collective_worker.py", sequence / "run_collective_on_worker.sh",
        sequence / "inspect_image.py", sequence / "expected_image_sources.json", run_sequence)})
    job.update(submission_script_sha256=sha256(job_path.parent / "submit_with_env.sh"),
               launch_scope="collective_only", native_probe_execution="not_run")
    job_path.write_text(json.dumps(job, indent=2) + "\n")
    verify_sources(json.loads(job_path.read_text()))

    resources = resource_arguments(job)
    receipt = dict(
        repository=str(repo), sequence=str(sequence), jobs=[str(job_path)], image=IMAGE,
        resources=resources,
        command=shlex.join(["timeout", str(OUTER_TIMEOUT_SECONDS), "bash", str(run_sequence)]),
        charged_group=job["resources"]["charged_group"],
        expected_wall_minutes=EXPECTED_WALL_MINUTES, expected_gpu_hours=job["expected"]["gpu_hours"],
        expected=job["expected"], expected_node_exits=dp, output_dir=job["output_dir"],
        launch_scope="collective_only", native_probe_execution="not_run",
        phase_deadline_seconds=PHASE_TIMEOUT_SECONDS,
        phase_deadline_semantics=("Bounds each node's wait in worker.run_phase for the collective "
                                  "exit records of all nodes."),
        outer_timeout_seconds=OUTER_TIMEOUT_SECONDS,
        outer_timeout_semantics="timeout(1) around run_sequence.sh on every node.")
    (sequence / "sequence.json").write_text(json.dumps(receipt, indent=2) + "\n")

    (sequence / "submit_sequence.py").write_text(f'''"""Submit the frozen D31.13 P1 DP{dp} stage once; no schema extension."""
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
    json.dump({{"sequence":str(root)}},stream)
os.chdir(plan["repository"]);os.environ["EXP_ID"]="{exp_id}"
from steptron.exp.base_exp import ResourceConfig
from steptron.utils.stepmind import spawn_tasks
workers=spawn_tasks(ResourceConfig(**plan["resources"]),command=plan["command"],
                    charged_group=plan["charged_group"],use_image=True,code_mount_point=plan["repository"])
print("JOB_ID",workers.rjob.meta.name,"FINAL_STATUS",workers.poll(),flush=True)
''')
    (sequence / "submit_with_env.sh").write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\nset +x\n"
        f"source {shlex.quote(definition['credential_environment'])}\n"
        f'exec "$STEPMIND_PYTHON" -u {shlex.quote(str(sequence / "submit_sequence.py"))} "$@"\n')
    for name in ("run_collective_on_worker.sh", "run_sequence.sh", "submit_with_env.sh"):
        (sequence / name).chmod(0o755)
    for path in sequence.rglob("*.py"):
        path.chmod(0o755)

    hashes = {str(path.relative_to(sequence)): sha256(path)
              for path in sorted(sequence.rglob("*")) if path.is_file()}
    (sequence / "sequence_sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")
    return dict(sequence=str(sequence), run_id=run_id, exp_id=exp_id,
                gpus=resources["gpu"] * resources["replica"], preemptible=resources["preemptible"],
                expected=job["expected"], files=len(hashes))


if __name__ == "__main__":
    stages = {f"dp{dp}": prepare_stage(dp, **values) for dp, values in GEOMETRIES.items()}
    (EVIDENCE / "prepared_stages.json").write_text(json.dumps(stages, indent=2) + "\n")
    print(json.dumps(stages, indent=2))
