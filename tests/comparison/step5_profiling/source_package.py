"""Shared immutable source packages for Step-image profiling jobs."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
from pathlib import Path


VLLM_VERSION = "step-5-preview"
IMAGE = ("a.z01.normandyfunc.com/docker-public/vllm/vllm-openai"
         "@sha256:69308454cff61240995e0a17b7baf62b84d1e5ac49afd224e718715adb6a7f20")
CLOUD_MOUNT = "juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp"


def _env_path(name: str, default: str) -> Path:
    raw = os.environ.get(name)
    return Path(raw if raw is not None and raw.strip() else default)


CLOUD_ROOT: Path = _env_path("CLOUD_ROOT", "/mnt/codesign-exp/ycfeng/frontier/step5_profiling")
STEPMIND_ENV: Path = _env_path("STEPMIND_ENV", "/data/ycfeng/tmp/step5_native_pd_r1/stepmind_env.sh")


def validate_run_id(run_id: str) -> None:
    if not run_id or Path(run_id).name != run_id or run_id in (".", "..") or run_id.startswith("-"):
        raise ValueError("run_id must be a single nonempty path component and cannot start with '-'")


def job_output(cloud_root, run_id: str) -> Path:
    validate_run_id(run_id)
    cloud_root = Path(cloud_root)
    if not cloud_root.is_absolute():
        raise ValueError("cloud_root must be an absolute path on the worker")
    return cloud_root / run_id


def validate_cloud_output(cloud_output, *, mount=Path("/mnt/codesign-exp")) -> Path:
    """Check the worker destination lexically; the submit host need not mount it."""
    output = Path(cloud_output)
    if not output.is_absolute():
        raise ValueError("cloud_output must be absolute")
    if not output.is_relative_to(mount) or not Path(os.path.normpath(output)).is_relative_to(mount):
        raise ValueError(f"cloud_output must be under {mount}")
    return output


def submit_wrapper_command(stage) -> str:
    return f"bash {shlex.quote(str(Path(stage).resolve() / 'submit_with_env.sh'))}"


def render_submission_command(stage, run_id: str, *, worker_command: str, gpus: int, cpus: int,
                              mem_gb: int, gpu_tag: str, charged_group: str, timeout_seconds: int,
                              preemptible: bool, image: str) -> str:
    launcher = Path(stage).resolve() / "tests/comparison/step5_profiling/submit_profiling_job.py"
    return shlex.join([
        "/data/ycfeng/tmp/stepmind-env/bin/python", "-u", "-B", str(launcher),
        "--job-tag", run_id, "--gpus", str(gpus), "--cpus", str(cpus), "--mem-gb", str(mem_gb),
        "--gpu-tag", gpu_tag, "--charged-group", charged_group, "--timeout-seconds", str(timeout_seconds),
        "--image", image, *(["--preemptible"] if preemptible else []), worker_command,
    ])


def render_probe_worker_setup(cloud_output, run_id: str, workload_path, *, tmp_root,
                              check_gpu=False, routing_strategy=None) -> list[str]:
    output = Path(cloud_output)
    q = shlex.quote
    lines = ["set -euo pipefail"]
    if routing_strategy is not None:
        lines.extend([
            "unset VLLM_MOE_ROUTING_SIMULATION_STRATEGY",
            f"export VLLM_MOE_ROUTING_SIMULATION_STRATEGY={q(routing_strategy)}",
            "export VLLM_MOE_SKIP_PADDING=1",
        ])
    lines.extend([
        f"export TMPDIR={q(str(Path(tmp_root) / run_id))}", 'mkdir -p "$TMPDIR/model"',
        f"test ! -e {q(str(output))}", f"mkdir -p {q(str(output.parent))}", f"mkdir {q(str(output))}",
        'cp data/config/models/stepfun-ai__Step-5-Preview.json "$TMPDIR/model/config.json"',
        'export PYTHONPATH="$PWD/offline_site${PYTHONPATH:+:$PYTHONPATH}"',
        "export VLLM_USE_BREAKABLE_CUDAGRAPH=1",
    ])
    if check_gpu:
        lines.append("nvidia-smi -L")
    lines.append(f"(cd {q(str(workload_path))} && sha256sum -c SHA256SUMS)")
    return lines


def render_submit_script(submission_command: str) -> str:
    return "#!/usr/bin/env bash\nset -euo pipefail\n" + submission_command + "\n"


def render_submit_with_env_script(stage, credential_env) -> str:
    return "\n".join([
        "#!/usr/bin/env bash", "set -euo pipefail", "set +x",
        f"source {shlex.quote(str(credential_env))}",
        ': "${BRAINPP_ACCESS_KEY:?personal BRAINPP_ACCESS_KEY is not set}"',
        ': "${BRAINPP_SECRET_KEY:?personal BRAINPP_SECRET_KEY is not set}"',
        "export STEPMIND_BACKEND=rjob", "export TMPDIR=/data/ycfeng/tmp",
        'export PYTHONPATH="/data/ycfeng/steptron${PYTHONPATH:+:$PYTHONPATH}"',
        f"exec bash {shlex.quote(str(Path(stage).resolve() / 'submit.sh'))}", "",
    ])


def describe_job(stage, run_id, *, worker_command, gpus=1,
                  cloud_root=None, credential_env=None,
                  gpu_tag="H800", charged_group="codesign", timeout_seconds=3600, preemptible=False, image=IMAGE):
    """Describe the existing personal RJob launcher without invoking it."""
    stage = Path(stage).resolve()
    output = job_output(CLOUD_ROOT if cloud_root is None else cloud_root, run_id)
    credential_env = STEPMIND_ENV if credential_env is None else credential_env
    credential_env = Path(os.path.abspath(os.fspath(credential_env)))
    cpus, mem_gb = 8 * gpus, 32 * gpus
    return {
        "image": image, "gpu_tag": gpu_tag, "charged_group": charged_group,
        "gpus": gpus, "cpus": cpus, "mem_gb": mem_gb,
        "mounts": [f"local_nfs:{stage}:{stage}", CLOUD_MOUNT],
        "source_mount": str(stage), "cloud_output": str(output),
        "timeout_seconds": timeout_seconds, "preemptible": preemptible,
        "credential_env": str(credential_env),
        "submit_wrapper_command": submit_wrapper_command(stage),
        "worker_command": worker_command,
        "submission_command": render_submission_command(
            stage, run_id, worker_command=worker_command, gpus=gpus, cpus=cpus, mem_gb=mem_gb,
            gpu_tag=gpu_tag, charged_group=charged_group, timeout_seconds=timeout_seconds,
            preemptible=preemptible, image=image),
    }


def stage_package(stage, manifest, *, repo_root, dependency_site, additional_paths=(), additional_files=()):
    """Copy sources and offline dependencies once, hashing every payload file."""
    validate_cloud_output(manifest["cloud_output"])
    stage = Path(stage).resolve()
    repo_root = Path(repo_root)
    dependency_site = Path(dependency_site).resolve(strict=True)
    stage.mkdir(parents=True, exist_ok=False)
    shutil.copytree(repo_root / "frontier", stage / "frontier",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"))
    shutil.copytree(repo_root / "data/config", stage / "data/config")
    for relative_path in additional_paths:
        target = stage / relative_path
        target.resolve().relative_to(stage)
        if (repo_root / relative_path).is_dir():
            shutil.copytree(repo_root / relative_path, target)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(repo_root / relative_path, target)
    for source, relative in additional_files:
        target = stage / relative
        target.resolve().relative_to(stage)
        if target.exists():
            raise ValueError(f"external profile artifact duplicates staged source: {relative}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    shutil.copytree(dependency_site, stage / "offline_site",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    scripts = stage / "tests/comparison/step5_profiling"
    scripts.mkdir(parents=True, exist_ok=True)
    for name in ("submit_profiling_job.py", "run_on_worker.sh", *manifest.get("verification_scripts", ())):
        shutil.copy2(repo_root / "tests/comparison/step5_profiling" / name, scripts / name)
    (stage / "submit.sh").write_bytes(render_submit_script(manifest["submission_command"]).encode("utf-8"))
    (stage / "submit_with_env.sh").write_bytes(render_submit_with_env_script(stage, manifest["credential_env"]).encode("utf-8"))
    manifest = dict(manifest)
    manifest["sha256"] = {
        str(path.relative_to(stage)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(stage.rglob("*")) if path.is_file()}
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest

