#!/usr/bin/env python3
"""Submit the prepared T01 worker through the personal StepMind RJobBackend.

Initialize the personal StepMind environment first, as described in the
StepMind handbook section 2. The submit path uses the same ResourceConfig and
spawn_tasks pattern as the proven native submitter; --dry-run imports no SDK
and creates no platform object.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import sys
from typing import Any
from uuid import uuid4

REPO_ROOT = Path(__file__).resolve().parents[3]
GPU_DEVICE_MODULE_DIR = REPO_ROOT / "tests" / "fixtures"
if str(GPU_DEVICE_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(GPU_DEVICE_MODULE_DIR))

from v028_gpu_devices import (
    DEVICE_ENV,
    cuda_compat_export,
    SUPPORTED_GPU_DEVICES,
    experiment_id,
    get_gpu_device,
)
from prepared_inputs import PREPARED_ROOT, UPSTREAM_MANIFEST, verify_prepared_models


WORKER_SCRIPT = REPO_ROOT / "tests/integration/v028_h800/run_worker.sh"
PINNED_IMAGE = (
    "hub.i.basemind.com/vllm-openai/vllm-openai@"
    "sha256:2286e8533ca8b6bc777594bae30524f1426ba46ca21797524e06df6a94b06635"
)
CLOUD_VOLUME = "juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp"
WORKER_SUMMARY_ROOT = REPO_ROOT / "cache" / "v028_h800_t01" / "worker-summaries"
STEPMIND_CLIENT = Path("/data/ycfeng/steptron/steptron/utils/stepmind.py")


def worker_command(device: str) -> str:
    body = (
        "set -euo pipefail; "
        f"{cuda_compat_export(device)}"
        f"cd {shlex.quote(str(REPO_ROOT))}; "
        f"exec bash {shlex.quote(str(WORKER_SCRIPT))}"
    )
    return "bash -lc " + shlex.quote(body)


def resource_arguments(
    worker_summary_path: Path | None = None,
    *,
    device: str,
) -> dict[str, Any]:
    selected_device = get_gpu_device(device)
    environment = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "VLLM_ENABLE_CUDA_COMPATIBILITY": "1",
        "DISTRIBUTED_JOB": "false",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        DEVICE_ENV: device,
    }
    if worker_summary_path is not None:
        environment["T01_WORKER_SUMMARY_PATH"] = str(worker_summary_path)
    return {
        "cpu": 16,
        "gpu": 2,
        "mem_gb": 128,
        "replica": 1,
        "image": PINNED_IMAGE,
        "positive_tags": [selected_device["platform_tag"]],
        "extra_requirements": [],
        "mounts": [CLOUD_VOLUME],
        "custom_resources": [],
        "envs": environment,
        "command": "{COMMAND}",
        "preemptible": False,
        "task_specs": {"default": {"is_critical": True}},
    }


def redact(text: str) -> str:
    for name in ("BRAINPP_ACCESS_KEY", "BRAINPP_SECRET_KEY"):
        secret = os.environ.get(name)
        if secret:
            text = text.replace(secret, "[REDACTED]")
    text = re.sub(r"(?i)(https?://)[^/@\s]+:[^/@\s]+@", r"\1[REDACTED]@", text)
    text = re.sub(r"(?i)([?&](?:token|access[_-]?key|secret|password)=)[^&\s]+", r"\1[REDACTED]", text)
    return text


def image_values(job: dict[str, Any]) -> list[str]:
    images = []
    task_specs = (job.get("spec") or {}).get("taskSpecs") or {}
    for task in task_specs.values():
        containers = (((task.get("template") or {}).get("spec") or {}).get("containers") or [])
        images.extend(container.get("image") for container in containers if container.get("image"))
    return sorted(set(images))


def print_job_metadata(job_name: str) -> None:
    from steptron.utils.stepmind import get_rjob_client

    client = get_rjob_client()
    job = client.api.get_namespaced_custom_object(
        group=client.group,
        version=client.version,
        namespace=client.namespace,
        plural=client.plural,
        name=job_name,
        _request_timeout=40,
    )
    metadata = job.get("metadata") or {}
    labels = metadata.get("labels") or {}
    status = job.get("status") or {}
    annotation_key = "kubebrain.brainpp.cn/filestore-volume"
    annotations = metadata.get("annotations") or {}
    task_mounts = {
        name: (task.get("template") or {}).get("metadata", {}).get("annotations", {}).get(annotation_key)
        for name, task in ((job.get("spec") or {}).get("taskSpecs") or {}).items()
    }
    nfs_annotation = annotations.get(annotation_key) or next(
        (value for value in task_mounts.values() if value), None
    )
    print("RJOB_METADATA", json.dumps({
        "name": metadata.get("name"),
        "creator": labels.get("kubebrain.brainpp.cn/creator"),
        "image": image_values(job),
        "nfs_annotation": nfs_annotation,
        "task_nfs_annotations": task_mounts,
        "phase": status.get("phase"),
    }, ensure_ascii=False), flush=True)

    try:
        replica_groups = client.get_rjob_infos(job_name)
        for rows in replica_groups.values():
            for replica in rows:
                response = client.logs_replica(replica["name"], tail_lines=200)
                response_text = response.text if hasattr(response, "text") else str(response)
                try:
                    payload = json.loads(response_text)
                    messages = [row.get("message", "") for row in payload.get("data", [])]
                    log_tail = "\n".join(messages[-200:])
                except json.JSONDecodeError:
                    log_tail = response_text
                print(f"REPLICA_LOG_TAIL {replica['name']}\n{redact(log_tail)}", flush=True)
    except Exception as exc:
        print("REPLICA_LOG_READ_ERROR", f"{type(exc).__name__}: {redact(str(exc))}", flush=True)


def new_worker_summary_path() -> Path:
    return WORKER_SUMMARY_ROOT / f"{uuid4().hex}.json"


def prepared_plan(prepared_root: Path | None = None) -> dict[str, dict[str, Any]]:
    if prepared_root is None:
        prepared_root = PREPARED_ROOT
    return verify_prepared_models(prepared_root, UPSTREAM_MANIFEST, REPO_ROOT)


def read_worker_summary(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise RuntimeError(f"Worker summary is missing from the mounted worktree: {path}")
    try:
        summary = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read worker summary {path}: {type(exc).__name__}: {exc}") from exc
    if not isinstance(summary, dict) or not isinstance(summary.get("status"), str):
        raise RuntimeError(f"Worker summary has no status field: {path}")
    return summary


def submit(device: str, worker_summary_path: Path | None = None) -> int:
    selected_device = get_gpu_device(device)
    prepared = prepared_plan()
    if worker_summary_path is None:
        worker_summary_path = new_worker_summary_path()

    if os.environ.get("STEPMIND_BACKEND") != "rjob":
        raise RuntimeError("Initialize StepMind section 2 first; STEPMIND_BACKEND must be rjob")
    if not os.environ.get("BRAINPP_ACCESS_KEY") or not os.environ.get("BRAINPP_SECRET_KEY"):
        raise RuntimeError("Personal RJob credentials must be initialized before submission")
    if not STEPMIND_CLIENT.is_file():
        raise RuntimeError("StepMind Python client is unavailable at /data/ycfeng/steptron")

    resources = resource_arguments(worker_summary_path, device=device)
    command = worker_command(device)
    os.chdir(REPO_ROOT)
    selected_experiment_id = experiment_id(device, "t01")
    os.environ["EXP_ID"] = selected_experiment_id

    from steptron.exp.base_exp import ResourceConfig
    from steptron.utils.stepmind import spawn_tasks

    workers = spawn_tasks(
        ResourceConfig(**resources),
        command=command,
        charged_group=selected_device["charged_group"],
        use_image=True,
        code_mount_point=str(REPO_ROOT),
    )
    job_name = workers.rjob.meta.name
    print("RJOB_NAME", job_name, flush=True)
    final_status = workers.poll()
    print("FINAL_STATUS", final_status, flush=True)
    worker_status = None
    try:
        worker_summary = read_worker_summary(worker_summary_path)
        worker_status = worker_summary["status"]
        print("WORKER_SUMMARY_STATUS", worker_status, flush=True)
        print("WORKER_SUMMARY_PATH", worker_summary_path, flush=True)
    except Exception as exc:
        print("WORKER_SUMMARY_ERROR", f"{type(exc).__name__}: {redact(str(exc))}", flush=True)
    try:
        print_job_metadata(job_name)
    except Exception as exc:
        print("RJOB_METADATA_READ_ERROR", f"{type(exc).__name__}: {redact(str(exc))}", flush=True)
    return 0 if final_status == "succeeded" and worker_status == "succeeded" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        required=True,
        choices=SUPPORTED_GPU_DEVICES,
        help="GPU device used for this run",
    )
    parser.add_argument("--dry-run", action="store_true", help="print constructor and spawn_tasks arguments without SDK/auth")
    args = parser.parse_args(argv)
    if args.dry_run:
        try:
            prepared = prepared_plan()
        except Exception as exc:
            raise RuntimeError(f"Prepared T01 inputs failed verification: {exc}") from exc
        worker_summary_path = new_worker_summary_path()
        selected_device = get_gpu_device(args.device)
        selected_experiment_id = experiment_id(args.device, "t01")
        resources = resource_arguments(worker_summary_path, device=args.device)
        command = worker_command(args.device)
        print(json.dumps({
            "device": args.device,
            "experiment_id": selected_experiment_id,
            "artifact_root": selected_device["artifact_root"],
            "prepared_inputs": {
                "root": str(PREPARED_ROOT),
                "models": {
                    stem: {
                        "directory": str(model["directory"]),
                        "files": model["verified_files"],
                    }
                    for stem, model in prepared.items()
                },
                "worker_hash_checks": ["before_run", "after_run"],
            },
            "worker_summary_path": str(worker_summary_path),
            "resource_constructor_arguments": resources,
            "spawn_tasks_arguments": {
                "command": command,
                "charged_group": selected_device["charged_group"],
                "use_image": True,
                "code_mount_point": str(REPO_ROOT),
            },
        }, indent=2, ensure_ascii=False))
        return 0
    return submit(args.device)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"submission failed: {type(exc).__name__}: {redact(str(exc))}", file=sys.stderr)
        raise SystemExit(1)
