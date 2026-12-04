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


REPO_ROOT = Path(__file__).resolve().parents[3]
WORKER_SCRIPT = REPO_ROOT / "tests/integration/v028_h800/run_worker.sh"
PINNED_IMAGE = (
    "hub.i.basemind.com/vllm-openai/vllm-openai@"
    "sha256:2286e8533ca8b6bc777594bae30524f1426ba46ca21797524e06df6a94b06635"
)
CLOUD_VOLUME = "juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp"
CHARGED_GROUP = "codesign"
POSITIVE_TAGS = ["H800"]


def worker_command() -> str:
    body = (
        "set -euo pipefail; "
        f"cd {shlex.quote(str(REPO_ROOT))}; "
        f"exec bash {shlex.quote(str(WORKER_SCRIPT))}"
    )
    return "bash -lc " + shlex.quote(body)


def resource_arguments() -> dict[str, Any]:
    return {
        "cpu": 16,
        "gpu": 2,
        "mem_gb": 128,
        "replica": 1,
        "image": PINNED_IMAGE,
        "positive_tags": POSITIVE_TAGS,
        "extra_requirements": [],
        "mounts": [CLOUD_VOLUME],
        "custom_resources": [],
        "envs": {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "VLLM_ENABLE_CUDA_COMPATIBILITY": "1",
            "DISTRIBUTED_JOB": "false",
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        },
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


def submit() -> int:
    if os.environ.get("STEPMIND_BACKEND") != "rjob":
        raise RuntimeError("Initialize StepMind section 2 first; STEPMIND_BACKEND must be rjob")
    if not os.environ.get("BRAINPP_ACCESS_KEY") or not os.environ.get("BRAINPP_SECRET_KEY"):
        raise RuntimeError("Personal RJob credentials must be initialized before submission")
    if not Path("/data/ycfeng/steptron/steptron/utils/stepmind.py").is_file():
        raise RuntimeError("StepMind Python client is unavailable at /data/ycfeng/steptron")

    resources = resource_arguments()
    command = worker_command()
    os.chdir(REPO_ROOT)
    os.environ["EXP_ID"] = "frontier-v028-h800-t01"

    from steptron.exp.base_exp import ResourceConfig
    from steptron.utils.stepmind import spawn_tasks

    workers = spawn_tasks(
        ResourceConfig(**resources),
        command=command,
        charged_group=CHARGED_GROUP,
        use_image=True,
        code_mount_point=str(REPO_ROOT),
    )
    job_name = workers.rjob.meta.name
    print("RJOB_NAME", job_name, flush=True)
    final_status = workers.poll()
    print("FINAL_STATUS", final_status, flush=True)
    try:
        print_job_metadata(job_name)
    except Exception as exc:
        print("RJOB_METADATA_READ_ERROR", f"{type(exc).__name__}: {redact(str(exc))}", flush=True)
    return 0 if final_status in {"succeeded", "stopped"} else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="print constructor and spawn_tasks arguments without SDK/auth")
    args = parser.parse_args()
    resources = resource_arguments()
    command = worker_command()
    if args.dry_run:
        print(json.dumps({
            "resource_constructor_arguments": resources,
            "spawn_tasks_arguments": {
                "command": command,
                "charged_group": CHARGED_GROUP,
                "use_image": True,
                "code_mount_point": str(REPO_ROOT),
            },
        }, indent=2, ensure_ascii=False))
        return 0
    return submit()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"submission failed: {type(exc).__name__}: {redact(str(exc))}", file=sys.stderr)
        raise SystemExit(1)
