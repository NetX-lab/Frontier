#!/usr/bin/env python3
"""Prepare or submit a native Llama multi-node smoke from its T08 plan."""
import argparse
import json
import math
from pathlib import Path

from tests.integration.v028_h800 import submit_t07 as shared

RUNNER = shared.CALIBRATION_DIR / "native_colocation_multinode.py"
RDMA = ["mellanox.com/mlnx_rdma:1", "rdma/mlnx_shared:8"]


def load_config(path, device):
    config = shared.launcher.resolve_job_config(json.loads(path.read_text()), device)
    shared.launcher.validate_job_config(config)
    if config["run_kind"] != "smoke":
        raise ValueError("T08 requires a multi-node Llama smoke layout")
    timeout = config.get("coordination_timeout_s")
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("coordination_timeout_s must cover the full smoke in seconds")
    platform = config["platform"]
    if (platform["custom_resources"] != RDMA or platform["envs"].get("DISTRIBUTED_JOB") != "true"
            or platform["mounts"] != [shared.CLOUD_VOLUME] or platform["preemptible"] is not False
            or platform["task_specs"] != {"default": {"is_critical": True}} or platform["extra_requirements"]):
        raise ValueError("Expected one non-preemptible distributed default task with RDMA and the campaign volume")
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--device", default="h200", choices=shared._gpu_device_module().SUPPORTED_GPU_DEVICES)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    path = args.plan.resolve()
    config = load_config(path, args.device)
    if args.dry_run:
        _, result = shared.prepare_and_check(config, path)
        print(json.dumps(shared.submission_plan(config, path, runner=RUNNER) | {"prelaunch": result}, indent=2))
        return int(result["status"] != "PASS")
    return shared.submit(config, path, runner=RUNNER)


if __name__ == "__main__":
    raise SystemExit(main())
