#!/usr/bin/env python3
"""Plan or submit one-node native vLLM 0.28.0 reference runs."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import importlib
import importlib.machinery
import json
import os
from pathlib import Path
import runpy
import shlex
import sys
import types
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
CALIBRATION_DIR = REPO_ROOT / "tests/comparison/calibration"
RUNNER = CALIBRATION_DIR / "native_colocation_launcher.py"
CLOUD_ROOT = Path("/mnt/codesign-exp/ycfeng")
CLOUD_VOLUME = "juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp"
WORKER_BOOTSTRAP_ENV = "FRONTIER_T07_WORKER_BOOTSTRAP"

# The launcher imports these modules through the mounted source package. Keep
# their qualified names separate from the compatibility aliases below: the
# calibration helpers intentionally import each other by short name after
# adding their own directories to sys.path.
WORKER_QUALIFIED_SOURCE_MODULES = (
    "tests.comparison.calibration.native_colocation_launcher",
    "tests.comparison.calibration.build_canonical_trace_workload",
    "tests.comparison.calibration.pd_replay",
    "tests.integration.v028_h800.submit_t07",
    "tests.fixtures.v028_gpu_devices",
)
WORKER_COMPATIBILITY_MODULES = (
    "build_canonical_trace_workload",
    "vllm_replay",
    "pd_replay",
    "pd_proxy",
    "pd_metrics",
    "colocation_replay",
    "vllm_burst_driver",
)
WORKER_SOURCE_MODULES = WORKER_QUALIFIED_SOURCE_MODULES + WORKER_COMPATIBILITY_MODULES

# This is deliberately independent from WORKER_SOURCE_MODULES. It protects
# the source-origin gate from a future edit that removes a module and updates
# only the configured tuple and its tests.
EXPECTED_WORKER_SOURCE_MODULES = frozenset({
    "tests.comparison.calibration.native_colocation_launcher",
    "tests.comparison.calibration.build_canonical_trace_workload",
    "tests.comparison.calibration.pd_replay",
    "tests.integration.v028_h800.submit_t07",
    "tests.fixtures.v028_gpu_devices",
    "build_canonical_trace_workload",
    "vllm_replay",
    "pd_replay",
    "pd_proxy",
    "pd_metrics",
    "colocation_replay",
    "vllm_burst_driver",
})
WORKER_TOP_LEVEL_MODULES = WORKER_COMPATIBILITY_MODULES


def _path_is_under(path: str | Path, root: Path) -> bool:
    try:
        return Path(path).resolve().is_relative_to(root)
    except (OSError, RuntimeError, TypeError):
        return False


def _module_is_under(module: Any, root: Path) -> bool:
    namespace = getattr(module, "__dict__", None)
    if namespace is None:
        return False
    origin = namespace.get("__file__")
    if origin and origin not in {"built-in", "frozen"}:
        return _path_is_under(origin, root)
    locations = namespace.get("__path__")
    if locations is None:
        return False
    raw_locations = getattr(locations, "_path", locations)
    try:
        paths = list(raw_locations)
    except (KeyError, OSError, RuntimeError, TypeError):
        return False
    return bool(paths) and all(_path_is_under(path, root) for path in paths)


def _source_tests_package(source_tests: Path) -> types.ModuleType:
    spec = importlib.machinery.ModuleSpec(
        "tests", loader=None, is_package=True
    )
    spec.submodule_search_locations = [str(source_tests)]
    package = types.ModuleType("tests")
    package.__package__ = "tests"
    package.__path__ = [str(source_tests)]
    package.__spec__ = spec
    package.__loader__ = None
    return package


def bootstrap_source_namespace(source_root: Path) -> None:
    """Bind every ``tests`` import to the mounted source tree.

    The pinned image contains a regular ``tests`` package and may also contain
    regular packages below it.  A source checkout without package markers can
    therefore be masked at any level.  Install a source-only namespace package
    in this process instead of importing the image package, and discard stale
    test submodules whose concrete files are outside the mount.
    """
    source_root = source_root.resolve()
    source_tests = source_root / "tests"
    if not source_tests.is_dir():
        raise RuntimeError(f"Mounted source has no tests directory: {source_tests}")

    source_root_text = str(source_root)
    sys.path[:] = [
        source_root_text,
        *[path for path in sys.path if path != source_root_text],
    ]

    for name, module in tuple(sys.modules.items()):
        if name == __name__:
            continue
        is_source_tree_module = name.startswith("tests.") or name in WORKER_TOP_LEVEL_MODULES
        if is_source_tree_module and not _module_is_under(module, source_root):
            del sys.modules[name]

    tests_package = sys.modules.get("tests")
    if tests_package is None or not _module_is_under(tests_package, source_root):
        tests_package = _source_tests_package(source_tests)
        sys.modules["tests"] = tests_package
    else:
        tests_package.__path__ = [str(source_tests)]
        spec = getattr(tests_package, "__spec__", None)
        if spec is not None:
            spec.submodule_search_locations = [str(source_tests)]


def _source_origin(module_name: str, source_root: Path) -> Path:
    module = importlib.import_module(module_name)
    origin = getattr(module, "__file__", None)
    if not origin or origin in {"built-in", "frozen"}:
        raise RuntimeError(f"{module_name} has no source file")
    origin_path = Path(origin).resolve()
    if not origin_path.is_relative_to(source_root.resolve()):
        raise RuntimeError(
            f"{module_name} resolved outside mounted source: {origin_path}"
        )
    return origin_path


def assert_worker_source_origins(source_root: Path) -> dict[str, str]:
    """Assert that the fixed worker source set comes from the mount."""
    configured = tuple(WORKER_SOURCE_MODULES)
    configured_set = set(configured)
    if configured_set != EXPECTED_WORKER_SOURCE_MODULES or len(configured) != len(configured_set):
        missing = sorted(EXPECTED_WORKER_SOURCE_MODULES - configured_set)
        unexpected = sorted(configured_set - EXPECTED_WORKER_SOURCE_MODULES)
        raise RuntimeError(
            "T07 worker source allowlist drifted; "
            f"missing={missing!r}, unexpected={unexpected!r}, duplicate_entries={len(configured) != len(configured_set)}"
        )
    source_root = source_root.resolve()
    return {
        name: str(_source_origin(name, source_root))
        for name in configured
    }


def _write_source_bootstrap_evidence(
    source_root: Path, origins: dict[str, str], script: Path
) -> None:
    tests_package = sys.modules["tests"]
    evidence = {
        "source_root": str(source_root.resolve()),
        "script": str(Path(script).resolve()),
        "tests_path": [str(path) for path in tests_package.__path__],
        "origins": origins,
    }
    print(
        "FRONTIER_T07_SOURCE_BOOTSTRAP "
        + json.dumps(evidence, sort_keys=True),
        file=sys.stderr,
        flush=True,
    )


def run_bootstrapped_script(
    script: Path,
    arguments: Sequence[str | Path],
    *,
    source_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Run a worker or CPU preflight script after the T07 import checks."""
    bootstrap_source_namespace(source_root)
    origins = assert_worker_source_origins(source_root)
    _write_source_bootstrap_evidence(source_root, origins, script)
    sys.argv = [str(script), *(str(argument) for argument in arguments)]
    return runpy.run_path(str(Path(script).resolve()), run_name="__main__")


def _bootstrap_run_code() -> str:
    """Return the shared same-process bootstrap and ``runpy`` program."""
    return (
        "import os, runpy, sys; "
        f"os.environ[{WORKER_BOOTSTRAP_ENV!r}] = '1'; "
        f"namespace = runpy.run_path({str(Path(__file__).resolve())!r}, "
        "run_name='_frontier_t07_bootstrap'); "
        "script, *arguments = sys.argv[1:]; "
        "namespace['run_bootstrapped_script'](script, arguments)"
    )


def bootstrap_run_command(
    script: Path,
    arguments: Sequence[str | Path],
    *,
    python_executable: str = "python3",
) -> str:
    """Build a CPU/worker command that shares the T07 import bootstrap."""
    command_arguments = [
        str(Path(script).resolve()),
        *(str(argument) for argument in arguments),
    ]
    return (
        f"{shlex.quote(python_executable)} -B -c "
        + shlex.quote(_bootstrap_run_code())
        + " "
        + shlex.join(command_arguments)
    )


def _shell_command(command: str, *, device: str | None = None) -> str:
    """Run a T07 command with the same mounted-source shell setup."""
    setup = ["set -euo pipefail; "]
    if device is not None:
        setup.append(cuda_compat_export(device))
    setup.extend(
        [
            f"cd {shlex.quote(str(REPO_ROOT))}; ",
            f"export PYTHONPATH={shlex.quote(str(REPO_ROOT))}${{PYTHONPATH:+:$PYTHONPATH}}; ",
            f"exec {command}",
        ]
    )
    return "bash -lc " + shlex.quote("".join(setup))


def cpu_preflight_command(
    preflight_script: Path,
    plan_paths: Sequence[Path],
    *,
    device: str,
) -> str:
    """Build the CPU image preflight with the worker's shell setup."""
    arguments: list[str | Path] = ["--source", REPO_ROOT, "--native"]
    for plan_path in plan_paths:
        arguments.extend(("--plan", plan_path))
    return _shell_command(bootstrap_run_command(preflight_script, arguments), device=device)


def worker_command(config_path: Path, device: str) -> str:
    return _shell_command(
        bootstrap_run_command(RUNNER, ["--config", config_path, "--device", device]),
        device=device,
    )


if (
    os.environ.get(WORKER_BOOTSTRAP_ENV) == "1"
    and __name__ == "_frontier_t07_bootstrap"
):
    bootstrap_source_namespace(REPO_ROOT)

sys.path[:0] = [str(REPO_ROOT), str(CALIBRATION_DIR)]
from tests.comparison.calibration import native_colocation_launcher as launcher  # noqa: E402
from tests.fixtures.v028_gpu_devices import (  # noqa: E402
    SUPPORTED_GPU_DEVICES, cuda_compat_export, get_gpu_device,
)


def resource_arguments(config: dict[str, Any], command: str) -> dict[str, Any]:
    resources = config["resources"]
    platform = config["platform"]
    return {
        "cpu": resources["cpu"],
        "gpu": resources["gpu"],
        "mem_gb": resources["mem_gb"],
        "replica": resources["replica"],
        "image": resources["image"],
        "positive_tags": platform["positive_tags"],
        "extra_requirements": platform["extra_requirements"],
        "mounts": platform["mounts"],
        "custom_resources": platform["custom_resources"],
        "envs": platform["envs"],
        "command": "{COMMAND}",
        "preemptible": platform["preemptible"],
        "task_specs": platform["task_specs"],
    } | {"resolved_command": command}


def submission_plan(config: dict[str, Any], config_path: Path) -> dict[str, Any]:
    command = worker_command(config_path, config["device"])
    resources = resource_arguments(config, command)
    resolved_command = resources.pop("resolved_command")
    return {
        "mode": "dry-run",
        "device": config["device"],
        "experiment_id": config["experiment_id"],
        "model": config["model"],
        "layout": config["layout"],
        "run_kind": config["run_kind"],
        "run_tags": [tag for tag, _ in launcher.run_tags(config)],
        "workload": config["workload"],
        "resources": resources,
        "pinned_image": config["resources"]["image"],
        "command": resolved_command,
        "mounts": config["platform"]["mounts"],
        "cloud_output_path": config["cloud_output_path"],
        "spawn_tasks_arguments": {
            "charged_group": config["resources"]["charged_group"],
            "use_image": True,
            "code_mount_point": str(REPO_ROOT),
        },
    }


def _platform_fields(config: dict[str, Any]) -> None:
    selected = get_gpu_device(config.get("device"))
    platform = config.get("platform")
    required = ("positive_tags", "extra_requirements", "mounts", "custom_resources", "envs",
                "preemptible", "task_specs")
    if not isinstance(platform, dict) or any(name not in platform for name in required):
        raise ValueError(f"platform must provide {', '.join(required)}")
    if (platform["mounts"] != [CLOUD_VOLUME] or platform["positive_tags"] != [selected["platform_tag"]]
            or platform["preemptible"] is not False):
        raise ValueError("One-node reference jobs require the selected device tag, codesign cloud mount and non-preemptible resources")
    if not isinstance(platform["envs"], dict) or platform["envs"].get("DISTRIBUTED_JOB") != "false":
        raise ValueError("One-node reference jobs require DISTRIBUTED_JOB=false")


def load_config(path: Path, device: str) -> dict[str, Any]:
    get_gpu_device(device)
    config = launcher.resolve_job_config(json.loads(path.read_text(encoding="utf-8")), device)
    launcher.validate_job_config(config)
    _platform_fields(config)
    return config


def check_submission_paths(config: dict[str, Any], config_path: Path) -> None:
    if Path(config["harness_worktree"]).resolve() != REPO_ROOT:
        raise ValueError("Real submissions require harness_worktree to match the mounted REPO_ROOT")
    for name in ("model_config", "engine_config"):
        source = Path(config[name]).resolve()
        if not source.is_relative_to(REPO_ROOT):
            raise ValueError(f"Real submissions require {name} inside the mounted REPO_ROOT: {source}")
    plan = config_path.resolve()
    run_root = Path(config["run_root"]).resolve()
    cloud_output = Path(config["cloud_output_path"]).resolve()
    output_root = (REPO_ROOT / "outputs").resolve()
    if not plan.is_relative_to(output_root) or not run_root.is_relative_to(output_root):
        raise ValueError("Real submissions require the plan and shared run root under the ignored repository outputs directory")
    if not cloud_output.is_relative_to(CLOUD_ROOT) or cloud_output == CLOUD_ROOT:
        raise ValueError("Cloud output must be below /mnt/codesign-exp/ycfeng")
    if not run_root.is_dir():
        run_root.parent.mkdir(parents=True, exist_ok=True)
        run_root.mkdir()


def _container_receipt(container_status: dict[str, Any]) -> dict[str, Any]:
    image_id = container_status.get("imageID")
    if isinstance(image_id, str):
        image_id = image_id.removeprefix("docker-pullable://")
    return {
        "state": container_status.get("state", {}),
        "lastState": container_status.get("lastState", {}),
        "restartCount": container_status.get("restartCount"),
        "imageID": image_id,
    }


def platform_terminal_receipt(client: Any, job_name: str) -> dict[str, Any]:
    """Read the final RJob and default Replica state into the ticket 20 receipt shape."""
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
    finish_time = status.get("finishTime")
    if not finish_time:
        raise ValueError("The terminal RJob object has no status.finishTime")
    task_specs = (job.get("spec") or {}).get("taskSpecs") or {}
    if "default" not in task_specs:
        raise ValueError("The terminal RJob object has no default task")
    task_spec = task_specs["default"]
    pod_template = ((task_spec.get("template") or {}).get("spec") or {})
    task_resources = [
        {"limits": ((container.get("resources") or {}).get("limits") or {})}
        for container in pod_template.get("containers", [])
    ]
    replica_rows = client.get_rjob_infos(job_name)
    replicas = []
    for row in replica_rows.get("default", []):
        replica = client.api.get_namespaced_custom_object(
            group="rjob.brainpp.cn",
            version="v1alpha1",
            namespace=client.namespace,
            plural="replicas",
            name=row["name"],
            _request_timeout=40,
        )
        replica_status = replica.get("status") or {}
        container_statuses = replica_status.get("containerStatuses") or []
        replicas.append({
            "node": replica_status.get("nodeName"),
            "host_ip": replica_status.get("hostIP"),
            "phase": replica_status.get("phase"),
            "containers": [_container_receipt(container) for container in container_statuses],
        })
    return {
        "job": metadata.get("name", job_name),
        "creator": labels.get("kubebrain.brainpp.cn/creator"),
        "charged_group": labels.get("quotagroup.brainpp.cn/quotagroup"),
        "status": {"phase": status.get("phase"), "finishTime": finish_time},
        "tasks": {"default": {"replicas": task_spec.get("replicas"), "resources": task_resources}},
        "replicas": replicas,
        "source": "personal-rjob-api",
        "observed_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def finalize_run(config: dict[str, Any], job_name: str, receipt: dict[str, Any]) -> list[dict[str, Any]]:
    run_root = Path(config["run_root"])
    prepared = json.loads((run_root / "prepared_runs.json").read_text(encoding="utf-8"))
    contexts = prepared["runs"]
    launcher.write_terminal_receipts(contexts, receipt)

    from check_groundtruth_run import check_and_write_status

    results = []
    for context in contexts:
        result = check_and_write_status(Path(context["case_dir"]), context["run_tag"], "clean")
        result_path = Path(context["run_dir"]) / "run_check.json"
        launcher.write_json(result_path, result)
        results.append({"run_tag": context["run_tag"], "result": result,
                        "run_check_path": str(result_path)})
    return results


@contextmanager
def own_submit_callback(backend: Any, callback):
    """Bind the returned job before spawn_tasks enters its synchronous workers.wait()."""
    original = backend.submit

    def submitted(instance, *args, **kwargs):
        workers = original(instance, *args, **kwargs)
        callback(workers.rjob.meta.name)
        return workers

    backend.submit = submitted
    try:
        yield
    finally:
        backend.submit = original


def prepare_and_check(config: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Prepare once so a checked dry run can be submitted with the same frozen inputs."""
    from tests.comparison.calibration.check_groundtruth_run import check_colocation_prelaunch

    prepared, results = [], []
    try:
        root = Path(config["run_root"]).resolve()
        index = root / "prepared_runs.json"
        prepared = (json.loads(index.read_text())["runs"] if index.exists()
                    else launcher.prepare_job(config))
        if [row["run_tag"] for row in prepared] != [tag for tag, _ in launcher.run_tags(config)]:
            raise ValueError("Prepared run index differs from the submission plan")
        for row in prepared:
            case = root / row["run_tag"]
            run = case / "runs/groundtruth_clean" / row["run_tag"]
            if (Path(row["case_dir"]).resolve() != case or Path(row["run_dir"]).resolve() != run
                    or Path(row["manifest_path"]).resolve() != run / "run_manifest.json"):
                raise ValueError("Prepared run paths differ from the submission plan")
            if any(path.name != "run_manifest.json" for path in run.iterdir()):
                raise ValueError("Prepared run already has launch/output artifacts; use a new run root")
            launcher._verify_frozen_inputs(case, run / "run_manifest.json", config)
            results.append(check_colocation_prelaunch(case, row["run_tag"]))
    except (Exception, SystemExit) as error:
        results.append({"status": "FAIL", "error": f"{type(error).__name__}: {error}"})
    return prepared, {"phase": "pre-launch", "runs": results,
                      "status": "PASS" if results and all(row["status"] == "PASS" for row in results) else "FAIL"}


def submit(config: dict[str, Any], config_path: Path) -> int:
    if os.environ.get("STEPMIND_BACKEND") != "rjob":
        raise RuntimeError("Initialize StepMind with STEPMIND_BACKEND=rjob before submission")
    if not os.environ.get("BRAINPP_ACCESS_KEY") or not os.environ.get("BRAINPP_SECRET_KEY"):
        raise RuntimeError("Personal RJob credentials must be initialized before submission")
    check_submission_paths(config, config_path)
    prepared, prelaunch = prepare_and_check(config)
    print("PRELAUNCH_CHECKS", json.dumps(prelaunch, sort_keys=True), flush=True)
    if prelaunch["status"] != "PASS":
        return 1
    print("PREPARED_RUNS", json.dumps([row["run_tag"] for row in prepared]), flush=True)

    command = worker_command(config_path.resolve(), config["device"])
    resources = resource_arguments(config, command)
    resources.pop("resolved_command")
    os.chdir(REPO_ROOT)
    os.environ["EXP_ID"] = config["experiment_id"]

    from steptron.exp.base_exp import ResourceConfig
    from steptron.utils.stepmind import get_rjob_client, spawn_tasks

    from steptron.utils.stepmind_control import RJobBackend

    job_name = None
    receipt, results = None, None

    def record_job(name):
        nonlocal job_name
        job_name = name
        launcher.write_launcher_receipts(prepared, job_name)
        print("RJOB_NAME", job_name, flush=True)

    try:
        with own_submit_callback(RJobBackend, record_job):
            spawn_tasks(
                ResourceConfig(**resources),
                command=command,
                charged_group=config["resources"]["charged_group"],
                use_image=True,
                code_mount_point=str(REPO_ROOT),
            )
    finally:
        original_error = sys.exc_info()[1]
        if job_name is not None:
            try:
                receipt = platform_terminal_receipt(get_rjob_client(), job_name)
                print("FINAL_STATUS", receipt["status"]["phase"], flush=True)
                results = finalize_run(config, job_name, receipt)
                print("RUN_CHECKS", json.dumps(results, sort_keys=True), flush=True)
            except BaseException as evidence_error:
                if original_error is None:
                    raise
                print(f"TERMINAL_EVIDENCE_ERROR {job_name}: {type(evidence_error).__name__}: "
                      f"{evidence_error}", file=sys.stderr, flush=True)
    return 0 if receipt["status"]["phase"] == "Succeeded" and all(
        item["result"].get("status") == "PASS" for item in results) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True,
                        help="JSON job configuration shared with the RJob worker")
    parser.add_argument("--device", required=True, choices=SUPPORTED_GPU_DEVICES)
    parser.add_argument("--dry-run", action="store_true",
                        help="print the exact one-node submission plan without SDK/auth/platform access")
    args = parser.parse_args(argv)
    config_path = args.plan.resolve()
    config = load_config(config_path, args.device)
    if args.dry_run:
        _, prelaunch = prepare_and_check(config)
        plan = submission_plan(config, config_path) | {"prelaunch": prelaunch}
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0 if prelaunch["status"] == "PASS" else 1
    return submit(config, config_path)


if __name__ == "__main__":
    raise SystemExit(main())
