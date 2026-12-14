#!/usr/bin/env python3
"""Plan or submit one-node native vLLM 0.28.0 reference runs."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import importlib
import importlib.machinery
import importlib.util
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
T07_STAGING_SOURCE = Path(
    "/data/ycfeng/tmp/d31_h20064_width64_20261031_01/native01/stage/offline_site"
)
T07_STAGING_SOURCE_LABEL = "v028-h800-native01-offline-site-20261031"
OVERLAY_RELATIVE = Path("tests/integration/v028_h800/t07_dependency_overlay.py")

# The launcher imports these modules through the mounted source package. Keep
# their qualified names separate from the compatibility aliases below: the
# calibration helpers intentionally import each other by short name after
# adding their own directories to sys.path.
WORKER_QUALIFIED_SOURCE_MODULES = (
    "tests.comparison.calibration.native_colocation_launcher",
    "tests.comparison.calibration.build_canonical_trace_workload",
    "tests.comparison.calibration.pd_replay",
    "tests.integration.v028_h800.submit_t07",
    "tests.integration.v028_h800.t07_dependency_overlay",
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
    "tests.integration.v028_h800.t07_dependency_overlay",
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


def _overlay_module(source_root: Path = REPO_ROOT):
    overlay_path = source_root.resolve() / OVERLAY_RELATIVE
    spec = importlib.util.spec_from_file_location(
        "_frontier_t07_dependency_overlay", overlay_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load T07 dependency overlay verifier: {overlay_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _validate_overlay_binding(
    binding: dict[str, Any], *, source_root: Path = REPO_ROOT, runtime_check: bool = False
) -> dict[str, Any]:
    return _overlay_module(source_root).validate_binding(binding, runtime_check=runtime_check)

def _launcher_module():
    """Import the scientific-Python launcher only after bootstrap validation."""
    from tests.comparison.calibration import native_colocation_launcher

    return native_colocation_launcher


def _gpu_device_module():
    """Import GPU metadata only when command construction or main needs it."""
    from tests.fixtures import v028_gpu_devices

    return v028_gpu_devices

class _LazyModuleProxy:
    """Preserve legacy module attributes without importing during bootstrap."""

    def __init__(self, loader):
        self._loader = loader

    def __getattr__(self, name: str):
        return getattr(self._loader(), name)


launcher = _LazyModuleProxy(_launcher_module)

def _extract_config_paths(
    arguments: Sequence[str | Path],
) -> list[tuple[str, Path]]:
    """Extract config/plan paths from both separated and ``--option=`` forms."""
    result: list[tuple[str, Path]] = []
    seen_paths: dict[str, Path] = {}
    index = 0
    while index < len(arguments):
        argument = str(arguments[index])
        option: str | None = None
        raw_path: str | None = None
        if argument in {"--config", "--plan"}:
            option = argument
            if index + 1 >= len(arguments):
                raise RuntimeError(f"T07 {argument} argument is missing its path")
            raw_path = str(arguments[index + 1])
            if not raw_path:
                raise RuntimeError(f"T07 {argument} argument has an empty path")
            index += 2
        else:
            for candidate in ("--config", "--plan"):
                prefix = candidate + "="
                if argument.startswith(prefix):
                    option = candidate
                    raw_path = argument[len(prefix):]
                    if not raw_path:
                        raise RuntimeError(f"T07 {argument} argument has an empty path")
                    index += 1
                    break
            else:
                index += 1
        if option is None or raw_path is None:
            continue
        path = Path(raw_path).resolve(strict=True)
        previous = seen_paths.get(option)
        if option == "--config" and previous is not None and previous != path:
            raise RuntimeError(
                f"T07 command contains inconsistent duplicate {option} paths: "
                f"{previous} and {path}"
            )
        seen_paths[option] = path
        result.append((option, path))
    return result


def _config_overlay_bindings(
    arguments: Sequence[str | Path],
) -> list[tuple[str, Path, dict[str, Any], dict[str, Any]]]:
    """Read every config/plan binding and retain its config for generation checks."""
    result: list[tuple[str, Path, dict[str, Any], dict[str, Any]]] = []
    for option, path in _extract_config_paths(arguments):
        config = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise RuntimeError(f"T07 {option} config is not a JSON object: {path}")
        binding = config.get("dependency_overlay")
        if not isinstance(binding, dict):
            raise RuntimeError(
                f"T07 {option} config is missing the generation overlay binding: {path}"
            )
        result.append((option, path, config, dict(binding)))
    return result


def _prepared_generation_manifests(config: dict[str, Any]) -> list[tuple[dict[str, Any], Path]]:
    index = Path(config["run_root"]).resolve() / "prepared_runs.json"
    try:
        prepared = json.loads(index.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise RuntimeError(f"T07 prepared run index is missing: {index}") from error
    rows = prepared.get("runs")
    if not isinstance(rows, list) or not rows:
        raise RuntimeError(f"T07 prepared run index has no runs: {index}")
    result = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("manifest_path"), str):
            raise RuntimeError(f"T07 prepared run index has an invalid run row: {row!r}")
        result.append((row, Path(row["manifest_path"]).resolve(strict=True)))
    return result


def verify_generation_overlay(
    config: dict[str, Any], *, source_root: Path = REPO_ROOT, runtime_check: bool = False
) -> dict[str, Any]:
    """Verify the same overlay binding in every manifest of this prepared generation."""
    binding = config.get("dependency_overlay")
    if not isinstance(binding, dict):
        raise RuntimeError("T07 config is missing dependency_overlay generation binding")
    result = _validate_overlay_binding(
        binding, source_root=source_root, runtime_check=runtime_check
    )
    manifests = _prepared_generation_manifests(config)
    checked = []
    for row, manifest_path in manifests:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_generation = f"{config['run_generation']}-{row.get('run_tag')}"
        if manifest.get("run_generation") != expected_generation:
            raise RuntimeError(
                "T07 dependency overlay generation does not match the run manifest: "
                f"expected {expected_generation!r}, observed {manifest.get('run_generation')!r}"
            )
        if manifest.get("dependency_overlay") != binding:
            raise RuntimeError(
                "T07 dependency overlay binding differs from the frozen run manifest: "
                f"{manifest_path}"
            )
        checked.append(str(manifest_path))
    return result | {"run_manifests": checked}


def bootstrap_source_namespace(
    source_root: Path, overlay_roots: Path | Sequence[Path] | None = None
) -> None:
    """Bind source imports to the mount and put verified overlays first."""
    source_root = source_root.resolve()
    source_tests = source_root / "tests"
    if not source_tests.is_dir():
        raise RuntimeError(f"Mounted source has no tests directory: {source_tests}")

    if overlay_roots is None:
        overlays: list[Path] = []
    elif isinstance(overlay_roots, Path):
        overlays = [overlay_roots]
    else:
        overlays = list(overlay_roots)
    prefix: list[str] = []
    for overlay_root in overlays:
        resolved = overlay_root.resolve(strict=True)
        if str(resolved) not in prefix:
            prefix.append(str(resolved))

    source_root_text = str(source_root)
    sys.path[:] = [
        *prefix,
        source_root_text,
        *[path for path in sys.path if path not in {source_root_text, *prefix}],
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
    overlay_binding: dict[str, Any] | None = None,
    runtime_check: bool = False,
) -> dict[str, Any]:
    """Run a worker or CPU preflight after static and runtime overlay checks."""
    config_bindings = _config_overlay_bindings(arguments)
    configured = [binding for _, _, _, binding in config_bindings]
    if config_bindings and overlay_binding is not None and len(config_bindings) == 1:
        if configured[0] != overlay_binding:
            raise RuntimeError("T07 command overlay binding differs from its config")

    bindings: list[dict[str, Any]] = []
    for binding in configured:
        if binding not in bindings:
            bindings.append(binding)
    if overlay_binding is not None:
        if config_bindings and overlay_binding not in bindings:
            raise RuntimeError(
                "T07 injected overlay binding does not match any command config"
            )
        if overlay_binding not in bindings:
            bindings.insert(0, overlay_binding)
    if config_bindings and not bindings:
        raise RuntimeError("T07 command config is missing dependency_overlay")

    # Complete all static checks before any overlay path is installed or any
    # scientific-Python source is imported.
    static_results = []
    for binding in bindings:
        static_results.append(
            (binding, _validate_overlay_binding(
                binding, source_root=source_root, runtime_check=False
            ))
        )
    for _, path, config, binding in config_bindings:
        if binding not in bindings:
            raise RuntimeError(f"T07 command binding was not verified: {path}")
        verify_generation_overlay(config, source_root=source_root, runtime_check=False)

    if len(static_results) > 1:
        contracts = []
        for binding, result in static_results:
            contracts.append((
                result["schema"],
                result["python_abi"],
                result["manifest_sha256"],
                result["tree_sha256"],
                result["file_count"],
                tuple(tuple(sorted(row.items())) for row in result["external_runtime"]),
                tuple(sorted((binding.get("source_identity") or {}).items())),
            ))
        if any(contract != contracts[0] for contract in contracts[1:]):
            raise RuntimeError(
                "T07 multi-plan dependency overlays do not share one source and "
                "package/manifest contract"
            )

    if runtime_check:
        if not static_results:
            raise RuntimeError("T07 runtime check requires at least one verified overlay binding")
        # Python keeps imported extension modules in sys.modules.  Running the
        # same runtime import probe against a second generation-local overlay
        # would therefore resolve its packages from the first overlay and
        # falsely report an origin mismatch.  Static validation above covers
        # every generation; the runtime import probe runs once against the
        # primary binding that will be placed first on sys.path below.
        _validate_overlay_binding(static_results[0][0], source_root=source_root, runtime_check=True)

    overlay_roots = [Path(binding["overlay_root"]) for binding in bindings]
    bootstrap_source_namespace(source_root, overlay_roots)
    origins = assert_worker_source_origins(source_root)
    _write_source_bootstrap_evidence(source_root, origins, script)
    sys.argv = [str(script), *(str(argument) for argument in arguments)]
    return runpy.run_path(str(Path(script).resolve()), run_name="__main__")

def _bootstrap_run_code(
    overlay_binding: dict[str, Any] | None = None, *, runtime_check: bool = False
) -> str:
    """Return the shared same-process bootstrap and ``runpy`` program."""
    binding = repr(overlay_binding) if overlay_binding is not None else "None"
    return (
        "import os, runpy, sys; "
        f"os.environ[{WORKER_BOOTSTRAP_ENV!r}] = '1'; "
        f"namespace = runpy.run_path({str(Path(__file__).resolve())!r}, "
        "run_name='_frontier_t07_bootstrap'); "
        "script, *arguments = sys.argv[1:]; "
        f"namespace['run_bootstrapped_script'](script, arguments, "
        f"overlay_binding={binding}, runtime_check={runtime_check!r})"
    )


def bootstrap_run_command(
    script: Path,
    arguments: Sequence[str | Path],
    *,
    python_executable: str = "python3",
    overlay_binding: dict[str, Any] | None = None,
    runtime_check: bool = False,
) -> str:
    """Build a CPU/worker command with the shared source and overlay bootstrap."""
    command_arguments = [str(Path(script).resolve()), *(str(argument) for argument in arguments)]
    return (
        f"{shlex.quote(python_executable)} -B -c "
        + shlex.quote(_bootstrap_run_code(overlay_binding, runtime_check=runtime_check))
        + " "
        + shlex.join(command_arguments)
    )


def _shell_command(
    command: str, *, device: str | None = None, overlay_binding: dict[str, Any] | None = None
) -> str:
    """Run a T07 command with the same mounted-source and overlay setup."""
    setup = ["set -euo pipefail; "]
    if device is not None:
        setup.append(_gpu_device_module().cuda_compat_export(device))
    # The verifier must run before the overlay can enter import resolution.
    setup.extend([
        f"cd {shlex.quote(str(REPO_ROOT))}; ",
        f"export PYTHONPATH={shlex.quote(str(REPO_ROOT))}${{PYTHONPATH:+:$PYTHONPATH}}; ",
        f"exec {command}",
    ])
    return "bash -lc " + shlex.quote("".join(setup))


def _plan_bindings(paths: Sequence[Path]) -> list[dict[str, Any]]:
    if not paths:
        raise RuntimeError("T07 CPU preflight requires at least one plan path")
    candidates = [Path(path).resolve() for path in paths]
    existing = [path for path in candidates if path.is_file()]
    missing = [path for path in candidates if not path.is_file()]
    if existing and missing:
        raise RuntimeError(
            "T07 CPU preflight plans mix missing and present config paths: "
            f"missing={missing!r}, present={existing!r}"
        )
    bindings: list[dict[str, Any]] = []
    for candidate in existing:
        value = json.loads(candidate.read_text(encoding="utf-8")).get("dependency_overlay")
        if not isinstance(value, dict):
            raise RuntimeError(
                f"T07 CPU preflight plan is missing the generation overlay binding: {candidate}"
            )
        bindings.append(dict(value))
    if not bindings:
        raise RuntimeError("T07 CPU preflight requires at least one plan binding")
    return bindings


def _binding_from_paths(paths: Sequence[Path]) -> dict[str, Any] | None:
    """Read one binding and require all paths to identify the same generation."""
    bindings = _plan_bindings(paths)
    if any(value != bindings[0] for value in bindings[1:]):
        raise RuntimeError("T07 CPU preflight plans do not share one dependency overlay binding")
    return bindings[0]

def cpu_preflight_command(
    preflight_script: Path,
    plan_paths: Sequence[Path],
    *,
    device: str,
    dependency_overlay: dict[str, Any] | None = None,
) -> str:
    """Build the CPU image preflight with the worker's shell setup."""
    if not plan_paths:
        raise RuntimeError("T07 CPU preflight requires at least one plan path")
    plan_bindings = _plan_bindings(plan_paths)
    if dependency_overlay is not None and dependency_overlay not in plan_bindings:
        raise RuntimeError(
            "T07 CPU preflight injected binding does not match any plan binding"
        )
    binding = (
        dependency_overlay
        if dependency_overlay is not None
        else plan_bindings[0] if len(plan_bindings) == 1 else None
    )
    arguments: list[str | Path] = ["--source", REPO_ROOT, "--native"]
    for plan_path in plan_paths:
        arguments.extend(("--plan", plan_path))
    return _shell_command(
        bootstrap_run_command(
            preflight_script, arguments, overlay_binding=binding, runtime_check=True
        ),
        device=device, overlay_binding=binding,
    )


def worker_command(
    config_path: Path, device: str, dependency_overlay: dict[str, Any] | None = None,
    *, runner: Path = RUNNER,
) -> str:
    binding = dependency_overlay
    if binding is None and Path(config_path).is_file():
        value = json.loads(Path(config_path).resolve().read_text(encoding="utf-8")).get("dependency_overlay")
        if isinstance(value, dict):
            binding = value
    return _shell_command(
        bootstrap_run_command(
            runner, ["--config", config_path, "--device", device],
            overlay_binding=binding, runtime_check=True,
        ),
        device=device, overlay_binding=binding,
    )



if (
    os.environ.get(WORKER_BOOTSTRAP_ENV) == "1"
    and __name__ == "_frontier_t07_bootstrap"
):
    # Keep this phase stdlib-only.  run_bootstrapped_script performs binding
    # and frozen-generation checks before installing overlay paths.
    pass

def _overlay_binding_from_artifact(run_root: Path) -> dict[str, Any]:
    overlay = _overlay_module()
    destination = (run_root / "dependency_overlay").resolve()
    manifest_path = (run_root / "dependency_overlay.manifest.json").resolve()
    if not destination.is_dir() or not manifest_path.is_file():
        raise RuntimeError(
            "T07 generation overlay artifact is incomplete: "
            f"expected {destination} and {manifest_path}"
        )
    binding = {
        "overlay_root": str(destination),
        "manifest_path": str(manifest_path),
        "manifest_sha256": overlay.manifest_sha256(manifest_path),
    }
    overlay.validate_binding(binding)
    overlay.validate_source_identity(
        manifest_path, T07_STAGING_SOURCE, source_label=T07_STAGING_SOURCE_LABEL
    )
    manifest = overlay.read_manifest(manifest_path)
    binding["source_identity"] = dict(manifest["source_identity"])
    return binding


def _prepare_generation_overlay(
    config: dict[str, Any], *, existing_generation: bool
) -> dict[str, Any]:
    """Build or load the generation-local overlay before freezing run inputs."""
    overlay = _overlay_module()
    root = Path(config["run_root"]).resolve()
    destination = root / "dependency_overlay"
    manifest_path = root / "dependency_overlay.manifest.json"
    if not T07_STAGING_SOURCE.is_absolute() or not T07_STAGING_SOURCE.is_dir():
        raise RuntimeError(f"T07 fixed staging source is unavailable: {T07_STAGING_SOURCE}")
    if existing_generation or destination.exists() or manifest_path.exists():
        binding = _overlay_binding_from_artifact(root)
    else:
        manifest = overlay.build(
            T07_STAGING_SOURCE,
            destination,
            manifest_path,
            source_label=T07_STAGING_SOURCE_LABEL,
        )
        binding = {
            "overlay_root": manifest["overlay_root"],
            "manifest_path": manifest["manifest_path"],
            "manifest_sha256": manifest["manifest_sha256"],
            "source_identity": dict(manifest["source_identity"]),
        }
    configured = config.get("dependency_overlay")
    if configured is not None and configured != binding:
        raise RuntimeError("T07 dependency overlay binding differs from the generation artifact")
    config["dependency_overlay"] = binding
    return binding


def _write_prepared_config(config: dict[str, Any], config_path: Path | None) -> None:
    if config_path is not None:
        _launcher_module().write_json(config_path.resolve(), config, exclusive=False)


def _verify_prepared_generation_overlay(config: dict[str, Any]) -> dict[str, Any]:
    return verify_generation_overlay(config)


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


def submission_plan(config: dict[str, Any], config_path: Path, *, runner: Path = RUNNER) -> dict[str, Any]:
    command = worker_command(config_path, config["device"], config.get("dependency_overlay"), runner=runner)
    resources = resource_arguments(config, command)
    resolved_command = resources.pop("resolved_command")
    return {
        "mode": "dry-run",
        "device": config["device"],
        "experiment_id": config["experiment_id"],
        "model": config["model"],
        "layout": config["layout"],
        "run_kind": config["run_kind"],
        "run_tags": [tag for tag, _ in _launcher_module().run_tags(config)],
        "workload": config["workload"],
        **({"client_keepalive_timeout_s": config["client_keepalive_timeout_s"]}
           if "client_keepalive_timeout_s" in config else {}),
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
    selected = _gpu_device_module().get_gpu_device(config.get("device"))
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
    _gpu_device_module().get_gpu_device(device)
    config = _launcher_module().resolve_job_config(json.loads(path.read_text(encoding="utf-8")), device)
    _launcher_module().validate_job_config(config)
    if config["resources"]["replica"] != 1:
        raise ValueError("T07 requires a one-node layout")
    _platform_fields(config)
    return config


def check_submission_paths(config: dict[str, Any], config_path: Path) -> None:
    if Path(config["harness_worktree"]).resolve() != REPO_ROOT:
        raise ValueError("Submission plans require harness_worktree to match the mounted REPO_ROOT")
    for name in ("model_config", "engine_config"):
        source = Path(config[name]).resolve()
        if not source.is_relative_to(REPO_ROOT):
            raise ValueError(f"Submission plans require {name} inside the mounted REPO_ROOT: {source}")
    plan = config_path.resolve()
    run_root = Path(config["run_root"]).resolve()
    cloud_output = Path(config["cloud_output_path"]).resolve()
    output_root = (REPO_ROOT / "outputs").resolve()
    if not plan.is_relative_to(output_root) or not run_root.is_relative_to(output_root):
        raise ValueError("Submission plans require the plan and shared run root under the ignored repository outputs directory")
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
    _launcher_module().write_terminal_receipts(contexts, receipt)

    from check_groundtruth_run import check_and_write_status

    results = []
    for context in contexts:
        result = check_and_write_status(Path(context["case_dir"]), context["run_tag"], "clean")
        result_path = Path(context["run_dir"]) / "run_check.json"
        _launcher_module().write_json(result_path, result)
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


def prepare_and_check(
    config: dict[str, Any], config_path: Path | None = None
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Check mount eligibility for a supplied plan, then freeze or reuse its inputs."""
    from tests.comparison.calibration.check_groundtruth_run import check_colocation_prelaunch

    prepared, results = [], []
    try:
        if config_path is not None:
            check_submission_paths(config, config_path)
        root = Path(config["run_root"]).resolve()
        index = root / "prepared_runs.json"
        existing_generation = index.exists()
        _prepare_generation_overlay(config, existing_generation=existing_generation)
        if not existing_generation:
            _write_prepared_config(config, config_path)
        prepared = (json.loads(index.read_text())["runs"] if existing_generation
                    else _launcher_module().prepare_job(config))
        if [row["run_tag"] for row in prepared] != [tag for tag, _ in _launcher_module().run_tags(config)]:
            raise ValueError("Prepared run index differs from the submission plan")
        for row in prepared:
            case = root / row["run_tag"]
            run = case / "runs/groundtruth_clean" / row["run_tag"]
            if (Path(row["case_dir"]).resolve() != case or Path(row["run_dir"]).resolve() != run
                    or Path(row["manifest_path"]).resolve() != run / "run_manifest.json"):
                raise ValueError("Prepared run paths differ from the submission plan")
            if any(path.name != "run_manifest.json" for path in run.iterdir()):
                raise ValueError("Prepared run already has launch/output artifacts; use a new run root")
            _launcher_module()._verify_frozen_inputs(case, run / "run_manifest.json", config)
            _verify_prepared_generation_overlay(config)
        if existing_generation:
            _write_prepared_config(config, config_path)
        for row in prepared:
            case = root / row["run_tag"]
            results.append(check_colocation_prelaunch(case, row["run_tag"]))
    except (Exception, SystemExit) as error:
        results.append({"status": "FAIL", "error": f"{type(error).__name__}: {error}"})
    return prepared, {"phase": "pre-launch", "runs": results,
                      "status": "PASS" if results and all(row["status"] == "PASS" for row in results) else "FAIL"}


def submit(config: dict[str, Any], config_path: Path, *, runner: Path = RUNNER) -> int:
    if os.environ.get("STEPMIND_BACKEND") != "rjob":
        raise RuntimeError("Initialize StepMind with STEPMIND_BACKEND=rjob before submission")
    if not os.environ.get("BRAINPP_ACCESS_KEY") or not os.environ.get("BRAINPP_SECRET_KEY"):
        raise RuntimeError("Personal RJob credentials must be initialized before submission")
    prepared, prelaunch = prepare_and_check(config, config_path)
    print("PRELAUNCH_CHECKS", json.dumps(prelaunch, sort_keys=True), flush=True)
    if prelaunch["status"] != "PASS":
        return 1
    print("PREPARED_RUNS", json.dumps([row["run_tag"] for row in prepared]), flush=True)

    command = worker_command(config_path.resolve(), config["device"], config.get("dependency_overlay"), runner=runner)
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
        _launcher_module().write_launcher_receipts(prepared, job_name)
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
    parser.add_argument("--device", required=True, choices=_gpu_device_module().SUPPORTED_GPU_DEVICES)
    parser.add_argument("--dry-run", action="store_true",
                        help="print the exact one-node submission plan without SDK/auth/platform access")
    args = parser.parse_args(argv)
    config_path = args.plan.resolve()
    config = load_config(config_path, args.device)
    if args.dry_run:
        _, prelaunch = prepare_and_check(config, config_path)
        plan = submission_plan(config, config_path) | {"prelaunch": prelaunch}
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0 if prelaunch["status"] == "PASS" else 1
    return submit(config, config_path)


if __name__ == "__main__":
    raise SystemExit(main())
