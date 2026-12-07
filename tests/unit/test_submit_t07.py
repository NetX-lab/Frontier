"""CPU tests for the T07 worker import bootstrap."""

from __future__ import annotations

import json
import os
from pathlib import Path

import shlex
import subprocess
import sys

import pytest

from tests.integration.v028_h800 import submit_t07
from tests.comparison.calibration import check_groundtruth_run
from tests.unit.test_native_colocation_launcher import make_config, make_pinned_harness

ROOT = Path(__file__).resolve().parents[2]
EXPECTED_SOURCE_MODULES = frozenset({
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


def test_worker_and_cpu_commands_use_same_runpy_bootstrap(tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"dependency_overlay": {"fixture": True}}), encoding="utf-8")
    binding = {"fixture": True}
    worker = submit_t07.worker_command(
        tmp_path / "plan with spaces.json", "h200", binding
    )
    cpu = submit_t07.cpu_preflight_command(
        tmp_path / "cpu preflight.py", [plan], device="h200",
        dependency_overlay=binding,
    )
    worker_shell = shlex.split(worker)[2]
    cpu_shell = shlex.split(cpu)[2]
    worker_argv = shlex.split(worker_shell)
    cpu_argv = shlex.split(cpu_shell)
    for shell in (worker_shell, cpu_shell):
        syntax = subprocess.run(
            ["bash", "-n"], input=shell, text=True, capture_output=True, check=False
        )
        assert syntax.returncode == 0, syntax.stderr
    worker_exec = worker_argv.index("exec")
    cpu_exec = cpu_argv.index("exec")
    assert worker_shell[:worker_shell.index("exec ")] == cpu_shell[:cpu_shell.index("exec ")]
    assert worker_argv[worker_exec + 1:worker_exec + 4] == [
        "python3", "-B", "-c"
    ]
    assert cpu_argv[cpu_exec + 1:cpu_exec + 4] == [
        "python3", "-B", "-c"
    ]
    assert worker_argv[worker_exec + 4] == cpu_argv[cpu_exec + 4]

    for command in (worker, cpu):
        assert "runpy.run_path" in command
        assert "run_bootstrapped_script" in command
        assert "FRONTIER_T07_WORKER_BOOTSTRAP" in command
        assert "set -euo pipefail" in command
        assert f"cd {ROOT}" in command
        assert "${PYTHONPATH:+:$PYTHONPATH}" in command
        assert "python3 -B -c" in command
    assert "--config" in worker and "--device" in worker
    assert "--source" in cpu and "--native" in cpu and "--plan" in cpu
    assert worker_argv[worker_exec + 5:] == [
        str(submit_t07.RUNNER),
        "--config", str(tmp_path / "plan with spaces.json"), "--device", "h200"
    ]
    assert cpu_argv[cpu_exec + 5:] == [
        str(tmp_path / "cpu preflight.py"), "--source", str(ROOT), "--native",
        "--plan", str(tmp_path / "plan.json")
    ]
    assert not (ROOT / "tests" / "__init__.py").exists()


def test_worker_bootstrap_overrides_image_tests_package_without_source_marker(tmp_path):
    image = tmp_path / "image"
    image_tests = image / "tests"
    image_tests.mkdir(parents=True)
    (image_tests / "__init__.py").write_text(
        "IMAGE_TESTS_PACKAGE = True\n", encoding="utf-8"
    )
    (image_tests / "fixtures").mkdir()
    (image_tests / "fixtures" / "__init__.py").write_text(
        "IMAGE_FIXTURES_PACKAGE = True\n", encoding="utf-8"
    )
    (image_tests / "integration").mkdir()
    (image_tests / "integration" / "__init__.py").write_text(
        "IMAGE_INTEGRATION_PACKAGE = True\n", encoding="utf-8"
    )
    nested = image / "tests" / "comparison" / "calibration"
    nested.mkdir(parents=True)
    (image_tests / "comparison" / "__init__.py").write_text(
        "IMAGE_COMPARISON_PACKAGE = True\n", encoding="utf-8"
    )
    (nested / "__init__.py").write_text(
        "IMAGE_CALIBRATION_PACKAGE = True\n", encoding="utf-8"
    )
    (nested / "pd_replay.py").write_text(
        "IMAGE_NESTED_PD_REPLAY = True\n", encoding="utf-8"
    )
    output = tmp_path / "origins.json"
    target = tmp_path / "target.py"
    target.write_text(
        "import json, os, sys, importlib\n"
        "from pathlib import Path\n"
        f"path = {str(output)!r}\n"
        f"modules = {submit_t07.WORKER_SOURCE_MODULES!r}\n"
        "origins = {name: importlib.import_module(name).__file__ for name in modules}\n"
        "json.dump({\n"
        "    'pid': os.getpid(),\n"
        "    'argv': sys.argv,\n"
        "    'tests_path': list(sys.modules['tests'].__path__),\n"
        "    'origins': origins,\n"
        "}, open(path, 'w', encoding='utf-8'), indent=2)\n",
        encoding="utf-8",
    )
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join((str(image), str(ROOT)))
    unbootstrapped = subprocess.run(
        [sys.executable, "-B", "-c", "import tests.fixtures.v028_gpu_devices"],
        cwd=tmp_path,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert unbootstrapped.returncode != 0

    command = submit_t07.bootstrap_run_command(
        target, ["--fixture-argument"], python_executable=sys.executable
    )
    environment["PATH"] = os.pathsep.join(
        (str(Path(sys.executable).parent), environment.get("PATH", ""))
    )
    result = subprocess.run(
        shlex.split(command),
        cwd=tmp_path,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    evidence_lines = [
        line.removeprefix("FRONTIER_T07_SOURCE_BOOTSTRAP ")
        for line in result.stderr.splitlines()
        if line.startswith("FRONTIER_T07_SOURCE_BOOTSTRAP ")
    ]
    assert len(evidence_lines) == 1
    evidence = json.loads(evidence_lines[0])
    assert evidence["source_root"] == str(ROOT)
    assert evidence["script"] == str(target.resolve())
    assert evidence["tests_path"] == [str(ROOT / "tests")]
    expected_modules = set(EXPECTED_SOURCE_MODULES)
    assert expected_modules
    assert set(submit_t07.WORKER_SOURCE_MODULES) == expected_modules
    assert set(evidence["origins"]) == expected_modules
    assert all(Path(origin).resolve().is_relative_to(ROOT.resolve())
               for origin in evidence["origins"].values())
    record = json.loads(output.read_text(encoding="utf-8"))
    assert record["argv"] == [str(target), "--fixture-argument"]
    assert record["tests_path"] == [str(ROOT / "tests")]
    assert set(record["origins"]) == expected_modules
    assert record["origins"] == evidence["origins"]
    for origin in record["origins"].values():
        assert Path(origin).resolve().is_relative_to(ROOT.resolve())
    assert not (ROOT / "tests" / "__init__.py").exists()


def test_source_allowlist_is_fixed_and_split_by_import_contract():
    assert submit_t07.WORKER_QUALIFIED_SOURCE_MODULES == (
        "tests.comparison.calibration.native_colocation_launcher",
        "tests.comparison.calibration.build_canonical_trace_workload",
        "tests.comparison.calibration.pd_replay",
        "tests.integration.v028_h800.submit_t07",
        "tests.integration.v028_h800.t07_dependency_overlay",
        "tests.fixtures.v028_gpu_devices",
    )
    assert submit_t07.WORKER_COMPATIBILITY_MODULES == (
        "build_canonical_trace_workload",
        "vllm_replay",
        "pd_replay",
        "pd_proxy",
        "pd_metrics",
        "colocation_replay",
        "vllm_burst_driver",
    )
    assert set(submit_t07.WORKER_SOURCE_MODULES) == EXPECTED_SOURCE_MODULES
    assert set(submit_t07.WORKER_SOURCE_MODULES) == set(
        submit_t07.EXPECTED_WORKER_SOURCE_MODULES
    )


@pytest.mark.parametrize(
    "mutation",
    [None, *sorted(EXPECTED_SOURCE_MODULES)],
    ids=["empty", *sorted(EXPECTED_SOURCE_MODULES)],
)
def test_source_allowlist_mutation_fails_closed(monkeypatch, mutation):
    configured = () if mutation is None else tuple(
        name for name in submit_t07.WORKER_SOURCE_MODULES if name != mutation
    )
    monkeypatch.setattr(submit_t07, "WORKER_SOURCE_MODULES", configured)
    with pytest.raises(RuntimeError, match="allowlist drifted"):
        submit_t07.assert_worker_source_origins(ROOT)


def test_worker_bootstrap_discards_preloaded_outside_top_level_calibration_module(tmp_path):
    image = tmp_path / "image"
    image.mkdir()
    image_tests = image / "tests"
    image_tests.mkdir()
    (image_tests / "__init__.py").write_text(
        "IMAGE_TESTS_PACKAGE = True\n", encoding="utf-8"
    )
    nested = image_tests / "comparison" / "calibration"
    nested.mkdir(parents=True)
    (image_tests / "comparison" / "__init__.py").write_text(
        "IMAGE_COMPARISON_PACKAGE = True\n", encoding="utf-8"
    )
    (nested / "__init__.py").write_text(
        "IMAGE_CALIBRATION_PACKAGE = True\n", encoding="utf-8"
    )
    (nested / "pd_replay.py").write_text(
        "IMAGE_NESTED_PD_REPLAY = True\n", encoding="utf-8"
    )
    preloaded = image / "vllm_replay.py"
    preloaded.write_text("IMAGE_PRELOADED = True\n", encoding="utf-8")
    output = tmp_path / "origins.json"
    target = tmp_path / "target.py"
    target.write_text(
        "import importlib, json\n"
        "names = (\n"
        "    'build_canonical_trace_workload', 'vllm_replay', 'pd_replay',\n"
        "    'pd_proxy', 'pd_metrics', 'colocation_replay', 'vllm_burst_driver',\n"
        "    'tests.comparison.calibration.pd_replay',\n"
        ")\n"
        "modules = {name: importlib.import_module(name) for name in names}\n"
        "record = {'origins': {name: module.__file__ for name, module in modules.items()}, "
        "'preloaded_reused': getattr(modules['vllm_replay'], 'IMAGE_PRELOADED', False), "
        "'nested_preloaded_reused': getattr(modules['tests.comparison.calibration.pd_replay'], 'IMAGE_NESTED_PD_REPLAY', False)}\n"
        f"json.dump(record, open({str(output)!r}, 'w', encoding='utf-8'), indent=2)\n",
        encoding="utf-8",
    )
    driver = tmp_path / "driver.py"
    driver.write_text(
        "import importlib, os, runpy, sys\n"
        f"sys.path.insert(0, {str(image)!r})\n"
        "preloaded = importlib.import_module('vllm_replay')\n"
        "assert preloaded.IMAGE_PRELOADED is True\n"
        "nested_preloaded = importlib.import_module('tests.comparison.calibration.pd_replay')\n"
        "assert nested_preloaded.IMAGE_NESTED_PD_REPLAY is True\n"
        "os.environ['FRONTIER_T07_WORKER_BOOTSTRAP'] = '1'\n"
        f"namespace = runpy.run_path({str(submit_t07.__file__)!r}, "
        "run_name='_frontier_t07_bootstrap')\n"
        f"namespace['run_bootstrapped_script']({str(target)!r}, [])\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, "-B", str(driver)],
        cwd=tmp_path,
        env=dict(os.environ),
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    record = json.loads(output.read_text(encoding="utf-8"))
    assert record["preloaded_reused"] is False
    assert record["nested_preloaded_reused"] is False
    for origin in record["origins"].values():
        assert Path(origin).resolve().is_relative_to(ROOT.resolve())


def test_bootstrap_fails_closed_before_target_when_source_origin_is_outside(tmp_path):
    marker = tmp_path / "target-ran"
    target = tmp_path / "target.py"
    target.write_text(
        f"from pathlib import Path; Path({str(marker)!r}).write_text('ran')\n",
        encoding="utf-8",
    )
    source_root = tmp_path / "mounted-source"
    (source_root / "tests").mkdir(parents=True)
    driver = tmp_path / "driver.py"
    driver.write_text(
        "import runpy, sys, types\n"
        f"namespace = runpy.run_path({str(submit_t07.__file__)!r}, "
        "run_name='_t07_fail_closed')\n"
        "namespace['run_bootstrapped_script'].__globals__['WORKER_SOURCE_MODULES'] = ('outside.module',)\n"
        "namespace['run_bootstrapped_script'].__globals__['EXPECTED_WORKER_SOURCE_MODULES'] = frozenset(('outside.module',))\n"
        "outside_package = types.ModuleType('outside')\n"
        "outside_package.__path__ = []\n"
        "sys.modules['outside'] = outside_package\n"
        "outside = types.ModuleType('outside.module')\n"
        "outside.__file__ = '/image/tests/outside.py'\n"
        "sys.modules['outside.module'] = outside\n"
        f"namespace['run_bootstrapped_script']({str(target)!r}, [], "
        f"source_root=__import__('pathlib').Path({str(source_root)!r}))\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, "-B", str(driver)],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "resolved outside mounted source" in result.stderr
    assert "FRONTIER_T07_SOURCE_BOOTSTRAP " not in result.stderr
    assert not marker.exists()


def _write_dist_info(site: Path, directory: str, version: str, tags: tuple[str, ...]) -> None:
    dist_info = site / directory
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {directory.split('-')[0]}\nVersion: {version}\n",
        encoding="utf-8",
    )
    (dist_info / "WHEEL").write_text(
        "Wheel-Version: 1.0\n" + "".join(f"Tag: {tag}\n" for tag in tags),
        encoding="utf-8",
    )


def _make_staged_site(root: Path) -> Path:
    site = root / "offline_site"
    site.mkdir(parents=True)
    directory_payloads = {
        "scipy": "scipy/__init__.py",
        "scipy.libs": "scipy.libs/libscipy.so",
        "pandas": "pandas/__init__.py",
        "dateutil": "dateutil/__init__.py",
        "pytz": "pytz/__init__.py",
        "tzdata": "tzdata/__init__.py",
        "joblib": "joblib/__init__.py",
        "sklearn": "sklearn/__init__.py",
        "scikit_learn.libs": "scikit_learn.libs/libsklearn.so",
    }
    for directory, relative in directory_payloads.items():
        path = site / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {directory}\n", encoding="utf-8")
    (site / "scipy" / "stats").mkdir(parents=True, exist_ok=True)
    (site / "scipy" / "stats" / "__init__.py").write_text(
        "class _Gamma:\n"
        "    @staticmethod\n"
        "    def mean(a):\n"
        "        return float(a)\n"
        "gamma = _Gamma()\n",
        encoding="utf-8",
    )
    (site / "pandas" / "__init__.py").write_text(
        "class DataFrame:\n"
        "    def __init__(self, data):\n"
        "        self.shape = (len(next(iter(data.values()))), len(data))\n",
        encoding="utf-8",
    )
    (site / "sklearn" / "__init__.py").write_text("# sklearn\n", encoding="utf-8")
    (site / "sklearn" / "utils").mkdir(parents=True, exist_ok=True)
    (site / "sklearn" / "utils" / "__init__.py").write_text(
        "def check_array(value):\n"
        "    return value\n",
        encoding="utf-8",
    )
    (site / "six.py").write_text("VERSION = '1.17.0'\n", encoding="utf-8")
    (site / "threadpoolctl.py").write_text("VERSION = '3.7.0'\n", encoding="utf-8")
    tags = ("cp312-cp312-manylinux_2_17_x86_64", "cp312-cp312-manylinux2014_x86_64")
    _write_dist_info(site, "scipy-1.15.3.dist-info", "1.15.3", tags)
    _write_dist_info(site, "pandas-3.0.5.dist-info", "3.0.5", tags)
    pure_tag = ("py3-none-any",)
    _write_dist_info(site, "python_dateutil-2.9.0.post0.dist-info", "2.9.0.post0", pure_tag)
    _write_dist_info(site, "six-1.17.0.dist-info", "1.17.0", pure_tag)
    _write_dist_info(site, "pytz-2025.2.dist-info", "2025.2", pure_tag)
    _write_dist_info(site, "tzdata-2025.2.dist-info", "2025.2", pure_tag)
    _write_dist_info(site, "joblib-1.6.0.dist-info", "1.6.0", pure_tag)
    _write_dist_info(site, "threadpoolctl-3.7.0.dist-info", "3.7.0", pure_tag)
    _write_dist_info(site, "scikit_learn-1.7.2.dist-info", "1.7.2", tags)
    return site


def test_dependency_overlay_builds_actual_closure_and_binds_hashes(tmp_path):
    site = _make_staged_site(tmp_path)
    destination = tmp_path / "overlay"
    manifest_path = tmp_path / "overlay.json"
    manifest = submit_t07._overlay_module().build(site, destination, manifest_path)

    assert manifest["overlay_root"] == str(destination.resolve())
    assert manifest["manifest_path"] == str(manifest_path.resolve())
    assert manifest["manifest_sha256"] == submit_t07._overlay_module().manifest_sha256(manifest_path)
    assert manifest["tree_sha256"] == submit_t07._overlay_module().tree_sha256(destination)
    assert {"scipy", "scipy.libs", "pandas", "sklearn", "scikit_learn.libs"}.issubset(
        set(manifest["payload_roots"])
    )
    assert {row["import_name"] for row in manifest["external_runtime"]} == {"numpy"}
    assert "six.py" in manifest["files"]
    assert "threadpoolctl.py" in manifest["files"]
    submit_t07._overlay_module().validate_binding({
        "overlay_root": manifest["overlay_root"],
        "manifest_path": manifest["manifest_path"],
        "manifest_sha256": manifest["manifest_sha256"],
    })


def test_dependency_overlay_parses_cp312_manylinux_tags_without_collapsing_platform():
    overlay = submit_t07._overlay_module()
    assert overlay.parse_wheel_tag("cp312-cp312-manylinux_2_17_x86_64") == (
        "cp312", "cp312", "manylinux_2_17_x86_64"
    )
    assert overlay.parse_wheel_tag("cp312-cp312-manylinux2014_x86_64") == (
        "cp312", "cp312", "manylinux2014_x86_64"
    )
    with pytest.raises(ValueError):
        overlay.parse_wheel_tag("cp312-cp312")


def test_dependency_overlay_fails_closed_on_tampered_file(tmp_path):
    overlay = submit_t07._overlay_module()
    site = _make_staged_site(tmp_path)
    destination = tmp_path / "overlay"
    manifest_path = tmp_path / "overlay.json"
    manifest = overlay.build(site, destination, manifest_path)
    (destination / "six.py").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        overlay.validate_binding({
            "overlay_root": manifest["overlay_root"],
            "manifest_path": manifest["manifest_path"],
            "manifest_sha256": manifest["manifest_sha256"],
        })


def test_worker_startup_rejects_generation_manifest_mismatch_before_target(tmp_path):
    overlay = submit_t07._overlay_module()
    site = _make_staged_site(tmp_path)
    destination = tmp_path / "overlay"
    manifest_path = tmp_path / "overlay.json"
    built = overlay.build(site, destination, manifest_path)
    binding = {
        "overlay_root": built["overlay_root"],
        "manifest_path": built["manifest_path"],
        "manifest_sha256": built["manifest_sha256"],
    }
    run_root = tmp_path / "runs"
    run_root.mkdir()
    run_manifest = run_root / "run_manifest.json"
    run_manifest.write_text(json.dumps({
        "run_generation": "generation-case-sizing-01",
        "dependency_overlay": {**binding, "manifest_sha256": "0" * 64},
    }), encoding="utf-8")
    (run_root / "prepared_runs.json").write_text(json.dumps({"runs": [{
        "run_tag": "case-sizing-01",
        "manifest_path": str(run_manifest),
    }]}), encoding="utf-8")
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({
        "run_root": str(run_root),
        "run_tag": "case-sizing-01",
        "run_generation": "generation",
        "dependency_overlay": binding,
    }), encoding="utf-8")
    marker = tmp_path / "target-ran"
    target = tmp_path / "target.py"
    target.write_text(f"Path({str(marker)!r}).write_text('ran')\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="binding differs"):
        submit_t07.run_bootstrapped_script(
            target, ["--config", config_path], source_root=ROOT
        )
    assert not marker.exists()



def test_production_prepare_builds_and_freezes_generation_overlay(tmp_path, monkeypatch):
    staged = _make_staged_site(tmp_path / "staging")
    monkeypatch.setattr(submit_t07, "T07_STAGING_SOURCE", staged)
    monkeypatch.setattr(submit_t07, "T07_STAGING_SOURCE_LABEL", "fixture-staging-v1")
    harness = make_pinned_harness(tmp_path, monkeypatch)
    config, config_path = make_config(tmp_path / "production", harness)
    assert "dependency_overlay" not in config

    monkeypatch.setattr(
        check_groundtruth_run,
        "check_colocation_prelaunch",
        lambda case_dir, run_tag: {"status": "PASS", "run_tag": run_tag},
    )
    prepared, result = submit_t07.prepare_and_check(config, config_path)

    assert result["status"] == "PASS", result
    binding = config["dependency_overlay"]
    assert binding["overlay_root"] == str((Path(config["run_root"]) / "dependency_overlay").resolve())
    assert binding["manifest_path"] == str(
        (Path(config["run_root"]) / "dependency_overlay.manifest.json").resolve()
    )
    assert binding["source_identity"] == {
        "label": "fixture-staging-v1",
        "tree_sha256": submit_t07._overlay_module().tree_sha256(staged),
    }
    assert json.loads(config_path.read_text(encoding="utf-8"))["dependency_overlay"] == binding
    for row in prepared:
        case_dir = Path(row["case_dir"])
        run_manifest = json.loads(Path(row["manifest_path"]).read_text(encoding="utf-8"))
        submission = json.loads((case_dir / "inputs/submission.json").read_text(encoding="utf-8"))
        assert submission["dependency_overlay"] == binding
        assert run_manifest["dependency_overlay"] == binding
        assert "source_site" not in submit_t07._overlay_module().read_manifest(
            Path(binding["manifest_path"])
        )
    worker = submit_t07.worker_command(config_path, config["device"])
    cpu = submit_t07.cpu_preflight_command(
        tmp_path / "cpu_preflight.py", [config_path], device=config["device"]
    )
    assert binding["overlay_root"] in worker and binding["manifest_path"] in worker
    assert binding["manifest_sha256"] in worker
    assert binding["overlay_root"] in cpu and binding["manifest_path"] in cpu
    assert binding["manifest_sha256"] in cpu


def test_existing_generation_overlay_mismatch_fails_closed(tmp_path, monkeypatch):
    staged = _make_staged_site(tmp_path / "staging")
    monkeypatch.setattr(submit_t07, "T07_STAGING_SOURCE", staged)
    monkeypatch.setattr(submit_t07, "T07_STAGING_SOURCE_LABEL", "fixture-staging-v1")
    harness = make_pinned_harness(tmp_path, monkeypatch)
    config, config_path = make_config(tmp_path / "existing", harness)
    monkeypatch.setattr(
        check_groundtruth_run,
        "check_colocation_prelaunch",
        lambda case_dir, run_tag: {"status": "PASS", "run_tag": run_tag},
    )
    prepared, result = submit_t07.prepare_and_check(config, config_path)
    assert result["status"] == "PASS", result
    binding = dict(config["dependency_overlay"])
    manifest_path = Path(binding["manifest_path"])
    manifest_before = manifest_path.read_bytes()
    index_before = (Path(config["run_root"]) / "prepared_runs.json").read_bytes()

    changed = _make_staged_site(tmp_path / "changed-staging")
    (changed / "six.py").write_text("VERSION = 'changed'\n", encoding="utf-8")
    monkeypatch.setattr(submit_t07, "T07_STAGING_SOURCE", changed)
    _, failed = submit_t07.prepare_and_check(config, config_path)

    assert failed["status"] == "FAIL"
    assert "source identity mismatch" in failed["runs"][0]["error"]
    assert manifest_path.read_bytes() == manifest_before
    assert (Path(config["run_root"]) / "prepared_runs.json").read_bytes() == index_before
    assert prepared
