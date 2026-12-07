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

ROOT = Path(__file__).resolve().parents[2]
EXPECTED_SOURCE_MODULES = frozenset({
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


def test_worker_and_cpu_commands_use_same_runpy_bootstrap(tmp_path):
    worker = submit_t07.worker_command(tmp_path / "plan with spaces.json", "h200")
    cpu = submit_t07.cpu_preflight_command(
        tmp_path / "cpu preflight.py", [tmp_path / "plan.json"], device="h200"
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
