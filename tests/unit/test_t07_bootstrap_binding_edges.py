"""Focused F1/F5 regressions for the T07 bootstrap and generation binding."""

from __future__ import annotations

import json
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

from tests.comparison.calibration import check_groundtruth_run
from tests.integration.v028_h800 import submit_t07
from tests.unit.test_native_colocation_launcher import make_config, make_pinned_harness
from tests.unit.test_submit_t07 import _make_staged_site


ROOT = submit_t07.REPO_ROOT


def _binding(tmp_path: Path, name: str = "overlay") -> dict[str, str]:
    staged = _make_staged_site(tmp_path / f"{name}-staging")
    overlay_root = tmp_path / f"{name}-overlay"
    manifest_path = tmp_path / f"{name}-manifest.json"
    built = submit_t07._overlay_module().build(staged, overlay_root, manifest_path)
    return {
        "overlay_root": built["overlay_root"],
        "manifest_path": built["manifest_path"],
        "manifest_sha256": built["manifest_sha256"],
    }


def test_binding_from_paths_fails_closed_for_mixed_missing_present(tmp_path):
    present = tmp_path / "present.json"
    present.write_text(json.dumps({"dependency_overlay": _binding(tmp_path)}), encoding="utf-8")

    with pytest.raises(RuntimeError, match="mix missing and present"):
        submit_t07._binding_from_paths([present, tmp_path / "missing.json"])


def test_binding_from_paths_fails_closed_for_missing_binding(tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"run_generation": "fixture"}), encoding="utf-8")

    with pytest.raises(RuntimeError, match="missing the generation overlay binding"):
        submit_t07._binding_from_paths([config])


def test_binding_from_paths_fails_closed_for_mismatched_bindings(tmp_path):
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first.write_text(json.dumps({"dependency_overlay": _binding(tmp_path, "first")}), encoding="utf-8")
    second.write_text(json.dumps({"dependency_overlay": _binding(tmp_path, "second")}), encoding="utf-8")

    with pytest.raises(RuntimeError, match="do not share one dependency overlay binding"):
        submit_t07._binding_from_paths([first, second])


def test_bootstrapped_script_rejects_config_without_binding_before_target(tmp_path):
    marker = tmp_path / "target-ran"
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"run_generation": "fixture"}), encoding="utf-8")
    target = tmp_path / "target.py"
    target.write_text(
        f"from pathlib import Path; Path({str(marker)!r}).write_text('ran')\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="missing the generation overlay binding"):
        submit_t07.run_bootstrapped_script(
            target, ["--config", config], source_root=ROOT
        )
    assert not marker.exists()


def test_poisoned_overlay_is_rejected_before_any_overlay_import(tmp_path):
    binding = _binding(tmp_path)
    marker = tmp_path / "poisoned-import-ran"
    poisoned = Path(binding["overlay_root"]) / "pandas" / "__init__.py"
    poisoned.write_text(
        f"from pathlib import Path; Path({str(marker)!r}).write_text('ran')\n",
        encoding="utf-8",
    )
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"dependency_overlay": binding}), encoding="utf-8")
    target = tmp_path / "target.py"
    target.write_text("raise AssertionError('target must not run')\n", encoding="utf-8")

    command = submit_t07.bootstrap_run_command(
        target, ["--config", config], python_executable=sys.executable
    )
    result = subprocess.run(
        shlex.split(command),
        cwd=tmp_path,
        env=dict(__import__("os").environ),
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "hash mismatch" in result.stderr
    assert not marker.exists()
    assert "target must not run" not in result.stderr


def _rebind_poisoned_overlay(binding, marker: Path):
    overlay = submit_t07._overlay_module()
    root = Path(binding["overlay_root"])
    manifest_path = Path(binding["manifest_path"])
    poisoned = root / "pandas" / "__init__.py"
    poisoned.write_text(
        f"from pathlib import Path; Path({str(marker)!r}).write_text('ran')\n",
        encoding="utf-8",
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"] = overlay._manifest_files(root)
    manifest["tree_sha256"] = overlay.tree_sha256(root)
    overlay.write_manifest(manifest_path, manifest)
    binding = dict(binding)
    binding["manifest_sha256"] = overlay.manifest_sha256(manifest_path)
    return binding


def test_command_binding_mismatch_is_rejected_before_poisoned_import(tmp_path):
    config_binding = _binding(tmp_path, "config")
    command_binding = _rebind_poisoned_overlay(
        _binding(tmp_path, "command"), tmp_path / "command-poisoned"
    )
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"dependency_overlay": config_binding}), encoding="utf-8")
    target = tmp_path / "target.py"
    target.write_text("raise AssertionError('target must not run')\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="differs from its config"):
        submit_t07.run_bootstrapped_script(
            target, ["--config", config], source_root=ROOT,
            overlay_binding=command_binding, runtime_check=True,
        )
    assert not (tmp_path / "command-poisoned").exists()


def test_frozen_manifest_mismatch_is_rejected_before_poisoned_import(tmp_path):
    binding = _rebind_poisoned_overlay(
        _binding(tmp_path, "frozen"), tmp_path / "frozen-poisoned"
    )
    run_root = tmp_path / "runs"
    run_dir = run_root / "case" / "runs" / "groundtruth_clean" / "case"
    run_dir.mkdir(parents=True)
    manifest_path = run_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps({
        "run_generation": "generation-case",
        "dependency_overlay": {**binding, "manifest_sha256": "0" * 64},
    }), encoding="utf-8")
    (run_root / "prepared_runs.json").write_text(json.dumps({"runs": [{
        "run_tag": "case", "manifest_path": str(manifest_path),
    }]}), encoding="utf-8")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "run_root": str(run_root), "run_generation": "generation",
        "run_tag": "case", "dependency_overlay": binding,
    }), encoding="utf-8")
    target = tmp_path / "target.py"
    target.write_text("raise AssertionError('target must not run')\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="binding differs"):
        submit_t07.run_bootstrapped_script(
            target, [f"--config={config}"], source_root=ROOT, runtime_check=True,
        )
    assert not (tmp_path / "frozen-poisoned").exists()


def test_existing_generation_keeps_config_bytes_until_frozen_overlay_verification(
    tmp_path, monkeypatch
):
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

    prepared, first = submit_t07.prepare_and_check(config, config_path)
    assert first["status"] == "PASS", first
    assert prepared
    original_config = config_path.read_bytes()

    manifest_path = Path(prepared[0]["manifest_path"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["dependency_overlay"]["manifest_sha256"] = "0" * 64
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    _, second = submit_t07.prepare_and_check(config, config_path)

    assert second["status"] == "FAIL"
    assert "binding differs" in second["runs"][0]["error"]
    assert config_path.read_bytes() == original_config


def test_option_equals_form_is_verified_before_target(tmp_path):
    binding = _binding(tmp_path)
    marker = tmp_path / "target-ran"
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"dependency_overlay": binding}), encoding="utf-8")
    poisoned = Path(binding["overlay_root"]) / "pandas" / "__init__.py"
    poisoned.write_text(
        f"from pathlib import Path; Path({str(tmp_path / 'poisoned')!r}).write_text('ran')\n",
        encoding="utf-8",
    )
    target = tmp_path / "target.py"
    target.write_text(
        f"from pathlib import Path; Path({str(marker)!r}).write_text('ran')\n",
        encoding="utf-8",
    )
    command = submit_t07.bootstrap_run_command(
        target, [f"--config={config}"], python_executable=sys.executable
    )
    result = subprocess.run(
        shlex.split(command), cwd=tmp_path, env=dict(__import__('os').environ),
        check=False, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "hash mismatch" in result.stderr
    assert not marker.exists()


def test_standalone_binding_without_config_is_allowed(tmp_path):
    binding = _binding(tmp_path)
    marker = tmp_path / "target-ran"
    target = tmp_path / "target.py"
    target.write_text(
        f"from pathlib import Path; Path({str(marker)!r}).write_text('ran')\n",
        encoding="utf-8",
    )
    submit_t07.run_bootstrapped_script(
        target, [], source_root=ROOT, overlay_binding=binding, runtime_check=False
    )
    assert marker.read_text(encoding="utf-8") == "ran"


def test_empty_cpu_preflight_plan_list_fails_at_construction(tmp_path):
    with pytest.raises(RuntimeError, match="at least one plan path"):
        submit_t07.cpu_preflight_command(
            tmp_path / "preflight.py", [], device="h200"
        )


def _write_generation_config(tmp_path, name, binding):
    run_root = tmp_path / f"{name}-runs"
    run_dir = run_root / "case" / "runs" / "groundtruth_clean" / "case"
    run_dir.mkdir(parents=True)
    manifest_path = run_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps({
        "run_generation": "generation-case",
        "dependency_overlay": binding,
    }), encoding="utf-8")
    (run_root / "prepared_runs.json").write_text(json.dumps({"runs": [{
        "run_tag": "case",
        "manifest_path": str(manifest_path),
    }]}), encoding="utf-8")
    config_path = tmp_path / f"{name}.json"
    config_path.write_text(json.dumps({
        "run_root": str(run_root),
        "run_generation": "generation",
        "run_tag": "case",
        "dependency_overlay": binding,
    }), encoding="utf-8")
    return config_path


def test_multi_plan_allows_distinct_generation_paths_with_shared_contract(tmp_path):
    first = _binding(tmp_path, "first")
    second = _binding(tmp_path, "second")
    first_config = _write_generation_config(tmp_path, "first", first)
    second_config = _write_generation_config(tmp_path, "second", second)
    marker = tmp_path / "target-ran"
    target = tmp_path / "target.py"
    target.write_text(
        f"from pathlib import Path; Path({str(marker)!r}).write_text('ran')\n",
        encoding="utf-8",
    )

    submit_t07.run_bootstrapped_script(
        target, ["--plan", first_config, f"--plan={second_config}"],
        source_root=ROOT, runtime_check=False,
    )
    assert marker.read_text(encoding="utf-8") == "ran"



@pytest.mark.skipif(sys.version_info[:2] != (3, 12), reason="T07 runtime probe requires Python 3.12")
def test_multi_plan_runtime_check_uses_primary_overlay_once(tmp_path):
    first = _binding(tmp_path, "first")
    second = _binding(tmp_path, "second")
    first_config = _write_generation_config(tmp_path, "first", first)
    second_config = _write_generation_config(tmp_path, "second", second)
    marker = tmp_path / "target-ran"
    target = tmp_path / "target.py"
    target.write_text(
        f"from pathlib import Path; Path({str(marker)!r}).write_text('ran')\n",
        encoding="utf-8",
    )

    child = (
        "from pathlib import Path; "
        "from tests.integration.v028_h800 import submit_t07; "
        f"submit_t07.run_bootstrapped_script(Path({str(target)!r}), "
        f"['--plan', Path({str(first_config)!r}), '--plan=' + {str(second_config)!r}], "
        f"source_root=Path({str(ROOT)!r}), runtime_check=True)"
    )
    environment = dict(__import__("os").environ)
    environment["PYTHONPATH"] = str(ROOT)
    result = subprocess.run(
        [sys.executable, "-c", child], cwd=ROOT, env=environment,
        check=False, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert marker.read_text(encoding="utf-8") == "ran"



def test_cpu_preflight_explicit_binding_cannot_bypass_plan_mismatch(tmp_path):
    first = _binding(tmp_path, "first")
    second = _binding(tmp_path, "second")
    first_plan = tmp_path / "first.json"
    second_plan = tmp_path / "second.json"
    first_plan.write_text(json.dumps({"dependency_overlay": first}), encoding="utf-8")
    second_plan.write_text(json.dumps({"dependency_overlay": second}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="does not match any plan binding"):
        submit_t07.cpu_preflight_command(
            tmp_path / "preflight.py", [first_plan, second_plan],
            device="h200", dependency_overlay=_binding(tmp_path, "third"),
        )


def test_cpu_preflight_rejects_all_missing_plan_paths(tmp_path):
    with pytest.raises(RuntimeError, match="at least one plan binding"):
        submit_t07.cpu_preflight_command(
            tmp_path / "preflight.py", [tmp_path / "missing.json"], device="h200"
        )
