"""Independent CPU tests for the T07 dependency overlay manifest contract."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
OVERLAY_PATH = ROOT / "tests/integration/v028_h800/t07_dependency_overlay.py"


def _load_overlay():
    spec = importlib.util.spec_from_file_location("_t07_overlay_manifest_test", OVERLAY_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_dist_info(site: Path, directory: str, name: str, version: str, tags: tuple[str, ...]) -> None:
    dist_info = site / directory
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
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
    (site / "six.py").write_text("VERSION = '1.17.0'\n", encoding="utf-8")
    (site / "threadpoolctl.py").write_text("VERSION = '3.7.0'\n", encoding="utf-8")

    binary_tags = (
        "cp312-cp312-manylinux_2_17_x86_64",
        "cp312-cp312-manylinux2014_x86_64",
    )
    pure_tags = ("py3-none-any",)
    packages = (
        ("scipy-1.15.3.dist-info", "scipy", "1.15.3", binary_tags),
        ("pandas-3.0.5.dist-info", "pandas", "3.0.5", binary_tags),
        ("python_dateutil-2.9.0.post0.dist-info", "python-dateutil", "2.9.0.post0", pure_tags),
        ("six-1.17.0.dist-info", "six", "1.17.0", pure_tags),
        ("pytz-2025.2.dist-info", "pytz", "2025.2", pure_tags),
        ("tzdata-2025.2.dist-info", "tzdata", "2025.2", pure_tags),
        ("joblib-1.6.0.dist-info", "joblib", "1.6.0", pure_tags),
        ("threadpoolctl-3.7.0.dist-info", "threadpoolctl", "3.7.0", pure_tags),
        ("scikit_learn-1.7.2.dist-info", "scikit-learn", "1.7.2", binary_tags),
    )
    for directory, name, version, tags in packages:
        _write_dist_info(site, directory, name, version, tags)
    return site


def _build(tmp_path: Path):
    overlay = _load_overlay()
    site = _make_staged_site(tmp_path / "staging")
    destination = tmp_path / "overlay"
    manifest_path = tmp_path / "overlay.json"
    built = overlay.build(site, destination, manifest_path)
    return overlay, destination, manifest_path, built


def _rebind_manifest(overlay, destination: Path, manifest_path: Path, mutate) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mutate(manifest)
    manifest["files"] = overlay._manifest_files(destination)
    manifest["tree_sha256"] = overlay.tree_sha256(destination)
    overlay.write_manifest(manifest_path, manifest)
    manifest["overlay_root"] = str(destination)
    manifest["manifest_path"] = str(manifest_path)
    manifest["manifest_sha256"] = overlay.manifest_sha256(manifest_path)
    return manifest


def _binding(manifest: dict) -> dict[str, str]:
    return {
        "overlay_root": manifest["overlay_root"],
        "manifest_path": manifest["manifest_path"],
        "manifest_sha256": manifest["manifest_sha256"],
    }


def test_metadata_ignores_indented_license_continuation_fields(tmp_path):
    overlay = _load_overlay()
    dist_info = tmp_path / "scipy-1.15.3.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\n"
        "Name: scipy\n"
        "Version: 1.15.3\n"
        "License: BSD-3-Clause\n"
        "\tName: libquadmath\n"
        "\tCopyright notice\n",
        encoding="utf-8",
    )

    metadata = overlay._metadata(dist_info)

    assert metadata["Name"] == "scipy"
    assert metadata["Version"] == "1.15.3"
    assert "libquadmath" not in metadata.values()



def test_metadata_uses_rfc822_header_block_and_unfolds_fields(tmp_path):
    overlay = _load_overlay()
    dist_info = tmp_path / "scipy-1.15.3.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\n"
        "Name: scipy\n"
        "Version:\n"
        " 1.15.3\n"
        "License: BSD-3-Clause\n"
        "\n"
        "README\n"
        "Version : body-value\n"
        "Name : body-value\n",
        encoding="utf-8",
    )

    metadata = overlay._metadata(dist_info)

    assert metadata["Name"] == "scipy"
    assert metadata["Version"] == "1.15.3"
    assert "body-value" not in metadata.values()


def test_metadata_rejects_duplicate_single_use_fields(tmp_path):
    overlay = _load_overlay()
    dist_info = tmp_path / "scipy-1.15.3.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\n"
        "Name: scipy\n"
        "Name: scipy\n"
        "Version: 1.15.3\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="exactly one Name"):
        overlay._metadata(dist_info)


def test_build_validates_metadata_before_copying_or_writing_manifest(tmp_path):
    overlay = _load_overlay()
    site = _make_staged_site(tmp_path / "staging")
    metadata = site / "scipy-1.15.3.dist-info" / "METADATA"
    metadata.write_text(
        "Metadata-Version: 2.1\n"
        "Name: wrong-distribution\n"
        "Version: 1.15.3\n",
        encoding="utf-8",
    )
    destination = tmp_path / "overlay"
    manifest_path = tmp_path / "overlay.json"

    with pytest.raises(ValueError, match="unexpected Name"):
        overlay.build(site, destination, manifest_path)

    assert not destination.exists()
    assert not manifest_path.exists()


def test_validate_rechecks_complete_payload_closure(tmp_path):
    overlay, destination, manifest_path, built = _build(tmp_path)

    def remove_closure_record(manifest):
        manifest["packages"] = [
            row for row in manifest["packages"] if row["distribution"] != "six"
        ]

    tampered = _rebind_manifest(overlay, destination, manifest_path, remove_closure_record)
    with pytest.raises(ValueError, match="missing package: six"):
        overlay.validate_binding(_binding(tampered))

    (destination / "six.py").unlink()
    (destination / "six.json").write_text("replacement\n", encoding="utf-8")
    rebuilt = _build(tmp_path / "replacement")
    replacement_overlay, replacement_destination, replacement_manifest_path, replacement = rebuilt
    (replacement_destination / "six.py").unlink()
    (replacement_destination / "six.json").write_text("replacement\n", encoding="utf-8")
    tampered_replacement = _rebind_manifest(
        replacement_overlay,
        replacement_destination,
        replacement_manifest_path,
        lambda manifest: None,
    )
    with pytest.raises(ValueError, match="matching 'six.py'"):
        replacement_overlay.validate_binding(_binding(tampered_replacement))


def test_validate_rechecks_package_metadata_and_manifest_records(tmp_path):
    overlay, destination, manifest_path, built = _build(tmp_path)

    def change_metadata(manifest):
        metadata = destination / "pandas-3.0.5.dist-info" / "METADATA"
        metadata.write_text(
            "Metadata-Version: 2.1\nName: pandas\nVersion: 99.0\n",
            encoding="utf-8",
        )

    tampered = _rebind_manifest(overlay, destination, manifest_path, change_metadata)
    with pytest.raises(ValueError, match="pandas package version differs"):
        overlay.validate_binding(_binding(tampered))

    overlay, destination, manifest_path, built = _build(tmp_path / "record")

    def change_record(manifest):
        for row in manifest["packages"]:
            if row["distribution"] == "pandas":
                row["version"] = "99.0"
                return
        raise AssertionError("pandas record missing")

    tampered_record = _rebind_manifest(overlay, destination, manifest_path, change_record)
    with pytest.raises(ValueError, match="package version differs from metadata"):
        overlay.validate_binding(_binding(tampered_record))


def test_validate_rechecks_binary_wheel_tags(tmp_path):
    overlay, destination, manifest_path, built = _build(tmp_path)

    def change_tags(manifest):
        wheel = destination / "scipy-1.15.3.dist-info" / "WHEEL"
        wheel.write_text(
            "Wheel-Version: 1.0\nTag: cp311-cp311-manylinux_2_17_x86_64\n",
            encoding="utf-8",
        )

    tampered = _rebind_manifest(overlay, destination, manifest_path, change_tags)
    with pytest.raises(ValueError, match="scipy wheel has no cp312-cp312 tag"):
        overlay.validate_binding(_binding(tampered))


def test_validate_rechecks_manifest_wheel_tag_records(tmp_path):
    overlay, destination, manifest_path, built = _build(tmp_path)

    def change_tags(manifest):
        for row in manifest["packages"]:
            if row["distribution"] == "scipy":
                row["wheel_tags"] = ["cp311-cp311-manylinux_2_17_x86_64"]
                return
        raise AssertionError("scipy record missing")

    tampered = _rebind_manifest(overlay, destination, manifest_path, change_tags)
    with pytest.raises(ValueError, match="wheel_tags do not match WHEEL metadata"):
        overlay.validate_binding(_binding(tampered))


def test_validate_rejects_external_runtime_contract_tampering(tmp_path):
    overlay, destination, manifest_path, built = _build(tmp_path)

    def change_external_runtime(manifest):
        manifest["external_runtime"][0]["payload_present"] = True

    tampered = _rebind_manifest(overlay, destination, manifest_path, change_external_runtime)
    with pytest.raises(ValueError, match="external_runtime"):
        overlay.validate_binding(_binding(tampered))

    overlay, destination, manifest_path, built = _build(tmp_path / "extra")
    (destination / "numpy").mkdir()
    (destination / "numpy" / "__init__.py").write_text("__version__ = '2.0'\n", encoding="utf-8")
    tampered_payload = _rebind_manifest(
        overlay, destination, manifest_path, lambda manifest: None
    )
    with pytest.raises(ValueError, match="NumPy payload|payload closure"):
        overlay.validate_binding(_binding(tampered_payload))


def test_valid_manifest_returns_pinned_external_runtime(tmp_path):
    overlay, destination, manifest_path, built = _build(tmp_path)
    result = overlay.validate_binding(_binding(built))
    assert result["external_runtime"] == [dict(row) for row in overlay.EXTERNAL_RUNTIME]
