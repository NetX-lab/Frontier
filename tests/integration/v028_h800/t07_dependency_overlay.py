#!/usr/bin/env python3
"""Build and verify the generation-local Python dependency overlay for T07."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from email.parser import HeaderParser
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Iterator, Mapping

SCHEMA = "frontier.t07_dependency_overlay.v2"
PYTHON_ABI = "cp312-cp312"
PLATFORM_TAGS = frozenset({
    "manylinux2014_x86_64",
    "manylinux_2_17_x86_64",
    "manylinux_2_24_x86_64",
    "manylinux_2_28_x86_64",
})

# These roots are the import closure observed in the pinned v0.28 image's
# offline_site.  NumPy is deliberately external: the staging root has no
# NumPy payload, so the manifest records the image runtime dependency instead
# of inventing files that were not staged.
PAYLOAD_SPECS = (
    ("scipy", ("scipy", "scipy.libs", "scipy-*.dist-info")),
    ("pandas", ("pandas", "pandas-*.dist-info")),
    ("python-dateutil", ("dateutil", "python_dateutil-*.dist-info")),
    ("six", ("six.py", "six-*.dist-info")),
    ("pytz", ("pytz", "pytz-*.dist-info")),
    ("tzdata", ("tzdata", "tzdata-*.dist-info")),
    ("joblib", ("joblib", "joblib-*.dist-info")),
    ("threadpoolctl", ("threadpoolctl.py", "threadpoolctl-*.dist-info")),
    ("scikit-learn", ("sklearn", "scikit_learn.libs", "scikit_learn-*.dist-info")),
)
BINARY_PACKAGES = frozenset({"scipy", "pandas", "scikit-learn"})
EXTERNAL_RUNTIME = (
    {
        "distribution": "numpy",
        "import_name": "numpy",
        "source": "pinned_image_runtime",
        "payload_present": False,
        "required": True,
        "python_abi": PYTHON_ABI,
    },
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _absolute(path: Path, *, strict: bool = False) -> Path:
    result = path.expanduser().resolve(strict=strict)
    if not result.is_absolute():
        raise ValueError(f"T07 dependency overlay path must be absolute: {path}")
    return result


def _files(root: Path) -> list[Path]:
    root = _absolute(root, strict=True)
    if not root.is_dir():
        raise ValueError(f"T07 dependency overlay root is not a directory: {root}")
    result: list[Path] = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"T07 dependency overlay cannot contain symlinks: {path}")
        if path.is_file():
            result.append(path)
    return result


def tree_sha256(root: Path, relative_files: list[Path] | None = None) -> str:
    root = _absolute(root, strict=True)
    paths = relative_files if relative_files is not None else [
        path.relative_to(root) for path in _files(root)
    ]
    digest = hashlib.sha256()
    for relative in sorted(paths, key=lambda value: value.as_posix()):
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Invalid overlay relative path: {relative}")
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError(f"Overlay file escapes root: {relative}")
        digest.update(relative.as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(path.stat().st_size).encode("ascii"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256_file(path)))
        digest.update(b"\n")
    return digest.hexdigest()


def _dist_info(source_site: Path, pattern: str) -> Path:
    candidates = sorted(source_site.glob(pattern))
    if len(candidates) != 1 or not candidates[0].is_dir():
        raise ValueError(
            f"Expected exactly one dist-info directory matching {pattern!r} under {source_site}; "
            f"observed {[path.name for path in candidates]}"
        )
    return candidates[0]


def _metadata(dist_info: Path) -> dict[str, str]:
    metadata_path = dist_info / "METADATA"
    if not metadata_path.is_file():
        raise ValueError(f"Missing package metadata: {metadata_path}")
    message = HeaderParser().parsestr(metadata_path.read_text(encoding="utf-8"))
    if message.defects:
        raise ValueError(f"Invalid package metadata {metadata_path}: {message.defects!r}")
    metadata: dict[str, str] = {}
    for key, value in message.items():
        normalized_key = key.strip()
        if normalized_key and normalized_key not in metadata:
            metadata[normalized_key] = " ".join(value.split())
    for field in ("Name", "Version"):
        values = message.get_all(field, [])
        if len(values) != 1:
            raise ValueError(
                f"Package metadata {metadata_path} must contain exactly one {field} field; "
                f"observed {len(values)}"
            )
        value = " ".join(values[0].split())
        if not value:
            raise ValueError(f"Package metadata {metadata_path} has empty {field} field")
        metadata[field] = value
    return metadata


def wheel_tags(dist_info: Path) -> tuple[str, ...]:
    wheel = dist_info / "WHEEL"
    if not wheel.is_file():
        raise ValueError(f"Missing wheel metadata: {wheel}")
    tags = tuple(
        line.partition(":")[2].strip()
        for line in wheel.read_text(encoding="utf-8").splitlines()
        if line.startswith("Tag:")
    )
    if not tags:
        raise ValueError(f"Wheel metadata has no Tag fields: {wheel}")
    return tags


def parse_wheel_tag(tag: str) -> tuple[str, str, str]:
    pieces = tag.split("-", 2)
    if len(pieces) != 3 or not all(pieces):
        raise ValueError(f"Invalid wheel tag: {tag!r}")
    return pieces[0], pieces[1], pieces[2]


def _check_wheel_tags(package: str, dist_info: Path) -> tuple[str, ...]:
    tags = wheel_tags(dist_info)
    parsed = [parse_wheel_tag(tag) for tag in tags]
    if package in BINARY_PACKAGES:
        if not any(python == "cp312" and abi == "cp312" for python, abi, _ in parsed):
            raise ValueError(f"{package} wheel has no cp312-cp312 tag: {tags!r}")
        if not any(
            python == "cp312" and abi == "cp312" and platform in PLATFORM_TAGS
            for python, abi, platform in parsed
        ):
            raise ValueError(
                f"{package} wheel has no supported cp312-cp312 manylinux platform tag: {tags!r}"
            )
    return tags


def _normalise_distribution_name(value: str) -> str:
    return value.replace("-", "_").replace(".", "_").lower()


def _resolve_roots(source_site: Path) -> tuple[list[Path], list[dict[str, Any]]]:
    roots: list[Path] = []
    packages: list[dict[str, Any]] = []
    for package, patterns in PAYLOAD_SPECS:
        package_roots: list[str] = []
        matches: list[Path] = []
        for pattern in patterns:
            candidates = sorted(source_site.glob(pattern))
            if len(candidates) != 1:
                raise ValueError(
                    f"Expected exactly one payload root matching {pattern!r} for {package}; "
                    f"observed {[path.name for path in candidates]}"
                )
            path = candidates[0]
            if not path.is_dir() and not path.is_file():
                raise ValueError(f"Payload root is not a regular file/directory: {path}")
            matches.append(path)
            package_roots.append(path.name)
        roots.extend(matches)
        dist = next((path for path in matches if path.name.endswith(".dist-info")), None)
        if dist is None:
            raise ValueError(f"No dist-info root for {package}")
        metadata = _metadata(dist)
        metadata_name = metadata["Name"]
        if _normalise_distribution_name(metadata_name) != _normalise_distribution_name(package):
            raise ValueError(f"{package} metadata has unexpected Name: {metadata_name!r}")
        metadata_version = metadata["Version"]
        _check_wheel_tags(package, dist)
        packages.append({
            "distribution": package,
            "version": metadata_version,
            "payload_roots": package_roots,
            "wheel_tags": list(wheel_tags(dist)),
        })
    return roots, packages


def _copy_tree(source: Path, destination: Path) -> None:
    if source.is_symlink():
        raise ValueError(f"T07 dependency overlay cannot copy symlink: {source}")
    if source.is_dir():
        shutil.copytree(source, destination, symlinks=False)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def manifest_sha256(path: Path) -> str:
    return sha256_file(_absolute(path, strict=True))


def _manifest_files(root: Path) -> dict[str, dict[str, Any]]:
    return {
        path.relative_to(root).as_posix(): {
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in _files(root)
    }


def build(
    source_site: Path,
    destination: Path,
    manifest_path: Path,
    *,
    source_label: str | None = None,
) -> dict[str, Any]:
    source_site = _absolute(source_site, strict=True)
    if not source_site.is_dir():
        raise ValueError(f"Dependency source is not a directory: {source_site}")
    roots, packages = _resolve_roots(source_site)
    destination = _absolute(destination)
    manifest_path = _absolute(manifest_path)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Dependency overlay destination is not empty: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    for source in roots:
        _copy_tree(source, destination / source.name)
    files = _manifest_files(destination)
    manifest = {
        "schema": SCHEMA,
        "python_abi": PYTHON_ABI,
        "source_identity": {
            "label": source_label or source_site.name,
            "tree_sha256": tree_sha256(source_site),
        },
        "payload_roots": [source.name for source in roots],
        "packages": packages,
        "external_runtime": list(EXTERNAL_RUNTIME),
        "files": files,
        "tree_sha256": tree_sha256(destination),
    }
    write_manifest(manifest_path, manifest)
    validate(destination, manifest_path, expected_manifest_sha256=manifest_sha256(manifest_path))
    return manifest | {
        "overlay_root": str(destination),
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha256(manifest_path),
    }


def read_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(_absolute(path, strict=True).read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise ValueError(f"Unsupported T07 dependency overlay schema: {manifest.get('schema')!r}")
    if manifest.get("python_abi") != PYTHON_ABI:
        raise ValueError("T07 dependency overlay Python ABI does not match cp312-cp312")
    return manifest


def _overlay_payload_contract(
    overlay_root: Path, manifest: Mapping[str, Any]
) -> tuple[list[str], list[dict[str, Any]], list[dict[str, Any]]]:
    expected_roots: list[str] = []
    expected_packages: list[dict[str, Any]] = []
    expected_payload_names: set[str] = set()
    declared_packages = manifest.get("packages")
    if not isinstance(declared_packages, list):
        raise ValueError("T07 dependency overlay manifest packages must be a list")

    package_by_distribution: dict[str, Mapping[str, Any]] = {}
    for row in declared_packages:
        if not isinstance(row, Mapping):
            raise ValueError("T07 dependency overlay manifest has an invalid package record")
        distribution = row.get("distribution")
        if not isinstance(distribution, str) or not distribution or distribution in package_by_distribution:
            raise ValueError("T07 dependency overlay manifest has duplicate or invalid package records")
        package_by_distribution[distribution] = row

    for package, patterns in PAYLOAD_SPECS:
        declared = package_by_distribution.get(package)
        if declared is None:
            raise ValueError(f"T07 dependency overlay manifest is missing package: {package}")
        matches: list[Path] = []
        for pattern in patterns:
            candidates = sorted(overlay_root.glob(pattern))
            if len(candidates) != 1:
                raise ValueError(
                    f"Expected exactly one overlay payload root matching {pattern!r} for {package}; "
                    f"observed {[path.name for path in candidates]}"
                )
            path = candidates[0]
            if path.is_symlink() or not (path.is_file() or path.is_dir()):
                raise ValueError(f"Overlay payload root is not a regular file/directory: {path}")
            matches.append(path)
            expected_roots.append(path.name)
            expected_payload_names.add(path.name)

        dist_info = next(path for path in matches if path.name.endswith(".dist-info"))
        metadata = _metadata(dist_info)
        metadata_name = metadata.get("Name")
        metadata_version = metadata.get("Version")
        if (not isinstance(metadata_name, str)
                or _normalise_distribution_name(metadata_name) != _normalise_distribution_name(package)):
            raise ValueError(
                f"{package} metadata has unexpected Name: {metadata_name!r}"
            )
        if not isinstance(metadata_version, str) or not metadata_version:
            raise ValueError(f"{package} metadata has no Version")
        tags = _check_wheel_tags(package, dist_info)
        if declared.get("distribution") != package:
            raise ValueError(f"T07 dependency overlay package distribution mismatch: {package}")
        if declared.get("version") != metadata_version:
            raise ValueError(
                f"{package} package version differs from metadata: "
                f"manifest={declared.get('version')!r}, metadata={metadata_version!r}"
            )
        declared_roots = declared.get("payload_roots")
        if declared_roots != [path.name for path in matches]:
            raise ValueError(f"{package} package payload_roots do not match PAYLOAD_SPECS")
        if declared.get("wheel_tags") != list(tags):
            raise ValueError(f"{package} package wheel_tags do not match WHEEL metadata")
        expected_packages.append({
            "distribution": package,
            "version": metadata_version,
            "payload_roots": [path.name for path in matches],
            "wheel_tags": list(tags),
        })

    if len(declared_packages) != len(PAYLOAD_SPECS):
        raise ValueError("T07 dependency overlay manifest package closure has extra records")
    if declared_packages != expected_packages:
        raise ValueError("T07 dependency overlay package metadata does not match the staged payload")
    declared_roots = manifest.get("payload_roots")
    if declared_roots != expected_roots:
        raise ValueError("T07 dependency overlay payload_roots do not match PAYLOAD_SPECS")
    actual_top_level = {path.relative_to(overlay_root).parts[0] for path in _files(overlay_root)}
    if actual_top_level != expected_payload_names:
        missing = sorted(expected_payload_names - actual_top_level)
        extra = sorted(actual_top_level - expected_payload_names)
        raise ValueError(
            f"T07 dependency overlay payload closure differs from PAYLOAD_SPECS: "
            f"missing={missing}, extra={extra}"
        )
    return expected_roots, expected_packages, [dict(row) for row in EXTERNAL_RUNTIME]


def _validate_external_runtime(overlay_root: Path, manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    external = manifest.get("external_runtime")
    expected = [dict(row) for row in EXTERNAL_RUNTIME]
    if external != expected:
        raise ValueError(
            "T07 dependency overlay external_runtime does not match the pinned image contract"
        )
    numpy_roots = (
        list(overlay_root.glob("numpy"))
        + list(overlay_root.glob("numpy.py"))
        + list(overlay_root.glob("numpy-*.dist-info"))
    )
    if numpy_roots:
        raise ValueError("T07 dependency overlay contains forbidden NumPy payload")
    return expected


def validate(
    overlay_root: Path,
    manifest_path: Path,
    *,
    expected_manifest_sha256: str | None = None,
    runtime_check: bool = False,
) -> dict[str, Any]:
    overlay_root = _absolute(overlay_root, strict=True)
    manifest_path = _absolute(manifest_path, strict=True)
    if expected_manifest_sha256 is not None:
        actual_manifest_sha256 = manifest_sha256(manifest_path)
        if actual_manifest_sha256 != expected_manifest_sha256:
            raise ValueError(
                f"T07 dependency overlay manifest hash mismatch: expected {expected_manifest_sha256}, "
                f"observed {actual_manifest_sha256}"
            )
    manifest = read_manifest(manifest_path)
    source_identity = manifest.get("source_identity")
    if (not isinstance(source_identity, dict)
            or not isinstance(source_identity.get("label"), str)
            or not source_identity["label"]
            or not isinstance(source_identity.get("tree_sha256"), str)
            or len(source_identity["tree_sha256"]) != 64):
        raise ValueError("T07 dependency overlay manifest has invalid source identity")
    expected_files = manifest.get("files")
    if not isinstance(expected_files, dict) or not expected_files:
        raise ValueError("T07 dependency overlay manifest has no payload files")
    actual_files = {path.relative_to(overlay_root).as_posix() for path in _files(overlay_root)}
    if actual_files != set(expected_files):
        missing = sorted(set(expected_files) - actual_files)
        extra = sorted(actual_files - set(expected_files))
        raise ValueError(f"T07 dependency overlay payload differs from manifest: missing={missing}, extra={extra}")
    for relative, record in expected_files.items():
        relative_path = Path(relative)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"Invalid manifest payload path: {relative}")
        path = (overlay_root / relative_path).resolve(strict=True)
        if not path.is_relative_to(overlay_root):
            raise ValueError(f"Manifest payload escapes overlay root: {relative}")
        if path.stat().st_size != record.get("bytes") or sha256_file(path) != record.get("sha256"):
            raise ValueError(f"T07 dependency overlay hash mismatch: {relative}")
    actual_tree_sha256 = tree_sha256(overlay_root)
    if actual_tree_sha256 != manifest.get("tree_sha256"):
        raise ValueError(
            f"T07 dependency overlay tree hash mismatch: expected {manifest.get('tree_sha256')}, "
            f"observed {actual_tree_sha256}"
        )
    _overlay_payload_contract(overlay_root, manifest)
    external_runtime = _validate_external_runtime(overlay_root, manifest)
    if runtime_check:
        _runtime_check(overlay_root, manifest)
    return {
        "schema": manifest["schema"],
        "python_abi": manifest["python_abi"],
        "manifest_path": str(manifest_path),
        "overlay_root": str(overlay_root),
        "manifest_sha256": manifest_sha256(manifest_path),
        "tree_sha256": actual_tree_sha256,
        "file_count": len(expected_files),
        "runtime_checked": runtime_check,
        "external_runtime": external_runtime,
    }


@contextmanager
def _overlay_path(root: Path) -> Iterator[None]:
    root_text = str(root)
    old = list(sys.path)
    sys.path.insert(0, root_text)
    importlib.invalidate_caches()
    try:
        yield
    finally:
        sys.path[:] = old


def _runtime_check(root: Path, manifest: Mapping[str, Any]) -> None:
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError(
            f"T07 dependency overlay requires Python 3.12; observed {sys.version_info.major}.{sys.version_info.minor}"
        )
    external = {row["import_name"] for row in manifest.get("external_runtime", ())}
    with _overlay_path(root):
        modules = {
            name: importlib.import_module(name)
            for name in ("scipy", "pandas", "dateutil", "six", "pytz", "tzdata", "numpy", "joblib", "threadpoolctl", "sklearn")
        }
        for name, module in modules.items():
            origin = getattr(module, "__file__", None)
            if not origin:
                raise RuntimeError(f"T07 dependency has no import origin: {name}")
            origin_path = Path(origin).resolve()
            if name in external:
                if origin_path.is_relative_to(root):
                    raise RuntimeError(f"External runtime dependency unexpectedly resolved in overlay: {name}")
            elif not origin_path.is_relative_to(root):
                raise RuntimeError(f"T07 dependency resolved outside overlay: {name}: {origin_path}")
        from scipy.stats import gamma
        import pandas as pd
        from sklearn.utils import check_array
        if gamma.mean(a=2) != 2.0 or pd.DataFrame({"x": [1]}).shape != (1, 1):
            raise RuntimeError("T07 SciPy/pandas runtime check returned an unexpected result")
        check_array([[1.0]])


def validate_source_identity(
    manifest_path: Path, source_site: Path, *, source_label: str
) -> dict[str, Any]:
    manifest = read_manifest(manifest_path)
    source_site = _absolute(source_site, strict=True)
    observed = {"label": source_label, "tree_sha256": tree_sha256(source_site)}
    if manifest.get("source_identity") != observed:
        raise ValueError(
            "T07 dependency overlay source identity mismatch: "
            f"expected {observed}, observed {manifest.get('source_identity')}"
        )
    return observed


def validate_binding(binding: Mapping[str, Any], *, runtime_check: bool = False) -> dict[str, Any]:
    if not isinstance(binding, Mapping):
        raise ValueError("T07 dependency_overlay must be an object")
    required = ("overlay_root", "manifest_path", "manifest_sha256")
    if any(not isinstance(binding.get(name), str) or not binding[name] for name in required):
        raise ValueError(f"T07 dependency_overlay must provide {', '.join(required)}")
    return validate(
        Path(binding["overlay_root"]), Path(binding["manifest_path"]),
        expected_manifest_sha256=binding["manifest_sha256"], runtime_check=runtime_check,
    )


def write_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    path = _absolute(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-site", type=Path)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--runtime-check", action="store_true")
    args = parser.parse_args(argv)
    if args.validate:
        result = validate(args.destination, args.manifest, runtime_check=args.runtime_check)
    else:
        if args.source_site is None:
            parser.error("--source-site is required when building an overlay")
        result = build(args.source_site, args.destination, args.manifest)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
