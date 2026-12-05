#!/usr/bin/env python3
"""Pure manifest and hash checks for Ticket 01's prepared model inputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


TASK_ROOT = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[3]
UPSTREAM_MANIFEST = TASK_ROOT / "upstream" / "files_manifest.json"
PREPARED_ROOT = REPO_ROOT / "cache" / "v028_h800_t01" / "models"
MODEL_STEMS = ("llama3.1-8b", "qwen3-a3b-30b-moe")
REQUIRED_TOKENIZER_FILES = ("generation_config.json", "tokenizer.json", "tokenizer_config.json")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_upstream_manifest(path: Path = UPSTREAM_MANIFEST) -> dict[str, Any]:
    manifest = json.loads(path.read_text())
    models = manifest.get("models")
    if not isinstance(models, dict):
        raise RuntimeError(f"Upstream manifest has no model map: {path}")
    missing_models = [stem for stem in MODEL_STEMS if stem not in models]
    if missing_models:
        raise RuntimeError(f"Upstream manifest lacks models: {', '.join(missing_models)}")
    return manifest


def expected_model_manifest(
    stem: str,
    model: dict[str, Any],
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Return the exact files required in one weight-free model directory."""
    frontier_config = repo_root / model["frontier_config"]
    expected_config_hash = model.get("frontier_config_sha256")
    if not expected_config_hash:
        raise RuntimeError(f"Manifest has no checked-in config hash for {stem}")
    if not frontier_config.is_file():
        raise RuntimeError(f"Checked-in model config is missing: {frontier_config}")
    actual_config_hash = sha256_file(frontier_config)
    if actual_config_hash != expected_config_hash:
        raise RuntimeError(
            f"Checked-in model config hash differs from manifest: {frontier_config} "
            f"expected {expected_config_hash}, observed {actual_config_hash}"
        )

    download_files = model.get("download_files")
    if not isinstance(download_files, list) or not download_files:
        raise RuntimeError(f"Manifest has no pinned tokenizer files for {stem}")
    missing_required = sorted(set(REQUIRED_TOKENIZER_FILES) - set(download_files))
    if missing_required:
        raise RuntimeError(f"Manifest lacks required files for {stem}: {', '.join(missing_required)}")

    file_records = model.get("files") or {}
    expected_files = {"config.json": expected_config_hash}
    for filename in download_files:
        if Path(filename).name != filename:
            raise RuntimeError(f"Manifest file name must be a single path component: {filename}")
        record = file_records.get(filename) or {}
        expected_hash = record.get("sha256")
        if record.get("http_status") != 200 or not expected_hash:
            if filename == "special_tokens_map.json" and not record.get("attempts"):
                continue
            raise RuntimeError(f"Pinned upstream file is unavailable in manifest: {stem}/{filename}")
        expected_files[filename] = expected_hash

    return {
        "schema_version": 1,
        "repo_id": model["repo_id"],
        "revision": model["revision"],
        "frontier_config": model["frontier_config"],
        "files": dict(sorted(expected_files.items())),
    }


def verify_model_directory(path: Path, expected: dict[str, Any]) -> None:
    if not path.is_dir():
        raise RuntimeError(f"Prepared model directory is missing: {path}")

    expected_entries = set(expected["files"]) | {"PREPARED_MANIFEST.json"}
    actual_entries = {entry.name for entry in path.iterdir()}
    unexpected_entries = sorted(actual_entries - expected_entries)
    if unexpected_entries:
        raise RuntimeError(
            f"Prepared model directory contains files outside the weight-free manifest: "
            f"{path / unexpected_entries[0]}"
        )

    for filename, expected_hash in expected["files"].items():
        candidate = path / filename
        if not candidate.is_file():
            raise RuntimeError(f"Prepared input file is missing: {candidate}")
        actual_hash = sha256_file(candidate)
        if actual_hash != expected_hash:
            raise RuntimeError(
                f"Prepared input file hash differs from manifest: {candidate} "
                f"expected {expected_hash}, observed {actual_hash}"
            )

    manifest_path = path / "PREPARED_MANIFEST.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"Prepared input manifest is missing: {manifest_path}")
    prepared_manifest = json.loads(manifest_path.read_text())
    for key in ("schema_version", "repo_id", "revision", "frontier_config", "files"):
        if prepared_manifest.get(key) != expected.get(key):
            raise RuntimeError(f"Prepared input manifest differs from source manifest: {manifest_path} ({key})")


def verify_prepared_models(
    prepared_root: Path = PREPARED_ROOT,
    manifest_path: Path = UPSTREAM_MANIFEST,
    repo_root: Path = REPO_ROOT,
) -> dict[str, dict[str, Any]]:
    manifest = read_upstream_manifest(manifest_path)
    prepared: dict[str, dict[str, Any]] = {}
    for stem in MODEL_STEMS:
        model = manifest["models"][stem]
        expected = expected_model_manifest(stem, model, repo_root)
        model_directory = prepared_root / stem
        verify_model_directory(model_directory, expected)
        prepared[stem] = {
            "directory": model_directory,
            "expected": expected,
            "verified_files": list(expected["files"]),
        }
    return prepared
