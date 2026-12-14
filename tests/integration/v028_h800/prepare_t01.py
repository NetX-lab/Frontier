#!/usr/bin/env python3
"""Prepare Ticket 01's weight-free model directories on the CPU host."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Callable

from prepared_inputs import (
    MODEL_STEMS,
    PREPARED_ROOT,
    REPO_ROOT,
    UPSTREAM_MANIFEST,
    expected_model_manifest,
    read_upstream_manifest,
    sha256_file,
    verify_model_directory,
    verify_prepared_models,
)


CURL_TIMEOUT_SECONDS = 300


def mirror_urls(source_url: str, mirror_preference: list[str]) -> list[str]:
    for source_mirror in mirror_preference:
        if source_url.startswith(source_mirror.rstrip("/")):
            suffix = source_url[len(source_mirror.rstrip("/")):]
            return [mirror.rstrip("/") + suffix for mirror in mirror_preference]
    raise RuntimeError(f"Pinned source URL does not use a manifest mirror: {source_url}")


def curl_environment() -> dict[str, str]:
    environment = os.environ.copy()
    for name in tuple(environment):
        if name.lower() in {"http_proxy", "https_proxy", "all_proxy"}:
            environment.pop(name, None)
    return environment


def fetch_pinned_file(url: str, destination: Path, expected_hash: str) -> None:
    command = [
        "curl",
        "--noproxy",
        "*",
        "--fail",
        "--location",
        "--silent",
        "--show-error",
        "--max-time",
        str(CURL_TIMEOUT_SECONDS),
        "--output",
        str(destination),
        url,
    ]
    result = subprocess.run(
        command,
        text=True,
        capture_output=True,
        check=False,
        env=curl_environment(),
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"curl failed for {url} with exit {result.returncode}: {result.stderr.strip()}"
        )
    actual_hash = sha256_file(destination)
    if actual_hash != expected_hash:
        raise RuntimeError(
            f"SHA-256 mismatch for {url}: expected {expected_hash}, observed {actual_hash}"
        )


def fetch_from_manifest_mirrors(
    model: dict[str, Any],
    filename: str,
    destination: Path,
    manifest: dict[str, Any],
    fetch_file: Callable[[str, Path, str], None] = fetch_pinned_file,
) -> str:
    record = model["files"][filename]
    expected_hash = record["sha256"]
    source = record.get("source") or {}
    source_url = source.get("url") or record.get("url")
    if not source_url:
        raise RuntimeError(f"Manifest has no pinned source URL for {filename}")

    failures = []
    for url in mirror_urls(source_url, manifest["mirror_preference"]):
        attempt_path = destination.with_name(destination.name + f".attempt-{len(failures)}")
        try:
            fetch_file(url, attempt_path, expected_hash)
            os.replace(attempt_path, destination)
            return url
        except Exception as exc:
            failures.append(f"{url}: {type(exc).__name__}: {exc}")
            attempt_path.unlink(missing_ok=True)
    raise RuntimeError(f"Unable to prepare {filename}; mirror attempts failed: {'; '.join(failures)}")


def prepare_model(
    stem: str,
    model: dict[str, Any],
    upstream_manifest: dict[str, Any],
    output_root: Path = PREPARED_ROOT,
    repo_root: Path = REPO_ROOT,
    fetch_file: Callable[[str, Path, str], None] = fetch_pinned_file,
) -> Path:
    expected = expected_model_manifest(stem, model, repo_root)
    final_path = output_root / stem
    if final_path.exists():
        verify_model_directory(final_path, expected)
        return final_path

    output_root.mkdir(parents=True, exist_ok=True)
    temporary_path = Path(tempfile.mkdtemp(prefix=f".{stem}.tmp-", dir=output_root))
    try:
        shutil.copyfile(repo_root / model["frontier_config"], temporary_path / "config.json")
        sources = {}
        for filename in model["download_files"]:
            sources[filename] = fetch_from_manifest_mirrors(
                model,
                filename,
                temporary_path / filename,
                upstream_manifest,
                fetch_file,
            )
        write_manifest = {
            **expected,
            "sources": dict(sorted(sources.items())),
        }
        (temporary_path / "PREPARED_MANIFEST.json").write_text(
            json.dumps(write_manifest, indent=2, ensure_ascii=False) + "\n"
        )
        verify_model_directory(temporary_path, expected)
        os.rename(temporary_path, final_path)
        return final_path
    finally:
        if temporary_path.exists():
            shutil.rmtree(temporary_path)


def prepare_all(
    output_root: Path = PREPARED_ROOT,
    manifest_path: Path = UPSTREAM_MANIFEST,
    repo_root: Path = REPO_ROOT,
    fetch_file: Callable[[str, Path, str], None] = fetch_pinned_file,
) -> dict[str, Path]:
    manifest = read_upstream_manifest(manifest_path)
    prepared = {
        stem: prepare_model(
            stem,
            manifest["models"][stem],
            manifest,
            output_root,
            repo_root,
            fetch_file,
        )
        for stem in MODEL_STEMS
    }
    verify_prepared_models(output_root, manifest_path, repo_root)
    return prepared


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--manifest", type=Path, default=UPSTREAM_MANIFEST)
    parser.add_argument("--output-root", type=Path, default=PREPARED_ROOT)
    args = parser.parse_args(argv)
    prepared = prepare_all(args.output_root.resolve(), args.manifest.resolve(), args.repo_root.resolve())
    print(json.dumps({stem: str(path) for stem, path in prepared.items()}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"T01 CPU preparation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
