"""Artifact reading, validation and provenance helpers for structural PD drivers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess


REPO = Path(__file__).resolve().parents[2]


def require(condition: bool, message: str) -> None:
    """Raise ValueError with ``message`` when ``condition`` is false."""
    if not condition:
        raise ValueError(message)


def read_jsonl(path: Path) -> list[dict]:
    """Read non-empty JSON lines from ``path``."""
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def source_identity(driver: Path) -> dict:
    """Return tracked git state and SHA-256 checksum of an explicit driver script."""
    diff = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=REPO)
    return {
        "head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
        ).strip(),
        "tracked_diff_sha256": hashlib.sha256(diff).hexdigest(),
        "driver_sha256": hashlib.sha256(driver.read_bytes()).hexdigest(),
    }
