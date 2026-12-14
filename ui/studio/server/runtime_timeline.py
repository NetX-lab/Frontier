"""Reader for Frontier incremental runtime_timeline.jsonl files (live and persisted)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_runtime_timeline(
    jsonl_path: Path | None,
    *,
    after_index: int = 0,
) -> dict[str, Any]:
    """Read incremental runtime timeline samples from a JSONL file.

    Tolerates incomplete trailing lines while a live simulation is actively
    appending to the file.
    """
    if jsonl_path is None or not jsonl_path.is_file():
        return {
            "available": False,
            "has_scheduler_state": False,
            "meta": None,
            "samples": [],
            "next_index": max(0, int(after_index)),
        }

    meta: dict[str, Any] | None = None
    samples: list[dict[str, Any]] = []
    total_samples = 0
    start_idx = max(0, int(after_index))

    try:
        raw_text = jsonl_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {
            "available": False,
            "has_scheduler_state": False,
            "meta": None,
            "samples": [],
            "next_index": start_idx,
        }

    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            # Ignore a partial trailing line currently being written
            continue
        if not isinstance(obj, dict):
            continue
        rec_type = obj.get("type")
        if rec_type == "meta":
            meta = obj
        elif rec_type == "sample":
            idx = int(obj.get("index", total_samples))
            total_samples = max(total_samples + 1, idx + 1)
            if idx >= start_idx:
                samples.append(obj)

    return {
        "available": meta is not None or total_samples > 0,
        "has_scheduler_state": meta is not None or total_samples > 0,
        "meta": meta,
        "samples": samples,
        "next_index": total_samples,
    }


def read_run_runtime_timeline(run_dir: Path, *, after_index: int = 0) -> dict[str, Any]:
    """Read the persisted runtime timeline for a completed run directory."""
    jsonl_path = Path(run_dir) / "runtime_timeline.jsonl"
    if jsonl_path.is_file():
        return read_runtime_timeline(jsonl_path, after_index=after_index)
    return {
        "available": False,
        "has_scheduler_state": False,
        "meta": None,
        "samples": [],
        "next_index": 0,
    }
