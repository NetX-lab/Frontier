"""Read live and persisted Frontier runtime timelines."""

from __future__ import annotations

import json
from pathlib import Path
from threading import Lock
from typing import Any

from ui.studio.server.path_safety import resolve_contained_file


def empty_runtime_timeline(*, after_index: int = 0) -> dict[str, Any]:
    return {
        "available": False,
        "has_scheduler_state": False,
        "meta": None,
        "samples": [],
        "next_index": max(0, after_index),
    }


class RuntimeTimelineReader:
    """Index complete records in one job's append-only JSONL file.

    Polling and SSE share offsets, not payloads. A new client can replay
    history without moving another client's cursor or retaining samples.
    """

    def __init__(self, path: Path, *, allowed_root: Path | None = None):
        self.path = Path(path)
        self.allowed_root = Path(allowed_root).resolve() if allowed_root is not None else None
        self._lock = Lock()
        self._meta = None
        self._offsets: list[int] = []
        self._end = 0

    def _safe_path(self) -> Path | None:
        if self.allowed_root is not None:
            return resolve_contained_file(self.path, self.allowed_root)
        try:
            resolved = self.path.resolve()
            return resolved if resolved.is_file() else None
        except OSError:
            return None

    def read(self, *, after_index: int = 0, limit: int | None = None) -> dict[str, Any]:
        start = max(0, after_index)
        samples = []
        target = self._safe_path()
        if target is None:
            return empty_runtime_timeline(after_index=start)
        try:
            with self._lock, target.open("rb") as stream:
                stream.seek(self._offsets[start] if start < len(self._offsets) else self._end)
                while limit is None or len(samples) < limit:
                    offset = stream.tell()
                    line = stream.readline()
                    if not line.endswith(b"\n"):
                        # Leave the cursor before any partially written record.
                        break
                    self._end = max(self._end, stream.tell())
                    try:
                        row = json.loads(line)
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        continue
                    if not isinstance(row, dict):
                        continue
                    if row.get("type") == "meta":
                        self._meta = row
                    elif row.get("type") == "sample":
                        index = row.get("index")
                        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
                            continue
                        if index == len(self._offsets):
                            self._offsets.append(offset)
                        if index >= start:
                            samples.append(row)

                available = self._meta is not None or bool(self._offsets)
                return {
                    "available": available,
                    "has_scheduler_state": available,
                    "meta": self._meta,
                    "samples": samples,
                    "next_index": samples[-1]["index"] + 1 if samples else len(self._offsets),
                }
        except OSError:
            return empty_runtime_timeline(after_index=start)


def read_runtime_timeline(
    jsonl_path: Path | None,
    *,
    allowed_root: Path | None = None,
    after_index: int = 0,
) -> dict[str, Any]:
    if jsonl_path is None:
        return empty_runtime_timeline(after_index=after_index)
    return RuntimeTimelineReader(jsonl_path, allowed_root=allowed_root).read(
        after_index=after_index
    )


def read_run_runtime_timeline(
    run_dir: Path,
    *,
    outputs_dir: Path | None = None,
    after_index: int = 0,
) -> dict[str, Any]:
    root = Path(outputs_dir).resolve() if outputs_dir is not None else Path(run_dir).resolve()
    safe_path = resolve_contained_file(Path(run_dir) / "runtime_timeline.jsonl", root)
    if safe_path is None:
        return empty_runtime_timeline(after_index=after_index)
    return read_runtime_timeline(safe_path, allowed_root=root, after_index=after_index)
