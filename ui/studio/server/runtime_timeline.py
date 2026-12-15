"""Read live and persisted Frontier runtime timelines."""

from __future__ import annotations

import json
from pathlib import Path
from threading import Lock
from typing import Any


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

    def __init__(self, path: Path):
        self.path = path
        self._lock = Lock()
        self._meta = None
        self._offsets: list[int] = []
        self._end = 0

    def read(self, *, after_index: int = 0, limit: int | None = None) -> dict[str, Any]:
        start = max(0, after_index)
        samples = []
        try:
            with self._lock, self.path.open("rb") as stream:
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
                        if not isinstance(index, int) or index < 0:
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
    jsonl_path: Path | None, *, after_index: int = 0
) -> dict[str, Any]:
    if jsonl_path is None:
        return empty_runtime_timeline(after_index=after_index)
    return RuntimeTimelineReader(jsonl_path).read(after_index=after_index)


def read_run_runtime_timeline(run_dir: Path, *, after_index: int = 0) -> dict[str, Any]:
    return read_runtime_timeline(run_dir / "runtime_timeline.jsonl", after_index=after_index)
