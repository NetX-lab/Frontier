"""Pure-CPU canonical serialization helpers shared by provenance and caching."""

from __future__ import annotations

import json
from typing import Any


def canonical_json(value: Any) -> str:
    """Serialize ``value`` deterministically with sorted keys and compact separators."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


__all__ = ["canonical_json"]
