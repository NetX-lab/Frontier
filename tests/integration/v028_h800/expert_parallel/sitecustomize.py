"""Install the routing observer only when the diagnostic worker opts in."""

from __future__ import annotations

import os
from pathlib import Path
import time


_output = os.environ.get("FRONTIER_EXPERT_ROUTING_OUTPUT")
if _output:
    try:
        from routing import install_vllm_observer

        install_vllm_observer(_output)
    except Exception as _error:
        try:
            output_dir = Path(_output)
            output_dir.mkdir(parents=True, exist_ok=True)
            with (output_dir / "observer_error_startup.jsonl").open("a", encoding="utf-8") as _stream:
                _stream.write(
                    __import__("json").dumps({
                        "time_ns": time.monotonic_ns(),
                        "error": f"{type(_error).__name__}: {_error}",
                    }) + "\n"
                )
        except Exception:
            pass
