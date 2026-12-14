"""Install the Ticket 01 vLLM worker-object probe in native server processes."""

from __future__ import annotations

import traceback

try:
    from vllm_worker_probe import install_worker_probe

    if install_worker_probe():
        print("T01_VLLM_WORKER_PROBE_HOOK_READY", flush=True)
except Exception:
    print(
        "T01_VLLM_WORKER_PROBE_HOOK_ERROR " + traceback.format_exc().replace("\n", " | "),
        flush=True,
    )
