"""vLLM versions that Frontier simulates.

Each entry is keyed by the label given to ``--vllm_version``. The label also
names the version's profiling data directory under ``data/profiling/vllm/``.
"""

from dataclasses import dataclass


PROFILING_DATA_ROOT = "data/profiling/vllm"


@dataclass(frozen=True)
class VllmVersion:
    label: str


VLLM_VERSIONS = {
    entry.label: entry
    for entry in (
        VllmVersion(label="v0.10.2"),
    )
}

DEFAULT_VLLM_VERSION = "v0.10.2"


def profiling_data_dir(label: str) -> str:
    """Return the profiling data directory of one vLLM version."""
    return f"{PROFILING_DATA_ROOT}/{label}"
