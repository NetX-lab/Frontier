"""Native admission for CPU fixtures that replace the measured vLLM runtime."""

import sys
from types import ModuleType

from frontier.config.vllm_versions import DEFAULT_VLLM_VERSION, VLLM_VERSIONS


def matching_vllm(monkeypatch, label=DEFAULT_VLLM_VERSION):
    module = sys.modules.get("vllm")
    if module is None:
        module = ModuleType("vllm")
        monkeypatch.setitem(sys.modules, "vllm", module)
    monkeypatch.setattr(module, "__version__", VLLM_VERSIONS[label].installed_version, raising=False)
    return module
