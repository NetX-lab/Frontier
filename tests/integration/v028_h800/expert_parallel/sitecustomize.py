"""Register the diagnostic routing hook without importing Torch or vLLM."""

import os

_output = os.environ.get("FRONTIER_EXPERT_ROUTING_OUTPUT")
if _output:
    from routing import install_lazy_observer

    install_lazy_observer(_output)
