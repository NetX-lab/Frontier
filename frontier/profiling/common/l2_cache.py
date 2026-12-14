"""Reusable device-local L2 eviction outside profiling observation scopes."""

from functools import lru_cache

import torch


@lru_cache(maxsize=None)
def _l2_buffer(device_index):
    size = torch.cuda.get_device_properties(device_index).L2_cache_size
    if size <= 0:
        raise ValueError("Profiling L2 eviction requires a positive device L2 cache size")
    return torch.empty(2 * size, dtype=torch.uint8, device=device_index)


def l2_cache_eviction():
    """Return an untimed read using one shared buffer per worker device."""
    return _l2_buffer(torch.cuda.current_device()).sum
