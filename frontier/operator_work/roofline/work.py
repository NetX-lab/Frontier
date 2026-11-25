"""Roofline work of one operator call and the time a device needs for it.

The time is the larger of the arithmetic work over the device's peak arithmetic
rate and the bytes moved over its memory bandwidth. It reads no profiling data
and is an ideal estimate of the measured time, never calibration evidence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from frontier.config.precision_type import PrecisionType

if TYPE_CHECKING:
    from frontier.config.device_sku_config import BaseDeviceSKUConfig

_MS_PER_SECOND = 1e3


@dataclass(frozen=True)
class RooflineWork:
    """Arithmetic operations and bytes read and written by one operator call on one rank.

    ``arithmetic_precision`` selects the device's peak arithmetic rate.
    ``launched_kernels`` counts the device kernels the operator's scope
    launches; it matters only when the user sets a kernel launch time.
    """

    arithmetic_operations: float
    bytes_moved: float
    arithmetic_precision: PrecisionType
    launched_kernels: int = 1

    def followed_by(self, other: RooflineWork) -> RooflineWork:
        """Work of a scope that runs ``other`` after this work.

        The scope keeps this work's arithmetic precision, so the matrix
        product that dominates the scope's arithmetic comes first.
        """
        return replace(
            self,
            arithmetic_operations=self.arithmetic_operations + other.arithmetic_operations,
            bytes_moved=self.bytes_moved + other.bytes_moved,
            launched_kernels=self.launched_kernels + other.launched_kernels,
        )


@dataclass(frozen=True)
class RooflineSettings:
    """User-set terms on top of the pure roofline; the defaults leave it unchanged.

    ``compute_efficiency`` and ``memory_efficiency`` are the fractions of the
    peak arithmetic rate and of the memory bandwidth an operator is assumed to
    reach. ``kernel_launch_time_ms`` is added once per launched kernel.
    """

    kernel_launch_time_ms: float = 0.0
    compute_efficiency: float = 1.0
    memory_efficiency: float = 1.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.kernel_launch_time_ms) and self.kernel_launch_time_ms >= 0):
            raise ValueError(
                "kernel_launch_time_ms must be finite and not negative, "
                f"got {self.kernel_launch_time_ms}"
            )
        for name in ("compute_efficiency", "memory_efficiency"):
            efficiency = getattr(self, name)
            if not 0 < efficiency <= 1:
                raise ValueError(f"{name} must be in (0, 1], got {efficiency}")


def roofline_time_ms(
    work: RooflineWork,
    device: BaseDeviceSKUConfig,
    settings: RooflineSettings = RooflineSettings(),
) -> float:
    """Time in milliseconds the device needs for ``work``."""
    arithmetic_seconds = work.arithmetic_operations / (
        device.peak_arithmetic_rate(work.arithmetic_precision) * settings.compute_efficiency
    )
    memory_seconds = work.bytes_moved / (device.memory_bandwidth() * settings.memory_efficiency)
    return (
        max(arithmetic_seconds, memory_seconds) * _MS_PER_SECOND
        + work.launched_kernels * settings.kernel_launch_time_ms
    )
