"""Calibration presets for simulator timing alignment across vLLM versions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping


@dataclass(frozen=True)
class CalibrationPreset:
    """Version-scoped calibration parameters applied by simulator backends."""

    label: str
    #: Multiplier per collective, keyed ``<role>_<domain>_<operation>``.
    collective_scaling_factors: Mapping[str, float]


CALIBRATION_PRESETS: Dict[str, CalibrationPreset] = {
    entry.label: entry
    for entry in (
        CalibrationPreset(
            label="v0.10.2",
            collective_scaling_factors={},
        ),
        CalibrationPreset(
            label="v0.28.0",
            collective_scaling_factors={},
        ),
        CalibrationPreset(
            label="step-5-preview",
            collective_scaling_factors={"decode_dp_allgather": 1.05},
        ),
    )
}


def calibration_preset(label: str) -> CalibrationPreset:
    """Return the calibration preset declared for one simulated vLLM version."""
    if label not in CALIBRATION_PRESETS:
        raise ValueError(
            f"vllm_version={label!r} is not a known version; "
            f"known versions: {', '.join(CALIBRATION_PRESETS)}."
        )
    return CALIBRATION_PRESETS[label]


def collective_scaling_preset(label: str) -> Dict[str, float]:
    """Return a copy of the collective scaling factors for ``label``."""
    return dict(calibration_preset(label).collective_scaling_factors)
