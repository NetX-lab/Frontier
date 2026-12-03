"""Canonical output paths of profiling tables."""

import os
from pathlib import Path

from frontier.profiling.common.profile_method import profile_method_to_measurement_type


def build_profiling_output_path(
    *,
    output_root: str | os.PathLike[str],
    profiling_type: str,
    hardware: str,
    model_name: str,
    op_name: str,
) -> Path:
    """Build the canonical profiling CSV path.

    Schema:
        data/profiling/vllm/<version>/<type>/<hardware>/<model_name>/<op_name>.csv
    """
    for field_name, field_value in (
        ("profiling_type", profiling_type),
        ("hardware", hardware),
        ("model_name", model_name),
        ("op_name", op_name),
    ):
        if str(field_value).strip() == "":
            raise ValueError(f"{field_name} must be a non-empty string.")

    return (
        Path(output_root)
        / str(profiling_type).strip()
        / str(hardware).strip()
        / str(model_name).strip()
        / f"{str(op_name).strip()}.csv"
    )


def build_profile_method_output_path(
    *,
    output_root: str | os.PathLike[str],
    profiling_type: str,
    hardware: str,
    model_name: str,
    op_name: str,
    profile_method: str,
) -> Path:
    """Build the canonical output path for a profiling method.

    CUDA-event data keeps the primary op filename used by simulator defaults,
    for example `linear_op.csv`. Kernel-only data uses the simulator's
    dedicated `*_kernel_only.csv` input-file convention.
    """
    measurement_type = profile_method_to_measurement_type(profile_method)
    output_op_name = str(op_name).strip()
    if measurement_type.value == "KERNEL_ONLY":
        output_op_name = f"{output_op_name}_kernel_only"
    elif measurement_type.value == "DEVICE_EVENT":
        output_op_name = f"{output_op_name}_device_event"

    return build_profiling_output_path(
        output_root=output_root,
        profiling_type=profiling_type,
        hardware=hardware,
        model_name=model_name,
        op_name=output_op_name,
    )
