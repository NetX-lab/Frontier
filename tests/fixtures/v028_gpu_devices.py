"""GPU platform and Frontier settings shared by vLLM v0.28 campaigns."""

from __future__ import annotations

import shlex


GPU_DEVICES: dict[str, dict[str, str]] = {
    "h200": {
        "platform_tag": "H200",
        "charged_group": "step_main",
        "gpu_name_substring": "H200",
        "artifact_root": "/mnt/codesign-exp/ycfeng/frontier_v028_h200",
        "frontier_device": "h200",
        "network_device": "h200_dgx",
        "experiment_id_prefix": "frontier-v028-h200",
        "cuda_compat_path": "/usr/local/cuda-13.0/compat",
    },
    "h800": {
        "platform_tag": "H800",
        "charged_group": "codesign",
        "gpu_name_substring": "H800",
        "artifact_root": "/mnt/codesign-exp/ycfeng/frontier_v028_h800",
        "frontier_device": "h800",
        "network_device": "h800_dgx",
        "experiment_id_prefix": "frontier-v028-h800",
        "cuda_compat_path": "",
    },
}

DEVICE_ENV = "FRONTIER_V028_DEVICE"
SUPPORTED_GPU_DEVICES = tuple(GPU_DEVICES)


def get_gpu_device(device: str | None) -> dict[str, str]:
    if device is None or not device.strip():
        allowed = ", ".join(SUPPORTED_GPU_DEVICES)
        raise ValueError(f"GPU device is required; choose one of: {allowed}")
    try:
        return GPU_DEVICES[device]
    except KeyError as error:
        allowed = ", ".join(SUPPORTED_GPU_DEVICES)
        raise ValueError(f"Unknown GPU device {device!r}; choose one of: {allowed}") from error


def gpu_device_for_name(gpu_name: str) -> dict[str, str]:
    matches = [
        device
        for device in GPU_DEVICES.values()
        if device["gpu_name_substring"] in gpu_name
    ]
    if len(matches) != 1:
        supported_names = ", ".join(
            device["gpu_name_substring"] for device in GPU_DEVICES.values()
        )
        raise ValueError(
            f"Observed GPU name {gpu_name!r} does not match one supported device; "
            f"expected one of: {supported_names}"
        )
    return matches[0]


def experiment_id(device: str, task: str) -> str:
    return f"{get_gpu_device(device)['experiment_id_prefix']}-{task}"


def cuda_compat_export(device: str) -> str:
    """Set the image's driver library precedence before the worker starts."""
    directory = get_gpu_device(device)["cuda_compat_path"]
    if not directory:
        return ""
    return f'export LD_LIBRARY_PATH={shlex.quote(directory)}"${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"; '
