"""Profile methods, their platform rules, and the measurement type each one exports."""

import enum
import importlib

from frontier.types import MeasurementType


class ProfileMethod(enum.Enum):
    CUDA = "cuda"
    KERNEL_ONLY = "kernel_only"
    CUDA_EVENT = "cuda_event"
    DEVICE_EVENT = "device_event"
    KINETO = "kineto"
    PERF_COUNTER = "perf_counter"
    RECORD_FUNCTION = "record_function"


EXPORTABLE_PROFILE_METHOD_CHOICES = [
    ProfileMethod.CUDA.value,
    ProfileMethod.CUDA_EVENT.value,
    ProfileMethod.DEVICE_EVENT.value,
    ProfileMethod.KERNEL_ONLY.value,
    ProfileMethod.RECORD_FUNCTION.value,
]


def normalize_profile_method(profile_method: str) -> str:
    normalized = str(profile_method).strip().lower()
    if normalized in {ProfileMethod.CUDA.value, ProfileMethod.CUDA_EVENT.value}:
        return ProfileMethod.CUDA_EVENT.value
    if normalized in {
        ProfileMethod.KERNEL_ONLY.value,
        ProfileMethod.RECORD_FUNCTION.value,
    }:
        return ProfileMethod.RECORD_FUNCTION.value
    if normalized == ProfileMethod.DEVICE_EVENT.value:
        return ProfileMethod.DEVICE_EVENT.value
    return normalized


def profile_method_to_measurement_type(profile_method: str) -> MeasurementType:
    normalized = normalize_profile_method(profile_method)
    if normalized == ProfileMethod.CUDA_EVENT.value:
        return MeasurementType.CUDA_EVENT
    if normalized == ProfileMethod.RECORD_FUNCTION.value:
        return MeasurementType.KERNEL_ONLY
    if normalized == ProfileMethod.DEVICE_EVENT.value:
        return MeasurementType.DEVICE_EVENT
    raise ValueError(
        "Only cuda_event, device_event, and record_function profiling methods can be exported "
        "to predictor-training CSVs (aliases: cuda and kernel_only). "
        f"Got profile_method={profile_method!r}."
    )


def validate_profile_method_platform(
    profile_method: str,
    gpu_platform: str,
) -> None:
    """Reject event methods that do not match the selected GPU platform."""

    method = normalize_profile_method(profile_method)
    platform = str(gpu_platform).strip().lower()
    if method == ProfileMethod.CUDA_EVENT.value and platform == "rocm":
        raise ValueError("ROCm profiling requires profile_method=device_event")
    if method == ProfileMethod.DEVICE_EVENT.value and platform == "cuda":
        raise ValueError("CUDA profiling requires profile_method=cuda_event")
    if platform not in {"cuda", "rocm", "cpu"}:
        raise ValueError(f"Unsupported gpu_platform={gpu_platform!r}")


def require_profiling_dependencies(
    module_name: str,
    dependencies: tuple[str, ...],
) -> None:
    """Fail fast when GPU profiling dependencies are missing."""
    missing = []
    for dependency in dependencies:
        try:
            importlib.import_module(dependency)
        except ImportError:
            missing.append(dependency)

    if not missing:
        return

    readable_module = str(module_name).strip() or "GPU"
    missing_text = ", ".join(missing)
    raise ImportError(
        f"{readable_module.capitalize()} profiling requires missing dependencies: {missing_text}. "
        "Install the dedicated profiling environment with "
        "`conda env create -f environment_profiling.yml` and "
        "`conda activate frontier-profiling`, or run the profiling command from an "
        "existing environment with vllm and flashinfer already configured. "
        "The minimal `environment.yml` intentionally excludes these GPU profiling packages."
    )
