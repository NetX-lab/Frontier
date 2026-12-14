"""Runtime identity columns carried by every measured profiling table.

Each measured row records which software stack, model configuration, device,
parallel layout, and execution mode produced it, so a consumer can reject a
table measured under a different runtime instead of silently mixing timings.

The identity has two parts:

* ``RuntimeIdentity`` holds the table-wide facts. ``collect_runtime_versions``
  reads the installed package versions on the measuring worker.
* Per-row facts that vary inside one table, such as the physical scope of a
  measured operator or the kernel class that executed it, stay ordinary row
  columns written by each producer. The compute dtype stays in the existing
  ``profiling_precision`` column.

Weights in these producers are always randomly initialized device tensors, so
``weight_source`` is fixed to ``dummy``; a producer that loads checkpoint
weights must not use this module unchanged.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from frontier.measurement_contracts.runtime_identity import canonical_json

WEIGHT_SOURCE_DUMMY = "dummy"
PLACEHOLDER_REVISION_WORDS: frozenset[str] = frozenset({
    "tbd",
    "unknown",
    "placeholder",
    "todo",
    "unset",
    "changeme",
    "none",
    "null",
    "n/a",
    "na",
})


def validate_source_revision_token(
    value: Any,
    *,
    flag_name: str = "--source_revision",
) -> str:
    """Reject empty strings and placeholder tokens for source/config revisions."""
    if not isinstance(value, str):
        raise ValueError(f"{flag_name} must be a non-empty string, got {type(value).__name__}")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{flag_name} must not be empty")
    if stripped.startswith("<") or stripped.endswith(">") or "<" in stripped or ">" in stripped:
        raise ValueError(
            f"{flag_name} received unreplaced placeholder token {value!r}; pass an actual revision"
        )
    if stripped.lower() in PLACEHOLDER_REVISION_WORDS:
        raise ValueError(
            f"{flag_name} received placeholder value {value!r}; pass an actual revision"
        )
    return stripped

# Distributions whose versions decide kernel selection on the worker.
RUNTIME_DISTRIBUTIONS: tuple[str, ...] = (
    "vllm",
    "torch",
    "flashinfer",
    "deep_gemm",
    "triton",
    "aiter",
)

# Canonical key -> (PyPI distribution names, import module name, alias output keys).
_PACKAGE_PROBE_SPECS: Mapping[str, tuple[tuple[str, ...], str, tuple[str, ...]]] = {
    "vllm": (("vllm",), "vllm", ()),
    "torch": (("torch",), "torch", ()),
    "flashinfer": (("flashinfer-python", "flashinfer"), "flashinfer", ("flashinfer-python",)),
    "flashinfer-python": (("flashinfer-python", "flashinfer"), "flashinfer", ("flashinfer",)),
    "deep_gemm": (("deep_gemm", "deep-gemm"), "deep_gemm", ("deep-gemm",)),
    "deep-gemm": (("deep-gemm", "deep_gemm"), "deep_gemm", ("deep_gemm",)),
    "triton": (("triton",), "triton", ()),
    "aiter": (("amd-aiter", "aiter"), "aiter", ("amd-aiter",)),
    "amd-aiter": (("amd-aiter", "aiter"), "aiter", ("aiter",)),
}

IDENTITY_COLUMNS: tuple[str, ...] = (
    "runtime_fingerprint",
    "runtime_versions",
    "source_revision",
    "model_config_revision",
    "model_config_sha256",
    "weight_source",
    "device_name",
    "device_capability",
    "schema_version",
    "quant_signature",
    "parallel_groups",
    "graph_mode",
)


def _probe_optional_import(module_name: str) -> tuple[bool, Any]:
    """Return ``(blocked, module_or_None)`` without failing when absent."""
    if module_name in sys.modules:
        existing = sys.modules[module_name]
        if existing is None:
            return True, None
        return False, existing
    try:
        spec = importlib.util.find_spec(module_name)
    except (ImportError, ValueError):
        return True, None
    if spec is None:
        return False, None
    try:
        return False, importlib.import_module(module_name)
    except ImportError:
        return False, None


def _module_version(name: str) -> str | None:
    dist_names, import_name, _ = _PACKAGE_PROBE_SPECS.get(
        name, ((name, name.replace("_", "-")), name.replace("-", "_"), ())
    )
    if import_name in sys.modules:
        mod = sys.modules[import_name]
        if mod is None:
            return None
        # Synthetic test mocks injected via sys.modules take precedence over site metadata.
        if getattr(mod, "__spec__", None) is None and getattr(mod, "__file__", None) is None:
            version = getattr(mod, "__version__", None)
            if version is not None:
                return str(version)
    else:
        try:
            importlib.util.find_spec(import_name)
        except ModuleNotFoundError:
            return None
        except ValueError:
            pass

    for dist_name in dist_names:
        try:
            return str(importlib.metadata.version(dist_name))
        except importlib.metadata.PackageNotFoundError:
            continue

    blocked, module = _probe_optional_import(import_name)
    if blocked or module is None:
        return None
    return str(getattr(module, "__version__", "unversioned"))


def collect_runtime_versions(
    distributions: Iterable[str] = RUNTIME_DISTRIBUTIONS,
) -> dict[str, str | None]:
    """Return installed versions; an absent package is recorded as ``None``.

    Safe on CPU-only workers (e.g. Sarathi) where ``torch`` is not installed.
    """
    requested = tuple(distributions)
    versions: dict[str, str | None] = {}
    for name in requested:
        version = _module_version(name)
        versions[name] = version
        if requested == RUNTIME_DISTRIBUTIONS:
            for alias in _PACKAGE_PROBE_SPECS.get(name, ((), "", ()))[2]:
                versions.setdefault(alias, version)

    blocked, torch_module = _probe_optional_import("torch")
    if blocked or torch_module is None:
        versions["torch_cuda"] = None
        versions["torch_hip"] = None
    else:
        torch_version = getattr(torch_module, "version", None)
        versions["torch_cuda"] = getattr(torch_version, "cuda", None)
        versions["torch_hip"] = getattr(torch_version, "hip", None)
    return versions


def collect_device_uuid(torch_module: Any = None, device: int | None = None) -> str | None:
    """Return the active device UUID string when exposed by PyTorch/ROCm, else ``None``."""
    if torch_module is None:
        blocked, torch_module = _probe_optional_import("torch")
        if blocked or torch_module is None:
            return None
    cuda = getattr(torch_module, "cuda", None)
    if cuda is None:
        return None
    is_available = getattr(cuda, "is_available", None)
    if callable(is_available) and not is_available():
        return None
    try:
        idx = cuda.current_device() if device is None else device
        get_props = getattr(cuda, "get_device_properties", None)
        if not callable(get_props):
            return None
        props = get_props(idx)
        uuid = getattr(props, "uuid", None)
        if uuid is not None and str(uuid).strip():
            return str(uuid)
    except Exception:
        return None
    return None


def collect_device_identity() -> tuple[str, str]:
    """Return the current CUDA/HIP device name and capability tag."""

    torch_module = importlib.import_module("torch")
    device = torch_module.cuda.current_device()
    name = torch_module.cuda.get_device_name(device)
    if getattr(getattr(torch_module, "version", None), "hip", None):
        get_props = getattr(torch_module.cuda, "get_device_properties", None)
        if callable(get_props):
            props = get_props(device)
            gcn_arch = getattr(props, "gcnArchName", None)
            if isinstance(gcn_arch, str) and gcn_arch.strip():
                return name, gcn_arch.split(":", 1)[0]
    major, minor = torch_module.cuda.get_device_capability(device)
    return name, f"sm{major}{minor}"


def collect_driver_version() -> str:
    """Read the NVIDIA driver version on the measuring worker."""
    import pynvml

    pynvml.nvmlInit()
    try:
        return pynvml.nvmlSystemGetDriverVersion()
    finally:
        pynvml.nvmlShutdown()


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def step5_measurement_columns() -> dict[str, str]:
    """Return the measurement identity every Step compute row carries.

    The Step predictor requires a single evidence kind among the models of one
    role and measurement family.
    """
    torch_module = importlib.import_module("torch")
    version = importlib.metadata.version
    return {
        "evidence_kind": "native_measurement",
        "runtime_stack_signature": ";".join((
            f"vllm={version('vllm')}",
            f"torch={torch_module.__version__}", f"cuda={torch_module.version.cuda}",
            f"triton={version('triton')}", f"flashinfer={version('flashinfer-python')}",
        )),
    }


@dataclass(frozen=True)
class RuntimeIdentity:
    """Table-wide runtime facts written as identical columns on every row."""

    runtime_versions: Mapping[str, str | None]
    source_revision: str
    model_config_revision: str
    model_config_sha256: str
    device_name: str
    device_capability: str
    schema_version: str
    quant_signature: str
    parallel_groups: Mapping[str, int]
    graph_mode: str

    def __post_init__(self) -> None:
        for name in (
            "source_revision",
            "model_config_revision",
            "model_config_sha256",
            "device_name",
            "device_capability",
            "schema_version",
            "quant_signature",
            "graph_mode",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"RuntimeIdentity.{name} must be a non-empty string")
        validate_source_revision_token(self.source_revision, flag_name="RuntimeIdentity.source_revision")
        for group, size in self.parallel_groups.items():
            if type(size) is not int or size <= 0:
                raise ValueError(
                    f"parallel group {group!r} must have a positive int size, got {size!r}"
                )

    @property
    def fingerprint(self) -> str:
        """Hash of the facts that select kernels on the measuring worker."""

        payload = {
            "runtime_versions": dict(self.runtime_versions),
            "source_revision": self.source_revision,
            "device_name": self.device_name,
            "device_capability": self.device_capability,
            "graph_mode": self.graph_mode,
        }
        return hashlib.sha256(canonical_json(payload).encode()).hexdigest()[:16]

    def columns(self) -> dict[str, str]:
        columns = {
            "runtime_fingerprint": self.fingerprint,
            "runtime_versions": canonical_json(dict(self.runtime_versions)),
            "source_revision": self.source_revision,
            "model_config_revision": self.model_config_revision,
            "model_config_sha256": self.model_config_sha256,
            "weight_source": WEIGHT_SOURCE_DUMMY,
            "device_name": self.device_name,
            "device_capability": self.device_capability,
            "schema_version": self.schema_version,
            "quant_signature": self.quant_signature,
            "parallel_groups": canonical_json(dict(self.parallel_groups)),
            "graph_mode": self.graph_mode,
        }
        return columns

    def to_json(self) -> dict[str, Any]:
        return {**self.columns(), "parallel_groups": dict(self.parallel_groups)}


def model_config_json_path(model_name: str) -> Path:
    """Return the checked-in JSON config ``ModelConfig.from_model_name`` loads."""

    path = Path("data", "config", "models", f"{model_name.replace('/', '__')}.json")
    if not path.is_file():
        raise ValueError(
            f"runtime identity needs the JSON model config of {model_name!r} at {path}"
        )
    return path


def measure_runtime_identity(
    *,
    model_name: str,
    source_revision: str,
    model_config_revision: str,
    schema_version: str,
    quant_signature: str,
    parallel_groups: Mapping[str, int],
    graph_mode: str,
) -> RuntimeIdentity:
    """Collect the identity of a table measured on the current CUDA device."""

    device_name, device_capability = collect_device_identity()
    return RuntimeIdentity(
        runtime_versions=collect_runtime_versions(),
        source_revision=source_revision,
        model_config_revision=model_config_revision,
        model_config_sha256=file_sha256(model_config_json_path(model_name)),
        device_name=device_name,
        device_capability=device_capability,
        schema_version=schema_version,
        quant_signature=quant_signature,
        parallel_groups=parallel_groups,
        graph_mode=graph_mode,
    )


def attach_identity_columns(
    rows: Iterable[dict[str, Any]], identity: RuntimeIdentity
) -> list[dict[str, Any]]:
    """Add identity columns to each row; a conflicting existing value is an error."""

    columns = identity.columns()
    attached: list[dict[str, Any]] = []
    for row in rows:
        for name, value in columns.items():
            existing = row.get(name)
            if existing not in (None, "") and str(existing) != value:
                raise ValueError(
                    f"Row already carries {name}={existing!r}; identity requires {value!r}"
                )
        attached.append({**row, **columns})
    return attached


__all__ = [
    "IDENTITY_COLUMNS",
    "PLACEHOLDER_REVISION_WORDS",
    "RUNTIME_DISTRIBUTIONS",
    "RuntimeIdentity",
    "WEIGHT_SOURCE_DUMMY",
    "attach_identity_columns",
    "canonical_json",
    "collect_device_identity",
    "collect_device_uuid",
    "collect_driver_version",
    "collect_runtime_versions",
    "file_sha256",
    "measure_runtime_identity",
    "model_config_json_path",
    "step5_measurement_columns",
    "validate_source_revision_token",
]
