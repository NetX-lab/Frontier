"""vLLM versions that Frontier simulates.

Each entry is keyed by the label given to ``--vllm_version``. The label also
names the version's profiling data directory under ``data/profiling/vllm/``.

An entry holds three kinds of content:

- ``variants`` names the behavior the version uses for one component. The
  component reads its own variant name and looks the implementation up in its
  own registry; no component compares the version label. A variant appears
  here once a component reads it, and a version without an implementation of
  that component leaves the key out.
- ``settings`` holds the values a deployment setting may take under the
  version, and the value it takes where the setting's component is active and
  the run gives none.
- ``collective_scaling_factors`` holds the factors that multiply the predicted
  time of the version's collectives where the run gives no table of its own
  (``BaseCCBackendConfig.collective_scaling_factors``).

The attention-family settings (``attention_backend``, ``kv_cache_dtype``,
``indexer_kv_cache_dtype``) are not here: their defaults come from the model
registry.
"""

from dataclasses import dataclass
from typing import Mapping, Optional, Tuple, TypeVar


PROFILING_DATA_ROOT = "data/profiling/vllm"

Implementation = TypeVar("Implementation")


@dataclass(frozen=True)
class VersionSetting:
    """What one deployment setting may hold under one version.

    ``default`` is the value an unset setting takes where its component is
    active. For a setting whose field default already is the version's value,
    it repeats that default.
    """

    default: Optional[str]
    allowed: Tuple[Optional[str], ...]


@dataclass(frozen=True)
class VllmVersion:
    """One vLLM release or fork that Frontier simulates."""

    label: str
    #: Expected ``vllm.__version__`` of a native profiling run or native run.
    installed_version: str
    variants: Mapping[str, str]
    settings: Mapping[str, VersionSetting]
    #: Factor of a collective's predicted time, keyed ``<role>_<domain>_<operation>``.
    collective_scaling_factors: Mapping[str, float]


#: vLLM v0.28.0 admits the NIXL connector, the sequence-parallel MoE
#: all-to-all form and the FULL_AND_PIECEWISE capture mode. The Step-5 preview
#: image is a fork of that line and admits the same settings.
_V0_28_0_SETTINGS = {
    "decode_cuda_graph_mode": VersionSetting(
        default="full_and_piecewise",
        allowed=("none", "full_decode_only", "piecewise", "full_and_piecewise"),
    ),
    "kv_connector": VersionSetting(default="none", allowed=("none", "p2p_nccl", "nixl")),
    "moe_all2all_backend": VersionSetting(
        default=None, allowed=(None, "allgather_reducescatter"),
    ),
}


VLLM_VERSIONS = {
    entry.label: entry
    for entry in (
        VllmVersion(
            label="v0.10.2",
            installed_version="0.10.2",
            variants={
                "dp_placement": "weighted_waiting",
                "cudagraph_capture_sizes": "explicit_only",
                "dp_finish_check": "every_32_steps",
            },
            settings={
                "decode_cuda_graph_mode": VersionSetting(
                    default="none", allowed=("none", "full_decode_only", "piecewise"),
                ),
                "kv_connector": VersionSetting(default="none", allowed=("none", "p2p_nccl")),
                "moe_all2all_backend": VersionSetting(default=None, allowed=(None,)),
            },
            collective_scaling_factors={},
        ),
        VllmVersion(
            label="v0.28.0",
            installed_version="0.28.0",
            variants={
                "dp_placement": "inflight_floor",
                "nixl_read_completion": "engine_step",
                "cudagraph_capture_sizes": "token_grid",
                "dp_finish_check": "every_32_steps",
            },
            settings=_V0_28_0_SETTINGS,
            collective_scaling_factors={},
        ),
        VllmVersion(
            label="step-5-preview",
            installed_version="0.1.dev22912+g8224bb82f",
            variants={
                "dp_placement": "inflight_floor",
                "nixl_read_completion": "engine_step",
                "cudagraph_capture_sizes": "token_grid_and_decode_widths",
                "dp_finish_check": "first_step_then_every_16_steps",
            },
            settings=_V0_28_0_SETTINGS,
            # Rare long stalls and queue waits that a collective's price omits.
            # Measured decode traces at attention DP 2 and 4 show such waits in
            # the attention-DP MoE dispatch all-gather.
            collective_scaling_factors={"decode_dp_allgather": 1.05},
        ),
    )
}

DEFAULT_VLLM_VERSION = "v0.10.2"


def profiling_data_dir(label: str) -> str:
    """Return the profiling data directory of one vLLM version."""
    return f"{PROFILING_DATA_ROOT}/{label}"


def variant(label: str, component: str) -> str:
    """Return the behavior one version uses for a component."""
    variants = VLLM_VERSIONS[label].variants
    if component not in variants:
        raise ValueError(
            f"vLLM {label} has no {component} behavior; it selects "
            f"{', '.join(sorted(variants))}."
        )
    return variants[component]


def registered_variant(
    component: str, name: str, registry: Mapping[str, Implementation],
) -> Implementation:
    """Return the implementation a component's registry holds for one variant name."""
    if name not in registry:
        raise ValueError(
            f"Unknown {component} variant {name!r}; allowed: {', '.join(registry)}."
        )
    return registry[name]


def setting_default(label: str, name: str) -> Optional[str]:
    """Return the value a setting takes under one version where it is active."""
    return VLLM_VERSIONS[label].settings[name].default


def check_setting(label: str, name: str, value: Optional[str]) -> None:
    """Stop when a given setting value is outside what the version allows."""
    allowed = VLLM_VERSIONS[label].settings[name].allowed
    if value not in allowed:
        raise ValueError(
            f"{name}={value!r} is not available in vLLM {label}; allowed: "
            f"{', '.join(repr(entry) for entry in allowed)}."
        )


def setting_values(name: str) -> Tuple[Optional[str], ...]:
    """Return every value any version allows for one setting, in table order."""
    values: list = []
    for entry in VLLM_VERSIONS.values():
        for value in entry.settings[name].allowed:
            if value not in values:
                values.append(value)
    return tuple(values)
