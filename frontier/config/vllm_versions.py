"""vLLM versions that Frontier simulates.

Each entry is keyed by the label given to ``--vllm_version``. The label also
names the version's profiling data directory under ``data/profiling/vllm/``.

An entry holds four kinds of content:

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
  (``BaseCCBackendConfig.collective_scaling_factors``), sourced from
  ``frontier.config.calibration_presets``.
- ``known_deviations`` records documented behavioral differences and
  qualification limits relative to native vLLM execution.

The attention-family settings (``attention_backend``, ``kv_cache_dtype``,
``indexer_kv_cache_dtype``) are not here: their defaults come from the model
registry.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple, TypeVar

# Direct submodule import keeps this module pure-CPU stdlib without importing
# frontier.config.__init__.
from frontier.config.calibration_presets import collective_scaling_preset


PROFILING_DATA_ROOT = "data/profiling/vllm"

Implementation = TypeVar("Implementation")


class _UnsetType:
    """Sentinel distinguishing an omitted setting from an explicit ``None``."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "UNSET"

    def __copy__(self) -> "_UnsetType":
        return self

    def __deepcopy__(self, _memo: object) -> "_UnsetType":
        return self

    def __reduce__(self) -> str:
        return "UNSET"


UNSET = _UnsetType()


@dataclass(frozen=True)
class VersionSetting:
    """What one deployment setting may hold under one version.

    ``default`` is the value an unset setting takes where its component is
    active. For a setting whose field default already is the version's value,
    it repeats that default. ``inactive`` is returned when resolving ``UNSET``
    while ``active=False`` and no explicit ``inactive_value`` is supplied.
    """

    default: Optional[str]
    allowed: Tuple[Optional[str], ...]
    inactive: Optional[str] = None

    def validate(self, value: Optional[str], *, label: str, name: str) -> None:
        """Stop when ``value`` is outside what the version allows."""
        if value not in self.allowed:
            raise ValueError(
                f"{name}={value!r} is not available in vLLM {label}; allowed: "
                f"{', '.join(repr(entry) for entry in self.allowed)}."
            )

    def resolve(
        self,
        value: Any = UNSET,
        *,
        active: bool = True,
        inactive_value: Any = UNSET,
        label: str = "",
        name: str = "",
    ) -> Optional[str]:
        """Validate explicit values or resolve ``UNSET`` based on ``active``."""
        if value is not UNSET:
            self.validate(value, label=label, name=name)
            return value
        if active:
            return self.default
        if inactive_value is not UNSET:
            return inactive_value
        return self.inactive


@dataclass(frozen=True)
class KnownDeviation:
    """Documented behavioral difference or qualification limit against vLLM."""

    component: str
    summary: str
    doc_path: Optional[str] = None


@dataclass(frozen=True)
class VllmSimulatorSpec:
    """Pure-CPU simulator specification for one vLLM release or fork."""

    label: str
    #: Expected ``vllm.__version__`` of a native profiling run or native run.
    installed_version: str
    variants: Mapping[str, str]
    settings: Mapping[str, VersionSetting]
    #: Factor of a collective's predicted time, keyed ``<role>_<domain>_<operation>``.
    collective_scaling_factors: Mapping[str, float]
    #: Documented simulator-vs-vLLM deviations or qualification limits.
    known_deviations: Tuple[KnownDeviation, ...] = ()

    @property
    def profiling_data_root(self) -> str:
        """Return the relative profiling data directory for this version."""
        return profiling_data_dir(self.label)

    def profiling_data_dir(self) -> str:
        """Return the profiling data directory of this vLLM version."""
        return self.profiling_data_root

    def variant(self, component: str) -> str:
        """Return the behavior this version uses for a component."""
        if component not in self.variants:
            raise ValueError(
                f"vLLM {self.label} has no {component} behavior; it selects "
                f"{', '.join(sorted(self.variants))}."
            )
        return self.variants[component]

    def _setting(self, name: str) -> VersionSetting:
        if name not in self.settings:
            raise ValueError(
                f"vLLM {self.label} has no setting {name!r}; declared settings: "
                f"{', '.join(sorted(self.settings))}."
            )
        return self.settings[name]

    def setting_default(self, name: str) -> Optional[str]:
        """Return the value a setting takes where its component is active."""
        return self._setting(name).default

    def check_setting(self, name: str, value: Optional[str]) -> None:
        """Stop when a given setting value is outside what this version allows."""
        self._setting(name).validate(value, label=self.label, name=name)

    def resolve_setting(
        self,
        name: str,
        value: Any = UNSET,
        *,
        active: bool = True,
        inactive_value: Any = UNSET,
    ) -> Optional[str]:
        """Resolve one setting for this version using ``UNSET`` and ``active`` rules."""
        return self._setting(name).resolve(
            value,
            active=active,
            inactive_value=inactive_value,
            label=self.label,
            name=name,
        )


#: Backward-compatible alias preserved for existing callers and tests.
VllmVersion = VllmSimulatorSpec


#: vLLM v0.28.0 admits the NIXL connector, the sequence-parallel MoE
#: all-to-all form and the FULL_AND_PIECEWISE capture mode. The Step-5 preview
#: image is a fork of that line and admits the same settings.
_V0_28_0_SETTINGS = {
    "decode_cuda_graph_mode": VersionSetting(
        default="full_and_piecewise",
        allowed=("none", "full_decode_only", "piecewise", "full_and_piecewise"),
        inactive="none",
    ),
    "kv_connector": VersionSetting(
        default="none",
        allowed=("none", "p2p_nccl", "nixl"),
        inactive="none",
    ),
    "moe_all2all_backend": VersionSetting(
        default=None,
        allowed=(None, "allgather_reducescatter"),
        inactive=None,
    ),
}


VLLM_VERSIONS = {
    entry.label: entry
    for entry in (
        VllmSimulatorSpec(
            label="v0.10.2",
            installed_version="0.10.2",
            variants={
                "dp_placement": "weighted_waiting",
                "cudagraph_capture_sizes": "explicit_only",
                "dp_finish_check": "every_32_steps",
            },
            settings={
                "decode_cuda_graph_mode": VersionSetting(
                    default="none",
                    allowed=("none", "full_decode_only", "piecewise"),
                    inactive="none",
                ),
                "kv_connector": VersionSetting(
                    default="none",
                    allowed=("none", "p2p_nccl"),
                    inactive="none",
                ),
                "moe_all2all_backend": VersionSetting(
                    default=None,
                    allowed=(None,),
                    inactive=None,
                ),
            },
            collective_scaling_factors=collective_scaling_preset("v0.10.2"),
            known_deviations=(
                KnownDeviation(
                    component="decode_cuda_graph_mode",
                    summary=(
                        "Defaults to 'none'; 'full_and_piecewise' is not supported "
                        "under v0.10.2."
                    ),
                    doc_path="docs/general/vllm-v0.10.2.md",
                ),
                KnownDeviation(
                    component="dp_placement",
                    summary=(
                        "Uses weighted_waiting lane placement and explicit_only "
                        "cudagraph capture sizes without NIXL engine-step completion."
                    ),
                    doc_path="docs/general/vllm-v0.10.2.md",
                ),
            ),
        ),
        VllmSimulatorSpec(
            label="v0.28.0",
            installed_version="0.28.0",
            variants={
                "dp_placement": "inflight_floor",
                "nixl_read_completion": "engine_step",
                "cudagraph_capture_sizes": "token_grid",
                "dp_finish_check": "every_32_steps",
            },
            settings=_V0_28_0_SETTINGS,
            collective_scaling_factors=collective_scaling_preset("v0.28.0"),
            known_deviations=(
                KnownDeviation(
                    component="sampling_and_pd",
                    summary=(
                        "Measured DeepSeek-V4 execution covers MONOLITHIC, PREFILL, "
                        "and unified DECODE on H200; sampling uses PREFILL without "
                        "min_tokens vs DECODE/MONOLITHIC with min_tokens=max_tokens."
                    ),
                    doc_path="docs/general/vllm-v0.28.0.md",
                ),
                KnownDeviation(
                    component="dp_finish_check",
                    summary=(
                        "Checks DP dummy-forward completion every 32 steps rather "
                        "than checking on the first step."
                    ),
                    doc_path="docs/general/vllm-v0.28.0.md",
                ),
            ),
        ),
        VllmSimulatorSpec(
            label="step-5-preview",
            installed_version="0.1.dev22912+g8224bb82f",
            variants={
                "dp_placement": "inflight_floor",
                "nixl_read_completion": "engine_step",
                "cudagraph_capture_sizes": "token_grid_and_decode_widths",
                "dp_finish_check": "first_step_then_every_16_steps",
            },
            settings=_V0_28_0_SETTINGS,
            collective_scaling_factors=collective_scaling_preset("step-5-preview"),
            known_deviations=(
                KnownDeviation(
                    component="compute_tables",
                    summary=(
                        "Checked-in compute tables for Step-5-Preview remain deferred "
                        "to native table intake; non-dummy simulation runs roofline."
                    ),
                    doc_path="docs/general/vllm-step-5-preview.md",
                ),
                KnownDeviation(
                    component="collective_scaling_factors",
                    summary=(
                        "Applies calibrated 1.05x scaling on decode_dp_allgather "
                        "while leaving other collectives unscaled (1.0x)."
                    ),
                    doc_path="docs/general/vllm-step-5-preview.md",
                ),
            ),
        ),
    )
}

VLLM_SPECS = VLLM_VERSIONS
DEFAULT_VLLM_VERSION = "v0.10.2"


def resolve_vllm_version(label: str) -> str:
    """Validate and normalize a vLLM version label to its canonical key."""
    if not isinstance(label, str) or not label.strip():
        raise ValueError(
            "vllm_version must be a non-empty string; "
            f"known versions: {', '.join(VLLM_VERSIONS)}."
        )
    normalized = label.strip()
    return get_vllm_simulator_spec(normalized).label


def get_vllm_simulator_spec(label: str) -> VllmSimulatorSpec:
    """Return the simulator specification for ``label`` or raise ValueError."""
    if label not in VLLM_VERSIONS:
        raise ValueError(
            f"vllm_version={label!r} is not a known version; "
            f"known versions: {', '.join(VLLM_VERSIONS)}."
        )
    return VLLM_VERSIONS[label]


def profiling_data_dir(label: str) -> str:
    """Return the profiling data directory of one vLLM version."""
    return f"{PROFILING_DATA_ROOT}/{label}"


def variant(label: str, component: str) -> str:
    """Return the behavior one version uses for a component."""
    return VLLM_VERSIONS[label].variant(component)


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
    return VLLM_VERSIONS[label].setting_default(name)


def check_setting(label: str, name: str, value: Optional[str]) -> None:
    """Stop when a given setting value is outside what the version allows."""
    VLLM_VERSIONS[label].check_setting(name, value)


def resolve_setting(
    label: str,
    name: str,
    value: Any = UNSET,
    *,
    active: bool = True,
    inactive_value: Any = UNSET,
) -> Optional[str]:
    """Resolve one setting under ``label`` using ``UNSET`` and ``active`` rules."""
    return get_vllm_simulator_spec(label).resolve_setting(
        name,
        value,
        active=active,
        inactive_value=inactive_value,
    )


def setting_values(name: str) -> Tuple[Optional[str], ...]:
    """Return every value any version allows for one setting, in table order."""
    values: list = []
    for entry in VLLM_VERSIONS.values():
        for value in entry.settings[name].allowed:
            if value not in values:
                values.append(value)
    return tuple(values)
