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

# Direct submodule imports keep this module pure-CPU stdlib without importing
# frontier.config.__init__.
from frontier.config.calibration_presets import collective_scaling_preset
from frontier.provenance.pep440 import Pep440Version


PROFILING_DATA_ROOT = "data/profiling/vllm"

#: First upstream vLLM release enabling cross-DP ``forward-start`` agreement
#: (``min(cudagraph_mode)`` + DP token-padding sync) by default (PR #30173,
#: commit ``56037dfa2fc1``). ``uses_forward_start_agreement`` compares using
#: strict PEP 440 ordering (so ``0.13.0.dev1 < 0.13.0`` and
#: ``0.13.0rc1 < 0.13.0``), while ``parsed_upstream_version`` returns the
#: numeric ``(major, minor, patch)`` release tuple. Model Runner V2 default
#: rollout for allowlisted MoE models began in ``v0.24.0``.
FORWARD_START_MIN_VLLM_VERSION: Tuple[int, int, int] = (0, 13, 0)
_FORWARD_START_MIN_PEP440 = Pep440Version(
    ".".join(map(str, FORWARD_START_MIN_VLLM_VERSION))
)


def parse_vllm_version(version_str: str) -> Pep440Version:
    """Parse a vLLM release string using PEP 440, enforcing ``major.minor[.patch]``."""
    if not isinstance(version_str, str) or not version_str.strip():
        raise ValueError(f"Invalid vLLM version string: {version_str!r}")
    parsed = Pep440Version(version_str)
    if parsed.epoch != 0 or not (2 <= len(parsed.release) <= 3):
        raise ValueError(
            f"vLLM version must use epoch 0 and major.minor[.patch]: {version_str!r}"
        )
    return parsed


def parse_vllm_version_tuple(version_str: str) -> Tuple[int, int, int]:
    """Return ``(major, minor, patch)`` for a vLLM release string."""
    release = parse_vllm_version(version_str).release
    return (release[0], release[1], release[2] if len(release) == 3 else 0)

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
    #: Upstream vLLM release baseline when ``installed_version`` is a fork dev string.
    upstream_version: Optional[str] = None

    def __post_init__(self) -> None:
        parse_vllm_version(self._effective_upstream_version_str)

    @property
    def _effective_upstream_version_str(self) -> str:
        return (
            self.installed_version
            if self.upstream_version is None
            else self.upstream_version
        )

    @property
    def parsed_upstream_version(self) -> Tuple[int, int, int]:
        """Return the numeric ``(major, minor, patch)`` release tuple of the
        effective upstream vLLM release (pre/dev tags are excluded; see
        ``uses_forward_start_agreement`` for strict PEP 440 comparison).
        """
        return parse_vllm_version_tuple(self._effective_upstream_version_str)

    @property
    def uses_forward_start_agreement(self) -> bool:
        """True for vLLM ``>= 0.13.0`` (upstream PR #30173) under strict PEP 440
        ordering (``0.13.0.dev1 < 0.13.0``, ``0.13.0rc1 < 0.13.0``), where DP
        ranks synchronize ``min(cudagraph_mode)`` and DP padding before layer-0.
        """
        return (
            parse_vllm_version(self._effective_upstream_version_str)
            >= _FORWARD_START_MIN_PEP440
        )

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
                "model_runner": "v1_only",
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
                KnownDeviation(
                    component="simai_cc_backend",
                    summary=(
                        "Optional SimAI ns-3 CC backend covers single-node H800 "
                        "uniform TP2/TP4/TP8 collectives only (PAT disabled) and "
                        "has not been validated for end-to-end inference accuracy."
                    ),
                    doc_path="docs/cli/README.md",
                ),
            ),
        ),
        VllmSimulatorSpec(
            label="v0.28.0",
            installed_version="0.28.0",
            variants={
                "model_runner": "v2_for_supported_models",
                "v2_row_rule": "no_prefilling_row",
                "multi_token_full_attention": "upstream_cuda_backends",
                "dp_placement": "inflight_floor",
                "nixl_read_completion": "engine_step",
                "nixl_submission": "pre_forward",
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
                KnownDeviation(
                    component="collective_sim_h800_calibration",
                    summary=(
                        "Cross-server H800 collective_sim h800_rail (16 channels) "
                        "achieves 833/990 (84.14%, 157 misses) within 20% overall "
                        "across v0.28.0 (216 rows) and step-5-preview (774 rows). "
                        "Historical evaluation under the original split (matching "
                        "h800_service.py at bf66ae09): Fit 500/573 (87.26%), "
                        "Held-out 333/417 (79.86%), uneven EP32 ReduceScatter "
                        "held-out median error 38.63%. Revised de-leaked diagnostic "
                        "split is 588/402 (123/93 on v0.28.0, 465/309 on "
                        "step-5-preview, 0 scenario overlap; h800_service.py not "
                        "re-fitted). Further H800 calibration is paused by decision."
                    ),
                    doc_path="docs/general/vllm-v0.28.0.md",
                ),
                KnownDeviation(
                    component="simai_cc_backend",
                    summary=(
                        "Optional SimAI ns-3 CC backend covers single-node H800 "
                        "uniform TP2/TP4/TP8 collectives only (PAT disabled) and "
                        "has not been validated for end-to-end inference accuracy."
                    ),
                    doc_path="docs/cli/README.md",
                ),
            ),
        ),
        VllmSimulatorSpec(
            label="step-5-preview",
            installed_version="0.1.dev22912+g8224bb82f",
            upstream_version="0.28.0",
            variants={
                "model_runner": "v2_unless_unsupported",
                "v2_row_rule": "allow_one_token_prompt_extension",
                "dp_placement": "inflight_floor",
                "nixl_read_completion": "engine_step",
                "nixl_submission": "async_post_forward",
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
                KnownDeviation(
                    component="collective_sim_h800_calibration",
                    summary=(
                        "Cross-server H800 collective_sim h800_rail (16 channels) "
                        "achieves 833/990 (84.14%, 157 misses) within 20% overall "
                        "across v0.28.0 (216 rows) and step-5-preview (774 rows). "
                        "Historical evaluation under the original split (matching "
                        "h800_service.py at bf66ae09): Fit 500/573 (87.26%), "
                        "Held-out 333/417 (79.86%), uneven EP32 ReduceScatter "
                        "held-out median error 38.63%. Revised de-leaked diagnostic "
                        "split is 588/402 (123/93 on v0.28.0, 465/309 on "
                        "step-5-preview, 0 scenario overlap; h800_service.py not "
                        "re-fitted). Further H800 calibration is paused by decision."
                    ),
                    doc_path="docs/general/vllm-step-5-preview.md",
                ),
                KnownDeviation(
                    component="simai_cc_backend",
                    summary=(
                        "Optional SimAI ns-3 CC backend covers single-node H800 "
                        "uniform TP2/TP4/TP8 collectives only (PAT disabled) and "
                        "has not been validated for end-to-end inference accuracy."
                    ),
                    doc_path="docs/cli/README.md",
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


@dataclass(frozen=True)
class ModelRunner:
    name: str
    row_rule: str
    mode_first: bool = False


V1_REQUEST_PHASE_RUNNER = ModelRunner("V1", "request_phase")
UPSTREAM_V2 = ModelRunner("V2", "no_prefilling_row")
STEP_V2 = ModelRunner("V2", "allow_one_token_prompt_extension", mode_first=True)
_V2_ARCHITECTURES = frozenset({
    "DeepseekV2ForCausalLM", "DeepseekV4ForCausalLM", "GraniteMoeForCausalLM",
    "InklingForCausalLM", "InklingForConditionalGeneration", "KimiK3ForConditionalGeneration",
    "LongcatFlashNgramForCausalLM", "Qwen2MoeForCausalLM",
})


def _supported_runner(replica, method):
    model = replica.model_config
    architectures = _V2_ARCHITECTURES
    if replica.device_config.gpu_platform == "rocm":
        architectures = architectures - {"DeepseekV4ForCausalLM"}
    supported = bool(architectures.intersection(model.architectures or ())) or (
        not model.is_moe and not model.get_num_gdn_layers()
    )
    if (supported and method in (None, "eagle", "eagle3", "mtp")
            and not (method == "eagle3" and replica.num_pipeline_stages > 1)):
        return UPSTREAM_V2
    return ModelRunner("V1", "query_length")


_RUNNERS = {
    "v1_only": lambda replica, method: ModelRunner("V1", "query_length"),
    "v2_for_supported_models": _supported_runner,
    "v2_unless_unsupported": lambda replica, method: (
        ModelRunner("V1", "no_prefilling_row") if method == "medusa" else STEP_V2
    ),
}


_V2_ROW_RULES = {
    "no_prefilling_row": "no_prefilling_row",
    "allow_one_token_prompt_extension": "allow_one_token_prompt_extension",
}


def resolve_model_runner(version_or_spec, replica):
    vllm_spec = (
        version_or_spec
        if isinstance(version_or_spec, VllmSimulatorSpec)
        else get_vllm_simulator_spec(version_or_spec)
    )
    rule = vllm_spec.variant("model_runner")
    runner_factory = registered_variant("model_runner", rule, _RUNNERS)
    if not vllm_spec.uses_forward_start_agreement:
        return V1_REQUEST_PHASE_RUNNER
    spec_cfg = getattr(replica, "speculative_decoding_config", None)
    method = spec_cfg.method if spec_cfg and spec_cfg.enabled else None
    # qwen3_moe_mtp is native on pre-0.13 lines. This mapping on >= 0.13
    # engines chooses the target runner only; it does not validate a drafter.
    if method in {"deepseek_mtp", "ernie_mtp", "qwen3_moe_mtp", "qwen3_next_mtp"}:
        method = "mtp"
    runner = runner_factory(replica, method)
    if runner.name == "V2":
        row_rule = registered_variant(
            "v2_row_rule", vllm_spec.variant("v2_row_rule"), _V2_ROW_RULES
        )
        return ModelRunner("V2", row_rule, mode_first=runner.mode_first)
    return runner
