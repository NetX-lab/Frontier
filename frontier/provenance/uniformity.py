"""Run-wide hardware-SKU, provider, runtime, and build-variant uniformity checks.

Pure Python stdlib module: must never import ``frontier.config``,
``frontier.profiling``, ``numpy``, ``pandas``, ``scipy``, ``sklearn``,
``torch``, ``packaging``, or ``fasteners``, and must never read ``os.environ``.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from frontier.provenance.admission import (
    AdmissionPolicy,
    AdmittedInput,
    RunAdmissionSnapshot,
)
from frontier.provenance.contract import (
    INSTRUMENTATION_KINDS,
    NON_ADMISSIBLE_INSTRUMENTATION_KINDS,
    ProvenanceContractError,
)
from frontier.provenance.envelope import canonical_sha256
from frontier.provenance.generation import PRODUCER_FAMILIES


class UniformityError(ProvenanceContractError):
    """Raised when admitted profiling artifacts violate role-SKU or run uniformity."""


APPROVED_BUILD_VARIANTS: frozenset[str] = frozenset({"base", "step5_position_cyclic"})
ADMISSIBLE_INSTRUMENTATION_KINDS: frozenset[str] = (
    frozenset(INSTRUMENTATION_KINDS) - NON_ADMISSIBLE_INSTRUMENTATION_KINDS
)

_DIRTY_REVISION_MARKERS: tuple[str, ...] = (
    "-dirty",
    "+dirty",
    "+patch",
    "+local",
    "unapproved",
    "hotfix",
)

_CANONICAL_SKUS: frozenset[str] = frozenset({
    "a40",
    "a100",
    "a800",
    "b200",
    "cpu",
    "h20",
    "h100",
    "h200",
    "h800",
    "mi355x",
    "rtx_pro_6000",
})

_SKU_TEXT_RE = re.compile(
    r"(?<![a-z0-9])(rtx[_\s]+pro[_\s]+6000|mi355x|h200|h800|h100|a800|a100|b200|a40|h20)(?![a-z0-9])"
)

_PROVIDER_ALIASES: Mapping[str, str] = {
    "flashinfer_python": "flashinfer",
    "standalone_flashinfer_python": "standalone_flashinfer",
}

_RUNTIME_PACKAGE_ALIASES: Mapping[str, str] = {
    "flashinfer": "flashinfer-python",
    "flashinfer_python": "flashinfer-python",
    "flashinfer-python": "flashinfer-python",
}

_CPU_OFFLINE_FAMILIES: frozenset[str] = frozenset({
    "cpu_overhead",
    "pp_stage_boundary",
    "engine_step_ops",
})

_NETWORK_FAMILIES: frozenset[str] = frozenset({
    "collectives",
    "step5_decode_sequence",
    "nixl_kv_read",
})

_NETWORK_FILENAMES: frozenset[str] = frozenset({
    "all_reduce.csv",
    "send_recv.csv",
    "summary.csv",
    "sequence_summary.csv",
    "nixl_read_cost.json",
})


def _normalize_cluster_type(cluster_type: Any) -> str:
    if cluster_type is None:
        return "monolithic"
    name = getattr(cluster_type, "name", None)
    if isinstance(name, str) and name:
        return name.strip().lower()
    raw = str(cluster_type).strip().lower()
    if raw.startswith("clustertype."):
        raw = raw[len("clustertype.") :]
    return raw or "monolithic"


def _extract_skus_from_text(value: str) -> tuple[str, ...]:
    lowered = value.strip().lower().replace("-", "_")
    if not lowered:
        return ()
    found: list[str] = []
    for match in _SKU_TEXT_RE.finditer(lowered):
        token = match.group(1)
        canonical = "rtx_pro_6000" if token.startswith("rtx") else token
        if canonical not in found:
            found.append(canonical)
    if found:
        return tuple(found)
    if lowered == "cpu":
        return ("cpu",)
    return ()


def normalize_sku_token(value: str | None) -> str | None:
    """Normalize hardware and fabric SKU tokens into canonical chip SKU strings."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise UniformityError(f"Expected string SKU token, got {type(value).__name__}")
    raw = value.strip().lower().replace("-", "_").replace(" ", "_")
    if not raw:
        return None
    if "+" in raw or "," in raw or "/" in raw:
        return raw
    for prefix in ("nvidia_", "amd_"):
        if raw.startswith(prefix):
            raw = raw[len(prefix) :]
    for suffix in ("_pairwise_nvlink", "_dgx", "_nvlink", "_pcie", "_sxm", "_ubb"):
        if raw.endswith(suffix):
            raw = raw[: -len(suffix)]
    if raw in _CANONICAL_SKUS:
        return raw
    extracted = _extract_skus_from_text(raw)
    if len(extracted) == 1:
        return extracted[0]
    if len(extracted) > 1:
        return "+".join(sorted(extracted))
    return raw


def normalize_executed_provider(provider: str | None) -> str | None:
    """Normalize provider aliases while preserving explicit historical unknown markers."""
    if provider is None:
        return None
    cleaned = provider.strip()
    if not cleaned:
        return None
    return _PROVIDER_ALIASES.get(cleaned.lower(), cleaned)


def normalize_runtime_versions(
    runtime_versions: Mapping[str, str | None] | Sequence[tuple[str, str | None]],
) -> dict[str, str | None]:
    """Normalize runtime package aliases (e.g., flashinfer variants) and check conflicts."""
    items: list[tuple[str, str | None]] = (
        list(runtime_versions.items())
        if isinstance(runtime_versions, Mapping)
        else list(runtime_versions)
    )
    normalized: dict[str, str | None] = {}
    for raw_pkg, raw_ver in items:
        pkg = _RUNTIME_PACKAGE_ALIASES.get(raw_pkg.strip().lower(), raw_pkg.strip())
        ver = None if raw_ver is None else str(raw_ver).strip()
        existing = normalized.get(pkg)
        if pkg in normalized and existing != ver and existing is not None and ver is not None:
            raise UniformityError(
                f"Conflicting runtime versions for package {pkg!r} within artifact: "
                f"{existing!r} vs {ver!r}"
            )
        if pkg not in normalized or existing is None:
            normalized[pkg] = ver
    return normalized


def _infer_op_family(admitted: AdmittedInput) -> str | None:
    if admitted.op_family:
        return admitted.op_family
    if admitted.producer_family:
        spec = PRODUCER_FAMILIES.get(admitted.producer_family)
        if spec is not None:
            return spec.op_family
        return admitted.producer_family

    posix = os.fspath(admitted.resolved_path).replace("\\", "/").lower()
    name = admitted.resolved_path.name.lower()
    if "nixl_read_cost" in name:
        return "nixl_kv_read"
    if name in ("all_reduce.csv", "send_recv.csv", "summary.csv", "sequence_summary.csv"):
        return "collectives"
    if "/network/" in posix:
        return "collectives"
    if "cpu_overhead" in posix:
        return "cpu_overhead"
    if "pp_stage" in name or "pp_stage_boundary" in posix:
        return "pp_stage_boundary"
    if "engine_step" in name:
        return "engine_step_ops"
    if "kernel_gap" in name or "kernel_gap" in posix:
        return "kernel_gap"
    if "gdn" in name:
        return "gdn_attention"
    if "step5" in name or "attention_kernel_timing_rows" in name:
        return "step5_attention"
    if "dsv4" in name:
        return "dsv4_attention"
    if "dsa" in name:
        return "dsa_attention"
    if "attention" in name or "attention" in posix:
        return "attention"
    if "moe" in name or "grouped_gemm" in name:
        return "moe"
    if "linear_op" in name or "mlp" in name:
        return "linear_op"
    return None


def infer_input_domain(admitted: AdmittedInput) -> str:
    """Classify an admitted input as ``network`` or ``compute``."""
    op_family = _infer_op_family(admitted)
    if op_family in _NETWORK_FAMILIES or admitted.producer_family in _NETWORK_FAMILIES:
        return "network"
    posix = os.fspath(admitted.resolved_path).replace("\\", "/").lower()
    req_posix = os.fspath(admitted.requested_path).replace("\\", "/").lower()
    if (
        admitted.resolved_path.name.lower() in _NETWORK_FILENAMES
        or admitted.requested_path.name.lower() in _NETWORK_FILENAMES
        or "/network/" in posix
        or "/network/" in req_posix
    ):
        return "network"
    return "compute"


def _is_cpu_offline_input(admitted: AdmittedInput, op_family: str | None) -> bool:
    if op_family in _CPU_OFFLINE_FAMILIES or admitted.producer_family in _CPU_OFFLINE_FAMILIES:
        return True
    posix = os.fspath(admitted.resolved_path).replace("\\", "/").lower()
    if "cpu_overhead" in posix or "pp_stage_boundary" in posix:
        return True
    return admitted.execution_mode == "offline_replay" and admitted.platform == "cpu"


def _is_collectives_input(admitted: AdmittedInput, op_family: str | None, domain: str) -> bool:
    if op_family == "collectives" or admitted.producer_family in ("collectives", "step5_decode_sequence"):
        return True
    if op_family == "nixl_kv_read" or admitted.producer_family == "nixl_kv_read":
        return False
    return domain == "network" and "nixl_read_cost" not in admitted.resolved_path.name.lower()


def _is_standalone_input(admitted: AdmittedInput) -> bool:
    if admitted.execution_mode == "standalone":
        return True
    if admitted.standalone_stamp is not None and admitted.standalone_stamp != "":
        return True
    provider = normalize_executed_provider(admitted.executed_provider) or ""
    return provider.startswith("standalone_")


def _extract_observed_sku(admitted: AdmittedInput) -> str | None:
    non_cpu_name_skus: set[str] = set()
    saw_cpu_name = False
    for name in admitted.device_names:
        skus = _extract_skus_from_text(name)
        for sku in skus:
            if sku == "cpu":
                saw_cpu_name = True
            else:
                non_cpu_name_skus.add(sku)
        if not skus and ("+" in name or "," in name):
            raise UniformityError(
                f"Ambiguous multi-device name {name!r} on {admitted.requested_path}"
            )
    if len(non_cpu_name_skus) > 1:
        raise UniformityError(
            f"Multi-SKU device_names {admitted.device_names!r} forbidden for "
            f"{admitted.requested_path}: {sorted(non_cpu_name_skus)}"
        )

    raw_sku = normalize_sku_token(admitted.device_sku)
    if raw_sku is not None and ("+" in raw_sku or "," in raw_sku or "/" in raw_sku):
        raise UniformityError(
            f"Multi-SKU device_sku {admitted.device_sku!r} forbidden for {admitted.requested_path}"
        )

    name_sku = next(iter(non_cpu_name_skus)) if non_cpu_name_skus else ("cpu" if saw_cpu_name else None)
    if raw_sku is not None and name_sku is not None and raw_sku != name_sku:
        if not (raw_sku == "cpu" and name_sku != "cpu"):
            if not (name_sku == "cpu" and raw_sku != "cpu"):
                raise UniformityError(
                    f"Conflicting device_sku={raw_sku!r} vs device_names={admitted.device_names!r} "
                    f"on {admitted.requested_path}"
                )
        else:
            raise UniformityError(
                f"Conflicting device_sku='cpu' vs GPU device_names={admitted.device_names!r} "
                f"on {admitted.requested_path}"
            )

    if raw_sku is not None and raw_sku != "cpu":
        return raw_sku
    if name_sku is not None:
        return name_sku
    if raw_sku is not None:
        return raw_sku
    if admitted.platform == "cpu":
        return "cpu"
    return None


@dataclass(frozen=True)
class RoleSkuSpec:
    """Configured hardware SKUs expected for one cluster role."""

    cluster_type: Any
    compute_sku: str | None = None
    network_sku: str | None = None

    def __post_init__(self) -> None:
        norm_role = _normalize_cluster_type(self.cluster_type)
        norm_compute = normalize_sku_token(self.compute_sku)
        norm_network = normalize_sku_token(self.network_sku) or norm_compute
        for label, sku in (("compute_sku", norm_compute), ("network_sku", norm_network)):
            if sku is not None and ("+" in sku or "," in sku or "/" in sku):
                raise UniformityError(f"Role {norm_role!r} {label} cannot be multi-SKU: {sku!r}")
        object.__setattr__(self, "cluster_type", norm_role)
        object.__setattr__(self, "compute_sku", norm_compute)
        object.__setattr__(self, "network_sku", norm_network)

    def expected_for_domain(self, domain: str) -> str | None:
        return self.network_sku if domain == "network" else self.compute_sku


@dataclass(frozen=True)
class RoleBoundInput:
    """Single admitted input bound to a cluster role and functional domain."""

    cluster_type: Any
    domain: str
    admitted: AdmittedInput
    expected_sku: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.admitted, AdmittedInput):
            raise UniformityError(
                f"RoleBoundInput.admitted must be AdmittedInput, got {type(self.admitted).__name__}"
            )
        norm_role = _normalize_cluster_type(self.cluster_type)
        resolved_domain = self.domain or infer_input_domain(self.admitted)
        if resolved_domain not in ("compute", "network"):
            raise UniformityError(
                f"Unsupported RoleBoundInput domain {resolved_domain!r}; expected 'compute' or 'network'"
            )
        norm_sku = normalize_sku_token(self.expected_sku)
        if norm_sku is not None and ("+" in norm_sku or "," in norm_sku or "/" in norm_sku):
            raise UniformityError(f"Multi-SKU expected_sku {self.expected_sku!r} is invalid")
        object.__setattr__(self, "cluster_type", norm_role)
        object.__setattr__(self, "domain", resolved_domain)
        object.__setattr__(self, "expected_sku", norm_sku)


@dataclass(frozen=True)
class UniformityReport:
    """Verified run-wide uniformity summary and canonical digest."""

    vllm_version_label: str | None
    role_specs: tuple[RoleSkuSpec, ...]
    bindings: tuple[RoleBoundInput, ...]
    role_provider_bindings: Mapping[tuple[str, str], str]
    uniformity_digest: str

    def __post_init__(self) -> None:
        if not isinstance(self.role_provider_bindings, MappingProxyType):
            object.__setattr__(
                self,
                "role_provider_bindings",
                MappingProxyType(dict(self.role_provider_bindings)),
            )

    def __copy__(self) -> UniformityReport:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> UniformityReport:
        return self


def _validate_single_artifact_metadata(
    admitted: AdmittedInput,
    *,
    expected_version: str | None,
    domain: str,
) -> tuple[str | None, str | None, str | None, dict[str, str | None]]:
    if expected_version is not None and admitted.vllm_version_label != expected_version:
        raise UniformityError(
            f"Input {admitted.requested_path} targets vLLM version "
            f"{admitted.vllm_version_label!r}, expected {expected_version!r}"
        )

    op_family = _infer_op_family(admitted)
    instr_kind = admitted.declared_instrumentation_kind
    if instr_kind is not None and instr_kind != "":
        if (
            instr_kind in NON_ADMISSIBLE_INSTRUMENTATION_KINDS
            or instr_kind not in ADMISSIBLE_INSTRUMENTATION_KINDS
        ):
            raise UniformityError(
                f"Non-admissible declared_instrumentation_kind={instr_kind!r} on "
                f"{admitted.requested_path}"
            )

    if admitted.source_revision is not None:
        rev_lower = admitted.source_revision.strip().lower()
        for marker in _DIRTY_REVISION_MARKERS:
            if marker in rev_lower:
                raise UniformityError(
                    f"Dirty or locally patched source_revision={admitted.source_revision!r} "
                    f"on {admitted.requested_path}"
                )

    raw_variant = admitted.build_variant
    if raw_variant is not None and raw_variant != "":
        if raw_variant not in APPROVED_BUILD_VARIANTS:
            raise UniformityError(
                f"Unapproved build_variant={raw_variant!r} on {admitted.requested_path}"
            )
    effective_variant = raw_variant if raw_variant in APPROVED_BUILD_VARIANTS else "base"

    active_version = expected_version or admitted.vllm_version_label
    is_collectives = _is_collectives_input(admitted, op_family, domain)
    if active_version == "step-5-preview":
        if not is_collectives and effective_variant != "base":
            raise UniformityError(
                f"step-5-preview compute/non-collective input {admitted.requested_path} cannot use "
                f"build_variant={raw_variant!r}; expected None, '', or 'base'"
            )
    else:
        if effective_variant != "base":
            raise UniformityError(
                f"build_variant={raw_variant!r} is restricted to step-5-preview collectives; "
                f"rejected for version {active_version!r} on {admitted.requested_path}"
            )

    observed_sku = _extract_observed_sku(admitted)
    norm_rt = normalize_runtime_versions(admitted.runtime_versions)
    return op_family, effective_variant, observed_sku, norm_rt


def validate_role_input_binding(
    admitted: AdmittedInput,
    *,
    cluster_type: Any = None,
    domain: str | None = None,
    expected_sku: str | None = None,
    expected_vllm_version: str | None = None,
) -> RoleBoundInput:
    """Validate one admitted input against its configured cluster role and SKU."""
    if not isinstance(admitted, AdmittedInput):
        raise UniformityError(
            f"validate_role_input_binding requires AdmittedInput, got {type(admitted).__name__}"
        )
    resolved_domain = domain or infer_input_domain(admitted)
    norm_role = _normalize_cluster_type(cluster_type)
    norm_expected = normalize_sku_token(expected_sku)
    if norm_expected is not None and ("+" in norm_expected or "," in norm_expected or "/" in norm_expected):
        raise UniformityError(
            f"Role {norm_role!r} expected_sku cannot be multi-SKU: {expected_sku!r}"
        )

    op_family, _, observed_sku, _ = _validate_single_artifact_metadata(
        admitted,
        expected_version=expected_vllm_version,
        domain=resolved_domain,
    )

    is_cpu_offline = _is_cpu_offline_input(admitted, op_family)
    if is_cpu_offline and observed_sku in (None, "cpu"):
        return RoleBoundInput(
            cluster_type=norm_role,
            domain=resolved_domain,
            admitted=admitted,
            expected_sku=norm_expected,
        )

    if norm_expected is not None:
        if observed_sku is None:
            if admitted.route == "staged_generation":
                raise UniformityError(
                    f"Staged {resolved_domain} artifact {admitted.requested_path} for role "
                    f"{norm_role!r} is missing device SKU metadata (expected {norm_expected!r})"
                )
        elif observed_sku != norm_expected:
            raise UniformityError(
                f"Role {norm_role!r} {resolved_domain} SKU mismatch for {admitted.requested_path}: "
                f"observed={observed_sku!r}, configured={norm_expected!r}"
            )

    return RoleBoundInput(
        cluster_type=norm_role,
        domain=resolved_domain,
        admitted=admitted,
        expected_sku=norm_expected,
    )


def validate_run_uniformity(
    bound_inputs: Sequence[RoleBoundInput],
    *,
    role_specs: Sequence[RoleSkuSpec] = (),
    expected_vllm_version: str | None = None,
) -> UniformityReport:
    """Validate single-version, role-SKU, runtime, provider, and build-variant uniformity."""
    spec_map: dict[str, RoleSkuSpec] = {}
    for spec in role_specs:
        existing = spec_map.get(spec.cluster_type)
        if existing is not None and existing != spec:
            raise UniformityError(
                f"Conflicting RoleSkuSpec entries for cluster role {spec.cluster_type!r}: "
                f"{existing} vs {spec}"
            )
        spec_map[spec.cluster_type] = spec

    versions_seen: set[str] = set()
    if expected_vllm_version is not None:
        versions_seen.add(expected_vllm_version)

    normalized_bindings: list[RoleBoundInput] = []
    runtime_versions_seen: dict[str, tuple[str, Path]] = {}
    role_providers: dict[tuple[str, str], str] = {}
    role_modes: dict[tuple[str, str], str] = {}
    sku_modes: dict[tuple[str, str], str] = {}
    collectives_variants: set[str] = set()

    for item in bound_inputs:
        role_spec = spec_map.get(item.cluster_type)
        effective_sku = item.expected_sku
        if role_spec is not None:
            spec_sku = role_spec.expected_for_domain(item.domain)
            if effective_sku is not None and spec_sku is not None and effective_sku != spec_sku:
                raise UniformityError(
                    f"Role {item.cluster_type!r} {item.domain} binding expected_sku={effective_sku!r} "
                    f"conflicts with RoleSkuSpec {spec_sku!r}"
                )
            if effective_sku is None:
                effective_sku = spec_sku

        versions_seen.add(item.admitted.vllm_version_label)
        if len(versions_seen) > 1:
            raise UniformityError(
                f"Mixed vLLM versions across run inputs: {sorted(versions_seen)}"
            )

        bound = validate_role_input_binding(
            item.admitted,
            cluster_type=item.cluster_type,
            domain=item.domain,
            expected_sku=effective_sku,
            expected_vllm_version=expected_vllm_version,
        )
        normalized_bindings.append(bound)

        active_ver = expected_vllm_version or item.admitted.vllm_version_label
        op_family, eff_variant, observed_sku, norm_rt = _validate_single_artifact_metadata(
            item.admitted,
            expected_version=active_ver,
            domain=bound.domain,
        )

        if op_family is not None and _is_collectives_input(item.admitted, op_family, bound.domain):
            collectives_variants.add(eff_variant)

        for pkg, ver in norm_rt.items():
            if ver is None:
                continue
            prev = runtime_versions_seen.get(pkg)
            if prev is None:
                runtime_versions_seen[pkg] = (ver, item.admitted.requested_path)
            elif prev[0] != ver:
                raise UniformityError(
                    f"Runtime package {pkg!r} version mismatch across run: "
                    f"{prev[0]!r} ({prev[1]}) vs {ver!r} ({item.admitted.requested_path})"
                )

        if op_family is not None:
            role_op_key = (bound.cluster_type, op_family)
            provider = normalize_executed_provider(item.admitted.executed_provider)
            if provider is not None and provider != "unknown_historical":
                known = role_providers.get(role_op_key)
                if known is not None and known != provider:
                    raise UniformityError(
                        f"Conflicting executed_provider for role={bound.cluster_type!r}, "
                        f"op_family={op_family!r}: {known!r} vs {provider!r}"
                    )
                role_providers[role_op_key] = provider

            if _is_standalone_input(item.admitted):
                exec_kind = "standalone"
            elif item.admitted.execution_mode in ("native", "graph_replay"):
                exec_kind = "native"
            else:
                exec_kind = None

            if exec_kind is not None:
                existing_role_mode = role_modes.get(role_op_key)
                if existing_role_mode is not None and existing_role_mode != exec_kind:
                    raise UniformityError(
                        f"Mixed standalone and native inputs for role={bound.cluster_type!r}, "
                        f"op_family={op_family!r}: {existing_role_mode!r} vs {exec_kind!r}"
                    )
                role_modes[role_op_key] = exec_kind

                role_sku_for_op = bound.expected_sku or observed_sku
                if role_sku_for_op is not None:
                    sku_op_key = (role_sku_for_op, op_family)
                    existing_sku_mode = sku_modes.get(sku_op_key)
                    if existing_sku_mode is not None and existing_sku_mode != exec_kind:
                        raise UniformityError(
                            f"Mixed standalone and native inputs across same-SKU roles "
                            f"(sku={role_sku_for_op!r}, op_family={op_family!r}): "
                            f"{existing_sku_mode!r} vs {exec_kind!r}"
                        )
                    sku_modes[sku_op_key] = exec_kind

    resolved_version = (
        expected_vllm_version
        if expected_vllm_version is not None
        else (next(iter(versions_seen)) if len(versions_seen) == 1 else None)
    )
    if resolved_version != "step-5-preview" and any(v != "base" for v in collectives_variants):
        raise UniformityError(
            f"step5_position_cyclic collectives are invalid under vLLM version {resolved_version!r}"
        )

    sorted_specs = tuple(sorted(spec_map.values(), key=lambda spec: spec.cluster_type))
    canonical_bindings = sorted(
        (
            {
                "cluster_type": b.cluster_type,
                "domain": b.domain,
                "expected_sku": b.expected_sku,
                "admitted": b.admitted.to_canonical_dict(),
            }
            for b in normalized_bindings
        ),
        key=lambda item: (
            item["cluster_type"],
            item["domain"],
            item["admitted"]["requested_path"],
            item["admitted"]["resolved_path"],
        ),
    )
    digest_payload = {
        "vllm_version_label": resolved_version,
        "role_specs": [
            {
                "cluster_type": s.cluster_type,
                "compute_sku": s.compute_sku,
                "network_sku": s.network_sku,
            }
            for s in sorted_specs
        ],
        "bindings": canonical_bindings,
        "role_provider_bindings": sorted(
            ([role, op, prov] for (role, op), prov in role_providers.items()),
            key=lambda row: (row[0], row[1]),
        ),
    }
    return UniformityReport(
        vllm_version_label=resolved_version,
        role_specs=sorted_specs,
        bindings=tuple(normalized_bindings),
        role_provider_bindings=MappingProxyType(role_providers),
        uniformity_digest=canonical_sha256(digest_payload),
    )


def build_provenance_cache_identity(
    *,
    snapshot: RunAdmissionSnapshot | None = None,
    policy: AdmissionPolicy | None = None,
    admitted_inputs: Sequence[AdmittedInput] | None = None,
    cluster_type: Any = None,
    compute_sku: str | None = None,
    network_sku: str | None = None,
    uniformity_digest: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> str | None:
    """Return a canonical provenance digest for cache keys, or ``None`` when absent."""
    admitted_list = tuple(admitted_inputs or ())
    if (
        snapshot is None
        and policy is None
        and not admitted_list
        and not uniformity_digest
        and not extra
    ):
        return None

    effective_policy = policy or (snapshot.policy if snapshot is not None else None)
    canonical_entries = sorted(
        (entry.to_canonical_dict() for entry in admitted_list),
        key=lambda item: (item["requested_path"], item["resolved_path"]),
    )
    payload: dict[str, Any] = {
        "snapshot_digest": snapshot.snapshot_digest if snapshot is not None else None,
        "policy_digest": effective_policy.policy_digest() if effective_policy is not None else None,
        "uniformity_digest": uniformity_digest,
        "cluster_type": _normalize_cluster_type(cluster_type) if cluster_type is not None else None,
        "compute_sku": normalize_sku_token(compute_sku),
        "network_sku": normalize_sku_token(network_sku),
        "admitted_inputs": canonical_entries,
        "extra": dict(sorted(extra.items())) if extra else None,
    }
    return canonical_sha256(payload)


__all__ = [
    "ADMISSIBLE_INSTRUMENTATION_KINDS",
    "APPROVED_BUILD_VARIANTS",
    "RoleBoundInput",
    "RoleSkuSpec",
    "UniformityError",
    "UniformityReport",
    "build_provenance_cache_identity",
    "infer_input_domain",
    "normalize_executed_provider",
    "normalize_runtime_versions",
    "normalize_sku_token",
    "validate_role_input_binding",
    "validate_run_uniformity",
]
