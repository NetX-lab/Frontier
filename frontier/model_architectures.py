"""Plugin-style model architecture contracts for model-specific runtime semantics."""

from __future__ import annotations

import logging
import re
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Callable, Iterable, Literal, cast

from frontier.operators.spec import ProjectionOwnership, TensorParallelMode
from frontier.types import ClusterType


logger = logging.getLogger(__name__)


class AttentionLinearOpImplementation(Enum):
    """Linear-op profiling attention implementation selected by architecture."""

    GENERIC = "generic"
    STEP2_MINI = "step2_mini"
    STEP3_TEXT = "step3_text"


class LinearNormImplementation(Enum):
    """Normalization kernel family selected only by the linear-op producer."""

    GENERIC = "generic"
    STEP5 = "step5"


class ExpertParallelCollective(Enum):
    """Collective semantic used for expert-parallel synchronization."""

    ALLGATHER = "allgather"
    ALLTOALL = "alltoall"


ALLGATHER_REDUCESCATTER_BACKEND = "allgather_reducescatter"


class MoEDispatch(Enum):
    """MoE token exchange that vLLM runs for one parallel topology and all-to-all backend."""

    # vLLM sequence-parallel MoE: attention TP ranks split their DP rank's
    # tokens, then all-gather / reduce-scatter across TP x DP.
    SEQUENCE_PARALLEL = "sequence_parallel"
    # All-gather / reduce-scatter of whole DP-rank token sets across attention DP.
    DP_GROUP = "dp_group"
    # Expert-parallel all-to-all dispatch and combine.
    EP_ALLTOALL = "ep_alltoall"


class ResidualAddPolicy(Enum):
    """Residual add accounting policy selected by architecture."""

    STANDARD = "standard"
    FFN_RESIDUAL_ONLY = "ffn_residual_only"


class LayerKind(Enum):
    """Typed FFN domain exposed by a model architecture profile."""

    DENSE = "dense"
    ROUTED = "routed"
    SHARED = "shared"


class LayerDimensionSource(Enum):
    """Configuration field that supplies a typed FFN width."""

    DENSE = "dense_mlp_hidden_dim"
    ROUTED = "routed_mlp_hidden_dim"
    SHARED = "share_expert_dim"


class ExpertParallelMode(Enum):
    """Whether a typed FFN domain uses expert parallelism."""

    OFF = "off"
    ON = "on"


LayerActivationPredicate = Callable[["ModelArchitectureProfile", Any], bool]


def parse_moe_layer_ids(raw_layers: Any, num_layers: Any) -> tuple[int, ...]:
    """Parse a model's explicit MoE layer map with strict validation."""

    if type(num_layers) is not int or num_layers <= 0:
        raise ValueError("moe layer validation requires a positive num_layers")
    if raw_layers is None or (isinstance(raw_layers, str) and not raw_layers.strip()):
        return tuple(range(num_layers))
    if not isinstance(raw_layers, str):
        raise ValueError(
            f"moe_layers_enum must be a comma-separated string, got {raw_layers!r}"
        )
    parsed: list[int] = []
    seen: set[int] = set()
    for raw_token in raw_layers.split(","):
        token = raw_token.strip()
        if not re.fullmatch(r"[+-]?\d+", token):
            raise ValueError(f"Invalid moe_layers_enum token {token!r}")
        layer_id = int(token)
        if layer_id < 0 or layer_id >= num_layers:
            raise ValueError(
                f"moe_layers_enum layer id {layer_id} out of range [0, {num_layers})"
            )
        if layer_id in seen:
            raise ValueError(f"moe_layers_enum contains duplicate layer id {layer_id}")
        seen.add(layer_id)
        parsed.append(layer_id)
    return tuple(sorted(parsed))


@dataclass(frozen=True)
class LayerContractSpec:
    """Declarative contract for one dense, routed, or shared FFN domain."""

    layer_kind: LayerKind
    dimension_source: LayerDimensionSource
    tensor_parallel_mode: TensorParallelMode
    expert_parallel_mode: ExpertParallelMode = ExpertParallelMode.OFF
    operator_family_ids: tuple[str, ...] = ()
    base_layer_kinds: tuple[LayerKind, ...] = ()
    activation_predicate: LayerActivationPredicate | None = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not isinstance(self.layer_kind, LayerKind):
            object.__setattr__(self, "layer_kind", LayerKind(self.layer_kind))
        if not isinstance(self.dimension_source, LayerDimensionSource):
            object.__setattr__(
                self, "dimension_source", LayerDimensionSource(self.dimension_source)
            )
        if not isinstance(self.tensor_parallel_mode, TensorParallelMode):
            object.__setattr__(
                self, "tensor_parallel_mode", TensorParallelMode(self.tensor_parallel_mode)
            )
        if not isinstance(self.expert_parallel_mode, ExpertParallelMode):
            object.__setattr__(
                self, "expert_parallel_mode", ExpertParallelMode(self.expert_parallel_mode)
            )
        family_ids = tuple(self.operator_family_ids)
        if any(not isinstance(value, str) or not value for value in family_ids):
            raise ValueError("layer contract operator family IDs must be non-empty strings")
        if len(set(family_ids)) != len(family_ids):
            raise ValueError(f"layer contract has duplicate operator families: {family_ids}")
        object.__setattr__(self, "operator_family_ids", family_ids)
        base_kinds = tuple(self.base_layer_kinds) or (self.layer_kind,)
        normalized_base_kinds = tuple(
            value if isinstance(value, LayerKind) else LayerKind(value)
            for value in base_kinds
        )
        if len(set(normalized_base_kinds)) != len(normalized_base_kinds):
            raise ValueError(f"layer contract has duplicate base layer kinds: {base_kinds}")
        object.__setattr__(self, "base_layer_kinds", normalized_base_kinds)
        expected_source = {
            LayerKind.DENSE: LayerDimensionSource.DENSE,
            LayerKind.ROUTED: LayerDimensionSource.ROUTED,
            LayerKind.SHARED: LayerDimensionSource.SHARED,
        }[self.layer_kind]
        if self.dimension_source is not expected_source:
            raise ValueError(
                f"{self.layer_kind.value} contract must use {expected_source.value}"
            )
        if self.activation_predicate is not None and not callable(self.activation_predicate):
            raise ValueError("layer contract activation_predicate must be callable")

    def is_active(self, profile: "ModelArchitectureProfile", config: Any) -> bool:
        if self.activation_predicate is None:
            return True
        return bool(self.activation_predicate(profile, config))

    @property
    def tp_mode(self) -> TensorParallelMode:
        return self.tensor_parallel_mode

    @property
    def ep_mode(self) -> ExpertParallelMode:
        return self.expert_parallel_mode

    def resolve_width(self, config: Any, *, mixed_model: bool = False) -> int:
        """Resolve this contract's width without coercing malformed values."""

        source_attributes = {
            LayerDimensionSource.DENSE: ("dense_mlp_hidden_dim", "intermediate_size"),
            LayerDimensionSource.ROUTED: (
                "routed_mlp_hidden_dim",
                "moe_intermediate_size",
                "mlp_hidden_dim",
            ),
            LayerDimensionSource.SHARED: (
                "share_expert_dim",
                "shared_expert_intermediate_size",
            ),
        }[self.dimension_source]
        value = next(
            (getattr(config, name, None) for name in source_attributes
             if getattr(config, name, None) is not None),
            None,
        )
        if (
            mixed_model
            and self.dimension_source is LayerDimensionSource.ROUTED
            and getattr(config, "routed_mlp_hidden_dim", None) is None
        ):
            raise ValueError(
                "routed layer width requires routed_mlp_hidden_dim for a mixed model"
            )
        if value is None and self.dimension_source is LayerDimensionSource.DENSE:
            if mixed_model:
                raise ValueError(
                    "dense layer width requires dense_mlp_hidden_dim for a mixed model"
                )
            value = getattr(config, "mlp_hidden_dim", None)
        if type(value) is not int or value <= 0:
            raise ValueError(
                f"{self.layer_kind.value} layer width must be a positive int, got {value!r}"
            )
        return value


@dataclass(frozen=True)
class ResolvedLayerContract:
    """Immutable typed layer contract after configuration resolution."""

    profile_id: str
    layer_id: int | None
    layer_kind: LayerKind
    dimension_source: LayerDimensionSource
    effective_ffn_width: int
    tensor_parallel_mode: TensorParallelMode
    expert_parallel_mode: ExpertParallelMode
    tensor_parallel_size: int | None = None
    expert_parallel_size: int | None = None
    operator_family_id: str | None = None
    operator_family_ids: tuple[str, ...] = ()
    tensor_parallel_sizes: tuple[int, ...] = ()
    selected_padded_ffn_width: int | None = None
    routing_runtime_path: str | None = None

    @property
    def width(self) -> int:
        return self.effective_ffn_width

    @property
    def tp_mode(self) -> TensorParallelMode:
        return self.tensor_parallel_mode

    @property
    def ep_mode(self) -> ExpertParallelMode:
        return self.expert_parallel_mode

    @property
    def is_expert_parallel(self) -> bool:
        return self.expert_parallel_mode is ExpertParallelMode.ON

    def semantic_identity(self) -> tuple[object, ...]:
        """Return semantic identity fields while ignoring physical layer occurrence."""

        return (
            self.profile_id,
            self.layer_kind.value,
            self.dimension_source.value,
            self.effective_ffn_width,
            self.tensor_parallel_mode.value,
            self.expert_parallel_mode.value,
            self.tensor_parallel_size,
            self.expert_parallel_size,
            self.operator_family_id,
            tuple(self.operator_family_ids),
            tuple(self.tensor_parallel_sizes),
            self.selected_padded_ffn_width,
        ) + ((self.routing_runtime_path,) if self.routing_runtime_path is not None else ())

    def is_semantically_equivalent(self, other: object) -> bool:
        return isinstance(other, ResolvedLayerContract) and self.semantic_identity() == other.semantic_identity()

    def typed_metadata_identity(self) -> dict[str, object]:
        """Return the canonical typed metadata fields for one operator row."""

        family_ids = self.operator_family_ids
        family_id = self.operator_family_id
        if not family_ids and family_id is not None:
            family_ids = (family_id,)
        if family_id is None and len(family_ids) == 1:
            family_id = family_ids[0]
        if family_id is None:
            raise ValueError(
                "typed metadata identity requires one operator family"
            )
        tp_sizes = self.tensor_parallel_sizes
        if not tp_sizes and self.tensor_parallel_size is not None:
            tp_sizes = (self.tensor_parallel_size,)
        padded_width = self.selected_padded_ffn_width
        if padded_width is None and self.tensor_parallel_size is not None:
            padded_width = _pad_width(self.effective_ffn_width, self.tensor_parallel_size)
        return {
            "profile_id": self.profile_id,
            "operator_family_id": family_id,
            "operator_family_ids": list(family_ids),
            "layer_kind": self.layer_kind.value,
            "dimension_source": self.dimension_source.value,
            "effective_ffn_width": self.effective_ffn_width,
            "tensor_parallel_mode": self.tensor_parallel_mode.value,
            "expert_parallel_mode": self.expert_parallel_mode.value,
            "selected_expert_parallel_size": self.expert_parallel_size,
            "tensor_parallel_sizes": list(tp_sizes),
            "selected_tensor_parallel_size": self.tensor_parallel_size,
            "selected_padded_ffn_width": padded_width,
        }


def _pad_width(width: int, tp_size: int) -> int:
    if type(tp_size) is not int or tp_size <= 0:
        raise ValueError(f"tensor parallel size must be positive, got {tp_size!r}")
    return ((width + tp_size - 1) // tp_size) * tp_size


def _dense_layer_contract_active(profile: "ModelArchitectureProfile", config: Any) -> bool:
    return not bool(getattr(config, "is_moe", False)) or profile._is_mixed_model(config)


def _routed_layer_contract_active(_profile: "ModelArchitectureProfile", config: Any) -> bool:
    return bool(getattr(config, "is_moe", False))


def _shared_layer_contract_active(profile: "ModelArchitectureProfile", config: Any) -> bool:
    if not bool(getattr(config, "is_moe", False)):
        return False
    supports = getattr(config, "supports_share_expert", None)
    return bool(supports()) if callable(supports) else profile.supports_share_expert(config)


def _default_layer_contracts(
    tensor_parallel_mode: TensorParallelMode = TensorParallelMode.FFN_TP,
) -> tuple[LayerContractSpec, ...]:
    return (
        LayerContractSpec(
            LayerKind.DENSE,
            LayerDimensionSource.DENSE,
            tensor_parallel_mode,
            operator_family_ids=("ffn",),
            activation_predicate=_dense_layer_contract_active,
        ),
        LayerContractSpec(
            LayerKind.ROUTED,
            LayerDimensionSource.ROUTED,
            TensorParallelMode.MOE_TP,
            ExpertParallelMode.ON,
            operator_family_ids=("moe",),
            activation_predicate=_routed_layer_contract_active,
        ),
        LayerContractSpec(
            LayerKind.SHARED,
            LayerDimensionSource.SHARED,
            tensor_parallel_mode,
            operator_family_ids=("share_expert",),
            base_layer_kinds=(LayerKind.ROUTED,),
            activation_predicate=_shared_layer_contract_active,
        ),
    )


@dataclass(frozen=True)
class AttentionLinearOpProfile:
    """Declarative linear-op profiling contract for attention-related ops."""

    sharded_impl: AttentionLinearOpImplementation
    sharded_ops: tuple[str, ...]
    replicated_ops: tuple[str, ...] = ()
    profiling_enabled: bool = True
    disabled_reason: str = ""

    def __post_init__(self) -> None:
        if type(self.profiling_enabled) is not bool:
            raise ValueError("linear attention profiling_enabled must be bool")
        if not self.profiling_enabled and not self.disabled_reason:
            raise ValueError("disabled linear attention profiling requires a reason")
        if not self.sharded_ops and self.replicated_ops:
            raise ValueError(
                "linear attention replicated_ops require nonempty sharded_ops"
            )
        if len(set(self.sharded_ops)) != len(self.sharded_ops):
            raise ValueError(
                f"linear attention sharded_ops contains duplicates: {self.sharded_ops}"
            )
        if len(set(self.replicated_ops)) != len(self.replicated_ops):
            raise ValueError(
                "linear attention replicated_ops contains duplicates: "
                f"{self.replicated_ops}"
            )

    def require_enabled_for_profiling(self) -> None:
        if not self.profiling_enabled:
            raise NotImplementedError(self.disabled_reason)

    def has_replicated_pre_projection(self, enabled_ops: set[str] | None) -> bool:
        """Return whether a replicated-only attention pre-projection path is needed."""

        if not self.replicated_ops or enabled_ops is None:
            return False
        return bool(set(self.replicated_ops).intersection(enabled_ops))

    @property
    def additional_sharded_ops(self) -> tuple[str, ...]:
        """Return architecture-specific sharded attention ops beyond the generic path."""

        generic_ops = ("attn_pre_proj", "attn_rope", "attn_post_proj")
        return tuple(op_name for op_name in self.sharded_ops if op_name not in generic_ops)


ArchitectureMatcher = Callable[[Any], bool]
StructuralPredicate = Callable[[Any], bool]
StructuralMessage = Callable[["ModelArchitectureProfile", Any], str]
AttentionShapeLogKind = Literal["mla", "mfa"]


@dataclass(frozen=True)
class StructuralRequirement:
    """Profile-owned validation rule for structural model config facts."""

    name: str
    predicate: StructuralPredicate
    message: StructuralMessage

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("structural requirement name must be non-empty")

    def validate(self, profile: "ModelArchitectureProfile", config: Any) -> None:
        try:
            passed = self.predicate(config)
        except ValueError as exc:
            raise ValueError(self.message(profile, config)) from exc
        if not passed:
            raise ValueError(self.message(profile, config))


@dataclass(frozen=True)
class ModelArchitectureProfile:
    """Declarative contract for model-specific architecture behavior."""

    profile_id: str
    display_name: str
    attention_linear_ops: AttentionLinearOpProfile
    expert_parallel_collective: ExpertParallelCollective
    target_embedded_mtp: bool = False
    predictor_attention_extra_ops: tuple[str, ...] = ()
    attention_shape_log_kind: AttentionShapeLogKind | None = None
    residual_add_policy: ResidualAddPolicy = ResidualAddPolicy.STANDARD
    skip_decode_ffn_attn_norm_residual: bool = False
    skip_decode_attn_residual: bool = False
    moe_tensor_parallel_allgather_op: str | None = None
    share_expert_tensor_parallel_allreduce_op: str | None = None
    always_supports_share_expert: bool = False
    counts_share_expert_param_memory: bool = False
    replicate_shared_expert_in_sequence_parallel: bool = False
    embedding_logits_collectives: bool = False
    gathered_topk_ids_dtype: Literal["int32", "int64"] | None = None
    dense_layers_use_shared_expert_rows: bool = True
    moe_gating_routing_runtime_path: str | None = None
    # Routing distributions that need a source frame and that this model's
    # serving path implements.
    source_routing_distributions: tuple[str, ...] = ()
    experimental: bool = False
    runtime_limitations: tuple[str, ...] = ()
    structural_requirements: tuple[StructuralRequirement, ...] = ()
    match: ArchitectureMatcher = field(default=lambda _config: False, repr=False, compare=False)
    layer_contracts: tuple[LayerContractSpec, ...] = field(
        default_factory=_default_layer_contracts
    )
    gemma_rms_norm_model_types: tuple[str, ...] = ()
    mxfp4_moe_model_types: tuple[str, ...] = ()
    linear_norm_impl: LinearNormImplementation = LinearNormImplementation.GENERIC
    ffn_activation_resolver: Callable[[Any, bool], tuple[str, float | None]] | None = field(
        default=None, repr=False, compare=False,
    )

    def __post_init__(self) -> None:
        if not self.profile_id:
            raise ValueError("model architecture profile_id must be non-empty")
        if not self.display_name:
            raise ValueError("model architecture display_name must be non-empty")
        if not self.attention_linear_ops.sharded_ops:
            requirement = _requires_attention_projection_ownership()
            if not any(
                item.name == requirement.name for item in self.structural_requirements
            ):
                object.__setattr__(
                    self, "structural_requirements",
                    (*self.structural_requirements, requirement),
                )
        if self.attention_shape_log_kind is not None and not self.attention_shape_log_kind:
            raise ValueError(
                "model architecture attention_shape_log_kind must be non-empty "
                "when provided"
            )
        unknown_predictor_ops = set(self.predictor_attention_extra_ops).difference(
            self.attention_linear_ops.sharded_ops
        )
        if unknown_predictor_ops:
            raise ValueError(
                "predictor_attention_extra_ops must be declared in attention_linear_ops.sharded_ops, "
                f"got unknown ops: {sorted(unknown_predictor_ops)}"
            )
        if not self.layer_contracts:
            raise ValueError(
                f"model architecture profile {self.profile_id!r} must declare layer contracts"
            )
        if any(
            not isinstance(limitation, str) or not limitation.strip()
            for limitation in self.runtime_limitations
        ):
            raise ValueError(
                "model architecture runtime_limitations must contain non-empty strings"
            )
        object.__setattr__(
            self,
            "runtime_limitations",
            tuple(str(limitation).strip() for limitation in self.runtime_limitations),
        )
        layer_kinds = [contract.layer_kind for contract in self.layer_contracts]
        if len(set(layer_kinds)) != len(layer_kinds):
            raise ValueError(
                f"model architecture profile {self.profile_id!r} declares duplicate layer kinds"
            )
        family_ids = [
            family_id
            for contract in self.layer_contracts
            for family_id in contract.operator_family_ids
        ]
        if len(set(family_ids)) != len(family_ids):
            raise ValueError(
                f"model architecture profile {self.profile_id!r} declares duplicate family ownership"
            )
        try:
            from frontier.operators.families import get_operator_family

            for family_id in family_ids:
                get_operator_family(family_id)
        except (ImportError, TypeError, ValueError) as exc:
            raise ValueError(
                f"model architecture profile {self.profile_id!r} references unknown operator family"
            ) from exc

    @classmethod
    def generic(
        cls,
        profile_id: str = "generic",
        match: ArchitectureMatcher | None = None,
    ) -> "ModelArchitectureProfile":
        return cls(
            profile_id=profile_id,
            display_name="Generic Transformer",
            attention_linear_ops=AttentionLinearOpProfile(
                sharded_impl=AttentionLinearOpImplementation.GENERIC,
                sharded_ops=(
                    "attn_pre_proj",
                    "attn_rope",
                    "attn_post_proj",
                ),
            ),
            expert_parallel_collective=ExpertParallelCollective.ALLTOALL,
            gemma_rms_norm_model_types=("qwen3_next",),
            match=match or (lambda _config: False),
        )

    @classmethod
    def step2_mini(
        cls,
        profile_id: str = "step2_mini",
        match: ArchitectureMatcher | None = None,
    ) -> "ModelArchitectureProfile":
        return cls(
            profile_id=profile_id,
            display_name="Step2Mini",
            attention_linear_ops=AttentionLinearOpProfile(
                sharded_impl=AttentionLinearOpImplementation.STEP2_MINI,
                sharded_ops=(
                    "attn_pre_proj",
                    "attn_rope",
                    "attn_post_proj",
                    "attn_inter_norm",
                    "attn_wq_proj",
                ),
            ),
            expert_parallel_collective=ExpertParallelCollective.ALLTOALL,
            target_embedded_mtp=True,
            predictor_attention_extra_ops=(
                "attn_inter_norm",
                "attn_wq_proj",
            ),
            always_supports_share_expert=True,
            counts_share_expert_param_memory=True,
            structural_requirements=_moe_share_expert_requirements(),
            match=match or _matches_step2_mini,
        )

    @classmethod
    def step3_text(
        cls,
        profile_id: str = "step3_text",
        match: ArchitectureMatcher | None = None,
    ) -> "ModelArchitectureProfile":
        return cls(
            profile_id=profile_id,
            display_name="Step3Text MFA",
            attention_linear_ops=AttentionLinearOpProfile(
                sharded_impl=AttentionLinearOpImplementation.STEP3_TEXT,
                sharded_ops=(
                    "attn_pre_proj",
                    "attn_rope",
                    "attn_post_proj",
                    "attn_pre_proj_wq",
                ),
                replicated_ops=(
                    "attn_pre_proj_qkv",
                    "attn_pre_proj_q_norm",
                ),
            ),
            expert_parallel_collective=ExpertParallelCollective.ALLTOALL,
            target_embedded_mtp=True,
            attention_shape_log_kind="mfa",
            residual_add_policy=ResidualAddPolicy.FFN_RESIDUAL_ONLY,
            skip_decode_ffn_attn_norm_residual=True,
            skip_decode_attn_residual=True,
            moe_tensor_parallel_allgather_op="moe_tensor_parallel_allgather",
            share_expert_tensor_parallel_allreduce_op=(
                "share_expert_tensor_parallel_allreduce"
            ),
            always_supports_share_expert=True,
            counts_share_expert_param_memory=True,
            structural_requirements=(
                *_moe_share_expert_requirements(),
                _requires_step3_mfa_attention_contract(),
            ),
            match=match or _matches_step3_text,
            layer_contracts=(
                LayerContractSpec(
                    LayerKind.DENSE,
                    LayerDimensionSource.DENSE,
                    TensorParallelMode.ATTENTION_TP,
                    operator_family_ids=("ffn",),
                    activation_predicate=_dense_layer_contract_active,
                ),
                LayerContractSpec(
                    LayerKind.ROUTED,
                    LayerDimensionSource.ROUTED,
                    TensorParallelMode.MOE_TP,
                    ExpertParallelMode.ON,
                    operator_family_ids=("moe",),
                    activation_predicate=_routed_layer_contract_active,
                ),
                LayerContractSpec(
                    LayerKind.SHARED,
                    LayerDimensionSource.SHARED,
                    TensorParallelMode.ATTENTION_TP,
                    operator_family_ids=("share_expert",),
                    base_layer_kinds=(LayerKind.ROUTED,),
                    activation_predicate=_shared_layer_contract_active,
                ),
            ),
        )

    @classmethod
    def qwen3_5_moe(
        cls,
        profile_id: str = "qwen3_5_moe",
        match: ArchitectureMatcher | None = None,
    ) -> "ModelArchitectureProfile":
        """Experimental Qwen3.5 hybrid GDN/full-attention profile."""

        return cls(
            profile_id=profile_id,
            display_name="Qwen3.5 MoE Hybrid GDN",
            attention_linear_ops=AttentionLinearOpProfile(
                sharded_impl=AttentionLinearOpImplementation.GENERIC,
                sharded_ops=("attn_pre_proj", "attn_rope", "attn_post_proj"),
            ),
            expert_parallel_collective=ExpertParallelCollective.ALLTOALL,
            experimental=True,
            gemma_rms_norm_model_types=("qwen3_5_moe_text",),
            mxfp4_moe_model_types=("qwen3_5_moe_text",),
            runtime_limitations=(
                "prefix cache unsupported",
                "speculative decoding and MTP unsupported",
                "GDN P-to-D transfer unsupported",
                "GDN end-to-end pipeline parallelism is limited to PP1",
                "GDN execution is limited to EP1 and attention-DP1",
                "GDN mixed-batch timing uses a temporary prefill approximation with a warning",
                "real SGLang router replay is not automatic",
                "MXFP4 MoE parameter memory uses a 2-byte approximation",
            ),
            structural_requirements=(
                _requires_qwen3_5_profile_identity(),
                _requires_qwen3_5_hybrid_gdn_contract(),
            ),
            match=match or _matches_qwen3_5_moe,
        )

    @classmethod
    def step5(cls) -> "ModelArchitectureProfile":
        """Step text backbone; native timing and serving qualification stay explicit."""
        return cls(
            profile_id="step5",
            display_name="Step-5 text sparse GQA",
            source_routing_distributions=("position_cyclic",),
            attention_linear_ops=AttentionLinearOpProfile(
                sharded_impl=AttentionLinearOpImplementation.GENERIC,
                # Native attention profiling owns every Step projection scope.
                sharded_ops=(),
            ),
            linear_norm_impl=LinearNormImplementation.STEP5,
            ffn_activation_resolver=_resolve_step5_ffn_activation,
            expert_parallel_collective=ExpertParallelCollective.ALLTOALL,
            counts_share_expert_param_memory=True,
            experimental=True,
            runtime_limitations=(
                "Step attention timing and complete request execution remain unqualified",
                "PD summary/tail transfer and graph replay remain unqualified",
                "MTP and multimodal execution are unsupported",
            ),
            structural_requirements=(StructuralRequirement(
                name="step5_text_configuration",
                predicate=_valid_step5_text_configuration,
                message=lambda _profile, _config: "Step text configuration is incomplete or unsupported",
            ),),
            match=lambda config: _normalized_attr(config, "model_type") == "step5",
            layer_contracts=tuple(
                replace(contract, operator_family_ids=("share_expert", "step5_ffn"))
                if contract.layer_kind is LayerKind.SHARED else contract
                for contract in _default_layer_contracts(TensorParallelMode.ATTENTION_TP)
            ),
        )

    @classmethod
    def glm_moe_dsa(cls) -> "ModelArchitectureProfile":
        """GLM sparse-MLA backbone identity with measured DSA coverage."""

        return cls(
            profile_id="glm_moe_dsa",
            gathered_topk_ids_dtype="int32",
            embedding_logits_collectives=True,
            dense_layers_use_shared_expert_rows=False,
            moe_gating_routing_runtime_path="grouped_topk_sigmoid",
            display_name="GLM MoE DSA",
            attention_linear_ops=AttentionLinearOpProfile(
                sharded_impl=AttentionLinearOpImplementation.GENERIC,
                sharded_ops=("attn_pre_proj", "attn_rope", "attn_post_proj"),
            ),
            expert_parallel_collective=ExpertParallelCollective.ALLTOALL,
            counts_share_expert_param_memory=True,
            # vLLM v0.28 builds DeepseekV2MoE shared experts with disable_tp
            # under sequence-parallel MoE (EP, TP>1, DP>1).
            replicate_shared_expert_in_sequence_parallel=True,
            experimental=True,
            runtime_limitations=(
                "DSA timing requires measured workload coverage; native "
                "parameter-storage qualification and full-model calibration remain incomplete",
                "shared-expert overlap and native end-to-end timing remain unqualified",
            ),
            match=lambda config: (
                _normalized_attr(config, "model_type") == "glm_moe_dsa"
            ),
            layer_contracts=_default_layer_contracts(TensorParallelMode.ATTENTION_TP),
        )

    @classmethod
    def deepseek_v4(cls) -> "ModelArchitectureProfile":
        """V4 backbone identity with its measured execution scope explicit."""

        return cls(
            profile_id="deepseek_v4",
            gathered_topk_ids_dtype="int64",
            display_name="DeepSeek-V4",
            attention_linear_ops=AttentionLinearOpProfile(
                sharded_impl=AttentionLinearOpImplementation.GENERIC,
                sharded_ops=("attn_pre_proj", "attn_rope", "attn_post_proj"),
            ),
            expert_parallel_collective=ExpertParallelCollective.ALLTOALL,
            counts_share_expert_param_memory=True,
            replicate_shared_expert_in_sequence_parallel=True,
            ffn_activation_resolver=lambda config, _share_expert: ("silu", config.swiglu_limit),
            experimental=True,
            runtime_limitations=(
                "trained operator execution supports MONOLITHIC, PREFILL and unified DECODE "
                "on measured H200 coordinates; dsv4_step_cost.json is diagnostic only",
                "PD-AF, prefix caching, speculative decoding / MTP and CPU-overhead modeling are unsupported",
                "sampling measures MONOLITHIC and unified DECODE requests with min_tokens=max_tokens "
                "(logits processing on) and PREFILL requests from the vLLM 0.28 PD proxy without min_tokens "
                "(logits processing off); other sampling parameters are unmeasured",
            ),
            match=lambda config: (
                _normalized_attr(config, "model_type") == "deepseek_v4"
            ),
            # The non-sequence-parallel projection contract is metadata only;
            # native SP replicates shared weights.
            layer_contracts=_default_layer_contracts(TensorParallelMode.ATTENTION_TP),
        )

    def require_gathered_topk_ids_dtype(self) -> str:
        """Require the architecture-owned ids dtype when building SP dispatch."""
        if self.gathered_topk_ids_dtype is None:
            raise ValueError(
                f"SP EP dispatch requires gathered_topk_ids_dtype for profile {self.profile_id}"
            )
        return self.gathered_topk_ids_dtype

    def resolve_ffn_activation(
        self, config: Any, *, share_expert: bool,
    ) -> tuple[str, float | None]:
        """Return the linear producer's activation and optional SwiGLU clamp."""
        if self.ffn_activation_resolver is None:
            return "silu", None
        return self.ffn_activation_resolver(config, share_expert)

    def validate_structural_requirements(self, config: Any) -> None:
        """Validate profile-owned structural requirements against a config."""

        for requirement in self.structural_requirements:
            requirement.validate(self, config)
        if self.attention_shape_log_kind == "mla":
            _requires_attention_family("latent_mla_attention").validate(self, config)

    def supports_share_expert(self, config: Any) -> bool:
        """Return whether this architecture exposes a shared expert FFN path."""

        if self.always_supports_share_expert:
            return True
        return bool(getattr(config, "is_moe", False)) and int(
            getattr(config, "share_expert_dim", 0) or 0
        ) > 0

    def iter_active_layer_contracts(self, config: Any) -> tuple[LayerContractSpec, ...]:
        """Return the profile-owned contracts active for a model config."""

        if config is None:
            raise ValueError("model config is required for layer contract resolution")
        return tuple(
            contract
            for contract in self.layer_contracts
            if contract.is_active(self, config)
        )

    def get_layer_contract(self, layer_kind: LayerKind | str) -> LayerContractSpec:
        if not isinstance(layer_kind, LayerKind):
            try:
                layer_kind = LayerKind(layer_kind)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Unknown layer kind: {layer_kind!r}") from exc
        for contract in self.layer_contracts:
            if contract.layer_kind is layer_kind:
                return contract
        raise ValueError(
            f"Profile {self.profile_id!r} does not declare layer kind {layer_kind.value!r}"
        )

    def get_layer_contract_for_family(self, family_id: str) -> LayerContractSpec:
        if not isinstance(family_id, str) or not family_id:
            raise ValueError("operator family ID must be a non-empty string")
        matches = tuple(
            contract
            for contract in self.layer_contracts
            if family_id in contract.operator_family_ids
        )
        if len(matches) != 1:
            raise ValueError(
                f"Profile {self.profile_id!r} declares {len(matches)} contracts for family {family_id!r}"
            )
        return matches[0]

    def uses_sequence_parallel_moe(
        self,
        attention_tp_size: int | None,
        attention_dp_size: int | None,
        num_pipeline_stages: int | None,
        expert_parallel_size: int | None,
        moe_all2all_backend: str | None,
    ) -> bool:
        """Select vLLM's sequence-parallel MoE with allgather/reduce-scatter."""

        return (
            self.replicate_shared_expert_in_sequence_parallel
            and moe_all2all_backend == ALLGATHER_REDUCESCATTER_BACKEND
            and num_pipeline_stages == 1
            and attention_tp_size is not None and attention_tp_size > 1
            and attention_dp_size is not None and attention_dp_size > 1
            and expert_parallel_size is not None and expert_parallel_size > 1
        )

    def moe_dispatch(
        self,
        attention_tp_size: int | None,
        attention_dp_size: int | None,
        num_pipeline_stages: int | None,
        expert_parallel_size: int | None,
        moe_all2all_backend: str | None,
    ) -> MoEDispatch:
        """Classify the MoE token exchange for one topology and all-to-all backend."""

        if self.uses_sequence_parallel_moe(
            attention_tp_size, attention_dp_size, num_pipeline_stages,
            expert_parallel_size, moe_all2all_backend,
        ):
            return MoEDispatch.SEQUENCE_PARALLEL
        if moe_all2all_backend == ALLGATHER_REDUCESCATTER_BACKEND:
            return MoEDispatch.DP_GROUP
        return MoEDispatch.EP_ALLTOALL

    def resolve_layer_contract(
        self,
        config: Any,
        *,
        layer_id: int | None = None,
        layer_kind: LayerKind | str | None = None,
        operator_name: str | None = None,
        attention_tp_size: int | None = None,
        attn_tp_size: int | None = None,
        attention_dp_size: int | None = None,
        num_pipeline_stages: int | None = None,
        moe_tp_size: int | None = None,
        ffn_tp_size: int | None = None,
        tensor_parallel_size: int | None = None,
        expert_parallel_size: int | None = None,
        ep_size: int | None = None,
        moe_all2all_backend: str | None = None,
    ) -> ResolvedLayerContract:
        """Resolve layer kind, width, and parallel domains from one profile."""

        if config is None:
            raise ValueError("model config is required for layer contract resolution")
        for name, value in (
            ("attention_tp_size", attention_tp_size),
            ("attn_tp_size", attn_tp_size),
            ("attention_dp_size", attention_dp_size),
            ("num_pipeline_stages", num_pipeline_stages),
            ("moe_tp_size", moe_tp_size),
            ("ffn_tp_size", ffn_tp_size),
            ("tensor_parallel_size", tensor_parallel_size),
            ("expert_parallel_size", expert_parallel_size),
            ("ep_size", ep_size),
        ):
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{name} must be a positive int, got {value!r}")
        if attention_tp_size is not None and attn_tp_size is not None:
            if attention_tp_size != attn_tp_size:
                raise ValueError("attention_tp_size and attn_tp_size disagree")
        attention_tp_size = attention_tp_size or attn_tp_size
        if expert_parallel_size is not None and ep_size is not None:
            if expert_parallel_size != ep_size:
                raise ValueError("expert_parallel_size and ep_size disagree")
        expert_parallel_size = expert_parallel_size or ep_size

        if layer_id is not None:
            if type(layer_id) is not int:
                raise ValueError(f"layer_id must be an int, got {layer_id!r}")
            num_layers = getattr(config, "num_layers", None)
            if type(num_layers) is not int or num_layers <= 0:
                raise ValueError("config must declare a positive num_layers")
            if layer_id < 0 or layer_id >= num_layers:
                raise ValueError(f"layer_id {layer_id} out of range [0, {num_layers})")
        if layer_kind is not None and not isinstance(layer_kind, LayerKind):
            try:
                layer_kind = LayerKind(layer_kind)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Unknown layer kind: {layer_kind!r}") from exc

        operator_family_id = None
        operator_contract = None
        operator_ep_agnostic = False
        if operator_name is not None:
            if not isinstance(operator_name, str) or not operator_name:
                raise ValueError("operator_name must be a non-empty string")
            try:
                from frontier.operators.binding import bind_operator_query

                operator_binding = bind_operator_query(operator_name)
                operator_family_id = operator_binding.family_id
                # EP semantics belong to the operator registry, not to the
                # layer kind.  A routed family can contain both EP-agnostic
                # routing work and EP-sensitive grouped GEMM.
                operator_ep_agnostic = bool(operator_binding.operator.ep_agnostic)
            except (ImportError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Unable to bind operator {operator_name!r} to a layer contract"
                ) from exc
            operator_contract = self.get_layer_contract_for_family(operator_family_id)

        if layer_kind is not None:
            kind_contract = self.get_layer_contract(layer_kind)
            if operator_contract is not None and kind_contract is not operator_contract:
                raise ValueError("layer_kind conflicts with operator_name contract")
            operator_contract = kind_contract

        config_kind = self._resolve_config_layer_kind(config, layer_id)
        mixed_model = self._is_mixed_model(config)
        if operator_contract is not None:
            if operator_contract.layer_kind in (LayerKind.ROUTED, LayerKind.SHARED) and not bool(
                getattr(config, "is_moe", False)
            ):
                raise ValueError(
                    f"{operator_contract.layer_kind.value} operator requires an MoE model"
                )
            if layer_id is not None and config_kind not in operator_contract.base_layer_kinds:
                allowed = ", ".join(kind.value for kind in operator_contract.base_layer_kinds)
                raise ValueError(
                    f"operator {operator_name!r} requires base layer kind {allowed}; "
                    f"layer_id={layer_id} is {config_kind.value}"
                )
            if operator_contract.layer_kind is LayerKind.SHARED:
                supports = getattr(config, "supports_share_expert", None)
                if callable(supports) and not bool(supports()):
                    raise ValueError("shared-expert operator requires shared-expert support")
            selected_kind = operator_contract.layer_kind
        elif layer_id is not None:
            selected_kind = config_kind
        elif mixed_model:
            raise ValueError("mixed-model resolution requires layer_id or operator_name")
        else:
            selected_kind = config_kind

        spec = operator_contract or self.get_layer_contract(selected_kind)
        if not spec.is_active(self, config):
            raise ValueError(
                f"{spec.layer_kind.value} layer contract is inactive for profile {self.profile_id!r}"
            )
        width = spec.resolve_width(config, mixed_model=mixed_model)
        tp_mode = spec.tensor_parallel_mode
        if (
            selected_kind is LayerKind.SHARED
            and self.uses_sequence_parallel_moe(
                attention_tp_size, attention_dp_size,
                num_pipeline_stages, expert_parallel_size, moe_all2all_backend,
            )
        ):
            tp_mode = TensorParallelMode.REPLICATED
        if tp_mode is TensorParallelMode.REPLICATED:
            selected_tp = 1
        elif tp_mode is TensorParallelMode.ATTENTION_TP:
            selected_tp = attention_tp_size
        elif tp_mode is TensorParallelMode.MOE_TP:
            selected_tp = moe_tp_size
        elif tp_mode is TensorParallelMode.FFN_TP:
            selected_tp = ffn_tp_size if ffn_tp_size is not None else attention_tp_size
        else:
            raise ValueError(f"Unsupported tensor parallel mode: {tp_mode!r}")
        if tensor_parallel_size is not None and selected_tp is not None and tensor_parallel_size != selected_tp:
            raise ValueError("tensor_parallel_size conflicts with the selected domain TP")
        selected_tp = tensor_parallel_size if tensor_parallel_size is not None else selected_tp
        if selected_tp is not None and tp_mode is not TensorParallelMode.REPLICATED:
            if width % selected_tp != 0:
                raise ValueError(
                    f"{selected_kind.value} width {width} must be divisible by TP={selected_tp}"
                )

        if spec.expert_parallel_mode is ExpertParallelMode.ON:
            num_experts = getattr(config, "num_experts", None)
            if type(num_experts) is not int or num_experts <= 0:
                raise ValueError("routed contract requires a positive num_experts")
            if expert_parallel_size is not None and num_experts % expert_parallel_size != 0:
                raise ValueError(
                    f"num_experts ({num_experts}) must be divisible by EP={expert_parallel_size}"
                )
            if operator_ep_agnostic:
                # Keep validating the runtime topology above, but omit EP from
                # the selected estimator identity for operations whose timing
                # is independent of expert placement.
                expert_parallel_size = None
        else:
            expert_parallel_size = None

        domain_sizes = ()
        if selected_tp is not None:
            domain_sizes = (selected_tp,)
        return ResolvedLayerContract(
            profile_id=self.profile_id,
            layer_id=layer_id,
            layer_kind=selected_kind,
            dimension_source=spec.dimension_source,
            effective_ffn_width=width,
            tensor_parallel_mode=tp_mode,
            expert_parallel_mode=spec.expert_parallel_mode,
            tensor_parallel_size=selected_tp,
            expert_parallel_size=expert_parallel_size,
            operator_family_id=operator_family_id,
            operator_family_ids=spec.operator_family_ids,
            tensor_parallel_sizes=domain_sizes,
            selected_padded_ffn_width=(
                _pad_width(width, selected_tp) if selected_tp is not None else None
            ),
        )

    @classmethod
    def _is_mixed_model(cls, config: Any) -> bool:
        if not bool(getattr(config, "is_moe", False)):
            return False
        num_layers = getattr(config, "num_layers", None)
        if type(num_layers) is not int or num_layers <= 0:
            if any(
                callable(getattr(config, name, None))
                for name in ("get_moe_layer_ids", "is_moe_layer")
            ) or getattr(config, "moe_layers_enum", None) is not None:
                raise ValueError("moe layer validation requires a positive num_layers")
            return False
        ids = cls._resolve_moe_layer_ids(config)
        return 0 < len(ids) < num_layers

    @classmethod
    def _resolve_moe_layer_ids(cls, config: Any) -> tuple[int, ...]:
        """Resolve one canonical MoE layer set and verify custom adapters."""

        num_layers = getattr(config, "num_layers", None)
        if type(num_layers) is not int or num_layers <= 0:
            raise ValueError("moe layer validation requires a positive num_layers")
        getter = getattr(config, "get_moe_layer_ids", None)
        predicate = getattr(config, "is_moe_layer", None)
        if callable(getter):
            try:
                typed_getter = cast(Callable[[], Iterable[int]], getter)
                raw_ids = tuple(typed_getter())
            except TypeError as exc:
                raise ValueError("get_moe_layer_ids() must return an iterable") from exc
            if any(type(layer_id) is not int for layer_id in raw_ids):
                raise ValueError("get_moe_layer_ids() must return integer layer IDs")
            if len(set(raw_ids)) != len(raw_ids):
                raise ValueError("get_moe_layer_ids() returned duplicate layer IDs")
            if any(layer_id < 0 or layer_id >= num_layers for layer_id in raw_ids):
                raise ValueError(
                    f"get_moe_layer_ids() returned an out-of-range layer ID for [0, {num_layers})"
                )
            canonical = tuple(sorted(raw_ids))
            if callable(predicate):
                predicate_ids = tuple(
                    layer_id for layer_id in range(num_layers) if bool(predicate(layer_id))
                )
                if predicate_ids != canonical:
                    raise ValueError(
                        "custom MoE layer getter and predicate disagree: "
                        f"get_moe_layer_ids={list(canonical)}, is_moe_layer={list(predicate_ids)}"
                    )
            return canonical
        if callable(predicate):
            return tuple(
                layer_id for layer_id in range(num_layers) if bool(predicate(layer_id))
            )
        return parse_moe_layer_ids(getattr(config, "moe_layers_enum", None), num_layers)

    @classmethod
    def _resolve_config_layer_kind(cls, config: Any, layer_id: int | None) -> LayerKind:
        if not bool(getattr(config, "is_moe", False)):
            return LayerKind.DENSE
        if layer_id is None:
            return LayerKind.ROUTED
        ids = cls._resolve_moe_layer_ids(config)
        return LayerKind.ROUTED if layer_id in ids else LayerKind.DENSE

    def uses_expert_parallel_alltoall(
        self,
        cluster_type: ClusterType,
        expected_ep_size: int,
    ) -> bool:
        """Return whether EP synchronization should use alltoall semantics."""

        if self.expert_parallel_collective is not ExpertParallelCollective.ALLTOALL:
            return False
        return cluster_type in (
            ClusterType.PREFILL,
            ClusterType.DECODE,
            ClusterType.DECODE_FFN,
            ClusterType.MONOLITHIC,
        )


def _model_identifier(config: Any) -> str:
    identifier_parts = []
    get_name = getattr(config, "get_name", None)
    if callable(get_name):
        identifier_parts.append(f"name={get_name()}")
    for attr_name in ("_model_name", "name", "model_type", "model_arch"):
        attr_value = getattr(config, attr_name, None)
        if attr_value:
            identifier_parts.append(f"{attr_name}={attr_value}")
    if not identifier_parts:
        return "unknown model"
    return ", ".join(str(part) for part in identifier_parts)


def _moe_share_expert_requirements() -> tuple[StructuralRequirement, ...]:
    return (
        StructuralRequirement(
            name="requires_moe",
            predicate=lambda config: bool(getattr(config, "is_moe", False)),
            message=lambda profile, config: (
                f"{profile.display_name} profile {profile.profile_id} "
                f"requires is_moe=True. Model: {_model_identifier(config)}"
            ),
        ),
        StructuralRequirement(
            name="requires_share_expert_dim",
            predicate=lambda config: getattr(config, "share_expert_dim", None)
            is not None,
            message=lambda profile, config: (
                f"{profile.display_name} profile {profile.profile_id} "
                f"requires share_expert_dim. Model: {_model_identifier(config)}"
            ),
        ),
    )


def _requires_attention_projection_ownership() -> StructuralRequirement:
    def predicate(config: Any) -> bool:
        from frontier.attention.model_binding import resolve_runtime_attention_family

        projections = resolve_runtime_attention_family(config).projection_ops()
        return bool(projections) and all(
            operator.projection_ownership
            is ProjectionOwnership.INSIDE_ATTENTION_PHYSICAL_SCOPE
            for operator in projections
        )

    return StructuralRequirement(
        name="attention_projection_ownership",
        predicate=predicate,
        message=lambda profile, _config: (
            f"Profile {profile.profile_id} with no linear attention operators requires "
            "all attention projections inside the attention physical scope"
        ),
    )


def _requires_attention_family(expected_family_id: str) -> StructuralRequirement:
    def predicate(config: Any) -> bool:
        from frontier.attention.model_binding import bind_attention_family

        return bind_attention_family(config).family_id == expected_family_id

    def message(profile: ModelArchitectureProfile, config: Any) -> str:
        from frontier.attention.model_binding import bind_attention_family

        try:
            actual_family_id = bind_attention_family(config).family_id
        except ValueError as exc:
            actual_family_id = f"invalid attention binding ({exc})"
        return (
            f"{profile.display_name} profile {profile.profile_id} requires "
            f"attention family {expected_family_id}, got {actual_family_id}. "
            f"Model: {_model_identifier(config)}"
        )

    return StructuralRequirement(
        name=f"requires_attention_family_{expected_family_id}",
        predicate=predicate,
        message=message,
    )


def _requires_step3_mfa_attention_contract() -> StructuralRequirement:
    def predicate(config: Any) -> bool:
        from frontier.attention.model_binding import bind_attention_family

        binding = bind_attention_family(config)
        return (
            bool(getattr(config, "use_mfa", False))
            and binding.family_id == "dense_attention"
            and binding.variant_id == "mqa"
        )

    def message(profile: ModelArchitectureProfile, config: Any) -> str:
        from frontier.attention.model_binding import bind_attention_family

        try:
            binding = bind_attention_family(config)
            actual = f"{binding.family_id}/{binding.variant_id}"
        except ValueError as exc:
            actual = f"invalid attention binding ({exc})"
        return (
            f"{profile.display_name} profile {profile.profile_id} requires "
            "use_mfa=True with dense_attention/mqa attention binding, got "
            f"{actual}. Model: {_model_identifier(config)}"
        )

    return StructuralRequirement(
        name="requires_step3_mfa_attention_contract",
        predicate=predicate,
        message=message,
    )


def _valid_step5_text_configuration(config: Any) -> bool:
    from frontier.attention.step5 import validate_step5_config

    validate_step5_config(config)
    return True


def _resolve_step5_ffn_activation(config: Any, share_expert: bool) -> tuple[str, float | None]:
    from frontier.attention.step5 import describe_step5_layer

    routed_layers = set(config.get_moe_layer_ids())
    layer_ids = tuple(
        layer_id for layer_id in range(config.num_layers)
        if (layer_id in routed_layers) == share_expert
    )
    if not layer_ids:
        raise ValueError("Step FFN activation requires layers in the selected dense/shared partition")
    metadata = describe_step5_layer(
        config, layer_ids[0], attention_tp_size=1, moe_tp_size=1, expert_parallel_size=1,
    )
    limits = {float(config.swiglu_limits_shared[layer_id]) for layer_id in layer_ids}
    if len(limits) != 1:
        raise ValueError("Cannot profile heterogeneous Step dense/shared SwiGLU limits in one row")
    if metadata.dense_swiglu_limit == 0:
        return "silu", None
    return "swiglustep", metadata.dense_swiglu_limit


def _normalized_attr(config: Any, attr_name: str) -> str:
    return str(getattr(config, attr_name, None) or "").lower()


def _matches_step2_mini(config: Any) -> bool:
    return _normalized_attr(config, "model_arch") == "step2_mini" or _normalized_attr(
        config, "model_type"
    ) == "step2_mini"


def _matches_step3_text(config: Any) -> bool:
    return _normalized_attr(config, "model_type") == "step3_text"


def _has_qwen3_5_identity(config: Any, model_type: str) -> bool:
    """Match raw identity without resolving profiles or validating topology."""
    if model_type:
        return model_type == "qwen3_5_moe_text"
    architectures = getattr(config, "architectures", None) or ()
    return any(
        str(value).strip().lower() == "qwen3_5moeforcausallm"
        for value in architectures
    )


def _matches_qwen3_5_moe(config: Any) -> bool:
    return _has_qwen3_5_identity(config, _normalized_attr(config, "model_type"))


def is_qwen3_5_profile_config(config: Any) -> bool:
    """Recognize topology identity, rejecting an explicit conflicting profile.

    Topology input normalization also strips whitespace; registry matching
    deliberately retains its existing lowercase-only normalization.
    """
    model_type = _normalized_attr(config, "model_type").strip()
    profile_id = _normalized_attr(config, "model_architecture_profile").strip()
    if profile_id == "qwen3_5_moe":
        if model_type and not _has_qwen3_5_identity(config, model_type):
            raise ValueError(
                "qwen3_5_moe profile requires model_type='qwen3_5_moe_text'; "
                f"got {model_type!r}"
            )
        return True
    return _has_qwen3_5_identity(config, model_type)


def _requires_qwen3_5_profile_identity() -> StructuralRequirement:
    def predicate(config: Any) -> bool:
        model_type = _normalized_attr(config, "model_type")
        return _has_qwen3_5_identity(config, model_type) or (
            not model_type
            and _normalized_attr(config, "model_architecture_profile") == "qwen3_5_moe"
        )

    return StructuralRequirement(
        name="requires_qwen3_5_profile_identity",
        predicate=predicate,
        message=lambda profile, config: (
            f"{profile.display_name} profile {profile.profile_id} requires "
            "model_type='qwen3_5_moe_text' or the exact "
            "Qwen3_5MoeForCausalLM architecture; "
            f"model_type={getattr(config, 'model_type', None)!r}"
        ),
    )


def _requires_qwen3_5_hybrid_gdn_contract() -> StructuralRequirement:
    def predicate(config: Any) -> bool:
        get_gdn_config = getattr(config, "get_gdn_config", None)
        get_num_gdn_layers = getattr(config, "get_num_gdn_layers", None)
        get_num_full_attention_layers = getattr(
            config, "get_num_full_attention_layers", None
        )
        return bool(
            getattr(config, "is_moe", False)
            and callable(get_gdn_config)
            and get_gdn_config() is not None
            and callable(get_num_gdn_layers)
            and int(get_num_gdn_layers()) > 0
            and callable(get_num_full_attention_layers)
            and int(get_num_full_attention_layers()) > 0
        )

    return StructuralRequirement(
        name="requires_qwen3_5_hybrid_gdn_contract",
        predicate=predicate,
        message=lambda profile, config: (
            f"{profile.display_name} profile {profile.profile_id} requires an "
            "MoE model with complete GDN dimensions and both GDN and "
            f"full-attention layers; model={_model_identifier(config)}"
        ),
    )


class ModelArchitectureRegistry:
    """Ordered plugin registry for model architecture profiles."""

    def __init__(self) -> None:
        self._profiles_by_id: OrderedDict[str, ModelArchitectureProfile] = OrderedDict()
        self._warned_experimental_profiles: set[str] = set()

    def register(self, profile: ModelArchitectureProfile) -> None:
        if profile.profile_id in self._profiles_by_id:
            raise ValueError(f"Duplicate model architecture profile: {profile.profile_id}")
        if profile.expert_parallel_collective is not ExpertParallelCollective.ALLTOALL:
            raise ValueError(
                "Model architecture profiles must declare "
                "expert_parallel_collective=ALLTOALL: "
                f"{profile.profile_id} declares {profile.expert_parallel_collective.value}"
            )
        self._profiles_by_id[profile.profile_id] = profile

    def get(self, profile_id: str) -> ModelArchitectureProfile:
        try:
            return self._profiles_by_id[profile_id]
        except KeyError as exc:
            raise ValueError(f"Unknown model architecture profile: {profile_id}") from exc

    def iter_profiles(self) -> tuple[ModelArchitectureProfile, ...]:
        return tuple(self._profiles_by_id.values())

    def uses_gemma_rms_norm(self, model_type: str | None) -> bool:
        """Match declared native norm types exactly, without profile resolution."""
        return any(
            model_type in profile.gemma_rms_norm_model_types
            for profile in self.iter_profiles()
        )

    def supports_mxfp4_moe(self, model_type: str | None) -> bool:
        """Match declared native MXFP4 types exactly, without normalization."""
        return any(
            model_type in profile.mxfp4_moe_model_types
            for profile in self.iter_profiles()
        )

    def resolve(self, config: Any) -> ModelArchitectureProfile:
        explicit_profile = getattr(config, "model_architecture_profile", None)
        if explicit_profile:
            profile = self.get(str(explicit_profile).lower())
            return self._announce_experimental(profile, config)
        for profile in self.iter_profiles():
            if profile.match(config):
                return self._announce_experimental(profile, config)
        generic_profile = self.get("generic")
        logger.warning(
            "Model architecture profile fallback selected generic for %s",
            _model_identifier(config),
        )
        return generic_profile

    def _announce_experimental(
        self, profile: ModelArchitectureProfile, config: Any
    ) -> ModelArchitectureProfile:
        if profile.experimental and profile.profile_id not in self._warned_experimental_profiles:
            self._warned_experimental_profiles.add(profile.profile_id)
            limitations = "; ".join(profile.runtime_limitations)
            logger.warning(
                "Experimental model architecture profile selected: %s (%s). "
                "Runtime limitations: %s",
                profile.profile_id,
                _model_identifier(config),
                limitations or "none declared",
            )
        return profile


MODEL_ARCHITECTURE_REGISTRY = ModelArchitectureRegistry()
for _profile in (
    ModelArchitectureProfile.step3_text(),
    ModelArchitectureProfile.step5(),
    ModelArchitectureProfile.step2_mini(),
    ModelArchitectureProfile.qwen3_5_moe(),
    ModelArchitectureProfile.glm_moe_dsa(),
    ModelArchitectureProfile.deepseek_v4(),
    ModelArchitectureProfile.generic(),
):
    MODEL_ARCHITECTURE_REGISTRY.register(_profile)


def get_model_architecture_profile(config: Any) -> ModelArchitectureProfile:
    """Resolve a profile from the config's current declarative state.

    Runtime ``BaseModelConfig`` consumers use the config-owned accessor so one
    simulation instance retains its construction-time resolved identity.
    """

    return MODEL_ARCHITECTURE_REGISTRY.resolve(config)
