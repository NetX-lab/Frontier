from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import hashlib
import json
import os

from frontier.attention.model_binding import resolve_runtime_attention_family, resolve_attention_topology
from frontier.attention.gdn import (
    GatedDeltaNetConfig,
    LayerAttentionSpec,
    SequenceMixerType,
)
from frontier.attention.ops import AttentionMemoryLayout
from frontier.config.base_fixed_config import BaseFixedConfig
from frontier.config.precision_type import PrecisionType
from frontier.logger import init_logger
from frontier.model_architectures import (
    MODEL_ARCHITECTURE_REGISTRY,
    get_model_architecture_profile,
)
from frontier.types import ActivationType, NormType

logger = init_logger(__name__)


# ============================================================================
# Quantization Configuration Types
# ============================================================================

@dataclass
class QuantizationConfig:
    """Configuration for model quantization, aligned with stepfun-vllm Fp8Config semantics.

    Attributes:
        quant_method: Canonical quantization precision (for example, "fp8" or "fp4")
        activation_scheme: Activation quantization scheme ("dynamic" or "static")
        is_checkpoint_fp8_serialized: Whether checkpoint has pre-quantized FP8 weights
        weight_block_size: Block dimensions for block-wise quantization, e.g., (128, 128)
        ignored_layers: Layer prefixes to skip quantization (e.g., ["lm_head", "router"])
    """
    quant_method: Optional[str] = None
    activation_scheme: Optional[str] = None
    is_checkpoint_fp8_serialized: bool = False
    weight_block_size: Optional[Tuple[int, int]] = None
    ignored_layers: List[str] = field(default_factory=list)
    quantized_operations: Optional[List[str]] = None
    scale_fmt: Optional[str] = field(default=None, metadata={"omit_if_none": True})

    @property
    def fmt(self) -> Optional[str]:
        """The existing FP8 precision contract uses E4M3 values."""
        return "e4m3" if self.quant_method == "fp8" else None

    @staticmethod
    def _normalize_quant_method(quant_method: Optional[str]) -> Optional[str]:
        if quant_method is None:
            return None
        normalized = str(quant_method).strip().lower()
        alias_map = {
            "fbgemm_fp8": "fp8",
        }
        return alias_map.get(normalized, normalized)

    def __post_init__(self):
        """Validate quantization configuration and enforce stepfun-vllm constraints."""
        self.quant_method = self._normalize_quant_method(self.quant_method)

        # Validate quant_method
        valid_quant_methods = {None, "fp8", "fp4"}
        if self.quant_method not in valid_quant_methods:
            raise ValueError(
                f"Invalid quant_method '{self.quant_method}'. "
                f"Must be one of: {valid_quant_methods}"
            )

        if self.quantized_operations is not None:
            if not all(
                isinstance(operation, str) and operation.strip()
                for operation in self.quantized_operations
            ):
                raise ValueError(
                    "quantized_operations must contain non-empty operation names"
                )
            self.quantized_operations = list(
                dict.fromkeys(operation.strip() for operation in self.quantized_operations)
            )

        # Validate activation_scheme
        valid_schemes = {None, "dynamic", "static"}
        if self.activation_scheme not in valid_schemes:
            raise ValueError(
                f"Invalid activation_scheme '{self.activation_scheme}'. "
                f"Must be one of: {valid_schemes}"
            )

        # stepfun-vllm constraint: block-wise FP8 requires specific configuration
        # See: stepfun-vllm/vllm/model_executor/layers/quantization/fp8.py lines 76-89
        if self.quant_method == "fp8" and self.weight_block_size is not None:
            if not self.is_checkpoint_fp8_serialized:
                raise ValueError(
                    "Block-wise FP8 quantization (weight_block_size is set) requires "
                    "is_checkpoint_fp8_serialized=True."
                )
            if self.activation_scheme != "dynamic":
                raise ValueError(
                    "Block-wise FP8 quantization (weight_block_size is set) requires "
                    f"activation_scheme='dynamic', got '{self.activation_scheme}'."
                )

    def get_quant_signature(self) -> str:
        """Generate a stable, hashable signature for this quantization configuration.

        This signature is used for:
        1. Profiling CSV metadata
        2. Training data filtering (strict match)
        3. Model cache key
        4. Predictor model family selection

        Returns:
            A stable string identifier for this quantization configuration.
        """
        if self.quant_method is None:
            return "none"

        # Build a canonical representation
        parts = [
            f"method={self.quant_method}",
            f"act={self.activation_scheme or 'none'}",
            f"serialized={self.is_checkpoint_fp8_serialized}",
        ]

        if self.weight_block_size is not None:
            parts.append(f"block={self.weight_block_size[0]}x{self.weight_block_size[1]}")
        else:
            parts.append("block=none")

        # Sort ignored_layers for stability
        if self.ignored_layers:
            sorted_ignored = sorted(self.ignored_layers)
            parts.append(f"ignored={','.join(sorted_ignored)}")
        if self.quantized_operations is not None:
            parts.append(
                f"operations={','.join(sorted(self.quantized_operations))}"
            )
        if self.scale_fmt is not None:
            parts.append(f"scale_fmt={self.scale_fmt}")

        signature_str = "|".join(parts)
        return signature_str

    def resolve_module_precision(
        self, module_prefix: str, model_precision: PrecisionType, *,
        packed_modules: Tuple[str, ...] = (), routed_experts: bool = False,
        module_prefix_renames: Tuple[Tuple[str, str], ...] = (),
    ) -> PrecisionType:
        """Resolve exact native module exclusions, including packed projections.

        This describes storage/compute precision, without choosing a measured
        backend or estimating latency. A packed projection cannot mix schemes.
        """
        if not isinstance(module_prefix, str) or not module_prefix:
            raise ValueError("module_prefix must be a non-empty string")
        if not isinstance(model_precision, PrecisionType):
            raise ValueError("model_precision must be a PrecisionType")
        if any(not isinstance(value, str) or not value for value in self.ignored_layers):
            raise ValueError("quantization exclusions must contain non-empty exact prefixes")
        if self.quant_method is None:
            return model_precision
        ignored = set(self.ignored_layers)
        for source, target in module_prefix_renames:
            if not isinstance(source, str) or not source or not isinstance(target, str) or not target:
                raise ValueError("module_prefix_renames requires non-empty source and target strings")
            ignored = {name.replace(source, target, 1) for name in ignored}
        skipped = module_prefix in ignored
        if not skipped and packed_modules:
            parent, separator, _ = module_prefix.rpartition(".")
            if not separator or any(not isinstance(name, str) or not name or "." in name for name in packed_modules):
                raise ValueError("packed_modules requires local projection names and a qualified prefix")
            shard_skips = {f"{parent}.{name}" in ignored for name in packed_modules}
            if len(shard_skips) != 1:
                raise ValueError(f"Packed module {module_prefix} has mixed quantization exclusions")
            skipped = shard_skips.pop()
        elif not skipped and routed_experts:
            # Native exact expert matching checks the module within weight names.
            skipped = any(module_prefix in name for name in ignored if "experts" in name)
        return model_precision if skipped else PrecisionType.from_string(self.quant_method)

    def get_quant_signature_hash(self) -> str:
        """Generate a short hash of the quant_signature for cache keys."""
        sig = self.get_quant_signature()
        return hashlib.sha256(sig.encode()).hexdigest()[:16]

    @classmethod
    def from_dict(cls, config_dict: Optional[Dict[str, Any]]) -> "QuantizationConfig":
        """Create QuantizationConfig from a dictionary (e.g., from JSON config)."""
        if config_dict is None:
            return cls()

        weight_block_size = config_dict.get("weight_block_size")
        if weight_block_size is not None:
            if isinstance(weight_block_size, (list, tuple)) and len(weight_block_size) == 2:
                weight_block_size = tuple(weight_block_size)
            else:
                raise ValueError(
                    f"weight_block_size must be a list/tuple of 2 integers, "
                    f"got {weight_block_size}"
                )

        quant_method = cls._normalize_quant_method(config_dict.get("quant_method"))
        if quant_method == "fp8" and config_dict.get("fmt", "e4m3") != "e4m3":
            raise ValueError("FP8 quantization requires fmt='e4m3'")
        activation_scheme = config_dict.get("activation_scheme")
        if quant_method == "quark":
            global_quant_config = config_dict.get("global_quant_config") or {}
            weight_config = global_quant_config.get("weight") or {}
            input_config = global_quant_config.get("input_tensors") or {}
            if (
                str(weight_config.get("dtype", "")).lower() == "fp4"
                and str(input_config.get("dtype", "")).lower() == "fp4"
            ):
                quant_method = "fp4"
                if activation_scheme is None:
                    activation_scheme = (
                        "dynamic" if input_config.get("is_dynamic") else "static"
                    )
        quantized_operations = config_dict.get(
            "frontier_quantized_operations",
            config_dict.get("quantized_operations"),
        )

        return cls(
            quant_method=quant_method,
            activation_scheme=activation_scheme,
            is_checkpoint_fp8_serialized=bool(
                config_dict.get("is_checkpoint_fp8_serialized", quant_method == "fp8")
            ),
            weight_block_size=weight_block_size,
            ignored_layers=list(
                config_dict.get("ignored_layers")
                or config_dict.get("modules_to_not_convert")
                or config_dict.get("exclude", [])
            ),
            quantized_operations=(
                list(quantized_operations)
                if quantized_operations is not None
                else None
            ),
            scale_fmt=config_dict.get("scale_fmt"),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "quant_method": self.quant_method,
            "activation_scheme": self.activation_scheme,
            "is_checkpoint_fp8_serialized": self.is_checkpoint_fp8_serialized,
            "weight_block_size": list(self.weight_block_size) if self.weight_block_size else None,
            "ignored_layers": self.ignored_layers,
            "quantized_operations": self.quantized_operations,
            **({"scale_fmt": self.scale_fmt} if self.scale_fmt is not None else {}),
        }


# ============================================================================
# Model Architecture Constants
# ============================================================================

class ModelArch:
    """Model architecture identifiers for op_name isolation."""
    GENERIC = "generic"  # Default for Llama, Qwen, etc.
    STEP2_MINI = "step2_mini"  # Step2Mini with inter_norm + wq + share_expert

    VALID_ARCHS = {GENERIC, STEP2_MINI}


# Explicit fused add+norm capability source.
# Use model-level metadata/allowlist first; only fall back to norm heuristic
# for backward compatibility with legacy model registrations.
FUSED_ADD_NORM_MODEL_TYPE_ALLOWLIST = {
    "deepseek_v3",
    "llama",
    "mixtral",
    "qwen2",
    "qwen2_moe",
    "qwen3_moe",
    "step2_mini",
    "step3_text",
}
NON_FUSED_ADD_NORM_MODEL_TYPE_ALLOWLIST = {
    "phimoe",
}
QK_NORM_MODEL_TYPE_ALLOWLIST = {
    "qwen3_moe",
    "qwen3_next",
}


def _infer_attn_output_gate_from_hf_config(cfg: Dict[str, Any]) -> bool:
    explicit_value = cfg.get("attn_output_gate")
    if explicit_value is not None:
        return bool(explicit_value)

    if "use_head_wise_attn_gate" in cfg:
        value = cfg["use_head_wise_attn_gate"]
        if type(value) is not bool:
            raise ValueError("use_head_wise_attn_gate must be bool")
        return value

    model_type = str(cfg.get("model_type", "")).lower()
    if model_type == "qwen3_next":
        return True

    architectures = [str(value).lower() for value in cfg.get("architectures", [])]
    return any("qwen3next" in architecture for architecture in architectures)


def _infer_use_qk_norm_from_hf_config(cfg: Dict[str, Any]) -> bool:
    explicit_value = cfg.get("use_qk_norm")
    if explicit_value is not None:
        return bool(explicit_value)

    model_type = str(cfg.get("model_type", "")).lower()
    if model_type in QK_NORM_MODEL_TYPE_ALLOWLIST:
        return True

    architectures = [str(value).lower() for value in cfg.get("architectures", [])]
    return any("qwen3next" in architecture for architecture in architectures)


def _infer_share_expert_dim_from_hf_config(
    cfg: Dict[str, Any],
) -> Optional[int]:
    raw_value = cfg.get("share_expert_dim")
    if raw_value is None:
        raw_value = cfg.get("shared_expert_intermediate_size")
    if raw_value is None:
        count = cfg.get("n_shared_experts")
        if count is None or count == 0:
            return None
        if type(count) is not int or count < 0:
            raise ValueError("n_shared_experts must be a non-negative int")
        raw_value = count * int(cfg["moe_intermediate_size"])

    share_expert_dim = int(raw_value)
    if share_expert_dim <= 0:
        return None
    return share_expert_dim


# Locked vLLM transformers_utils/configs/step5.py:13-31. These constructor
# defaults are absent from the checkpoint JSON but affect resident storage.
STEP5_VISION_DEFAULTS = {
    "mlp_ratio": 8960 / 1536,
    "use_abs_posemb": True,
    "use_rope2d": True,
    "use_ln_pre": True,
    "use_ln_post": False,
}


def _normalize_hf_text_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve text execution while retaining the loaded wrapper's storage."""
    if "text_config" in cfg:
        text = cfg["text_config"]
        if (
            cfg.get("model_type") != "step5_vl"
            or not isinstance(text, dict)
            or text.get("model_type") != "step5"
            or "text_config" in text
        ):
            raise ValueError("Unsupported nested text_config; expected step5_vl/step5")
        normalized = dict(text)
        normalized["vision_config"] = {**STEP5_VISION_DEFAULTS, **cfg["vision_config"]}
        normalized["projector_bias"] = cfg["projector_bias"]
        if "quantization_config" in cfg:
            if (
                "quantization_config" in text
                and text["quantization_config"] != cfg["quantization_config"]
            ):
                raise ValueError("Conflicting outer and text quantization_config")
            normalized["quantization_config"] = cfg["quantization_config"]
        return _normalize_step5_text_config(normalized)
    if cfg.get("model_type") == "step5":
        return _normalize_step5_text_config(dict(cfg))
    return cfg


def _normalize_step5_text_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Map native Step text metadata into the existing model configuration fields."""
    aliases = {
        "num_key_value_heads": "num_attention_groups",
        "num_experts": "moe_num_experts",
        "num_experts_per_tok": "moe_top_k",
    }
    for target, source in aliases.items():
        value = cfg.get(source)
        if type(value) is not int or value <= 0:
            raise ValueError(f"Step text configuration requires positive int {source}")
        if target in cfg and cfg[target] != value:
            raise ValueError(f"Conflicting Step fields {target} and {source}")
        cfg[target] = value
    if type(cfg.get("norm_expert_weight")) is not bool:
        raise ValueError("Step norm_expert_weight must be bool")
    if cfg.get("use_moe") is not True:
        raise NotImplementedError("Step text representation requires use_moe=true")
    if cfg.get("att_impl_type") != "GQA":
        raise NotImplementedError("Step text representation requires att_impl_type='GQA'")
    if cfg.get("hidden_act", "silu") != "silu":
        raise ValueError("Native Step text FFN construction uses hidden_act='silu'")
    cfg["hidden_act"] = "silu"
    for name in (
        "num_hidden_layers", "num_attention_heads", "hidden_size", "head_dim",
        "sliding_window", "intermediate_size", "moe_intermediate_size", "share_expert_dim",
        "vocab_size", "max_position_embeddings",
    ):
        if type(cfg.get(name)) is not int or cfg[name] <= 0:
            raise ValueError(f"Step text configuration requires positive int {name}")
    num_layers = cfg["num_hidden_layers"]
    mtp_layers = cfg.get("num_nextn_predict_layers")
    if type(mtp_layers) is not int or mtp_layers < 0:
        raise ValueError("num_nextn_predict_layers must be a non-negative int")
    total_layers = num_layers + mtp_layers
    schedule = cfg.get("layer_types_with_mtp", cfg.get("layer_types"))
    if not isinstance(schedule, (list, tuple)) or len(schedule) != total_layers:
        raise ValueError("Step layer_types must cover the declared backbone and MTP layers")
    if "layer_types_with_mtp" in cfg and tuple(cfg.get("layer_types", ())) != tuple(schedule[:num_layers]):
        raise ValueError("layer_types must match the backbone prefix of layer_types_with_mtp")
    cfg["layer_types"] = tuple(schedule[:num_layers])
    cfg["mtp_layer_types"] = tuple(schedule[num_layers:])
    arrays = {
        "rope_theta": "layer_rope_thetas",
        "partial_rotary_factors": "partial_rotary_factors",
        "swiglu_limits": "swiglu_limits",
        "swiglu_limits_shared": "swiglu_limits_shared",
    }
    for source, target in arrays.items():
        values = cfg.get(source)
        if not isinstance(values, (list, tuple)) or len(values) != total_layers:
            raise ValueError(f"Step {source} must cover the declared backbone and MTP layers")
        cfg[target] = tuple(values)
    # A scalar cannot stand in for Step's per-layer rotary frequencies.
    cfg["rope_theta"] = None
    if not isinstance(cfg.get("moe_layers_enum"), str) or not cfg["moe_layers_enum"].strip():
        raise ValueError("Step requires an explicit moe_layers_enum")
    moe_layers = cfg.get("moe_layer_list")
    if not isinstance(moe_layers, (list, tuple)) or any(type(value) is not int for value in moe_layers):
        raise ValueError("moe_layer_list must contain integer backbone layer IDs")
    from frontier.model_architectures import parse_moe_layer_ids

    declared_moe = parse_moe_layer_ids(cfg.get("moe_layers_enum"), num_layers)
    if len(set(moe_layers)) != len(moe_layers) or tuple(sorted(moe_layers)) != declared_moe:
        raise ValueError("moe_layer_list and moe_layers_enum must describe the same backbone layers")
    cfg["moe_layers_enum"] = ",".join(map(str, declared_moe))
    if cfg.get("moe_router_activation", "sigmoid") != "sigmoid":
        raise NotImplementedError("Native Step router representation requires sigmoid scores")
    cfg["moe_router_activation"] = "sigmoid"
    cfg["zero_centered"] = cfg.get("zero_centered", True)
    if "use_qk_norm" in cfg and cfg["use_qk_norm"] is not True:
        raise ValueError("Step native attention requires use_qk_norm=true")
    cfg["use_qk_norm"] = True
    from frontier.attention.step5 import step5_fused_add_norm_capability

    fused_add_norm = step5_fused_add_norm_capability(
        cfg["hidden_size"], cfg.get("fp32_residual_connection"),
    )
    if "uses_fused_add_norm" in cfg and cfg["uses_fused_add_norm"] is not fused_add_norm:
        raise ValueError("Step uses_fused_add_norm disagrees with the native residual/norm path")
    cfg["uses_fused_add_norm"] = fused_add_norm
    cfg["tie_word_embeddings"] = cfg.get("tie_word_embeddings", False)
    cfg["yarn_only_types"] = tuple(cfg.get("yarn_only_types") or ())
    use_rope = cfg.get("use_rope_layers")
    if use_rope is None or use_rope == [] or use_rope == ():
        cfg["use_rope_layers"] = (True,) * total_layers
    elif not isinstance(use_rope, (tuple, list)) or len(use_rope) != total_layers or any(
        type(value) is not bool for value in use_rope
    ):
        raise ValueError("Step use_rope_layers must cover every backbone and MTP layer")
    else:
        cfg["use_rope_layers"] = tuple(use_rope)
    return cfg


_EXPERT_COUNT_KEYS = (
    "num_experts",
    "moe_num_experts",
    "n_routed_experts",
    "num_local_experts",
)


def _expert_count(config, source):
    counts = {key: config[key] for key in _EXPERT_COUNT_KEYS if key in config}
    for key, count in counts.items():
        if type(count) is not int or count < 0:
            raise ValueError(f"{key} must be a non-negative int in {source}: {count!r}")
    if len(set(counts.values())) > 1:
        raise ValueError(f"Conflicting expert counts in {source}: {counts}")
    count = next(iter(counts.values()), 0)
    if not count and any(
        isinstance(block, dict)
        and (
            block.get("block_type") == "moe"
            or any(
                key in block and block[key] is not None and block[key] != 0
                for key in _EXPERT_COUNT_KEYS
            )
        )
        for block in (config.get("block_configs") or ())
    ):
        raise ValueError(f"Expert count only in block_configs is unsupported in {source}")
    return count


@dataclass
class BaseModelConfig(BaseFixedConfig):
    num_layers: int
    num_q_heads: int
    num_kv_heads: int
    embedding_dim: int
    mlp_hidden_dim: int
    max_position_embeddings: int
    use_gated_mlp: bool
    use_bias: bool
    use_qkv_bias: bool
    activation: ActivationType
    norm: NormType
    post_attn_norm: bool
    vocab_size: int
    use_qk_norm: bool = False
    attn_output_gate: bool = False
    is_neox_style: Optional[bool] = True
    rope_theta: Optional[float] = None
    rope_scaling: Optional[Dict[str, Any]] = None
    partial_rotary_factor: float = 1.0
    no_tensor_parallel: bool = False
    is_moe: bool = False
    num_experts: int = 0
    num_experts_per_tok: int = 0
    moe_layers_enum: Optional[str] = None

    # Model type from config.json (normalized to lowercase when provided)
    model_type: Optional[str] = None
    model_architecture_profile: Optional[str] = None
    architectures: Optional[Tuple[str, ...]] = None

    # Architecture-specific structural fields used by registered profiles.
    model_arch: str = ModelArch.GENERIC
    share_expert_dim: Optional[int] = None  # Shared expert intermediate dimension
    share_q_dim: Optional[int] = None  # Shared Q dimension for inter_norm + wq path
    norm_expert_weight: bool = False  # Whether to normalize expert weights

    # Explicit head dimension for architectures where head_dim differs from
    # embedding_dim // num_q_heads.
    # If None, head_dim is computed as embedding_dim // num_q_heads
    head_dim: Optional[int] = None

    # Attention topology fields.
    # use_mla follows vLLM latent-MLA cache semantics: one latent KV head with
    # cache head size kv_lora_rank + qk_rope_head_dim.
    # use_mfa models Step3Text's dense-KV MFA attention path: shared-Q
    # projection plus a single dense KV head.
    use_mla: bool = False
    use_mfa: bool = False
    q_lora_rank: Optional[int] = None
    kv_lora_rank: Optional[int] = None
    qk_nope_head_dim: Optional[int] = None
    qk_rope_head_dim: Optional[int] = None
    qk_head_dim: Optional[int] = None
    v_head_dim: Optional[int] = None

    # Sparse index selection is separate from the MLA cache dimensions.
    index_topk: Optional[int] = field(default=None, metadata={"omit_if_none": True})
    index_n_heads: Optional[int] = field(default=None, metadata={"omit_if_none": True})
    index_head_dim: Optional[int] = field(default=None, metadata={"omit_if_none": True})
    index_topk_freq: Optional[int] = field(
        default=None, metadata={"omit_if_none": True}
    )
    index_topk_pattern: Optional[str] = field(
        default=None, metadata={"omit_if_none": True}
    )
    index_skip_topk_offset: Optional[int] = field(
        default=None, metadata={"omit_if_none": True}
    )
    indexer_rope_interleave: Optional[bool] = field(
        default=None, metadata={"omit_if_none": True}
    )
    tie_word_embeddings: Optional[bool] = field(
        default=None, metadata={"omit_if_none": True}
    )
    topk_method: Optional[str] = field(
        default=None, metadata={"omit_if_none": True}
    )
    n_group: Optional[int] = field(default=None, metadata={"omit_if_none": True})
    topk_group: Optional[int] = field(default=None, metadata={"omit_if_none": True})

    # Compressed attention, routing, and mHC metadata from the native model.
    scoring_func: Optional[str] = field(default=None, metadata={"omit_if_none": True})
    norm_topk_prob: Optional[bool] = field(default=None, metadata={"omit_if_none": True})
    routed_scaling_factor: Optional[float] = field(
        default=None, metadata={"omit_if_none": True}
    )
    compress_ratios: Optional[Tuple[int, ...]] = field(
        default=None, metadata={"omit_if_none": True}
    )
    sliding_window: Optional[int] = field(default=None, metadata={"omit_if_none": True})
    num_hash_layers: Optional[int] = field(
        default=None, metadata={"omit_if_none": True}
    )
    hc_mult: Optional[int] = field(default=None, metadata={"omit_if_none": True})
    hc_sinkhorn_iters: Optional[int] = field(
        default=None, metadata={"omit_if_none": True}
    )
    hc_eps: Optional[float] = field(default=None, metadata={"omit_if_none": True})
    o_groups: Optional[int] = field(default=None, metadata={"omit_if_none": True})
    o_lora_rank: Optional[int] = field(default=None, metadata={"omit_if_none": True})
    compress_rope_theta: Optional[float] = field(
        default=None, metadata={"omit_if_none": True}
    )
    swiglu_limit: Optional[float] = field(default=None, metadata={"omit_if_none": True})
    expert_dtype: Optional[str] = field(default=None, metadata={"omit_if_none": True})

    # The wrapper stays resident even for text-only requests; it is not executed.
    vision_config: Optional[Dict[str, Any]] = field(default=None, metadata={"omit_if_none": True})
    projector_bias: Optional[bool] = field(default=None, metadata={"omit_if_none": True})
    # Step text-only metadata; the existing layer binding remains the identity owner.
    sparse_config: Optional[Dict[str, Any]] = field(default=None, metadata={"omit_if_none": True})
    attention_other_setting: Optional[Dict[str, Any]] = field(default=None, metadata={"omit_if_none": True})
    att_impl_type: Optional[str] = field(default=None, metadata={"omit_if_none": True})
    yarn_only_types: Optional[Tuple[str, ...]] = field(default=None, metadata={"omit_if_none": True})
    use_rope_layers: Optional[Tuple[bool, ...]] = field(default=None, metadata={"omit_if_none": True})
    swa_num_attention_heads: Optional[int] = field(default=None, metadata={"omit_if_none": True})
    num_nextn_predict_layers: Optional[int] = field(default=None, metadata={"omit_if_none": True})
    mtp_layer_types: Optional[Tuple[str, ...]] = field(default=None, metadata={"omit_if_none": True})
    layer_rope_thetas: Optional[Tuple[float, ...]] = field(default=None, metadata={"omit_if_none": True})
    partial_rotary_factors: Optional[Tuple[float, ...]] = field(default=None, metadata={"omit_if_none": True})
    swiglu_limits: Optional[Tuple[float, ...]] = field(default=None, metadata={"omit_if_none": True})
    swiglu_limits_shared: Optional[Tuple[float, ...]] = field(default=None, metadata={"omit_if_none": True})
    rms_norm_eps: Optional[float] = field(default=None, metadata={"omit_if_none": True})
    norm_dtype: Optional[str] = field(default=None, metadata={"omit_if_none": True})
    fp32_residual_connection: Optional[bool] = field(default=None, metadata={"omit_if_none": True})
    need_fp32_gate: Optional[bool] = field(default=None, metadata={"omit_if_none": True})
    use_moe_router_bias: Optional[bool] = field(default=None, metadata={"omit_if_none": True})
    moe_router_activation: Optional[str] = field(default=None, metadata={"omit_if_none": True})
    moe_router_scaling_factor: Optional[float] = field(default=None, metadata={"omit_if_none": True})
    zero_centered: Optional[bool] = field(default=None, metadata={"omit_if_none": True})

    # Qwen3.5 hybrid sequence-mixer topology.  These fields are interpreted
    # only by the explicitly registered qwen3_5_moe profile.
    layer_types: Optional[Tuple[str, ...]] = None
    full_attention_interval: Optional[int] = None
    linear_conv_kernel_dim: Optional[int] = None
    linear_key_head_dim: Optional[int] = None
    linear_value_head_dim: Optional[int] = None
    linear_num_key_heads: Optional[int] = None
    linear_num_value_heads: Optional[int] = None
    gdn_output_gate_type: str = GatedDeltaNetConfig.output_gate_type

    # Default model precision from model config (e.g., torch_dtype in HF config)
    torch_dtype: str = "float16"

    # Quantization configuration (aligned with stepfun-vllm Fp8Config)
    quantization_config: Optional[QuantizationConfig] = None

    # Explicit fused add+norm capability. When None, decide from model-type allowlist.
    fused_add_norm_capability: Optional[bool] = None

    # Typed FFN widths. ``mlp_hidden_dim`` remains the legacy scalar while
    # these fields preserve dense and routed domains independently.
    dense_mlp_hidden_dim: Optional[int] = None
    routed_mlp_hidden_dim: Optional[int] = None

    # Internal fields (excluded from hash/comparison)
    _model_name: Optional[str] = field(default=None, compare=False, hash=False)
    _moe_layer_ids_cache: Optional[List[int]] = field(
        default=None, compare=False, hash=False, repr=False
    )
    _layer_attention_specs_cache: Optional[Tuple[LayerAttentionSpec, ...]] = field(
        default=None, compare=False, hash=False, repr=False
    )

    _gdn_config_cache: Optional[GatedDeltaNetConfig] = field(
        default=None, compare=False, hash=False, repr=False
    )

    def __post_init__(self):
        """Validate model configuration after initialization."""
        if type(self.num_experts) is not int or self.num_experts < 0 or self.num_experts == 1:
            raise ValueError(f"Unsupported num_experts={self.num_experts!r}: expected zero or an integer > 1")
        if self.model_type is not None:
            self.model_type = str(self.model_type).lower()
        if self.model_architecture_profile is not None:
            self.model_architecture_profile = str(self.model_architecture_profile).lower()
        if self.architectures is not None:
            self.architectures = tuple(str(value) for value in self.architectures)
        if self.layer_types is not None:
            self.layer_types = tuple(str(value) for value in self.layer_types)
        for name in (
            "mtp_layer_types", "layer_rope_thetas", "partial_rotary_factors",
            "swiglu_limits", "swiglu_limits_shared", "yarn_only_types", "use_rope_layers",
        ):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, tuple(value))
        if self.compress_ratios is not None:
            self.compress_ratios = tuple(self.compress_ratios)
        if self.full_attention_interval is not None:
            self.full_attention_interval = int(self.full_attention_interval)
        # Resolve lazily so legacy construction-time validation order remains
        # unchanged (for example, invalid head topology is reported by the
        # binder when it is explicitly requested).
        self._layer_attention_specs_cache = None

        # Validate model_arch
        if self.model_arch not in ModelArch.VALID_ARCHS:
            raise ValueError(
                f"Invalid model_arch '{self.model_arch}'. "
                f"Must be one of: {ModelArch.VALID_ARCHS}"
            )
        architecture_profile = get_model_architecture_profile(self)
        self._resolved_model_architecture_profile_id: str = (
            architecture_profile.profile_id
        )

        # Validate torch_dtype
        PrecisionType.from_torch_dtype(self.torch_dtype)

        if self.fused_add_norm_capability is not None and not isinstance(
            self.fused_add_norm_capability, bool
        ):
            raise ValueError(
                "fused_add_norm_capability must be bool or None, "
                f"got {type(self.fused_add_norm_capability)}"
            )

        for field_name in ("dense_mlp_hidden_dim", "routed_mlp_hidden_dim"):
            value = getattr(self, field_name)
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(
                    f"{field_name} must be a positive int when provided, got {value!r}"
                )

        if self.use_mla and self.use_mfa:
            raise ValueError("use_mla and use_mfa are mutually exclusive")

        architecture_profile.validate_structural_requirements(self)

        if self.use_mla:
            missing_mla_fields = [
                field_name
                for field_name in (
                    "kv_lora_rank",
                    "qk_nope_head_dim",
                    "qk_rope_head_dim",
                    "v_head_dim",
                )
                if getattr(self, field_name) is None
            ]
            if missing_mla_fields:
                raise ValueError(
                    "MLA model configuration requires fields: "
                    f"{missing_mla_fields}"
                )
            if self.qk_head_dim is None:
                self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
            expected_qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
            if self.qk_head_dim != expected_qk_head_dim:
                raise ValueError(
                    "qk_head_dim must equal qk_nope_head_dim + "
                    "qk_rope_head_dim for MLA. "
                    f"qk_head_dim={self.qk_head_dim}, "
                    f"expected={expected_qk_head_dim}"
                )
            # share_q_dim is optional but recommended for accurate inter_norm + wq modeling

    @property
    def uses_fused_add_norm(self) -> bool:
        """Whether the model uses fused add+norm kernel (RMSNorm).
        When True, input_layernorm/post_attention_layernorm time already includes
        residual addition, so 'add' should NOT be profiled or predicted separately.

        Decision source priority:
        1) Explicit capability flag from model metadata (`uses_fused_add_norm`)
        2) Model-type allowlist/denylist
        3) Legacy norm heuristic (backward compatibility)
        """
        if self.fused_add_norm_capability is not None:
            return self.fused_add_norm_capability
        if self.model_type in NON_FUSED_ADD_NORM_MODEL_TYPE_ALLOWLIST:
            return False
        if self.model_type in FUSED_ADD_NORM_MODEL_TYPE_ALLOWLIST:
            return True
        return self.norm == NormType.RMS_NORM

    def get_quant_signature(self) -> str:
        """Get quantization signature for this model configuration.

        Used for strict filtering in training/prediction pipelines.
        """
        if self.quantization_config is None:
            return "none"
        return self.quantization_config.get_quant_signature()

    def get_head_dim(self) -> int:
        """Get the head dimension for attention.

        Returns the explicit head_dim if provided in the model configuration,
        otherwise computes it as embedding_dim // num_q_heads.

        This method ensures consistency with the profiling module's ModelConfig.get_head_size()
        which also prioritizes explicit head_dim from JSON config.

        Returns:
            int: The head dimension for attention operations.
        """
        if self.head_dim is not None:
            return self.head_dim
        return self.embedding_dim // self.num_q_heads

    def get_attention_family(self):
        """Return the family used by model-wide runtime cache semantics.

        Homogeneous models use the ordinary family binder.  Hybrid models use
        their unique full-attention family for KV/head metadata; execution
        prediction still resolves each layer through ``bind_layer_attention``.
        """
        return resolve_runtime_attention_family(self)

    def get_gdn_config(self) -> Optional[GatedDeltaNetConfig]:
        """Return the shape normalized together with the model-owned schedule."""
        self.get_layer_attention_specs()
        return self._gdn_config_cache

    def get_layer_attention_specs(self) -> Tuple[LayerAttentionSpec, ...]:
        """Return the immutable, ordered per-layer attention identities."""

        if self._layer_attention_specs_cache is None:
            self._layer_attention_specs_cache, self._gdn_config_cache = resolve_attention_topology(self)
        return self._layer_attention_specs_cache

    def get_layer_attention_spec(self, global_layer_id: int) -> LayerAttentionSpec:
        if type(global_layer_id) is not int:
            raise ValueError(
                f"global_layer_id must be an int, got {global_layer_id!r}"
            )
        specs = self.get_layer_attention_specs()
        if global_layer_id < 0 or global_layer_id >= len(specs):
            raise ValueError(
                f"global_layer_id {global_layer_id} out of range [0, {len(specs)})"
            )
        return specs[global_layer_id]

    def get_num_gdn_layers(self) -> int:
        return sum(spec.is_gdn for spec in self.get_layer_attention_specs())

    def get_num_full_attention_layers(self) -> int:
        return sum(
            spec.is_full_attention for spec in self.get_layer_attention_specs()
        )

    def is_gdn_layer(self, global_layer_id: int) -> bool:
        return self.get_layer_attention_spec(global_layer_id).is_gdn

    def uses_mla(self) -> bool:
        """Return whether this model uses vLLM-style MLA cache semantics."""
        family = self.get_attention_family()
        return family.memory_layout is AttentionMemoryLayout.LATENT_MLA

    def get_runtime_num_kv_heads(self) -> int:
        """Return runtime KV heads for cache allocation."""
        family = self.get_attention_family()
        return family.resolve_runtime_num_kv_heads(self)

    def get_runtime_head_size(self) -> int:
        """Return runtime KV-cache head size."""
        family = self.get_attention_family()
        return family.resolve_runtime_head_size(self)

    def get_qk_head_dim(self) -> int:
        """Return the full QK head dimension."""
        if self.use_mla:
            if self.qk_head_dim is None:
                raise ValueError("MLA qk_head_dim is not configured")
            return self.qk_head_dim
        return self.get_head_dim()

    def get_default_precision(self) -> PrecisionType:
        """Get default model precision derived from torch_dtype."""
        return PrecisionType.from_torch_dtype(self.torch_dtype)

    def get_quant_signature_hash(self) -> str:
        """Get short hash of quantization signature for cache keys."""
        if self.quantization_config is None:
            return hashlib.sha256(b"none").hexdigest()[:16]
        return self.quantization_config.get_quant_signature_hash()

    def get_model_arch(self) -> str:
        """Get model architecture identifier for op_name isolation."""
        return self.model_arch

    def get_model_architecture_profile(self):
        """Return this runtime config's construction-time profile snapshot."""
        return MODEL_ARCHITECTURE_REGISTRY.get(
            self._resolved_model_architecture_profile_id
        )

    def supports_share_expert(self) -> bool:
        """Check if the model uses share_expert in the FFN path."""
        return self.get_model_architecture_profile().supports_share_expert(self)

    def get_moe_layer_ids(self) -> List[int]:
        """Return sorted MoE layer IDs covered by this model config.

        Semantics:
        - Non-MoE models: empty list
        - MoE models without explicit `moe_layers_enum`: all layers are MoE
        - MoE models with `moe_layers_enum`: parse explicit layer IDs and keep
          those within `[0, num_layers)`.
        """
        if not self.is_moe:
            return []

        if self._moe_layer_ids_cache is not None:
            return self._moe_layer_ids_cache

        from frontier.model_architectures import parse_moe_layer_ids

        self._moe_layer_ids_cache = list(
            parse_moe_layer_ids(self.moe_layers_enum, self.num_layers)
        )
        return self._moe_layer_ids_cache

    def is_moe_layer(self, layer_id: int) -> bool:
        """Return whether a specific layer index uses MoE FFN."""
        if not self.is_moe:
            return False
        if layer_id < 0 or layer_id >= self.num_layers:
            raise ValueError(
                f"layer_id {layer_id} out of range for model with num_layers={self.num_layers}"
            )
        return layer_id in self.get_moe_layer_ids()

    def get_num_moe_layers(self) -> int:
        """Return the number of layers that use MoE FFN."""
        return len(self.get_moe_layer_ids())

    def get_name(self):
        # For dynamically loaded models, return the stored name
        if self._model_name is not None:
            return self._model_name
        # For predefined models, return the class-level name
        return self.__class__.get_static_name()

    @staticmethod
    def get_static_name():
        # Provide a default to satisfy BaseFixedConfig iteration over subclasses.
        # Concrete predefined models override this. Dynamic HF JSON path will not match this.
        return "__base_model_config__"

    @classmethod
    def create_from_name(cls, name: str) -> "BaseModelConfig":
        """Create from registered name or from a HuggingFace config.json in data/config/models.
        If not found among registered subclasses, will try loading JSON at
        data/config/models/{sanitized(name)}.json where sanitized(name) replaces '/' with '__'.
        """
        # Try registered subclasses first
        try:
            # Call BaseFixedConfig.create_from_name directly to avoid recursion
            return BaseFixedConfig.create_from_name.__func__(cls, name)  # type: ignore[attr-defined]
        except ValueError:
            pass
        # Fallback to HF JSON loader (explicit behavior by design)
        return cls._create_from_hf_json(name)

    @classmethod
    def _create_from_hf_json(cls, name: str) -> "BaseModelConfig":
        safe_name = cls._sanitize_name(name)
        base_dir = os.path.join("data", "config", "models")
        file_path = os.path.join(base_dir, f"{safe_name}.json")
        if not os.path.exists(file_path):
            raise ValueError(f"[BaseModelConfig] Unknown model '{name}' and no JSON found at {file_path}")
        with open(file_path, "r", encoding="utf-8") as f:
            cfg = _normalize_hf_text_config(json.load(f))

        num_experts = _expert_count(cfg, file_path)
        if num_experts == 1:
            raise ValueError(f"num_experts=1 is unsupported in {file_path}")
        is_moe = num_experts > 1

        # Required fields (fail fast)
        required = [
            ("num_hidden_layers", int),
            ("num_attention_heads", int),
            ("num_key_value_heads", int),
            ("hidden_size", int),
            ("intermediate_size", int),  # for dense; see MoE below
            ("max_position_embeddings", int),
            ("vocab_size", int),
            ("hidden_act", str),
        ]
        for k, _t in required:
            if k not in cfg:
                # For MoE models, intermediate_size may be absent but moe_intermediate_size required instead.
                if k == "intermediate_size" and is_moe:
                    if "moe_intermediate_size" not in cfg:
                        raise ValueError(f"Missing required key 'moe_intermediate_size' in {file_path} for MoE model")
                    continue
                raise ValueError(f"Missing required key '{k}' in {file_path}")

        model_type_lower = str(cfg.get("model_type", "")).lower()

        # Map common fields
        num_layers = int(cfg["num_hidden_layers"])
        num_q_heads = int(cfg["num_attention_heads"])
        num_kv_heads = int(cfg["num_key_value_heads"])
        embedding_dim = int(cfg["hidden_size"])
        if is_moe:
            mlp_hidden_dim = int(cfg["moe_intermediate_size"])  # per-expert FFN dim
            routed_mlp_hidden_dim = mlp_hidden_dim
            dense_mlp_hidden_dim = (
                int(cfg["intermediate_size"])
                if "intermediate_size" in cfg
                else None
            )
        else:
            mlp_hidden_dim = int(cfg["intermediate_size"])
            dense_mlp_hidden_dim = mlp_hidden_dim
            routed_mlp_hidden_dim = None
        max_pos = int(cfg["max_position_embeddings"])
        vocab_size = int(cfg["vocab_size"])

        # Infer enums and booleans
        activation = cls._map_activation(str(cfg["hidden_act"]))
        norm = cls._infer_norm(cfg)
        post_attn_norm = True if norm == NormType.RMS_NORM else False
        use_gated_mlp = True if activation == ActivationType.SILU else False

        # Heuristics for bias and qkv bias with explicit override when keys exist
        use_bias = bool(cfg.get("use_bias", False))
        use_qkv_bias = bool(cfg.get("use_qkv_bias", cfg.get("qkv_bias", False)))
        use_qk_norm = _infer_use_qk_norm_from_hf_config(cfg)
        attn_output_gate = _infer_attn_output_gate_from_hf_config(cfg)
        if "use_qkv_bias" not in cfg and "qkv_bias" not in cfg:
            # Check attention_bias first (explicit field in HF configs)
            if "attention_bias" in cfg:
                use_qkv_bias = bool(cfg["attention_bias"])
            else:
                # Some models like Qwen/Qwen2 use QKV bias by design
                model_type = str(cfg.get("model_type", "")).lower()
                arch0 = str(next(iter(cfg.get("architectures", [])), "")).lower()
                if "qwen" in model_type or "qwen" in arch0:
                    use_qkv_bias = True

        rope_parameters = cfg.get("rope_parameters") or {}
        rope_theta = cfg.get("rope_theta", rope_parameters.get("rope_theta"))
        rope_scaling = cfg.get("rope_scaling")
        partial_rotary_factor = float(cfg.get("partial_rotary_factor", 1.0))
        if not 0.0 < partial_rotary_factor <= 1.0:
            raise ValueError(
                "partial_rotary_factor must be in (0, 1], got "
                f"{partial_rotary_factor} in {file_path}"
            )

        # Parse model architecture (for op_name isolation)
        model_arch = cfg.get("model_arch")
        if model_arch is None:
            # Infer from model_type if model_arch not explicitly set
            if model_type_lower == "step2_mini":
                model_arch = ModelArch.STEP2_MINI
            else:
                model_arch = ModelArch.GENERIC
        elif model_arch not in ModelArch.VALID_ARCHS:
            raise ValueError(
                f"Invalid model_arch '{model_arch}' in config. "
                f"Must be one of: {ModelArch.VALID_ARCHS}"
            )

        # Parse architecture-specific structural fields.
        share_expert_dim = _infer_share_expert_dim_from_hf_config(cfg)
        share_q_dim = cfg.get("share_q_dim")
        if share_q_dim is not None:
            share_q_dim = int(share_q_dim)
        norm_expert_weight = bool(cfg.get("norm_expert_weight", False))

        # Parse default model precision.
        # Resolution order is explicit and fail-fast:
        #   1) torch_dtype (preferred)
        #   2) dtype (fallback for legacy configs)
        #   3) float16 default when neither field exists
        torch_dtype = cls._resolve_model_torch_dtype(cfg, file_path)

        # Parse explicit head_dim for architectures where head_dim differs from
        # embedding_dim // num_q_heads.
        # If not provided, get_head_dim() will compute it as embedding_dim // num_q_heads
        explicit_head_dim = cfg.get("head_dim")
        if explicit_head_dim is not None:
            explicit_head_dim = int(explicit_head_dim)

        use_mla = bool(
            cfg.get("use_mla", False)
            or (
                model_type_lower
                in {
                    "deepseek_v2", "deepseek_v3", "deepseek_mtp", "kimi_k2",
                }
                and cfg.get("kv_lora_rank") is not None
            )
        )
        use_mfa = bool(cfg.get("use_mfa", False))
        q_lora_rank = cfg.get("q_lora_rank")
        kv_lora_rank = cfg.get("kv_lora_rank")
        qk_nope_head_dim = cfg.get("qk_nope_head_dim")
        qk_rope_head_dim = cfg.get("qk_rope_head_dim")
        qk_head_dim = cfg.get("qk_head_dim")
        v_head_dim = cfg.get("v_head_dim")
        if q_lora_rank is not None:
            q_lora_rank = int(q_lora_rank)
        if kv_lora_rank is not None:
            kv_lora_rank = int(kv_lora_rank)
        if qk_nope_head_dim is not None:
            qk_nope_head_dim = int(qk_nope_head_dim)
        if qk_rope_head_dim is not None:
            qk_rope_head_dim = int(qk_rope_head_dim)
        if qk_head_dim is not None:
            qk_head_dim = int(qk_head_dim)
        elif qk_nope_head_dim is not None and qk_rope_head_dim is not None:
            qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        if v_head_dim is not None:
            v_head_dim = int(v_head_dim)

        layer_types = cfg.get("layer_types")
        if layer_types is not None:
            if not isinstance(layer_types, (list, tuple)):
                raise ValueError(
                    f"layer_types must be a list in {file_path}, got "
                    f"{type(layer_types).__name__}"
                )
            layer_types = tuple(str(value) for value in layer_types)

        def optional_int(field_name: str) -> Optional[int]:
            value = cfg.get(field_name)
            return None if value is None else int(value)

        # Parse quantization configuration
        quant_config_dict = cfg.get("quantization_config")
        quantization_config = QuantizationConfig.from_dict(quant_config_dict)
        fused_add_norm_capability = cls._resolve_fused_add_norm_capability(cfg)

        moe_layers_enum = cfg.get("moe_layers_enum")
        if is_moe and moe_layers_enum is None and "first_k_dense_replace" in cfg:
            first_dense = cfg["first_k_dense_replace"]
            frequency = cfg.get("moe_layer_freq", 1)
            if type(first_dense) is not int or not 0 <= first_dense <= num_layers:
                raise ValueError("first_k_dense_replace must be within the backbone")
            if type(frequency) is not int or frequency <= 0:
                raise ValueError("moe_layer_freq must be a positive int")
            moe_layers = [
                layer_id for layer_id in range(first_dense, num_layers)
                if layer_id % frequency == 0
            ]
            if not moe_layers:
                raise ValueError("MoE configuration selects no routed backbone layers")
            moe_layers_enum = ",".join(map(str, moe_layers))

        base_kwargs = dict(
            num_layers=num_layers,
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            embedding_dim=embedding_dim,
            mlp_hidden_dim=mlp_hidden_dim,
            max_position_embeddings=max_pos,
            use_gated_mlp=use_gated_mlp,
            use_bias=use_bias,
            use_qkv_bias=use_qkv_bias,
            use_qk_norm=use_qk_norm,
            attn_output_gate=attn_output_gate,
            activation=activation,
            norm=norm,
            post_attn_norm=post_attn_norm,
            vocab_size=vocab_size,
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            is_neox_style=not cfg.get("rope_interleave", False),
            partial_rotary_factor=partial_rotary_factor,
            model_type=model_type_lower or None,
            model_architecture_profile=cfg.get("model_architecture_profile"),
            architectures=tuple(str(value) for value in cfg.get("architectures", ())),
            model_arch=model_arch,
            share_expert_dim=share_expert_dim,
            share_q_dim=share_q_dim,
            norm_expert_weight=norm_expert_weight,
            head_dim=explicit_head_dim,
            use_mla=use_mla,
            use_mfa=use_mfa,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            qk_head_dim=qk_head_dim,
            v_head_dim=v_head_dim,
            index_topk=cfg.get("index_topk"),
            index_n_heads=cfg.get("index_n_heads"),
            index_head_dim=cfg.get("index_head_dim"),
            index_topk_freq=cfg.get("index_topk_freq"),
            index_topk_pattern=cfg.get("index_topk_pattern"),
            index_skip_topk_offset=cfg.get("index_skip_topk_offset"),
            indexer_rope_interleave=cfg.get("indexer_rope_interleave"),
            tie_word_embeddings=(
                cfg.get("tie_word_embeddings")
                if cfg.get("index_topk") is not None or model_type_lower == "step5"
                else None
            ),
            topk_method=(
                cfg.get("topk_method")
                if cfg.get("index_topk") is not None
                else None
            ),
            n_group=cfg.get("n_group") if cfg.get("index_topk") is not None else None,
            topk_group=cfg.get("topk_group") if cfg.get("index_topk") is not None else None,
            scoring_func=(
                cfg.get("scoring_func") if cfg.get("compress_ratios") is not None or cfg.get("index_topk") is not None else None
            ),
            norm_topk_prob=(
                cfg.get("norm_topk_prob") if cfg.get("compress_ratios") is not None or cfg.get("index_topk") is not None else None
            ),
            routed_scaling_factor=(
                cfg.get("routed_scaling_factor")
                if cfg.get("compress_ratios") is not None or cfg.get("index_topk") is not None else None
            ),
            compress_ratios=cfg.get("compress_ratios"),
            sliding_window=(
                cfg.get("sliding_window")
                if cfg.get("compress_ratios") is not None or model_type_lower == "step5"
                else None
            ),
            num_hash_layers=cfg.get("num_hash_layers"),
            hc_mult=cfg.get("hc_mult"),
            hc_sinkhorn_iters=cfg.get("hc_sinkhorn_iters"),
            hc_eps=cfg.get("hc_eps"),
            o_groups=cfg.get("o_groups"),
            o_lora_rank=cfg.get("o_lora_rank"),
            compress_rope_theta=cfg.get("compress_rope_theta"),
            swiglu_limit=cfg.get("swiglu_limit"),
            expert_dtype=cfg.get("expert_dtype"),
            **{
                field_name: cfg.get(field_name) if model_type_lower == "step5" else None
                for field_name in (
                    "vision_config", "projector_bias",
                    "sparse_config", "attention_other_setting", "att_impl_type",
                    "yarn_only_types", "use_rope_layers", "swa_num_attention_heads",
                    "num_nextn_predict_layers", "mtp_layer_types", "layer_rope_thetas",
                    "partial_rotary_factors", "swiglu_limits", "swiglu_limits_shared",
                    "rms_norm_eps", "norm_dtype", "fp32_residual_connection",
                    "need_fp32_gate", "use_moe_router_bias", "moe_router_activation",
                    "moe_router_scaling_factor", "zero_centered",
                )
            },
            layer_types=layer_types,
            full_attention_interval=optional_int("full_attention_interval"),
            linear_conv_kernel_dim=optional_int("linear_conv_kernel_dim"),
            linear_key_head_dim=optional_int("linear_key_head_dim"),
            linear_value_head_dim=optional_int("linear_value_head_dim"),
            linear_num_key_heads=optional_int("linear_num_key_heads"),
            linear_num_value_heads=optional_int("linear_num_value_heads"),
            gdn_output_gate_type=str(
                cfg.get("output_gate_type", GatedDeltaNetConfig.output_gate_type)
            ),
            torch_dtype=torch_dtype,
            quantization_config=quantization_config,
            fused_add_norm_capability=fused_add_norm_capability,
            dense_mlp_hidden_dim=dense_mlp_hidden_dim,
            routed_mlp_hidden_dim=routed_mlp_hidden_dim,
            moe_layers_enum=moe_layers_enum,
        )

        if is_moe:
            num_experts_per_tok = int(cfg.get("num_experts_per_tok", 0))
            return MoEModelConfig(
                **base_kwargs,
                is_moe=True,
                num_experts=num_experts,
                num_experts_per_tok=num_experts_per_tok,
                _model_name=name,  # Store the original model name
            )
        else:
            return DenseModelConfig(**base_kwargs, _model_name=name)  # Store the original model name

    @staticmethod
    def _sanitize_name(name: str) -> str:
        return name.replace("/", "__")

    @staticmethod
    def _resolve_model_torch_dtype(cfg: Dict[str, Any], file_path: str) -> str:
        """Resolve torch dtype from HF config with explicit conflict checks.

        Priority:
        1. ``torch_dtype`` when present
        2. ``dtype`` as backward-compatible fallback
        3. ``float16`` default when both are absent

        If both ``torch_dtype`` and ``dtype`` are present, they must resolve to
        the same precision (aliases like ``bf16`` and ``bfloat16`` are treated
        as equivalent). Otherwise, fail fast.
        """
        torch_dtype_raw = cfg.get("torch_dtype")
        dtype_raw = cfg.get("dtype")

        if torch_dtype_raw is not None and dtype_raw is not None:
            resolved_torch = PrecisionType.from_torch_dtype(str(torch_dtype_raw))
            resolved_dtype = PrecisionType.from_torch_dtype(str(dtype_raw))
            if resolved_torch != resolved_dtype:
                raise ValueError(
                    "Conflicting precision fields in "
                    f"{file_path}: torch_dtype={torch_dtype_raw}, dtype={dtype_raw}"
                )
            return str(torch_dtype_raw)

        if torch_dtype_raw is not None:
            PrecisionType.from_torch_dtype(str(torch_dtype_raw))
            return str(torch_dtype_raw)

        if dtype_raw is not None:
            PrecisionType.from_torch_dtype(str(dtype_raw))
            return str(dtype_raw)

        return "float16"

    @staticmethod
    def _map_activation(act: str) -> ActivationType:
        a = act.lower()
        if a in {"silu", "swish"}:
            return ActivationType.SILU
        if a.startswith("gelu") or a == "gelu":
            return ActivationType.GELU
        raise ValueError(f"Unsupported hidden_act '{act}' in HuggingFace config")

    @staticmethod
    def _infer_norm(cfg: Dict[str, Any]) -> NormType:
        model_type = str(cfg.get("model_type", "")).lower()
        # Presence of RMS norm epsilon is a strong signal
        if "rms_norm_eps" in cfg or "rmsnorm_eps" in cfg or "rms_norm_epsilon" in cfg:
            return NormType.RMS_NORM
        if "layer_norm_eps" in cfg or "layernorm_eps" in cfg:
            return NormType.LAYER_NORM
        # Heuristic by model family
        if "qwen" in model_type or "llama" in model_type:
            return NormType.RMS_NORM
        if "phi" in model_type:
            return NormType.LAYER_NORM
        # Default to RMS to match LLaMA-style models
        return NormType.RMS_NORM

    @staticmethod
    def _resolve_fused_add_norm_capability(cfg: Dict[str, Any]) -> Optional[bool]:
        """Resolve fused add+norm capability from explicit metadata or model allowlist."""
        explicit_flag = cfg.get("uses_fused_add_norm")
        if explicit_flag is not None:
            if not isinstance(explicit_flag, bool):
                raise ValueError(
                    "uses_fused_add_norm must be bool when present in model config, "
                    f"got {type(explicit_flag)}"
                )
            return explicit_flag

        model_type = str(cfg.get("model_type", "")).lower()
        if model_type in NON_FUSED_ADD_NORM_MODEL_TYPE_ALLOWLIST:
            return False
        if model_type in FUSED_ADD_NORM_MODEL_TYPE_ALLOWLIST:
            return True
        return None



@dataclass
class DenseModelConfig(BaseModelConfig):
    is_moe: bool = False


@dataclass
class MoEModelConfig(BaseModelConfig):
    is_moe: bool = True

    def __post_init__(self):
        super().__post_init__()
        if self.num_experts <= 1:
            raise ValueError("MoEModelConfig requires num_experts > 1")

@dataclass
class Llama2ModelConfig(BaseModelConfig):
    max_position_embeddings: int = 16384
    use_gated_mlp: bool = True
    use_bias: bool = False
    use_qkv_bias: bool = False
    activation: ActivationType = ActivationType.SILU
    norm: NormType = NormType.RMS_NORM
    post_attn_norm: bool = True
    vocab_size: int = 32768
    is_neox_style: Optional[bool] = True
    rope_theta: Optional[float] = 10000
    rope_scaling: Optional[Dict[str, Any]] = None
    partial_rotary_factor: float = 1.0
    no_tensor_parallel: bool = False

    @staticmethod
    def get_static_name():
        return "meta-llama/Llama-2-Config"


@dataclass
class CodeLlama34BModelConfig(Llama2ModelConfig):
    num_layers: int = 48
    num_q_heads: int = 64
    num_kv_heads: int = 8
    embedding_dim: int = 8192
    mlp_hidden_dim: int = 22016
    rope_theta: Optional[float] = 1000000

    @staticmethod
    def get_static_name():
        return "codellama/CodeLlama-34b-Instruct-hf"


@dataclass
class Llama2_7BModelConfig(Llama2ModelConfig):
    num_layers: int = 32
    num_q_heads: int = 32
    num_kv_heads: int = 32
    embedding_dim: int = 4096
    mlp_hidden_dim: int = 11008
    max_position_embeddings: int = 4096

    @staticmethod
    def get_static_name():
        return "meta-llama/Llama-2-7b-hf"


@dataclass
class Llama2_TinyModelConfig(Llama2ModelConfig):
    num_layers: int = 2
    num_q_heads: int = 2
    num_kv_heads: int = 2
    embedding_dim: int = 2
    mlp_hidden_dim: int = 2
    max_position_embeddings: int = 2

    @staticmethod
    def get_static_name():
        return "meta-llama/Llama-2-tiny"



@dataclass
class Llama2_70BModelConfig(Llama2ModelConfig):
    num_layers: int = 80
    num_q_heads: int = 64
    num_kv_heads: int = 8
    embedding_dim: int = 8192
    mlp_hidden_dim: int = 28672
    max_position_embeddings: int = 4096

    @staticmethod
    def get_static_name():
        return "meta-llama/Llama-2-70b-hf"


@dataclass
class Llama3_8BModelConfig(Llama2ModelConfig):
    num_layers: int = 32
    num_q_heads: int = 32
    num_kv_heads: int = 8
    embedding_dim: int = 4096
    mlp_hidden_dim: int = 14336
    max_position_embeddings: int = 8192
    rope_theta: Optional[float] = 500000
    vocab_size: int = 128256

    @staticmethod
    def get_static_name():
        return "meta-llama/Meta-Llama-3-8B"


@dataclass
class Llama3_70BModelConfig(Llama2ModelConfig):
    num_layers: int = 80
    num_q_heads: int = 64
    num_kv_heads: int = 8
    embedding_dim: int = 8192
    mlp_hidden_dim: int = 28672
    max_position_embeddings: int = 8192
    rope_theta: Optional[float] = 500000
    vocab_size: int = 128256

    @staticmethod
    def get_static_name():
        return "meta-llama/Meta-Llama-3-70B"


@dataclass
class InternLMModelConfig(Llama2ModelConfig):
    max_position_embeddings: int = 4096
    vocab_size: int = 103168


@dataclass
class InternLM_20BModelConfig(InternLMModelConfig):
    num_layers: int = 60
    num_q_heads: int = 40
    num_kv_heads: int = 40
    embedding_dim: int = 5120
    mlp_hidden_dim: int = 13824

    @staticmethod
    def get_static_name():
        return "internlm/internlm-20b"


@dataclass
class InternLM2ModelConfig(Llama2ModelConfig):
    max_position_embeddings: int = 32768
    vocab_size: int = 92544


@dataclass
class InternLM2_20BModelConfig(InternLM2ModelConfig):
    num_layers: int = 48
    num_q_heads: int = 48
    num_kv_heads: int = 8
    embedding_dim: int = 6144
    mlp_hidden_dim: int = 16384
    rope_theta: Optional[float] = 1000000

    @staticmethod
    def get_static_name():
        return "internlm/internlm2-20b"


@dataclass
class Phi2ModelConfig(Llama2ModelConfig):
    num_layers: int = 32
    num_q_heads: int = 32
    num_kv_heads: int = 32
    embedding_dim: int = 2560
    mlp_hidden_dim: int = 10240
    max_position_embeddings: int = 2048
    use_gated_mlp: bool = False
    use_bias: bool = True
    use_qkv_bias: bool = True
    activation: ActivationType = ActivationType.GELU
    norm: NormType = NormType.LAYER_NORM
    post_attn_norm: bool = False
    vocab_size: int = 51200
    rope_scaling: Optional[Dict[str, Any]] = None
    rope_theta: Optional[float] = 10000
    partial_rotary_factor: float = 0.4
    no_tensor_parallel: bool = True

    @staticmethod
    def get_static_name():
        return "microsoft/phi-2"


@dataclass
class QwenModelConfig(Llama2ModelConfig):
    use_qkv_bias: bool = True
    max_position_embeddings: int = 32768
    vocab_size: int = 152064

    @staticmethod
    def get_static_name():
        return "Qwen/Qwen-Config"


@dataclass
class Qwen72BModelConfig(QwenModelConfig):
    num_layers: int = 80
    num_q_heads: int = 64
    num_kv_heads: int = 64
    embedding_dim: int = 8192
    mlp_hidden_dim: int = 24576
    rope_theta: Optional[float] = 1000000

    @staticmethod
    def get_static_name():
        return "Qwen/Qwen-72B"


@dataclass
class Qwen3_4BModelConfig(QwenModelConfig):
    num_layers: int = 36
    num_q_heads: int = 32
    num_kv_heads: int = 8
    embedding_dim: int = 2560
    mlp_hidden_dim: int = 9728
    max_position_embeddings: int = 262144
    rope_theta: Optional[float] = 5000000
    vocab_size: int = 151936
    use_qkv_bias: bool = False

    @staticmethod
    def get_static_name():
        return "Qwen/Qwen3-4B"


@dataclass
class Qwen3_32BModelConfig(QwenModelConfig):
    num_layers: int = 64
    num_q_heads: int = 64
    num_kv_heads: int = 8
    embedding_dim: int = 5120
    mlp_hidden_dim: int = 25600
    max_position_embeddings: int = 40960
    rope_theta: Optional[float] = 1000000
    vocab_size: int = 151936
    use_qkv_bias: bool = False

    @staticmethod
    def get_static_name():
        return "Qwen/Qwen3-32B"
