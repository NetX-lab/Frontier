"""The roofline work function of each operator.

Operators are keyed by the name the execution-time predictor asks for, which is
``OperatorSpec.profiling_name()``: the two residual adds share ``add``. An
operator of the operator registry, a linear attention operator of a model
architecture profile or a linear operator of an embedded multi-token-prediction
head is either in ``ROOFLINE_OPERATORS`` or named with a reason in one of the
two tables below it. Communication operators stay on the communication backend
and families the simulator does not execute have no work to price; neither is
listed here. The engine-step activities of DeepSeek-V4 belong to such families:
the roofline predictor counts each as one kernel launch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from frontier.attention.gdn.features import GDNBatchFeatures
from frontier.config.precision_type import PrecisionType
from frontier.operator_work.attention import AttentionWork, KVCacheSaveWork
from frontier.operator_work.grouped_gemm import LaneRoutedRows
from frontier.operator_work.roofline import (
    attention_linear,
    deepseek_v4_attention,
    deepseek_v4_mhc,
    dense_attention,
    ffn,
    gdn,
    memory,
    moe,
    mtp,
    step5_attention,
)
from frontier.operator_work.roofline.deepseek_v4_attention import DeepSeekV4AttentionWork
from frontier.operator_work.roofline.dimensions import OperatorDimensions
from frontier.operator_work.roofline.step5_attention import Step5AttentionWork
from frontier.operator_work.roofline.work import RooflineWork
from frontier.operators.families import LLAMA_BOUNDARY_NORMS, OPERATOR_REGISTRY


@dataclass(frozen=True)
class RooflineOperator:
    """An operator's work function and the work counts it reads.

    ``counts`` is ``int`` for an operator whose work follows from a token
    count alone: the tokens of the batch, or for ``attn_kv_cache_extract`` the
    tokens of the extracted cache blocks. ``own_arithmetic_precision`` is set
    for an operator whose arithmetic has one precision whatever the model's
    and the quantization settings say. ``outside_quantization_settings`` is
    set for an operator the quantization settings hold no precision for: one
    that only writes integers, or one whose work function states the
    precisions of its tensors itself.
    """

    work: Callable[[OperatorDimensions, Any], RooflineWork]
    counts: type
    own_arithmetic_precision: PrecisionType | None = None
    outside_quantization_settings: bool = False


ROOFLINE_OPERATORS: dict[str, RooflineOperator] = {
    # Dense attention family.
    "attn_prefill": RooflineOperator(dense_attention.attn_prefill, AttentionWork),
    "attn_decode": RooflineOperator(dense_attention.attn_decode, AttentionWork),
    "attn_kv_cache_save": RooflineOperator(dense_attention.attn_kv_cache_save, KVCacheSaveWork),
    "attn_kv_cache_extract": RooflineOperator(dense_attention.attn_kv_cache_extract, int),
    # Gated delta network family.
    "gdn_input_projections": RooflineOperator(gdn.gdn_input_projections, GDNBatchFeatures),
    "gdn_core_prefill": RooflineOperator(
        gdn.gdn_core, GDNBatchFeatures, gdn.RECURRENT_STATE_PRECISION
    ),
    "gdn_core_decode": RooflineOperator(
        gdn.gdn_core, GDNBatchFeatures, gdn.RECURRENT_STATE_PRECISION
    ),
    "gdn_output_projection": RooflineOperator(gdn.gdn_output_projection, GDNBatchFeatures),
    # DeepSeek-V4 attention family.
    "dsv4_fused_qkv_projection": RooflineOperator(
        deepseek_v4_attention.dsv4_fused_qkv_projection, DeepSeekV4AttentionWork
    ),
    "dsv4_fused_qkv_rmsnorm": RooflineOperator(
        deepseek_v4_attention.dsv4_fused_qkv_rmsnorm, DeepSeekV4AttentionWork
    ),
    "dsv4_q_projection": RooflineOperator(
        deepseek_v4_attention.dsv4_q_projection, DeepSeekV4AttentionWork
    ),
    "dsv4_fused_q_kv_prepare": RooflineOperator(
        deepseek_v4_attention.dsv4_fused_q_kv_prepare, DeepSeekV4AttentionWork
    ),
    "dsv4_sparse_attention": RooflineOperator(
        deepseek_v4_attention.dsv4_sparse_attention, DeepSeekV4AttentionWork
    ),
    "dsv4_output_inv_rope_quant": RooflineOperator(
        deepseek_v4_attention.dsv4_output_inv_rope_quant, DeepSeekV4AttentionWork
    ),
    "dsv4_grouped_output_projection": RooflineOperator(
        deepseek_v4_attention.dsv4_grouped_output_projection, DeepSeekV4AttentionWork
    ),
    "dsv4_output_projection": RooflineOperator(
        deepseek_v4_attention.dsv4_output_projection, DeepSeekV4AttentionWork
    ),
    "dsv4_compressor_projection": RooflineOperator(
        deepseek_v4_attention.dsv4_compressor_projection, DeepSeekV4AttentionWork
    ),
    "dsv4_compressor_save_partial_states": RooflineOperator(
        deepseek_v4_attention.dsv4_compressor_save_partial_states, DeepSeekV4AttentionWork
    ),
    "dsv4_compressor_fused_compress_store": RooflineOperator(
        deepseek_v4_attention.dsv4_compressor_fused_compress_store, DeepSeekV4AttentionWork
    ),
    "dsv4_index_weights_projection": RooflineOperator(
        deepseek_v4_attention.dsv4_index_weights_projection, DeepSeekV4AttentionWork
    ),
    "dsv4_index_compressor_projection": RooflineOperator(
        deepseek_v4_attention.dsv4_index_compressor_projection, DeepSeekV4AttentionWork
    ),
    "dsv4_index_compressor_save_partial_states": RooflineOperator(
        deepseek_v4_attention.dsv4_index_compressor_save_partial_states, DeepSeekV4AttentionWork
    ),
    "dsv4_index_compressor_fused_compress_store": RooflineOperator(
        deepseek_v4_attention.dsv4_index_compressor_fused_compress_store, DeepSeekV4AttentionWork
    ),
    "dsv4_index_query_projection": RooflineOperator(
        deepseek_v4_attention.dsv4_index_query_projection, DeepSeekV4AttentionWork
    ),
    "dsv4_index_fused_query_prepare": RooflineOperator(
        deepseek_v4_attention.dsv4_index_fused_query_prepare, DeepSeekV4AttentionWork
    ),
    "dsv4_index_scores": RooflineOperator(
        deepseek_v4_attention.dsv4_index_scores, DeepSeekV4AttentionWork
    ),
    "dsv4_index_topk": RooflineOperator(
        deepseek_v4_attention.dsv4_index_topk, DeepSeekV4AttentionWork
    ),
    "dsv4_index_short_context_fill": RooflineOperator(
        deepseek_v4_attention.dsv4_index_short_context_fill,
        DeepSeekV4AttentionWork,
        outside_quantization_settings=True,
    ),
    # DeepSeek-V4 hyper-connection family.
    "dsv4_embedding": RooflineOperator(memory.emb, int),
    "dsv4_mhc_first_pre": RooflineOperator(
        deepseek_v4_mhc.dsv4_mhc_first_pre, int, deepseek_v4_mhc.MIXING_PRECISION
    ),
    "dsv4_mhc_ffn_post_attn_pre": RooflineOperator(
        deepseek_v4_mhc.dsv4_mhc_between_sublayers, int, deepseek_v4_mhc.MIXING_PRECISION
    ),
    "dsv4_mhc_attn_post_ffn_pre": RooflineOperator(
        deepseek_v4_mhc.dsv4_mhc_between_sublayers, int, deepseek_v4_mhc.MIXING_PRECISION
    ),
    "dsv4_mhc_final_post": RooflineOperator(
        deepseek_v4_mhc.dsv4_mhc_final_post, int, deepseek_v4_mhc.MIXING_PRECISION
    ),
    "dsv4_mhc_head": RooflineOperator(
        deepseek_v4_mhc.dsv4_mhc_head, int, deepseek_v4_mhc.MIXING_PRECISION
    ),
    "dsv4_final_norm": RooflineOperator(deepseek_v4_mhc.dsv4_final_norm, int),
    "dsv4_lm_head": RooflineOperator(mtp.lm_head_linear, int),
    # Step5 attention family: one work function prices every scope from the steps the layer names.
    **{
        scope: RooflineOperator(step5_attention.step5_attention_scope, Step5AttentionWork)
        for scope in (
            "step5_qkv_projection",
            "step5_attention_prepare",
            "step5_indexer_weights",
            "step5_indexer_prepare",
            "step5_sparse_attention",
            "step5_swa_attention",
            "step5_gate_projection",
            "step5_headwise_gate",
            "step5_output_projection",
        )
    },
    # Linear attention operators of the model architecture profiles.
    "attn_pre_proj": RooflineOperator(attention_linear.attn_pre_proj, int),
    "attn_inter_norm": RooflineOperator(attention_linear.attn_inter_norm, int),
    "attn_wq_proj": RooflineOperator(attention_linear.attn_wq_proj, int),
    "attn_rope": RooflineOperator(attention_linear.attn_rope, int),
    "attn_post_proj": RooflineOperator(attention_linear.attn_post_proj, int),
    # Memory family.
    "input_layernorm": RooflineOperator(memory.layer_norm, int),
    "post_attention_layernorm": RooflineOperator(memory.layer_norm, int),
    "add": RooflineOperator(memory.residual_add, int),
    "emb": RooflineOperator(memory.emb, int),
    # These two exist only in a model with a single-precision residual stream.
    "input_cast": RooflineOperator(
        memory.input_cast, int, PrecisionType.FP32, outside_quantization_settings=True
    ),
    "final_residual": RooflineOperator(
        memory.final_residual, int, PrecisionType.FP32, outside_quantization_settings=True
    ),
    # Step5 FFN family.
    "step5_ffn_merge": RooflineOperator(
        memory.step5_ffn_merge, int, outside_quantization_settings=True
    ),
    # FFN and shared-expert families.
    "mlp_up_proj": RooflineOperator(ffn.mlp_up_proj, int),
    "mlp_act": RooflineOperator(ffn.mlp_act, int),
    "mlp_down_proj": RooflineOperator(ffn.mlp_down_proj, int),
    "share_expert_up_proj": RooflineOperator(ffn.share_expert_up_proj, int),
    "share_expert_act": RooflineOperator(ffn.share_expert_act, int),
    "share_expert_down_proj": RooflineOperator(ffn.share_expert_down_proj, int),
    # MoE family.
    "moe_gating_linear": RooflineOperator(moe.moe_gating_linear, int),
    "moe_gating_routing_topk": RooflineOperator(moe.moe_gating_routing_topk, int),
    "moe_shuffling": RooflineOperator(moe.moe_shuffling, LaneRoutedRows),
    "moe_grouped_gemm": RooflineOperator(moe.moe_grouped_gemm, LaneRoutedRows),
    # Linear operators of a multi-token-prediction head embedded in the target model.
    "mtp_fusion_proj": RooflineOperator(mtp.mtp_fusion_proj, int),
    "lm_head_linear": RooflineOperator(mtp.lm_head_linear, int),
}

_WORK_NOT_MODELED = "work has not been modeled"
# Operator families without a roofline work model, by registry family ID.
FAMILIES_WITHOUT_ROOFLINE_WORK: dict[str, str] = {
    "latent_mla_attention": f"the latent attention {_WORK_NOT_MODELED}",
    "dsa_attention": f"the DeepSeek-V3.2 sparse attention {_WORK_NOT_MODELED}",
}
_PROFILING_SCOPE_OF_PRE_PROJECTION = (
    "is a profiling scope inside attn_pre_proj; the roofline prices attn_pre_proj as a whole"
)
_NEVER_IN_AN_ATTENTION_WORKLOAD = (
    "is registered for DeepSeek-V4, but no attention workload the simulator builds contains it"
)
# Single operators without a roofline work model, in families that otherwise have one.
OPERATORS_WITHOUT_ROOFLINE_WORK: dict[str, str] = {
    **dict.fromkeys(LLAMA_BOUNDARY_NORMS, "measured Llama NONE forward scopes; roofline uses architectural operators"),
    "step5_layer_e2e": (
        "is the measured time of a whole Step5 attention call; the roofline prices the scopes inside it"
    ),
    "moe_input_quantize": (
        "runs only with the position_cyclic routing distribution of Step5, "
        "which a roofline run rejects"
    ),
    "attn_pre_proj_qkv": _PROFILING_SCOPE_OF_PRE_PROJECTION,
    "attn_pre_proj_q_norm": _PROFILING_SCOPE_OF_PRE_PROJECTION,
    "attn_pre_proj_wq": _PROFILING_SCOPE_OF_PRE_PROJECTION,
    "dsv4_query_padding": _NEVER_IN_AN_ATTENTION_WORKLOAD,
    "dsv4_attention_output_zero": _NEVER_IN_AN_ATTENTION_WORKLOAD,
}


def _reason_without_roofline_work(operator_name: str) -> str:
    if operator_name in OPERATORS_WITHOUT_ROOFLINE_WORK:
        return OPERATORS_WITHOUT_ROOFLINE_WORK[operator_name]
    for family_id, reason in FAMILIES_WITHOUT_ROOFLINE_WORK.items():
        family = OPERATOR_REGISTRY.get_family(family_id)
        if any(operator.name == operator_name for operator in family.operators):
            return reason
    return "it is not an operator the roofline timing mode knows"


def roofline_work(operator_name: str, dimensions: OperatorDimensions, counts: Any) -> RooflineWork:
    """Roofline work of one call of ``operator_name`` on one rank."""
    operator = ROOFLINE_OPERATORS.get(operator_name)
    if operator is None:
        raise ValueError(
            f"Operator {operator_name!r} has no roofline work model: "
            f"{_reason_without_roofline_work(operator_name)}."
        )
    if not isinstance(counts, operator.counts):
        raise TypeError(
            f"Operator {operator_name!r} reads {operator.counts.__name__} work counts, "
            f"got {type(counts).__name__}."
        )
    return operator.work(dimensions, counts)
