"""Roofline work: operator coverage, values computed by hand from tensor shapes, and the time function."""

from __future__ import annotations

import dataclasses
import math

import pytest

from frontier.attention import families as attention_families
from frontier.attention.gdn.features import GDNBatchFeatures
from frontier.config.device_sku_config import (
    BaseDeviceSKUConfig,
    H200DeviceSKUConfig,
    H800DeviceSKUConfig,
)
from frontier.config.model_config import BaseModelConfig, QuantizationConfig
from frontier.config.precision_type import PrecisionType
from frontier.config.utils import get_all_subclasses
from frontier.model_architectures import MODEL_ARCHITECTURE_REGISTRY
from frontier.operator_work.attention import AttentionWork, KVCacheSaveWork
from frontier.operator_work.grouped_gemm import LaneRoutedRows
from frontier.operator_work.roofline import kernels
from frontier.operator_work.roofline.dimensions import OperatorDimensions
from frontier.operator_work.roofline.operators import (
    FAMILIES_WITHOUT_ROOFLINE_WORK,
    OPERATORS_WITHOUT_ROOFLINE_WORK,
    ROOFLINE_OPERATORS,
    roofline_work,
)
from frontier.operator_work.roofline.work import RooflineSettings, RooflineWork, roofline_time_ms
from frontier.operators.binding import build_operator_manifest
from frontier.operators.families import OPERATOR_REGISTRY
from frontier.operators.spec import ResourceClass
from frontier.spec_decode.mtp_registry import get_target_embedded_mtp_linear_ops

TOKENS = 100
FP16_BYTES = 2
H200_FP16_RATE = 989.5e12
H200_FP32_RATE = 67e12
H200_FP8_RATE = 1979e12
H200_MEMORY_BANDWIDTH = 4.8e12

ONE_PREFILL_REQUEST = AttentionWork(1, 100, 100, 10_000, 5_050, 0, 0, 0)
A_CHUNK_ON_CACHED_CONTEXT = AttentionWork(1, 512, 1536, 512 * 1536, 512 * 1024 + 512 * 513 // 2, 0, 0, 0)
TWO_DECODE_REQUESTS = AttentionWork(0, 0, 0, 0, 0, 2, 30, 20)
A_MIXED_BATCH = AttentionWork(1, 100, 100, 10_000, 5_050, 2, 30, 20)
# The second request continues a context, so only it has a state to read.
TWO_GDN_PREFILL_REQUESTS = GDNBatchFeatures(
    batch_size=2,
    batch_num_tokens=TOKENS,
    max_query_len=60,
    query_len_cv=0.2,
    num_stateful_requests=1,
    phase="prefill",
)
THREE_GDN_DECODE_REQUESTS = GDNBatchFeatures(
    batch_size=3,
    batch_num_tokens=3,
    max_query_len=1,
    query_len_cv=0.0,
    num_stateful_requests=3,
    phase="decode",
)
COUNTS_OF_EVERY_KIND = {
    int: TOKENS,
    AttentionWork: A_MIXED_BATCH,
    KVCacheSaveWork: KVCacheSaveWork(102, 3, 15),
    LaneRoutedRows: LaneRoutedRows(
        expert_parallel_size=2, domain_routed_rows=800, local_routed_rows=400, active_local_experts=8
    ),
    GDNBatchFeatures: TWO_GDN_PREFILL_REQUESTS,
}


def dimensions(model_name, tensor_parallel_size=1, precision=None):
    model = BaseModelConfig.create_from_name(model_name)
    return OperatorDimensions(model, tensor_parallel_size, precision or model.get_default_precision())


def work(arithmetic_operations, bytes_moved, precision=PrecisionType.FP16, launched_kernels=1):
    return RooflineWork(arithmetic_operations, bytes_moved, precision, launched_kernels)


def priced_registry_operators():
    """Compute and memory operators of the families the simulator executes, with their family.

    The gated delta network family is registered with the attention families only.
    """
    families = {
        family.family_id: family
        for family in (
            *attention_families.iter_execution_enabled_families(),
            *OPERATOR_REGISTRY.iter_execution_enabled_families(),
        )
    }
    return [
        (family, operator)
        for family in families.values()
        for operator in family.operators
        if operator.resource_class in (ResourceClass.COMP, ResourceClass.MEMORY)
    ]


def attention_linear_operators():
    return {
        name
        for profile in MODEL_ARCHITECTURE_REGISTRY.iter_profiles()
        for name in (
            *profile.attention_linear_ops.sharded_ops,
            *profile.attention_linear_ops.replicated_ops,
        )
    }


# --- Coverage --------------------------------------------------------------------------------


def test_every_operator_has_a_work_function_or_a_stated_reason():
    for family, operator in priced_registry_operators():
        priced = operator.profiling_name() in ROOFLINE_OPERATORS
        without = (
            family.family_id in FAMILIES_WITHOUT_ROOFLINE_WORK
            or operator.name in OPERATORS_WITHOUT_ROOFLINE_WORK
        )
        assert priced != without, f"{family.family_id}/{operator.name}"
    for name in attention_linear_operators() | set(get_target_embedded_mtp_linear_ops()):
        assert (name in ROOFLINE_OPERATORS) != (name in OPERATORS_WITHOUT_ROOFLINE_WORK), name


def test_the_tables_name_only_existing_operators_and_families():
    registry_operators = priced_registry_operators()
    known_names = (
        {operator.profiling_name() for _, operator in registry_operators}
        | attention_linear_operators()
        | set(get_target_embedded_mtp_linear_ops())
    )
    assert set(ROOFLINE_OPERATORS) <= known_names
    assert set(OPERATORS_WITHOUT_ROOFLINE_WORK) <= known_names | {
        operator.name for _, operator in registry_operators
    }
    assert set(FAMILIES_WITHOUT_ROOFLINE_WORK) <= {
        family.family_id for family in OPERATOR_REGISTRY.iter_execution_enabled_families()
    }
    assert all(reason for reason in FAMILIES_WITHOUT_ROOFLINE_WORK.values())
    assert all(reason for reason in OPERATORS_WITHOUT_ROOFLINE_WORK.values())


@pytest.mark.parametrize(
    "operator_name, reason",
    [
        ("attn_mla_prefill", "latent attention is outside the first roofline phase"),
        ("attn_dsa_indexer", "sparse attention is outside the first roofline phase"),
        ("dsv4_sparse_attention", "DeepSeek-V4 is outside the first roofline phase"),
        ("step5_layer_e2e", "Step5 is outside the first roofline phase"),
        ("final_residual", "Step5 is outside the first roofline phase"),
        ("attn_pre_proj_wq", "the roofline prices attn_pre_proj as a whole"),
        ("attn_tensor_parallel_allreduce", "not an operator the roofline timing mode knows"),
    ],
)
def test_an_operator_without_a_work_function_is_rejected_with_its_reason(operator_name, reason):
    with pytest.raises(ValueError, match=f"{operator_name!r} has no roofline work model: .*{reason}"):
        roofline_work(operator_name, dimensions("meta-llama/Llama-2-7b-hf"), TOKENS)


def test_work_counts_of_the_wrong_kind_are_rejected():
    with pytest.raises(TypeError, match="'attn_prefill' reads AttentionWork work counts, got int"):
        roofline_work("attn_prefill", dimensions("meta-llama/Llama-2-7b-hf"), TOKENS)


# --- Dense model: Llama-2-7b, hidden 4096, 32 query and 32 key heads of 128, FFN 11008, FP16 ---

LLAMA = "meta-llama/Llama-2-7b-hf"
LLAMA_HIDDEN = 4096
LLAMA_FFN = 11008
LLAMA_VOCABULARY = 32768


def llama_expectations(tensor_parallel_size):
    """Expected work on one rank: its heads and FFN width are the model's divided by the TP size."""
    heads_width = 32 * 128 // tensor_parallel_size
    ffn = LLAMA_FFN // tensor_parallel_size
    vocabulary = LLAMA_VOCABULARY // tensor_parallel_size
    qkv = 3 * heads_width
    return {
        ("attn_pre_proj", TOKENS): work(
            2 * TOKENS * LLAMA_HIDDEN * qkv,
            (LLAMA_HIDDEN * qkv + TOKENS * (LLAMA_HIDDEN + qkv)) * FP16_BYTES,
        ),
        ("attn_rope", TOKENS): work(
            3 * TOKENS * 2 * heads_width, 2 * TOKENS * 2 * heads_width * FP16_BYTES
        ),
        ("attn_prefill", ONE_PREFILL_REQUEST): work(
            4 * 5_050 * heads_width,
            (2 * 100 * heads_width + 2 * 100 * heads_width) * FP16_BYTES,
            launched_kernels=3,
        ),
        ("attn_prefill", A_CHUNK_ON_CACHED_CONTEXT): work(
            4 * (512 * 1024 + 512 * 513 // 2) * heads_width,
            (2 * 1536 * heads_width + 2 * 512 * heads_width) * FP16_BYTES,
            launched_kernels=3,
        ),
        # Each of the two new tokens reads its context and itself: 30 + 2 keys.
        ("attn_decode", TWO_DECODE_REQUESTS): work(
            4 * 32 * heads_width,
            (2 * 32 * heads_width + 2 * 2 * heads_width) * FP16_BYTES,
            launched_kernels=2,
        ),
        ("attn_kv_cache_save", KVCacheSaveWork(102, 3, 15)): work(0, 2 * 102 * 2 * heads_width * FP16_BYTES),
        ("attn_kv_cache_extract", TOKENS): work(0, 2 * TOKENS * 2 * heads_width * FP16_BYTES),
        ("attn_post_proj", TOKENS): work(
            2 * TOKENS * heads_width * LLAMA_HIDDEN,
            (heads_width * LLAMA_HIDDEN + TOKENS * (heads_width + LLAMA_HIDDEN)) * FP16_BYTES,
        ),
        # The model fuses the residual add into the norm: two tensors read, two written.
        ("input_layernorm", TOKENS): work(
            5 * TOKENS * LLAMA_HIDDEN, 4 * TOKENS * LLAMA_HIDDEN * FP16_BYTES
        ),
        ("post_attention_layernorm", TOKENS): work(
            5 * TOKENS * LLAMA_HIDDEN, 4 * TOKENS * LLAMA_HIDDEN * FP16_BYTES
        ),
        ("add", TOKENS): work(TOKENS * LLAMA_HIDDEN, 3 * TOKENS * LLAMA_HIDDEN * FP16_BYTES),
        ("emb", TOKENS): work(0, TOKENS * (8 + LLAMA_HIDDEN * 2 * FP16_BYTES)),
        ("mlp_up_proj", TOKENS): work(
            2 * TOKENS * LLAMA_HIDDEN * 2 * ffn,
            (LLAMA_HIDDEN * 2 * ffn + TOKENS * (LLAMA_HIDDEN + 2 * ffn)) * FP16_BYTES,
        ),
        ("mlp_act", TOKENS): work(5 * TOKENS * ffn, 3 * TOKENS * ffn * FP16_BYTES),
        ("mlp_down_proj", TOKENS): work(
            2 * TOKENS * ffn * LLAMA_HIDDEN,
            (ffn * LLAMA_HIDDEN + TOKENS * (ffn + LLAMA_HIDDEN)) * FP16_BYTES,
        ),
        ("lm_head_linear", TOKENS): work(
            2 * TOKENS * LLAMA_HIDDEN * vocabulary,
            (LLAMA_HIDDEN * vocabulary + TOKENS * (LLAMA_HIDDEN + vocabulary)) * FP16_BYTES,
        ),
        # Joining the embedding with the hidden states is a second kernel that copies both.
        ("mtp_fusion_proj", TOKENS): work(
            2 * TOKENS * 2 * LLAMA_HIDDEN * (LLAMA_HIDDEN // tensor_parallel_size),
            (
                2 * LLAMA_HIDDEN * (LLAMA_HIDDEN // tensor_parallel_size)
                + TOKENS * (2 * LLAMA_HIDDEN + LLAMA_HIDDEN // tensor_parallel_size)
                + 2 * TOKENS * 2 * LLAMA_HIDDEN
            )
            * FP16_BYTES,
            launched_kernels=2,
        ),
    }


# Replicated operators see the whole tensor at any TP size of the other domains.
REPLICATED = {"input_layernorm", "post_attention_layernorm", "add", "emb"}


@pytest.mark.parametrize("tensor_parallel_size", [1, 4])
def test_dense_model_work_matches_the_tensor_shapes(tensor_parallel_size):
    for (operator_name, counts), expected in llama_expectations(tensor_parallel_size).items():
        own_tp = 1 if operator_name in REPLICATED else tensor_parallel_size
        assert roofline_work(operator_name, dimensions(LLAMA, own_tp), counts) == expected, operator_name


def test_a_quantized_operator_reads_narrower_weights_and_uses_the_rate_of_its_precision():
    fp8 = dimensions(LLAMA, precision=PrecisionType.FP8)

    down_projection = roofline_work("mlp_down_proj", fp8, 4096)

    assert down_projection == work(
        2 * 4096 * LLAMA_FFN * LLAMA_HIDDEN,
        LLAMA_FFN * LLAMA_HIDDEN * 1 + 4096 * (LLAMA_FFN + LLAMA_HIDDEN) * FP16_BYTES,
        PrecisionType.FP8,
    )
    assert roofline_time_ms(down_projection, H200DeviceSKUConfig()) == pytest.approx(
        2 * 4096 * LLAMA_FFN * LLAMA_HIDDEN / H200_FP8_RATE * 1e3
    )
    fp16_time = roofline_time_ms(
        roofline_work("mlp_down_proj", dimensions(LLAMA), 4096), H200DeviceSKUConfig()
    )
    assert fp16_time == pytest.approx(2 * roofline_time_ms(down_projection, H200DeviceSKUConfig()))


def test_non_gated_ffn_layer_norm_and_bias():
    """Phi-2: hidden 2560, FFN 10240 without a gate, LayerNorm, bias on every projection."""
    phi = dimensions("microsoft/phi-2")
    hidden, ffn, qkv = 2560, 10240, 3 * 32 * 80

    assert roofline_work("mlp_up_proj", phi, TOKENS) == work(
        2 * TOKENS * hidden * ffn + TOKENS * ffn,
        (hidden * ffn + ffn + TOKENS * (hidden + ffn)) * FP16_BYTES,
    )
    assert roofline_work("mlp_act", phi, TOKENS) == work(5 * TOKENS * ffn, 2 * TOKENS * ffn * FP16_BYTES)
    assert roofline_work("input_layernorm", phi, TOKENS) == work(
        7 * TOKENS * hidden, 2 * TOKENS * hidden * FP16_BYTES
    )
    assert roofline_work("attn_pre_proj", phi, TOKENS) == work(
        2 * TOKENS * hidden * qkv + TOKENS * qkv,
        (hidden * qkv + qkv + TOKENS * (hidden + qkv)) * FP16_BYTES,
    )


# --- MoE model: Qwen3-30B-A3B-tiny, hidden 2048, 32 query and 4 key heads of 128, 16 experts
# --- of width 768, 8 experts per token, BF16.

QWEN = "Qwen3-30B-A3B-tiny"
QWEN_HIDDEN = 2048
QWEN_EXPERT_WIDTH = 768


FP8_BYTES = 1


def qwen_with_fp8_experts(quantization, tensor_parallel_size=1):
    model = dataclasses.replace(
        BaseModelConfig.create_from_name(QWEN), quantization_config=quantization
    )
    return OperatorDimensions(model, tensor_parallel_size, PrecisionType.FP8)


def domain_rows(expert_parallel_size, tokens, local_routed_rows=None, active_local_experts=8):
    routed_rows = 8 * tokens
    return LaneRoutedRows(
        expert_parallel_size=expert_parallel_size,
        domain_routed_rows=routed_rows,
        local_routed_rows=routed_rows if local_routed_rows is None else local_routed_rows,
        active_local_experts=active_local_experts,
    )


def test_moe_routing_operators_match_the_tensor_shapes():
    qwen = dimensions(QWEN)
    routed_rows = 8 * TOKENS

    assert roofline_work("moe_gating_linear", qwen, TOKENS) == work(
        2 * TOKENS * QWEN_HIDDEN * 16,
        (QWEN_HIDDEN * 16 + TOKENS * (QWEN_HIDDEN + 16)) * FP16_BYTES,
        PrecisionType.BF16,
    )
    # Reads 16 logits, writes 8 FP32 weights, 8 int32 expert ids and 8 int32 token-expert indices per token.
    assert roofline_work("moe_gating_routing_topk", qwen, TOKENS) == work(
        4 * TOKENS * 16,
        TOKENS * (16 * FP16_BYTES + 8 * (4 + 4 + 4)),
        PrecisionType.BF16,
        launched_kernels=4,
    )
    # Reads each routed row's int32 expert id, writes its int32 sorted position.
    assert roofline_work("moe_shuffling", qwen, domain_rows(1, TOKENS)) == work(
        2 * routed_rows, routed_rows * (4 + 4), PrecisionType.BF16, launched_kernels=1
    )


@pytest.mark.parametrize(
    "tokens, expert_parallel_size, launched_kernels",
    [
        # 127 tokens route 1016 rows, under the 1024 of the single-kernel shuffle; 128 route 1024.
        (127, 1, 1),
        (128, 1, 2),
        # The expert map of an EP lane adds two kernels.
        (127, 2, 3),
        (128, 2, 4),
    ],
)
def test_shuffling_kernels_cross_the_single_kernel_limit_with_and_without_an_expert_map(
    tokens, expert_parallel_size, launched_kernels
):
    shuffling = roofline_work("moe_shuffling", dimensions(QWEN), domain_rows(expert_parallel_size, tokens))

    assert shuffling.launched_kernels == launched_kernels
    assert shuffling.bytes_moved == 8 * tokens * (4 + 4)


def test_shuffling_of_more_than_64_experts_takes_two_kernels_at_any_size():
    """Qwen3-235B-A22B: 128 experts, 8 per token."""
    shuffling = roofline_work("moe_shuffling", dimensions("Qwen3-235B-A22B"), domain_rows(1, 1))

    assert shuffling.launched_kernels == 2


@pytest.mark.parametrize("tensor_parallel_size", [1, 2])
def test_grouped_gemm_of_one_ep_lane(tensor_parallel_size):
    """An EP2 lane: 800 routed rows in the domain, 400 of them on its own 8 experts."""
    lane = domain_rows(2, TOKENS, local_routed_rows=400)
    width = QWEN_EXPERT_WIDTH // tensor_parallel_size
    expert_weight_elements = (2 * width + width) * QWEN_HIDDEN

    grouped_gemm = roofline_work("moe_grouped_gemm", dimensions(QWEN, tensor_parallel_size), lane)

    assert grouped_gemm == work(
        # Both expert products and the routing-weight multiply over the lane's rows, then the
        # activation and the sum over every routed row of the domain.
        2 * 400 * expert_weight_elements + 400 * QWEN_HIDDEN + 5 * 800 * width + 800 * QWEN_HIDDEN,
        8 * expert_weight_elements * FP16_BYTES
        + 400 * ((QWEN_HIDDEN + width) * FP16_BYTES + 4)
        + (
            # Product outputs, the other lanes' rows written as zeros.
            800 * (2 * width + QWEN_HIDDEN)
            + 800 * (2 * width + width)
            + (800 + TOKENS) * QWEN_HIDDEN
        )
        * FP16_BYTES,
        PrecisionType.BF16,
        launched_kernels=4,
    )


def test_a_lane_without_local_rows_reads_no_weights_and_writes_zeros_for_the_domain():
    lane = domain_rows(2, TOKENS, local_routed_rows=0, active_local_experts=0)
    width = QWEN_EXPERT_WIDTH

    grouped_gemm = roofline_work("moe_grouped_gemm", dimensions(QWEN), lane)

    assert grouped_gemm == work(
        5 * 800 * width + 800 * QWEN_HIDDEN,
        (800 * (2 * width + QWEN_HIDDEN) + 800 * (2 * width + width) + (800 + TOKENS) * QWEN_HIDDEN)
        * FP16_BYTES,
        PrecisionType.BF16,
        launched_kernels=4,
    )


def test_fp8_experts_with_dynamic_per_tensor_scales_quantize_both_product_inputs():
    """Each quantization finds the largest magnitude, then quantizes: 4 + 2 * 2 kernels."""
    lane = domain_rows(1, TOKENS)
    fp8 = qwen_with_fp8_experts(QuantizationConfig(quant_method="fp8", activation_scheme="dynamic"))
    width = QWEN_EXPERT_WIDTH
    expert_weight_elements = (2 * width + width) * QWEN_HIDDEN
    quantized_elements = TOKENS * QWEN_HIDDEN + 800 * width

    grouped_gemm = roofline_work("moe_grouped_gemm", fp8, lane)
    bf16 = roofline_work("moe_grouped_gemm", dimensions(QWEN), lane)

    assert grouped_gemm == work(
        bf16.arithmetic_operations + 3 * quantized_elements,
        8 * expert_weight_elements * FP8_BYTES
        + 800 * ((QWEN_HIDDEN + width) * FP8_BYTES + 4)
        + (800 * (2 * width + QWEN_HIDDEN) + 800 * (2 * width + width) + (800 + TOKENS) * QWEN_HIDDEN)
        * FP16_BYTES
        + quantized_elements * (2 * FP16_BYTES + FP8_BYTES),
        PrecisionType.FP8,
        launched_kernels=8,
    )


@pytest.mark.parametrize(
    "quantization, named",
    [
        (QuantizationConfig(quant_method="fp8", activation_scheme="static"), "activation_scheme='static'"),
        (
            QuantizationConfig(
                quant_method="fp8",
                activation_scheme="dynamic",
                is_checkpoint_fp8_serialized=True,
                weight_block_size=(128, 128),
            ),
            r"weight_block_size=\(128, 128\)",
        ),
    ],
)
def test_fp8_experts_with_unverified_kernels_are_rejected_by_name(quantization, named):
    with pytest.raises(ValueError, match=f"no roofline work for FP8 experts with .*{named}"):
        roofline_work("moe_grouped_gemm", qwen_with_fp8_experts(quantization), domain_rows(1, TOKENS))


@pytest.mark.parametrize(
    "operator, fp8_experts, expert_parallel_size, launched_kernels",
    [
        ("moe_shuffling", False, 1, 2),
        ("moe_shuffling", False, 2, 4),
        ("moe_grouped_gemm", False, 1, 4),
        ("moe_grouped_gemm", False, 2, 4),
        ("moe_grouped_gemm", True, 1, 8),
    ],
)
def test_moe_work_is_that_of_one_fused_moe_chunk_and_a_larger_batch_is_rejected_by_name(
    operator, fp8_experts, expert_parallel_size, launched_kernels
):
    """vLLM v0.10.2 runs a batch above 32768 tokens as several chunks, each with its own kernels."""
    qwen = (
        qwen_with_fp8_experts(QuantizationConfig(quant_method="fp8", activation_scheme="dynamic"))
        if fp8_experts
        else dimensions(QWEN)
    )

    one_chunk = roofline_work(operator, qwen, domain_rows(expert_parallel_size, 32768))

    assert one_chunk.launched_kernels == launched_kernels
    with pytest.raises(ValueError, match=f"{operator} has roofline work for one fused-MoE chunk .* 32769 tokens"):
        roofline_work(operator, qwen, domain_rows(expert_parallel_size, 32769))


def test_generic_pre_projection_with_query_and_key_norms():
    """At TP2 a rank holds 16 query heads and 2 key heads; both norms run inside the scope."""
    query, key = 16 * 128, 2 * 128
    projected = query + 2 * key

    assert roofline_work("attn_pre_proj", dimensions(QWEN, 2), TOKENS) == work(
        2 * TOKENS * QWEN_HIDDEN * projected + 4 * TOKENS * query + 4 * TOKENS * key,
        (
            QWEN_HIDDEN * projected
            + TOKENS * (QWEN_HIDDEN + projected)
            + 2 * TOKENS * query
            + 2 * TOKENS * key
        )
        * FP16_BYTES,
        PrecisionType.BF16,
        launched_kernels=3,
    )


# --- Step architectures: a shared-width query that each rank projects onto its own heads ------


def test_step3_pre_projection_scope_holds_the_query_norm_and_the_query_projection():
    """step-moe-noquant at TP4: hidden 7168, shared query 2048, 16 query heads and 1 key head of 256."""
    step3 = dimensions("step-moe-noquant", 4)
    hidden, shared_query, query, key = 7168, 2048, 16 * 256, 256
    projected = shared_query + 2 * key

    assert roofline_work("attn_pre_proj", step3, TOKENS) == work(
        2 * TOKENS * hidden * projected + 4 * TOKENS * shared_query + 2 * TOKENS * shared_query * query,
        (
            hidden * projected
            + TOKENS * (hidden + projected)
            + 2 * TOKENS * shared_query
            + shared_query * query
            + TOKENS * (shared_query + query)
        )
        * FP16_BYTES,
        PrecisionType.BF16,
        launched_kernels=3,
    )
    # The shared expert is a gated FFN of width 5120 without bias.
    assert roofline_work("share_expert_up_proj", step3, TOKENS) == work(
        2 * TOKENS * hidden * 2 * 1280,
        (hidden * 2 * 1280 + TOKENS * (hidden + 2 * 1280)) * FP16_BYTES,
        PrecisionType.BF16,
    )
    assert roofline_work("share_expert_act", step3, TOKENS) == work(
        5 * TOKENS * 1280, 3 * TOKENS * 1280 * FP16_BYTES, PrecisionType.BF16
    )
    assert roofline_work("share_expert_down_proj", step3, TOKENS) == work(
        2 * TOKENS * 1280 * hidden,
        (1280 * hidden + TOKENS * (1280 + hidden)) * FP16_BYTES,
        PrecisionType.BF16,
    )


def test_step2_mini_times_the_query_norm_and_the_query_projection_on_their_own():
    """Step2Mini-tiny at TP2: hidden 2048, shared query 512, 8 query heads and 1 key head of 128."""
    step2 = dimensions("Step2Mini-tiny", 2)
    hidden, shared_query, query, key = 2048, 512, 8 * 128, 128
    projected = shared_query + 2 * key

    assert roofline_work("attn_pre_proj", step2, TOKENS) == work(
        2 * TOKENS * hidden * projected,
        (hidden * projected + TOKENS * (hidden + projected)) * FP16_BYTES,
        PrecisionType.BF16,
    )
    assert roofline_work("attn_inter_norm", step2, TOKENS) == work(
        4 * TOKENS * shared_query, 2 * TOKENS * shared_query * FP16_BYTES, PrecisionType.BF16
    )
    assert roofline_work("attn_wq_proj", step2, TOKENS) == work(
        2 * TOKENS * shared_query * query,
        (shared_query * query + TOKENS * (shared_query + query)) * FP16_BYTES,
        PrecisionType.BF16,
    )


# --- Qwen3.8: gated delta network layers and FP4 experts ---------------------------------------
# Hidden 8192. At TP8 a rank holds a key width of 2048 / 8 = 256, a value width of 16384 / 8 = 2048
# in 16 value heads of 128, and a convolution of 4 taps over 2 * 256 + 2048 = 2560 channels.

QWEN_GDN = "Qwen3.8-2.4T-A95B-Quark-MXFP4"
GDN_HIDDEN = 8192
GDN_KEY, GDN_VALUE, GDN_VALUE_HEADS, GDN_CONV, GDN_TAPS = 256, 2048, 16, 2560, 4
# One 128 by 128 FP32 matrix per value head; the last three convolution inputs in BF16.
GDN_RECURRENT_STATE_BYTES = GDN_VALUE_HEADS * 128 * 128 * 4
GDN_CONV_STATE_BYTES = (GDN_TAPS - 1) * GDN_CONV * FP16_BYTES


def gdn_core_by_hand(tokens, requests, requests_with_state):
    token_elements = 2 * GDN_KEY + 2 * GDN_VALUE
    return work(
        # Recurrence, convolution, its activation, query and key norms, gate activations,
        # output norm, output gate.
        7 * tokens * GDN_VALUE_HEADS * 128 * 128
        + 2 * GDN_TAPS * tokens * GDN_CONV
        + 5 * tokens * GDN_CONV
        + 4 * tokens * 2 * GDN_KEY
        + 5 * tokens * 2 * GDN_VALUE_HEADS
        + 4 * tokens * GDN_VALUE
        + 5 * tokens * GDN_VALUE,
        # Each state is written once and read once when the request has one.
        (requests + requests_with_state) * (GDN_RECURRENT_STATE_BYTES + GDN_CONV_STATE_BYTES)
        + tokens * token_elements * FP16_BYTES
        + GDN_TAPS * GDN_CONV * FP16_BYTES
        + 2 * tokens * GDN_CONV * FP16_BYTES
        + 2 * tokens * GDN_CONV * FP16_BYTES
        + 2 * tokens * 2 * GDN_KEY * FP16_BYTES
        + 2 * tokens * 2 * GDN_VALUE_HEADS * FP16_BYTES
        + 2 * tokens * GDN_VALUE * FP16_BYTES
        + 3 * tokens * GDN_VALUE * FP16_BYTES,
        PrecisionType.FP32,
        launched_kernels=7,
    )


def test_gdn_projections_match_the_tensor_shapes():
    """The input scope projects onto query, key, value and output gate, and onto two gates per value head."""
    gdn = dimensions(QWEN_GDN, 8)
    conv_input_and_gate = 2 * GDN_KEY + 2 * GDN_VALUE
    head_gates = 2 * GDN_VALUE_HEADS

    assert roofline_work("gdn_input_projections", gdn, TWO_GDN_PREFILL_REQUESTS) == work(
        2 * TOKENS * GDN_HIDDEN * (conv_input_and_gate + head_gates),
        (
            GDN_HIDDEN * (conv_input_and_gate + head_gates)
            + TOKENS * (2 * GDN_HIDDEN + conv_input_and_gate + head_gates)
        )
        * FP16_BYTES,
        PrecisionType.BF16,
        launched_kernels=2,
    )
    assert roofline_work("gdn_output_projection", gdn, TWO_GDN_PREFILL_REQUESTS) == work(
        2 * TOKENS * GDN_VALUE * GDN_HIDDEN,
        (GDN_VALUE * GDN_HIDDEN + TOKENS * (GDN_VALUE + GDN_HIDDEN)) * FP16_BYTES,
        PrecisionType.BF16,
    )


def test_gdn_core_follows_the_tokens_and_the_states_of_the_call():
    gdn = dimensions(QWEN_GDN, 8)

    assert roofline_work("gdn_core_prefill", gdn, TWO_GDN_PREFILL_REQUESTS) == gdn_core_by_hand(
        TOKENS, requests=2, requests_with_state=1
    )
    assert roofline_work("gdn_core_decode", gdn, THREE_GDN_DECODE_REQUESTS) == gdn_core_by_hand(
        3, requests=3, requests_with_state=3
    )


def test_gdn_recurrence_takes_the_single_precision_rate_of_the_device():
    core = roofline_work("gdn_core_prefill", dimensions(QWEN_GDN, 8), TWO_GDN_PREFILL_REQUESTS)

    assert ROOFLINE_OPERATORS["gdn_core_prefill"].own_arithmetic_precision is PrecisionType.FP32
    assert roofline_time_ms(core, H200DeviceSKUConfig()) == pytest.approx(
        core.arithmetic_operations / H200_FP32_RATE * 1e3
    )


def test_fp4_experts_are_read_at_half_a_byte_and_computed_at_the_model_precision():
    """512 experts of width 2048 / 8 = 256 at TP8; the products read the activations, so 4 kernels."""
    fp4 = dimensions(QWEN_GDN, 8, PrecisionType.FP4)
    lane = LaneRoutedRows(
        expert_parallel_size=1, domain_routed_rows=1000, local_routed_rows=1000, active_local_experts=300
    )
    width = 256
    expert_weight_elements = (2 * width + width) * GDN_HIDDEN

    grouped_gemm = roofline_work("moe_grouped_gemm", fp4, lane)

    assert grouped_gemm == work(
        2 * 1000 * expert_weight_elements + 1000 * GDN_HIDDEN + 5 * 1000 * width + 1000 * GDN_HIDDEN,
        300 * expert_weight_elements * 0.5
        + 1000 * ((GDN_HIDDEN + width) * FP16_BYTES + 4)
        + (1000 * (2 * width + GDN_HIDDEN) + 1000 * (2 * width + width) + (1000 + 100) * GDN_HIDDEN)
        * FP16_BYTES,
        PrecisionType.BF16,
        launched_kernels=4,
    )
    assert math.isfinite(roofline_time_ms(grouped_gemm, H200DeviceSKUConfig()))


# --- Every operator of the supported models ---------------------------------------------------

SUPPORTED_MODELS = [
    (LLAMA, 1),
    ("llama2_7b_dense_example", 4),
    ("Llama-3.1-405B-Instruct-FP8", 8),
    ("microsoft/phi-2", 1),
    (QWEN, 2),
    ("Qwen3-235B-A22B", 8),
    (QWEN_GDN, 8),
    ("step-moe-noquant", 4),
    ("Step2Mini-tiny", 2),
]


@pytest.mark.parametrize("model_name, tensor_parallel_size", SUPPORTED_MODELS)
def test_every_operator_of_a_supported_model_has_roofline_work(model_name, tensor_parallel_size):
    model_dimensions = dimensions(model_name, tensor_parallel_size)
    model = model_dimensions.model
    manifest = build_operator_manifest(model)
    attention_linear_ops = model.get_model_architecture_profile().attention_linear_ops
    operator_names = {
        operator.profiling_name()
        for operator in manifest.operators()
        if operator.resource_class in (ResourceClass.COMP, ResourceClass.MEMORY)
    } | {*attention_linear_ops.sharded_ops, *attention_linear_ops.replicated_ops}

    assert not {binding.family_id for binding in manifest.family_bindings} & set(
        FAMILIES_WITHOUT_ROOFLINE_WORK
    )
    assert operator_names - set(ROOFLINE_OPERATORS) <= set(OPERATORS_WITHOUT_ROOFLINE_WORK)
    for operator_name in operator_names & set(ROOFLINE_OPERATORS):
        counts = COUNTS_OF_EVERY_KIND[ROOFLINE_OPERATORS[operator_name].counts]
        operator_work = roofline_work(operator_name, model_dimensions, counts)
        assert operator_work.bytes_moved > 0, operator_name
        assert operator_work.arithmetic_operations >= 0, operator_name
        assert math.isfinite(roofline_time_ms(operator_work, H200DeviceSKUConfig())), operator_name


# --- Time ------------------------------------------------------------------------------------


def test_time_is_the_larger_of_the_arithmetic_time_and_the_memory_time():
    device = H200DeviceSKUConfig()
    compute_bound = work(arithmetic_operations=H200_FP16_RATE, bytes_moved=H200_MEMORY_BANDWIDTH / 2)
    memory_bound = work(arithmetic_operations=H200_FP16_RATE / 4, bytes_moved=H200_MEMORY_BANDWIDTH * 3)

    assert roofline_time_ms(compute_bound, device) == pytest.approx(1_000)
    assert roofline_time_ms(memory_bound, device) == pytest.approx(3_000)


def test_a_projection_is_memory_bound_at_few_tokens_and_compute_bound_at_many():
    device = H200DeviceSKUConfig()
    llama = dimensions(LLAMA)
    weight_elements = LLAMA_HIDDEN * 2 * LLAMA_FFN

    few = roofline_time_ms(roofline_work("mlp_up_proj", llama, 100), device)
    many = roofline_time_ms(roofline_work("mlp_up_proj", llama, 4096), device)

    assert few == pytest.approx(
        (weight_elements + 100 * (LLAMA_HIDDEN + 2 * LLAMA_FFN)) * FP16_BYTES / H200_MEMORY_BANDWIDTH * 1e3
    )
    assert many == pytest.approx(2 * 4096 * weight_elements / H200_FP16_RATE * 1e3)


def test_user_set_terms_change_the_time_and_the_defaults_do_not():
    device = H200DeviceSKUConfig()
    compute_bound = work(H200_FP16_RATE, H200_MEMORY_BANDWIDTH / 2, launched_kernels=4)

    assert roofline_time_ms(compute_bound, device, RooflineSettings()) == roofline_time_ms(
        compute_bound, device
    )
    assert roofline_time_ms(
        compute_bound, device, RooflineSettings(compute_efficiency=0.5)
    ) == pytest.approx(2_000)
    # The memory time stays below the arithmetic time until the efficiency drops under one half.
    assert roofline_time_ms(
        compute_bound, device, RooflineSettings(memory_efficiency=0.8)
    ) == pytest.approx(1_000)
    assert roofline_time_ms(
        compute_bound, device, RooflineSettings(memory_efficiency=0.25)
    ) == pytest.approx(2_000)
    assert roofline_time_ms(
        compute_bound, device, RooflineSettings(kernel_launch_time_ms=0.01)
    ) == pytest.approx(1_000.04)


@pytest.mark.parametrize(
    "settings, message",
    [
        (dict(kernel_launch_time_ms=-0.1), "kernel_launch_time_ms must be finite and not negative"),
        (dict(kernel_launch_time_ms=float("nan")), "kernel_launch_time_ms must be finite"),
        (dict(kernel_launch_time_ms=float("inf")), "kernel_launch_time_ms must be finite"),
        (dict(compute_efficiency=0.0), r"compute_efficiency must be in \(0, 1\]"),
        (dict(memory_efficiency=1.5), r"memory_efficiency must be in \(0, 1\]"),
    ],
)
def test_user_set_terms_outside_their_range_are_rejected(settings, message):
    with pytest.raises(ValueError, match=message):
        RooflineSettings(**settings)


def test_a_device_without_published_values_stops_with_the_missing_value():
    with pytest.raises(ValueError, match="Device H800 has no"):
        roofline_time_ms(work(1.0, 1.0), H800DeviceSKUConfig())


def test_work_of_a_scope_sums_its_kernels_and_keeps_the_first_precision():
    product = work(100.0, 10.0, PrecisionType.FP8)
    norm = work(4.0, 6.0, PrecisionType.BF16, launched_kernels=2)

    assert product.followed_by(norm) == work(104.0, 16.0, PrecisionType.FP8, launched_kernels=3)


ELEMENTWISE_KERNELS = {
    name: kernel for name, kernel in vars(kernels).items() if isinstance(kernel, kernels.ElementwiseKernel)
}


def test_elementwise_kernels_are_memory_bound_on_every_device_with_published_values():
    """Their operation counts are estimates; this is why the estimates do not set the time."""
    llama = BaseModelConfig.create_from_name(LLAMA)
    assert len(ELEMENTWISE_KERNELS) >= 8
    checked = 0
    for device_class in get_all_subclasses(BaseDeviceSKUConfig):
        device = device_class()
        for precision in device.peak_arithmetic_tflops:
            for name, kernel in ELEMENTWISE_KERNELS.items():
                kernel_work = kernels.elementwise(
                    kernel, OperatorDimensions(llama, 1, precision), TOKENS * LLAMA_HIDDEN
                )
                assert roofline_time_ms(kernel_work, device) == pytest.approx(
                    kernel_work.bytes_moved / device.memory_bandwidth() * 1e3
                ), (device.get_type().name, precision.name, name)
                checked += 1
    assert checked > 0
