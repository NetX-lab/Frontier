"""Roofline work: operator coverage, values computed by hand from tensor shapes, and the time function."""

from __future__ import annotations

import dataclasses
import math

import pytest

from frontier.attention import families as attention_families
from frontier.attention.deepseek_v4 import CSA_VARIANT
from frontier.attention.dsv4_features import DeepSeekV4BatchFeatures, build_dsv4_features
from frontier.attention.gdn.features import GDNBatchFeatures
from frontier.attention.step5 import Step5AttentionWorkload, describe_step5_layer
from frontier.config.device_sku_config import (
    BaseDeviceSKUConfig,
    H200DeviceSKUConfig,
    H800DeviceSKUConfig,
)
from frontier.config.model_config import BaseModelConfig, QuantizationConfig
from frontier.config.precision_type import PrecisionType
from frontier.config.quantization_manager import QuantizationManager
from frontier.config.utils import get_all_subclasses
from frontier.model_architectures import MODEL_ARCHITECTURE_REGISTRY
from frontier.operator_work.attention import AttentionWork, KVCacheSaveWork
from frontier.operator_work.grouped_gemm import LaneRoutedRows
from frontier.operator_work.roofline import kernels
from frontier.operator_work.roofline.deepseek_v4_attention import DeepSeekV4AttentionWork
from frontier.operator_work.roofline.dimensions import OperatorDimensions
from frontier.operator_work.roofline.operators import (
    FAMILIES_WITHOUT_ROOFLINE_WORK,
    OPERATORS_WITHOUT_ROOFLINE_WORK,
    ROOFLINE_OPERATORS,
    roofline_work,
)
from frontier.operator_work.roofline.precisions import OperatorPrecisions
from frontier.operator_work.roofline.step5_attention import Step5AttentionWork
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
# Two requests in a layer that pools every 4 tokens: 40 and 60 query tokens after 100 and 240
# cached ones, 100 real tokens in 104 padded rows. A query's window reaches 127 tokens back, so
# the windows span 40 + 100 and 60 + 127 rows; the requests hold 140 // 4 and 300 // 4 compressed rows.
A_DSV4_PREFILL_AT_RATIO_4 = DeepSeekV4AttentionWork(
    DeepSeekV4BatchFeatures(
        "prefill",
        {
            "num_sequences": 2,
            "num_query_tokens": 100,
            "padded_rows": 104,
            "sum_swa_key_pairs": 9_000,
            "sum_compressed_key_pairs": 2_000,
            "sum_selected_key_pairs": 1_500,
            "num_compressed_writes": 25,
            "min_query_len": 40,
            "max_query_len": 60,
            "min_context_len": 100,
            "max_context_len": 240,
            "max_key_len": 300,
        },
        query_and_context_lengths=((40, 100), (60, 240)),
    ),
    compress_ratio=4,
)

STEP5 = "stepfun-ai/Step-5-Preview"
STEP5_SLIDING_LAYER, STEP5_SPARSE_LAYER = 0, 3


def step5_workload(phase, query_lengths, sequence_lengths, rows, block_table_columns, graph_mode):
    """An attention call with blocks of 16 tokens and a context limit of 7168 tokens."""
    return Step5AttentionWorkload.from_lengths(
        BaseModelConfig.create_from_name(STEP5),
        phase=phase,
        query_lengths=query_lengths,
        sequence_lengths=sequence_lengths,
        physical_query_rows=rows,
        block_size_tokens=16,
        block_table_columns=block_table_columns,
        max_model_len_tokens=7168,
        graph_mode=graph_mode,
    )


def step5_scope(layer_id, workload, scope):
    """Work counts of one scope of a layer at TP8, with the steps the layer names for the call."""
    metadata = describe_step5_layer(
        BaseModelConfig.create_from_name(STEP5),
        layer_id,
        attention_tp_size=8,
        moe_tp_size=1,
        expert_parallel_size=16,
    )
    return Step5AttentionWork(
        metadata, workload, scope, dict(metadata.attention_scopes(workload))[scope]
    )


# The last 1024 tokens of a 6144-token prompt.
A_STEP5_PREFILL_CHUNK = step5_workload("prefill", (1024,), (6144,), 1024, 384, "none")
# One token each for requests of 6145 and 300 tokens, with a block table for the whole context limit.
TWO_STEP5_DECODE_REQUESTS = step5_workload("decode", (1, 1), (6145, 300), 2, 448, "full")

COUNTS_OF_EVERY_KIND = {
    int: TOKENS,
    AttentionWork: A_MIXED_BATCH,
    KVCacheSaveWork: KVCacheSaveWork(102, 3, 15),
    LaneRoutedRows: LaneRoutedRows(
        expert_parallel_size=2, domain_routed_rows=800, local_routed_rows=400, active_local_experts=8
    ),
    GDNBatchFeatures: TWO_GDN_PREFILL_REQUESTS,
    DeepSeekV4AttentionWork: A_DSV4_PREFILL_AT_RATIO_4,
    Step5AttentionWork: step5_scope(
        STEP5_SPARSE_LAYER, A_STEP5_PREFILL_CHUNK, "step5_sparse_attention"
    ),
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
        ("attn_mla_prefill", "the latent attention work has not been modeled"),
        ("attn_dsa_indexer", "the DeepSeek-V3.2 sparse attention work has not been modeled"),
        ("dsv4_query_padding", "no attention workload the simulator builds contains it"),
        ("step5_layer_e2e", "the roofline prices the scopes inside it"),
        ("moe_input_quantize", "which a roofline run rejects"),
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
        # The model fuses the residual add into the norm: two tensors read, two
        # written, and the norm weight read once.
        ("input_layernorm", TOKENS): work(
            5 * TOKENS * LLAMA_HIDDEN, (4 * TOKENS + 1) * LLAMA_HIDDEN * FP16_BYTES
        ),
        ("post_attention_layernorm", TOKENS): work(
            5 * TOKENS * LLAMA_HIDDEN, (4 * TOKENS + 1) * LLAMA_HIDDEN * FP16_BYTES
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


def llama_with_fp8_weights(quantization):
    model = dataclasses.replace(
        BaseModelConfig.create_from_name(LLAMA), quantization_config=quantization
    )
    return OperatorDimensions(model, 1, PrecisionType.FP8)


@pytest.mark.parametrize(
    "weight_block_size, quantize_kernels", [(None, 2), ((128, 128), 1)]
)
def test_an_fp8_projection_quantizes_its_input_and_uses_the_fp8_rate(
    weight_block_size, quantize_kernels
):
    """The input is read by every quantization kernel, written as FP8 and read by the product."""
    fp8 = llama_with_fp8_weights(
        QuantizationConfig(
            quant_method="fp8",
            activation_scheme="dynamic",
            is_checkpoint_fp8_serialized=weight_block_size is not None,
            weight_block_size=weight_block_size,
        )
    )
    input_elements = 4096 * LLAMA_FFN
    operations = 2 * 4096 * LLAMA_FFN * LLAMA_HIDDEN + 3 * input_elements

    down_projection = roofline_work("mlp_down_proj", fp8, 4096)

    assert down_projection == work(
        operations,
        LLAMA_FFN * LLAMA_HIDDEN * FP8_BYTES
        + input_elements * (quantize_kernels * FP16_BYTES + FP8_BYTES + FP8_BYTES)
        + 4096 * LLAMA_HIDDEN * FP16_BYTES,
        PrecisionType.FP8,
        launched_kernels=1 + quantize_kernels,
    )
    assert roofline_time_ms(down_projection, H200DeviceSKUConfig()) == pytest.approx(
        operations / H200_FP8_RATE * 1e3
    )


def test_an_fp8_projection_with_static_input_scales_is_rejected():
    fp8 = llama_with_fp8_weights(QuantizationConfig(quant_method="fp8", activation_scheme="static"))
    with pytest.raises(ValueError, match="FP8 product with activation_scheme='static'"):
        roofline_work("mlp_down_proj", fp8, 4096)


def test_non_gated_ffn_layer_norm_and_bias():
    """Phi-2: hidden 2560, FFN 10240 without a gate, LayerNorm, bias on every projection."""
    phi = dimensions("microsoft/phi-2")
    hidden, ffn, qkv = 2560, 10240, 3 * 32 * 80

    assert roofline_work("mlp_up_proj", phi, TOKENS) == work(
        2 * TOKENS * hidden * ffn + TOKENS * ffn,
        (hidden * ffn + ffn + TOKENS * (hidden + ffn)) * FP16_BYTES,
    )
    assert roofline_work("mlp_act", phi, TOKENS) == work(5 * TOKENS * ffn, 2 * TOKENS * ffn * FP16_BYTES)
    # LayerNorm reads its weight and its bias once.
    assert roofline_work("input_layernorm", phi, TOKENS) == work(
        7 * TOKENS * hidden, (2 * TOKENS + 2) * hidden * FP16_BYTES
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


@pytest.fixture
def declared_dimensions():
    """Dimensions of a model's operators under its own quantization settings."""

    def of_model(model_name, *operators):
        model = BaseModelConfig.create_from_name(model_name)
        QuantizationManager.reset()
        quantization = QuantizationManager()
        quantization.configure_from_model_config(model)
        precisions = OperatorPrecisions(model, quantization)
        return [precisions.dimensions(operator, 1) for operator in operators]

    yield of_model
    QuantizationManager.reset()


@pytest.mark.parametrize("operator", ["input_layernorm", "post_attention_layernorm"])
def test_step5_fused_norm_reads_and_writes_a_single_precision_residual(declared_dimensions, operator):
    """Step5 sets norm_dtype float32 and keeps its residual stream in single precision."""
    hidden = 4096
    (norm,) = declared_dimensions(STEP5, operator)

    # BF16 layer output and normalized output, FP32 residual read and written, FP32 weight.
    assert roofline_work(operator, norm, TOKENS) == work(
        5 * TOKENS * hidden,
        TOKENS * hidden * (2 * FP16_BYTES + 2 * 4) + hidden * 4,
        PrecisionType.FP32,
    )


@pytest.mark.parametrize(
    "model_name, experts, top_k, weight_precision, weight_bytes, logit_precision, logit_bytes, "
    "expert_id_bytes",
    [
        # Step5 declares a single-precision gate weight and router (frontier/attention/step5.py).
        (STEP5, 352, 8, PrecisionType.FP32, 4, PrecisionType.FP32, 4, 4),
        # DeepSeek-V4 keeps the gate weight in the model precision, selects on
        # float32 scores and passes int64 expert ids on.
        ("deepseek-ai/DeepSeek-V4-Flash", 256, 6, PrecisionType.BF16, 2, PrecisionType.FP32, 4, 8),
        ("Qwen3-235B-A22B", 128, 8, PrecisionType.BF16, 2, PrecisionType.BF16, 2, 4),
    ],
)
def test_router_tensors_have_the_precisions_the_model_declares(
    declared_dimensions, model_name, experts, top_k, weight_precision, weight_bytes,
    logit_precision, logit_bytes, expert_id_bytes,
):
    hidden = 4096
    gate, selection = declared_dimensions(model_name, "moe_gating_linear", "moe_gating_routing_topk")

    # Weight, model-precision input, logits in the precision the selection reads.
    assert roofline_work("moe_gating_linear", gate, TOKENS) == work(
        2 * TOKENS * hidden * experts,
        weight_bytes * hidden * experts + FP16_BYTES * TOKENS * hidden + logit_bytes * TOKENS * experts,
        weight_precision,
    )
    assert roofline_work("moe_gating_routing_topk", selection, TOKENS) == work(
        4 * TOKENS * experts,
        TOKENS * (logit_bytes * experts + top_k * (4 + expert_id_bytes + 4)),
        logit_precision,
        launched_kernels=4,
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


def test_fp8_experts_with_block_wise_weight_scales_quantize_each_product_input_in_one_kernel():
    """One kernel per quantization reads its input once: 4 + 2 * 1 kernels."""
    lane = domain_rows(1, TOKENS)
    per_tensor = qwen_with_fp8_experts(QuantizationConfig(quant_method="fp8", activation_scheme="dynamic"))
    per_group = qwen_with_fp8_experts(
        QuantizationConfig(
            quant_method="fp8",
            activation_scheme="dynamic",
            is_checkpoint_fp8_serialized=True,
            weight_block_size=(128, 128),
        )
    )
    quantized_elements = TOKENS * QWEN_HIDDEN + 800 * QWEN_EXPERT_WIDTH

    grouped_gemm = roofline_work("moe_grouped_gemm", per_group, lane)
    two_kernels_per_input = roofline_work("moe_grouped_gemm", per_tensor, lane)

    assert grouped_gemm == work(
        two_kernels_per_input.arithmetic_operations,
        two_kernels_per_input.bytes_moved - quantized_elements * FP16_BYTES,
        PrecisionType.FP8,
        launched_kernels=6,
    )


def test_fp8_experts_with_static_input_scales_are_rejected_by_name():
    quantization = QuantizationConfig(quant_method="fp8", activation_scheme="static")
    with pytest.raises(ValueError, match="FP8 product with activation_scheme='static'"):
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
    # The recurrence reads query, key, value and two gate inputs per value head, and writes its output.
    recurrence_token_elements = 2 * GDN_KEY + 2 * GDN_VALUE + 2 * GDN_VALUE_HEADS
    return work(
        # Recurrence with its query and key normalization and its gates; convolution with its activation.
        tokens * (7 * GDN_VALUE_HEADS * 128 * 128 + 3 * 2 * GDN_KEY + 5 * GDN_VALUE_HEADS)
        + (2 * GDN_TAPS + 5) * tokens * GDN_CONV,
        # Each state is written once and read once when the request has one.
        (requests + requests_with_state) * (GDN_RECURRENT_STATE_BYTES + GDN_CONV_STATE_BYTES)
        + tokens * recurrence_token_elements * FP16_BYTES
        + GDN_TAPS * GDN_CONV * FP16_BYTES
        + 2 * tokens * GDN_CONV * FP16_BYTES,
        PrecisionType.FP32,
        launched_kernels=2,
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


def test_gdn_output_scope_norms_and_gates_the_core_output_before_its_projection():
    """vLLM's output part reads the core output and the output gate and writes their gated norm."""
    gdn = dimensions(QWEN_GDN, 8)
    value_head_width = GDN_VALUE // GDN_VALUE_HEADS

    assert roofline_work("gdn_output_projection", gdn, TWO_GDN_PREFILL_REQUESTS) == work(
        2 * TOKENS * GDN_VALUE * GDN_HIDDEN + (4 + 5) * TOKENS * GDN_VALUE,
        (
            GDN_VALUE * GDN_HIDDEN
            + TOKENS * (GDN_VALUE + GDN_HIDDEN)
            + 3 * TOKENS * GDN_VALUE
            + value_head_width
        )
        * FP16_BYTES,
        PrecisionType.BF16,
        launched_kernels=2,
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


def test_fp4_experts_skip_the_rows_routed_to_other_lanes():
    """Marlin writes, activates and sums only the lane's own 400 of the domain's 1000 routed rows;
    the output holds all 100 tokens of the domain."""
    fp4 = dimensions(QWEN_GDN, 8, PrecisionType.FP4)
    lane = LaneRoutedRows(
        expert_parallel_size=2, domain_routed_rows=1000, local_routed_rows=400, active_local_experts=150
    )
    width = 256
    expert_weight_elements = (2 * width + width) * GDN_HIDDEN

    assert roofline_work("moe_grouped_gemm", fp4, lane) == work(
        2 * 400 * expert_weight_elements + 400 * GDN_HIDDEN + 5 * 400 * width + 400 * GDN_HIDDEN,
        150 * expert_weight_elements * 0.5
        + 400 * ((GDN_HIDDEN + width) * FP16_BYTES + 4)
        + (400 * (2 * width + GDN_HIDDEN) + 400 * (2 * width + width) + (400 + 100) * GDN_HIDDEN)
        * FP16_BYTES,
        PrecisionType.BF16,
        launched_kernels=4,
    )


# --- DeepSeek-V4-Flash at TP8: BF16, hidden 4096, 8 of 64 query heads of 512 per rank ---------
# A rank's query width is 8 * 512 = 4096 and the attention kernel pads it to 64 heads, 32768.
# One key-value head of 512; low-rank query and output of 1024; 8 output groups, one per rank.
# Index: 64 heads of 128, 512 rows kept. Cache rows: 584 bytes, 132 bytes for the index.

DSV4 = "deepseek-ai/DeepSeek-V4-Flash"
DSV4_HIDDEN, DSV4_HEAD, DSV4_ROPE, DSV4_RANK = 4096, 512, 64, 1024
DSV4_LOCAL_HEADS, DSV4_LOCAL_QUERY, DSV4_PADDED_QUERY = 8, 4096, 32768
DSV4_INDEX_HEADS, DSV4_INDEX_HEAD, DSV4_INDEX_QUERY, DSV4_INDEX_KEPT = 64, 128, 8192, 512
DSV4_CACHE_ROW, DSV4_INDEX_CACHE_ROW = 584, 132
DSV4_ROWS, DSV4_REAL_TOKENS, DSV4_WRITES = 104, 100, 25
DSV4_WINDOW_PAIRS, DSV4_COMPRESSED_PAIRS, DSV4_SELECTED_PAIRS = 9_000, 2_000, 1_500
DSV4_WINDOW_ROWS, DSV4_COMPRESSED_ROWS = 327, 110


def dsv4_linear(tokens, in_features, out_features):
    return work(
        2 * tokens * in_features * out_features,
        (in_features * out_features + tokens * (in_features + out_features)) * FP16_BYTES,
        PrecisionType.BF16,
    )


def test_dsv4_query_and_output_scopes_match_the_tensor_shapes():
    dsv4 = dimensions(DSV4, 8)

    def scope(name):
        return roofline_work(name, dsv4, A_DSV4_PREFILL_AT_RATIO_4)

    fused_width = DSV4_RANK + DSV4_HEAD
    assert scope("dsv4_fused_qkv_projection") == dsv4_linear(DSV4_ROWS, DSV4_HIDDEN, fused_width)
    assert scope("dsv4_fused_qkv_rmsnorm") == work(
        4 * DSV4_ROWS * fused_width, (2 * DSV4_ROWS + 1) * fused_width * FP16_BYTES, PrecisionType.BF16
    )
    assert scope("dsv4_q_projection") == dsv4_linear(DSV4_ROWS, DSV4_RANK, DSV4_LOCAL_QUERY)
    assert scope("dsv4_fused_q_kv_prepare") == work(
        # Query norm, rotation of the 8 query heads and the key-value head, key-value quantization.
        DSV4_ROWS * (4 * DSV4_LOCAL_QUERY + 3 * (DSV4_LOCAL_HEADS + 1) * DSV4_ROPE + 3 * DSV4_HEAD),
        DSV4_ROWS * (DSV4_LOCAL_QUERY + DSV4_PADDED_QUERY + DSV4_HEAD) * FP16_BYTES
        + DSV4_REAL_TOKENS * DSV4_CACHE_ROW,
        PrecisionType.BF16,
    )
    assert scope("dsv4_output_inv_rope_quant") == work(
        DSV4_ROWS * (3 * DSV4_LOCAL_HEADS * DSV4_ROPE + 3 * DSV4_LOCAL_QUERY),
        DSV4_ROWS * DSV4_LOCAL_QUERY * (FP16_BYTES + 1),
        PrecisionType.BF16,
    )
    # One group of 8 heads per rank: FP8 input of 4096, weight 4096 by 1024.
    assert scope("dsv4_grouped_output_projection") == work(
        2 * DSV4_ROWS * DSV4_LOCAL_QUERY * DSV4_RANK,
        DSV4_LOCAL_QUERY * DSV4_RANK * FP16_BYTES
        + DSV4_ROWS * (DSV4_LOCAL_QUERY * 1 + DSV4_RANK * FP16_BYTES),
        PrecisionType.BF16,
    )
    assert scope("dsv4_output_projection") == dsv4_linear(DSV4_ROWS, DSV4_RANK, DSV4_HIDDEN)


def test_dsv4_sparse_attention_computes_per_pair_and_reads_each_cache_row_once():
    attention = roofline_work("dsv4_sparse_attention", dimensions(DSV4, 8), A_DSV4_PREFILL_AT_RATIO_4)

    assert attention == work(
        4 * (DSV4_WINDOW_PAIRS + DSV4_SELECTED_PAIRS) * DSV4_PADDED_QUERY,
        (DSV4_WINDOW_ROWS + DSV4_COMPRESSED_ROWS) * DSV4_CACHE_ROW
        + 2 * DSV4_ROWS * DSV4_PADDED_QUERY * FP16_BYTES,
        PrecisionType.BF16,
    )


def test_dsv4_cache_rows_are_counted_per_request():
    """Fresh prefills of 2 and 1000 tokens read 1002 window rows and hold 0 + 250 compressed rows."""
    dsv4 = dimensions(DSV4, 8)
    features = build_dsv4_features(
        [2, 1000],
        [0, 0],
        [False, False],
        variant=CSA_VARIANT,
        compress_ratio=4,
        sliding_window=dsv4.model.sliding_window,
        index_topk=dsv4.model.index_topk,
        padded_rows=1002,
    )
    counts = DeepSeekV4AttentionWork(features, compress_ratio=4)

    attention = roofline_work("dsv4_sparse_attention", dsv4, counts)
    assert attention.bytes_moved == (1002 + 250) * DSV4_CACHE_ROW + 2 * 1002 * DSV4_PADDED_QUERY * FP16_BYTES
    scores = roofline_work("dsv4_index_scores", dsv4, counts)
    assert scores.bytes_moved == (
        250 * DSV4_INDEX_CACHE_ROW
        + 1002 * (DSV4_INDEX_QUERY * 1 + DSV4_INDEX_HEADS * 4)
        + features.values["sum_compressed_key_pairs"] * 4
    )


@pytest.mark.parametrize(
    "prefix, width, cache_row, rotary_width",
    [
        ("dsv4_compressor", DSV4_HEAD, DSV4_CACHE_ROW, DSV4_ROPE),
        ("dsv4_index_compressor", DSV4_INDEX_HEAD, DSV4_INDEX_CACHE_ROW, DSV4_ROPE),
    ],
)
@pytest.mark.parametrize("ratio, overlap", [(4, 2), (128, 1)])
def test_dsv4_compressor_scopes_follow_the_ratio_and_the_window_overlap(
    prefix, width, cache_row, rotary_width, ratio, overlap
):
    """A token adds values and scores for each window it belongs to; a write pools ``ratio`` tokens.

    The projection writes FP32 values and scores, and the save adds one
    position embedding row per token to the scores: at most ``ratio`` distinct rows.
    vLLM stores 512-element rows without overlap in two kernels.
    """
    dsv4 = dimensions(DSV4, 8)
    counts = dataclasses.replace(A_DSV4_PREFILL_AT_RATIO_4, compress_ratio=ratio)
    state_width = 2 * overlap * width
    pooled_pairs = ratio * overlap * width
    store_kernels = 2 if (width, overlap) == (512, 1) else 1

    assert roofline_work(f"{prefix}_projection", dsv4, counts) == work(
        2 * DSV4_ROWS * DSV4_HIDDEN * state_width,
        DSV4_HIDDEN * state_width * FP16_BYTES
        + DSV4_ROWS * (DSV4_HIDDEN * FP16_BYTES + state_width * 4),
        PrecisionType.BF16,
    )
    assert roofline_work(f"{prefix}_save_partial_states", dsv4, counts) == work(
        DSV4_REAL_TOKENS * state_width // 2,
        DSV4_REAL_TOKENS * state_width * (4 + FP16_BYTES)
        + min(DSV4_REAL_TOKENS, ratio) * state_width // 2 * FP16_BYTES,
        PrecisionType.BF16,
    )
    assert roofline_work(f"{prefix}_fused_compress_store", dsv4, counts) == work(
        DSV4_WRITES * (5 * pooled_pairs + (4 + 3) * width + 3 * rotary_width),
        DSV4_WRITES * (2 * pooled_pairs * FP16_BYTES + cache_row),
        PrecisionType.BF16,
        launched_kernels=store_kernels,
    )


def test_dsv4_index_scopes_match_the_tensor_shapes():
    dsv4 = dimensions(DSV4, 8)

    def scope(name):
        return roofline_work(name, dsv4, A_DSV4_PREFILL_AT_RATIO_4)

    assert scope("dsv4_index_weights_projection") == dsv4_linear(
        DSV4_ROWS, DSV4_HIDDEN, DSV4_INDEX_HEADS
    )
    assert scope("dsv4_index_query_projection") == dsv4_linear(DSV4_ROWS, DSV4_RANK, DSV4_INDEX_QUERY)
    # The preparation rotates 64 elements of each of the 64 index heads, quantizes the query
    # and writes each head's weight in FP32 after three multiplies; the scores read that weight.
    assert scope("dsv4_index_fused_query_prepare") == work(
        DSV4_ROWS * (3 * DSV4_INDEX_QUERY + 3 * DSV4_INDEX_HEADS * DSV4_ROPE + 3 * DSV4_INDEX_HEADS),
        DSV4_ROWS * (DSV4_INDEX_QUERY * (FP16_BYTES + 1) + DSV4_INDEX_HEADS * (FP16_BYTES + 4)),
        PrecisionType.BF16,
    )
    assert scope("dsv4_index_scores") == work(
        DSV4_COMPRESSED_PAIRS * DSV4_INDEX_HEADS * (2 * DSV4_INDEX_HEAD + 2),
        DSV4_COMPRESSED_ROWS * DSV4_INDEX_CACHE_ROW
        + DSV4_ROWS * (DSV4_INDEX_QUERY * 1 + DSV4_INDEX_HEADS * 4)
        + DSV4_COMPRESSED_PAIRS * 4,
        PrecisionType.BF16,
    )
    assert scope("dsv4_index_topk") == work(
        DSV4_COMPRESSED_PAIRS,
        DSV4_COMPRESSED_PAIRS * 4 + DSV4_ROWS * DSV4_INDEX_KEPT * 4,
        PrecisionType.BF16,
    )
    assert scope("dsv4_index_short_context_fill") == work(
        DSV4_REAL_TOKENS * DSV4_INDEX_KEPT, DSV4_REAL_TOKENS * DSV4_INDEX_KEPT * 4, PrecisionType.BF16
    )
    assert ROOFLINE_OPERATORS["dsv4_index_short_context_fill"].outside_quantization_settings


def test_a_request_free_dsv4_forward_runs_over_its_padded_rows_and_touches_no_cache():
    dsv4 = dimensions(DSV4, 8)
    dummy = DeepSeekV4AttentionWork(DeepSeekV4BatchFeatures("dummy", {"padded_rows": 8}), 4)

    assert roofline_work("dsv4_fused_qkv_projection", dsv4, dummy) == dsv4_linear(
        8, DSV4_HIDDEN, DSV4_RANK + DSV4_HEAD
    )
    assert roofline_work("dsv4_sparse_attention", dsv4, dummy) == work(
        0, 2 * 8 * DSV4_PADDED_QUERY * FP16_BYTES, PrecisionType.BF16
    )
    assert roofline_work("dsv4_compressor_fused_compress_store", dsv4, dummy) == work(
        0, 0, PrecisionType.BF16
    )
    assert roofline_time_ms(
        roofline_work("dsv4_compressor_fused_compress_store", dsv4, dummy), H200DeviceSKUConfig()
    ) == RooflineSettings().kernel_launch_time_ms


# Four residual streams of 4096 in BF16: 16384 joined elements per row. The projection gives
# (2 + 4) * 4 = 24 mixing weights per row from FP32 weights; the 4 by 4 stream matrix is normalized
# in 20 rounds. The kernels are those of vLLM v0.28.0 model_executor/kernels/mhc/tilelang.py.

DSV4_STREAMS, DSV4_JOINED, DSV4_MIXING_WEIGHTS, DSV4_ROUNDS = 4, 16384, 24, 20
FP32_BYTES = 4


def dsv4_projection_by_hand(rows, input_width, input_read=True):
    """tf32_hc_prenorm_gemm: 24 mixing weights and one sum of squares per row, in FP32."""
    return work(
        2 * rows * input_width * (DSV4_MIXING_WEIGHTS + 1),
        DSV4_MIXING_WEIGHTS * input_width * FP32_BYTES
        + (rows * input_width * FP16_BYTES if input_read else 0)
        + rows * (DSV4_MIXING_WEIGHTS + 1) * FP32_BYTES,
        PrecisionType.FP32,
        launched_kernels=1 if input_read else 0,
    )


def dsv4_sublayer_input_by_hand(rows, from_embedding):
    """mhc_pre_big_fuse_with_norm_tilelang and its broadcast form before the first layer.

    Per row it reads the 25 projection outputs and the streams (before the first layer the
    embedding row, which it writes to the 4 streams) and writes 4 output weights, the 16
    elements of the stream matrix and the layer input. It reads the BF16 norm weight once.
    """
    activations = DSV4_JOINED + DSV4_HIDDEN + (DSV4_HIDDEN if from_embedding else 0)
    return work(
        rows * (4 * DSV4_ROUNDS * DSV4_STREAMS**2 + 2 * DSV4_JOINED + 4 * DSV4_HIDDEN),
        rows * (activations * FP16_BYTES + (25 + 4 + 16) * FP32_BYTES) + DSV4_HIDDEN * FP16_BYTES,
        PrecisionType.FP32,
    )


def dsv4_sublayer_output_by_hand(rows):
    """mhc_post_tilelang: reads the streams, the sublayer output, the stream matrix and the
    output weights, and writes the streams: (2 * 16384 + 4096) * 2 + (16 + 4) * 4 = 73808 bytes per row."""
    return work(2 * (DSV4_STREAMS + 1) * rows * DSV4_JOINED, rows * 73808, PrecisionType.FP32)


def test_dsv4_stream_scopes_match_the_vllm_kernels():
    dsv4 = dimensions(DSV4, 8)
    sublayer_output = dsv4_sublayer_output_by_hand(TOKENS)

    first_pre = roofline_work("dsv4_mhc_first_pre", dsv4, TOKENS)
    assert first_pre == dsv4_projection_by_hand(TOKENS, DSV4_HIDDEN).followed_by(
        dsv4_sublayer_input_by_hand(TOKENS, from_embedding=True)
    )
    assert first_pre.launched_kernels == 2
    for between_sublayers in ("dsv4_mhc_ffn_post_attn_pre", "dsv4_mhc_attn_post_ffn_pre"):
        between = roofline_work(between_sublayers, dsv4, TOKENS)
        assert between == sublayer_output.followed_by(
            dsv4_projection_by_hand(TOKENS, DSV4_JOINED)
        ).followed_by(dsv4_sublayer_input_by_hand(TOKENS, from_embedding=False))
        assert between.launched_kernels == 3
    assert roofline_work("dsv4_mhc_final_post", dsv4, TOKENS) == sublayer_output
    assert roofline_work("dsv4_mhc_head", dsv4, TOKENS) == work(
        2 * TOKENS * DSV4_JOINED * (DSV4_STREAMS + 2),
        DSV4_STREAMS * DSV4_JOINED * FP32_BYTES + TOKENS * (DSV4_JOINED + DSV4_HIDDEN) * FP16_BYTES,
        PrecisionType.FP32,
    )
    assert roofline_work("dsv4_final_norm", dsv4, TOKENS) == work(
        4 * TOKENS * DSV4_HIDDEN, (2 * TOKENS + 1) * DSV4_HIDDEN * FP16_BYTES, PrecisionType.BF16
    )


def test_dsv4_between_sublayers_fuses_the_output_and_the_projection_up_to_16_rows():
    """Up to 16 rows, one kernel writes the new streams and projects them without reading them back."""
    dsv4 = dimensions(DSV4, 8)

    assert roofline_work("dsv4_mhc_ffn_post_attn_pre", dsv4, 16) == dsv4_sublayer_output_by_hand(
        16
    ).followed_by(dsv4_projection_by_hand(16, DSV4_JOINED, input_read=False)).followed_by(
        dsv4_sublayer_input_by_hand(16, from_embedding=False)
    )
    assert roofline_work("dsv4_mhc_ffn_post_attn_pre", dsv4, 16).launched_kernels == 2
    assert roofline_work("dsv4_mhc_ffn_post_attn_pre", dsv4, 17).launched_kernels == 3


def test_dsv4_stream_scopes_count_at_single_precision_and_are_memory_bound_on_h200():
    first_pre = roofline_work("dsv4_mhc_first_pre", dimensions(DSV4, 8), TOKENS)
    arithmetic_seconds = first_pre.arithmetic_operations / H200_FP32_RATE
    memory_seconds = first_pre.bytes_moved / H200_MEMORY_BANDWIDTH

    assert ROOFLINE_OPERATORS["dsv4_mhc_first_pre"].own_arithmetic_precision is PrecisionType.FP32
    assert first_pre.arithmetic_precision is PrecisionType.FP32
    assert arithmetic_seconds < memory_seconds
    assert roofline_time_ms(first_pre, H200DeviceSKUConfig()) == pytest.approx(
        memory_seconds * 1e3 + 2 * RooflineSettings().kernel_launch_time_ms
    )


def test_dsv4_embedding_and_output_head_are_the_generic_ones():
    """The output head holds a rank's share of the 129280 vocabulary rows: 16160 at TP8."""
    dsv4 = dimensions(DSV4, 8)

    assert roofline_work("dsv4_embedding", dsv4, TOKENS) == roofline_work("emb", dsv4, TOKENS)
    assert roofline_work("dsv4_lm_head", dsv4, TOKENS) == dsv4_linear(TOKENS, DSV4_HIDDEN, 16160)


# --- Step5: Step-5-Preview at TP8, hidden 4096, BF16 ------------------------------------------
# A rank holds 8 query heads and 1 key head of 192. Layer 0 attends over a window of 512 tokens.
# Layer 3 scores regions of 8 tokens with 4 index heads of 256 and selects up to 512 regions.

STEP5_HIDDEN, STEP5_QUERY, STEP5_KEY, STEP5_QUERY_HEADS = 4096, 8 * 192, 192, 8
STEP5_WINDOW, STEP5_REGION, STEP5_SELECTED_REGIONS = 512, 8, 512
STEP5_INDEX_HEADS, STEP5_PROXY = 4, 256
# A query of the long prompt can select 512 earlier regions and its own: 513 * 8 tokens.
STEP5_SELECTED_TOKENS = 513 * STEP5_REGION


def step5_packed_projection(rows, out_features):
    return work(
        2 * rows * STEP5_HIDDEN * out_features,
        STEP5_HIDDEN * out_features * FP16_BYTES + rows * (STEP5_HIDDEN + out_features) * FP16_BYTES,
        PrecisionType.BF16,
    )


def test_step5_projection_scope_is_one_product_over_the_packed_weight_of_the_layer():
    """Query, key and value rows are packed; a sparse layer adds its index query, index key, index summary and gate rows."""
    step5 = dimensions(STEP5, 8)
    sliding = STEP5_QUERY + 2 * STEP5_KEY
    sparse = sliding + STEP5_INDEX_HEADS * STEP5_PROXY + 2 * STEP5_PROXY + STEP5_QUERY_HEADS

    def scope(layer_id, name):
        return roofline_work(name, step5, step5_scope(layer_id, A_STEP5_PREFILL_CHUNK, name))

    assert scope(STEP5_SLIDING_LAYER, "step5_qkv_projection") == step5_packed_projection(1024, sliding)
    assert scope(STEP5_SPARSE_LAYER, "step5_qkv_projection") == step5_packed_projection(1024, sparse)
    assert scope(STEP5_SLIDING_LAYER, "step5_gate_projection") == step5_packed_projection(
        1024, STEP5_QUERY_HEADS
    )
    assert scope(STEP5_SPARSE_LAYER, "step5_indexer_weights") == step5_packed_projection(
        1024, STEP5_INDEX_HEADS
    )
    output = scope(STEP5_SLIDING_LAYER, "step5_output_projection")
    assert output == work(
        2 * 1024 * STEP5_QUERY * STEP5_HIDDEN,
        STEP5_QUERY * STEP5_HIDDEN * FP16_BYTES + 1024 * (STEP5_QUERY + STEP5_HIDDEN) * FP16_BYTES,
        PrecisionType.BF16,
    )


def test_step5_preparation_normalizes_and_rotates_all_rows_and_writes_the_real_tokens_to_the_cache():
    step5 = dimensions(STEP5, 8)
    normalized = 1024 * (STEP5_QUERY + STEP5_KEY)
    rotated = 1024 * (STEP5_QUERY_HEADS + 1) * 192
    cached = 1024 * 2 * STEP5_KEY

    assert roofline_work(
        "step5_attention_prepare",
        step5,
        step5_scope(STEP5_SLIDING_LAYER, A_STEP5_PREFILL_CHUNK, "step5_attention_prepare"),
    ) == work(
        4 * normalized + 3 * rotated,
        2 * normalized * FP16_BYTES + 2 * rotated * FP16_BYTES + 2 * cached * FP16_BYTES,
        PrecisionType.BF16,
    )


@pytest.mark.parametrize(
    "query_tokens, sequence_tokens, pairs, key_rows",
    [
        # Every query token is past the window: 512 keys each, read from the last 1024 + 511 tokens.
        (1024, 6144, 1024 * STEP5_WINDOW, 1024 + STEP5_WINDOW - 1),
        # A whole prompt of 600 tokens: the first 512 tokens see 1..512 keys, the other 88 see 512.
        (600, 600, 512 * 513 // 2 + 88 * STEP5_WINDOW, 600),
        # A whole prompt shorter than the window is plain causal attention.
        (100, 100, 5_050, 100),
    ],
)
def test_step5_sliding_window_attention_caps_the_keys_of_a_query_at_the_window(
    query_tokens, sequence_tokens, pairs, key_rows
):
    workload = step5_workload("prefill", (query_tokens,), (sequence_tokens,), query_tokens, 384, "none")

    assert roofline_work(
        "step5_swa_attention",
        dimensions(STEP5, 8),
        step5_scope(STEP5_SLIDING_LAYER, workload, "step5_swa_attention"),
    ) == work(
        4 * pairs * STEP5_QUERY,
        (2 * key_rows * STEP5_KEY + 2 * query_tokens * STEP5_QUERY) * FP16_BYTES,
        PrecisionType.BF16,
    )


def test_step5_sparse_decode_scores_each_request_up_to_its_current_region_and_attends_over_the_selected_ones():
    """The long request's 769 regions fill the 896 of the block table; the short one's 38 fill one tile of 128.

    The long request selects 513 regions; the short one has 38.
    """
    counts = step5_scope(STEP5_SPARSE_LAYER, TWO_STEP5_DECODE_REQUESTS, "step5_sparse_attention")
    scores = 896 + 128
    summary_bytes = scores * STEP5_PROXY
    attended = STEP5_SELECTED_TOKENS + 300
    gates = 2 * STEP5_QUERY_HEADS

    assert counts.steps == (
        "selector_scoring",
        "historical_region_selection",
        "paged_kv_read",
        "sparse_gqa",
        "headwise_sigmoid_gate",
    )
    assert roofline_work("step5_sparse_attention", dimensions(STEP5, 8), counts) == work(
        scores * STEP5_INDEX_HEADS * (2 * STEP5_PROXY + 2)
        + scores
        + 4 * attended * STEP5_QUERY
        + 5 * gates
        + 2 * STEP5_QUERY,
        # Scoring: FP8 summaries and index queries in, single-precision scores out.
        summary_bytes
        + 2 * STEP5_INDEX_HEADS * STEP5_PROXY
        + scores * 4
        # Selection: the scores in, 512 kept indices written and read, 513 64-bit indices per query out.
        + scores * 4
        + 2 * (2 * STEP5_SELECTED_REGIONS * 4 + (STEP5_SELECTED_REGIONS + 1) * 8)
        + (2 * attended * STEP5_KEY + 2 * 2 * STEP5_QUERY) * FP16_BYTES
        + (gates + 2 * 2 * STEP5_QUERY) * FP16_BYTES,
        PrecisionType.BF16,
    )


def test_step5_sparse_prefill_also_updates_region_summaries_and_stages_the_keys_it_reads():
    counts = step5_scope(STEP5_SPARSE_LAYER, A_STEP5_PREFILL_CHUNK, "step5_sparse_attention")
    tokens, regions = 1024, 6144 // STEP5_REGION
    # The chunk starts on a region boundary.
    touched = tokens // STEP5_REGION
    scores = tokens * regions
    summary_bytes = regions * STEP5_PROXY
    key_rows = tokens + STEP5_SELECTED_TOKENS - 1
    gates = tokens * STEP5_QUERY_HEADS

    assert counts.steps == (
        "summary_update",
        "summary_packing",
        "selector_scoring",
        "historical_region_selection",
        "kv_staging_or_gather",
        "sparse_gqa",
        "headwise_sigmoid_gate",
    )
    assert roofline_work("step5_sparse_attention", dimensions(STEP5, 8), counts) == work(
        3 * tokens * STEP5_PROXY
        + touched * (1 + 3) * STEP5_PROXY
        + scores * STEP5_INDEX_HEADS * (2 * STEP5_PROXY + 2)
        + scores
        + 4 * tokens * STEP5_SELECTED_TOKENS * STEP5_QUERY
        + 5 * gates
        + tokens * STEP5_QUERY,
        # Summary update: index keys and ``index_z`` rows in; per touched region, two
        # single-precision sums read and written and one FP8 summary out.
        2 * tokens * STEP5_PROXY * FP16_BYTES
        + 2 * touched * 2 * STEP5_PROXY * 4
        + touched * STEP5_PROXY
        + 2 * summary_bytes
        + summary_bytes
        + tokens * STEP5_INDEX_HEADS * STEP5_PROXY
        + scores * 4
        + scores * 4
        + tokens * (2 * STEP5_SELECTED_REGIONS * 4 + (STEP5_SELECTED_REGIONS + 1) * 8)
        + 2 * (2 * key_rows * STEP5_KEY) * FP16_BYTES
        + (2 * key_rows * STEP5_KEY + 2 * tokens * STEP5_QUERY) * FP16_BYTES
        + (gates + 2 * tokens * STEP5_QUERY) * FP16_BYTES,
        PrecisionType.BF16,
    )


@pytest.mark.parametrize(
    "workload, tokens, touched",
    [
        # Each decode token updates the summary of its own region.
        (TWO_STEP5_DECODE_REQUESTS, 2, 2),
        # Tokens 3 to 12 of a prompt end the first region and open the second.
        (step5_workload("prefill", (10,), (13,), 10, 384, "none"), 10, 2),
    ],
)
def test_step5_summary_update_reads_and_writes_the_sums_of_every_region_its_tokens_fall_into(
    workload, tokens, touched
):
    counts = dataclasses.replace(
        step5_scope(STEP5_SPARSE_LAYER, workload, "step5_sparse_attention"),
        steps=("summary_update",),
    )

    assert roofline_work("step5_sparse_attention", dimensions(STEP5, 8), counts) == work(
        3 * tokens * STEP5_PROXY + touched * (1 + 3) * STEP5_PROXY,
        2 * tokens * STEP5_PROXY * FP16_BYTES
        + 2 * touched * 2 * STEP5_PROXY * 4
        + touched * STEP5_PROXY,
        PrecisionType.BF16,
    )


def test_step5_selection_keeps_every_region_when_the_block_table_holds_no_more_than_the_indexer_keeps():
    """A block table of 64 blocks holds 128 regions, fewer than the 512 the indexer keeps."""
    counts = dataclasses.replace(
        step5_scope(
            STEP5_SPARSE_LAYER,
            step5_workload("decode", (1, 1), (700, 300), 2, 64, "full"),
            "step5_sparse_attention",
        ),
        steps=("historical_region_selection",),
    )

    assert roofline_work("step5_sparse_attention", dimensions(STEP5, 8), counts) == work(
        0, 2 * (128 + 1) * 8, PrecisionType.BF16
    )


def test_a_step5_call_without_requests_writes_a_zero_attention_output():
    counts = dataclasses.replace(
        step5_scope(STEP5_SLIDING_LAYER, TWO_STEP5_DECODE_REQUESTS, "step5_swa_attention"),
        steps=("output_zero_fill",),
    )

    assert roofline_work("step5_swa_attention", dimensions(STEP5, 8), counts) == work(
        0, 2 * STEP5_QUERY * FP16_BYTES, PrecisionType.BF16
    )


def test_step5_scope_is_one_kernel_whatever_its_steps():
    counts = step5_scope(STEP5_SPARSE_LAYER, A_STEP5_PREFILL_CHUNK, "step5_sparse_attention")

    assert len(counts.steps) == 7
    assert roofline_work("step5_sparse_attention", dimensions(STEP5, 8), counts).launched_kernels == 1


def test_step5_residual_stream_is_single_precision_and_layer_outputs_are_in_the_model_precision():
    step5 = dimensions(STEP5, 8)
    elements = TOKENS * STEP5_HIDDEN

    assert roofline_work("input_cast", step5, TOKENS) == work(
        0, elements * (FP16_BYTES + FP32_BYTES), PrecisionType.FP32
    )
    assert roofline_work("final_residual", step5, TOKENS) == work(
        elements, elements * (FP16_BYTES + 2 * FP32_BYTES), PrecisionType.FP32
    )
    assert roofline_work("step5_ffn_merge", step5, TOKENS) == work(
        elements, elements * (2 * FP16_BYTES + FP32_BYTES), PrecisionType.FP32
    )
    for name in ("input_cast", "final_residual", "step5_ffn_merge"):
        assert ROOFLINE_OPERATORS[name].outside_quantization_settings


# --- Every operator of the supported models ---------------------------------------------------

SUPPORTED_MODELS = [
    (LLAMA, 1),
    ("llama2_7b_dense_example", 4),
    ("Llama-3.1-405B-Instruct-FP8", 8),
    ("microsoft/phi-2", 1),
    (QWEN, 2),
    ("Qwen3-235B-A22B", 8),
    (QWEN_GDN, 8),
    (DSV4, 8),
    (STEP5, 8),
    ("step-moe-noquant", 4),
    ("Step2Mini-tiny", 2),
]


@pytest.mark.parametrize("model_name, tensor_parallel_size", SUPPORTED_MODELS)
def test_every_operator_of_a_supported_model_has_roofline_work(model_name, tensor_parallel_size):
    model_dimensions = dimensions(model_name, tensor_parallel_size)
    model = model_dimensions.model
    # A model whose layers differ in their operators has a manifest per layer only.
    manifests = [
        build_operator_manifest(model, global_layer_id=layer_id)
        for layer_id in range(model.num_layers)
    ]
    attention_linear_ops = model.get_model_architecture_profile().attention_linear_ops
    operator_names = {
        operator.profiling_name()
        for manifest in manifests
        for operator in manifest.operators()
        if operator.resource_class in (ResourceClass.COMP, ResourceClass.MEMORY)
    } | {*attention_linear_ops.sharded_ops, *attention_linear_ops.replicated_ops}

    assert not {
        binding.family_id for manifest in manifests for binding in manifest.family_bindings
    } & set(FAMILIES_WITHOUT_ROOFLINE_WORK)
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


def test_local_ffn_width_reuses_resolution_per_dimensions_instance_without_sharing(monkeypatch):
    from frontier.model_architectures import ModelArchitectureProfile

    calls: list[tuple[int, str, int | None]] = []
    original_resolve = ModelArchitectureProfile.resolve_layer_contract

    def tracked_resolve(self, config, *args, **kwargs):
        calls.append((id(config), kwargs.get("operator_name"), kwargs.get("tensor_parallel_size")))
        return original_resolve(self, config, *args, **kwargs)

    monkeypatch.setattr(ModelArchitectureProfile, "resolve_layer_contract", tracked_resolve)

    step5_tp1 = dimensions(STEP5, tensor_parallel_size=1)
    step5_tp1_unprimed = OperatorDimensions(
        step5_tp1.model, step5_tp1.tensor_parallel_size, step5_tp1.precision
    )
    routed_width = step5_tp1.local_ffn_width("moe_grouped_gemm")
    assert step5_tp1.local_ffn_width("moe_grouped_gemm") == routed_width
    assert len(calls) == 1
    assert step5_tp1 == step5_tp1_unprimed
    assert repr(step5_tp1) == repr(step5_tp1_unprimed)

    # Distinct operators on the same dimensions resolve independently.
    dense_width = step5_tp1.local_ffn_width("mlp_up_proj")
    shared_width = step5_tp1.local_ffn_width("share_expert_up_proj")
    assert dense_width != routed_width
    assert step5_tp1.local_ffn_width("mlp_up_proj") == dense_width
    assert step5_tp1.local_ffn_width("share_expert_up_proj") == shared_width
    assert len(calls) == 3

    # dataclasses.replace and distinct TP/models never share cached widths.
    replaced_same = dataclasses.replace(step5_tp1)
    assert replaced_same.local_ffn_width("moe_grouped_gemm") == routed_width
    assert len(calls) == 4

    replaced_tp2 = dataclasses.replace(step5_tp1, tensor_parallel_size=2)
    assert replaced_tp2.local_ffn_width("moe_grouped_gemm") == routed_width // 2
    assert len(calls) == 5

    llama_model = BaseModelConfig.create_from_name(LLAMA)
    replaced_model = dataclasses.replace(step5_tp1, model=llama_model)
    assert replaced_model.local_ffn_width("mlp_up_proj") == LLAMA_FFN
    assert len(calls) == 6
