from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from frontier.attention.families import (
    DENSE_ATTENTION_FAMILY,
    DSA_ATTENTION_FAMILY,
    GATED_DELTA_NET_ATTENTION_FAMILY,
    get_attention_family,
)
from frontier.attention.memory import (
    AttentionKVCacheSelection,
    get_attention_kv_cache_capacity,
    get_attention_runtime_kv_layout,
)
from frontier.attention.model_binding import bind_attention_family
from frontier.attention.ops import AttentionOperatorRole
from frontier.config import get_quantization_manager
from frontier.config import global_vars
from frontier.config.model_config import BaseModelConfig
from frontier.config.parallel_semantics import (
    resolve_shared_expert_tensor_parallel_size,
)
from frontier.config.precision_type import PrecisionType
from frontier.operators.families import (
    COMM_FAMILY,
    FFN_FAMILY,
    MEMORY_FAMILY,
    MOE_FAMILY,
    SHARE_EXPERT_FAMILY,
)
from frontier.operators.spec import OperatorFamilySpec, OperatorRole, OperatorSpec
from frontier.types import ClusterType


@dataclass(frozen=True)
class OpTraceContext:
    cluster_type: ClusterType
    model_config: BaseModelConfig
    replica_config: Any
    total_tokens: int
    effective_tokens_compute: int
    effective_tokens_transfer: int
    effective_tokens_rounded: int
    tokens_are_post_routing: bool
    selected_logits_rows: int | None = None
    sequence_parallel_token_widths: Any | None = None
    global_layer_id: int | None = None
    attention_operator_names: tuple[str, ...] = ()
    layer_metadata: Any = None
    pre_routing_tokens: int | None = None
    step5_moe_frame: Any = None
    collective_plans: Any = None
    collective_costs: Any = None

    @property
    def hidden_size(self) -> int:
        return self.model_config.embedding_dim

    @property
    def num_q_heads(self) -> int:
        return self.model_config.num_q_heads

    @property
    def num_kv_heads(self) -> int:
        return self.model_config.num_kv_heads

    @property
    def head_dim(self) -> int:
        # Use model_config.get_head_dim() to prioritize explicit head_dim from JSON config
        # This ensures consistency with the profiling module's ModelConfig.get_head_size()
        return self.model_config.get_head_dim()

    @property
    def uses_mla(self) -> bool:
        uses_mla = getattr(self.model_config, "uses_mla", None)
        if callable(uses_mla):
            return bool(uses_mla())
        return bool(getattr(self.model_config, "use_mla", False))

    @property
    def runtime_num_kv_heads(self) -> int:
        if not self.uses_mla:
            return self.num_kv_heads
        getter = getattr(self.model_config, "get_runtime_num_kv_heads", None)
        if not callable(getter):
            raise ValueError(
                "MLA trace metadata requires model_config.get_runtime_num_kv_heads()"
            )
        return int(getter())

    @property
    def runtime_head_size(self) -> int:
        if not self.uses_mla:
            return self.head_dim
        getter = getattr(self.model_config, "get_runtime_head_size", None)
        if not callable(getter):
            raise ValueError(
                "MLA trace metadata requires model_config.get_runtime_head_size()"
            )
        return int(getter())

    def require_mla_dim(self, attr_name: str) -> int:
        value = getattr(self.model_config, attr_name, None)
        if value is None:
            raise ValueError(f"MLA trace metadata requires {attr_name}")
        return int(value)

    @property
    def intermediate_size(self) -> int:
        return self.model_config.mlp_hidden_dim

    @property
    def share_expert_dim(self) -> int:
        if self.model_config.share_expert_dim is None:
            raise ValueError("share_expert_dim must be set for share_expert ops")
        return int(self.model_config.share_expert_dim)

    @property
    def num_experts(self) -> int:
        return self.model_config.num_experts

    @property
    def attn_tp(self) -> int:
        return int(self.replica_config.attn_tensor_parallel_size)

    @property
    def attn_dp(self) -> int:
        return int(self.replica_config.attn_dp)

    @property
    def moe_tp(self) -> int:
        return int(self.replica_config.moe_tensor_parallel_size)

    @property
    def moe_ep(self) -> int:
        return int(self.replica_config.moe_expert_parallel_size)

    @property
    def share_expert_tp(self) -> int:
        """Return the ordinary TP domain used by the shared expert branch."""

        return resolve_shared_expert_tensor_parallel_size(
            cluster_type=self.cluster_type,
            replica_config=self.replica_config,
            model_config=self.model_config,
        )

    @property
    def pp(self) -> int:
        return int(self.replica_config.num_pipeline_stages)

    @property
    def router_topk(self) -> int:
        if not self.model_config.is_moe:
            return 1
        router_topk = int(getattr(self.replica_config, "router_topk", 0) or 0)
        if router_topk > 0:
            return router_topk
        fallback = int(self.model_config.num_experts_per_tok or 0)
        if fallback > 0:
            return fallback
        raise ValueError("router_topk is not set for MoE operations")


def build_parallel_context(ctx: OpTraceContext) -> Dict[str, int]:
    return {
        "PP": ctx.pp,
        "ATTN_TP": ctx.attn_tp,
        "ATTN_DP": ctx.attn_dp,
        "MOE_TP": ctx.moe_tp,
        "MOE_EP": ctx.moe_ep,
        "ROUTER_TOPK": ctx.router_topk if ctx.model_config.is_moe else 1,
    }


def map_trace_op_to_precision_op(op_name: str) -> str:
    for family in (MEMORY_FAMILY, FFN_FAMILY, MOE_FAMILY, SHARE_EXPERT_FAMILY, COMM_FAMILY):
        for operator in family.operators:
            if operator.name == op_name:
                return operator.precision_name()

    mapping = {
        "m2n_transfer_attn_to_ffn": "m2n_transfer",
        "m2n_transfer_ffn_to_attn": "m2n_transfer",
        "m2n_transfer_ffn_to_attn_recv": "m2n_transfer",
    }
    return mapping.get(op_name, op_name)


def _validate_divisible(value: int, divisor: int, label: str) -> None:
    if divisor <= 0:
        raise ValueError(f"{label} divisor must be > 0")
    if value % divisor != 0:
        raise ValueError(f"{label} must be divisible by {divisor}")


def _elements_from_shape(shape: List[int]) -> int:
    if not shape:
        return 0
    result = 1
    for dim in shape:
        if dim < 0:
            raise ValueError("Shape dimensions must be >= 0")
        result *= dim
    return result


def _bytes_for_elements(num_elements: int, dtype_bytes: float) -> int:
    if num_elements <= 0:
        return 0
    return int(math.ceil(num_elements * dtype_bytes))


def _get_dense_attention_op_name_by_role(role: AttentionOperatorRole) -> str:
    matches = tuple(
        operator.name
        for operator in DENSE_ATTENTION_FAMILY.e2e_trace_ops()
        if operator.role is role
    )
    if len(matches) != 1:
        raise ValueError(
            "Expected exactly one E2E trace operator for role "
            f"{role.value!r} in attention family "
            f"{DENSE_ATTENTION_FAMILY.family_id!r}; found {len(matches)}: "
            f"{list(matches)}"
        )
    return matches[0]


def _get_family_operator_by_name(
    family: OperatorFamilySpec,
    op_name: str,
) -> OperatorSpec | None:
    matches = tuple(operator for operator in family.e2e_trace_ops() if operator.name == op_name)
    if len(matches) > 1:
        raise ValueError(
            f"Duplicate trace operator {op_name!r} in family {family.family_id!r}"
        )
    if not matches:
        return None
    return matches[0]


def _get_pre_routing_tokens(tokens: int, ctx: OpTraceContext) -> int:
    if not ctx.model_config.is_moe:
        return tokens
    if ctx.tokens_are_post_routing:
        if tokens % ctx.router_topk != 0:
            # EP sharding can produce imbalanced post-routing tokens that are not divisible by router_topk.
            # Use ceil division to recover a stable pre-routing token estimate for trace metadata.
            return (tokens + ctx.router_topk - 1) // ctx.router_topk
        return tokens // ctx.router_topk
    return tokens


def _get_routed_tokens(tokens: int, ctx: OpTraceContext) -> int:
    if not ctx.model_config.is_moe:
        return tokens
    if ctx.tokens_are_post_routing:
        return tokens
    return tokens * ctx.router_topk


def _precision_for_op(op_name: str, cluster_type: ClusterType) -> PrecisionType:
    quant_manager = get_quantization_manager()
    precision_op = map_trace_op_to_precision_op(op_name)
    return quant_manager.get_precision(precision_op, cluster_type)


def _comm_size_bytes(
    op_name: str,
    element_count: int,
    cluster_type: ClusterType,
) -> Tuple[int, int]:
    quant_manager = get_quantization_manager()
    precision_op = map_trace_op_to_precision_op(op_name)
    base_size_bytes = element_count * 2
    adjusted = quant_manager.adjust_tensor_size(precision_op, base_size_bytes, cluster_type)
    return base_size_bytes, adjusted


def compute_op_trace_meta(
    op_name: str,
    op_type: str,
    ctx: OpTraceContext,
) -> Dict[str, Any]:
    if op_type in ("COMPUTE", "COMM") and getattr(ctx.model_config, "model_type", None) == "step5":
        from frontier.attention.step5 import describe_step5_layer, describe_step5_operator_tensors

        if ctx.global_layer_id is None:
            raise ValueError("Step trace metadata requires the actual global_layer_id")
        metadata = ctx.layer_metadata or describe_step5_layer(
            ctx.model_config, ctx.global_layer_id, attention_tp_size=ctx.attn_tp,
            moe_tp_size=ctx.moe_tp, expert_parallel_size=ctx.moe_ep,
        )
        if metadata.attention_spec.global_layer_id != ctx.global_layer_id:
            raise ValueError("Step trace metadata differs from the actual layer identity")
        if ctx.collective_plans is not None and op_name in ctx.collective_plans:
            from dataclasses import fields
            plan=ctx.collective_plans[op_name];cost=ctx.collective_costs[op_name]
            if cost.plan_key != plan.cache_key():
                raise ValueError("Trace collective plan and cost identities disagree")
            evidence=__import__("json").loads(cost.count_receipt_json)["evidence_kind"]
            return dict(collective_plan=plan.to_dict(),collective_cost={field.name:getattr(cost,field.name) for field in fields(cost)},
                numerical_source="cpu_fixture_composition_not_native" if evidence == "cpu_fixture" else "joint_htsim+measured_local+effective_remainder_no_overlap",
                kernel_count=cost.kernel_counts[ctx.step5_moe_frame["ep_id"]],
                algorithmic_stage_count=len(plan.stages),evidence_kind=evidence)
        if ctx.step5_moe_frame is not None:
            frame=ctx.step5_moe_frame;source=frame["routing_source"]
            lane=source.source_lanes[frame["ep_id"]//ctx.attn_tp]
            native=frame["native_context"]
            tokens=source.gathered_physical_rows if op_name == "moe_grouped_gemm" else lane.physical_rows
            result=describe_step5_operator_tensors(metadata,op_name,tokens=tokens,
                routed_tokens=frame["live_local_assignments"],router_topk=ctx.router_topk)
            result.update(source_physical_rows=lane.physical_rows,gathered_physical_rows=source.gathered_physical_rows,
                live_source_rows=lane.live_rows,live_local_assignments=frame["live_local_assignments"],
                native_context=native,source_lane_id=lane.lane_id)
            if op_name in frame["operator_costs"]:
                result["operator_cost"]=frame["operator_costs"][op_name]
            if op_name == "moe_grouped_gemm":
                result.update(covered_scopes=["native_permutation","gate_up_gemm","activation_intermediate_quantization",
                    "down_gemm","native_unpermute_weight_finalization"],physical_scope="native_experts_inclusive",
                    excluded_scopes=["source_prepare","dp_collectives","tp_reduction"])
                result.pop("internal_tensor_shape",None);result.pop("internal_tensor_dtype",None)
            if op_name in ("moe_grouped_gemm","moe_input_quantize"):
                prefix="source_" if op_name == "moe_input_quantize" else ""
                for name,key in ((("input" if op_name == "moe_grouped_gemm" else "output"),prefix+"activation_layout"),("scale",prefix+"scale_layout")):
                    layout=native[key]
                    if layout is not None:
                        if layout["shape"][0] != tokens:
                            raise ValueError("Native tensor layout differs from its physical operator scope")
                        result["tensor_shape"][name]=layout["shape"]
                        result["tensor_dtype"][name]=layout["dtype"]
                        result["tensor_size_bytes"][name]=math.prod(layout["shape"])*layout["element_size"]
                if op_name == "moe_grouped_gemm":
                    result["tensor_dtype"]["output"] = "bfloat16"
                    result["tensor_size_bytes"]["output"] = tokens * ctx.hidden_size * 2
            return result
        if op_type == "COMM":
            if op_name in ("expert_parallel_alltoall_dispatch", "expert_parallel_alltoall_combine"):
                if metadata.ffn_merge is None:
                    raise ValueError("Step expert-parallel exchange requires a routed MoE layer")
                if type(ctx.pre_routing_tokens) is not int or ctx.pre_routing_tokens <= 0:
                    raise ValueError("Step expert-parallel trace requires explicit pre-routing rows")
                shape = [ctx.pre_routing_tokens, ctx.router_topk, ctx.hidden_size]
                elements = shape[0] * shape[1] * shape[2]
                precision = metadata.model_precision
                return {
                    "precision_op": map_trace_op_to_precision_op(op_name),
                    "dtype": precision.name, "dtype_bytes": precision.bytes_per_element,
                    "tensor_shape": {"data": shape}, "tensor_dtype": {"data": precision.name},
                    "element_count": elements, "base_size_bytes": elements * 2,
                    "data_size_bytes": int(elements * precision.bytes_per_element),
                    "source_geometry": {"global_layer_id": ctx.global_layer_id},
                    # The H800 FusedMoE all-to-all backend and any pre-dispatch
                    # quantization are not qualified; this is the logical
                    # model-precision row exchange.
                    "evidence_kind": "structural_assumption",
                }
            if op_name not in (
                "attn_tensor_parallel_allreduce", "mlp_tensor_parallel_allreduce",
                "moe_tensor_parallel_allreduce",
                "share_expert_tensor_parallel_allreduce",
            ):
                raise NotImplementedError(f"Step initial structural trace has no communication scope {op_name}")
            precision = metadata.model_precision
            if op_name == "moe_tensor_parallel_allreduce":
                if metadata.ffn_merge is None:
                    raise ValueError("Step routed reduction requires the layer's branch merge")
                precision = metadata.ffn_merge.output_precision
            elif op_name == "mlp_tensor_parallel_allreduce" and metadata.ffn_merge is not None:
                raise ValueError("Step dense reduction requires a dense FFN layer")
            elements = ctx.effective_tokens_compute * ctx.hidden_size
            return {
                "precision_op": map_trace_op_to_precision_op(op_name),
                "dtype": precision.name, "dtype_bytes": precision.bytes_per_element,
                "tensor_shape": {"data": [ctx.effective_tokens_compute, ctx.hidden_size]},
                "tensor_dtype": {"data": precision.name}, "element_count": elements,
                "base_size_bytes": elements * 2,
                "data_size_bytes": int(elements * precision.bytes_per_element),
                "source_geometry": {"global_layer_id": ctx.global_layer_id},
                "evidence_kind": "source_structural_metadata",
            }
        tokens = ctx.effective_tokens_compute
        if ctx.tokens_are_post_routing:
            if type(ctx.pre_routing_tokens) is not int or ctx.pre_routing_tokens <= 0:
                raise ValueError("Step routed trace requires explicit pre-routing physical rows")
            tokens = ctx.pre_routing_tokens
        return describe_step5_operator_tensors(
            metadata, op_name, tokens=tokens,
            routed_tokens=_get_routed_tokens(ctx.effective_tokens_compute, ctx),
            router_topk=ctx.router_topk, attention_operator_names=ctx.attention_operator_names,
        )
    if (hasattr(ctx.model_config, "get_model_architecture_profile")
            and ctx.model_config.get_model_architecture_profile().profile_id == "deepseek_v4"):
        from frontier.execution_time_predictor.deepseek_v4 import operator_trace_metadata

        return operator_trace_metadata(op_name, op_type, ctx)
    precision_op = map_trace_op_to_precision_op(op_name)
    if op_name in ("attn_dsa_indexer", "attn_dsa_mla"):
        precision = PrecisionType.from_torch_dtype(ctx.model_config.torch_dtype)
    else:
        precision = _precision_for_op(op_name, ctx.cluster_type)
    dtype_bytes = precision.bytes_per_element

    tokens = ctx.effective_tokens_rounded
    hidden_size = ctx.hidden_size
    intermediate_size = ctx.intermediate_size

    attention_meta: Optional[Tuple[int, int, int, int]] = None
    mla_attention_meta: Optional[
        Tuple[int, int, int, int, int, int, int, int, int]
    ] = None

    def _get_attention_meta() -> Tuple[int, int, int, int]:
        nonlocal attention_meta
        if attention_meta is None:
            _validate_divisible(ctx.num_q_heads, ctx.attn_tp, "num_q_heads")
            _validate_divisible(hidden_size, ctx.attn_tp, "hidden_size")

            # Match vLLM KV-head semantics:
            # - Partition when kv_heads >= tp and divisible.
            # - Replicate when kv_heads < tp and tp % kv_heads == 0.
            if ctx.num_kv_heads >= ctx.attn_tp:
                _validate_divisible(ctx.num_kv_heads, ctx.attn_tp, "num_kv_heads")
                kv_heads_per_tp = ctx.num_kv_heads // ctx.attn_tp
            else:
                if ctx.attn_tp % ctx.num_kv_heads != 0:
                    raise ValueError(
                        "num_kv_heads replication requires attn_tp to be divisible by num_kv_heads"
                    )
                kv_heads_per_tp = 1

            head_dim = ctx.head_dim
            q_heads_per_tp = ctx.num_q_heads // ctx.attn_tp
            hidden_size_per_tp = hidden_size // ctx.attn_tp
            attention_meta = (head_dim, q_heads_per_tp, kv_heads_per_tp, hidden_size_per_tp)
        return attention_meta

    def _get_mla_attention_meta() -> Tuple[int, int, int, int, int, int, int, int, int]:
        nonlocal mla_attention_meta
        if mla_attention_meta is None:
            if not ctx.uses_mla:
                raise ValueError("MLA trace metadata requires use_mla=True")
            _validate_divisible(ctx.num_q_heads, ctx.attn_tp, "num_q_heads")
            _validate_divisible(hidden_size, ctx.attn_tp, "hidden_size")

            runtime_num_kv_heads = ctx.runtime_num_kv_heads
            if runtime_num_kv_heads <= 0:
                raise ValueError(
                    f"runtime_num_kv_heads must be positive: {runtime_num_kv_heads}"
                )
            if runtime_num_kv_heads >= ctx.attn_tp:
                _validate_divisible(
                    runtime_num_kv_heads,
                    ctx.attn_tp,
                    "runtime_num_kv_heads",
                )
                runtime_kv_heads_per_tp = runtime_num_kv_heads // ctx.attn_tp
            else:
                if ctx.attn_tp % runtime_num_kv_heads != 0:
                    raise ValueError(
                        "MLA runtime_num_kv_heads replication requires attn_tp "
                        "to be divisible by runtime_num_kv_heads"
                    )
                runtime_kv_heads_per_tp = 1

            kv_lora_rank = ctx.require_mla_dim("kv_lora_rank")
            qk_nope_head_dim = ctx.require_mla_dim("qk_nope_head_dim")
            qk_rope_head_dim = ctx.require_mla_dim("qk_rope_head_dim")
            qk_head_dim = ctx.require_mla_dim("qk_head_dim")
            v_head_dim = ctx.require_mla_dim("v_head_dim")
            runtime_head_size = ctx.runtime_head_size

            if qk_head_dim != qk_nope_head_dim + qk_rope_head_dim:
                raise ValueError(
                    "MLA qk_head_dim must equal qk_nope_head_dim + "
                    f"qk_rope_head_dim: qk_head_dim={qk_head_dim}, "
                    f"qk_nope_head_dim={qk_nope_head_dim}, "
                    f"qk_rope_head_dim={qk_rope_head_dim}"
                )
            if runtime_head_size != kv_lora_rank + qk_rope_head_dim:
                raise ValueError(
                    "MLA runtime_head_size must equal kv_lora_rank + "
                    f"qk_rope_head_dim: runtime_head_size={runtime_head_size}, "
                    f"kv_lora_rank={kv_lora_rank}, "
                    f"qk_rope_head_dim={qk_rope_head_dim}"
                )

            q_heads_per_tp = ctx.num_q_heads // ctx.attn_tp
            hidden_size_per_tp = hidden_size // ctx.attn_tp
            mla_attention_meta = (
                q_heads_per_tp,
                runtime_kv_heads_per_tp,
                hidden_size_per_tp,
                kv_lora_rank,
                qk_nope_head_dim,
                qk_rope_head_dim,
                qk_head_dim,
                v_head_dim,
                runtime_head_size,
            )
        return mla_attention_meta

    tensor_shape: Dict[str, Any] = {}
    tensor_size_bytes: Dict[str, int] = {}
    tensor_dtype: Dict[str, str] = {}
    tensor_dtype_bytes: Dict[str, float] = {}
    internal_tensor_shape: Dict[str, Any] = {}
    internal_tensor_dtype: Dict[str, str] = {}

    def _is_dsa_attention() -> bool:
        index_topk = getattr(ctx.model_config, "index_topk", None)
        return (
            type(index_topk) is int
            and index_topk > 0
            and bind_attention_family(ctx.model_config).family.family_id
            == DSA_ATTENTION_FAMILY.family_id
        )

    def _dsa_dimension(name: str) -> int:
        value = getattr(ctx.model_config, name, None)
        if type(value) is not int or value <= 0:
            raise ValueError(f"DSA trace metadata requires positive int {name}")
        return value

    def _dsa_attention_dimensions() -> tuple[int, int, int, int, int, int]:
        if not _is_dsa_attention():
            raise ValueError("DSA trace metadata requires an index-attention binding")
        _validate_divisible(ctx.num_q_heads, ctx.attn_tp, "num_q_heads")
        q_lora_rank = _dsa_dimension("q_lora_rank")
        kv_lora_rank = _dsa_dimension("kv_lora_rank")
        rope_dim = _dsa_dimension("qk_rope_head_dim")
        qk_dim = _dsa_dimension("qk_nope_head_dim") + rope_dim
        v_dim = _dsa_dimension("v_head_dim")
        return (
            ctx.num_q_heads // ctx.attn_tp,
            q_lora_rank,
            kv_lora_rank,
            rope_dim,
            qk_dim,
            v_dim,
        )

    def _set_dsa_activation_precision() -> None:
        nonlocal precision, dtype_bytes
        # These inclusive wrapper boundaries carry model activations. Their
        # mixed-precision children are priced inside the measured parent scope.
        precision = PrecisionType.from_torch_dtype(ctx.model_config.torch_dtype)
        dtype_bytes = precision.bytes_per_element

    def _memory_family_tensor_shape(operator: OperatorSpec) -> Dict[str, Any]:
        if operator.role is OperatorRole.NORMALIZATION:
            return {"input": [tokens, hidden_size], "output": [tokens, hidden_size]}
        if operator.role is OperatorRole.RESIDUAL:
            return {
                "input_a": [tokens, hidden_size],
                "input_b": [tokens, hidden_size],
                "output": [tokens, hidden_size],
            }
        raise ValueError(
            f"Unsupported MEMORY trace role for {operator.name}: {operator.role.value}"
        )

    def _ffn_family_tensor_shape(operator: OperatorSpec) -> Dict[str, Any]:
        _validate_divisible(intermediate_size, ctx.attn_tp, "intermediate_size")
        intermediate_size_per_tp = intermediate_size // ctx.attn_tp
        if operator.execution_time_attr == "mlp_layer_up_proj_execution_time":
            return {
                "input": [tokens, hidden_size],
                "output": [tokens, intermediate_size_per_tp],
            }
        if operator.execution_time_attr == "mlp_layer_act_execution_time":
            return {
                "input": [tokens, intermediate_size_per_tp],
                "output": [tokens, intermediate_size_per_tp],
            }
        if operator.execution_time_attr == "mlp_layer_down_proj_execution_time":
            return {
                "input": [tokens, intermediate_size_per_tp],
                "output": [tokens, hidden_size],
            }
        raise ValueError(
            f"Unsupported FFN trace execution_time_attr for {operator.name}: "
            f"{operator.execution_time_attr}"
        )

    if op_type == "COMPUTE":
        memory_operator = _get_family_operator_by_name(MEMORY_FAMILY, op_name)
        ffn_operator = _get_family_operator_by_name(FFN_FAMILY, op_name)
        if memory_operator is not None:
            tensor_shape = _memory_family_tensor_shape(memory_operator)
        elif ffn_operator is not None:
            tensor_shape = _ffn_family_tensor_shape(ffn_operator)
        elif op_name == "attn_dsa_indexer":
            _, q_lora_rank, _, _, _, _ = _dsa_attention_dimensions()
            index_heads = _dsa_dimension("index_n_heads")
            index_dim = _dsa_dimension("index_head_dim")
            tensor_shape = {
                "hidden_states": [tokens, hidden_size],
                "qr": [tokens, q_lora_rank],
                "positions": [tokens],
            }
            tensor_dtype["positions"] = "INT64"
            tensor_dtype_bytes["positions"] = 8
            # Indexer uses replicated projections. These are internal shapes,
            # not additional timed operators or the full shared-buffer extent.
            internal_tensor_shape = {
                "index_q_before_quant": [tokens, index_heads, index_dim],
                "index_k_before_quant": [tokens, index_dim],
                "selected_indices_active": [tokens, _dsa_dimension("index_topk")],
            }
            internal_tensor_dtype = {
                "index_q_before_quant": precision.name,
                "index_k_before_quant": precision.name,
                "selected_indices_active": "INT32",
            }
        elif op_name == "attn_dsa_mla":
            q_heads, _, kv_rank, rope_dim, qk_dim, v_dim = _dsa_attention_dimensions()
            tensor_shape = {
                "q": [tokens, q_heads, qk_dim],
                "kv_c_normed": [tokens, kv_rank],
                "k_pe": [tokens, 1, rope_dim],
                "output": [tokens, q_heads * v_dim],
            }
        elif op_name == "attn_pre_proj" and _is_dsa_attention():
            q_heads, q_rank, kv_rank, rope_dim, qk_dim, _ = _dsa_attention_dimensions()
            _set_dsa_activation_precision()
            tensor_shape = {
                "input": [tokens, hidden_size],
                "q_c": [tokens, q_rank],
                "kv_c_normed": [tokens, kv_rank],
                "q": [tokens, q_heads, qk_dim],
                "k_pe": [tokens, 1, rope_dim],
            }
        elif op_name == "attn_rope" and _is_dsa_attention():
            q_heads, _, _, rope_dim, _, _ = _dsa_attention_dimensions()
            _set_dsa_activation_precision()
            tensor_shape = {
                "q": [tokens, q_heads, rope_dim],
                "k": [tokens, 1, rope_dim],
                "q_out": [tokens, q_heads, rope_dim],
                "k_out": [tokens, 1, rope_dim],
            }
        elif op_name == "attn_post_proj" and _is_dsa_attention():
            q_heads, _, _, _, _, v_dim = _dsa_attention_dimensions()
            _set_dsa_activation_precision()
            tensor_shape = {
                "input": [tokens, q_heads * v_dim],
                "output": [tokens, hidden_size],
            }
        elif op_name == "attn_pre_proj":
            head_dim, q_heads_per_tp, kv_heads_per_tp, _ = _get_attention_meta()
            qkv_out_dim_per_tp = (q_heads_per_tp + 2 * kv_heads_per_tp) * head_dim
            tensor_shape = {
                "input": [tokens, hidden_size],
                "output": [tokens, qkv_out_dim_per_tp],
            }
        elif op_name == "attn_rope":
            head_dim, q_heads_per_tp, kv_heads_per_tp, _ = _get_attention_meta()
            tensor_shape = {
                "q": [tokens, q_heads_per_tp, head_dim],
                "k": [tokens, kv_heads_per_tp, head_dim],
                "q_out": [tokens, q_heads_per_tp, head_dim],
                "k_out": [tokens, kv_heads_per_tp, head_dim],
            }
        elif op_name in (
            _get_dense_attention_op_name_by_role(AttentionOperatorRole.PREFILL_KERNEL),
            _get_dense_attention_op_name_by_role(AttentionOperatorRole.DECODE_KERNEL),
        ):
            head_dim, q_heads_per_tp, kv_heads_per_tp, hidden_size_per_tp = _get_attention_meta()
            tensor_shape = {
                "q": [tokens, q_heads_per_tp, head_dim],
                "k": [tokens, kv_heads_per_tp, head_dim],
                "v": [tokens, kv_heads_per_tp, head_dim],
                "output": [tokens, hidden_size_per_tp],
            }
        elif op_name == _get_dense_attention_op_name_by_role(
            AttentionOperatorRole.CACHE_WRITE
        ):
            head_dim, _, kv_heads_per_tp, _ = _get_attention_meta()
            tensor_shape = {
                "k": [tokens, kv_heads_per_tp, head_dim],
                "v": [tokens, kv_heads_per_tp, head_dim],
            }
        elif op_name == "attn_mla_kv_cache_save":
            (
                _q_heads_per_tp,
                runtime_kv_heads_per_tp,
                _hidden_size_per_tp,
                _kv_lora_rank,
                _qk_nope_head_dim,
                _qk_rope_head_dim,
                _qk_head_dim,
                _v_head_dim,
                runtime_head_size,
            ) = _get_mla_attention_meta()
            tensor_shape = {
                "kv": [tokens, runtime_kv_heads_per_tp, runtime_head_size],
            }
        elif op_name == "attn_mla_prefill_kv_up_proj":
            (
                q_heads_per_tp,
                runtime_kv_heads_per_tp,
                _hidden_size_per_tp,
                kv_lora_rank,
                qk_nope_head_dim,
                _qk_rope_head_dim,
                _qk_head_dim,
                v_head_dim,
                _runtime_head_size,
            ) = _get_mla_attention_meta()
            tensor_shape = {
                "latent_kv": [tokens, runtime_kv_heads_per_tp, kv_lora_rank],
                "k_nope_v": [tokens, q_heads_per_tp, qk_nope_head_dim + v_head_dim],
            }
        elif op_name in ("attn_mla_prefill", "attn_mla_decode"):
            (
                q_heads_per_tp,
                runtime_kv_heads_per_tp,
                hidden_size_per_tp,
                _kv_lora_rank,
                _qk_nope_head_dim,
                _qk_rope_head_dim,
                qk_head_dim,
                _v_head_dim,
                runtime_head_size,
            ) = _get_mla_attention_meta()
            tensor_shape = {
                "q": [tokens, q_heads_per_tp, qk_head_dim],
                "latent_kv": [tokens, runtime_kv_heads_per_tp, runtime_head_size],
                "output": [tokens, hidden_size_per_tp],
            }
        elif op_name == "attn_mla_decode_q_latent_proj":
            (
                q_heads_per_tp,
                _runtime_kv_heads_per_tp,
                _hidden_size_per_tp,
                _kv_lora_rank,
                qk_nope_head_dim,
                _qk_rope_head_dim,
                _qk_head_dim,
                _v_head_dim,
                _runtime_head_size,
            ) = _get_mla_attention_meta()
            tensor_shape = {
                "input": [tokens, hidden_size],
                "q_nope": [tokens, q_heads_per_tp, qk_nope_head_dim],
            }
        elif op_name == "attn_mla_v_up_proj":
            (
                q_heads_per_tp,
                _runtime_kv_heads_per_tp,
                hidden_size_per_tp,
                _kv_lora_rank,
                _qk_nope_head_dim,
                _qk_rope_head_dim,
                _qk_head_dim,
                v_head_dim,
                _runtime_head_size,
            ) = _get_mla_attention_meta()
            tensor_shape = {
                "input": [tokens, q_heads_per_tp, v_head_dim],
                "output": [tokens, hidden_size_per_tp],
            }
        elif _get_family_operator_by_name(
            GATED_DELTA_NET_ATTENTION_FAMILY, op_name
        ) is not None:
            # GDN uses a fixed recurrent state rather than a dense KV cache.
            # The trace contract records the visible token/hidden payload at
            # this seam; detailed recurrent-state shapes belong to the native
            # profiler and are not inferred by the simulator.
            tensor_shape = {
                "input": [tokens, hidden_size],
                "output": [tokens, hidden_size],
            }
        elif op_name == "attn_post_proj":
            _, _, _, hidden_size_per_tp = _get_attention_meta()
            tensor_shape = {
                "input": [tokens, hidden_size_per_tp],
                "output": [tokens, hidden_size],
            }
        elif op_name == "add":
            tensor_shape = {
                "input_a": [tokens, hidden_size],
                "input_b": [tokens, hidden_size],
                "output": [tokens, hidden_size],
            }
        elif op_name == "share_expert_up_proj":
            share_expert_dim = ctx.share_expert_dim
            _validate_divisible(
                share_expert_dim,
                ctx.share_expert_tp,
                "share_expert_dim",
            )
            tensor_shape = {
                "input": [tokens, hidden_size],
                "output": [tokens, share_expert_dim // ctx.share_expert_tp],
            }
        elif op_name == "share_expert_act":
            share_expert_dim = ctx.share_expert_dim
            _validate_divisible(
                share_expert_dim,
                ctx.share_expert_tp,
                "share_expert_dim",
            )
            tensor_shape = {
                "input": [tokens, share_expert_dim // ctx.share_expert_tp],
                "output": [tokens, share_expert_dim // ctx.share_expert_tp],
            }
        elif op_name == "share_expert_down_proj":
            share_expert_dim = ctx.share_expert_dim
            _validate_divisible(
                share_expert_dim,
                ctx.share_expert_tp,
                "share_expert_dim",
            )
            tensor_shape = {
                "input": [tokens, share_expert_dim // ctx.share_expert_tp],
                "output": [tokens, hidden_size],
            }
        elif op_name == "moe_gating_linear":
            if ctx.num_experts <= 0:
                raise ValueError("num_experts must be > 0 for MoE gating")
            tensor_shape = {
                "input": [tokens, hidden_size],
                "output": [tokens, ctx.num_experts],
            }
        elif op_name == "moe_gating_routing_topk":
            if ctx.num_experts <= 0:
                raise ValueError("num_experts must be > 0 for MoE gating")
            tensor_shape = {
                "input": [tokens, ctx.num_experts],
                "output": [tokens, ctx.router_topk],
            }
        elif op_name == "moe_shuffling":
            pre_routing_tokens = _get_pre_routing_tokens(tokens, ctx)
            tensor_shape = {
                "input": [pre_routing_tokens, ctx.router_topk, hidden_size],
                "output": [pre_routing_tokens, ctx.router_topk, hidden_size],
            }
        elif op_name == "moe_grouped_gemm":
            _validate_divisible(intermediate_size, ctx.moe_tp, "moe_intermediate_size")
            routed_tokens = _get_routed_tokens(tokens, ctx)
            tensor_shape = {
                "input": [routed_tokens, hidden_size],
                "output": [routed_tokens, intermediate_size // ctx.moe_tp],
            }
        else:
            raise ValueError(f"Unsupported compute op for tracing: {op_name}")

        for key, shape in tensor_shape.items():
            elements = _elements_from_shape(shape)
            tensor_size_bytes[key] = _bytes_for_elements(
                elements, tensor_dtype_bytes.get(key, dtype_bytes)
            )

        result = {
            "precision_op": precision_op,
            "dtype": precision.name,
            "dtype_bytes": dtype_bytes,
            "tensor_shape": tensor_shape,
            "tensor_size_bytes": tensor_size_bytes,
        }
        if tensor_dtype:
            result["tensor_dtype"] = {
                key: tensor_dtype.get(key, precision.name) for key in tensor_shape
            }
        if internal_tensor_shape:
            result["internal_tensor_shape"] = internal_tensor_shape
            result["internal_tensor_dtype"] = internal_tensor_dtype
        return result

    if op_type == "COMM":
        from frontier.operators.sequence_parallel_moe import (
            EMBEDDING_LOGITS_OPERATORS, SP_TP_OPERATORS, ep_workload,
            tp_workload, uses_sequence_parallel_moe,
        )

        if op_name in (*SP_TP_OPERATORS, *EMBEDDING_LOGITS_OPERATORS):
            return dict(tp_workload(
                op_name, ctx.model_config, ctx.attn_tp,
                ctx.effective_tokens_rounded, ctx.selected_logits_rows,
            ), precision_op=precision_op)
        if (op_name in ("expert_parallel_alltoall_dispatch", "expert_parallel_alltoall_combine")
                and uses_sequence_parallel_moe(ctx.model_config, ctx.replica_config)):
            if ctx.sequence_parallel_token_widths is None:
                raise ValueError("SP EP tracing requires source DP-lane token widths")
            return dict(ep_workload(
                op_name, ctx.model_config, ctx.router_topk,
                ctx.sequence_parallel_token_widths,
            ), precision_op=precision_op)
        if op_name in (
            "attn_tensor_parallel_allreduce",
            "mlp_tensor_parallel_allreduce",
            "moe_tensor_parallel_allreduce",
            "moe_tensor_parallel_allgather",
            "share_expert_tensor_parallel_allreduce",
            "expert_parallel_allreduce",
            "pipeline_parallel_send_recv",
        ):
            tensor_shape = {"data": [tokens, hidden_size]}
            element_count = _elements_from_shape(tensor_shape["data"])
        elif op_name in (
            "expert_parallel_alltoall",
            "expert_parallel_alltoall_dispatch",
            "expert_parallel_alltoall_combine",
        ):
            pre_routing_tokens = _get_pre_routing_tokens(tokens, ctx)
            tensor_shape = {"data": [pre_routing_tokens, ctx.router_topk, hidden_size]}
            element_count = _elements_from_shape(tensor_shape["data"])
        else:
            raise ValueError(f"Unsupported communication op for tracing: {op_name}")

        base_size_bytes, data_size_bytes = _comm_size_bytes(
            op_name, element_count, ctx.cluster_type
        )

        return {
            "precision_op": precision_op,
            "dtype": precision.name,
            "dtype_bytes": dtype_bytes,
            "tensor_shape": tensor_shape,
            "element_count": element_count,
            "base_size_bytes": base_size_bytes,
            "data_size_bytes": data_size_bytes,
        }

    raise ValueError(f"Unsupported op_type for tracing: {op_type}")


def _build_grouped_kv_cache_transfer_meta(
    batch, replica_config, transfer_size_bytes, transfer_info, block_size,
) -> Dict[str, Any]:
    """Describe the reserved component pages, not a scalar attention tensor."""
    from frontier.kv_cache_transfer.analytical_kv_cache_transfer_predictor import (
        get_grouped_nixl_payload, get_grouped_nixl_wire_bytes,
    )

    if transfer_info.kv_connector != "nixl" or len(batch.requests) != 1:
        raise ValueError("Grouped transfer tracing requires one NIXL request")
    model_config = replica_config.model_config
    families = {spec.family_id for spec in model_config.get_layer_attention_specs()}
    if len(families) != 1:
        raise ValueError("Grouped transfer tracing requires a single cache family")
    capacity = get_attention_kv_cache_capacity(
        get_attention_family(next(iter(families))), model_config,
        block_size=block_size,
        selection=AttentionKVCacheSelection.from_replica(replica_config, block_size=block_size),
    )
    request = batch.requests[0]
    transferred, payload_bytes = get_grouped_nixl_payload(
        capacity, request.num_prefill_tokens,
        transfer_info.source_group_block_ids, transfer_info.target_group_block_ids,
    )
    if (
        transferred != transfer_info.transferred_group_block_ids
        or payload_bytes != transfer_size_bytes
        or payload_bytes != transfer_info.kv_cache_size_bytes
    ):
        raise ValueError("Grouped NIXL trace snapshots or bytes do not match the payload")

    component_pages = {component.component_id: 0 for component in capacity.components}
    groups = []
    for group in capacity.groups:
        page_count = len(transferred[group.group_id])
        for component_id, _ in group.component_owners:
            component_pages[component_id] += page_count
        groups.append({
            "group_id": group.group_id,
            "logical_block_size": group.logical_block_size,
            "source_held_pages": sum(block is not None for block in transfer_info.source_group_block_ids[group.group_id]),
            "target_reserved_pages": sum(block is not None for block in transfer_info.target_group_block_ids[group.group_id]),
            "transferred_pages": page_count,
            "page_size_bytes": capacity.get_group_size_bytes(group),
            "payload_bytes": page_count * capacity.get_group_size_bytes(group),
        })
    components = [{
        "component_id": component.component_id,
        "owner_layer_ids": list(component.owner_layer_ids),
        "precision": component.precision,
        "stored_rows": component.stored_rows,
        "compression_ratio": component.compression_ratio,
        "page_size_bytes": component.page_size_bytes,
        "content_size_bytes": component.content_size_bytes,
        "page_count": component_pages[component.component_id],
        "resident_bytes": component_pages[component.component_id] * component.page_size_bytes,
    } for component in capacity.components]
    tensor_size_bytes = {component["component_id"]: component["resident_bytes"] for component in components}
    if sum(tensor_size_bytes.values()) != payload_bytes:
        raise ValueError("Grouped NIXL trace component bytes do not conserve payload")
    return {
        "precision_op": "kv_cache_transfer", "dtype": "MIXED", "dtype_bytes": None,
        # Packed pages include mixed row formats and alignment, not dense tensors.
        "tensor_shape": {}, "tensor_size_bytes": tensor_size_bytes,
        "transfer_size_bytes": payload_bytes, "total_tokens": request.num_prefill_tokens,
        "num_layers": model_config.num_layers, "num_q_heads": model_config.num_q_heads,
        "num_heads": None, "num_kv_heads": None, "head_dim": None,
        "payload_kind": transfer_info.payload_kind,
        "byte_scope": "per_worker_lane_resident_pages", "block_size": capacity.block_size,
        "cache_groups": groups, "cache_components": components,
        "source_group_block_ids": {key: list(value) for key, value in transfer_info.source_group_block_ids.items()},
        "target_group_block_ids": {key: list(value) for key, value in transfer_info.target_group_block_ids.items()},
        "transferred_group_block_ids": {key: list(value) for key, value in transferred.items()},
        "wire_bytes": get_grouped_nixl_wire_bytes(capacity, transferred),
        "native_wire_bytes_known": True,
    }


def build_kv_cache_transfer_meta(
    batch: Any,
    replica_config: Any,
    cluster_type: ClusterType,
    transfer_size_bytes: int,
    *,
    transfer_info: Any = None,
    block_size: int | None = None,
    transfer_payload: Any = None,
) -> Dict[str, Any]:
    if transfer_info is not None and transfer_info.payload_kind == "structural_grouped_prompt_pages_per_worker_lane":
        return _build_grouped_kv_cache_transfer_meta(
            batch, replica_config, transfer_size_bytes, transfer_info, block_size,
        )
    model_config = replica_config.model_config
    num_layers = model_config.num_layers
    num_q_heads = model_config.num_q_heads
    # Family-aware runtime KV layout: dense keeps (num_kv_heads, get_head_dim(), kv_factor=2);
    # latent MLA collapses to (1, kv_lora_rank + qk_rope_head_dim, kv_factor=1). Mirrors the
    # analytical transfer predictor so capacity and transfer agree on the same MLA cache.
    if (
        transfer_payload is not None
        and transfer_payload.family_id != DSA_ATTENTION_FAMILY.family_id
    ):
        return _structural_nixl_payload_meta(
            batch, model_config, transfer_size_bytes, transfer_payload
        )
    family = bind_attention_family(model_config).family
    if global_vars.get_kv_connector() == "nixl" and family is DSA_ATTENTION_FAMILY:
        if block_size is None:
            raise ValueError("DSA structural NIXL tracing requires block_size")
        capacity = get_attention_kv_cache_capacity(
            family,
            model_config,
            block_size=block_size,
        )
        if capacity.is_grouped:
            raise ValueError("DSA structural NIXL tracing requires common cache blocks")
        bytes_per_block = capacity.resident_bytes_per_common_block
        if (
            type(transfer_size_bytes) is not int
            or transfer_size_bytes <= 0
            or transfer_size_bytes % bytes_per_block
        ):
            raise ValueError(
                "DSA structural NIXL transfer bytes must contain complete common blocks"
            )
        source_prompt_common_blocks = transfer_size_bytes // bytes_per_block
        expected_prompt_blocks = sum(
            (request.num_prefill_tokens + block_size - 1) // block_size
            for request in batch.requests
        )
        if source_prompt_common_blocks != expected_prompt_blocks:
            raise ValueError(
                "DSA structural NIXL trace bytes do not match source prompt pages"
            )

        components = {component.component_id: component for component in capacity.components}
        main = components["main_mla"]
        indexer = components["indexer_k_and_scale"]
        main_width = int(model_config.kv_lora_rank) + int(model_config.qk_rope_head_dim)
        index_width = int(model_config.index_head_dim)
        main_precision = PrecisionType.from_torch_dtype(model_config.torch_dtype)
        tensor_shape = {
            "main_mla": [
                source_prompt_common_blocks,
                len(main.owner_layer_ids),
                block_size,
                main_width,
            ],
            "indexer_k": [
                source_prompt_common_blocks,
                len(indexer.owner_layer_ids),
                block_size,
                index_width,
            ],
            "indexer_scale": [
                source_prompt_common_blocks,
                len(indexer.owner_layer_ids),
                block_size,
                index_width // 128,
            ],
        }
        tensor_size_bytes = {
            "main_mla": (
                source_prompt_common_blocks
                * len(main.owner_layer_ids)
                * main.page_size_bytes
            ),
            "indexer_k": _elements_from_shape(tensor_shape["indexer_k"]),
            "indexer_scale": (
                _elements_from_shape(tensor_shape["indexer_scale"])
                * int(PrecisionType.FP32.bytes_per_element)
            ),
        }
        if sum(tensor_size_bytes.values()) != transfer_size_bytes:
            raise ValueError("DSA structural NIXL component bytes do not conserve payload")

        total_tokens = sum(req.num_prefill_tokens for req in batch.requests)
        return {
            "precision_op": "kv_cache_transfer",
            "dtype": "MIXED",
            "dtype_bytes": None,
            "tensor_dtypes": {
                "main_mla": main_precision.name,
                "indexer_k": PrecisionType.FP8.name,
                "indexer_scale": PrecisionType.FP32.name,
            },
            "tensor_shape": tensor_shape,
            "tensor_size_bytes": tensor_size_bytes,
            "transfer_size_bytes": transfer_size_bytes,
            "total_tokens": total_tokens,
            "num_layers": num_layers,
            "num_heads": None,
            "num_q_heads": num_q_heads,
            "num_kv_heads": None,
            "head_dim": None,
            "payload_kind": "structural_whole_prompt_pages_per_worker_lane",
            "byte_scope": "per_worker_lane_resident_pages",
            "block_size": block_size,
            "source_prompt_common_blocks": source_prompt_common_blocks,
            "cache_components": [
                {
                    "component_id": component.component_id,
                    "owner_layer_ids": list(component.owner_layer_ids),
                    "page_size_bytes": component.page_size_bytes,
                    "page_count": (
                        source_prompt_common_blocks * len(component.owner_layer_ids)
                    ),
                    "resident_bytes": (
                        source_prompt_common_blocks
                        * len(component.owner_layer_ids)
                        * component.page_size_bytes
                    ),
                }
                for component in capacity.components
            ],
            "native_wire_bytes_known": False,
        }
    if global_vars.get_kv_connector() == "nixl":
        raise ValueError("Structural NIXL tracing requires the resolved page payload")
    layout = get_attention_runtime_kv_layout(
        family,
        runtime_num_kv_heads_per_worker=model_config.get_runtime_num_kv_heads(),
        runtime_head_size=model_config.get_runtime_head_size(),
    )
    num_kv_heads = layout.runtime_num_kv_heads_per_worker
    head_dim = layout.runtime_head_size

    total_tokens = sum(req.num_prefill_tokens for req in batch.requests)
    precision = _precision_for_op("kv_cache_transfer", cluster_type)
    dtype_bytes = precision.bytes_per_element
    tensor_shape = {
        "kv": [total_tokens, num_layers, num_kv_heads, head_dim, layout.kv_factor],
    }
    element_count = _elements_from_shape(tensor_shape["kv"])
    tensor_size_bytes = {
        "kv": _bytes_for_elements(element_count, dtype_bytes),
    }

    return {
        "precision_op": "kv_cache_transfer",
        "dtype": precision.name,
        "dtype_bytes": dtype_bytes,
        "tensor_shape": tensor_shape,
        "tensor_size_bytes": tensor_size_bytes,
        "transfer_size_bytes": transfer_size_bytes,
        "total_tokens": total_tokens,
        "num_layers": num_layers,
        "num_heads": num_kv_heads,
        "num_q_heads": num_q_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
    }


def _structural_nixl_payload_meta(
    batch: Any, model_config: Any, transfer_size_bytes: int, transfer_payload: Any,
) -> Dict[str, Any]:
    """Describe a family-resolved structural NIXL page payload per TP rank."""
    if transfer_payload.transfer_bytes_per_rank != transfer_size_bytes:
        raise ValueError("Structural NIXL trace bytes do not match the page payload")
    components = transfer_payload.components
    return {
        "precision_op": "kv_cache_transfer",
        "dtype": "MIXED",
        "dtype_bytes": None,
        "tensor_shape": {
            component.component_id: [component.page_count, len(component.owner_layer_ids)]
            for component in components
        },
        "tensor_size_bytes": {
            component.component_id: component.bytes_per_rank for component in components
        },
        "transfer_size_bytes": transfer_size_bytes,
        "total_tokens": sum(request.num_prefill_tokens for request in batch.requests),
        "num_layers": model_config.num_layers,
        "num_heads": None,
        "num_q_heads": model_config.num_q_heads,
        "num_kv_heads": None,
        "head_dim": None,
        "payload_kind": "structural_whole_prompt_pages_per_worker_lane",
        "byte_scope": "per_tp_rank_pages",
        "attention_family": transfer_payload.family_id,
        "tensor_parallel_size": transfer_payload.tensor_parallel_size,
        "transfer_bytes_per_lane": transfer_payload.transfer_bytes_per_lane,
        "logical_unique_bytes": transfer_payload.logical_unique_bytes,
        "target_reserved_blocks": transfer_payload.target_reserved_blocks,
        "target_resident_bytes_per_rank": transfer_payload.target_resident_bytes_per_rank,
        "cache_components": [
            {
                "component_id": component.component_id,
                "owner_layer_ids": list(component.owner_layer_ids),
                "page_size_bytes": component.page_size_bytes,
                "page_count": component.page_count * len(component.owner_layer_ids),
                "rank_replication": component.rank_replication,
                "transfer_bytes_per_rank": component.bytes_per_rank,
            }
            for component in components
        ],
        "native_wire_bytes_known": False,
    }


def build_m2n_transfer_meta(
    batch: Any,
    replica_config: Any,
    cluster_type: ClusterType,
    activation_size_bytes: int,
) -> Dict[str, Any]:
    model_config = replica_config.model_config
    hidden_size = model_config.embedding_dim
    total_tokens = batch.get_effective_total_tokens_for_transfer(cluster_type)
    precision = _precision_for_op("m2n_transfer", cluster_type)
    dtype_bytes = precision.bytes_per_element
    tensor_shape = {"activation": [total_tokens, hidden_size]}
    element_count = _elements_from_shape(tensor_shape["activation"])
    tensor_size_bytes = {
        "activation": _bytes_for_elements(element_count, dtype_bytes),
    }

    return {
        "precision_op": "m2n_transfer",
        "dtype": precision.name,
        "dtype_bytes": dtype_bytes,
        "tensor_shape": tensor_shape,
        "tensor_size_bytes": tensor_size_bytes,
        "activation_size_bytes": activation_size_bytes,
        "total_tokens": total_tokens,
        "hidden_size": hidden_size,
    }
