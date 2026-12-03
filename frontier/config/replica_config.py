"""Per-replica hardware, parallelism and model configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
from frontier.moe_routing_policy import resolve_routing_count_policy

from frontier.config.vllm_versions import ModelRunner
from frontier.config.device_sku_config import BaseDeviceSKUConfig
from frontier.config.model_config import BaseModelConfig
from frontier.config.node_sku_config import BaseNodeSKUConfig
from frontier.config.speculative_decoding_config import (
    SpeculativeDecodingConfig,
)


@dataclass
class ReplicaConfig:
    memory_margin_fraction: float = field(
        default=0.1,
        metadata={"help": "Memory margin fraction."},
    )
    num_pipeline_stages: int = field(
        default=1,
        metadata={"help": "Number of pipeline stages (pp size)."},
    )
    attn_tensor_parallel_size: int = field(
        default=1,
        metadata={"help": "Attention tensor parallel size (attn_tp size)."},
    )
    attn_dp: int = field(
        default=1,
        metadata={
            "help": "Attention data-parallel lanes owned by one Replica.",
        },
    )
    moe_tensor_parallel_size: int = field(
        default=1,
        metadata={"help": "MoE tensor parallel size (moe_tp size)."},
    )
    moe_expert_parallel_size: int = field(
        default=1,
        metadata={"help": "MoE expert parallel size (moe_ep size)."},
    )
    total_expert_num: int = field(
        default=1,
        metadata={"help": "Total expert number."},
    )
    router_load_balancing_type: str = field(
        default="None",
        metadata={"help": "MOE router load balancing type."},
    )
    router_topk: int = field(
        default=0,
        metadata={"help": "Router topk. Set to 0 to inherit from model config."},
    )
    moe_routing_seed: int = field(
        default=42,
        metadata={
            "help": "Random seed for deterministic MoE routing distribution generation. "
            "Must be a non-negative integer."
        },
    )
    moe_routing_trace_path: str = field(
        default="",
        metadata={
            "help": "Deferred StepFun merged trace JSONL for unsupported trace replay. "
            "A non-empty path fails fast at the architecture boundary."
        },
    )
    decode_attn_initial_lane_trace_path: str = field(
        default="",
        metadata={
            "help": "Optional StepFun attention trace JSONL for trace-driven "
            "decode-attn initial lane occupancy and warmup replay."
        },
    )
    decode_attn_steady_state_snapshot_path: str = field(
        default="",
        metadata={
            "help": "Optional StepFun attention trace JSONL for explicit "
            "decode-attn steady-state snapshot hydration."
        },
    )
    decode_attn_steady_state_measurement_report_path: str = field(
        default="",
        metadata={
            "help": "Optional StepFun measurement JSON for post-boundary "
            "decode-attn request arrival replay."
        },
    )
    moe_routing_distribution_type: str = field(
        default="balanced",
        metadata={
            "help": "MoE expert-load distribution for disaggregated routing simulation. "
            "Valid values: 'balanced', 'random', 'skewed', 'zipf', or 'position_cyclic'. This controls "
            "token-to-expert load skew without changing router_topk/model semantics."
        },
    )
    moe_gating_routing_runtime_path: Optional[str] = field(
        default=None,
        metadata={"help": "Explicit MoE routing operation; unset preserves model/distribution selection.",
                  "omit_if_none": True},
    )
    device: str = field(
        default="a100",
        metadata={"help": "Device."},
    )
    attention_backend: Optional[str] = field(
        default=None,
        metadata={
            "help": "Explicit native attention backend for cache layout selection.",
            "omit_if_none": True,
        },
    )
    kv_cache_dtype: Optional[str] = field(
        default=None,
        metadata={
            "help": "Explicit native main KV cache dtype.", "omit_if_none": True,
        },
    )
    indexer_kv_cache_dtype: Optional[str] = field(
        default=None,
        metadata={
            "help": "Explicit native indexer KV cache dtype.", "omit_if_none": True,
        },
    )
    moe_all2all_backend: Optional[str] = field(
        default=None,
        metadata={
            "help": "vLLM all2all_backend of MoE expert parallelism. None prices "
            "Frontier's EP all-to-all. 'allgather_reducescatter' selects vLLM's "
            "sequence-parallel MoE for profiles that replicate the shared expert "
            "at attention TP > 1, attention DP > 1, EP > 1 and one pipeline stage; "
            "otherwise it prices the attention-DP AllGatherV dispatch and "
            "ReduceScatterV combine with the tensor-parallel reductions of the "
            "MoE outputs.",
            "omit_if_none": True,
        },
    )
    moe_skip_padding: bool = field(
        default=False,
        metadata={"omit_if_false": True,
                  "help": "Engine masks all non-request MoE rows, including graph/DP padding. "
                  "Requires exact measured zero-assignment grouped GEMM launch coverage."},
    )
    network_device: str = field(
        default="a100_pairwise_nvlink",
        metadata={"help": "Network device."},
    )
    speculative_decoding_config: SpeculativeDecodingConfig = field(
        default_factory=SpeculativeDecodingConfig,
        metadata={"help": "Speculative decoding simulation configuration."},
    )

    # configs should be set by the user
    cluster_prefix: str = None
    local_expert_num: int = None
    model_name: str = "meta-llama/Llama-2-7b-hf"

    def __post_init__(self):
        if type(self.moe_skip_padding) is not bool:
            raise ValueError("moe_skip_padding must be a bool")
        if type(self.attn_dp) is not int or self.attn_dp <= 0:
            raise ValueError(
                "attn_dp must be a positive integer, "
                f"got {self.attn_dp!r}"
            )
        if self.cluster_prefix == "decode_attn" and self.attn_dp != 1:
            raise ValueError(
                "DECODE_ATTN requires attn_dp=1 because it is the PD-AF attention role"
            )
        if self.moe_all2all_backend not in (None, "allgather_reducescatter"):
            raise ValueError(
                "moe_all2all_backend must be None or 'allgather_reducescatter', "
                f"got {self.moe_all2all_backend!r}"
            )
        if self.moe_all2all_backend is not None and self.cluster_prefix in ("decode_attn", "decode_ffn"):
            raise ValueError(
                "moe_all2all_backend is not modeled for PD-AF roles, which move "
                "activations with M2N transfers"
            )
        # Load model and device configs first (needed for validation)
        self.model_config: BaseModelConfig = BaseModelConfig.create_from_name(
            self.model_name
        )
        self.device_config: BaseDeviceSKUConfig = (
            BaseDeviceSKUConfig.create_from_type_string(self.device)
        )
        self.node_config: BaseNodeSKUConfig = BaseNodeSKUConfig.create_from_type_string(
            self.network_device
        )

        # Auto-set total_expert_num from model config if not explicitly set and model is MoE
        if (
            self.total_expert_num == 1
            and self.model_config.is_moe
            and self.model_config.num_experts > 0
        ):
            self.total_expert_num = self.model_config.num_experts

        # Align router_topk with model config when not explicitly set.
        if self.model_config.is_moe:
            if self.router_topk is None or int(self.router_topk) <= 0:
                if self.model_config.num_experts_per_tok > 0:
                    self.router_topk = int(self.model_config.num_experts_per_tok)
                else:
                    raise ValueError(
                        "router_topk is not set and model_config.num_experts_per_tok is missing"
                    )
        else:
            if self.router_topk is None or int(self.router_topk) <= 0:
                self.router_topk = 1

        self.moe_routing_distribution_type = str(
            self.moe_routing_distribution_type
        ).strip().lower()
        resolve_routing_count_policy(self.moe_routing_distribution_type)
        if self.moe_gating_routing_runtime_path is not None:
            from frontier.moe_routing_runtime import resolve_moe_gating_routing_runtime_path

            self.moe_gating_routing_runtime_path = resolve_moe_gating_routing_runtime_path(
                self.moe_routing_distribution_type,
                requested_runtime_path=self.moe_gating_routing_runtime_path,
            )

        # Validate pipeline parallelism configuration early
        if self.model_config.num_layers % self.num_pipeline_stages != 0:
            raise ValueError(
                f"Pipeline parallelism configuration error: "
                f"num_layers ({self.model_config.num_layers}) must be evenly divisible by "
                f"num_pipeline_stages ({self.num_pipeline_stages}). "
                f"Current configuration would result in uneven layer distribution across pipeline stages. "
                f"Please adjust num_pipeline_stages to be a divisor of {self.model_config.num_layers}."
            )

        # Note: this world_size only limits in replica dimension.
        if self.cluster_prefix == "prefill":
            self.world_size = (
                self.num_pipeline_stages
                * self.attn_tensor_parallel_size
                * self.attn_dp
            )
        elif self.cluster_prefix == "decode_attn":
            self.world_size = (
                self.num_pipeline_stages
                * self.attn_tensor_parallel_size
                * self.attn_dp
            )
        elif self.cluster_prefix == "decode_ffn":
            self.world_size = (
                self.num_pipeline_stages
                * self.moe_tensor_parallel_size
                * self.moe_expert_parallel_size
            )
        elif self.cluster_prefix == "decode":
            # Unified decode cluster (PD-disaggregation): similar to prefill, includes both Attention and FFN
            self.world_size = (
                self.num_pipeline_stages
                * self.attn_tensor_parallel_size
                * self.attn_dp
            )
        else:  # Monolithic
            self.world_size = (
                self.num_pipeline_stages
                * self.attn_tensor_parallel_size
                * self.attn_dp
            )

        # Validate expert parallelism configuration for MoE models
        # Use model_config.is_moe for MoE detection - NOT total_expert_num
        if self.cluster_prefix != "decode_attn" and self.model_config.is_moe:
            if self.total_expert_num > 1:
                assert (
                    self.total_expert_num % self.moe_expert_parallel_size == 0
                ), "total_expert_num must be divisible by moe_expert_parallel_size"
                self.local_expert_num = (
                    self.total_expert_num // self.moe_expert_parallel_size
                )

        if (
            self.speculative_decoding_config.enabled
            and self.cluster_prefix in {"decode_attn", "decode_ffn"}
        ):
            raise ValueError(
                "Speculative decoding Phase 1 supports only co-location and "
                "pd-disaggregation decode path. decode_attn/decode_ffn are not "
                f"supported, cluster_prefix={self.cluster_prefix!r}."
            )

        from frontier.attention.gdn.guards import validate_gdn_runtime_support

        validate_gdn_runtime_support(
            self.model_config,
            speculative_enabled=bool(self.speculative_decoding_config.enabled),
            num_pipeline_stages=self.num_pipeline_stages,
            moe_expert_parallel_size=self.moe_expert_parallel_size,
            attn_dp=self.attn_dp,
            cross_node=(
                int(self.world_size) > int(self.node_config.num_devices_per_node)
            ),
        )

    @property
    def model_runner(self) -> Optional[ModelRunner]:
        return getattr(self, "_model_runner", None)

    @model_runner.setter
    def model_runner(self, value: Optional[ModelRunner]) -> None:
        self._model_runner = value

    @property
    def resolved_decode_cuda_graph_mode(self) -> Optional[str]:
        return getattr(self, "_resolved_decode_cuda_graph_mode", None)

    @resolved_decode_cuda_graph_mode.setter
    def resolved_decode_cuda_graph_mode(self, value: Optional[str]) -> None:
        self._resolved_decode_cuda_graph_mode = value
