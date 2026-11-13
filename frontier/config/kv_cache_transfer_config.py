from dataclasses import dataclass, field
import math
from typing import Optional

from frontier.config.base_poly_config import BasePolyConfig
from frontier.types import KVCacheTransferType

# vLLM KV connectors of a PDD prefill instance whose device work Frontier prices.
KV_CONNECTORS = ("none", "p2p_nccl", "nixl")


def _require_positive(value: float | int, field_name: str) -> None:
    if value <= 0:
        raise ValueError(f"{field_name} must be > 0, got {value}")


def _require_non_negative(value: float | int, field_name: str) -> None:
    if value < 0:
        raise ValueError(f"{field_name} must be >= 0, got {value}")


def _require_finite_non_negative(value: float, field_name: str) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite and >= 0, got {value}")
    _require_non_negative(value, field_name)


def _require_optional_positive(value: Optional[int], field_name: str) -> None:
    if value is not None and value <= 0:
        raise ValueError(f"{field_name} must be > 0 when set, got {value}")


@dataclass
class BaseKVCacheTransferConfig(BasePolyConfig):
    """Base configuration for KV Cache transfer predictors."""
    
    # Network configuration
    network_bandwidth_gbps: float = field(
        default=100.0,
        metadata={"help": "Network bandwidth in Gbps for KV cache transfer."},
    )
    network_latency_ms: float = field(
        default=0.1,
        metadata={"help": "Network latency in milliseconds for KV cache transfer."},
    )
    
    request_handoff_delay_ms: float = field(
        default=0.0,
        metadata={
            "help": "Serving path delay in milliseconds from prefill engine output, "
            "through the prefill API server response and proxy, to the decode API "
            "server enqueue for the decode engine."
        },
    )

    # Transfer optimization configuration
    enable_compression: bool = field(
        default=False,
        metadata={"help": "Whether to enable compression for KV cache transfer."},
    )
    compression_ratio: float = field(
        default=1.0,
        metadata={"help": "Compression ratio for KV cache transfer (1.0 = no compression)."},
    )
    
    # Future extension configuration
    enable_latency_hiding: bool = field(
        default=False,
        metadata={"help": "Whether to enable latency hiding with layer-by-layer transfer."},
    )
    enable_request_transfer: bool = field(
        default=False,
        metadata={"help": "Whether to transfer request information along with KV cache."},
    )
    transfer_protocol: str = field(
        default="rdma",
        metadata={"help": "Transfer protocol: rdma, tcp, infiniband."},
    )
    kv_connector: str = field(
        default="none",
        metadata={
            "help": "vLLM KV connector of the PDD prefill instance: none, p2p_nccl "
            "(P2pNcclConnector), or nixl. NIXL is currently admitted only by the "
            "reservation-backed structural payload path of attention families with "
            "a transfer payload (GLM DSA, DeepSeek-V4 and Step)."
        },
    )
    kv_send_slowdown_per_layer_ms: float = field(
        default=0.0,
        metadata={
            "help": "Measured correction, not a model of the send: device time (ms) added to each layer "
            "of a PDD prefill step that completes a prompt, for the slowdown of the layer's later "
            "operators while the kv_connector sends its KV. Requires a kv_connector; 0 disables it."
        },
    )

    def __post_init__(self) -> None:
        _require_finite_non_negative(self.request_handoff_delay_ms, "request_handoff_delay_ms")
        _require_positive(self.network_bandwidth_gbps, "network_bandwidth_gbps")
        _require_non_negative(self.network_latency_ms, "network_latency_ms")
        _require_positive(self.compression_ratio, "compression_ratio")
        _require_non_negative(self.kv_send_slowdown_per_layer_ms, "kv_send_slowdown_per_layer_ms")
        if self.kv_connector not in KV_CONNECTORS:
            raise ValueError(f"kv_connector must be one of {list(KV_CONNECTORS)}, got {self.kv_connector!r}")
        if self.kv_send_slowdown_per_layer_ms > 0 and self.kv_connector == "none":
            raise ValueError("kv_send_slowdown_per_layer_ms corrects the KV send of a kv_connector; kv_connector is 'none'.")
        if self.kv_connector == "nixl" and self.kv_send_slowdown_per_layer_ms > 0:
            raise ValueError(
                "kv_send_slowdown_per_layer_ms is a P2P per-layer correction and "
                "must be zero for the NIXL structural path."
            )
        if self.kv_connector == "nixl" and self.enable_latency_hiding:
            raise ValueError(
                "NIXL structural PD models one whole-request handoff and does not "
                "support latency hiding."
            )


@dataclass
class AnalyticalKVCacheTransferConfig(BaseKVCacheTransferConfig):
    """Configuration for analytical KV cache transfer predictor.

    Deprecation timeline:
        - kv_cache_dtype_size_bytes is deprecated as of 2026-01.
        - Planned removal no earlier than 2026-07-01.
        - Prefer op-quantization config entries for kv_cache_transfer precision.
    """
    
    # Data type configuration for KV cache size calculation
    kv_cache_dtype_size_bytes: int = field(
        default=2,
        metadata={
            "help": "Size of KV cache data type in bytes (e.g., 2 for fp16, 4 for fp32). Deprecated as of 2026-01; planned removal no earlier than 2026-07-01. Use op quantization config."
        },
    )
    
    # Model-specific overrides (optional)
    override_num_layers: Optional[int] = field(
        default=None,
        metadata={"help": "Override number of layers for KV cache size calculation."},
    )
    override_num_heads: Optional[int] = field(
        default=None,
        metadata={"help": "Override number of KV heads (num_kv_heads) for KV cache size calculation. This should be the total number of key-value heads, not query heads."},
    )
    override_head_dim: Optional[int] = field(
        default=None,
        metadata={"help": "Override head dimension for KV cache size calculation."},
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        _require_positive(self.kv_cache_dtype_size_bytes, "kv_cache_dtype_size_bytes")
        _require_optional_positive(self.override_num_layers, "override_num_layers")
        _require_optional_positive(self.override_num_heads, "override_num_heads")
        _require_optional_positive(self.override_head_dim, "override_head_dim")

    @classmethod
    def get_type(cls) -> KVCacheTransferType:
        return KVCacheTransferType.ANALYTICAL
    
    @classmethod
    def get_name(cls) -> str:
        return "analytical"


@dataclass
class MeasuredKVCacheTransferConfig(BaseKVCacheTransferConfig):
    """NIXL READ time looked up in a measured per-prompt-length table.

    The payload comes from the attention family; the table gives the time from
    the READ start to the destination's GPU-ready point for each measured prompt
    length, source and target topology. Missing coverage stops the run.
    """

    kv_connector: str = field(
        default="nixl",
        metadata={"help": "vLLM KV connector of the PDD prefill instance; the measured table describes NIXL READs only."},
    )
    nixl_read_profile: str = field(
        default="./data/profiling/vllm/{VLLM_VERSION}/network/{NETWORK_DEVICE}/{MODEL}/nixl_read_cost.json",
        metadata={
            "help": "Measured NIXL READ table (schema nixl_read_cost.v2). {VLLM_VERSION}, "
            "{NETWORK_DEVICE} and {MODEL} resolve from the PREFILL replica."
        },
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.kv_connector != "nixl":
            raise ValueError(
                f"The measured KV cache transfer reads a NIXL table and requires kv_connector='nixl', got {self.kv_connector!r}"
            )

    @classmethod
    def get_type(cls) -> KVCacheTransferType:
        return KVCacheTransferType.MEASURED

    @classmethod
    def get_name(cls) -> str:
        return "measured"
