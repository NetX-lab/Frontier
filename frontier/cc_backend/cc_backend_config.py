"""
Configuration dataclasses for CC Backend module.

This module defines configuration classes for different CC backend types,
following the BasePolyConfig pattern used throughout Frontier.
"""

from dataclasses import dataclass, field
import math
from typing import Dict, Optional, Tuple, TYPE_CHECKING

# Use direct import to avoid circular import through frontier.config.__init__
from frontier.config.base_poly_config import BasePolyConfig
from frontier.config.calibration_presets import collective_scaling_preset
from frontier.config.global_vars import get_vllm_version
from frontier.types import CCBackendType, ClusterType

if TYPE_CHECKING:
    from frontier.config.vllm_versions import VllmSimulatorSpec

# Collective operations a CC backend prices.
COLLECTIVE_OPERATIONS = (
    "allreduce", "allgather", "broadcast", "send_recv", "reduce_scatter", "all_to_all",
)

# Label of each communication domain a caller names, as used in scaling keys.
COLLECTIVE_DOMAIN_LABELS = {
    "TP": "tp", "ATTN_TP": "tp", "MOE_TP": "tp",
    "DP": "dp", "ATTN_DP": "dp",
    "EP": "ep", "MOE_EP": "ep",
    "PP": "pp", "CP": "cp",
}

COLLECTIVE_SCALING_KEYS = frozenset(
    f"{role.name.lower()}_{domain}_{operation}"
    for role in ClusterType
    for domain in set(COLLECTIVE_DOMAIN_LABELS.values())
    for operation in COLLECTIVE_OPERATIONS
)
SINGLE_SERVER_PRICE_SOURCES = ("htsim", "measured")

# The hardware fields of a collective-sim scenario that a named scenario profile governs:
# Frontier field -> (scenario section, key, value without a profile). An unset field
# takes the profile's value. Without a profile every field is sent, an unset one with
# the value listed here, so the scenario of a run without a profile does not change.
COLLECTIVE_SIM_HARDWARE_FIELDS: Dict[str, Tuple[str, str, object]] = {
    "topology_kind": ("topology", "kind", "rail"),
    "topology_spines": ("topology", "spines", 8),
    "topology_servers_per_tor": ("topology", "servers_per_tor", 16),
    "topology_paths": ("topology", "paths", 8),
    "topology_podsize": ("topology", "podsize", 0),
    "topology_tor_down": ("topology", "tor_down", 16),
    "topology_tor_up": ("topology", "tor_up", 0),
    "topology_fattree_oversub": ("topology", "fattree_oversub", 1),
    "topology_latency_ns": ("topology", "latency_ns", 800),
    "topology_switch_latency_ns": ("topology", "switch_latency_ns", 800),
    "network_linkspeed_mbps": ("network", "linkspeed_mbps", 400000),
    "network_mtu": ("network", "mtu", 9216),
    "network_q": ("network", "q", 256),
    "network_cwnd": ("network", "cwnd", 64),
    "intra_server_model": ("intra_server", "model", "legacy_fabric"),
    "nvlink_one_way_bw_GBps": ("intra_server", "nvlink_one_way_bw_GBps", 450.0),
    "nvlink_latency_us": ("intra_server", "nvlink_latency_us", 0.5),
    "nvlink_efficiency": ("intra_server", "nvlink_efficiency", 0.8),
    "nvlink_allreduce_launch_overhead_us": ("intra_server", "nvlink_allreduce_launch_overhead_us", 50.0),
}


def _hardware_field(name: str, help_text: str):
    value = COLLECTIVE_SIM_HARDWARE_FIELDS[name][2]
    return field(
        default=None,
        metadata={
            "help": f"{help_text} Unset: the scenario profile's value, or {value!r} without a profile."
        },
    )


def collective_scaling_key(cluster_type: ClusterType, comm_domain: str, operation: str) -> str:
    """Return the ``<role>_<domain>_<operation>`` key of one collective."""
    normalized = comm_domain.strip().upper() if isinstance(comm_domain, str) else comm_domain
    if normalized not in COLLECTIVE_DOMAIN_LABELS:
        raise ValueError(
            f"Unknown communication domain {comm_domain!r}; "
            f"known: {sorted(COLLECTIVE_DOMAIN_LABELS)}"
        )
    return f"{cluster_type.name.lower()}_{COLLECTIVE_DOMAIN_LABELS[normalized]}_{operation}"


@dataclass
class BaseCCBackendConfig(BasePolyConfig):
    """
    Base configuration for CC backends.

    This class defines common configuration fields shared by all CC backend
    implementations. Specific backends extend this class with their own
    configuration parameters.

    Attributes:
        profiling_data_dir: Directory containing network profiling data
        cache_dir: Directory for caching trained models
        no_cache: Whether to disable model caching
        collective_scaling_factors: Factor applied to a predicted collective
            time, keyed by cluster role, communication domain and operation.
            None selects the table of the simulated vLLM version.
    """

    profiling_data_dir: str = field(
        default="data/profiling/vllm/{VLLM_VERSION}/network",
        metadata={"help": "Directory containing network profiling data."},
    )
    cache_dir: str = field(
        default="cache",
        metadata={"help": "Directory for caching trained models."},
    )
    no_cache: bool = field(
        default=False,
        metadata={"help": "Disable model caching."},
    )
    collective_scaling_factors: Optional[Dict[str, float]] = field(
        default=None,
        metadata={
            "help": "JSON object mapping '<role>_<domain>_<operation>' keys, such "
            "as 'decode_dp_allgather', to the positive factor that multiplies "
            "that collective's predicted time, representing rare long stalls "
            "and queue waits. Unset, the table of the simulated vLLM version "
            "applies; a given table replaces it, and '{}' scales nothing. "
            "Undeclared collectives keep their price.",
            "omit_if_none": True,
        },
    )

    def __post_init__(self) -> None:
        if self.collective_scaling_factors is None:
            return
        unknown = set(self.collective_scaling_factors).difference(COLLECTIVE_SCALING_KEYS)
        if unknown:
            raise ValueError(
                f"collective_scaling_factors has unknown keys {sorted(unknown)}; a key "
                "is '<role>_<domain>_<operation>', such as 'decode_dp_allgather'"
            )
        factors = {key: float(value) for key, value in self.collective_scaling_factors.items()}
        for key, factor in factors.items():
            if not math.isfinite(factor) or factor <= 0:
                raise ValueError(
                    f"collective_scaling_factors[{key!r}] must be finite and "
                    f"positive, got {factor!r}"
                )
        self.collective_scaling_factors = factors

    def collective_scaling_factor(
        self,
        cluster_type: ClusterType,
        comm_domain: Optional[str],
        operation: str,
        *,
        vllm_spec: Optional["VllmSimulatorSpec"] = None,
    ) -> float:
        """Return the declared factor of one collective; a call without a domain is unscaled."""
        if comm_domain is None:
            return 1.0
        factors = self.collective_scaling_factors
        if factors is None:
            spec = vllm_spec if vllm_spec is not None else getattr(self, "_vllm_spec", None)
            if spec is not None and spec.collective_scaling_factors is not None:
                factors = spec.collective_scaling_factors
            elif spec is not None:
                factors = collective_scaling_preset(spec.label)
            else:
                factors = collective_scaling_preset(get_vllm_version())
        return factors.get(collective_scaling_key(cluster_type, comm_domain, operation), 1.0)


@dataclass
class VidurCCBackendConfig(BaseCCBackendConfig):
    """
    Configuration for Vidur ML-based CC backend.

    This backend uses sklearn models trained on profiling data to predict
    collective communication latencies.

    Attributes:
        all_reduce_input_file: Path template to all-reduce profiling data
        send_recv_input_file: Path template to send-recv profiling data
        k_fold_cv_splits: Number of k-fold cross validation splits
        num_training_job_threads: Number of training job threads (-1 for auto)
        network_bandwidth_gbps: Inter-node fallback bandwidth in Gbps
        network_latency_us: Fallback latency in microseconds
        intra_node_bandwidth_gbps: Intra-node fallback bandwidth in Gbps
    """

    all_reduce_input_file: str = field(
        default="{profiling_data_dir}/{NETWORK_DEVICE}/all_reduce.csv",
        metadata={"help": "Path template to all-reduce profiling data."},
    )
    send_recv_input_file: str = field(
        default="{profiling_data_dir}/{NETWORK_DEVICE}/send_recv.csv",
        metadata={"help": "Path template to send-recv profiling data."},
    )
    k_fold_cv_splits: int = field(
        default=10,
        metadata={"help": "Number of k-fold cross validation splits."},
    )
    num_training_job_threads: int = field(
        default=-1,
        metadata={"help": "Number of training job threads (-1 for auto)."},
    )
    network_bandwidth_gbps: float = field(
        default=100.0,
        metadata={"help": "Fallback inter-node bandwidth in Gbps for analytical fallback paths."},
    )
    network_latency_us: float = field(
        default=1.0,
        metadata={"help": "Fallback network latency in microseconds for analytical fallback paths."},
    )
    intra_node_bandwidth_gbps: float = field(
        default=600.0,
        metadata={"help": "Fallback intra-node bandwidth in Gbps for analytical fallback paths."},
    )

    @staticmethod
    def get_type() -> CCBackendType:
        """Return the backend type for this configuration."""
        return CCBackendType.VIDUR

    @staticmethod
    def get_name() -> str:
        """Return the backend name for this configuration."""
        return "vidur"


@dataclass
class AnalyticalCCBackendConfig(BaseCCBackendConfig):
    """
    Configuration for analytical CC backend.

    This backend uses simple bandwidth/latency formulas for prediction:
    time = latency + (data_size / bandwidth)

    Attributes:
        network_bandwidth_gbps: Network bandwidth in Gbps
        network_latency_us: Network latency in microseconds
        intra_node_bandwidth_gbps: Intra-node bandwidth in Gbps (NVLink)
    """

    network_bandwidth_gbps: float = field(
        default=100.0,
        metadata={"help": "Network bandwidth in Gbps."},
    )
    network_latency_us: float = field(
        default=1.0,
        metadata={"help": "Network latency in microseconds."},
    )
    intra_node_bandwidth_gbps: float = field(
        default=600.0,
        metadata={"help": "Intra-node bandwidth in Gbps (NVLink)."},
    )

    @staticmethod
    def get_type() -> CCBackendType:
        """Return the backend type for this configuration."""
        return CCBackendType.ANALYTICAL

    @staticmethod
    def get_name() -> str:
        """Return the backend name for this configuration."""
        return "analytical"


@dataclass
class CollectiveSimCCBackendConfig(BaseCCBackendConfig):
    """
    Configuration for collective-sim CC backend.

    This backend runs topology-aware communication simulation through the
    collective-sim submodule and returns predicted collective latencies.
    """

    scenario_profile: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Named collective-sim hardware profile (e.g., h200_rail). It supplies the "
                "topology, network and intra-server fields that are not set."
            ),
        },
    )

    # Cluster and parallelism dimensions
    cluster_servers: int = field(
        default=1,
        metadata={"help": "Number of servers in the simulated cluster."},
    )
    cluster_gpus_per_server: int = field(
        default=8,
        metadata={"help": "GPUs per server in the simulated cluster."},
    )
    parallel_tp: int = field(
        default=1,
        metadata={"help": "Tensor parallel dimension for collective-sim."},
    )
    parallel_cp: int = field(
        default=1,
        metadata={"help": "Context/pipeline proxy dimension for collective-sim."},
    )
    parallel_dp: int = field(
        default=1,
        metadata={"help": "Data parallel dimension for collective-sim."},
    )
    parallel_ep: int = field(
        default=1,
        metadata={"help": "Expert parallel dimension for collective-sim."},
    )
    runtime_num_replicas: Optional[int] = field(
        default=None,
        metadata={"help": "Materialized Replica-pod count for per-call layout mapping; per-Replica backends use 1."},
    )
    runtime_num_pipeline_stages: Optional[int] = field(
        default=None,
        metadata={"help": "Frontier runtime pipeline stage count for per-call layout mapping."},
    )
    runtime_attn_tensor_parallel_size: Optional[int] = field(
        default=None,
        metadata={"help": "Frontier runtime attention TP size for per-call layout mapping."},
    )
    runtime_attn_dp: Optional[int] = field(
        default=None,
        metadata={"help": "Frontier runtime fixed attention DP domain for per-call layout mapping."},
    )
    runtime_moe_tensor_parallel_size: Optional[int] = field(
        default=None,
        metadata={"help": "Frontier runtime MoE TP size for per-call layout mapping."},
    )
    runtime_moe_expert_parallel_size: Optional[int] = field(
        default=None,
        metadata={"help": "Frontier runtime MoE EP size for per-call layout mapping."},
    )
    placement_order: str = field(
        default="TP,CP,DP,EP",
        metadata={"help": "Placement order passed to collective-sim."},
    )

    # Topology
    topology_kind: Optional[str] = _hardware_field(
        "topology_kind", "Topology kind: rail/rail3/fattree/fattree3."
    )
    topology_spines: Optional[int] = _hardware_field(
        "topology_spines", "Spine count for rail/fattree topology."
    )
    topology_servers_per_tor: Optional[int] = _hardware_field(
        "topology_servers_per_tor", "Servers per ToR switch."
    )
    topology_paths: Optional[int] = _hardware_field(
        "topology_paths", "Equal-cost paths used by the topology model."
    )
    topology_podsize: Optional[int] = _hardware_field(
        "topology_podsize", "Pod size for fattree variants."
    )
    topology_tor_down: Optional[int] = _hardware_field(
        "topology_tor_down", "Downlinks per ToR for fattree variants."
    )
    topology_tor_up: Optional[int] = _hardware_field(
        "topology_tor_up", "Uplinks per ToR for fattree variants."
    )
    topology_fattree_oversub: Optional[int] = _hardware_field(
        "topology_fattree_oversub", "Fat-tree oversubscription ratio."
    )
    topology_latency_ns: Optional[int] = _hardware_field(
        "topology_latency_ns", "Link latency in nanoseconds."
    )
    topology_switch_latency_ns: Optional[int] = _hardware_field(
        "topology_switch_latency_ns", "Switch latency in nanoseconds."
    )

    # Network
    network_linkspeed_mbps: Optional[int] = _hardware_field(
        "network_linkspeed_mbps", "Per-link bandwidth in Mbps."
    )
    network_mtu: Optional[int] = _hardware_field(
        "network_mtu", "MTU in bytes."
    )
    network_q: Optional[int] = _hardware_field(
        "network_q", "Queue depth in packets."
    )
    network_cwnd: Optional[int] = _hardware_field(
        "network_cwnd", "Congestion window in packets."
    )

    # Intra-server model
    intra_server_model: Optional[str] = _hardware_field(
        "intra_server_model", "Intra-server model: legacy_fabric|ignore|nvlink_analytic."
    )
    nvlink_one_way_bw_GBps: Optional[float] = _hardware_field(
        "nvlink_one_way_bw_GBps", "One-way NVLink bandwidth in GB/s."
    )
    nvlink_latency_us: Optional[float] = _hardware_field(
        "nvlink_latency_us", "NVLink latency in microseconds."
    )
    nvlink_efficiency: Optional[float] = _hardware_field(
        "nvlink_efficiency", "NVLink efficiency in (0, 1]."
    )
    nvlink_allreduce_launch_overhead_us: Optional[float] = _hardware_field(
        "nvlink_allreduce_launch_overhead_us",
        "Per-step intra-server launch overhead for allreduce in microseconds. "
        "Used only when intra_server_model=nvlink_analytic.",
    )

    # Collective algorithm knobs
    collective_use_triggers: bool = field(
        default=True,
        metadata={"help": "Whether to use trigger-based sequencing in htsim runner."},
    )
    collective_exclude_intra_server: bool = field(
        default=True,
        metadata={"help": "Whether to exclude intra-server traffic from network model."},
    )
    allreduce_model: str = field(
        default="nccl_ring",
        metadata={"help": "All-reduce model type."},
    )
    allgather_model: str = field(
        default="nccl_ring",
        metadata={"help": "All-gather model type."},
    )
    reducescatter_model: str = field(
        default="nccl_ring",
        metadata={"help": "Reduce-scatter model type."},
    )
    alltoall_model: str = field(
        default="nccl_pairwise",
        metadata={"help": "All-to-all model type."},
    )
    alltoall_channels: int = field(
        default=8,
        metadata={"help": "All-to-all channels."},
    )
    alltoall_chunk_bytes: int = field(
        default=8_000_000,
        metadata={"help": "All-to-all chunk size in bytes."},
    )
    alltoall_chunk_inflight_per_peer: int = field(
        default=2,
        metadata={"help": "Max in-flight all-to-all chunks per peer."},
    )
    nchannels: int = field(
        default=8,
        metadata={"help": "Parallel ring channels for nccl_ring-style collectives."},
    )
    p2p_src_index: int = field(
        default=0,
        metadata={"help": "P2P source index within a domain group."},
    )
    p2p_dst_index: int = field(
        default=1,
        metadata={"help": "P2P destination index within a domain group."},
    )
    p2p_direction: str = field(
        default="0->1",
        metadata={"help": "P2P direction: 0->1|1->0|bidir."},
    )

    # Runner and backend internals
    runner_end_us: int = field(
        default=20_000_000,
        metadata={"help": "Simulation end time in microseconds."},
    )
    runner_build: bool = field(
        default=False,
        metadata={"help": "Whether to trigger htsim build automatically."},
    )
    runner_progress: bool = field(
        default=False,
        metadata={"help": "Enable runner progress output."},
    )
    runner_print_args: bool = field(
        default=False,
        metadata={"help": "Enable runner argument debug output."},
    )
    runner_stop_on_finished: bool = field(
        default=True,
        metadata={"help": "Stop simulation once all flows complete."},
    )
    runner_heartbeat_s: int = field(
        default=5,
        metadata={"help": "Runner heartbeat interval in seconds."},
    )
    runner_out_dir: str = field(
        default="",
        metadata={
            "help": "Runner output directory. Empty means backend-managed path under cache_dir.",
        },
    )
    prediction_cache_size: int = field(
        default=4096,
        metadata={"help": "In-memory LRU cache size for prediction results."},
    )

    # Price source of a collective whose ranks all sit in one server
    single_server_price_source: str = field(
        default="htsim",
        metadata={
            "help": "Who prices a collective whose ranks all sit in one server: htsim, or "
            "measured for the measured collective tables at summary_csv_path.",
        },
    )
    summary_csv_path: str = field(
        default="{profiling_data_dir}/{NETWORK_DEVICE}/summary.csv",
        metadata={"help": "Path template to measured collective summary rows."},
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.single_server_price_source not in SINGLE_SERVER_PRICE_SOURCES:
            raise ValueError(
                f"single_server_price_source must be one of {SINGLE_SERVER_PRICE_SOURCES}, "
                f"got {self.single_server_price_source!r}"
            )

    @staticmethod
    def get_type() -> CCBackendType:
        """Return the backend type for this configuration."""
        return CCBackendType.COLLECTIVE_SIM

    @staticmethod
    def get_name() -> str:
        """Return the backend name for this configuration."""
        return "collective_sim"


@dataclass
class AiconfiguratorCCBackendConfig(BaseCCBackendConfig):
    __include_in_cli__ = False
    """
    Internal-only configuration for the aiconfigurator CC backend.

    This backend queries the local aiconfigurator source-tree perf database
    for communication predictions.
    """

    repo_root: str = field(
        default="sota-infer-engine/aiconfigurator",
        metadata={"help": "Path to the local aiconfigurator repository root."},
    )
    system: str = field(
        default="",
        metadata={
            "help": "Aiconfigurator system name (for example h100_sxm). "
            "Empty means infer from Frontier device type at cluster materialization time."
        },
    )
    source_backend: str = field(
        default="vllm",
        metadata={"help": "Aiconfigurator source backend: vllm|sglang|trtllm."},
    )
    source_version: str = field(
        default="",
        metadata={"help": "Aiconfigurator source backend version."},
    )
    database_mode: str = field(
        default="silicon",
        metadata={"help": "Aiconfigurator database mode: silicon|hybrid|empirical|sol|sol_full."},
    )
    tp_allreduce_impl: str = field(
        default="custom_allreduce",
        metadata={"help": "TP allreduce implementation: custom_allreduce|nccl_all_reduce."},
    )
    custom_allreduce_variant: Optional[str] = field(
        default=None,
        metadata={
            "help": "Optional runtime label for custom allreduce tables when the raw file contains multiple variants.",
        },
    )

    @staticmethod
    def get_type() -> CCBackendType:
        """Return the backend type for this configuration."""
        return CCBackendType.AICONFIGURATOR

    @staticmethod
    def get_name() -> str:
        """Return the backend name for this configuration."""
        return "aiconfigurator"


@dataclass
class AstraSimAnalyticalCCBackendConfig(BaseCCBackendConfig):
    """
    Configuration for the lightweight ASTRA-Sim analytical CC backend.

    This backend implements Frontier-local analytical communication prediction
    using ASTRA-Sim-inspired topology and ring-collective logic.
    """

    prediction_cache_size: int = field(
        default=4096,
        metadata={"help": "Maximum number of cached analytical predictions."},
    )
    placement_order: str = field(
        default="TP,CP,DP,EP",
        metadata={"help": "Rank placement order for runtime domain mapping."},
    )
    cluster_servers: int = field(
        default=1,
        metadata={
            "help": "Number of servers in the materialized cluster topology.",
            "include_in_cli": False,
        },
    )
    cluster_gpus_per_server: int = field(
        default=8,
        metadata={
            "help": "Number of GPUs per server in the materialized cluster topology.",
            "include_in_cli": False,
        },
    )
    runtime_num_replicas: Optional[int] = field(
        default=None,
        metadata={
            "help": "Materialized Replica-pod count for per-call layout mapping; per-Replica backends use 1.",
            "include_in_cli": False,
        },
    )
    runtime_num_pipeline_stages: Optional[int] = field(
        default=None,
        metadata={
            "help": "Frontier runtime pipeline stage count for per-call layout mapping.",
            "include_in_cli": False,
        },
    )
    runtime_attn_tensor_parallel_size: Optional[int] = field(
        default=None,
        metadata={
            "help": "Frontier runtime attention TP size for per-call layout mapping.",
            "include_in_cli": False,
        },
    )
    runtime_attn_dp: Optional[int] = field(
        default=None,
        metadata={
            "help": "Frontier runtime fixed attention DP domain for per-call layout mapping.",
            "include_in_cli": False,
        },
    )
    runtime_moe_tensor_parallel_size: Optional[int] = field(
        default=None,
        metadata={
            "help": "Frontier runtime MoE TP size for per-call layout mapping.",
            "include_in_cli": False,
        },
    )
    runtime_moe_expert_parallel_size: Optional[int] = field(
        default=None,
        metadata={
            "help": "Frontier runtime MoE EP size for per-call layout mapping.",
            "include_in_cli": False,
        },
    )
    intra_server_topology: str = field(
        default="FullyConnected",
        metadata={"help": "Intra-server topology primitive: FullyConnected|Switch|Ring."},
    )
    inter_server_topology: str = field(
        default="FullyConnected",
        metadata={"help": "Inter-server topology primitive: FullyConnected|Switch|Ring."},
    )
    intra_server_bandwidth_gbps: float = field(
        default=600.0,
        metadata={"help": "Intra-server link bandwidth in Gbps."},
    )
    intra_server_latency_us: float = field(
        default=1.0,
        metadata={"help": "Intra-server link latency in microseconds."},
    )
    inter_server_bandwidth_gbps: float = field(
        default=100.0,
        metadata={"help": "Inter-server link bandwidth in Gbps."},
    )
    inter_server_latency_us: float = field(
        default=1.0,
        metadata={"help": "Inter-server link latency in microseconds."},
    )
    ring_bidirectional: bool = field(
        default=True,
        metadata={"help": "Whether ring topologies use the shortest bidirectional path."},
    )
    p2p_src_index: int = field(
        default=0,
        metadata={"help": "Source participant index for point-to-point predictions."},
    )
    p2p_dst_index: int = field(
        default=1,
        metadata={"help": "Destination participant index for point-to-point predictions."},
    )

    @staticmethod
    def get_type() -> CCBackendType:
        """Return the backend type for this configuration."""
        return CCBackendType.ASTRA_SIM_ANALYTICAL

    @staticmethod
    def get_name() -> str:
        """Return the backend name for this configuration."""
        return "astra_sim_analytical"


@dataclass
class MeasuredCCBackendConfig(BaseCCBackendConfig):
    """Device-time collective curves, with no extrapolation or analytical fallback."""

    summary_csv_path: str = field(
        default="{profiling_data_dir}/{NETWORK_DEVICE}/summary.csv",
        metadata={"help": "Path template to measured collective summary rows."},
    )

    @staticmethod
    def get_type() -> CCBackendType:
        return CCBackendType.MEASURED

    @staticmethod
    def get_name() -> str:
        return "measured"


@dataclass
class SimaiCCBackendConfig(BaseCCBackendConfig):
    """Use the optional SimAI ns-3 simulator for tensor parallel collectives."""

    @staticmethod
    def get_type() -> CCBackendType:
        return CCBackendType.SIMAI

    @staticmethod
    def get_name() -> str:
        return "simai"


#: Backwards-compatible alias for Python callers importing the original casing.
SimAICCBackendConfig = SimaiCCBackendConfig
