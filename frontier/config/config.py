"""Top-level simulation configuration and the cluster topology it owns.

The workload, scheduler, metrics, speculative-decoding, replica and predictor
configuration families live in sibling modules and are re-exported here so that
the historical import surface is unchanged.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import MISSING, dataclass, field, replace
from datetime import datetime
import json
import os
from typing import Any, Callable, List, Optional, Dict, Tuple, TYPE_CHECKING

from frontier.config.base_poly_config import BasePolyConfig
from frontier.config.device_sku_config import BaseDeviceSKUConfig
from frontier.config.flat_dataclass import create_flat_dataclass
from frontier.config.kv_cache_transfer_config import (
    BaseKVCacheTransferConfig,
    AnalyticalKVCacheTransferConfig,
    _require_finite_non_negative,
)
from frontier.config.m2n_transfer_config import (
    BaseM2NTransferConfig,
    AnalyticalM2NTransferConfig,
)

# Use TYPE_CHECKING to avoid circular imports at runtime
# The actual imports are done lazily when needed
if TYPE_CHECKING:
    pass

# NOTE: CC backend configs are imported lazily via _get_cc_backend_configs() to
# avoid a circular import. Do NOT add direct imports here. The lazy import is
# used by the ClusterConfig cc_backend_config default factory and by the
# per-backend creators below.

from frontier.config.model_config import BaseModelConfig
from frontier.config.node_sku_config import BaseNodeSKUConfig
from frontier.config.parallel_semantics import (
    FrontierParallelismMapping,
    resolve_collective_sim_physical_topology,
    validate_frontier_shared_parallel_domains,
)
from frontier.spec_decode.proposer_profile import (
    load_decode_draft_proposer_latency_profile,
)
from frontier.config.utils import dataclass_to_dict
from frontier.provenance.admission import (
    AdmissionPolicy,
    RunAdmissionSnapshot,
    build_run_admission_snapshot,
)
from frontier.provenance.uniformity import (
    RoleBoundInput,
    RoleSkuSpec,
    UniformityReport,
    validate_run_uniformity,
)
from frontier.config.vllm_versions import (
    DEFAULT_VLLM_VERSION,
    UNSET,
    VLLM_VERSIONS,
    VllmSimulatorSpec,
    get_vllm_simulator_spec,
    setting_values,
)
from frontier.types.cluster_type import SYS_ARCH_CHOICES
from frontier.logger import init_logger
from frontier.types import (
    ClusterType,
    ExecutionTimePredictorType,
    ClusterSchedulerType,
    ReplicaSchedulerType,
    RequestGeneratorType,
    RequestIntervalGeneratorType,
    RequestLengthGeneratorType,
    CCBackendType,
    KVCacheTransferType,
    MeasurementType,
)
from frontier.utils.output_paths import (
    build_metrics_run_output_dir,
    validate_output_filename,
    validate_run_id,
)

# The configuration families below were split out of this module.  They are
# imported here both because ClusterConfig and SimulationConfig reference them
# and because `frontier/config/__init__.py` re-exports this module with a star
# import, so every historical `from frontier.config import X` and
# `from frontier.config.config import X` keeps resolving.
from frontier.config.release_guards import (
    AICONFIGURATOR_BACKEND_RELEASE_ERROR,
    DISAGGREGATED_ARCHITECTURE_RELEASE_ERROR,
    DISAGGREGATED_CLUSTER_FIELD_NAMES,
    DISAGGREGATED_CLUSTER_FIELD_PREFIXES,
    PD_AF_DISAGGREGATION_PARALLEL_CLUSTER_RELEASE_ERROR,
    PD_AF_PREFIX_CACHING_RELEASE_ERROR,
    PD_AF_TRACE_REPLAY_DEFERRED_ERROR,
    PD_DISAGGREGATION_PARALLEL_CLUSTER_RELEASE_ERROR,
)
from frontier.config.request_generator_config import (
    BaseRequestGeneratorConfig,
    BaseRequestIntervalGeneratorConfig,
    BaseRequestLengthGeneratorConfig,
    FixedRequestLengthGeneratorConfig,
    GammaRequestIntervalGeneratorConfig,
    PoissonRequestIntervalGeneratorConfig,
    StaticRequestIntervalGeneratorConfig,
    SyntheticRequestGeneratorConfig,
    TraceRequestGeneratorConfig,
    TraceRequestIntervalGeneratorConfig,
    TraceRequestLengthGeneratorConfig,
    UniformRequestLengthGeneratorConfig,
    ZipfRequestLengthGeneratorConfig,
)
from frontier.config.replica_scheduler_config import (
    BaseReplicaSchedulerConfig,
    FasterTransformerSchedulerConfig,
    LightllmSchedulerConfig,
    OrcaSchedulerConfig,
    SarathiSchedulerConfig,
    SglangSchedulerConfig,
    Sj2QBoundedCarryoverSchedulerConfig,
    Sj2QFastServeLiteSchedulerConfig,
    Sj2QPenaltyOnlySchedulerConfig,
    Sj2qBoundedCarryoverSchedulerConfig,
    Sj2qFastserveLiteSchedulerConfig,
    Sj2qPenaltyOnlySchedulerConfig,
    VllmSchedulerConfig,
    VllmV1SchedulerConfig,
    resolve_replica_scheduler_config,
    uses_vllm_v1_engine_scheduler,
)
from frontier.config.metrics_config import MetricsConfig
from frontier.config.speculative_decoding_config import SpeculativeDecodingConfig
from frontier.config.replica_config import ReplicaConfig
from frontier.config.cluster_scheduler_config import (
    BaseClusterSchedulerConfig,
    LORClusterSchedulerConfig,
    RandomClusterSchedulerConfig,
    RoundRobinClusterSchedulerConfig,
    StickyLORClusterSchedulerConfig,
    StickyRoundRobinClusterSchedulerConfig,
    VllmLoadBalancingClusterSchedulerConfig,
)
from frontier.config.execution_time_predictor_config import (
    BaseExecutionTimePredictorConfig,
    LinearRegressionExecutionTimePredictorConfig,
    RandomForrestExecutionTimePredictorConfig,
    RooflineExecutionTimePredictorConfig,
)
from frontier.config.cluster_config import ClusterConfig


logger = init_logger(__name__)


def _attach_vllm_spec_to_cluster_config(
    cluster_config: Any, spec: VllmSimulatorSpec
) -> None:
    """Propagate resolved VllmSimulatorSpec privately onto a cluster and its sub-configs."""
    if cluster_config is None:
        return
    cluster_config._vllm_spec = spec
    replica_attr_names = {
        "replica_config",
        "prefill_replica_config",
        "decode_replica_config",
        "decode_attn_replica_config",
        "decode_ffn_replica_config",
    }
    for attr_name in (
        "cc_backend_config",
        "execution_time_predictor_config",
        "replica_scheduler_config",
        "cluster_scheduler_config",
        "replica_config",
        "prefill_replica_config",
        "decode_replica_config",
        "decode_attn_replica_config",
        "decode_ffn_replica_config",
    ):
        child = getattr(cluster_config, attr_name, None)
        if child is not None:
            if attr_name in replica_attr_names:
                prev_spec = getattr(child, "_vllm_spec", None)
                cached_label = getattr(child, "_model_runner_spec_label", None)
                if (
                    (prev_spec is not None and prev_spec.label != spec.label)
                    or (cached_label is not None and cached_label != spec.label)
                ):
                    child.model_runner = None
                    child.resolved_decode_cuda_graph_mode = None
                    child._model_runner_spec_label = None
            child._vllm_spec = spec


def _attach_admission_to_cluster_config(
    cluster_config: Any,
    policy: Optional[AdmissionPolicy],
    snapshot: Optional[RunAdmissionSnapshot],
    uniformity_report: Optional[UniformityReport] = None,
) -> None:
    """Propagate consumer admission policy, snapshot, and uniformity report privately."""
    if cluster_config is None:
        return
    uniformity_digest = (
        uniformity_report.uniformity_digest if uniformity_report is not None else None
    )
    cluster_config._admission_policy = policy
    cluster_config._admission_snapshot = snapshot
    cluster_config._uniformity_report = uniformity_report
    cluster_config._uniformity_digest = uniformity_digest
    for attr_name in (
        "cc_backend_config",
        "execution_time_predictor_config",
        "replica_scheduler_config",
        "cluster_scheduler_config",
        "replica_config",
        "prefill_replica_config",
        "decode_replica_config",
        "decode_attn_replica_config",
        "decode_ffn_replica_config",
    ):
        child = getattr(cluster_config, attr_name, None)
        if child is not None:
            child._admission_policy = policy
            child._admission_snapshot = snapshot
            child._uniformity_report = uniformity_report
            child._uniformity_digest = uniformity_digest
            spec_cfg = getattr(child, "speculative_decoding_config", None)
            if spec_cfg is not None:
                spec_cfg._admission_policy = policy
                spec_cfg._admission_snapshot = snapshot
                spec_cfg._uniformity_report = uniformity_report
                spec_cfg._uniformity_digest = uniformity_digest


def _role_replica_configs(cluster_config: Any) -> List[Any]:
    """Return the replica configs of the roles an architecture creates."""
    return [
        replica_config
        for replica_config in (
            getattr(cluster_config, "replica_config", None),
            getattr(cluster_config, "prefill_replica_config", None),
            getattr(cluster_config, "decode_replica_config", None),
            getattr(cluster_config, "decode_attn_replica_config", None),
            getattr(cluster_config, "decode_ffn_replica_config", None),
        )
        if replica_config is not None
    ]


@dataclass
class SimulationConfig(ABC):
    simulation_mode: str = field(
        default="offline",
        metadata={
            "help": "Simulation mode, can be 'online' or 'offline'.",
            "choices": ["online", "offline"],
        },
    )
    request_ingress_delay_ms: float = field(
        default=0.0,
        metadata={
            "help": "Serving path delay in milliseconds from client arrival, through "
            "the proxy and first role API server, to the engine waiting queue. "
            "Applies to request arrival events; arrived_at stays the client arrival."
        },
    )
    offline_use_generated_request_arrivals: bool = field(
        default=False,
        metadata={
            "help": (
                "In offline simulations, replay generated request arrival timestamps "
                "instead of forcing every request to arrive at t=0. Default false "
                "preserves legacy offline batch behavior."
            ),
        },
    )
    sys_arch: str = field(
        default="co-location",
        metadata={
            "help": "System architecture type. 'co-location' for baseline, 'pd-disaggregation' for prefill/decode disaggregation, 'pd-af-disaggregation' for prefill/decode/attention-FFN disaggregation.",
            "choices": list(SYS_ARCH_CHOICES),
        },
    )
    vllm_version: str = field(
        default=DEFAULT_VLLM_VERSION,
        metadata={
            "help": "Simulated vLLM version. Profiling inputs are read from "
            "data/profiling/vllm/<version>/.",
            "choices": list(VLLM_VERSIONS),
        },
    )
    use_cuda_graph: bool = field(
        default=False,
        metadata={
            "help": "Enable CUDA Graph simulation for pd-af-disaggregation.",
        },
    )
    decode_cuda_graph_mode: Optional[str] = field(
        default=None,
        metadata={
            "help": "Decode CUDA Graph mode for co-location and pd-disaggregation. "
            "Use full_decode_only to pad pure decode batches only, piecewise "
            "to model segmented CUDA graphs with eager attention, and "
            "full_and_piecewise to select FULL for uniform decode and PIECEWISE "
            "for other captured batches. Models using the V2 runner dispatch "
            "through its graph manager, "
            "synchronized across DP lanes. If not set, the mode is the selected "
            "vllm_version's default where it is active, and none elsewhere.",
            "choices": list(setting_values("decode_cuda_graph_mode")),
        },
    )
    allow_spec_decode_cuda_graph_diagnostic: bool = field(
        default=False,
        metadata={
            "help": "Comparison-only opt-in for speculative decode CUDA graph "
            "diagnostics. Keeps the default speculative baseline eager-only.",
        },
    )
    cudagraph_capture_sizes: Optional[List[int]] = field(
        default=None,
        metadata={
            "help": "CUDA Graph capture sizes, shared by decode-attn and decode-ffn "
            "in PD-AF. If not set, co-location and PDD replicas build them with the "
            "rule of the selected --vllm_version (frontier/config/graph_policy.py), "
            "and PD-AF uses 1, 2, 4 and the multiples of 8 up to its micro-batch size.",
        },
    )
    seed: int = field(
        default=42,
        metadata={"help": "Seed for the random number generator."},
    )
    log_level: str = field(
        default="info",
        metadata={"help": "Logging level."},
    )
    time_limit: int = field(
        default=0,  # in seconds, 0 is no limit
        metadata={"help": "Time limit for simulation in seconds. 0 means no limit."},
    )
    enable_thinking_mode: bool = field(
        default=False,
        metadata={"help": "Enable multi-round Thinking Mode request execution."},
    )
    thinking_depth: int = field(
        default=1,
        metadata={
            "help": "Number of request rounds when Thinking Mode is enabled. "
            "Depth 1 preserves the original single-round workflow."
        },
    )
    tool_call_latency: float = field(
        default=0.001,
        metadata={
            "help": "Tool call latency in seconds inserted between non-final Thinking "
            "Mode rounds. Default is 1ms."
        },
    )
    thinking_round_prefill_tokens: Optional[List[int]] = field(
        default=None,
        metadata={
            "help": "Optional explicit hidden-round prefill-token plan. Length must "
            "equal thinking_depth - 1 when provided."
        },
    )
    thinking_round_decode_tokens: Optional[List[int]] = field(
        default=None,
        metadata={
            "help": "Optional explicit hidden-round decode-token plan. Length must "
            "equal thinking_depth - 1 when provided."
        },
    )
    cluster_config: ClusterConfig = field(
        default_factory=ClusterConfig,
        metadata={"help": "Cluster config."},
    )
    request_generator_config: BaseRequestGeneratorConfig = field(
        default_factory=SyntheticRequestGeneratorConfig,
        metadata={"help": "Request generator config."},
    )
    metrics_config: MetricsConfig = field(
        default_factory=MetricsConfig,
        metadata={"help": "Metrics config."},
    )
    kv_cache_transfer_config: BaseKVCacheTransferConfig = field(
        default_factory=AnalyticalKVCacheTransferConfig,
        metadata={"help": "KV cache transfer predictor config."},
    )
    m2n_transfer_config: BaseM2NTransferConfig = field(
        default_factory=AnalyticalM2NTransferConfig,
        metadata={
            "help": "M2N transfer predictor config for decode cluster communication."
        },
    )
    op_quantization_config_file: Optional[str] = field(
        default=None,
        metadata={
            "help": "Deprecated. Operation-level quantization config is no longer supported; use model config only.",
        },
    )

    # Parallel cluster processing configuration
    enable_parallel_clusters: bool = field(
        default=True,
        metadata={
            "help": (
                "Enable parallel cluster processing for internal correctness tests. "
                "pre-release-v0.4 public pd-disaggregation and "
                "pd-af-disaggregation runs require "
                "--no-enable_parallel_clusters."
            )
        },
    )
    cluster_sync_interval_ms: float = field(
        default=1.0,
        metadata={"help": "Synchronization interval between clusters in milliseconds."},
    )
    max_inter_cluster_queue_size: int = field(
        default=1000,
        metadata={"help": "Maximum size of inter-cluster communication queue."},
    )

    # Cluster event logging configuration
    enable_cluster_event_logging: bool = field(
        default=False,
        metadata={
            "help": "Enable detailed event logging for each cluster. Default: False."
        },
    )
    cluster_event_log_dir: str = field(
        default="logs/cluster_events",
        metadata={
            "help": "Directory path for cluster event log files. Default: logs/cluster_events."
        },
    )
    cluster_event_log_level: str = field(
        default="INFO",
        metadata={
            "help": "Log level for cluster event logging. Options: DEBUG, INFO, WARNING, ERROR. Default: INFO.",
            "choices": ["DEBUG", "INFO", "WARNING", "ERROR"],
        },
    )

    # Performance profiling configuration
    enable_performance_profiling: bool = field(
        default=False,
        metadata={
            "help": "Enable performance profiling to identify bottlenecks. Default: False."
        },
    )
    performance_profiling_output_file: str = field(
        default="performance_profile.json",
        metadata={
            "help": "Output file for performance profiling results. Default: performance_profile.json."
        },
    )

    # Cluster log filtering configuration
    cluster_log_filter: Optional[str] = field(
        default=None,
        metadata={
            "help": "Filter logs by cluster type(s). Options: 'PREFILL', 'DECODE', 'DECODE_ATTN', 'DECODE_FFN', "
            "'PREFILL,DECODE', 'PREFILL,DECODE_ATTN,DECODE_FFN', etc. If not specified, suppresses all cluster-level logs. Default: None (suppress).",
        },
    )
    enable_cluster_log_prefix: bool = field(
        default=True,
        metadata={
            "help": "Add cluster type prefix to log entries (e.g., '[PREFILL] INFO 19:11:39'). Default: True.",
        },
    )
    use_short_timestamp: bool = field(
        default=True,
        metadata={
            "help": "Use short timestamp format (HH:MM:SS) instead of full date format. Default: True.",
        },
    )
    enable_sequential_checkpoint_observer: bool = field(
        default=False,
        metadata={
            "help": "Enable a sequential-mode checkpoint observer that exports a raw "
            "snapshot and terminates once the expected survivor set is reached.",
        },
    )
    sequential_checkpoint_expected_survivor_count: int = field(
        default=0,
        metadata={
            "help": "Expected number of unfinished requests required before the "
            "sequential checkpoint observer exports a snapshot.",
        },
    )
    sequential_checkpoint_expected_session_ids_file: Optional[str] = field(
        default=None,
        metadata={
            "help": "Path to a JSON or text file containing the exact survivor "
            "session_id set expected by the sequential checkpoint observer.",
        },
    )
    sequential_checkpoint_raw_snapshot_path: Optional[str] = field(
        default=None,
        metadata={
            "help": "Path where the sequential checkpoint observer writes the raw "
            "JSONL request snapshot.",
        },
    )
    _vllm_spec: Optional[VllmSimulatorSpec] = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
        metadata={"include_in_cli": False},
    )
    _admission_policy: Optional[AdmissionPolicy] = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
        metadata={"include_in_cli": False},
    )
    _admission_snapshot: Optional[RunAdmissionSnapshot] = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
        metadata={"include_in_cli": False},
    )

    def __post_init__(self):
        self._resolve_vllm_version()
        _require_finite_non_negative(self.request_ingress_delay_ms, "request_ingress_delay_ms")
        if (self.request_ingress_delay_ms > 0 and self.simulation_mode == "offline"
                and not self.offline_use_generated_request_arrivals):
            raise ValueError(
                "request_ingress_delay_ms applies to request arrival events; "
                "offline batch mode does not create them. Enable "
                "offline_use_generated_request_arrivals or use online mode."
            )
        self._validate_open_source_release_architecture_guard()
        self._validate_pdaf_trace_replay_contract()
        self.performance_profiling_output_file = validate_output_filename(
            self.performance_profiling_output_file,
            "performance_profiling_output_file",
        )

        # Set global variables from configuration
        from frontier.config import global_vars

        if self.op_quantization_config_file is not None:
            raise NotImplementedError(
                "Operation-level quantization config is deprecated. "
                "Use model config (torch_dtype + quantization_config) only."
            )

        self._validate_simulation_mode_arch_compatibility()
        self._validate_thinking_mode_config()
        self._validate_sequential_checkpoint_observer_config()
        global_vars.set_global_vars(self.simulation_mode, self.sys_arch)
        self._validate_version_settings()
        self._validate_kv_connector()
        global_vars.set_kv_connector(self.kv_cache_transfer_config.kv_connector)
        global_vars.set_kv_send_slowdown_per_layer_ms(
            self.kv_cache_transfer_config.kv_send_slowdown_per_layer_ms
        )
        self._validate_cuda_graph_config()
        self._validate_gdn_runtime_guards()
        global_vars.set_cuda_graph_config(
            self.use_cuda_graph,
            self.cudagraph_capture_sizes,
            self.decode_cuda_graph_mode,
            self.allow_spec_decode_cuda_graph_diagnostic,
        )

        self._resolve_replica_graph_modes()

        # Initialize global IS_MOE flag from model configuration
        # This must be done early, before any code checks is_moe
        # The IS_MOE flag is determined SOLELY by model architecture (model_config.is_moe),
        # NOT by parallelism settings like moe_expert_parallel_size
        model_config_for_is_moe = self._get_model_config_for_is_moe()
        if model_config_for_is_moe is not None:
            global_vars.set_is_moe(model_config_for_is_moe.is_moe)

        # PD+AF disaggregation: dense models are allowed (via DenseFFNBatchGroup).
        # No MoE requirement enforced.

        self._maybe_set_default_decode_attn_request_allocation_threshold()

        # Configure logging level and cluster-aware logging
        from frontier.logger import set_log_level, configure_cluster_logging

        set_log_level(self.log_level)
        configure_cluster_logging(
            cluster_filter=self.cluster_log_filter,
            enable_cluster_prefix=self.enable_cluster_log_prefix,
            use_short_timestamp=self.use_short_timestamp,
            cluster_event_log_level=self.cluster_event_log_level,
        )

        # Print cluster statistics after configuration is complete
        self.cluster_config.print_cluster_statistics(
            self.simulation_mode, self.sys_arch
        )
        self._normalize_metrics_output_dir()
        self.write_config_to_file()

    def _validate_gdn_runtime_guards(self) -> None:
        """Reject unsupported GDN features after all cluster replicas exist."""

        from frontier.attention.gdn.guards import validate_gdn_runtime_support

        prefix_cache_enabled = bool(
            getattr(
                self.cluster_config.replica_scheduler_config,
                "enable_prefix_caching",
                False,
            )
        )
        pd_enabled = self.sys_arch in {"pd-disaggregation", "pd-af-disaggregation"}
        replica_configs = []
        for attr_name in (
            "replica_config",
            "prefill_replica_config",
            "decode_replica_config",
            "decode_attn_replica_config",
            "decode_ffn_replica_config",
        ):
            replica_config = getattr(self.cluster_config, attr_name, None)
            if replica_config is not None and all(
                replica_config is not existing for existing in replica_configs
            ):
                replica_configs.append(replica_config)
        for replica_config in replica_configs:
            validate_gdn_runtime_support(
                replica_config.model_config,
                prefix_cache_enabled=prefix_cache_enabled,
                pd_enabled=pd_enabled,
                speculative_enabled=bool(
                    replica_config.speculative_decoding_config.enabled
                ),
                num_pipeline_stages=replica_config.num_pipeline_stages,
                moe_expert_parallel_size=replica_config.moe_expert_parallel_size,
                attn_dp=replica_config.attn_dp,
            )

    def _validate_pdaf_trace_replay_contract(self) -> None:
        """Reject deferred StepFun trace replay inputs at the PD-AF boundary."""
        if self.sys_arch != "pd-af-disaggregation":
            return

        replica_configs = []
        for attr_name in (
            "replica_config",
            "prefill_replica_config",
            "decode_replica_config",
            "decode_attn_replica_config",
            "decode_ffn_replica_config",
        ):
            replica_config = getattr(self.cluster_config, attr_name, None)
            if replica_config is not None and all(
                replica_config is not existing for existing in replica_configs
            ):
                replica_configs.append(replica_config)

        configured_fields = set()
        trace_driven = False
        deferred_trace_fields = (
            "moe_routing_trace_path",
            "decode_attn_initial_lane_trace_path",
            "decode_attn_steady_state_snapshot_path",
            "decode_attn_steady_state_measurement_report_path",
        )
        for replica_config in replica_configs:
            for field_name in deferred_trace_fields:
                value = getattr(replica_config, field_name, "")
                if value is not None and str(value).strip():
                    configured_fields.add(field_name)
            if str(getattr(replica_config, "moe_routing_trace_path", "")).strip():
                trace_driven = True

        if trace_driven:
            configured_fields.add("moe_routing_trace_path")
        if not configured_fields:
            return

        fields_text = ", ".join(sorted(configured_fields))
        raise ValueError(
            f"{PD_AF_TRACE_REPLAY_DEFERRED_ERROR} Configured fields: {fields_text}."
        )

    def _maybe_set_default_decode_attn_request_allocation_threshold(self) -> None:
        """Keep offline PD+AF decode-attn staged admission opt-in only.

        The immutable Reference runtime leaves this threshold unset unless the
        PairRunSpec explicitly requests staged admission. Applying an implicit
        request-count threshold changes decode-attn wave formation and therefore
        invalidates numerical parity even when the CLI arguments match.
        """
        if (
            self.simulation_mode == "offline"
            and self.sys_arch == "pd-af-disaggregation"
            and self.cluster_config.decode_attn_request_allocation_threshold is None
        ):
            logger.info(
                "Leaving decode_attn_request_allocation_threshold unset in offline "
                "pd-af-disaggregation; staged decode-attn admission is disabled by "
                "default. Set the threshold explicitly to re-enable the legacy "
                "wave-based barrier."
            )

    def _validate_open_source_release_architecture_guard(self) -> None:
        if (
            self.sys_arch == "pd-af-disaggregation"
            and bool(
                getattr(
                    self.cluster_config.replica_scheduler_config,
                    "enable_prefix_caching",
                    False,
                )
            )
        ):
            raise ValueError(PD_AF_PREFIX_CACHING_RELEASE_ERROR)
        if self.sys_arch == "pd-af-disaggregation" and self.enable_parallel_clusters:
            raise ValueError(PD_AF_DISAGGREGATION_PARALLEL_CLUSTER_RELEASE_ERROR)
        if self.sys_arch == "pd-disaggregation" and self.enable_parallel_clusters:
            raise ValueError(PD_DISAGGREGATION_PARALLEL_CLUSTER_RELEASE_ERROR)

    def _validate_simulation_mode_arch_compatibility(self) -> None:
        """
        Validate supported simulation-mode/system-architecture combinations.
        """
        pass

    def _validate_thinking_mode_config(self) -> None:
        if self.thinking_depth < 1:
            raise ValueError(
                f"thinking_depth must be >= 1, got {self.thinking_depth}"
            )
        if self.tool_call_latency < 0:
            raise ValueError(
                f"tool_call_latency must be >= 0, got {self.tool_call_latency}"
            )

        has_explicit_hidden_rounds = (
            self.thinking_round_prefill_tokens is not None
            or self.thinking_round_decode_tokens is not None
        )

        if not self.enable_thinking_mode:
            if self.thinking_depth > 1 or has_explicit_hidden_rounds:
                raise ValueError(
                    "Multi-round thinking requests require enable_thinking_mode=True."
                )
            return

        if self.sys_arch == "pd-af-disaggregation":
            raise ValueError(
                "Thinking Mode v1 supports only 'co-location' and "
                "'pd-disaggregation'."
            )

        from frontier.attention.families import STEP5_ATTENTION_FAMILY

        if any(
            spec.family_id == STEP5_ATTENTION_FAMILY.family_id
            for spec in self._get_model_config_for_is_moe().get_layer_attention_specs()
        ):
            raise ValueError("Thinking Mode is not supported for Step structural execution.")

        if has_explicit_hidden_rounds:
            if (
                self.thinking_round_prefill_tokens is None
                or self.thinking_round_decode_tokens is None
            ):
                raise ValueError(
                    "thinking_round_prefill_tokens and thinking_round_decode_tokens "
                    "must be provided together."
                )
            expected_hidden_rounds = self.thinking_depth - 1
            if len(self.thinking_round_prefill_tokens) != expected_hidden_rounds:
                raise ValueError(
                    "thinking_round_prefill_tokens length must equal "
                    f"thinking_depth - 1 ({expected_hidden_rounds})."
                )
            if len(self.thinking_round_decode_tokens) != expected_hidden_rounds:
                raise ValueError(
                    "thinking_round_decode_tokens length must equal "
                    f"thinking_depth - 1 ({expected_hidden_rounds})."
                )

    def _get_vllm_spec(self) -> VllmSimulatorSpec:
        """Return the cached simulator spec, resolving it when uninitialized."""
        spec = getattr(self, "_vllm_spec", None)
        if spec is None or spec.label != self.vllm_version:
            spec = get_vllm_simulator_spec(self.vllm_version)
            self._vllm_spec = spec
        return spec

    def _propagate_vllm_spec(self, spec: VllmSimulatorSpec) -> None:
        """Attach resolved VllmSimulatorSpec privately onto sub-configs."""
        _attach_vllm_spec_to_cluster_config(getattr(self, "cluster_config", None), spec)
        for attr_name in ("kv_cache_transfer_config", "m2n_transfer_config"):
            child = getattr(self, attr_name, None)
            if child is not None:
                child._vllm_spec = spec

    def _propagate_admission(
        self,
        policy: Optional[AdmissionPolicy],
        snapshot: Optional[RunAdmissionSnapshot],
        uniformity_report: Optional[UniformityReport] = None,
    ) -> None:
        """Attach consumer admission policy, pinned snapshot, and uniformity report privately."""
        uniformity_digest = (
            uniformity_report.uniformity_digest if uniformity_report is not None else None
        )
        self._admission_policy = policy
        self._admission_snapshot = snapshot
        self._uniformity_report = uniformity_report
        self._uniformity_digest = uniformity_digest
        _attach_admission_to_cluster_config(
            getattr(self, "cluster_config", None),
            policy,
            snapshot,
            uniformity_report,
        )
        for attr_name in ("kv_cache_transfer_config", "m2n_transfer_config"):
            child = getattr(self, attr_name, None)
            if child is not None:
                child._admission_policy = policy
                child._admission_snapshot = snapshot
                child._uniformity_report = uniformity_report
                child._uniformity_digest = uniformity_digest

    def _resolve_vllm_version(self) -> None:
        """Select the version spec and resolve the settings it decides.

        A value the run gives is only checked; an unset setting takes the
        version's default where its component is active.
        """
        from frontier.config import global_vars

        spec = get_vllm_simulator_spec(self.vllm_version)
        self._vllm_spec = spec
        self._propagate_vllm_spec(spec)
        strict_policy = AdmissionPolicy.strict(expected_vllm_version=spec.label)
        self._propagate_admission(strict_policy, None)
        global_vars.set_vllm_version(self.vllm_version)
        self.decode_cuda_graph_mode = self._resolve_decode_cuda_graph_mode()

    def pin_admission_snapshot(self) -> RunAdmissionSnapshot:
        """Pin all configured profiling inputs into an immutable ``RunAdmissionSnapshot``."""
        from pathlib import Path
        from frontier.attention.model_binding import resolve_runtime_attention_family
        from frontier.execution_time_predictor.measurement_input_paths import (
            ENGINE_STEP_TABLE_STEMS,
            resolve_common_input_path,
            resolve_event_measurement_type,
            resolve_measurement_input_paths,
            substitute_input_path,
        )

        spec = self._get_vllm_spec()
        policy = AdmissionPolicy.strict(expected_vllm_version=spec.label)
        clusters = self.get_clusters()
        existing = getattr(self, "_admission_snapshot", None)
        existing_report = getattr(self, "_uniformity_report", None)
        if existing is not None and existing.policy == policy and existing_report is not None:
            self._propagate_admission(policy, existing, existing_report)
            for cluster_config in clusters.values():
                _attach_admission_to_cluster_config(cluster_config, policy, existing, existing_report)
            return existing

        required_inputs: list[Any] = []
        optional_inputs: list[Any] = []
        role_specs: list[RoleSkuSpec] = []
        pinned_bindings: list[Tuple[ClusterType, str, str, Optional[str]]] = []

        for cluster_type, cluster_config in clusters.items():
            cc_config = getattr(cluster_config, "cc_backend_config", None)
            replica = getattr(cluster_config, "replica_config", None)
            comp_sku = replica.device if replica is not None else None
            net_sku = (replica.network_device or replica.device) if replica is not None else None
            if replica is not None:
                role_specs.append(
                    RoleSkuSpec(
                        cluster_type=cluster_type,
                        compute_sku=comp_sku,
                        network_sku=net_sku,
                    )
                )
            if cc_config is not None:
                cc_type = cc_config.get_type()
                cc_prof_dir = str(getattr(cc_config, "profiling_data_dir", "")).replace(
                    "{VLLM_VERSION}", spec.label
                )
                net_dev = replica.network_device if replica is not None else ""
                if cc_type == CCBackendType.MEASURED:
                    summary_tmpl = getattr(cc_config, "summary_csv_path", "")
                    if summary_tmpl:
                        summary_path = substitute_input_path(
                            summary_tmpl.replace("{profiling_data_dir}", cc_prof_dir),
                            device=replica.device if replica is not None else "",
                            model=replica.model_config.get_name() if replica is not None else "",
                            network_device=net_dev,
                            cluster_type=cluster_type,
                            vllm_spec=spec,
                        )
                        required_inputs.append(
                            (summary_path, ("collectives", "step5_decode_sequence"))
                        )
                        pinned_bindings.append((cluster_type, "network", summary_path, net_sku))
                elif cc_type == CCBackendType.VIDUR and replica is not None:
                    for attr in ("all_reduce_input_file", "send_recv_input_file"):
                        tmpl = getattr(cc_config, attr, "")
                        if tmpl:
                            resolved_cc = substitute_input_path(
                                tmpl.replace("{profiling_data_dir}", cc_prof_dir),
                                device=replica.device,
                                model=replica.model_config.get_name(),
                                network_device=net_dev,
                                cluster_type=cluster_type,
                                vllm_spec=spec,
                            )
                            if resolved_cc:
                                optional_inputs.append((resolved_cc, "collectives"))
                                pinned_bindings.append((cluster_type, "network", resolved_cc, net_sku))

            if replica is None:
                continue

            spec_cfg = getattr(replica, "speculative_decoding_config", None)
            proposer_file = getattr(spec_cfg, "decode_draft_proposer_latency_profile_file", "") if spec_cfg else ""
            if proposer_file:
                required_inputs.append((proposer_file, None, "proposer_profile"))
                pinned_bindings.append((cluster_type, "compute", proposer_file, comp_sku))

            pred_cfg = getattr(cluster_config, "execution_time_predictor_config", None)
            if (
                pred_cfg is None
                or getattr(pred_cfg, "enable_dummy_mode", False)
                or pred_cfg.get_type() == ExecutionTimePredictorType.ROOFLINE
            ):
                continue

            model_cfg = replica.model_config
            model_name = model_cfg.get_name()
            attn_family = resolve_runtime_attention_family(model_cfg).family_id
            attn_family_candidates: Any = (
                "dsa_attention"
                if attn_family == "dsa_attention"
                else (
                    "dsv4_attention"
                    if attn_family == "dsv4_attention"
                    else (
                        "step5_attention"
                        if attn_family == "step5_attention"
                        else "attention"
                    )
                )
            )
            event_mt = resolve_event_measurement_type(replica)
            for mt in dict.fromkeys((event_mt, MeasurementType.KERNEL_ONLY)):
                paths = resolve_measurement_input_paths(
                    pred_cfg,
                    mt,
                    device=replica.device,
                    model=model_name,
                    network_device=replica.network_device,
                    cluster_type=cluster_type,
                    vllm_spec=spec,
                )
                if paths.compute:
                    optional_inputs.append((paths.compute, "linear_op"))
                    pinned_bindings.append((cluster_type, "compute", paths.compute, comp_sku))
                if paths.moe and model_cfg.is_moe:
                    optional_inputs.append((paths.moe, "moe"))
                    pinned_bindings.append((cluster_type, "compute", paths.moe, comp_sku))
                if paths.attention:
                    if attn_family == "dsa_attention":
                        from frontier.execution_time_predictor.dsa_predictor import dsa_input_path
                        attn_path = dsa_input_path(paths.attention)
                        optional_inputs.append((attn_path, attn_family_candidates))
                        pinned_bindings.append((cluster_type, "compute", attn_path, comp_sku))
                        full_dummy = str(Path(attn_path).with_name("dsa_full_dummy.json"))
                        optional_inputs.append((full_dummy, None, "dsa_full_dummy"))
                        pinned_bindings.append((cluster_type, "compute", full_dummy, comp_sku))
                    elif attn_family == "dsv4_attention":
                        from frontier.execution_time_predictor.dsv4_predictor import dsv4_input_path
                        resolved_dsv4 = dsv4_input_path(paths.attention)
                        optional_inputs.append((resolved_dsv4, attn_family_candidates))
                        pinned_bindings.append((cluster_type, "compute", resolved_dsv4, comp_sku))
                    else:
                        optional_inputs.append((paths.attention, attn_family_candidates))
                        pinned_bindings.append((cluster_type, "compute", paths.attention, comp_sku))
                if paths.all_reduce:
                    optional_inputs.append((paths.all_reduce, "collectives"))
                    pinned_bindings.append((cluster_type, "network", paths.all_reduce, net_sku))
                if paths.send_recv:
                    optional_inputs.append((paths.send_recv, "collectives"))
                    pinned_bindings.append((cluster_type, "network", paths.send_recv, net_sku))
                if paths.cpu_overhead and not getattr(pred_cfg, "skip_cpu_overhead_modeling", False):
                    optional_inputs.append((paths.cpu_overhead, "cpu_overhead"))
                    pinned_bindings.append((cluster_type, "compute", paths.cpu_overhead, comp_sku))

            for common_name, common_fam in (
                ("kernel_gap", "kernel_gap"),
                ("pp_stage_boundary", "pp_stage_boundary"),
                ("pp_receiver_head", "pp_stage_boundary"),
                ("pp_producer_send_path", "pp_stage_boundary"),
                ("pp_prefill_consumer_active", "pp_stage_boundary"),
                *((stem, "engine_step_ops") for stem in ENGINE_STEP_TABLE_STEMS),
            ):
                common_path = resolve_common_input_path(
                    pred_cfg,
                    common_name,
                    device=replica.device,
                    model=model_name,
                    network_device=replica.network_device,
                    cluster_type=cluster_type,
                    vllm_spec=spec,
                )
                if common_path:
                    optional_inputs.append((common_path, common_fam))
                    pinned_bindings.append((cluster_type, "compute", common_path, comp_sku))

            if model_cfg.get_num_gdn_layers() > 0:
                gdn_path = substitute_input_path(
                    getattr(pred_cfg, "gdn_input_file", ""),
                    device=replica.device,
                    model=model_name,
                    cluster_type=cluster_type,
                    vllm_spec=spec,
                )
                if gdn_path:
                    optional_inputs.append((gdn_path, "gdn_attention"))
                    pinned_bindings.append((cluster_type, "compute", gdn_path, comp_sku))

        if self.is_disaggregated_mode():
            kv_cfg = getattr(self, "kv_cache_transfer_config", None)
            if kv_cfg is not None and kv_cfg.get_type() == KVCacheTransferType.MEASURED:
                prefill_replica = (
                    getattr(self.cluster_config, "prefill_replica_config", None)
                    or getattr(self.cluster_config, "replica_config", None)
                )
                if prefill_replica is not None:
                    nixl_tmpl = getattr(kv_cfg, "nixl_read_profile", "")
                    if nixl_tmpl:
                        nixl_path = substitute_input_path(
                            nixl_tmpl,
                            device=prefill_replica.device,
                            model=prefill_replica.model_config.get_name(),
                            network_device=prefill_replica.network_device,
                            vllm_spec=spec,
                        )
                        if nixl_path:
                            required_inputs.append((nixl_path, "nixl_kv_read"))
                            nixl_net_sku = prefill_replica.network_device or prefill_replica.device
                            pinned_bindings.append(
                                (ClusterType.PREFILL, "network", nixl_path, nixl_net_sku)
                            )

        snapshot = build_run_admission_snapshot(
            required_inputs,
            policy=policy,
            vllm_version_label=spec.label,
            optional_inputs=optional_inputs,
        )
        bound_inputs: list[RoleBoundInput] = []
        for b_cluster, b_domain, b_path, b_sku in pinned_bindings:
            admitted_entry = snapshot.lookup(b_path)
            if admitted_entry is not None:
                bound_inputs.append(
                    RoleBoundInput(
                        cluster_type=b_cluster,
                        domain=b_domain,
                        admitted=admitted_entry,
                        expected_sku=b_sku,
                    )
                )
        uniformity_report = validate_run_uniformity(
            bound_inputs,
            role_specs=role_specs,
            expected_vllm_version=spec.label,
        )
        self._propagate_admission(policy, snapshot, uniformity_report)
        for cluster_config in clusters.values():
            _attach_admission_to_cluster_config(cluster_config, policy, snapshot, uniformity_report)
        return snapshot

    def _resolve_decode_cuda_graph_mode(self) -> str:
        """Resolve the decode CUDA Graph mode of co-location and PDD replicas."""
        spec = self._get_vllm_spec()
        value = UNSET if self.decode_cuda_graph_mode is None else self.decode_cuda_graph_mode
        # The PD-AF roles and the global CUDA Graph path capture their steps
        # through use_cuda_graph and leave the decode mode off.
        active = not (self.use_cuda_graph or self.sys_arch == "pd-af-disaggregation")
        resolved = spec.resolve_setting(
            "decode_cuda_graph_mode",
            value,
            active=active,
            inactive_value="none",
        )
        assert resolved is not None
        return resolved

    def _resolve_replica_graph_modes(self):
        from frontier.config.graph_policy import (
            engine_capture_sizes, graph_policy, resolve_replica_graph_mode, rounded_full_sizes,
        )
        from frontier.config.vllm_versions import resolve_model_runner

        vllm_spec = self._get_vllm_spec()
        cluster = self.cluster_config
        for replica in _role_replica_configs(cluster):
            if self.sys_arch != "co-location" and replica is cluster.replica_config:
                continue
            cluster_type = ClusterType.from_str(replica.cluster_prefix or "monolithic")
            limits = resolve_replica_scheduler_config(cluster, cluster_type)
            runner = resolve_model_runner(vllm_spec, replica)
            if (runner.name != "V2" and not cluster.execution_time_predictor_config.enable_dummy_mode
                    and any(layer_spec.family_id == "step5_attention" for layer_spec in replica.model_config.get_layer_attention_specs())):
                raise ValueError("Measured step5_attention requires the V2 model runner")
            mode = resolve_replica_graph_mode(vllm_spec, replica, limits.block_size, self.decode_cuda_graph_mode)
            spec_cfg = replica.speculative_decoding_config
            if (uses_vllm_v1_engine_scheduler(limits) and vllm_spec.uses_forward_start_agreement
                    and runner.name == "V1" and spec_cfg.enabled
                    and graph_policy(mode).uniform_decode == "FULL"):
                rounded_full_sizes(
                    engine_capture_sizes(
                        replica, limits, spec_cfg.num_speculative_tokens, vllm_spec=vllm_spec,
                    ),
                    1 + spec_cfg.num_speculative_tokens,
                    v1=True,
                )
            replica.model_runner = runner
            replica.resolved_decode_cuda_graph_mode = mode
            replica._model_runner_spec_label = vllm_spec.label

    def _validate_version_settings(self) -> None:
        """Check the child-config settings whose values the version decides."""
        spec = self._get_vllm_spec()
        spec.check_setting("kv_connector", self.kv_cache_transfer_config.kv_connector)
        for replica_config in _role_replica_configs(self.cluster_config):
            spec.check_setting(
                "moe_all2all_backend",
                replica_config.moe_all2all_backend,
            )

    def _validate_kv_connector(self) -> None:
        # The connector's device work is priced in PDD prefill steps only.
        kv_connector = self.kv_cache_transfer_config.kv_connector
        if kv_connector != "none" and self.sys_arch != "pd-disaggregation":
            raise ValueError(
                f"kv_connector={kv_connector!r} prices the KV extract of PDD prefill steps; "
                f"sys_arch={self.sys_arch!r} has none."
            )

    def _validate_cuda_graph_config(self) -> None:
        from frontier.config.graph_policy import GRAPH_POLICIES

        valid_decode_cuda_graph_modes = set(GRAPH_POLICIES)
        if self.decode_cuda_graph_mode not in valid_decode_cuda_graph_modes:
            raise ValueError(
                "decode_cuda_graph_mode must be one of "
                f"{sorted(valid_decode_cuda_graph_modes)}, got={self.decode_cuda_graph_mode!r}"
            )
        v4_full_and_piecewise = (
            self.decode_cuda_graph_mode == "full_and_piecewise"
            and self._get_model_config_for_is_moe().get_model_architecture_profile().profile_id
            == "deepseek_v4"
        )
        spec_decode_enabled = any(
            bool(
                getattr(
                    getattr(replica_config, "speculative_decoding_config", None),
                    "enabled",
                    False,
                )
            )
            for replica_config in _role_replica_configs(self.cluster_config)
        )
        if spec_decode_enabled and v4_full_and_piecewise:
            raise ValueError(
                "DeepSeek V4 decode_cuda_graph_mode='full_and_piecewise' models decode query length 1; "
                "speculative decoding is not supported under it."
            )
        if (
            spec_decode_enabled
            and self.decode_cuda_graph_mode != "none"
            and not self.allow_spec_decode_cuda_graph_diagnostic
        ):
            raise ValueError(
                "Speculative decoding currently requires decode_cuda_graph_mode='none'. "
                "Frontier MTP/speculative CUDA graph support is deferred as future work."
            )

        if self.use_cuda_graph and self.decode_cuda_graph_mode != "none":
            raise ValueError(
                "decode_cuda_graph_mode cannot be combined with use_cuda_graph=True. "
                "Use pd-af use_cuda_graph for AFD CUDA Graph simulation, or "
                "decode_cuda_graph_mode for VLLM V1 co-location / PD decode modeling."
            )

        if self.use_cuda_graph and self.sys_arch != "pd-af-disaggregation":
            raise ValueError(
                "CUDA Graph simulation is only supported in 'pd-af-disaggregation' mode. "
                f"Got sys_arch='{self.sys_arch}' with use_cuda_graph=True."
            )

        if (
            self.decode_cuda_graph_mode != "none"
            and self.sys_arch not in {"co-location", "pd-disaggregation"}
        ):
            raise ValueError(
                "decode_cuda_graph_mode is supported only in 'co-location' and "
                "'pd-disaggregation' modes. "
                f"Got sys_arch='{self.sys_arch}' with "
                f"decode_cuda_graph_mode={self.decode_cuda_graph_mode!r}."
            )

        if getattr(self.cluster_config, "decode_attn_use_cuda_graph", False):
            raise ValueError(
                "decode_attn_use_cuda_graph is deprecated. Use the global "
                "'use_cuda_graph' setting in SimulationConfig instead."
            )

        if (
            getattr(self.cluster_config, "decode_attn_cudagraph_capture_sizes", None)
            is not None
        ):
            raise ValueError(
                "decode_attn_cudagraph_capture_sizes is deprecated. Use the global "
                "'cudagraph_capture_sizes' setting in SimulationConfig instead."
            )

        if (
            self.cudagraph_capture_sizes is not None
            and not self.use_cuda_graph
            and self.decode_cuda_graph_mode == "none"
        ):
            raise ValueError(
                "cudagraph_capture_sizes requires either use_cuda_graph=True or "
                "decode_cuda_graph_mode != 'none'."
            )

    def _validate_sequential_checkpoint_observer_config(self) -> None:
        if not self.enable_sequential_checkpoint_observer:
            return

        if self.enable_parallel_clusters and self.is_disaggregated_mode():
            raise ValueError(
                "Sequential checkpoint observer cannot run with parallel cluster mode enabled."
            )
        if self.sequential_checkpoint_expected_survivor_count <= 0:
            raise ValueError(
                "sequential_checkpoint_expected_survivor_count must be > 0 when "
                "the sequential checkpoint observer is enabled."
            )
        if not self.sequential_checkpoint_expected_session_ids_file:
            raise ValueError(
                "sequential_checkpoint_expected_session_ids_file is required when "
                "the sequential checkpoint observer is enabled."
            )
        if not self.sequential_checkpoint_raw_snapshot_path:
            raise ValueError(
                "sequential_checkpoint_raw_snapshot_path is required when the "
                "sequential checkpoint observer is enabled."
            )

    def get_clusters(self) -> Dict[ClusterType, ClusterConfig]:
        """Get all cluster configurations."""
        spec = self._get_vllm_spec()
        self._propagate_vllm_spec(spec)
        if any(
            getattr(replica, "_model_runner_spec_label", None) != spec.label
            for replica in _role_replica_configs(self.cluster_config)
            if self.sys_arch == "co-location" or replica is not self.cluster_config.replica_config
        ):
            self._resolve_replica_graph_modes()
        if self.sys_arch in ["pd-disaggregation", "pd-af-disaggregation"]:
            clusters = self.cluster_config.get_cluster_configs_for_disaggregation()
        else:
            clusters = {ClusterType.MONOLITHIC: self.cluster_config}
        for cluster_config in clusters.values():
            _attach_vllm_spec_to_cluster_config(cluster_config, spec)
            _attach_admission_to_cluster_config(
                cluster_config,
                getattr(self, "_admission_policy", None),
                getattr(self, "_admission_snapshot", None),
                getattr(self, "_uniformity_report", None),
            )
        return clusters

    def is_disaggregated_mode(self) -> bool:
        """Check if this is disaggregated mode (either PD or PD+AF)."""
        return self.sys_arch in ["pd-disaggregation", "pd-af-disaggregation"]

    def _get_model_config_for_is_moe(self):
        """
        Get the model configuration to determine IS_MOE flag.

        This method searches through all possible replica configurations to find
        a valid model_config. The IS_MOE flag is determined by model architecture
        (model_config.is_moe), NOT by parallelism settings.

        Returns:
            BaseModelConfig or None: The model configuration if found, None otherwise.
        """
        # Try cluster-specific replica configs first (for disaggregated modes)
        for attr_name in [
            "prefill_replica_config",
            "decode_replica_config",
            "decode_attn_replica_config",
            "decode_ffn_replica_config",
            "replica_config",  # For monolithic mode
        ]:
            rc = getattr(self.cluster_config, attr_name, None)
            if (
                rc is not None
                and hasattr(rc, "model_config")
                and rc.model_config is not None
            ):
                return rc.model_config

        return None

    def _normalize_metrics_output_dir(self) -> None:
        model_config = self._get_model_config_for_is_moe()
        if model_config is None:
            raise ValueError("metrics output taxonomy requires a model_config")
        workload_type = (
            "offline_batch"
            if self.simulation_mode == "offline"
            else "online_serving"
        )
        self.metrics_config.output_dir = build_metrics_run_output_dir(
            output_root=self.metrics_config.output_dir,
            model_type=model_config.get_name(),
            workload_type=workload_type,
            run_id=self.metrics_config.run_id,
        )
        os.makedirs(self.metrics_config.output_dir, exist_ok=True)

    @classmethod
    def create_from_cli_args(cls):
        flat_config = create_flat_dataclass(cls).create_from_cli_args()
        instance = flat_config.reconstruct_original_dataclass()
        instance.__flat_config__ = flat_config
        return instance

    def to_dict(self):
        if not hasattr(self, "__flat_config__"):
            logger.warning("Flat config not found. Returning the original config.")
            return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}

        metadata = self.__flat_config__.metadata_mapping
        return {name: value for name, value in self.__flat_config__.__dict__.items()
                if not (value is False and metadata.get(name, {}).get("omit_if_false"))}

    def write_config_to_file(self):
        config_dict = dataclass_to_dict(self)
        with open(f"{self.metrics_config.output_dir}/config.json", "w") as f:
            json.dump(config_dict, f, indent=4)
