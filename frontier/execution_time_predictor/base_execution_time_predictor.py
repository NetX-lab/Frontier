from abc import ABC, abstractmethod
from collections.abc import Sequence
from types import MappingProxyType
from typing import Dict, List, Optional, TYPE_CHECKING

from frontier.config import (
    BaseExecutionTimePredictorConfig,
    BaseReplicaSchedulerConfig,
    MetricsConfig,
    ReplicaConfig,
)
from frontier.entities import Batch, ExecutionTime, StageExecutionTime
from frontier.types import ClusterType
from frontier.logger import init_logger
from frontier.attention.families import get_attention_family
from frontier.attention.memory import (
    AttentionKVCacheSelection,
    get_attention_kv_cache_capacity,
)
from frontier.execution_time_predictor.dsv4_measurement import validate_dsv4_host_time
from frontier.provenance.admission import AdmissionPolicy, RunAdmissionSnapshot

if TYPE_CHECKING:
    from frontier.entities.time_components import AttentionTime, MLPTime, MoETime
    from frontier.entities import EPBatchGroup
    from frontier.moe_ep_workload import EPLaneWorkload

logger = init_logger(__name__)


class BaseExecutionTimePredictor(ABC):
    def __init__(
        self,
        predictor_config: BaseExecutionTimePredictorConfig,
        replica_config: ReplicaConfig,
        replica_scheduler_config: BaseReplicaSchedulerConfig,
        metrics_config: MetricsConfig,
        cluster_type: Optional[ClusterType] = None,
        training_file_paths: Optional[Dict[str, str]] = None,
        *,
        vllm_spec=None,
        admission_policy: Optional[AdmissionPolicy] = None,
        admission_snapshot: Optional[RunAdmissionSnapshot] = None,
    ) -> None:
        self._config = predictor_config
        self._replica_config = replica_config
        self._model_config = replica_config.model_config
        self._vllm_spec = (
            vllm_spec
            if vllm_spec is not None
            else getattr(predictor_config, "_vllm_spec", None)
            or getattr(replica_scheduler_config, "_vllm_spec", None)
            or getattr(replica_config, "_vllm_spec", None)
        )
        self._admission_snapshot = (
            admission_snapshot
            if admission_snapshot is not None
            else getattr(predictor_config, "_admission_snapshot", None)
            or getattr(replica_config, "_admission_snapshot", None)
        )
        explicit_policy = (
            admission_policy
            if admission_policy is not None
            else getattr(predictor_config, "_admission_policy", None)
            or getattr(replica_config, "_admission_policy", None)
        )
        self._has_explicit_admission_policy = explicit_policy is not None
        self._uniformity_report = (
            getattr(predictor_config, "_uniformity_report", None)
            or getattr(replica_config, "_uniformity_report", None)
        )
        self._uniformity_digest = (
            getattr(predictor_config, "_uniformity_digest", None)
            or getattr(replica_config, "_uniformity_digest", None)
        )
        self._admission_policy = (
            explicit_policy
            if explicit_policy is not None
            else (
                self._admission_snapshot.policy
                if self._admission_snapshot is not None
                else AdmissionPolicy.strict(
                    expected_vllm_version=(
                        self._vllm_spec.label if self._vllm_spec is not None else None
                    )
                )
            )
        )
        validate_dsv4_host_time(
            predictor_config, replica_config, cluster_type=cluster_type, overrides=training_file_paths,
            vllm_spec=self._vllm_spec,
        )

        family_ids = {
            spec.family_id for spec in self._model_config.get_layer_attention_specs()
        }
        self.uses_step5_role_measurement_families = (
            "step5_attention" in family_ids and not predictor_config.enable_dummy_mode
        )
        if self.uses_step5_role_measurement_families:
            from frontier.config import global_vars
            from frontier.config.vllm_versions import resolve_model_runner

            version_or_spec = (
                self._vllm_spec
                if self._vllm_spec is not None
                else global_vars.get_vllm_version()
            )
            runner = getattr(replica_config, "model_runner", None) or resolve_model_runner(
                version_or_spec, replica_config
            )
            if runner.name != "V2":
                raise ValueError("Measured step5_attention requires the V2 model runner")
        for family_id in sorted(family_ids):
            family = get_attention_family(family_id)
            family.require_enabled_for_execution(
                structural=predictor_config.enable_dummy_mode,
            )
            if family.kv_cache_capacity_resolver is not None:
                get_attention_kv_cache_capacity(
                    family, self._model_config,
                    block_size=replica_scheduler_config.block_size,
                    selection=AttentionKVCacheSelection.from_replica(
                        replica_config, block_size=replica_scheduler_config.block_size,
                    ),
                )

        if "step5_attention" in family_ids:
            from frontier.types import ReplicaSchedulerType

            cluster_type = getattr(self, "_cluster_type", None)
            attention_tp = replica_config.attn_tensor_parallel_size
            tensor_parallel_ffn = (
                replica_config.attn_dp == 1
                and replica_config.moe_expert_parallel_size == 1
                and replica_config.moe_tensor_parallel_size == attention_tp
            )
            # PD roles also accept vLLM's full EP over the flattened TP x DP ranks.
            expert_parallel_ffn = cluster_type in (ClusterType.PREFILL, ClusterType.DECODE) and (
                replica_config.moe_tensor_parallel_size == 1
                and replica_config.moe_expert_parallel_size
                == attention_tp * replica_config.attn_dp
            )
            if (
                replica_config.num_pipeline_stages != 1
                or cluster_type not in (
                    ClusterType.MONOLITHIC, ClusterType.PREFILL, ClusterType.DECODE,
                )
                or replica_scheduler_config.get_type() != ReplicaSchedulerType.VLLM_V1
                or replica_scheduler_config.enable_prefix_caching
                or replica_config.speculative_decoding_config.enabled
                or not (tensor_parallel_ffn or expert_parallel_ffn)
            ):
                raise NotImplementedError(
                    "Step structural execution requires MONOLITHIC, PREFILL or DECODE "
                    "with vllm_v1/PP1, prefix and MTP off, and either DP1/EP1 with equal "
                    "attention and MoE TP, or on PD roles MoE TP1 with EP equal to "
                    "attention TP x DP"
                )
            self._step5_max_model_len = replica_scheduler_config.max_model_len

        # get configs
        self._replica_scheduler_provider = str(replica_scheduler_config.get_type())
        self._block_size = replica_scheduler_config.block_size
        self._cache_dir = metrics_config.cache_dir
        self._num_layers_per_pipeline_stage = (
            self._model_config.num_layers // self._replica_config.num_pipeline_stages
        )

        # Dummy mode configuration
        self._enable_dummy_mode = predictor_config.enable_dummy_mode
        self._dummy_execution_time = predictor_config.dummy_execution_time_ms

        if self._enable_dummy_mode:
            self._validate_dummy_mode_config()
            logger.info("ExecutionTimePredictor running in DUMMY mode")
            logger.info(f"Using fixed execution time: {self._dummy_execution_time}ms")
            logger.warning("DUMMY mode active - predictions are not realistic!")
            self._initialize_dummy_mode()
        else:
            self._initialize_normal_mode()

    def _assemble_stage(self, layer_times, *, first_layer_id: int) -> StageExecutionTime:
        """Attach model-owned identities to ordered numerical layer results."""
        specs = [
            self._model_config.get_layer_attention_spec(first_layer_id + offset)
            for offset in range(len(layer_times))
        ]
        if (
            len(layer_times) > 1
            and all(timing is layer_times[0] for timing in layer_times)
            and all(
                spec.family_id == specs[0].family_id
                and spec.variant_id == specs[0].variant_id
                for spec in specs
            )
        ):
            source = layer_times[0].as_single_layer(
                global_layer_id=specs[0].global_layer_id,
                attention_family_id=specs[0].family_id,
                attention_variant_id=specs[0].variant_id,
                copy_components=False,
            )
            return StageExecutionTime.from_execution_time(
                source, num_layers=len(layer_times), first_layer_id=first_layer_id,
            )
        layers = []
        for timing, spec in zip(layer_times, specs):
            layers.append(timing.as_single_layer(
                global_layer_id=spec.global_layer_id,
                attention_family_id=spec.family_id,
                attention_variant_id=spec.variant_id,
                copy_components=False,
            ))
        return StageExecutionTime(layers)

    def _validate_dummy_mode_config(self):
        """Validate dummy mode configuration."""
        if self._dummy_execution_time <= 0:
            raise ValueError(f"dummy_execution_time_ms must be positive, got {self._dummy_execution_time}")

        if self._dummy_execution_time > 1000:
            logger.warning(f"Large dummy execution time: {self._dummy_execution_time}ms - this may affect simulation realism")

    def _initialize_dummy_mode(self):
        """Initialize dummy mode with minimal overhead."""
        pass

    def _initialize_normal_mode(self):
        """Initialize normal mode - to be implemented by subclasses."""
        pass

    def _get_dummy_execution_time(self, batch: Batch, pipeline_stage: int) -> ExecutionTime:
        """Return fixed dummy ExecutionTime object."""
        base_time = self._dummy_execution_time

        return ExecutionTime(
            num_layers_per_pipeline_stage=1,
            attention_rope_execution_time=base_time,
            attention_kv_cache_save_execution_time=base_time,
            attention_decode_execution_time=base_time,
            attention_prefill_execution_time=base_time,
            attention_layer_pre_proj_execution_time=base_time,
            attention_layer_post_proj_execution_time=base_time,
            attn_norm_time=base_time,
            mlp_norm_time=base_time,
            add_time=base_time,
            tensor_parallel_communication_time=base_time,
            pipeline_parallel_communication_time=base_time,
            expert_parallel_communication_time=base_time,
            moe_gating_time=base_time,
            moe_shuffling_time=base_time,
            schedule_time=base_time,
            sampler_e2e_time=base_time,
            prepare_inputs_e2e_time=base_time,
            process_model_outputs_time=base_time,
            ray_comm_time=base_time,
            pp_producer_send_path_runtime_time=base_time,
            pp_prefill_consumer_active_runtime_time=base_time,
            pp_stage_boundary_handoff_time=base_time,
            is_moe=batch.is_moe if hasattr(batch, 'is_moe') else False,
            mlp_layer_up_proj_execution_time=base_time,
            mlp_layer_down_proj_execution_time=base_time,
            mlp_layer_act_execution_time=base_time,
            moe_grouped_gemm_time=base_time,
        )

    @abstractmethod
    def _get_attention_layer_pre_proj_execution_time(self, batch: Batch) -> float:
        pass

    @abstractmethod
    def _get_attention_layer_post_proj_execution_time(self, batch: Batch) -> float:
        pass

    @abstractmethod
    def _get_attention_rope_execution_time(self, batch: Batch) -> float:
        pass

    @abstractmethod
    def _get_attention_kv_cache_save_execution_time(self, batch: Batch) -> float:
        pass

    @abstractmethod
    def _get_attention_decode_execution_time(self, batch: Batch) -> float:
        pass

    @abstractmethod
    def _get_attention_prefill_execution_time(self, batch: Batch) -> float:
        pass

    @abstractmethod
    def _get_mlp_layer_up_proj_execution_time(self, batch: Batch) -> float:
        pass

    @abstractmethod
    def _get_mlp_layer_down_proj_execution_time(self, batch: Batch) -> float:
        pass

    @abstractmethod
    def _get_mlp_layer_act_execution_time(self, batch: Batch) -> float:
        pass

    @abstractmethod
    def _get_tensor_parallel_communication_time(self, batch: Batch) -> float:
        pass

    @abstractmethod
    def _get_pipeline_parallel_communication_time(self, batch: Batch, stage_id: int) -> float:
        pass

    @abstractmethod
    def _get_schedule_time(self, batch: Batch, stage_id: int) -> float:
        pass

    @abstractmethod
    def _get_sampler_e2e_time(self, batch: Batch, stage_id: int) -> float:
        pass

    @abstractmethod
    def _get_prepare_inputs_e2e_time(self, batch: Batch, stage_id: int) -> float:
        pass

    @abstractmethod
    def _get_process_model_outputs_time(self, batch: Batch, stage_id: int) -> float:
        pass

    @abstractmethod
    def _get_ray_comm_time(self, batch: Batch, stage_id: int) -> float:
        pass

    @abstractmethod
    def _get_mlp_norm_layer_act_execution_time(self, batch: Batch) -> float:
        pass

    @abstractmethod
    def _get_attn_norm_layer_act_execution_time(self, batch: Batch) -> float:
        pass

    @abstractmethod
    def _get_add_layer_act_execution_time(self, batch: Batch) -> float:
        pass

    # ========================================================================
    # New unified API for single-layer granularity and communication primitives
    # ========================================================================

    @abstractmethod
    def predict_attention_layer_time(
        self,
        batch: Batch,
        layer_id: int,
        cluster_type: ClusterType
    ) -> "AttentionTime":
        """
        Predict attention execution time for a single transformer layer.

        Args:
            batch: The batch being processed
            layer_id: Layer index (0-based, 0 to num_layers-1)
            cluster_type: Type of cluster (PREFILL, DECODE_ATTN, DECODE_FFN, MONOLITHIC)

        Returns:
            AttentionTime component with all attention-related times

        Raises:
            NotImplementedError: If not supported for this cluster type
            ValueError: If layer_id is out of range or batch is invalid
        """
        pass

    @abstractmethod
    def predict_mlp_layer_time(
        self,
        batch: Batch,
        layer_id: int,
        cluster_type: ClusterType
    ) -> "MLPTime":
        """
        Predict dense MLP execution time for a single transformer layer.

        Only applicable for non-MoE models. Mutually exclusive with predict_moe_layer_time.

        Args:
            batch: The batch being processed
            layer_id: Layer index (0-based, can be None for uniform layers)
            cluster_type: Type of cluster

        Returns:
            MLPTime component with all MLP-related times

        Raises:
            NotImplementedError: If model is MoE or cluster doesn't support MLP
            ValueError: If batch is invalid
        """
        pass

    @abstractmethod
    def predict_moe_layer_time(
        self,
        batch_or_group: "Batch | EPBatchGroup",
        layer_id: int,
        cluster_type: ClusterType,
        lane_workload: "EPLaneWorkload | None" = None,
        ep_size: Optional[int] = None,
        router_topk: Optional[int] = None,
    ) -> "MoETime":
        """
        Predict MoE execution time for a single transformer layer.

        Only applicable for MoE models. Mutually exclusive with predict_mlp_layer_time.

        Args:
            batch_or_group: Batch or EPBatchGroup being processed
            layer_id: Layer index (0-based, required for routing lookup)
            cluster_type: Type of cluster (PREFILL or DECODE_FFN)
            lane_workload: Optional immutable physical EP-lane descriptor. When
                           omitted, the implementation resolves it from the batch
                           entity at the scheduler boundary.
            ep_size: Optional active role EP size for topology admission. When
                     omitted, the implementation uses its configured topology.
            router_topk: Optional active role router top-k for topology admission.
                         When omitted, the implementation uses its configured
                         topology.

        Returns:
            MoETime component with all MoE-related times

        Raises:
            NotImplementedError: If model is not MoE or cluster doesn't support MoE
            ValueError: If token conservation fails or layer_id invalid
        """
        pass

    @abstractmethod
    def predict_allreduce_time(
        self,
        data_size_bytes: int,
        num_devices: int,
        cluster_type: ClusterType,
        comm_domain: Optional[str] = None,
        *,
        cuda_graph: bool,
    ) -> float:
        """
        Predict tensor parallel all-reduce communication time.

        Used for aggregating attention/MLP outputs across TP replicas.

        Args:
            data_size_bytes: Size of data to reduce (in bytes)
            num_devices: Number of devices in the TP group
            cluster_type: Type of cluster
            comm_domain: Optional communication domain label
            cuda_graph: Whether the call replays inside a captured CUDA graph

        Returns:
            Communication time in milliseconds

        Raises:
            NotImplementedError: If profiling data is missing
            ValueError: If parameters are invalid
        """
        pass

    @abstractmethod
    def predict_allgather_time(
        self,
        data_size_bytes: int,
        num_devices: int,
        cluster_type: ClusterType,
        comm_domain: Optional[str] = None,
    ) -> float:
        """
        Predict expert parallel all-gather communication time.

        Used for aggregating MoE results across EP replicas in DECODE_FFN cluster.

        Args:
            data_size_bytes: Size of data to gather (in bytes)
            num_devices: Number of devices in the EP group
            cluster_type: Type of cluster (should be DECODE_FFN)

        Returns:
            Communication time in milliseconds

        Raises:
            NotImplementedError: If profiling data is missing
            ValueError: If parameters are invalid
        """
        pass

    @abstractmethod
    def predict_alltoall_time(
        self,
        data_size_bytes: int,
        num_devices: int,
        cluster_type: ClusterType,
        comm_domain: Optional[str] = None,
    ) -> float:
        """
        Predict expert parallel all-to-all communication time.

        Used for MoE token dispatch/return in DECODE_FFN cluster.

        Args:
            data_size_bytes: Size of data to exchange (in bytes)
            num_devices: Number of devices in the EP group
            cluster_type: Type of cluster (should be DECODE_FFN)

        Returns:
            Communication time in milliseconds

        Raises:
            NotImplementedError: If profiling data is missing
            ValueError: If parameters are invalid
        """
        pass

    @abstractmethod
    def predict_p2p_time(
        self,
        data_size_bytes: int,
        cluster_type: ClusterType,
        comm_domain: Optional[str] = None,
        *,
        source_stage: Optional[int] = None,
    ) -> float:
        """
        Predict pipeline parallel point-to-point communication time.

        Used for send/recv between pipeline stages.

        Args:
            data_size_bytes: Size of data to send/recv (in bytes)
            cluster_type: Type of cluster
            source_stage: Pipeline stage a PP send leaves for the next stage; other sends take none

        Returns:
            Communication time in milliseconds

        Raises:
            NotImplementedError: If profiling data is missing
            ValueError: If parameters are invalid
        """
        pass

    def predict_dp_moe_allreduce_times(
        self,
        batch: Batch,
        cluster_type: ClusterType,
    ) -> tuple[float, float]:
        """Return zero for the retired attention-DP MoE communication scope.

        MoE routing imbalance is modeled by Replica-local EP lanes.  The old
        attention-DP gather/scatter domain is not a valid execution scope;
        shared-domain roles require one attention world per serving Replica.
        Keep this structural seam so callers receive an explicit zero instead
        of deriving a second communication domain.
        """
        del batch, cluster_type
        return 0.0, 0.0

    @abstractmethod
    def predict_stage_execution_time(
        self,
        batch: Batch,
        stage_id: int,
        cluster_type: ClusterType,
        num_layers: int = 1,
        layer_id: int = 0,
        include_moe: bool | None = None,
        include_ffn: bool = True,
        include_attention: bool = True,
    ) -> StageExecutionTime:
        """
        Predict aggregated execution time for one or more transformer layers.

        This is the main entry point for execution time prediction. It composes
        attention, MLP/MoE, communication, overhead, and residual times.

        Args:
            batch: The batch being processed
            stage_id: Pipeline stage ID
            cluster_type: Type of cluster
            num_layers: Number of layers to aggregate (default=1 for single-layer)
                       For PD+AF disaggregation: always 1
                       For monolithic: may be > 1
            layer_id: Layer index used by per-layer MoE routing simulation.
                     Callers that do not model per-layer routing may keep default 0.
            include_moe: Optional explicit protocol selector. ``False`` is used by
                         mixed-layer calls to select the dense FFN branch.
            include_ffn: Whether to include the FFN/MoE block.  Set to ``False``
                         for an attention-only probe; such a probe must not read
                         dense FFN or routed-expert profiling rows.
            include_attention: Whether to include the attention block. Concrete
                               predictors must define the supported scope
                               explicitly.

        Returns:
            StageExecutionTime with ordered physical layers and stage-owned times

        Raises:
            NotImplementedError: If not supported for this configuration
            ValueError: If parameters are invalid
        """
        pass

    supports_retained_stage_attention: bool = False
    _RETENTION_CONTRACT_METHODS = (
        "predict_stage_execution_time",
        "predict_stage_attention_layer_execution_time",
        "assemble_stage_attention_execution_time",
        "terminal_stage_attention_execution_time",
    )
    _RETENTION_CONTRACT_ATTRS = (
        *_RETENTION_CONTRACT_METHODS,
        "supports_retained_stage_attention",
    )
    _CANONICAL_RETENTION_CLASS_NAMES = frozenset(
        {
            "SklearnMoEExecutionTimePredictor",
            "SklearnDisaggregationExecutionTimePredictor",
        }
    )
    _RETENTION_CLASS_SNAPSHOT_STORE: Dict[type, Dict[str, object]] = {}
    _CANONICAL_RETENTION_CLASS_SNAPSHOTS = MappingProxyType(
        _RETENTION_CLASS_SNAPSHOT_STORE
    )

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        if (
            cls.__name__ not in BaseExecutionTimePredictor._CANONICAL_RETENTION_CLASS_NAMES
            or cls.__dict__.get("supports_retained_stage_attention", False) is False
        ):
            return
        own_marked = []
        for name in BaseExecutionTimePredictor._RETENTION_CONTRACT_METHODS:
            if name not in cls.__dict__:
                continue
            fn = cls.__dict__[name]
            if (
                getattr(fn, "_retained_stage_attention_owner_fn", None) is not fn
                or "_retained_stage_attention_owner_cls" in fn.__dict__
            ):
                return
            own_marked.append((name, fn))
        if not own_marked:
            return
        resolved_methods = []
        for name in BaseExecutionTimePredictor._RETENTION_CONTRACT_METHODS:
            fn = getattr(cls, name, None)
            if getattr(fn, "_retained_stage_attention_owner_fn", None) is not fn:
                return
            kwdefaults = (
                dict(fn.__kwdefaults__) if fn.__kwdefaults__ is not None else None
            )
            resolved_methods.append(
                (name, fn, fn.__code__, fn.__defaults__, kwdefaults, fn.__closure__)
            )
        for name, fn in own_marked:
            fn._retained_stage_attention_owner_cls = cls
            fn._retained_stage_attention_method_name = name
        ancestor_owners = tuple(
            anc
            for anc in cls.__mro__[1:]
            if anc in BaseExecutionTimePredictor._RETENTION_CLASS_SNAPSHOT_STORE
        )
        own_dict = tuple(
            (attr, attr in cls.__dict__, cls.__dict__.get(attr))
            for attr in BaseExecutionTimePredictor._RETENTION_CONTRACT_ATTRS
        )
        BaseExecutionTimePredictor._RETENTION_CLASS_SNAPSHOT_STORE[cls] = {
            "mro_tail": cls.__mro__,
            "owner_chain": (cls, *ancestor_owners),
            "own_dict": own_dict,
            "resolved_methods": tuple(resolved_methods),
        }

    @staticmethod
    def _validate_stage_attention_bounds(
        stage_layer_start: int,
        stage_num_layers: int,
        *,
        layer_id: Optional[int] = None,
    ) -> None:
        if type(stage_layer_start) is not int or stage_layer_start < 0:
            raise ValueError("stage_layer_start must be a non-negative int")
        if type(stage_num_layers) is not int or stage_num_layers < 1:
            raise ValueError("stage_num_layers must be a positive int")
        if layer_id is not None:
            if (
                type(layer_id) is not int
                or layer_id < stage_layer_start
                or layer_id >= stage_layer_start + stage_num_layers
            ):
                raise ValueError(
                    f"layer_id={layer_id!r} must lie within "
                    f"[{stage_layer_start}, {stage_layer_start + stage_num_layers})"
                )

    @classmethod
    def _validate_stage_attention_layers(
        cls,
        layer_stages: Sequence[StageExecutionTime],
        *,
        stage_layer_start: int,
        stage_num_layers: int,
    ) -> None:
        cls._validate_stage_attention_bounds(stage_layer_start, stage_num_layers)
        if len(layer_stages) != stage_num_layers:
            raise ValueError(
                f"Expected {stage_num_layers} per-layer stage attention timings, "
                f"got {len(layer_stages)}"
            )
        for offset, stage_timing in enumerate(layer_stages):
            if not isinstance(stage_timing, StageExecutionTime) or stage_timing.num_layers != 1:
                raise ValueError(
                    "Each retained stage attention entry must be a single-layer StageExecutionTime"
                )
            expected_layer_id = stage_layer_start + offset
            if stage_timing.global_layer_ids != (expected_layer_id,):
                raise ValueError(
                    f"Retained stage attention entry at offset {offset} has "
                    f"global_layer_ids={stage_timing.global_layer_ids}, "
                    f"expected ({expected_layer_id},)"
                )


def mark_retained_stage_attention_method(method):
    """Bind a canonical predictor method to its own function and code identity."""
    method._retained_stage_attention_owner_fn = method
    method._retained_stage_attention_owner_code = method.__code__
    return method
