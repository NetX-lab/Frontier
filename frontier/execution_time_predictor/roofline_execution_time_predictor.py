"""The roofline predictor type: operator times from device peak rates, without profiling tables."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Any, Callable, Collection, Mapping

from frontier.attention.dsv4_features import DeepSeekV4BatchFeatures
from frontier.attention.families import (
    DEEPSEEK_V4_ATTENTION_FAMILY, DENSE_ATTENTION_FAMILY, GATED_DELTA_NET_ATTENTION_FAMILY,
    STEP5_ATTENTION_FAMILY,
)
from frontier.attention.gdn.features import GDNBatchFeatures
from frontier.config import get_quantization_manager, global_vars
from frontier.config.precision_type import PrecisionType
from frontier.entities.time_components import AttentionOperatorTimes, AttentionTime
from frontier.execution_time_predictor.dsv4_operator_predictor import OperatorPrediction
from frontier.execution_time_predictor.dsv4_predictor import DeepSeekV4ScopeTimes
from frontier.execution_time_predictor.operator_cost_source import OperatorCostSource
from frontier.execution_time_predictor.random_forrest_execution_time_predictor import _get_base_class
from frontier.execution_time_predictor.step5_cost import step5_layer_metadata
from frontier.moe_routing_policy import resolve_routing_count_policy
from frontier.operator_work.attention import AttentionWork, KVCacheSaveWork
from frontier.operator_work.grouped_gemm import (
    LaneRoutedRows, RoutedExpertWork, lane_routed_rows_of_ep_lane,
)
from frontier.operator_work.roofline.deepseek_v4_attention import DeepSeekV4AttentionWork
from frontier.operator_work.roofline.dimensions import OperatorDimensions
from frontier.operator_work.roofline.precisions import OperatorPrecisions
from frontier.operator_work.roofline.kernels import fp8_input_quantize_kernels
from frontier.operator_work.roofline.moe import expert_input_quantize_kernels
from frontier.operator_work.roofline.operators import (
    FAMILIES_WITHOUT_ROOFLINE_WORK, OPERATORS_WITHOUT_ROOFLINE_WORK, ROOFLINE_OPERATORS,
    roofline_work,
)
from frontier.operator_work.roofline.step5_attention import Step5AttentionWork
from frontier.operator_work.roofline.work import RooflineSettings, roofline_time_ms
from frontier.operators.binding import build_operator_manifest
from frontier.operators.deepseek_v4_axes import select_deepseek_v4_operator_tp
from frontier.operators.families import DEEPSEEK_V4_MHC_FAMILY, MOE_FAMILY
from frontier.operators.spec import ResourceClass
from frontier.measurement_contracts.routed_layer_groups import resolve_routed_layer_groups
from frontier.spec_decode.mtp_registry import is_target_embedded_mtp_method
from frontier.types import CCBackendType, ClusterType, KVCacheTransferType, M2NTransferType, MeasurementType

if TYPE_CHECKING:
    from frontier.config import (
        ClusterConfig,
        ReplicaConfig,
        RooflineExecutionTimePredictorConfig,
        SimulationConfig,
    )

# The types of each other timing model that read no measured table. A type added
# later stays rejected in a roofline run until it is entered here.
_COMMUNICATION_BACKEND_TYPES = (
    CCBackendType.ANALYTICAL,
    CCBackendType.ASTRA_SIM_ANALYTICAL,
    CCBackendType.COLLECTIVE_SIM,
)
_COLLECTIVE_SIM_SINGLE_SERVER_PRICE_SOURCES = ("htsim",)
_KV_CACHE_TRANSFER_TYPES = (KVCacheTransferType.ANALYTICAL,)
_M2N_TRANSFER_TYPES = (M2NTransferType.ANALYTICAL,)
# The linear attention operators the trained predictor lists for every model.
# A model has only those its architecture profile declares. The Step5 profile
# declares none; the DeepSeek-V4 profile declares all three, and its layer
# composition asks for the scopes of its own attention family instead.
_GENERIC_LINEAR_ATTENTION_OPERATORS = ("attn_pre_proj", "attn_rope", "attn_post_proj")
# Rows up to which vLLM forks the fused query and key-value projection of
# DeepSeek-V4 onto parallel streams: the default of its
# VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD setting, which every measured
# DeepSeek-V4 table records.
_DSV4_MULTI_STREAM_GEMM_TOKEN_THRESHOLD = 1024


def roofline_settings(predictor_config: RooflineExecutionTimePredictorConfig) -> RooflineSettings:
    return RooflineSettings(
        kernel_launch_time_ms=predictor_config.kernel_launch_time_ms,
        compute_efficiency=predictor_config.compute_efficiency,
        memory_efficiency=predictor_config.memory_efficiency,
    )


def _require_allowed(setting: str, selected: Any, allowed: Collection[Any]) -> None:
    if selected not in allowed:
        raise ValueError(
            f"{setting}={selected} is not available with execution_time_predictor_config "
            f"type roofline; allowed: {', '.join(str(value) for value in allowed)}"
        )


def validate_roofline_run(
    simulation_config: SimulationConfig,
    cluster_configs: Mapping[ClusterType, ClusterConfig],
) -> None:
    """Stop a roofline run that selects measured timing or work without a roofline model.

    Reads configuration only, so it runs before any part of the run is built.
    All clusters share one model config.
    """
    # Building the settings rejects a term outside its range.
    roofline_settings(simulation_config.cluster_config.execution_time_predictor_config)
    for cluster_type, cluster_config in cluster_configs.items():
        _require_allowed(
            f"cc_backend_config type of the {cluster_type.name} cluster",
            cluster_config.cc_backend_config.get_type(),
            _COMMUNICATION_BACKEND_TYPES,
        )
        if cluster_config.cc_backend_config.get_type() == CCBackendType.COLLECTIVE_SIM:
            _require_allowed(
                f"collective_sim_cc_backend_config single_server_price_source of the {cluster_type.name} cluster",
                cluster_config.cc_backend_config.single_server_price_source,
                _COLLECTIVE_SIM_SINGLE_SERVER_PRICE_SOURCES,
            )
        if cluster_config.replica_config.moe_skip_padding:
            raise ValueError(
                f"replica_config moe_skip_padding=True on the {cluster_type.name} cluster prices a "
                f"routed layer without assignments from measured grouped GEMM rows and cannot be "
                f"set with execution_time_predictor_config type roofline"
            )
        routing_distribution = cluster_config.replica_config.moe_routing_distribution_type
        if resolve_routing_count_policy(routing_distribution).requires_source:
            raise ValueError(
                f"replica_config moe_routing_distribution_type={routing_distribution} on the "
                f"{cluster_type.name} cluster counts expert rows from the token positions of the "
                f"request-owner batches of a DP wave; the roofline has no work model for that "
                f"routing source and its input preparation, so it cannot be set with "
                f"execution_time_predictor_config type roofline"
            )
        speculative_decoding = cluster_config.replica_config.speculative_decoding_config
        if not speculative_decoding.enabled:
            continue
        if not is_target_embedded_mtp_method(speculative_decoding.method):
            raise ValueError(
                f"speculative_decoding_config method={speculative_decoding.method} has no roofline "
                f"work model; a roofline run prices only multi-token-prediction heads embedded in "
                f"the target model"
            )
        if cluster_config.replica_config.num_pipeline_stages > 1:
            raise ValueError(
                f"speculative_decoding_config method={speculative_decoding.method} with "
                f"num_pipeline_stages={cluster_config.replica_config.num_pipeline_stages} on the "
                f"{cluster_type.name} cluster has no roofline work model; a roofline run prices an "
                f"embedded multi-token-prediction head only without pipeline parallelism"
            )
        if speculative_decoding.decode_draft_proposer_latency_profile_file:
            raise ValueError(
                "speculative_decoding_config decode_draft_proposer_latency_profile_file is a "
                "measured latency profile and cannot be set with execution_time_predictor_config "
                "type roofline"
            )

    model_config = next(iter(cluster_configs.values())).replica_config.model_config
    for family_id in sorted({spec.family_id for spec in model_config.get_layer_attention_specs()}):
        if family_id in FAMILIES_WITHOUT_ROOFLINE_WORK:
            raise ValueError(
                f"Model {model_config.get_name()} uses operator family {family_id}, which has no "
                f"roofline work model: {FAMILIES_WITHOUT_ROOFLINE_WORK[family_id]}"
            )

    _require_allowed(
        "kv_cache_transfer_config type",
        simulation_config.kv_cache_transfer_config.get_type(),
        _KV_CACHE_TRANSFER_TYPES,
    )
    _require_allowed(
        "m2n_transfer_config type",
        simulation_config.m2n_transfer_config.get_type(),
        _M2N_TRANSFER_TYPES,
    )


class RooflineOperatorCosts(OperatorCostSource):
    """Bind each operator the role can execute to its model dimensions and device."""

    def __init__(
        self, config: RooflineExecutionTimePredictorConfig, replica: ReplicaConfig,
        cluster_type: ClusterType, linear_ops: Collection[str],
        linear_tp_size: Callable[[str], int], supports_operation: Callable[[str], bool],
    ) -> None:
        self._settings = roofline_settings(config)
        self._device = replica.device_config
        model = replica.model_config
        # Linear attention and embedded MTP are selected by the predictor; the
        # layer manifest supplies attention kernels, cache, FFN and memory ops.
        tp_sizes: dict[str, int | None] = dict.fromkeys(linear_ops)
        attention_tp = replica.attn_tensor_parallel_size

        def deepseek_v4_tp(operator):
            return select_deepseek_v4_operator_tp(operator.tp_mode, attention_tp)

        family_tp = {
            DENSE_ATTENTION_FAMILY.family_id: lambda operator: attention_tp,
            GATED_DELTA_NET_ATTENTION_FAMILY.family_id: lambda operator: attention_tp,
            MOE_FAMILY.family_id: lambda operator: replica.moe_tensor_parallel_size,
            DEEPSEEK_V4_ATTENTION_FAMILY.family_id: deepseek_v4_tp,
            DEEPSEEK_V4_MHC_FAMILY.family_id: deepseek_v4_tp,
            STEP5_ATTENTION_FAMILY.family_id: lambda operator: attention_tp,
        }
        # A model whose layers differ in their operators has a manifest per layer only.
        for layer_id in range(model.num_layers):
            for binding in build_operator_manifest(model, global_layer_id=layer_id).family_bindings:
                # A routed family tests the native routing context, which only a
                # routing distribution that a roofline run rejects supplies.
                context = None if binding.family_id == MOE_FAMILY.family_id else model
                tp_of = family_tp.get(binding.family_id)
                for operator in binding.family.operators:
                    name = operator.profiling_name()
                    if (
                        operator.resource_class is ResourceClass.COMM
                        or not operator.is_applicable(context)
                        or name in OPERATORS_WITHOUT_ROOFLINE_WORK
                    ):
                        continue
                    tp_sizes[name] = tp_of(operator) if tp_of else None

        precisions = OperatorPrecisions(model, get_quantization_manager(), cluster_type)
        self._dimensions = {}
        self._expert_dimensions_of_layer = {}
        self._expert_dimensions = None
        rates = {}

        def check_dimensions(name: str, dimensions: OperatorDimensions) -> None:
            arithmetic_precision = (
                ROOFLINE_OPERATORS[name].own_arithmetic_precision or dimensions.arithmetic_precision
            )
            if arithmetic_precision.name not in rates:
                rates[arithmetic_precision.name] = self._device.peak_arithmetic_rate(arithmetic_precision)
            if name == "moe_grouped_gemm":
                expert_input_quantize_kernels(dimensions)
            elif dimensions.precision is PrecisionType.FP8:
                fp8_input_quantize_kernels(dimensions)

        split_decode = cluster_type in (ClusterType.DECODE_ATTN, ClusterType.DECODE_FFN)
        for name, tp in tp_sizes.items():
            if not self.has_operator(name):
                raise ValueError(f"Operator {name!r} has no roofline work model")
            if split_decode and not supports_operation(name):
                continue
            dimensions = precisions.dimensions(name, linear_tp_size(name) if tp is None else tp)
            if name == "moe_grouped_gemm" and (groups := resolve_routed_layer_groups(model)):
                for group in groups:
                    experts = replace(dimensions, precision=group.precision)
                    check_dimensions(name, experts)
                    self._expert_dimensions_of_layer.update(dict.fromkeys(group.layer_ids, experts))
            else:
                check_dimensions(name, dimensions)
                self._dimensions[name] = dimensions
        self.device_metadata = {
            "device": replica.device,
            "peak_arithmetic_operations_per_second": rates,
            "memory_bandwidth_bytes_per_second": self._device.memory_bandwidth(),
        }
        # The model binding gives each admitted ratio its own variant. An uncompressed
        # layer has ratio 0 in the model config.
        self._dsv4_compress_ratios = {
            layer.variant_id: max(1, model.compress_ratios[layer.global_layer_id])
            for layer in model.get_layer_attention_specs()
            if layer.family_id == DEEPSEEK_V4_ATTENTION_FAMILY.family_id
        }

    def has_operator(self, operator_name: str) -> bool:
        return operator_name in ROOFLINE_OPERATORS

    def reads_lane_loads(self, operator_name: str) -> bool:
        return ROOFLINE_OPERATORS[operator_name].counts is LaneRoutedRows

    def use_measurement_type(self, measurement_type: MeasurementType) -> None:
        """All measurement types use the same work and device rates."""

    def time_ms(
        self, operator_name: str,
        work: (
            int | AttentionWork | KVCacheSaveWork | RoutedExpertWork | GDNBatchFeatures
            | LaneRoutedRows | DeepSeekV4AttentionWork | Step5AttentionWork
        ),
    ) -> float:
        dimensions = (
            self._expert_dimensions
            if operator_name == "moe_grouped_gemm" and self._expert_dimensions_of_layer
            else self._dimensions.get(operator_name)
        )
        if dimensions is None:
            raise ValueError(f"Operator {operator_name!r} has no roofline dimensions for this model")
        counts = lane_routed_rows_of_ep_lane(work.lane) if isinstance(work, RoutedExpertWork) else work
        operator_work = roofline_work(operator_name, dimensions, counts)
        return roofline_time_ms(operator_work, self._device, self._settings)

    @contextmanager
    def routed_experts_of_layer(self, layer_id: int | None):
        """Price the routed expert product at the precision this layer's routed group declares."""
        previous = self._expert_dimensions
        self._expert_dimensions = self._expert_dimensions_of_layer.get(layer_id)
        try:
            yield
        finally:
            self._expert_dimensions = previous

    # The DeepSeek-V4 layer composition asks its operator cost source for these.

    def dsv4_attention_times(
        self, features: DeepSeekV4BatchFeatures, *, variant: str, graph_runtime_mode: str,
        plans_tile_schedule: bool, scopes: Collection[str],
    ) -> DeepSeekV4ScopeTimes:
        """Time of each scope of one attention call; a roofline scope has no gap between kernels."""
        work = DeepSeekV4AttentionWork(features, self._dsv4_compress_ratios[variant])
        return DeepSeekV4ScopeTimes(
            cost_ms={scope: self.time_ms(scope, work) for scope in scopes},
            gap_ms=dict.fromkeys(scopes, 0.0),
        )

    def dsv4_multi_stream_threshold(self) -> int:
        return _DSV4_MULTI_STREAM_GEMM_TOKEN_THRESHOLD

    def dsv4_operator(self, name: str, rows: int, tp: int) -> OperatorPrediction:
        """``tp`` is the TP size the operator's dimensions already hold."""
        return OperatorPrediction(self.time_ms(name, rows), None)

    def dsv4_gate(self, name: str, local_rows: int) -> OperatorPrediction:
        return OperatorPrediction(self.time_ms(name, local_rows), None)

    def dsv4_grouped_gemm(self, lane: Any) -> OperatorPrediction:
        """The fused expert scope aligns the lane's rows before the grouped product."""
        rows = lane_routed_rows_of_ep_lane(lane)
        return OperatorPrediction(
            self.time_ms("moe_shuffling", rows) + self.time_ms("moe_grouped_gemm", rows), None
        )

    def _engine_step_activity(self) -> OperatorPrediction:
        """One kernel launch: the device traffic of an engine-step activity is not known to the simulator."""
        return OperatorPrediction(self._settings.kernel_launch_time_ms, None)

    def dsv4_engine_step(self, name: str, coordinate: Any) -> OperatorPrediction:
        return self._engine_step_activity()

    def dsv4_block_table_writes(self, writes: Any) -> OperatorPrediction:
        return self._engine_step_activity()


class RooflineGDNPredictor:
    """Times of one gated delta network layer, in the shape the measured GDN predictor returns."""

    def __init__(self, operator_costs: RooflineOperatorCosts) -> None:
        self._operator_costs = operator_costs

    def predict_attention_time(self, batch: Any, *, norm_time_ms: float = 0.0) -> AttentionTime:
        features = GDNBatchFeatures.from_batch(batch)
        core = f"gdn_core_{features.phase}"
        # The core of the other phase does no work and stays in the result as zero.
        times = {operator.name: 0.0 for operator in GATED_DELTA_NET_ATTENTION_FAMILY.operators}
        for name in ("gdn_input_projections", core, "gdn_output_projection"):
            times[name] = self._operator_costs.time_ms(name, features)
        return AttentionTime(
            attention_prefill_execution_time=times["gdn_core_prefill"],
            attention_decode_execution_time=times["gdn_core_decode"],
            attention_layer_pre_proj_execution_time=times["gdn_input_projections"],
            attention_layer_post_proj_execution_time=times["gdn_output_projection"],
            attn_norm_time=float(norm_time_ms),
            operator_times=AttentionOperatorTimes(times),
        )


class _RooflineTiming:
    """Composition with roofline operators and no measured host terms."""

    def _initialize_operator_costs(self, training_file_paths):
        self._initialize_pp_overhead_state()
        self._configure_operator_precision_and_scales()
        self._initialize_worker_topology()
        self._two_stream_eager_pricing = False
        self._absent_kernel_gap_checked = True
        declared = self._get_model_architecture_profile().attention_linear_ops.sharded_ops
        self._operator_costs = RooflineOperatorCosts(
            self._config, self._replica_config, self._cluster_type,
            [
                name for name in self._get_compute_model_names()
                if name in declared or name not in _GENERIC_LINEAR_ATTENTION_OPERATORS
            ],
            self._get_linear_op_tp_key, self._supports_operation,
        )
        if self._replica_config.model_config.get_num_gdn_layers() > 0:
            self._gdn_predictor = RooflineGDNPredictor(self._operator_costs)

    def _get_ffn_tp_key_for_linear_op(self):
        if self._cluster_type is ClusterType.DECODE_FFN:
            return self._get_tensor_parallel_size_for_comm()
        return super()._get_ffn_tp_key_for_linear_op()

    def _require_predictions_for_measurement_type(self, measurement_type, batch):
        """Roofline costs have no measurement table to require."""

    def _activate_measurement_type(self, measurement_type):
        self._active_measurement_type = measurement_type
        self._operator_costs.use_measurement_type(measurement_type)

    def _predict_step5_attention_time(self, batch, layer_id):
        """One roofline time per scope the layer's metadata names for the batch."""
        metadata = step5_layer_metadata(self, layer_id)
        workload = self._step5_attention_workload(batch)
        times = {operator.name: 0.0 for operator in STEP5_ATTENTION_FAMILY.e2e_trace_ops()}
        for scope, steps in metadata.attention_scopes(workload):
            times[scope] = self._operator_costs.time_ms(
                scope, Step5AttentionWork(metadata, workload, scope, steps)
            )
        return AttentionTime(operator_times=AttentionOperatorTimes(times))

    def _require_step5_stage_scope_coverage(self, scopes):
        """Roofline costs have no measurement table to require."""

    def _step5_layer_prices(self, metadata):
        layer_id = metadata.attention_spec.global_layer_id if metadata is not None else None
        return self._operator_costs.routed_experts_of_layer(layer_id)

    def _predict_step5_ffn_operator(self, model_name, features, **measured_table_selectors):
        time_ms = self._operator_costs.time_ms(model_name, features["num_tokens"])
        self._step5_ffn_costs[model_name] = {"duration_ms": time_ms}
        return time_ms

    def _step5_grouped_gemm_includes_shuffling(self):
        """The roofline prices the shuffling of a Step5 layer as its own operator."""
        return False

    @staticmethod
    def _compute_time_adjustment():
        # The operator was priced at its target precision, including mixed-precision models.
        return lambda name, time_ms, cluster_type: time_ms

    @property
    def roofline_device_metadata(self):
        return self._operator_costs.device_metadata


class RooflineExecutionTimePredictor:
    def __new__(
        cls, predictor_config, replica_config, replica_scheduler_config, metrics_config,
        cluster_config=None, actual_replica_ids=None, **kwargs,
    ):
        base_class = _get_base_class(replica_config)

        class _RooflineExecutionTimePredictor(_RooflineTiming, base_class):
            pass

        if global_vars.is_disaggregated_mode():
            kwargs["cluster_config"] = cluster_config
        if global_vars.is_disaggregated_mode() or replica_config.model_config.is_moe:
            kwargs["actual_replica_ids"] = actual_replica_ids
        return _RooflineExecutionTimePredictor(
            predictor_config, replica_config, replica_scheduler_config, metrics_config, **kwargs,
        )


def roofline_metadata(config, predictors):
    return {
        "execution_time_predictor_type": str(config.get_type()),
        "roofline": {
            **asdict(roofline_settings(config)),
            "devices": {role.name: predictor.roofline_device_metadata for role, predictor in predictors.items()},
        },
    }
