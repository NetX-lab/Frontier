import os
import json
from typing import Dict, Set, List, Any, Tuple

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.metrics import make_scorer

from frontier.execution_time_predictor.forward_measurement_families import forward_families
from frontier.config import MetricsConfig, ClusterConfig, global_vars
from frontier.attention.model_binding import resolve_runtime_attention_family
from frontier.attention.families import STEP5_ATTENTION_FAMILY
from frontier.types import ClusterType, CCBackendType, MeasurementType
from frontier.execution_time_predictor.measurement_input_paths import (
    substitute_input_path,
    resolve_measurement_input_paths,
    resolve_training_file_paths,
    resolve_event_measurement_type,
    uses_two_stream_eager_pricing,
)
from frontier.execution_time_predictor.kernel_gap import load_kernel_gap_ms
from frontier.execution_time_predictor.dsv4_measurement import dsv4_measurement_type
from frontier.execution_time_predictor.dsv4_training import train_dsv4_for_manager
from frontier.execution_time_predictor.cache_io import dataset_fingerprint
from frontier.logger import init_logger
from frontier.provenance.admission import (
    AdmissionPolicy,
    admitted_dataset_fingerprint,
    has_admitted_or_present_input,
)
from frontier.provenance.uniformity import (
    RoleBoundInput,
    RoleSkuSpec,
    validate_run_uniformity,
)


from frontier.execution_time_predictor.layer_contract_resolution import (
    LayerContractResolution,
)
from frontier.execution_time_predictor.prediction_family_trainers import (
    PredictionFamilyTrainers,
)
from frontier.execution_time_predictor.prediction_model_registry import (
    PredictionModelRegistry,
)
from frontier.execution_time_predictor.profiling_dataframe_loaders import (
    ProfilingDataFrameLoaders,
)
logger = init_logger(__name__)


class ExecutionTimePredictionModelManager(
    PredictionFamilyTrainers,
    ProfilingDataFrameLoaders,
    PredictionModelRegistry,
    LayerContractResolution,
):
    """
    Centralized manager for training and caching ML models used for execution time prediction.
    Analyzes all cluster configurations to determine the union of required prediction models.
    Shares trained sklearn estimators across multiple execution time predictors to avoid redundant training.

    Input (only transformer's comp part, a damo case for moe model) 
    → [input_layernorm]                    # Attention mou dk le
    → [attn_pre_proj → attn_rope → attn_prefill/decode → attn_kv_cache_save → attn_post_proj]  # Attention moudle
    → [add]                                 # Residual moudle
    → [post_attention_layernorm]           # FFN moudle
    → [mlp_up_proj → mlp_act → mlp_down_proj] or [moe_gating_linear → moe_gating_routing_topk → moe_shuffling → moe_grouped_gemm]  # FFN moudle
    → [add]                                 # Residual moudle
    → Output
    """
    
    def __init__(
        self,
        cluster_configs: Dict[ClusterType, ClusterConfig],
        metrics_config: MetricsConfig,
        *,
        vllm_spec=None,
        admission_policy=None,
        admission_snapshot=None,
    ):
        self._cluster_configs = cluster_configs
        self._metrics_config = metrics_config
        if vllm_spec is None:
            for cluster_config in cluster_configs.values():
                vllm_spec = getattr(cluster_config, "_vllm_spec", None) or getattr(
                    getattr(cluster_config, "execution_time_predictor_config", None),
                    "_vllm_spec",
                    None,
                )
                if vllm_spec is not None:
                    break
        self._vllm_spec = vllm_spec
        if admission_snapshot is None:
            for cluster_config in cluster_configs.values():
                admission_snapshot = getattr(cluster_config, "_admission_snapshot", None) or getattr(
                    getattr(cluster_config, "execution_time_predictor_config", None),
                    "_admission_snapshot",
                    None,
                )
                if admission_snapshot is not None:
                    break
        self._admission_snapshot = admission_snapshot
        explicit_policy = admission_policy
        if explicit_policy is None:
            for cluster_config in cluster_configs.values():
                explicit_policy = getattr(cluster_config, "_admission_policy", None) or getattr(
                    getattr(cluster_config, "execution_time_predictor_config", None),
                    "_admission_policy",
                    None,
                )
                if explicit_policy is not None:
                    break
        self._has_explicit_admission_policy = explicit_policy is not None
        self._uniformity_report = None
        self._uniformity_digest = None
        for cluster_config in cluster_configs.values():
            rep = getattr(cluster_config, "_uniformity_report", None) or getattr(
                getattr(cluster_config, "execution_time_predictor_config", None),
                "_uniformity_report",
                None,
            )
            dig = getattr(cluster_config, "_uniformity_digest", None) or getattr(
                getattr(cluster_config, "execution_time_predictor_config", None),
                "_uniformity_digest",
                None,
            )
            if rep is not None and self._uniformity_report is None:
                self._uniformity_report = rep
            if dig is not None and self._uniformity_digest is None:
                self._uniformity_digest = dig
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
        self._cluster_models_by_family: Dict[Any, Any] = {}
        self._cluster_precision_models_by_family: Dict[Any, Any] = {}
        self._signature_model_bindings: Dict[str, Any] = {}
        self._cache_dir = metrics_config.cache_dir
        os.makedirs(self._cache_dir, exist_ok=True)
        self._attention_tp_warning_cache: Set[str] = set()
        self._gdn_predictors: Dict[ClusterType, Any] = {}
        # Step role -> (absolute path, SHA-256) of the kernel-gap file its models were trained with.
        self._step5_kernel_gap_file_sha256: Dict[ClusterType, Tuple[str, str]] = {}

        # Check if all clusters are in dummy mode
        self._all_dummy_mode = self._check_all_dummy_mode()
        self._two_stream_eager_clusters = frozenset(
            cluster_type
            for cluster_type, cluster_config in cluster_configs.items()
            if self._uses_two_stream_eager_pricing(cluster_config, cluster_type=cluster_type)
        )

        self._active_measurement_type = MeasurementType.CUDA_EVENT
        self._trained_models_eager = {}
        self._trained_models_device_event = {}
        self._trained_models_kernel_only = {}
        self._models_by_precision_eager = {}
        self._models_by_precision_device_event = {}
        self._models_by_precision_kernel_only = {}
        self._model_profiling_precision_eager = {}
        self._model_profiling_precision_device_event = {}
        self._model_profiling_precision_kernel_only = {}
        # Typed FFN models are keyed by their selected semantic domain.  Keep
        # the historical bare registries for untyped/legacy models only.
        self._trained_models_eager_by_contract = {}
        self._trained_models_device_event_by_contract = {}
        self._trained_models_kernel_only_by_contract = {}
        self._models_by_precision_eager_by_contract = {}
        self._models_by_precision_device_event_by_contract = {}
        self._models_by_precision_kernel_only_by_contract = {}

        if self._all_dummy_mode:
            logger.info("ExecutionTimePredictionModelManager running in DUMMY mode")
            logger.info("Skipping all ML model training and caching")
            self._required_capabilities = {}
            self._trained_models = {}
            self._models_by_precision = {}
            self._model_profiling_precision = {}
        else:
            from frontier.execution_time_predictor.required_compute_inputs import validate_manager_compute_inputs

            validate_manager_compute_inputs(self)
            self._validate_cluster_role_uniformity()
            # Analyze all cluster configurations to determine required prediction model capabilities
            # Required capabilities are retained for diagnostics; trained_model_signatures is the active cache key.
            self._required_capabilities = self._analyze_cluster_requirements()

            # Train all required prediction models once based on capabilities per cluster
            self._models_by_precision = {}
            self._model_profiling_precision = {}
            try:
                self._trained_models = self._train_all_required_models()
                self._check_step5_measurements()
            finally:
                # Validated Step frames are initialization-only, including failed initialization.
                self.__dict__.pop("_step5_attention_inputs", None)

            logger.info(f"ExecutionTimePredictionModelManager initialized with capabilities: {self._required_capabilities}")

    def _validate_cluster_role_uniformity(self) -> None:
        """Verify role-SKU and run-wide uniformity before training shared cluster predictors."""
        if not self._cluster_configs or getattr(self, "_uniformity_report", None) is not None:
            return
        from frontier.types import ExecutionTimePredictorType

        expected_version = (
            self._vllm_spec.label
            if self._vllm_spec is not None
            else self._admission_policy.expected_vllm_version
        )
        role_specs: list[RoleSkuSpec] = []
        bound_inputs: list[RoleBoundInput] = []
        snapshot = getattr(self, "_admission_snapshot", None)
        policy = getattr(self, "_admission_policy", None)

        for cluster_type, cluster_config in self._cluster_configs.items():
            replica = getattr(cluster_config, "replica_config", None)
            if replica is None:
                continue
            comp_sku = replica.device
            net_sku = replica.network_device or replica.device
            role_specs.append(
                RoleSkuSpec(
                    cluster_type=cluster_type,
                    compute_sku=comp_sku,
                    network_sku=net_sku,
                )
            )
            pred_cfg = getattr(cluster_config, "execution_time_predictor_config", None)
            if (
                pred_cfg is None
                or getattr(pred_cfg, "enable_dummy_mode", False)
                or pred_cfg.get_type() == ExecutionTimePredictorType.ROOFLINE
            ):
                continue

            seen_paths: set[tuple[str, str]] = set()
            for mt in self._get_measurement_types_for_cluster(cluster_type, replica):
                files = self._resolve_measurement_input_files_for_config(
                    replica, pred_cfg, mt, cluster_type=cluster_type,
                )
                candidates = (
                    (files[0], "compute", "linear_op", comp_sku),
                    (files[1], "compute", ("attention", "dsa_attention", "dsv4_attention", "step5_attention"), comp_sku),
                    (files[2], "network", "collectives", net_sku),
                    (files[3], "network", "collectives", net_sku),
                    (files[4], "compute", "cpu_overhead", comp_sku),
                    (files[5], "compute", "moe", comp_sku),
                )
                for path, domain, fam, sku in candidates:
                    if not path or (domain, path) in seen_paths:
                        continue
                    seen_paths.add((domain, path))
                    admitted = snapshot.lookup(path) if snapshot is not None else None
                    if admitted is None:
                        present, found = has_admitted_or_present_input(
                            path,
                            policy=policy,
                            snapshot=snapshot,
                            producer_family=fam,
                            expected_vllm_version=expected_version,
                        )
                        admitted = found if present else None
                    if admitted is not None:
                        bound_inputs.append(
                            RoleBoundInput(
                                cluster_type=cluster_type,
                                domain=domain,
                                admitted=admitted,
                                expected_sku=sku,
                            )
                        )

            model_cfg = getattr(replica, "model_config", None)
            if model_cfg is not None and model_cfg.get_num_gdn_layers() > 0:
                gdn_path = substitute_input_path(
                    getattr(pred_cfg, "gdn_input_file", ""),
                    device=replica.device,
                    model=model_cfg.get_name(),
                    cluster_type=cluster_type,
                    vllm_spec=getattr(self, "_vllm_spec", None),
                )
                if gdn_path and ("compute", gdn_path) not in seen_paths:
                    admitted = snapshot.lookup(gdn_path) if snapshot is not None else None
                    if admitted is None:
                        present, found = has_admitted_or_present_input(
                            gdn_path,
                            policy=policy,
                            snapshot=snapshot,
                            producer_family="gdn_attention",
                            expected_vllm_version=expected_version,
                        )
                        admitted = found if present else None
                    if admitted is not None:
                        bound_inputs.append(
                            RoleBoundInput(
                                cluster_type=cluster_type,
                                domain="compute",
                                admitted=admitted,
                                expected_sku=comp_sku,
                            )
                        )

        if not bound_inputs and not role_specs:
            return
        report = validate_run_uniformity(
            bound_inputs,
            role_specs=role_specs,
            expected_vllm_version=expected_version,
        )
        self._uniformity_report = report
        if (
            snapshot is not None
            or getattr(self, "_has_explicit_admission_policy", False)
            or bound_inputs
        ):
            self._uniformity_digest = report.uniformity_digest

    def _check_step5_measurements(self) -> None:
        """Record each Step role's kernel-gap file checksum and require one evidence kind per measurement family."""
        for role, cluster in self._cluster_configs.items():
            replica = cluster.replica_config
            if resolve_runtime_attention_family(replica.model_config).family_id != STEP5_ATTENTION_FAMILY.family_id:
                continue
            path = self.get_training_file_paths(role)["kernel_gap_input_file"]
            present, admitted_gap = has_admitted_or_present_input(
                path,
                policy=getattr(self, "_admission_policy", None),
                snapshot=getattr(self, "_admission_snapshot", None),
                producer_family="kernel_gap",
            )
            if present and admitted_gap is not None:
                self._step5_kernel_gap_file_sha256[role] = (
                    os.path.abspath(path),
                    admitted_dataset_fingerprint(
                        path,
                        policy=getattr(self, "_admission_policy", None),
                        snapshot=getattr(self, "_admission_snapshot", None),
                        producer_family="kernel_gap",
                    ),
                )
            for method in self._get_measurement_types_for_cluster(role, replica):
                family = self._measurement_family_name(method)
                kinds = {
                    json.loads(model._frontier_measurement_identity)["evidence_kind"]
                    for model in self._models_view_for_family(family, role).values()
                }
                if len(kinds) != 1:
                    raise ValueError(f"Step {role}/{family} mixes evidence kinds: {sorted(kinds)}")

    def _check_all_dummy_mode(self) -> bool:
        """Check if all clusters are configured for dummy mode."""
        return all(
            cluster_config.execution_time_predictor_config.enable_dummy_mode
            for cluster_config in self._cluster_configs.values()
        )

    def _uses_two_stream_eager_pricing(
        self, cluster_config: ClusterConfig, *, cluster_type: ClusterType | None = None,
    ) -> bool:
        """Whether the cluster's predictor prices eager steps in two streams."""
        replica_config = cluster_config.replica_config
        execution_time_predictor_config = cluster_config.execution_time_predictor_config
        _, _, _, _, cpu_overhead_file, _ = self._resolve_measurement_input_files_for_config(
            replica_config,
            execution_time_predictor_config,
            self._event_measurement_type_for_replica(replica_config),
            cluster_type=cluster_type,
        )
        return uses_two_stream_eager_pricing(
            execution_time_predictor_config,
            cpu_overhead_file,
            sys_arch=global_vars.get_sys_arch(),
            replica_config=replica_config,
            admission_policy=getattr(self, "_admission_policy", None),
            admission_snapshot=getattr(self, "_admission_snapshot", None),
        )

    def _should_train_communication_models(self, cluster_config: ClusterConfig) -> bool:
        """Return whether shared-manager communication models should be trained."""
        cc_backend_config = getattr(cluster_config, "cc_backend_config", None)
        if cc_backend_config is None:
            return True
        return cc_backend_config.get_type() == CCBackendType.VIDUR

    def _analyze_cluster_requirements(self) -> Dict[str, Any]:
        """
        Analyze all cluster configurations to determine the union of required prediction models and capabilities.
        """
        capabilities = {
            'requires_attention': False,
            'requires_moe': False,
            'requires_pipeline_parallel': False,
            'requires_tensor_parallel': False,
            'requires_expert_parallel': False,
            'attn_tensor_parallel_sizes': set(),
            'moe_tensor_parallel_sizes': set(),
            'moe_expert_parallel_sizes': set(),
            'pipeline_stages': set(),
            'devices': set(),
            'network_devices': set(),
            'models': set(),
            'block_sizes': set(),
            'replica_scheduler_providers': set(),
        }
        
        for cluster_type, cluster_config in self._cluster_configs.items():
            replica_config = cluster_config.replica_config
            replica_scheduler_config = self._scheduler_config_for_cluster(cluster_type)
            
            # Determine what capabilities each cluster needs
            if cluster_type in [ClusterType.PREFILL, ClusterType.DECODE_ATTN, ClusterType.MONOLITHIC]:
                capabilities['requires_attention'] = True
                capabilities['attn_tensor_parallel_sizes'].add(replica_config.attn_tensor_parallel_size)
                
            if cluster_type in [ClusterType.PREFILL, ClusterType.DECODE_FFN, ClusterType.MONOLITHIC]:
                # Check if model is MoE based on model_config, NOT parallelism settings
                model_is_moe = (
                    replica_config.model_config is not None
                    and replica_config.model_config.is_moe
                )
                if model_is_moe:
                    capabilities['requires_moe'] = True
                    # Expert parallelism is enabled if moe_expert_parallel_size > 1
                    if replica_config.moe_expert_parallel_size > 1:
                        capabilities['requires_expert_parallel'] = True
                    capabilities['moe_tensor_parallel_sizes'].add(replica_config.moe_tensor_parallel_size)
                    capabilities['moe_expert_parallel_sizes'].add(replica_config.moe_expert_parallel_size)
                    
            if replica_config.num_pipeline_stages > 1:
                capabilities['requires_pipeline_parallel'] = True
                capabilities['pipeline_stages'].add(replica_config.num_pipeline_stages)
                
            if replica_config.attn_tensor_parallel_size > 1 or replica_config.moe_tensor_parallel_size > 1:
                capabilities['requires_tensor_parallel'] = True
                 
            capabilities['devices'].add(replica_config.device)
            capabilities['network_devices'].add(replica_config.network_device)
            capabilities['models'].add(replica_config.model_name)
            capabilities['block_sizes'].add(replica_scheduler_config.block_size)
            capabilities['replica_scheduler_providers'].add(str(replica_scheduler_config.get_type()))
        
        return capabilities

    @staticmethod

    def _measurement_family_name(measurement_type: MeasurementType) -> str:
        if measurement_type == MeasurementType.CUDA_EVENT:
            return "eager"
        if measurement_type == MeasurementType.DEVICE_EVENT:
            return "device_event"
        if measurement_type == MeasurementType.KERNEL_ONLY:
            return "kernel_only"
        raise ValueError(f"Unsupported measurement_type={measurement_type!r}")

    @staticmethod

    def _event_measurement_type_for_replica(replica_config) -> MeasurementType:
        """Select an event family from the configured device metadata only."""

        return resolve_event_measurement_type(replica_config)

    def _set_active_measurement_type(self, measurement_type: MeasurementType) -> None:
        self._active_measurement_type = measurement_type

    @staticmethod

    def _is_kernel_only_measurement_enabled_for_cluster(
        cluster_type: ClusterType,
    ) -> bool:
        if global_vars.get_sys_arch() == "pd-af-disaggregation":
            return cluster_type in (
                ClusterType.DECODE,
                ClusterType.DECODE_ATTN,
                ClusterType.DECODE_FFN,
                ClusterType.MONOLITHIC,
            )

        decode_cuda_graph_mode = str(global_vars.get_decode_cuda_graph_mode()).lower()
        use_cuda_graph = bool(global_vars.get_use_cuda_graph())

        if cluster_type == ClusterType.PREFILL:
            return False
        if cluster_type in (ClusterType.MONOLITHIC, ClusterType.DECODE):
            return decode_cuda_graph_mode != "none"
        if cluster_type in (ClusterType.DECODE_ATTN, ClusterType.DECODE_FFN):
            return use_cuda_graph
        raise ValueError(f"Unsupported cluster_type={cluster_type!r}")

    def _scheduler_config_for_cluster(self, role):
        from frontier.config.replica_scheduler_config import resolve_replica_scheduler_config

        return resolve_replica_scheduler_config(self._cluster_configs[role], role)

    def _forward_families(self, role, replica):
        cluster = getattr(self, "_cluster_configs", {}).get(role)
        if getattr(cluster, "replica_scheduler_config", None) is None:
            return None
        return forward_families(
            role,
            replica,
            self._scheduler_config_for_cluster(role),
            self._event_measurement_type_for_replica(replica),
            role in self._two_stream_eager_clusters,
            vllm_spec=getattr(self, "_vllm_spec", None),
        )

    def _get_measurement_types_for_cluster(
        self, cluster_type: ClusterType, replica_config
    ) -> List[MeasurementType]:
        families = self._forward_families(cluster_type, replica_config)
        if families:
            return list(families.all)
        compute, attention = self.get_training_measurement_types_for_cluster(cluster_type, replica_config)
        return list(dict.fromkeys((*compute, *attention)))

    def get_training_measurement_types_for_cluster(
        self, cluster_type: ClusterType, replica_config,
    ) -> Tuple[List[MeasurementType], List[MeasurementType]]:
        """Compute and attention families consumed by this cluster's trainers."""
        families = self._forward_families(cluster_type, replica_config)
        if families:
            return list(families.compute), list(families.attention)
        special = dsv4_measurement_type(replica_config.model_config)
        if special is not None:
            return [special], [special]
        compute = self._get_compute_measurement_types_for_cluster(cluster_type, replica_config)
        if resolve_runtime_attention_family(replica_config.model_config).family_id != STEP5_ATTENTION_FAMILY.family_id:
            return compute, compute
        from frontier.execution_time_predictor.step5_cost import step5_measurements_for_role

        attention = step5_measurements_for_role(
            cluster_type, str(global_vars.get_decode_cuda_graph_mode()).lower(),
        )
        return compute, attention

    def _get_compute_measurement_types_for_cluster(
        self, cluster_type: ClusterType, replica_config,
    ) -> List[MeasurementType]:
        event_measurement = self._event_measurement_type_for_replica(replica_config)
        if global_vars.get_sys_arch() == "pd-af-disaggregation":
            if cluster_type == ClusterType.PREFILL:
                return [event_measurement]
            if cluster_type == ClusterType.DECODE_ATTN:
                return [event_measurement, MeasurementType.KERNEL_ONLY]
            if cluster_type in (ClusterType.DECODE, ClusterType.DECODE_FFN):
                return [MeasurementType.KERNEL_ONLY]
            if cluster_type == ClusterType.MONOLITHIC:
                return [event_measurement, MeasurementType.KERNEL_ONLY]
            raise ValueError(f"Unsupported cluster_type={cluster_type!r}")

        eager_step_families = [event_measurement]
        if cluster_type in self._two_stream_eager_clusters:
            # Two-stream eager pricing takes eager steps' device stream from
            # kernel-only operator tables.
            eager_step_families.append(MeasurementType.KERNEL_ONLY)
        if cluster_type == ClusterType.PREFILL:
            if (
                resolve_runtime_attention_family(replica_config.model_config).family_id
                == STEP5_ATTENTION_FAMILY.family_id
                and not self._cluster_configs[cluster_type].execution_time_predictor_config.enable_dummy_mode
                and str(global_vars.get_decode_cuda_graph_mode()).lower() != "none"
                and MeasurementType.KERNEL_ONLY not in eager_step_families
            ):
                eager_step_families.append(MeasurementType.KERNEL_ONLY)
            return eager_step_families
        if cluster_type in (
            ClusterType.DECODE,
            ClusterType.DECODE_ATTN,
            ClusterType.DECODE_FFN,
        ):
            if self._is_kernel_only_measurement_enabled_for_cluster(cluster_type):
                return [MeasurementType.KERNEL_ONLY]
            return eager_step_families
        if cluster_type == ClusterType.MONOLITHIC:
            if self._is_kernel_only_measurement_enabled_for_cluster(cluster_type):
                return [event_measurement, MeasurementType.KERNEL_ONLY]
            return eager_step_families
        raise ValueError(f"Unsupported cluster_type={cluster_type!r}")

    def _resolve_measurement_input_files_for_config(
        self, replica_config, execution_time_predictor_config, measurement_type: MeasurementType,
        *, cluster_type: ClusterType | None = None,
    ) -> Tuple[str, str, str, str, str, str]:
        paths = resolve_measurement_input_paths(
            execution_time_predictor_config,
            measurement_type,
            device=replica_config.device,
            model=replica_config.model_config.get_name(),
            network_device=replica_config.network_device,
            cluster_type=cluster_type,
            vllm_spec=getattr(self, "_vllm_spec", None),
        )
        return (
            paths.compute,
            paths.attention,
            paths.all_reduce,
            paths.send_recv,
            paths.cpu_overhead,
            paths.moe,
        )

    def _get_input_files_for_config(
        self, replica_config, execution_time_predictor_config, *, cluster_type: ClusterType | None = None,
    ) -> Tuple[str, str, str, str, str, str]:
        """
        Get input file paths for a given configuration.

        Returns tuple of: (linear_op_file, atten_file, all_reduce_file, send_recv_file, cpu_overhead_file, moe_file)
        """
        measurement_type = getattr(
            self, "_active_measurement_type", MeasurementType.CUDA_EVENT
        )
        return self._resolve_measurement_input_files_for_config(
            replica_config,
            execution_time_predictor_config,
            measurement_type,
            cluster_type=cluster_type,
        )

    @staticmethod
    def _create_estimator_and_params(execution_time_predictor_config):
        """
        Create estimator and grid search params based on predictor config type.
        """
        from frontier.types import ExecutionTimePredictorType
        
        if execution_time_predictor_config.get_type() == ExecutionTimePredictorType.RANDOM_FORREST:
            from sklearn.ensemble import RandomForestRegressor
            # Fix the predictor seed so model selection is independent of the
            # process-global RNG stream and training order.
            estimator = RandomForestRegressor(random_state=0)
            grid_search_params = {
                "n_estimators": execution_time_predictor_config.num_estimators,
                "max_depth": execution_time_predictor_config.max_depth,
                "min_samples_split": execution_time_predictor_config.min_samples_split,
            }
        elif execution_time_predictor_config.get_type() == ExecutionTimePredictorType.LINEAR_REGRESSION:
            from sklearn.linear_model import LinearRegression
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import PolynomialFeatures
            estimator = make_pipeline(PolynomialFeatures(), LinearRegression())
            grid_search_params = {
                "polynomialfeatures__degree": execution_time_predictor_config.polynomial_degree,
                "polynomialfeatures__include_bias": execution_time_predictor_config.polynomial_include_bias,
                "polynomialfeatures__interaction_only": execution_time_predictor_config.polynomial_interaction_only,
                "linearregression__fit_intercept": execution_time_predictor_config.fit_intercept,
            }
        else:
            raise ValueError(f"Unsupported predictor type: {execution_time_predictor_config.get_type()}")
            
        return estimator, grid_search_params

    @staticmethod

    def mean_absolute_percentage_error(y_true: np.array, y_pred: np.array) -> float:
        y_true, y_pred = np.array(y_true), np.array(y_pred)
        zero_true_mask = y_true == 0
        non_zero_true_mask = ~zero_true_mask

        error = np.zeros_like(y_true, dtype=float)
        error[non_zero_true_mask] = (
            np.abs((y_true[non_zero_true_mask] - y_pred[non_zero_true_mask]) / y_true[non_zero_true_mask]) * 100
        )
        error[zero_true_mask] = np.where(y_pred[zero_true_mask] == 0, 0, 100)

        return np.mean(error)

    @classmethod
    def _get_scorer(cls) -> Any:
        return make_scorer(cls.mean_absolute_percentage_error, greater_is_better=False)

    def _train_all_required_models(self) -> Dict[str, BaseEstimator]:
        """Train all prediction models required by cluster configurations."""
        combined_models: Dict[str, BaseEstimator] = {}
        trained_model_signatures = set()

        logger.info("=== ExecutionTimePredictionModelManager Training Summary ===")
        logger.info(f"Total clusters to process: {len(self._cluster_configs)}")

        for cluster_type, cluster_config in self._cluster_configs.items():
            with self._cluster_training_scope(cluster_type):
                replica_config = cluster_config.replica_config
                execution_time_predictor_config = cluster_config.execution_time_predictor_config
                replica_scheduler_config = self._scheduler_config_for_cluster(cluster_type)
                model_config = replica_config.model_config
                is_moe_model = model_config.is_moe

                logger.info(f"\n--- Processing Cluster: {cluster_type} ---")
                logger.info(f"Device: {replica_config.device}")
                logger.info(f"Model: {replica_config.model_name}")
                logger.info(f"Attention TP Size: {replica_config.attn_tensor_parallel_size}")
                logger.info(f"MoE TP Size: {replica_config.moe_tensor_parallel_size}")
                logger.info(f"Pipeline Stages: {replica_config.num_pipeline_stages}")
                logger.info(f"Network Device: {replica_config.network_device}")
                logger.info(f"Block Size: {replica_scheduler_config.block_size}")
                logger.info(f"Is MoE Model: {is_moe_model}")
                self._kernel_gap_input_file = self.get_training_file_paths(cluster_type)[
                    "kernel_gap_input_file"
                ]
                self._kernel_gap_ms = load_kernel_gap_ms(
                    execution_time_predictor_config,
                    self._kernel_gap_input_file,
                    replica_config,
                    sys_arch=global_vars.get_sys_arch(),
                    admission_policy=getattr(self, "_admission_policy", None),
                    admission_snapshot=getattr(self, "_admission_snapshot", None),
                )
                generic_types, attention_types = self.get_training_measurement_types_for_cluster(
                    cluster_type, replica_config,
                )
                families = self._forward_families(cluster_type, replica_config)
                is_step5 = resolve_runtime_attention_family(model_config).family_id == STEP5_ATTENTION_FAMILY.family_id

                for measurement_type in self._get_measurement_types_for_cluster(
                    cluster_type, replica_config
                ):
                    self._set_active_measurement_type(measurement_type)
                    self._load_gdn_predictor_for_cluster(
                        cluster_type,
                        replica_config,
                        execution_time_predictor_config,
                        measurement_type,
                    )
                    family_name = self._measurement_family_name(measurement_type)
                    input_files = self._resolve_measurement_input_files_for_config(
                        replica_config, execution_time_predictor_config, measurement_type,
                        cluster_type=cluster_type,
                    )
                    linear_ops_file, attn_file, all_reduce_file, send_recv_file, cpu_overhead_file, moe_file = input_files

                    logger.info("  Family: %s", family_name)
                    logger.info(f"  - Linear Ops: {linear_ops_file} {'OK' if os.path.exists(linear_ops_file) else 'MISSING'}")
                    logger.info(f"  - MoE: {moe_file} {'OK' if os.path.exists(moe_file) else 'MISSING'}")
                    logger.info(f"  - Attention: {attn_file} {'OK' if os.path.exists(attn_file) else 'MISSING'}")
                    logger.info(f"  - All-Reduce: {all_reduce_file} {'OK' if os.path.exists(all_reduce_file) else 'MISSING'}")
                    logger.info(f"  - Send-Recv: {send_recv_file} {'OK' if os.path.exists(send_recv_file) else 'MISSING'}")
                    logger.info(f"  - CPU Overhead: {cpu_overhead_file} {'OK' if os.path.exists(cpu_overhead_file) else 'MISSING'}")

                    if dsv4_measurement_type(model_config) is not None:
                        family_models = train_dsv4_for_manager(
                            self, cluster_type, cluster_config, linear_ops_file, attn_file, moe_file,
                        )
                        for model_name, model in family_models.items():
                            combined_models[f"{family_name}:{model_name}"] = model
                        continue

                    family_models: Dict[str, BaseEstimator] = {}
                    train_generic = measurement_type in generic_types
                    if train_generic and is_step5 and cluster_type != ClusterType.DECODE_FFN:
                        family_models.update(self._train_step5_input_layernorm_for_cluster(
                            cluster_type, replica_config, execution_time_predictor_config,
                            linear_ops_file, trained_model_signatures,
                        ))

                    if (
                        measurement_type in attention_types and cluster_type
                        in [
                            ClusterType.PREFILL,
                            ClusterType.DECODE_ATTN,
                            ClusterType.DECODE,
                            ClusterType.MONOLITHIC,
                        ]
                    ):
                        attention_models = self._train_attn_models_for_cluster(
                            cluster_type,
                            replica_config,
                            execution_time_predictor_config,
                            replica_scheduler_config,
                            linear_ops_file if train_generic or is_step5 else None,
                            attn_file,
                            trained_model_signatures=trained_model_signatures,
                        )
                        family_models.update(attention_models)

                    if train_generic and cluster_type in [ClusterType.PREFILL, ClusterType.DECODE_FFN, ClusterType.DECODE, ClusterType.MONOLITHIC]:
                        ffn_models = self._train_ffn_models_for_cluster(
                            cluster_type,
                            replica_config,
                            execution_time_predictor_config,
                            linear_ops_file,
                            moe_file,
                            is_moe_model=is_moe_model,
                            trained_model_signatures=trained_model_signatures,
                        )
                        family_models.update(ffn_models)

                    if train_generic:
                        residual_models = self._train_residual_models_for_cluster(
                            cluster_type,
                            replica_config,
                            execution_time_predictor_config,
                            linear_ops_file,
                            trained_model_signatures=trained_model_signatures,
                        )
                        family_models.update(residual_models)

                    should_train_comm_models = train_generic and self._should_train_communication_models(cluster_config)
                    if should_train_comm_models:
                        if replica_config.num_pipeline_stages > 1:
                            pipeline_models = self._train_pipeline_parallel_models_for_cluster(
                                cluster_type,
                                replica_config,
                                execution_time_predictor_config,
                                trained_model_signatures=trained_model_signatures,
                            )
                            family_models.update(pipeline_models)

                        if cluster_type in [ClusterType.PREFILL, ClusterType.DECODE_ATTN, ClusterType.DECODE, ClusterType.MONOLITHIC] and replica_config.attn_tensor_parallel_size > 1:
                            tensor_parallel_models = self._train_tensor_parallel_models_for_cluster(
                                cluster_type,
                                replica_config,
                                execution_time_predictor_config,
                                use_attn_tp=True,
                                trained_model_signatures=trained_model_signatures,
                            )
                            family_models.update(tensor_parallel_models)
                        elif cluster_type == ClusterType.DECODE_FFN and replica_config.moe_tensor_parallel_size > 1:
                            tensor_parallel_models = self._train_tensor_parallel_models_for_cluster(
                                cluster_type,
                                replica_config,
                                execution_time_predictor_config,
                                use_attn_tp=False,
                                trained_model_signatures=trained_model_signatures,
                            )
                            family_models.update(tensor_parallel_models)
                    elif train_generic:
                        logger.info(
                            "Skipping shared-manager communication model training for %s because cc_backend=%s provides runtime communication prediction.",
                            cluster_type,
                            cluster_config.cc_backend_config.get_name(),
                        )

                    if (measurement_type in families.cpu if families else train_generic):
                        cpu_overhead_models = self._train_cpu_overhead_models_for_cluster(
                            cluster_type,
                            replica_config,
                            execution_time_predictor_config,
                            trained_model_signatures=trained_model_signatures,
                        )
                        family_models.update(cpu_overhead_models)

                    for model_name, model in family_models.items():
                        combined_models[f"{family_name}:{model_name}"] = model

        logger.info(
            "Trained %d family-scoped models in total across all clusters", len(combined_models)
        )
        return combined_models

    def _load_gdn_predictor_for_cluster(
        self,
        cluster_type: ClusterType,
        replica_config: Any,
        execution_time_predictor_config: Any,
        measurement_type: MeasurementType,
    ) -> None:
        """Load pre-trained GDN artifacts for a hybrid model cluster.

        GDN fitting remains an explicit ``frontier.training.cli gdn`` action;
        simulator initialization only loads the resulting manifest/artifacts.
        """

        model_config = replica_config.model_config
        if model_config.get_num_gdn_layers() <= 0:
            return
        from frontier.execution_time_predictor.gdn_predictor import GDNPredictor

        gdn_file = substitute_input_path(
            execution_time_predictor_config.gdn_input_file,
            device=replica_config.device,
            model=model_config.get_name(),
            cluster_type=cluster_type,
            vllm_spec=(
                getattr(self, "_vllm_spec", None)
                or getattr(execution_time_predictor_config, "_vllm_spec", None)
            ),
        )
        present, _ = has_admitted_or_present_input(
            gdn_file,
            policy=getattr(self, "_admission_policy", None),
            snapshot=getattr(self, "_admission_snapshot", None),
            producer_family="gdn_attention",
        )
        if not present:
            raise FileNotFoundError(
                "Hybrid GDN configuration requires a standard gdn.csv input; "
                f"file does not exist: {gdn_file}"
            )
        predictor = GDNPredictor.from_directory(
            self._cache_dir,
            model_config=model_config,
            device=replica_config.device,
            tensor_parallel_size=replica_config.attn_tensor_parallel_size,
            measurement_type=measurement_type,
            dataset_path=gdn_file,
            admission_policy=getattr(self, "_admission_policy", None),
            admission_snapshot=getattr(self, "_admission_snapshot", None),
        )
        existing = self._gdn_predictors.get(cluster_type)
        if existing is not None and existing.identity != predictor.identity:
            raise ValueError(
                "Hybrid GDN cluster requests incompatible model identities: "
                f"cluster={cluster_type}, existing={existing.identity}, "
                f"new={predictor.identity}"
            )
        self._gdn_predictors[cluster_type] = predictor

    def get_gdn_predictor(self, cluster_type: ClusterType) -> Any | None:
        """Return the loaded GDN predictor for one cluster, if configured."""

        return self._gdn_predictors.get(cluster_type)

    def get_models(self) -> Dict[str, Dict[str, BaseEstimator]]:
        """Return the trained models grouped by measurement family."""
        if self._all_dummy_mode:
            logger.debug("Returning empty models dict for dummy mode")
            return {"eager": {}, "kernel_only": {}}
        models = {
            "eager": self._models_view_for_family("eager"),
            "kernel_only": self._models_view_for_family("kernel_only"),
        }
        device_event_models = self._models_view_for_family("device_event")
        if device_event_models:
            models["device_event"] = device_event_models
        return models

    def get_models_for_cluster(self, cluster_type: ClusterType) -> Dict[str, Dict[str, BaseEstimator]]:
        """Return a cluster-specific view of trained models grouped by measurement family."""
        if self._all_dummy_mode:
            return {"eager": {}, "kernel_only": {}}

        if cluster_type in self._step5_kernel_gap_file_sha256:
            path, sha256 = self._step5_kernel_gap_file_sha256[cluster_type]
            if (
                admitted_dataset_fingerprint(
                    path,
                    policy=getattr(self, "_admission_policy", None),
                    snapshot=getattr(self, "_admission_snapshot", None),
                    producer_family="kernel_gap",
                )
                != sha256
            ):
                raise ValueError(f"Step {cluster_type} kernel-gap file changed after its models were trained: {path}")
        replica_config = self._cluster_configs[cluster_type].replica_config
        measurement_types = self._get_measurement_types_for_cluster(cluster_type, replica_config)
        models = {}
        for measurement_type in dict.fromkeys((
            self._event_measurement_type_for_replica(replica_config),
            MeasurementType.KERNEL_ONLY,
            *measurement_types,
        )):
            family_name = self._measurement_family_name(measurement_type)
            models[family_name] = (
                self._models_view_for_family(family_name, cluster_type)
                if measurement_type in measurement_types
                else {}
            )
        return models

    def get_training_file_paths(self, cluster_type: ClusterType) -> Dict[str, str]:
        """Get the resolved profiling file paths for a specific cluster type."""
        if cluster_type not in self._cluster_configs:
            return {}

        cluster_config = self._cluster_configs[cluster_type]
        replica_config = cluster_config.replica_config
        execution_time_predictor_config = cluster_config.execution_time_predictor_config

        return resolve_training_file_paths(
            execution_time_predictor_config,
            device=replica_config.device,
            model=replica_config.model_config.get_name(),
            network_device=replica_config.network_device,
            cluster_type=cluster_type,
            vllm_spec=getattr(self, "_vllm_spec", None),
        )
