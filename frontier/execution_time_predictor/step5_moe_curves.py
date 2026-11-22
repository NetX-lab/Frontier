"""Step operator-curve selection and ordinary measured communication pricing."""

import json

from frontier.config import global_vars
from frontier.config.graph_policy import graph_policy
from frontier.entities.time_components import CommunicationOperatorTimes, MoEOperatorTimes
from frontier.execution_time_predictor.prediction_model_registry import PredictionModelRegistry
from frontier.execution_time_predictor.step5_cost import step5_layer_metadata, step5_operator_binding
from frontier.execution_time_predictor.step5_moe_pricing import step5_moe_role_bound
from frontier.moe_gating_runtime import get_moe_gating_prediction_model_name
from frontier.moe_load_imbalance import moe_prediction_coverage, moe_source_local_features
from frontier.moe_routing_policy import validate_position_routing_scope
from frontier.operators.families import get_comm_operator, get_moe_profiling_operators
from frontier.profiling.collectives.vllm_forward_collectives import DTYPE_BYTES, step5_dispatch_row
from frontier.profiling.moe.routed_layer_groups import resolve_routed_layer_groups
from frontier.types import CCBackendType, MeasurementType


class Step5MoEOperatorCurves:
    """Bind each role after shared training; retain legacy exact-point ownership."""

    def _step5_native_expert_models(self, family, group):
        metadata = step5_layer_metadata(self, group.layer_ids[0])
        precision, identity = step5_operator_binding(self, metadata, "moe_grouped_gemm")
        selected = []
        models = self._model_manager._models_view_for_family(
            family, self._cluster_type, model_name="moe_grouped_gemm")
        for model in models.values():
            measured = PredictionModelRegistry._measurement_identity(model)
            binding = PredictionModelRegistry._native_measurement_binding(measured)
            if binding is None:
                continue
            facts = binding["selected_native_metadata"]
            coverage = moe_prediction_coverage(facts.get("moe_prediction_coverage"))
            if (facts["moe_layer_ids"] != group.row_metadata()["moe_layer_ids"]
                    or model._frontier_layer_cache_identity != identity
                    or measured["operator_precision"] != precision.name
                    or step5_moe_role_bound(binding["native_context"], coverage.name,
                        MeasurementType.from_string(measured["measurement_type"]))
                    and facts["prediction_cluster_type"] != str(self._cluster_type)):
                continue
            selected.append((model, binding, coverage))
        return selected

    def _initialize_step5_moe_coverage(self):
        if self._enable_dummy_mode or self._model_manager is None:
            validate_position_routing_scope(self._replica_config, self._cluster_type)
            if self._model_manager is not None and self._cc_backend is not None:
                self._cc_backend.bind_collective_profile_inputs(self._model_manager.collective_profile_inputs)
            return
        self._step5_moe_coverages = {}
        groups = resolve_routed_layer_groups(self._model_config)
        for method in (self._event_measurement_type_for_replica(), MeasurementType.KERNEL_ONLY):
            if not self._should_enable_compute_measurement_family(method):
                continue
            family = self._measurement_family_name(method)
            contracts = set()
            for group in groups:
                candidates = self._step5_native_expert_models(family, group)
                if not candidates:
                    raise ValueError(f"Step {self._cluster_type}/{family}/{group.layer_range} lacks MoE coverage")
                for model, binding, coverage in candidates:
                    contracts.add(coverage.name)
                    if coverage.uses_count_domain:
                        self._validate_step5_curve_dispatch(model, binding)
                        self._validate_step5_curve_source_models(family, group, binding)
            if len(contracts) != 1:
                raise ValueError("Step role/family mixes incompatible MoE prediction coverage")
            coverage = moe_prediction_coverage(contracts.pop())
            validate_position_routing_scope(self._replica_config, self._cluster_type,
                prediction_coverage=coverage.name)
            self._step5_moe_coverages[family] = coverage
        if any(not coverage.uses_count_domain for coverage in self._step5_moe_coverages.values()):
            self._cc_backend.bind_collective_profile_inputs(self._model_manager.collective_profile_inputs)

    def _validate_step5_curve_source_models(self, family, group, binding):
        """A gathered binding must own every applicable source operator as well."""
        metadata = step5_layer_metadata(self, group.layer_ids[0])
        for op in get_moe_profiling_operators(binding["native_context"]):
            if not op.ep_agnostic:
                continue
            precision, identity = step5_operator_binding(self, metadata, op.name,
                context=binding["native_context"])
            model = self._model_manager._get_family_model(family, op.name,
                precision_key=precision.name, requested_identity=identity, native_binding=binding)
            if model is None or not hasattr(model, "_frontier_moe_curve_support"):
                raise ValueError(f"Step curve binding lacks paired source operator {op.name}")

    def _validate_step5_curve_dispatch(self, model, binding):
        """Check observed invariant layouts against D31's measured DP payload."""
        replica, context = self._replica_config, binding["native_context"]
        if (self._cc_backend is None or self._cc_backend.config.get_type() != CCBackendType.MEASURED
                or replica.moe_all2all_backend != "allgather_reducescatter"):
            raise ValueError("Step operator_curves require measured allgather_reducescatter communication")
        measured = PredictionModelRegistry._measurement_identity(model)
        fp8 = measured["operator_precision"] == "FP8"
        block = self._model_config.quantization_config.weight_block_size[1] if fp8 else None
        columns, dtypes = step5_dispatch_row(
            self._model_config.embedding_dim,
            replica.router_topk,
            self._model_config.torch_dtype,
            block,
            self._model_config.get_model_architecture_profile(),
        )
        if context["defer_input_quant"] or context["quant_dtype"] != (dtypes[0] if fp8 else None):
            raise ValueError("Step curve input quantization differs from measured dispatch")
        tensors = [dict(name=name, dtype=dtype, element_size=DTYPE_BYTES[dtype], columns=width,
                        row_stride=width) for name, width, dtype in zip(
                            ("activation", "weights", "ids", "scales"), columns, dtypes)]
        output = [dict(name="output", dtype=self._model_config.torch_dtype,
            element_size=DTYPE_BYTES[self._model_config.torch_dtype],
            columns=columns[0], row_stride=columns[0])]
        contexts = {row["native_context"] for row in model._frontier_moe_physical_rows}
        for raw in contexts:
            observed = json.loads(raw)
            if observed["collective_tensors"] != {"dispatch": tensors, "output": output}:
                raise ValueError("Step curve IDs/weights/activation/scales differ from measured dispatch")
            for name in ("activation_layout", "source_activation_layout", "scale_layout", "source_scale_layout"):
                scale = "scale" in name
                layout = observed[name]
                if scale and not fp8:
                    if layout is not None:
                        raise ValueError("Step BF16 dispatch unexpectedly includes scales")
                    continue
                tensor = tensors[-1] if scale else tensors[0]
                if (layout["shape"][1:] != [tensor["columns"]]
                        or layout["stride"] != [tensor["columns"], 1]
                        or layout["dtype"] != tensor["dtype"]
                        or layout["element_size"] != tensor["element_size"]):
                    raise ValueError("Step curve layout differs from measured dispatch")
        row_bytes = sum(width * DTYPE_BYTES[dtype] for width, dtype in zip(columns, dtypes))
        policy = graph_policy(global_vars.get_decode_cuda_graph_mode())
        modes = {False, policy.uniform_decode == "FULL"}
        keys = {tuple(curve["key"]) for curve in self._cc_backend.describe_curves()}
        for operation, width in (("all_gatherv", row_bytes),
                                 ("reduce_scatterv", self._model_config.embedding_dim * DTYPE_BYTES[self._model_config.torch_dtype])):
            for mode in modes:
                if not any(key[:5] == (operation, "dp", replica.attn_dp, width, mode) for key in keys):
                    raise ValueError("Step curve lacks measured DP topology/layout/graph-mode coverage")

    def _step5_curve_operator_times(self, batch, lane):
        source = lane.routing_source
        shape = getattr(batch, "dp_forward_shape", None)
        if shape is None or tuple(shape.num_tokens_across_dp) != tuple(s.physical_rows for s in source.source_lanes):
            raise ValueError("Step curve DP forward rows differ from the immutable source")
        local = source.source_lanes[lane.ep_id // self._replica_config.attn_tensor_parallel_size]
        if bool(shape.cuda_graph) != (local.graph_mode == "FULL"):
            raise ValueError("Step curve DP graph mode differs from the immutable source")
        family = self._measurement_family_name(self._active_measurement_type)
        group = self._step5_routed_layer_group(self._step5_layer_metadata.attention_spec.global_layer_id)
        selected = [(model, binding) for model, binding, coverage in self._step5_native_expert_models(family, group)
            if coverage.uses_count_domain
            and binding["selected_native_metadata"]["gathered_physical_rows"] == source.gathered_physical_rows]
        if len(selected) != 1:
            raise ValueError("Step expert curve requires one unique measured native binding at this width")
        model, binding = selected[0]
        context = binding["native_context"]
        features = self._build_grouped_gemm_features(lane, native_context=context, native_binding=binding)
        times = {}
        for op in get_moe_profiling_operators(context):
            query = moe_source_local_features(op.name, physical_rows=local.physical_rows,
                live_rows=local.live_rows) if op.ep_agnostic else features
            if op.ep_agnostic:
                query["live_routing_token_count"] = local.live_rows
            name = (get_moe_gating_prediction_model_name(op.name, requested_context=local.gating_runtime_context)
                    if op.precision_name() == "moe_gating" else op.name)
            times[op.name] = self._predict_step5_ffn_operator(name, query,
                context=context, native_binding=binding, gathered_width=source.gathered_physical_rows,
                ordered_counts=lane.local_token_counts, all_dummy=source.live_rows == 0)
        dp_times = self._predict_dp_dispatch_combine_times(batch)
        communication = {"step5_moe_" + phase: dp_times["expert_parallel_alltoall_" + phase]
                         for phase in ("dispatch", "combine")}
        communication["moe_tensor_parallel_allreduce"] = self._predict_comm_operator(
            get_comm_operator("mlp_tensor_parallel_allreduce"), batch)
        if self._model_config.supports_share_expert():
            communication["share_expert_tensor_parallel_allreduce"] = self._predict_comm_operator(
                get_comm_operator("share_expert_tensor_parallel_allreduce"), batch)
        return MoEOperatorTimes(times), CommunicationOperatorTimes(communication)
