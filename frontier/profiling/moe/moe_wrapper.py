"""
MoE profiling wrapper.

This module wraps MoE operations for profiling, following the same pattern as the linear-op wrapper.
"""

import hashlib
import operator
import os
import math
import json
from collections.abc import Mapping
from typing import List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from frontier.profiling.common.cuda_timer import CudaTimer
from frontier.profiling.common.l2_cache import l2_cache_eviction
from frontier.config import PrecisionType
from frontier.profiling.common.model_config import ModelConfig
from frontier.profiling.common.timer_stats_store import TimerStatsStore
from frontier.profiling.common.utils import (
    configure_quantization_manager_for_model_name,
    get_operation_precision,
)
from frontier.moe_ep_workload import (
    materialize_balanced_ep_workload,
    materialize_balanced_rank_classes,
)
from frontier.profiling.moe.moe_profile_identity import balanced_routing_columns
from frontier.profiling.moe.moe_rank_plan import CLASS_COLUMNS
from frontier.profiling.moe.route_sweep import expert_ids, route_identity
from frontier.operator_work.grouped_gemm import BLOCK_SIZE_M_COLUMN, LOCAL_PADDED_ROWS_COLUMN, num_tokens_post_padded
from frontier.model_architectures import LayerKind, ResolvedLayerContract
from frontier.operators.families import MOE_FAMILY
from frontier.profiling.moe.moe_impl import (
    MoEGatingNetwork,
    MoETokenShuffler,
    MoEGroupedGEMM,
    SigmoidBiasGatingNetwork,
    get_routing_runtime_metadata,
    get_routing_id_dtype,
)
from frontier.profiling.moe.moe_vllm_kernel import (
    KERNEL_IDENTITY_COLUMNS,
    validate_moe_quantization_mode,
    validate_mxfp4_runtime,
)
from frontier.profiling.moe.runners import get_active_moe_runner
from frontier.profiling.vllm_adapters import bind_vllm_op_adapter
from frontier.profiling.moe.routed_layer_groups import (
    SILU_ACTIVATION,
    RoutedLayerGroup,
)
from frontier.profiling.common.profile_method import ProfileMethod, normalize_profile_method
from frontier.profiling.common.trace.record_function_tracer import RecordFunctionTracer
from frontier.profiling.common.worker_attestation import (
    attest_worker_runtime,
    detect_platform,
    resolve_worker_instrumentation,
)
from frontier.moe_gating_runtime import (
    DEFAULT_MOE_GATING_RUNTIME_CONTEXT,
    PREFILL_HOT_MOE_GATING_RUNTIME_CONTEXT,
    PREFILL_HOT_MOE_GATING_PREFIX_REPEATS,
    get_moe_gating_runtime_context_metadata,
)

WARMUP_STEPS = 2
ACTIVE_STEPS = 20


# The weight source decides which vLLM MXFP4 engine runs the experts, and
# ``validate_mxfp4_runtime`` admits each source only on its platform: AITER on
# ROCm for online quantization, MARLIN on CUDA for checkpoint-stored experts.
MXFP4_ENGINE = {"online": "aiter", "checkpoint": "marlin"}


def resolve_grouped_gemm_backend(
    *, use_vllm_kernel: bool, mxfp4_weight_source: Optional[str]
) -> str:
    """Resolve the explicit standard grouped-GEMM implementation label.

    ``mxfp4_weight_source`` is ``None`` unless the experts are MXFP4, and then
    says where the packed weights come from, because that decides the engine:
    checkpoints ship MXFP4 routed experts (vLLM selects MARLIN on Hopper), while
    online quantization of dense checkpoints selects AITER on ROCm.
    """

    if mxfp4_weight_source is not None and not use_vllm_kernel:
        raise ValueError("MXFP4 moe_grouped_gemm requires vLLM kernel profiling.")
    if not use_vllm_kernel:
        return "frontier_loop"
    if mxfp4_weight_source is None:
        return "vllm_fused"
    return f"vllm_{MXFP4_ENGINE[mxfp4_weight_source]}_mxfp4"


class MoEWrapper:
    """
    Wrapper for profiling MoE operations.

    Profiles three core MoE compute operations:
    1. moe_gating: Router/gating network
    2. moe_shuffling: Local token shuffling
    3. moe_grouped_gemm: Expert computation
    """

    def __init__(
        self,
        model_config: ModelConfig,
        num_tensor_parallel_workers: int,
        expert_parallel_size: int,
        profile_method: str,
        rank: int,
        output_dir: str,
        use_vllm_kernel: bool = True,  # New parameter for load imbalance profiling
        use_fp8: bool = False,  # Enable FP8 W8A8 quantization profiling
        per_channel_quant: bool = False,  # Per-channel vs per-tensor quantization
        block_shape: Optional[List[int]] = None,  # Block-wise quantization shape (e.g., [128, 128])
        routing_runtime_path: str = "standard_fused_topk",
        gating_runtime_context: str = DEFAULT_MOE_GATING_RUNTIME_CONTEXT,
        routed_layer_group: Optional[RoutedLayerGroup] = None,
        vllm_version: Optional[str] = None,
        worker_kind: str = "driver",
        worker_global_rank: Optional[int] = None,
        worker_local_rank: Optional[int] = None,
        allow_unverified_runtime: bool = False,
    ):
        """``routed_layer_group`` selects the expert precision, activation and
        router of one group of routed layers; without it every routed layer
        uses the model-wide precision, SiLU experts and softmax top-k routing.
        """
        super().__init__()
        if expert_parallel_size <= 0 or not 0 <= rank < expert_parallel_size:
            raise ValueError("EP rank must satisfy 0 <= rank < expert_parallel_size")

        # Validate that this is a MoE model
        if not model_config.is_moe:
            raise ValueError(
                f"MoEWrapper requires a MoE model (is_moe=True), "
                f"but got model {model_config.name} with is_moe=False"
            )
        if routed_layer_group is not None:
            if not use_vllm_kernel:
                raise ValueError(
                    "Routed layer groups require vLLM fused kernel profiling "
                    "(use_vllm_kernel=True); the per-expert loop runs SiLU experts only."
                )
            if routing_runtime_path not in ("standard_fused_topk", "position_cyclic"):
                raise ValueError(
                    "Routed layer groups time their own router; "
                    f"routing_runtime_path={routing_runtime_path!r} replaces it."
                )

        self.profile_method = normalize_profile_method(profile_method)
        self.timer_stats_store = TimerStatsStore(profile_method=self.profile_method)

        # Store model config and extract MoE-specific parameters
        self.model_config = model_config
        configure_quantization_manager_for_model_name(self.model_config.name)
        self.num_tensor_parallel_workers = num_tensor_parallel_workers
        self.expert_parallel_size = expert_parallel_size
        self.rank = rank
        self.output_dir = output_dir
        self.use_vllm_kernel = use_vllm_kernel  # Flag for using vLLM kernel
        self.vllm_version = vllm_version
        self.allow_unverified_runtime = bool(allow_unverified_runtime)
        if vllm_version is not None:
            bind_vllm_op_adapter(vllm_version)
        self.per_channel_quant = per_channel_quant  # Per-channel quantization flag
        self.routed_layer_group = routed_layer_group
        self.activation = (
            SILU_ACTIVATION if routed_layer_group is None else routed_layer_group.activation
        )
        self.routing_runtime_path = routing_runtime_path
        self.routing_runtime_metadata = get_routing_runtime_metadata(
            self.routing_runtime_path
        )
        if self.routing_runtime_path == "balanced_topk":
            self.routing_runtime_metadata.update(balanced_routing_columns())
        self.gating_runtime_context_metadata = get_moe_gating_runtime_context_metadata(
            gating_runtime_context
        )
        self.gating_runtime_context = self.gating_runtime_context_metadata[
            "gating_runtime_context"
        ]

        # Extract MoE parameters from ModelConfig
        self.hidden_dim = model_config.embedding_dim
        routed_contract = self._resolve_routed_layer_contract()
        self.expert_hidden_dim = routed_contract.effective_ffn_width
        self.num_experts = model_config.num_experts
        self.router_topk = model_config.num_experts_per_tok
        self.use_gated = model_config.use_gated_mlp
        self._dtype = model_config.dtype
        if routed_layer_group is None:
            precision = get_operation_precision("moe_grouped_gemm")
        else:
            precision = routed_layer_group.precision
        use_fp8_from_manager = precision == PrecisionType.FP8
        use_mxfp4_from_manager = precision == PrecisionType.FP4
        quantization_mode = validate_moe_quantization_mode(
            use_fp8=use_fp8_from_manager,
            use_mxfp4=use_mxfp4_from_manager,
        )
        if (
            use_fp8_from_manager or use_mxfp4_from_manager
        ) and not self.use_vllm_kernel:
            raise ValueError(
                "Quantized moe_grouped_gemm requires vLLM fused kernel profiling "
                "(use_vllm_kernel=True)."
            )
        # A checkpoint that stores MXFP4 experts loads vLLM's quantization method
        # and its backend; a dense checkpoint is quantized to MXFP4 at load time.
        self.mxfp4_weight_source = (
            None
            if not use_mxfp4_from_manager
            else "checkpoint"
            if model_config.expert_dtype == "fp4"
            else "online"
        )
        if use_mxfp4_from_manager:
            validate_mxfp4_runtime(
                model_type=model_config.model_type,
                mxfp4_weight_source=self.mxfp4_weight_source,
                vllm_version=self.vllm_version,
            )
        self.use_fp8 = use_fp8_from_manager
        self.use_mxfp4 = use_mxfp4_from_manager
        self.quantization_mode = quantization_mode
        # The model's weight block shape applies only to its FP8 experts.
        self.block_shape = block_shape if self.use_fp8 else None

        # Calculate num_experts_per_device based on EP
        # EP is a distribution parameter: it determines how experts are distributed across devices
        # For profiling, we calculate the number of experts each device handles
        if self.num_experts % expert_parallel_size != 0:
            raise ValueError(
                f"num_experts ({self.num_experts}) must be divisible by "
                f"expert_parallel_size ({expert_parallel_size})"
            )
        self.num_experts_per_device = self.num_experts // expert_parallel_size
        if routing_runtime_path == "position_cyclic" and (
            routed_layer_group is None
            or model_config.get_model_architecture_profile().profile_id != "step5"
            or num_tensor_parallel_workers != 1
            or expert_parallel_size not in (16, 32)
        ):
            raise ValueError(
                "Position profiling requires a resolved Step routed group at MoE-TP1/EP16 or EP32"
            )

        os.makedirs(f"{self.output_dir}/profiler_traces/", exist_ok=True)

        if routed_layer_group is None:
            # Initialize gate parameters and inputs in the model dtype.
            self.gating = MoEGatingNetwork(
                hidden_dim=self.hidden_dim,
                num_experts=self.num_experts,
                router_topk=self.router_topk,
                tensor_parallel_size=num_tensor_parallel_workers,
                use_vllm_fused_topk=self.use_vllm_kernel,
                routing_runtime_path=self.routing_runtime_path,
                router_config=model_config,
                vllm_version=self.vllm_version,
            ).to(dtype=self._dtype).cuda().eval()
            if self.routing_runtime_path == "grouped_topk_sigmoid":
                self.gating.e_score_correction_bias = self.gating.e_score_correction_bias.float()
        else:
            # The router keeps its own FP32 gate; see SigmoidBiasGatingNetwork.
            self.gating = SigmoidBiasGatingNetwork(
                hidden_dim=self.hidden_dim,
                num_experts=self.num_experts,
                router_topk=self.router_topk,
                router=routed_layer_group.router,
                routing_runtime_path=self.routing_runtime_path,
                vllm_version=self.vllm_version,
            ).cuda().eval()
            self.routing_runtime_metadata = {
                **self.routing_runtime_metadata,
                **self.gating.routing_policy_metadata(),
            }

        if (
            routing_runtime_path == "position_cyclic"
            or self.profile_method != ProfileMethod.RECORD_FUNCTION.value
        ):
            self._evict_l2 = l2_cache_eviction()
        self._worker_receipt_payload: Optional[dict] = None
        if vllm_version is not None:
            self.attest_runtime(
                vllm_version=vllm_version,
                worker_kind=worker_kind,
                global_rank=rank if worker_global_rank is None else worker_global_rank,
                local_rank=rank if worker_local_rank is None else worker_local_rank,
                allow_unverified_runtime=allow_unverified_runtime,
            )
        if routing_runtime_path == "position_cyclic":
            for param in self.gating.parameters():
                torch.nn.init.xavier_uniform_(param) if param.dim() >= 2 else torch.nn.init.zeros_(param)
            self._init_gating_runtime_context_state()
            return

        self.shuffler = MoETokenShuffler(
            num_experts=self.num_experts,
            num_local_experts=self.num_experts_per_device,
            routing_runtime_path=self.routing_runtime_path,
            router_topk=self.router_topk,
            hidden_dim=self.hidden_dim,
            expert_hidden_dim=self.expert_hidden_dim,
            dtype=self._dtype,
            use_gated=self.use_gated,
            vllm_version=self.vllm_version,
        ).to(dtype=self._dtype).cuda().eval()

        self.grouped_gemm = MoEGroupedGEMM(
            num_experts_per_device=self.num_experts_per_device,
            hidden_dim=self.hidden_dim,
            expert_hidden_dim=self.expert_hidden_dim,
            tensor_parallel_size=num_tensor_parallel_workers,
            use_gated=self.use_gated,
        ).to(dtype=self._dtype).cuda().eval()

        # Initialize dummy weights
        self._initialize_weights()
        self._init_gating_runtime_context_state()

    def attest_runtime(
        self,
        *,
        vllm_version: str,
        worker_kind: str = "driver",
        global_rank: int = 0,
        local_rank: int = 0,
        allow_unverified_runtime: bool = False,
    ) -> dict:
        """Attest this MoE worker process once outside timed measurement spans."""
        if self._worker_receipt_payload is not None:
            return self._worker_receipt_payload
        platform = detect_platform(torch)
        if (
            vllm_version == "step-5-preview"
            and self.use_vllm_kernel
            and self.routed_layer_group is not None
            and self.model_config.get_model_architecture_profile().profile_id == "step5"
        ):
            executed_provider = "vllm_step5_native_routed_experts"
        else:
            executed_provider = resolve_grouped_gemm_backend(
                use_vllm_kernel=self.use_vllm_kernel,
                mxfp4_weight_source=self.mxfp4_weight_source,
            )
        declared = resolve_worker_instrumentation(self.profile_method)
        try:
            receipt = attest_worker_runtime(
                vllm_version_label=vllm_version,
                op_family="moe",
                mode="native",
                executed_provider=executed_provider,
                declared_instrumentation=declared,
                worker_kind=worker_kind,
                global_rank=global_rank,
                local_rank=local_rank,
                platform=platform,
                torch_module=torch,
            )
            self._worker_receipt_payload = {"worker_receipt": receipt.to_dict()}
        except Exception as exc:
            if not allow_unverified_runtime:
                raise
            self._worker_receipt_payload = {
                "worker_receipt": None,
                "error": str(exc),
                "executed_provider": executed_provider,
            }
        return self._worker_receipt_payload

    def get_worker_receipt(self) -> Optional[dict]:
        return self._worker_receipt_payload

    def _initialize_weights(self):
        """Initialize dummy weights for profiling."""
        for module in [self.gating, self.shuffler, self.grouped_gemm]:
            for param in module.parameters():
                if param.dim() >= 2:
                    torch.nn.init.xavier_uniform_(param)
                else:
                    torch.nn.init.zeros_(param)

    def _init_gating_runtime_context_state(self) -> None:
        prefix_up_dim = self.expert_hidden_dim * (2 if self.use_gated else 1)
        self._gating_prefix_up_weight = torch.empty(
            prefix_up_dim,
            self.hidden_dim,
            device="cuda",
            dtype=self._dtype,
        )
        self._gating_prefix_down_weight = torch.empty(
            self.hidden_dim,
            self.expert_hidden_dim,
            device="cuda",
            dtype=self._dtype,
        )
        torch.nn.init.xavier_uniform_(self._gating_prefix_up_weight)
        torch.nn.init.xavier_uniform_(self._gating_prefix_down_weight)

    def _materialize_gating_hidden_states(self, num_tokens: int) -> torch.Tensor:
        return torch.randn(
            num_tokens,
            self.hidden_dim,
            device="cuda",
            dtype=self._dtype,
        )

    def _run_gating_with_runtime_context(
        self,
        hidden_states: torch.Tensor,
        *, gating_runtime_context=None,
    ):
        context = self.gating_runtime_context if gating_runtime_context is None else gating_runtime_context
        get_moe_gating_runtime_context_metadata(context)
        if context == PREFILL_HOT_MOE_GATING_RUNTIME_CONTEXT:
            self._run_prefill_hot_gating_prefix(hidden_states)
        return self.gating(hidden_states)

    def _run_prefill_hot_gating_prefix(
        self, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        prefix_hidden_states = hidden_states
        for _ in range(PREFILL_HOT_MOE_GATING_PREFIX_REPEATS):
            up_proj = torch.matmul(
                prefix_hidden_states, self._gating_prefix_up_weight.transpose(0, 1)
            )
            if self.use_gated:
                gate_proj, value_proj = up_proj.chunk(2, dim=-1)
                activated = F.silu(gate_proj) * value_proj
            else:
                activated = F.silu(up_proj)
            prefix_hidden_states = torch.matmul(
                activated, self._gating_prefix_down_weight.transpose(0, 1)
            )
        return prefix_hidden_states

    def _profile_cell_callable(self, run, operator_names, *, prime=None):
        """Replay the same physical callable for paired duration/kernel counts."""
        store = self.timer_stats_store
        original_method = store.profile_method
        if original_method not in (ProfileMethod.CUDA_EVENT, ProfileMethod.RECORD_FUNCTION):
            raise ValueError("position cells require CUDA_EVENT or RECORD_FUNCTION")
        try:
            for _ in range(WARMUP_STEPS):
                if prime is not None:
                    prime()
                run()
            torch.cuda.synchronize()
            store.clear_stats()
            if original_method is ProfileMethod.CUDA_EVENT:
                for _ in range(ACTIVE_STEPS):
                    self._evict_l2()
                    if prime is not None:
                        prime()
                    run()
                torch.cuda.synchronize()
                durations = store.get_stats()
                store.clear_stats()
                store.profile_method = ProfileMethod.RECORD_FUNCTION
            tracer = RecordFunctionTracer(self.output_dir)
            with tracer:
                for ordinal in range(ACTIVE_STEPS):
                    self._evict_l2()
                    if prime is not None:
                        prime()
                    with torch.profiler.record_function(f"moe_iteration/{ordinal}"):
                        run()
            counts = tracer.get_operation_time_stats()
            if original_method is ProfileMethod.RECORD_FUNCTION:
                durations = counts
            else:
                from frontier.profiling.common.trace.device_activity import parse_device_activity
                annotations = {name: f"vidur_{name}" for name in operator_names}
                activity = parse_device_activity(tracer.trace_path, annotations.values(), "moe_iteration/")
                if activity["skipped_uncorrelated_activity_count"]:
                    raise ValueError("MoE device pricing requires complete association; trace contains unassociated device activity")
                iterations = [f"moe_iteration/{ordinal}" for ordinal in range(ACTIVE_STEPS)]
                if set(activity["per_iteration"]) != set(iterations):
                    raise ValueError("MoE device activity requires every paired iteration exactly once")
                samples = []
                for ordinal, iteration in enumerate(iterations):
                    times = {name: activity["per_iteration"][iteration][annotation]
                             for name, annotation in annotations.items()}
                    kernels = {name: activity["per_iteration_kernel_counts"][iteration].get(annotation, 0)
                               for name, annotation in annotations.items()}
                    if any(kernels[name] != counts[name]["kernel_count"] for name in operator_names):
                        raise ValueError("MoE device activity differs from paired operator kernel counts")
                    samples.append(dict(ordinal=ordinal, annotation=iteration,
                                        operator_times_ms=times, operator_kernel_counts=kernels))
                self._cell_device_activity_receipt = dict(schema_version="moe.device_activity.v1",
                    trace_file=os.path.relpath(tracer.trace_path, self.output_dir),
                    iteration_prefix="moe_iteration/", operator_annotations=annotations, samples=samples,
                    **{name: activity[name] for name in ("skipped_kernel_count", "skipped_memory_copy_count",
                                                       "skipped_uncorrelated_activity_count")})
            result = {}
            for name in operator_names:
                if name not in durations or name not in counts:
                    raise ValueError(f"missing applicable physical scope: {name}")
                median, kernels = float(durations[name]["median"]), counts[name]["kernel_count"]
                if not math.isfinite(median) or median <= 0 or type(kernels) is not int or kernels <= 0:
                    raise ValueError(f"invalid duration/count pair for physical scope: {name}")
                result[name] = {**durations[name], "kernel_count": kernels}
                if original_method is ProfileMethod.CUDA_EVENT:
                    if durations[name]["count"] != ACTIVE_STEPS or counts[name]["count"] != ACTIVE_STEPS:
                        raise ValueError("MoE event/device activity requires equal paired sample counts")
                    times = [sample["operator_times_ms"][name] for sample in samples]
                    result[name].update({f"device_activity_{statistic}": value for statistic, value in
                        dict(min=np.min(times), max=np.max(times), mean=np.mean(times), median=np.median(times),
                             std=np.std(times), count=len(times)).items()})
            return result
        finally:
            store.profile_method = original_method
            store.clear_stats()

    def _build_local_expert_map(self, device: torch.device, ep_rank: int) -> torch.Tensor:
        if self.expert_parallel_size <= 1:
            raise ValueError("Local expert map is only valid when expert_parallel_size > 1")
        if self.num_experts % self.expert_parallel_size != 0:
            raise ValueError(
                f"num_experts ({self.num_experts}) must be divisible by expert_parallel_size ({self.expert_parallel_size})"
            )

        local_num_experts = self.num_experts_per_device
        start_idx = ep_rank * local_num_experts
        expert_map = torch.full(
            (self.num_experts,),
            -1,
            dtype=torch.int32,
            device=device,
        )
        expert_map[start_idx:start_idx + local_num_experts] = torch.arange(
            local_num_experts,
            dtype=torch.int32,
            device=device,
        )
        return expert_map

    def _compute_local_expert_token_counts(self, global_topk_ids: torch.Tensor, ep_rank: int) -> List[int]:
        if self.expert_parallel_size <= 1:
            raise ValueError("Local expert token counting is only valid when expert_parallel_size > 1")

        expert_map = self._build_local_expert_map(global_topk_ids.device, ep_rank)
        valid_global_ids = global_topk_ids[global_topk_ids >= 0]
        local_ids = expert_map[valid_global_ids.long()]
        valid_local_ids = local_ids[local_ids >= 0]
        if valid_local_ids.numel() == 0:
            return [0] * self.num_experts_per_device
        counts = torch.bincount(
            valid_local_ids.detach().cpu(),
            minlength=self.num_experts_per_device,
        )
        return counts.numpy().astype(int).tolist()

    def _prepare_routing_inputs(
        self,
        num_tokens: int,
        load_distribution: str = "uniform",
        seed: Optional[int] = None,
        expert_token_counts: Optional[List[int]] = None,
        profiled_ep_rank: str = "first",
        route=None,
    ) -> dict:
        """``profiled_ep_rank`` selects the EP rank whose local experts run:
        ``first`` is the wrapper's EP rank, ``last_routed`` the rank of the
        highest routed expert. When routing fills experts from the lowest ID,
        that rank is the least filled rank that receives tokens.
        """
        from frontier.profiling.moe.load_distribution import (
            compute_expert_token_counts,
            generate_expert_routing,
        )

        if self.routing_runtime_path == "balanced_topk":
            if load_distribution != "balanced":
                raise ValueError("balanced_topk routed samples require balanced load_distribution")

        profiling_global_num_experts: Optional[int] = None
        profiling_expert_map: Optional[torch.Tensor] = None
        ep_rank = self.rank

        if route is None:
            topk_weights, topk_ids = generate_expert_routing(
                num_tokens=num_tokens, num_experts=self.num_experts, top_k=self.router_topk,
                load_distribution=load_distribution, seed=seed,
                dtype=torch.float32 if self.routing_runtime_path == "balanced_topk" else torch.float16,
            )
        else:
            topk_ids = torch.as_tensor(expert_ids(route, self.num_experts, self.router_topk), device="cuda")
            topk_weights = torch.full(topk_ids.shape, 1 / self.router_topk, device="cuda", dtype=torch.float32)
        if self.expert_parallel_size > 1:
            if profiled_ep_rank == "last_routed":
                ep_rank = int(topk_ids.max()) // self.num_experts_per_device
            generated_expert_token_counts = self._compute_local_expert_token_counts(topk_ids, ep_rank)
            profiling_global_num_experts = self.num_experts
            profiling_expert_map = self._build_local_expert_map(topk_ids.device, ep_rank)
        else:
            generated_expert_token_counts = compute_expert_token_counts(topk_ids, self.num_experts_per_device)

        topk_ids = topk_ids.to(dtype=get_routing_id_dtype(self.routing_runtime_path))

        if load_distribution == "balanced":
            workload = materialize_balanced_ep_workload(
                routing_token_count=num_tokens, router_topk=self.router_topk,
                total_expert_num=self.num_experts,
                moe_expert_parallel_size=self.expert_parallel_size,
            )
            expected = list(workload.per_ep_per_expert_tokens[ep_rank].values())
            if generated_expert_token_counts != expected:
                raise ValueError(
                    f"Balanced routing counts disagree with EP algebra at rank {ep_rank}: "
                    f"generated={generated_expert_token_counts}, expected={expected}"
                )

        if expert_token_counts is None:
            expert_token_counts = generated_expert_token_counts
        else:
            try:
                supplied_counts = list(expert_token_counts)
            except TypeError as exc:
                raise ValueError(
                    "expert_token_counts must be an iterable of non-negative integers."
                ) from exc

            if len(supplied_counts) != len(generated_expert_token_counts):
                raise ValueError(
                    "expert_token_counts length does not match the local expert "
                    f"width: expected {len(generated_expert_token_counts)}, "
                    f"got {len(supplied_counts)}."
                )

            normalized_counts = []
            for expert_id, count in enumerate(supplied_counts):
                if isinstance(count, bool):
                    raise ValueError(
                        "expert_token_counts must contain non-negative integers; "
                        f"expert {expert_id} has boolean value {count!r}."
                    )
                try:
                    normalized_count = operator.index(count)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(
                        "expert_token_counts must contain non-negative integers; "
                        f"expert {expert_id} has value {count!r}."
                    ) from exc
                if normalized_count < 0:
                    raise ValueError(
                        "expert_token_counts must contain non-negative integers; "
                        f"expert {expert_id} has value {count!r}."
                    )
                normalized_counts.append(normalized_count)

            if normalized_counts != generated_expert_token_counts:
                raise ValueError(
                    "expert_token_counts must match the counts derived from the "
                    f"generated routing IDs: supplied={normalized_counts}, "
                    f"generated={generated_expert_token_counts}."
                )
            expert_token_counts = normalized_counts

        return {
            "topk_weights": topk_weights,
            "topk_ids": topk_ids,
            "expert_token_counts": expert_token_counts,
            "global_num_experts": profiling_global_num_experts,
            "expert_map": profiling_expert_map,
            "ep_rank": ep_rank,
        }
    
    @torch.inference_mode()
    def profile_gating(self, num_tokens: int):
        """
        Profile MoE gating network.

        Args:
            num_tokens: Number of input tokens

        Returns:
            dict with timing statistics and parameters
        """
        hidden_states = self._materialize_gating_hidden_states(num_tokens)

        if self.profile_method == ProfileMethod.RECORD_FUNCTION.value:
            # Warmup
            self._run_gating_with_runtime_context(hidden_states)
            torch.cuda.synchronize()

            self.timer_stats_store.clear_stats()

            record_function_tracer = RecordFunctionTracer(self.output_dir)
            with record_function_tracer:
                for _ in range(ACTIVE_STEPS):
                    self._run_gating_with_runtime_context(hidden_states)

            time_stats = record_function_tracer.get_operation_time_stats()
        else:
            # Warmup
            for _ in range(WARMUP_STEPS):
                self._run_gating_with_runtime_context(hidden_states)
            torch.cuda.synchronize()

            self.timer_stats_store.clear_stats()

            # Active profiling
            for _ in range(ACTIVE_STEPS):
                self._evict_l2()
                self._run_gating_with_runtime_context(hidden_states)
            torch.cuda.synchronize()

            time_stats = self.timer_stats_store.get_stats()

        stats = {
            "time_stats": time_stats,
            "num_tokens": num_tokens,
            "num_experts": self.num_experts,
            **self.routing_runtime_metadata,
            **self.gating_runtime_context_metadata,
            "router_topk": self.router_topk,
            "hidden_dim": self.hidden_dim,
            "moe_gating_linear_backend": self.gating.linear_backend,
            "num_tensor_parallel_workers": self.num_tensor_parallel_workers,
        }
        self.timer_stats_store.clear_stats()

        return stats
    
    @torch.inference_mode()
    def profile_shuffling(
        self,
        num_tokens: int,
        load_distribution: str = "uniform",
        expert_token_counts: Optional[List[int]] = None,
        seed: Optional[int] = None,
        routing_inputs: Optional[dict] = None,
    ):
        """
        Profile MoE token shuffling using the same routing contract as grouped GEMM.

        Args:
            num_tokens: Number of input tokens
            load_distribution: Load distribution type for routing generation
            expert_token_counts: Optional precomputed local expert token counts
            seed: Random seed for reproducibility
            routing_inputs: Optional precomputed routing sample shared with grouped GEMM

        Returns:
            dict with timing statistics and parameters
        """
        from frontier.profiling.moe.moe_input import MoELoadImbalanceInput

        if routing_inputs is None:
            prepare_kwargs = {
                "num_tokens": num_tokens,
                "load_distribution": load_distribution,
                "seed": seed,
            }
            if expert_token_counts is not None:
                prepare_kwargs["expert_token_counts"] = expert_token_counts
            routing_inputs = self._prepare_routing_inputs(**prepare_kwargs)

        hidden_states = torch.randn(
            num_tokens,
            self.hidden_dim,
            device="cuda",
            dtype=self._dtype,
        )
        selected_experts = routing_inputs["topk_ids"]
        expert_token_counts = routing_inputs["expert_token_counts"]
        global_num_experts = routing_inputs["global_num_experts"]
        expert_map = routing_inputs["expert_map"]

        if self.profile_method == ProfileMethod.RECORD_FUNCTION.value:
            # Warmup
            self.shuffler(
                hidden_states,
                selected_experts,
                global_num_experts=global_num_experts,
                expert_map=expert_map,
            )
            torch.cuda.synchronize()

            self.timer_stats_store.clear_stats()

            record_function_tracer = RecordFunctionTracer(self.output_dir)
            with record_function_tracer:
                for _ in range(ACTIVE_STEPS):
                    self.shuffler(
                        hidden_states,
                        selected_experts,
                        global_num_experts=global_num_experts,
                        expert_map=expert_map,
                    )

            time_stats = record_function_tracer.get_operation_time_stats()
        else:
            # Warmup
            for _ in range(WARMUP_STEPS):
                self.shuffler(
                    hidden_states,
                    selected_experts,
                    global_num_experts=global_num_experts,
                    expert_map=expert_map,
                )
            torch.cuda.synchronize()

            self.timer_stats_store.clear_stats()

            # Active profiling
            for _ in range(ACTIVE_STEPS):
                self._evict_l2()
                self.shuffler(
                    hidden_states,
                    selected_experts,
                    global_num_experts=global_num_experts,
                    expert_map=expert_map,
                )
            torch.cuda.synchronize()

            time_stats = self.timer_stats_store.get_stats()

        expert_hidden_dim = getattr(self, "expert_hidden_dim", self.hidden_dim)
        num_tensor_parallel_workers = getattr(self, "num_tensor_parallel_workers", 1)
        load_input = MoELoadImbalanceInput(
            num_tokens=num_tokens,
            num_experts_per_device=self.num_experts_per_device,
            hidden_dim=self.hidden_dim,
            expert_hidden_dim=expert_hidden_dim,
            router_topk=self.router_topk,
            load_distribution=load_distribution,
            expert_token_counts=expert_token_counts,
            seed=seed,
            tensor_parallel_size=num_tensor_parallel_workers,
        )

        stats = {
            "time_stats": time_stats,
            "num_tokens": num_tokens,
            "num_experts": self.num_experts,
            **load_input.to_features_dict(),
            "num_tensor_parallel_workers": num_tensor_parallel_workers,
        }
        self.timer_stats_store.clear_stats()

        return stats
    
    @torch.inference_mode()
    def profile_grouped_gemm(
        self,
        num_tokens: int,
        load_distribution: str = "uniform",
        expert_token_counts: Optional[List[int]] = None,
        seed: Optional[int] = None,
        routing_inputs: Optional[dict] = None,
    ):
        """
        Profile MoE grouped GEMM with load imbalance support.

        Two profiling modes:
        1. ``use_vllm_kernel=False``: Use per-expert loop implementation.
        2. ``use_vllm_kernel=True``: Use vLLM fused MoE kernel.

        For EP>1, grouped GEMM profiling must preserve vLLM's runtime contract:
        routing is selected over the global expert space first, then each local EP
        rank only executes the subset of routed experts that map to its local shard.
        """
        from frontier.profiling.moe.moe_input import MoELoadImbalanceInput

        if routing_inputs is None:
            prepare_kwargs = {
                "num_tokens": num_tokens,
                "load_distribution": load_distribution,
                "seed": seed,
            }
            if expert_token_counts is not None:
                prepare_kwargs["expert_token_counts"] = expert_token_counts
            routing_inputs = self._prepare_routing_inputs(**prepare_kwargs)

        topk_weights = routing_inputs["topk_weights"]
        topk_ids = routing_inputs["topk_ids"]
        expert_token_counts = routing_inputs["expert_token_counts"]
        profiling_global_num_experts = routing_inputs["global_num_experts"]
        profiling_expert_map = routing_inputs["expert_map"]

        kernel_identity = {}
        if self.use_vllm_kernel:
            time_stats, kernel_identity = self._profile_with_vllm_kernel(
                num_tokens=num_tokens,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                global_num_experts=profiling_global_num_experts,
                expert_map=profiling_expert_map,
            )
            grouped_gemm_backend = resolve_grouped_gemm_backend(
                use_vllm_kernel=self.use_vllm_kernel,
                mxfp4_weight_source=self.mxfp4_weight_source,
            )
        else:
            time_stats = self._profile_with_loop(
                expert_token_counts=expert_token_counts,
            )
            grouped_gemm_backend = resolve_grouped_gemm_backend(
                use_vllm_kernel=self.use_vllm_kernel,
                mxfp4_weight_source=self.mxfp4_weight_source,
            )

        load_input = MoELoadImbalanceInput(
            num_tokens=num_tokens,
            num_experts_per_device=self.num_experts_per_device,
            hidden_dim=self.hidden_dim,
            expert_hidden_dim=self.expert_hidden_dim,
            router_topk=self.router_topk,
            load_distribution=load_distribution,
            expert_token_counts=expert_token_counts,
            seed=seed,
            tensor_parallel_size=self.num_tensor_parallel_workers,
        )

        stats = {
            "time_stats": time_stats,
            "num_tokens": num_tokens,
            **load_input.to_features_dict(),
            "num_tensor_parallel_workers": self.num_tensor_parallel_workers,
            "moe_grouped_gemm_backend": grouped_gemm_backend,
            "moe_quantization_mode": self.quantization_mode,
            **kernel_identity,
        }

        return stats
    
    def _profile_with_vllm_kernel(
        self,
        num_tokens: int,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        global_num_experts: Optional[int] = None,
        expert_map: Optional[torch.Tensor] = None,
    ) -> tuple[dict, dict]:
        """Profile using vLLM fused MoE kernel with optional EP-local expert mapping.

        Returns the timing stats and the row columns that identify the kernel
        vLLM selected.
        """
        from frontier.profiling.moe.moe_vllm_kernel import profile_fused_moe_kernel

        stats = profile_fused_moe_kernel(
            num_tokens=num_tokens,
            num_experts=self.num_experts_per_device,
            hidden_dim=self.hidden_dim,
            expert_hidden_dim=self.expert_hidden_dim,
            top_k=self.router_topk,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            tensor_parallel_size=self.num_tensor_parallel_workers,
            dtype=self._dtype,
            warmup_steps=WARMUP_STEPS,
            active_steps=ACTIVE_STEPS,
            use_fp8=self.use_fp8,
            use_mxfp4=self.use_mxfp4,
            mxfp4_weight_source=self.mxfp4_weight_source,
            swiglu_limit=self.model_config.swiglu_limit,
            per_channel_quant=self.per_channel_quant,
            block_shape=self.block_shape,
            profile_method=self.profile_method,
            output_dir=self.output_dir,
            global_num_experts=global_num_experts,
            expert_map=expert_map,
            model_type=self.model_config.model_type,
            routing_runtime_path=self.routing_runtime_path,
            activation=self.activation,
            vllm_version=getattr(self, "vllm_version", None),
        )
        kernel_identity = {
            column: stats.pop(key)
            for key, column in KERNEL_IDENTITY_COLUMNS.items()
            if key in stats
        }
        return {"moe_grouped_gemm": stats}, kernel_identity
    
    def _profile_with_loop(
        self,
        expert_token_counts: List[int],
    ) -> dict:
        """Profile using per-expert loop (backward compatible)."""
        total_tokens = sum(expert_token_counts)
        
        # Generate input hidden states
        hidden_states = torch.randn(
            total_tokens,
            self.hidden_dim,
            device="cuda",
            dtype=self._dtype,
        )

        # Convert to tensor
        expert_allocation = torch.tensor(
            expert_token_counts, dtype=torch.long, device="cuda"
        )

        if self.profile_method == ProfileMethod.RECORD_FUNCTION.value:
            # Warmup
            self.grouped_gemm(hidden_states, expert_allocation)
            torch.cuda.synchronize()

            self.timer_stats_store.clear_stats()

            record_function_tracer = RecordFunctionTracer(self.output_dir)
            with record_function_tracer:
                self.grouped_gemm(hidden_states, expert_allocation)

            time_stats = record_function_tracer.get_operation_time_stats()
        else:
            # Warmup
            for _ in range(WARMUP_STEPS):
                self.grouped_gemm(hidden_states, expert_allocation)
            torch.cuda.synchronize()

            self.timer_stats_store.clear_stats()

            # Active profiling
            for _ in range(ACTIVE_STEPS):
                self._evict_l2()
                self.grouped_gemm(hidden_states, expert_allocation)
            torch.cuda.synchronize()

            time_stats = self.timer_stats_store.get_stats()

        self.timer_stats_store.clear_stats()

        return time_stats

    def _resolve_routed_layer_contract(
        self,
        *,
        operator_name: str | None = None,
    ) -> ResolvedLayerContract:
        """Resolve the routed MoE contract for one profiling TP/EP point."""

        profile = self.model_config.get_model_architecture_profile()
        return profile.resolve_layer_contract(
            self.model_config,
            layer_kind=LayerKind.ROUTED,
            layer_id=None if self.routed_layer_group is None else self.routed_layer_group.layer_ids[0],
            operator_name=operator_name,
            moe_tp_size=self.num_tensor_parallel_workers,
            expert_parallel_size=self.expert_parallel_size,
        )

    def _build_profile_result(
        self,
        time_stats: Mapping[str, object],
        *,
        num_tokens: int,
        native_context=None,
    ) -> dict:
        """Build one MoE row and attach metadata for measured routed operators."""

        if not isinstance(time_stats, Mapping):
            raise TypeError(
                f"MoE profiling time_stats must be a mapping, got {type(time_stats).__name__}"
            )

        stats = {
            "time_stats": dict(time_stats),
            "num_tokens": num_tokens,
            "num_experts": self.num_experts,
            "num_experts_per_device": self.num_experts_per_device,
            "expert_parallel_size": self.expert_parallel_size,
            **self.routing_runtime_metadata,
            **self.gating_runtime_context_metadata,
            "router_topk": self.router_topk,
            "hidden_dim": self.hidden_dim,
            "expert_hidden_dim": self.expert_hidden_dim,
            "use_gated": self.use_gated,
            "num_tensor_parallel_workers": self.num_tensor_parallel_workers,
        }
        if self.routed_layer_group is not None:
            stats.update(self.routed_layer_group.row_metadata())

        measured_names = set(time_stats)
        from frontier.operators.families import get_moe_profiling_operators
        moe_operator_names = tuple(operator.profiling_name()
                                   for operator in get_moe_profiling_operators(native_context))
        measured_moe_names = [
            operator_name
            for operator_name in moe_operator_names
            if operator_name in measured_names
        ]
        if measured_moe_names:
            typed_contracts = {}
            routed_width = None
            for operator_name in measured_moe_names:
                routed_contract = self._resolve_routed_layer_contract(
                    operator_name=operator_name
                )
                metadata = routed_contract.typed_metadata_identity()
                typed_contracts[operator_name] = dict(metadata)
                if routed_width is None:
                    routed_width = routed_contract.effective_ffn_width
                elif routed_width != routed_contract.effective_ffn_width:
                    raise ValueError(
                        "MoE operators resolved to conflicting routed widths: "
                        f"{routed_width} and {routed_contract.effective_ffn_width}"
                    )
            stats["typed_operator_contracts"] = typed_contracts
            if routed_width is not None:
                stats["expert_hidden_dim"] = routed_width

        return stats

    def _profile_position_cell(self, cell):
        """Run actual source preparation or gathered inclusive experts, never legacy shuffle."""
        from frontier.profiling.moe.inputs import routing_profile_cell
        from frontier.operators.families import get_moe_profiling_operators
        cell = routing_profile_cell(cell)
        from frontier.moe_load_imbalance import require_operator_curves
        require_operator_curves(cell.routing_input.moe_prediction_coverage)
        frames = cell.routing_input.source_frames
        ep_rank = 0 if cell.ep_id is None else cell.ep_id
        runner = get_active_moe_runner(getattr(self, "vllm_version", None))
        experts = runner.get_native_routed_experts(quantization_mode=self.quantization_mode,
            activation=self.activation, num_local_experts=self.num_experts_per_device,
            global_num_experts=self.num_experts, hidden_dim=self.hidden_dim,
            intermediate_dim=self.expert_hidden_dim, top_k=self.router_topk,
            block_shape=self.block_shape, expert_parallel_size=self.expert_parallel_size,
            expert_parallel_rank=ep_rank, dtype=self._dtype, model_type=self.model_config.model_type)
        hidden, activations, scales, ids, weights = [], [], [], [], []
        for frame in frames:
            value = self._materialize_gating_hidden_states(frame.physical_rows)
            self.gating.bind_source_frame(frame, device=value.device)
            weight, selected = self._run_gating_with_runtime_context(value,
                gating_runtime_context=frame.gating_runtime_context)
            activation, scale = experts.prepare_source(value)
            hidden.append(value)
            activations.append(activation)
            scales.append(scale)
            weights.append(weight)
            ids.append(selected)
        selected = cell.source_lane_id
        gathered = torch.cat(activations)
        gathered_scales = None if scales[0] is None else torch.cat(scales)
        gathered_ids, gathered_weights = torch.cat(ids), torch.cat(weights)
        expert_map = self._build_local_expert_map(gathered.device, ep_rank)
        context = experts.prepared_context(gathered, gathered_scales, topk_ids=gathered_ids,
            expert_map=expert_map, source_tensors=(activations[selected], scales[selected]))
        context.update(model_architecture_profile=self.model_config.get_model_architecture_profile().profile_id,
                       routing_runtime_path=self.routing_runtime_path)
        def tensor(name,value):
            return dict(name=name,dtype=str(value.dtype).removeprefix("torch."),
                element_size=value.element_size(),columns=value.shape[1],row_stride=value.stride(0))
        context["collective_tensors"] = dict(dispatch=[tensor("activation",activations[selected]),
            tensor("weights",weights[selected]),tensor("ids",ids[selected]),
            *([] if scales[selected] is None else [tensor("scales",scales[selected])])],
            output=[tensor("output",hidden[selected])])
        operators = [spec for spec in get_moe_profiling_operators(context)
                     if spec.ep_agnostic == (cell.moe_frame_scope == "source_local")]
        if cell.moe_frame_scope == "source_local":
            frame = frames[selected]
            self.gating.bind_source_frame(frame, device=hidden[selected].device)
            timer = CudaTimer("moe_input_quantize") if any(spec.name == "moe_input_quantize" for spec in operators) else None
            prime = None
            gating = lambda: self._run_gating_with_runtime_context(hidden[selected], gating_runtime_context=frame.gating_runtime_context)
            if frame.gating_runtime_context == PREFILL_HOT_MOE_GATING_RUNTIME_CONTEXT:
                prime = lambda: self._run_prefill_hot_gating_prefix(hidden[selected])
                gating = lambda: self.gating(hidden[selected])
            def run():
                gating()
                if timer is not None:
                    with timer:
                        experts.prepare_source(hidden[selected])
            physical, live = frame.physical_rows, frame.live_rows
            features = dict(num_tokens=physical, live_routing_token_count=live)
        else:
            prime = None
            from frontier.execution_time_predictor.step5_cost import step5_native_expert_features
            timer = CudaTimer("moe_grouped_gemm")
            def run():
                with timer:
                    experts.apply_prepared(gathered, gathered_scales, gathered_weights,
                        gathered_ids, expert_map, in_dtype=self._dtype)
            physical, live = cell.routing_input.gathered_physical_rows, sum(frame.live_rows for frame in frames)
            counts = self._compute_local_expert_token_counts(gathered_ids, ep_rank)
            features = step5_native_expert_features(context, physical_rows=physical, live_assignments=sum(counts))
            from frontier.moe_load_imbalance import moe_operator_curve_features
            features.update(moe_operator_curve_features(physical_rows=physical,
                expert_token_counts=counts, hidden_dim=self.hidden_dim,
                expert_hidden_dim=self.expert_hidden_dim, router_topk=self.router_topk))
            features["expert_token_counts"] = json.dumps(counts)
        self._cell_device_activity_receipt = None
        stats = self._profile_cell_callable(run, [spec.profiling_name() for spec in operators], prime=prime)
        row = self._build_profile_result(stats, num_tokens=physical, native_context=context)
        from frontier.profiling.common.runtime_identity import canonical_json
        from frontier.moe_load_imbalance import moe_native_binding_context
        row.update(features, moe_input_id=cell.routing_input.moe_input_id,
            moe_source_lane_id=selected, moe_ep_rank=cell.ep_id, moe_frame_scope=cell.moe_frame_scope,
            live_routing_token_count=live, masked_routing_token_count=physical-live,
            gating_runtime_context=frames[selected].gating_runtime_context,
            native_context=canonical_json(context),
            native_binding=canonical_json(moe_native_binding_context(context)),
            moe_quantization_mode=self.quantization_mode, moe_gating_linear_backend=self.gating.linear_backend,
            routing_input=canonical_json(cell.to_json()["routing_input"]))
        if self._cell_device_activity_receipt is not None:
            row["device_activity_receipt"] = canonical_json({**self._cell_device_activity_receipt,
                                                           "cell": cell.to_json()})
        row["moe_prediction_coverage"] = cell.routing_input.moe_prediction_coverage
        row["gathered_physical_rows"] = cell.routing_input.gathered_physical_rows
        return row

    @torch.inference_mode()
    def profile(
        self,
        num_tokens: int | None = None,
        load_distribution: str = "uniform",
        seed: Optional[int] = None,
        gating_num_tokens: Optional[int] = None,
        *,
        routing_cell=None,
        profiled_ep_rank: str = "first",
        route=None,
        rank_role=None,
    ):
        """
        Main profiling entry point that profiles all MoE operations.

        This method is called by main.py and returns combined statistics
        for all three MoE operations.

        Args:
            num_tokens: Number of input tokens
            load_distribution: Load distribution type for grouped_gemm (uniform/balanced/skewed/extremely_skewed)
            seed: Random seed for reproducibility
            gating_num_tokens: Rows the gate runs; defaults to ``num_tokens``
            profiled_ep_rank: EP rank whose local experts run, ``first`` or ``last_routed``

        Returns:
            dict with combined timing statistics and parameters
        """
        if not self.use_vllm_kernel and not getattr(self, "allow_unverified_runtime", False):
            raise RuntimeError(
                "MoE profiling with use_vllm_kernel=False (frontier_loop) is "
                "non-admissible for native timing; pass use_vllm_kernel=True "
                "(remove --disable_load_imbalance) or allow_unverified_runtime=True "
                "for quarantined debug execution."
            )
        if self.routing_runtime_path == "position_cyclic":
            if (routing_cell is None or num_tokens is not None or load_distribution != "uniform"
                    or seed is not None or gating_num_tokens is not None):
                raise ValueError("Position profiling requires only one explicit physical routing cell")
            return self._profile_position_cell(routing_cell)
        if routing_cell is not None:
            raise ValueError("Legacy MoE profiling cannot consume a position cell")
        # Profile all three operations
        routing_inputs = self._prepare_routing_inputs(
            num_tokens=num_tokens,
            load_distribution=load_distribution,
            seed=seed,
            profiled_ep_rank=profiled_ep_rank,
            **({"route": route} if route is not None else {}),
        )
        gate_rows = num_tokens if gating_num_tokens is None else gating_num_tokens
        gating_stats = self.profile_gating(gate_rows)
        shuffling_stats = self.profile_shuffling(
            num_tokens,
            load_distribution=load_distribution,
            seed=seed,
            routing_inputs=routing_inputs,
        )
        grouped_gemm_stats = self.profile_grouped_gemm(
            num_tokens,
            load_distribution=load_distribution,
            seed=seed,
            routing_inputs=routing_inputs,
        )

        # Combine statistics
        # We merge time_stats from all three operations
        combined_time_stats = {}
        combined_time_stats.update(gating_stats["time_stats"])
        combined_time_stats.update(shuffling_stats["time_stats"])
        combined_time_stats.update(grouped_gemm_stats["time_stats"])

        # Combine all stats (including load imbalance features from grouped_gemm_stats)
        stats = self._build_profile_result(combined_time_stats, num_tokens=num_tokens)
        for key, value in gating_stats.items():
            if key not in stats and key != "time_stats":
                stats[key] = value
        ep_rank = routing_inputs["ep_rank"]
        route_id = (route["route_id"] if route is not None else
                    hashlib.sha256(routing_inputs["topk_ids"].detach().cpu().numpy().tobytes()).hexdigest())
        stats.update(route_id=route_id, route_identity=route_identity(route_id, self.expert_parallel_size, num_tokens),
                     domain_routed_rows=num_tokens * self.router_topk, moe_ep_rank=ep_rank, rank_role=rank_role)
        if route is not None:
            stats.update(expert_assignment_source="listed_topk_ids", expert_weight_policy="uniform_1_over_topk")
            counters = combined_time_stats["moe_grouped_gemm"]
            expected = num_tokens_post_padded(routing_inputs["expert_token_counts"], counters[BLOCK_SIZE_M_COLUMN.split(".")[-1]])
            if counters[LOCAL_PADDED_ROWS_COLUMN.split(".")[-1]] != expected:
                raise ValueError(f"Aligned blocks disagree with routed experts on {stats['route_identity']} rank {ep_rank}")
        if load_distribution == "balanced":
            rank_class = materialize_balanced_rank_classes(
                routing_token_count=num_tokens, router_topk=self.router_topk,
                total_expert_num=self.num_experts,
                moe_expert_parallel_size=self.expert_parallel_size,
            )[ep_rank]
            stats.update(zip(CLASS_COLUMNS, rank_class))
            stats["ep_rank"] = ep_rank
            stats["gating_num_tokens"] = gate_rows

        # Add load imbalance features from grouped_gemm_stats (if present)
        # These are added by profile_grouped_gemm when load imbalance is enabled
        for key in grouped_gemm_stats:
            if key not in stats and key != "time_stats":
                stats[key] = grouped_gemm_stats[key]

        return stats
