import copy
import os
from collections.abc import Mapping

import torch

from frontier.profiling.common.l2_cache import l2_cache_eviction
from frontier.profiling.common.model_config import ModelConfig
from frontier.profiling.common.parallel_utils.tensor_parallel_layers import (
    build_fp8_linear_method_kernels,
    linear_fp8_backends_by_operator,
    linear_fp8_bindings_by_operator,
)
from frontier.profiling.common.parallel_utils.tensor_parallel_utils import (
    get_padded_vocab_size,
)
from frontier.profiling.common.utils import (
    configure_quantization_manager_for_model_name,
    initialize_dummy_weights,
)
from frontier.profiling.common.timer_stats_store import TimerStatsStore
from frontier.profiling.linear_op.linear_op_impl import GPTModel
from frontier.profiling.linear_op.profiling_plan import _share_expert_profiling_names
from frontier.profiling.common.profile_method import ProfileMethod, normalize_profile_method
from frontier.profiling.common.token_grids import build_profile_position_indices
from frontier.profiling.common.trace.record_function_tracer import RecordFunctionTracer
from frontier.profiling.common.worker_attestation import (
    attest_worker_runtime,
    detect_platform,
    resolve_worker_instrumentation,
)
from frontier.profiling.vllm_adapters import bind_vllm_op_adapter

WARMUP_STEPS = 3
ACTIVE_STEPS = 20


def linear_op_wrapper_class(profiling_plan: dict | None):
    """Return the producer class that owns a plan's operators."""

    if profiling_plan is not None and "row_axis" in profiling_plan:
        from frontier.profiling.linear_op.deepseek_v4_operators import DeepseekV4OperatorWrapper

        return DeepseekV4OperatorWrapper
    return LinearOpWrapper


def resolve_linear_op_executed_provider(
    vllm_version_label: str,
    platform: str,
    linear_backends: Mapping[str, list[str]] | None,
) -> str:
    """Resolve the ``OPERATION_CONTRACTS`` provider name from active linear layer bindings."""
    if linear_backends:
        flat = " ".join(str(b) for names in linear_backends.values() for b in names).lower()
        if "front" in flat or "surrogate" in flat or "dummy" in flat:
            raise RuntimeError(f"Unsupported non-native linear backend detected: {flat!r}")
        if "cutlass" in flat:
            return "vllm_cutlass_fp8"
        if "deepgemm" in flat:
            return "vllm_deepgemm_fp8"
        if "aiter" in flat:
            return "vllm_aiter_linear"
        if platform == "rocm":
            return "vllm_rocm_linear"
        if vllm_version_label == "v0.10.2":
            return "vllm_v0_10_fp8_linear"
        if vllm_version_label == "v0.28.0":
            return "vllm_v0_28_fp8_linear"
        return "vllm_step5_fp8_linear"
    if platform == "rocm":
        return "vllm_rocm_linear"
    return "vllm_unquantized_linear"


class LinearOpWrapper:
    """
    Wrapper for profiling linear operations in LLM models.
    
    This class profiles all linear-complexity operations including:
    - MLP layers: mlp_up_proj, mlp_down_proj, mlp_act
    - Normalization: input_layernorm, post_attention_layernorm
    - Attention projections: attn_pre_proj, attn_post_proj, attn_rope
    - Residual: add
    """
    
    def __init__(
        self,
        model_config: ModelConfig,
        num_tensor_parallel_workers: int,
        profile_method: str,
        rank: int,
        output_dir: str,
        profiling_plan: dict | None = None,
        *,
        vllm_version: str | None = None,
        worker_kind: str = "driver",
        worker_global_rank: int | None = None,
        worker_local_rank: int | None = None,
        allow_unverified_runtime: bool = False,
    ):
        super().__init__()
        self.vllm_version = vllm_version
        if vllm_version is not None:
            bind_vllm_op_adapter(vllm_version)

        self.profile_method = normalize_profile_method(profile_method)
        self.timer_stats_store = TimerStatsStore(profile_method=self.profile_method)

        self.model_config = model_config
        configure_quantization_manager_for_model_name(self.model_config.name)
        self.num_tensor_parallel_workers = num_tensor_parallel_workers
        self.rank = rank
        self.output_dir = output_dir
        self.profiling_plan = profiling_plan
        os.makedirs(f"{self.output_dir}/profiler_traces/", exist_ok=True)

        self.pad_vocab_size = (
            self.model_config.vocab_size % self.num_tensor_parallel_workers != 0
        )
        self.padded_vocab_size = self.model_config.vocab_size
        if self.pad_vocab_size:
            self.padded_vocab_size = get_padded_vocab_size(
                self.model_config.vocab_size, self.num_tensor_parallel_workers
            )
            print(
                f"[WARNING] vocab_size {self.model_config.vocab_size} is not divisible by "
                f"TP={self.num_tensor_parallel_workers}. Padding to {self.padded_vocab_size} for profiling."
            )

        # Initialize a complete GPT model to profile linear operations in context
        self.model = GPTModel(
            model_config,
            num_tensor_parallel_workers,
            (
                ACTIVE_STEPS
                if self.profile_method == ProfileMethod.RECORD_FUNCTION.value
                else 1
            ),
            pad_vocab_size=self.pad_vocab_size,
            profiling_plan=self.profiling_plan,
            evict_l2=l2_cache_eviction(),
        )
        initialize_dummy_weights(self.model)
        self.model = self.model.to(dtype=self.model_config.dtype).cuda().eval()
        build_fp8_linear_method_kernels(
            self.model,
            model_config=self.model_config,
            vllm_version=vllm_version,
        )
        self.linear_backends = linear_fp8_backends_by_operator(self.model)
        self._worker_receipt_payload: dict | None = None
        if vllm_version is not None:
            self.attest_runtime(
                vllm_version=vllm_version,
                worker_kind=worker_kind,
                global_rank=rank if worker_global_rank is None else worker_global_rank,
                local_rank=rank if worker_local_rank is None else worker_local_rank,
                allow_unverified_runtime=allow_unverified_runtime,
            )

    def attest_runtime(
        self,
        *,
        vllm_version: str,
        worker_kind: str = "driver",
        global_rank: int = 0,
        local_rank: int = 0,
        allow_unverified_runtime: bool = False,
    ) -> dict:
        """Attest this worker process once outside timed measurement spans."""
        if self._worker_receipt_payload is not None:
            return self._worker_receipt_payload
        platform = detect_platform(torch)
        executed_provider = resolve_linear_op_executed_provider(
            vllm_version, platform, self.linear_backends
        )
        declared = resolve_worker_instrumentation(self.profile_method)
        try:
            receipt = attest_worker_runtime(
                vllm_version_label=vllm_version,
                op_family="linear_op",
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

    def get_worker_receipt(self) -> dict | None:
        return self._worker_receipt_payload

    def _get_expected_keys(self) -> list[str]:
        if self.profiling_plan is not None and "enabled_ops" in self.profiling_plan:
            return list(self.profiling_plan["enabled_ops"])

        expected_keys = [
            "mlp_up_proj",
            "mlp_down_proj",
            "mlp_act",
            "attn_pre_proj",
            "attn_post_proj",
            "attn_rope",
        ]
        architecture_profile = self.model_config.get_model_architecture_profile()
        expected_keys.extend(
            op_name
            for op_name in architecture_profile.attention_linear_ops.sharded_ops
            if op_name not in expected_keys
        )
        if (
            getattr(self.model_config, "is_moe", False)
            and hasattr(self.model_config, "supports_share_expert")
            and self.model_config.supports_share_expert()
        ):
            expected_keys.extend(_share_expert_profiling_names())
        return expected_keys

    def _build_profile_result(self, time_stats, *, num_tokens: int) -> dict:
        """Build one profiling row and preserve its typed operator contracts."""

        stats = {
            "time_stats": time_stats,
            "n_head": self.model_config.num_q_heads,
            "n_kv_head": self.model_config.num_kv_heads,
            "n_embd": self.model_config.embedding_dim,
            "n_expanded_embd": self.model_config.mlp_hidden_dim,
            "vocab_size": self.model_config.vocab_size,
            "use_gated_mlp": self.model_config.use_gated_mlp,
            "use_qk_norm": getattr(self.model_config, "use_qk_norm", False),
            "attn_output_gate": getattr(self.model_config, "attn_output_gate", False),
            "num_tokens": num_tokens,
            "num_tensor_parallel_workers": self.num_tensor_parallel_workers,
            "padded_n_embd": (
                self.profiling_plan.get("padded_n_embd", self.model_config.embedding_dim)
                if self.profiling_plan is not None
                else self.model_config.embedding_dim
            ),
            "padded_n_expanded_embd": (
                self.profiling_plan.get(
                    "padded_n_expanded_embd", self.model_config.mlp_hidden_dim
                )
                if self.profiling_plan is not None
                else self.model_config.mlp_hidden_dim
            ),
            "model_arch": self.model_config.model_arch,
            "model_architecture_profile": (
                self.model_config.get_model_architecture_profile().profile_id
            ),
            "share_expert_dim": self.model_config.share_expert_dim,
            "share_q_dim": self.model_config.share_q_dim,
        }
        if self.profiling_plan is not None and "typed_operator_contracts" in self.profiling_plan:
            typed_contracts = self.profiling_plan["typed_operator_contracts"]
            if not isinstance(typed_contracts, Mapping):
                raise TypeError(
                    "profiling_plan['typed_operator_contracts'] must be a mapping, "
                    f"got {type(typed_contracts).__name__}"
                )
            normalized_contracts = {}
            for operator_name, metadata in typed_contracts.items():
                if not isinstance(operator_name, str) or not operator_name.strip():
                    raise TypeError(
                        "typed operator contract names must be non-empty strings"
                    )
                if not isinstance(metadata, Mapping):
                    raise TypeError(
                        "typed operator contract metadata must be mappings, "
                        f"got {type(metadata).__name__} for {operator_name!r}"
                    )
                if operator_name not in time_stats:
                    continue
                normalized_contracts[operator_name] = dict(metadata)
            if not normalized_contracts:
                raise ValueError(
                    "profiling_plan['typed_operator_contracts'] must contain at least one contract"
                )
            stats["typed_operator_contracts"] = copy.deepcopy(normalized_contracts)

        return stats

    @torch.inference_mode()  # disable gradient calculation
    def profile(self, num_tokens: int):
        vocab_range = self.padded_vocab_size // self.num_tensor_parallel_workers
        input_ids = torch.randint(
            low=0,
            high=vocab_range,
            size=(num_tokens,),
            device="cuda",
            dtype=torch.long,
        )
        positions = torch.tensor(
            build_profile_position_indices(
                num_tokens=num_tokens,
                max_position_embeddings=self.model_config.max_position_embeddings,
            ),
            device="cuda",
            dtype=torch.long,
        )

        if self.profile_method == ProfileMethod.RECORD_FUNCTION.value:
            # Run the model once without capturing the graph.
            # This is to make sure that the captured graph does not include the
            # kernel launches for initial benchmarking (e.g., Triton autotune).
            self.model(
                input_ids,
                positions,
            )
            torch.cuda.synchronize()

            self.timer_stats_store.clear_stats()

            record_function_tracer = RecordFunctionTracer(self.output_dir)

            with record_function_tracer:
                self.model(
                    input_ids,
                    positions,
                )

            time_stats = record_function_tracer.get_operation_time_stats(debug=True)

            # Check for missing expected operations
            expected_keys = self._get_expected_keys()
            missing_keys = [k for k in expected_keys if k not in time_stats]
            if missing_keys:
                print(f"[WARNING] num_tokens={num_tokens}: Missing operations: {missing_keys}")
        else:
            for _ in range(WARMUP_STEPS):
                self.model(
                    input_ids,
                    positions,
                )

            torch.cuda.synchronize()

            self.timer_stats_store.clear_stats()

            for _ in range(ACTIVE_STEPS):
                self.model(
                    input_ids,
                    positions,
                )

            torch.cuda.synchronize()

            time_stats = self.timer_stats_store.get_stats()


        stats = self._build_profile_result(time_stats, num_tokens=num_tokens)
        if self.linear_backends:
            stats["linear_backends"] = self.linear_backends
        bindings = linear_fp8_bindings_by_operator(self.model)
        if bindings:
            stats["linear_bindings"] = bindings
        if self.profiling_plan is not None and "sequence_parallel_moe_topology" in self.profiling_plan:
            from frontier.profiling.linear_op.deepseek_v4_plan import shared_expert_row_contracts

            stats["typed_operator_contracts"] = shared_expert_row_contracts(
                self.model_config, stats["typed_operator_contracts"], num_tokens,
            )
        self.timer_stats_store.clear_stats()

        return stats
